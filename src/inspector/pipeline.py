"""Photo in, checked inspection report out: PatchCore -> SAM 2 -> vision-language model -> rules.

    >>> inspector = Inspector("screw")
    >>> report = inspector.inspect("data/mvtec_ad/screw/test/thread_top/000.png", "results/reports")
    >>> report.decision, report.defects[0].defect_type

The models find and name defects. Severity, action and the final decision come from the rules in
inspector.schemas, so the same defect always gets the same verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inspector.anomaly import PatchCoreDetector
from inspector.data import DEFAULT_ROOT, IMAGENET_MEAN, IMAGENET_STD
from inspector.schemas import Action, BBox, Decision, Defect, InspectionReport, Location, MaskRef, Region
from inspector.schemas import VLMDefectOutput, decide, grade
from inspector.segment import DEFAULT_MODEL as SAM_MODEL
from inspector.segment import Sam2Segmenter, pick_mask, propose_regions
from inspector.vlm import DefectDescriber

REPO = Path(__file__).resolve().parents[2]
# The prompt type that worked best per category in Phase 3 (eval/results/segment_table.md).
SAM_PROMPT = {"bottle": "box", "metal_nut": "box", "screw": "point"}
# Also show the VLM a good part. On the tune half this helped for bent nuts; for screws it did not help.
USE_REFERENCE = ("bottle", "metal_nut")
MAX_DEFECTS = 3


def load_reference(category: str) -> Image.Image | None:
    """The first defect-free training photo, or None if this category does not use one."""
    if category not in USE_REFERENCE:
        return None
    photos = sorted((DEFAULT_ROOT / category / "train" / "good").glob("*.png"))
    return Image.open(photos[0]).convert("RGB") if photos else None


def grid_region(box: tuple[int, int, int, int], size: tuple[int, int]) -> Region:
    """Which cell of a 3x3 grid over the image holds the centre of box. size is (width, height)."""
    col = min(int((box[0] + box[2]) / 2 / size[0] * 3), 2)
    row = min(int((box[1] + box[3]) / 2 / size[1] * 3), 2)
    return list(Region)[3 * row + col]


def mask_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) around the mask; x1 and y1 are exclusive."""
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def to_model_input(image: Image.Image, size: int = 256) -> torch.Tensor:
    """Same resize and normalization as inspector.data, as a batch of one."""
    x = np.asarray(image.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(x).permute(2, 0, 1)[None]


def explain(decision: Decision, defects: list[Defect], flagged: bool) -> str:
    if not flagged:
        return "Nothing unusual found."
    if not defects:
        return "The photo looks unusual, but no defect could be located."
    worst = (Action.SCRAP, Action.REWORK) if decision == Decision.REJECT else (Action.MANUAL_REVIEW,)
    chosen = [d for d in defects if d.recommended_action in worst]
    if not chosen:
        names = ", ".join(d.defect_type for d in defects)
        return f"Only minor defects found ({names}), but flagged parts are always checked by a person."[:300]
    return "; ".join(
        f"{d.defect_type} ({d.severity.value}): {d.recommended_action.value}" for d in chosen
    )[:300]


def regrade(data: dict) -> InspectionReport:
    """Apply the current rules to a saved report (its JSON as a dict) without running any model."""
    defects = []
    for d in data["defects"]:
        severity, action, rule = grade(
            data["category"],
            d["defect_type"],
            d["location"]["mask"]["area_fraction"],
            d["confidence"],
            weak_region=d["rule"].endswith(".weak_region"),
        )
        defects.append(Defect.model_validate({**d, "severity": severity, "recommended_action": action, "rule": rule}))
    flagged = data["image_anomaly_score"] > data["anomaly_threshold"]
    decision = decide(defects, flagged)
    return InspectionReport.model_validate(
        {**data, "defects": defects, "decision": decision, "decision_reason": explain(decision, defects, flagged)}
    )


@dataclass
class SuspiciousArea:
    """One place PatchCore and SAM 2 found, before anyone has said what it is."""

    id: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in original pixels; x1 and y1 exclusive
    region: Region
    mask: MaskRef
    anomaly_score: float
    weak: bool  # only the hottest spot of a flagged photo, not a clear blob

    @property
    def area_fraction(self) -> float:
        return self.mask.area_fraction


@dataclass
class LocatedPart:
    image_path: Path
    out_dir: Path
    image: Image.Image
    score: float
    threshold: float
    areas: list[SuspiciousArea] = field(default_factory=list)
    heatmap: np.ndarray | None = None  # 256x256 anomaly scores, for display

    @property
    def flagged(self) -> bool:
        return self.score > self.threshold


class Inspector:
    """Loads all models for one category once; call inspect() for each photo."""

    def __init__(self, category: str, detector=None, segmenter=None, describer=None) -> None:
        self.category = category
        self.detector = detector or PatchCoreDetector.load(REPO / "models" / "patchcore" / f"{category}.pt")
        self.segmenter = segmenter or Sam2Segmenter()
        self.describer = describer or DefectDescriber()
        self.reference = load_reference(category)
        self.vlm_attempts: list[int] = []  # attempts per VLM call, read by the evaluation

    def inspect(self, image_path: str | Path, out_dir: str | Path) -> InspectionReport:
        """Writes <name>.json and one mask PNG per defect to out_dir, and returns the report."""
        return self.finish(self.locate(image_path, out_dir))

    def finish(self, part: LocatedPart) -> InspectionReport:
        """Describe every suspicious area with the VLM, grade it, and write the report."""
        defects = []
        for area in part.areas:
            answer, attempts = self.describer.describe(
                part.image, self.category, area.box, area.area_fraction, self.reference
            )
            self.vlm_attempts.append(attempts)
            defects.append(self.grade_area(area, answer))
        return self.write_report(part, defects)

    def locate(self, image_path: str | Path, out_dir: str | Path) -> LocatedPart:
        """PatchCore and SAM 2: is the part abnormal, and where? Saves one mask PNG per area."""
        image_path, out_dir = Path(image_path), Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image = Image.open(image_path).convert("RGB")
        out = self.detector.predict(to_model_input(image))
        part = LocatedPart(image_path, out_dir, image, float(out["scores"][0]), self.detector.image_threshold)
        heatmap = part.heatmap = out["heatmaps"][0]
        if not part.flagged:
            return part

        weak = not (heatmap > self.detector.pixel_threshold).any()
        regions = propose_regions(heatmap, self.detector.pixel_threshold, flagged=True, max_regions=MAX_DEFECTS)
        found = self.segmenter.candidates(image, regions, heatmap.shape, SAM_PROMPT[self.category])
        for i, (region, (masks, sam_scores)) in enumerate(zip(regions, found, strict=True)):
            small = pick_mask(masks, sam_scores, region["mask"], "sam_score")
            mask = np.asarray(Image.fromarray(small.astype(np.uint8) * 255).resize(image.size, Image.NEAREST)) > 0
            mask_path = out_dir / f"{image_path.stem}_mask{i}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            box = mask_box(mask)
            part.areas.append(
                SuspiciousArea(
                    id=i,
                    box=box,
                    region=grid_region(box, image.size),
                    mask=MaskRef(
                        path=mask_path.name,
                        source="patchcore" if np.array_equal(small, region["mask"]) else "sam2",
                        area_px=int(mask.sum()),
                        area_fraction=float(mask.mean()),
                    ),
                    anomaly_score=float(heatmap[small].max()),
                    weak=weak,
                )
            )
        return part

    def grade_area(self, area: SuspiciousArea, answer: VLMDefectOutput) -> Defect:
        """Combine where (area) and what (the VLM's answer) into a defect, graded by the rules."""
        severity, action, rule = grade(
            self.category, answer.defect_type, area.area_fraction, answer.confidence, area.weak
        )
        x0, y0, x1, y1 = area.box
        return Defect(
            id=area.id,
            defect_type=answer.defect_type,
            description=answer.description,
            location=Location(
                region=area.region,
                description=answer.location_description,
                bbox=BBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1),
                mask=area.mask,
            ),
            anomaly_score=area.anomaly_score,
            confidence=answer.confidence,
            severity=severity,
            recommended_action=action,
            rule=rule,
        )

    def write_report(
        self, part: LocatedPart, defects: list[Defect], extra_models: dict[str, str] | None = None
    ) -> InspectionReport:
        decision = decide(defects, part.flagged)
        models = {"anomaly": "patchcore-wrn50", "segmentation": SAM_MODEL, "vlm": self.describer.model}
        report = InspectionReport(
            image_path=str(part.image_path),
            image_width=part.image.width,
            image_height=part.image.height,
            category=self.category,
            image_anomaly_score=part.score,
            anomaly_threshold=part.threshold,
            defects=defects,
            decision=decision,
            decision_reason=explain(decision, defects, part.flagged),
            models={**models, **(extra_models or {})},
        )
        (part.out_dir / f"{part.image_path.stem}.json").write_text(report.model_dump_json(indent=2))
        return report
