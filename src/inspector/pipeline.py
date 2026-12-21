"""Photo in, checked inspection report out: PatchCore -> SAM 2 -> vision-language model -> rules.

    >>> inspector = Inspector("screw")
    >>> report = inspector.inspect("data/mvtec_ad/screw/test/thread_top/000.png", "results/reports")
    >>> report.decision, report.defects[0].defect_type

The models find and name defects. Severity, action and the final decision come from the rules in
inspector.schemas, so the same defect always gets the same verdict.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inspector.anomaly import PatchCoreDetector
from inspector.data import DEFAULT_ROOT, IMAGENET_MEAN, IMAGENET_STD
from inspector.schemas import Action, BBox, Decision, Defect, InspectionReport, Location, MaskRef, Region
from inspector.schemas import decide, grade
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
        image_path, out_dir = Path(image_path), Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image = Image.open(image_path).convert("RGB")
        out = self.detector.predict(to_model_input(image))
        score, heatmap = float(out["scores"][0]), out["heatmaps"][0]
        flagged = score > self.detector.image_threshold

        defects = self._defects(image, heatmap, out_dir, image_path.stem) if flagged else []
        decision = decide(defects, flagged)
        report = InspectionReport(
            image_path=str(image_path),
            image_width=image.width,
            image_height=image.height,
            category=self.category,
            image_anomaly_score=score,
            anomaly_threshold=self.detector.image_threshold,
            defects=defects,
            decision=decision,
            decision_reason=explain(decision, defects, flagged),
            models={"anomaly": "patchcore-wrn50", "segmentation": SAM_MODEL, "vlm": self.describer.model},
        )
        (out_dir / f"{image_path.stem}.json").write_text(report.model_dump_json(indent=2))
        return report

    def _defects(self, image: Image.Image, heatmap: np.ndarray, out_dir: Path, stem: str) -> list[Defect]:
        weak = not (heatmap > self.detector.pixel_threshold).any()
        regions = propose_regions(heatmap, self.detector.pixel_threshold, flagged=True, max_regions=MAX_DEFECTS)
        found = self.segmenter.candidates(image, regions, heatmap.shape, SAM_PROMPT[self.category])
        defects = []
        for i, (region, (masks, sam_scores)) in enumerate(zip(regions, found, strict=True)):
            small = pick_mask(masks, sam_scores, region["mask"], "sam_score")
            source = "patchcore" if np.array_equal(small, region["mask"]) else "sam2"
            mask = np.asarray(Image.fromarray(small.astype(np.uint8) * 255).resize(image.size, Image.NEAREST)) > 0
            mask_path = out_dir / f"{stem}_mask{i}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)

            box, area = mask_box(mask), float(mask.mean())
            answer, attempts = self.describer.describe(image, self.category, box, area, self.reference)
            self.vlm_attempts.append(attempts)
            severity, action, rule = grade(self.category, answer.defect_type, area, answer.confidence, weak)
            defects.append(
                Defect(
                    id=i,
                    defect_type=answer.defect_type,
                    description=answer.description,
                    location=Location(
                        region=grid_region(box, image.size),
                        description=answer.location_description,
                        bbox=BBox(x_min=box[0], y_min=box[1], x_max=box[2], y_max=box[3]),
                        mask=MaskRef(path=mask_path.name, source=source, area_px=int(mask.sum()), area_fraction=area),
                    ),
                    anomaly_score=float(heatmap[small].max()),
                    confidence=answer.confidence,
                    severity=severity,
                    recommended_action=action,
                    rule=rule,
                )
            )
        return defects
