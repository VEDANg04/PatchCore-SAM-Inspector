"""Turn PatchCore's blurry heatmap blobs into precise defect outlines with SAM 2.

SAM 2 is a "promptable" segmenter: you point at something (a point or a box) and it outlines
the object there. It does not know what a defect is, so PatchCore does the pointing:

    heatmap -> candidate regions -> box / hottest point of each region -> SAM 2 -> outlines

For one prompt SAM 2 returns three candidate masks (roughly: a part, a bigger part, the whole
object) with its own quality score for each. pick_mask() chooses one of them, or keeps
PatchCore's blob when every candidate looks implausible.

Quick start:
    >>> from inspector.segment import Sam2Segmenter, propose_regions, refine
    >>> sam = Sam2Segmenter()
    >>> regions = propose_regions(heatmap, det.pixel_threshold, flagged=score > det.image_threshold)
    >>> mask = refine(sam.candidates(pil_image, regions, heatmap.shape), regions, heatmap.shape)
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from inspector.anomaly import heatmap_to_mask, mask_to_regions

DEFAULT_MODEL = "facebook/sam2.1-hiera-small"
PROMPT_MODES = ("box", "point", "box+point")
PICK_RULES = ("sam_score", "agreement")


def propose_regions(
    heatmap: np.ndarray,
    threshold: float,
    flagged: bool = False,
    fallback_frac: float | None = 0.8,
    max_regions: int = 5,
) -> list[dict]:
    """Candidate defect regions (largest first), each with an extra 'mask' entry (H,W bool).

    Normally these are the blobs above `threshold`. A faint defect can make the whole image look
    suspicious (flagged=True) without any pixel passing the threshold. Then we use the area around
    the hottest pixel instead: the blob above fallback_frac * max that contains the peak.
    Pass fallback_frac=None to turn that off.
    """
    heatmap = np.asarray(heatmap)
    mask = heatmap_to_mask(heatmap, threshold)
    use_fallback = not mask.any() and flagged and fallback_frac is not None
    if use_fallback:
        mask = heatmap_to_mask(heatmap, fallback_frac * float(heatmap.max()))
    regions = mask_to_regions(mask, heatmap)
    if use_fallback:
        regions = sorted(regions, key=lambda r: r["max_score"], reverse=True)[:1]
    regions = regions[:max_regions]
    for r in regions:
        r["mask"] = _component_at(mask, r["peak"])
    return regions


def _component_at(mask: np.ndarray, point_xy: tuple[int, int]) -> np.ndarray:
    """The connected blob of `mask` that contains the pixel point_xy."""
    import cv2

    _, labels = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
    x, y = point_xy
    return labels == labels[y, x]


def regions_to_mask(regions: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """PatchCore's own mask: the union of the region blobs (uint8, 0/1)."""
    out = np.zeros(shape, dtype=np.uint8)
    for r in regions:
        out |= r["mask"].astype(np.uint8)
    return out


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def pick_mask(
    candidates: np.ndarray,
    scores: np.ndarray,
    region_mask: np.ndarray,
    rule: str = "agreement",
    max_growth: float = 4.0,
) -> np.ndarray:
    """Choose one of SAM 2's candidate masks (K,H,W) for a region.

    rule 'sam_score': the candidate SAM 2 itself rates highest.
    rule 'agreement': the candidate that overlaps PatchCore's blob best (highest IoU).
    Candidates that are empty, miss the blob, or are more than max_growth times its size (SAM 2
    outlined the whole part instead of the defect) are thrown out. If none is left, the blob stays.
    """
    if rule not in PICK_RULES:
        raise ValueError(f"rule must be one of {PICK_RULES}, got {rule!r}")
    region_mask = np.asarray(region_mask) > 0
    area = region_mask.sum()
    best, best_value = region_mask, -np.inf
    for cand, score in zip(np.asarray(candidates) > 0, scores):
        if not (cand & region_mask).any() or cand.sum() > max_growth * area:
            continue
        value = float(score) if rule == "sam_score" else mask_iou(cand, region_mask)
        if value > best_value:
            best, best_value = cand, value
    return best


def refine(
    candidates: list[tuple[np.ndarray, np.ndarray]],
    regions: list[dict],
    shape: tuple[int, int],
    rule: str = "agreement",
    max_growth: float = 4.0,
) -> np.ndarray:
    """Final defect mask (uint8, 0/1): the union of the picked mask of every region."""
    out = np.zeros(shape, dtype=np.uint8)
    for (masks, scores), region in zip(candidates, regions, strict=True):
        out |= pick_mask(masks, scores, region["mask"], rule, max_growth).astype(np.uint8)
    return out


class Sam2Segmenter:
    """SAM 2.1 from Hugging Face transformers. Pass model and processor only in tests."""

    def __init__(self, model_id: str = DEFAULT_MODEL, device=None, model=None, processor=None) -> None:
        from inspector.device import get_device

        self.device = torch.device(device) if device is not None else get_device()
        if model is None:
            from transformers import Sam2Model, Sam2Processor

            model = Sam2Model.from_pretrained(model_id)
            processor = Sam2Processor.from_pretrained(model_id)
        self.model = model.to(self.device).eval()
        self.processor = processor

    @torch.no_grad()
    def embed(self, image: Image.Image) -> list[torch.Tensor]:
        """Run the heavy image encoder once; the result can be reused for many prompts."""
        pixels = self.processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
        return self.model.get_image_embeddings(pixels.to(self.device))

    @torch.no_grad()
    def candidates(
        self,
        image: Image.Image,
        regions: list[dict],
        shape: tuple[int, int],
        mode: str = "box+point",
        embeddings: list[torch.Tensor] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each region: (masks (3,H,W) bool, scores (3,)) at heatmap size `shape` = (H, W).

        Use the full-resolution image: SAM 2 works at 1024x1024, so it sees more detail than the
        256x256 heatmap. Region coordinates are scaled up to the image here.
        """
        if mode not in PROMPT_MODES:
            raise ValueError(f"mode must be one of {PROMPT_MODES}, got {mode!r}")
        if not regions:
            return []
        if embeddings is None:
            embeddings = self.embed(image)
        sx, sy = image.width / shape[1], image.height / shape[0]
        prompts: dict = {}
        if "box" in mode:
            # Boxes are inclusive pixel indices, so the right/bottom edge is one pixel further.
            prompts["input_boxes"] = [
                [[x0 * sx, y0 * sy, (x1 + 1) * sx, (y1 + 1) * sy] for x0, y0, x1, y1 in (r["box"] for r in regions)]
            ]
        if "point" in mode:
            prompts["input_points"] = [[[[(r["peak"][0] + 0.5) * sx, (r["peak"][1] + 0.5) * sy]] for r in regions]]
            prompts["input_labels"] = [[[1] for _ in regions]]  # 1 = "this point is on the object"
        inputs = self.processor(original_sizes=[[image.height, image.width]], return_tensors="pt", **prompts)
        kwargs = {k: inputs[k] for k in prompts}
        # The Apple GPU has no float64, so convert coordinates to float32 first.
        kwargs = {k: (v.float() if v.is_floating_point() else v).to(self.device) for k, v in kwargs.items()}
        out = self.model(image_embeddings=embeddings, multimask_output=True, **kwargs)
        logits = out.pred_masks[0].float()  # (regions, 3, 256, 256)
        if logits.shape[-2:] != tuple(shape):
            logits = torch.nn.functional.interpolate(logits, size=tuple(shape), mode="bilinear", align_corners=False)
        masks, scores = (logits > 0).cpu().numpy(), out.iou_scores[0].float().cpu().numpy()
        return list(zip(masks, scores))
