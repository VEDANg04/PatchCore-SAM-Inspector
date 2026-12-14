"""Anomaly detection metrics: image AUROC, pixel AUROC, PRO, and F1-optimal thresholds.

- Image AUROC: can the image score separate good from defective images? (threshold-free)
- Pixel AUROC: can the heatmap separate defect pixels from normal pixels? Dominated by large
  defects, because every pixel counts once.
- PRO (per-region overlap): for each ground-truth defect region, the fraction of it that is
  detected, averaged over regions, so a tiny scratch counts as much as a big hole. Integrated
  over false-positive rates 0 to 0.3 and divided by 0.3, as in the MVTec AD paper (Bergmann et al.).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import precision_recall_curve, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(np.asarray(labels).ravel(), np.asarray(scores).ravel()))


def pixel_auroc(masks: np.ndarray, heatmaps: np.ndarray) -> float:
    return float(roc_auc_score(np.asarray(masks).ravel() > 0, np.asarray(heatmaps).ravel()))


def pro_score(masks: np.ndarray, heatmaps: np.ndarray, max_fpr: float = 0.3, num_bins: int = 2000) -> float:
    """Normalized area under the PRO curve up to max_fpr.

    masks: (N,H,W) binary ground truth. heatmaps: (N,H,W) anomaly scores.
    Uses a histogram over num_bins thresholds, so it runs in seconds instead of minutes.
    """
    masks = np.asarray(masks) > 0
    heatmaps = np.asarray(heatmaps, dtype=np.float64)
    lo, hi = heatmaps.min(), heatmaps.max()
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, num_bins + 1)

    def frac_above(values: np.ndarray) -> np.ndarray:
        # fraction of values strictly above each edge, for edges[0..num_bins]
        counts, _ = np.histogram(values, bins=edges)
        above = np.concatenate([np.cumsum(counts[::-1])[::-1], [0]])
        return above / max(len(values), 1)

    fpr = frac_above(heatmaps[~masks])

    overlaps = []
    structure = np.ones((3, 3), dtype=bool)  # 8-connectivity: a diagonal pixel is the same region
    for mask, heatmap in zip(masks, heatmaps):
        labeled, n = ndimage.label(mask, structure=structure)
        for r in range(1, n + 1):
            overlaps.append(frac_above(heatmap[labeled == r]))
    if not overlaps:
        return 0.0
    pro = np.mean(overlaps, axis=0)

    # Thresholds go low -> high, so FPR goes 1 -> 0. Flip to increasing FPR and integrate to max_fpr.
    fpr, pro = fpr[::-1], pro[::-1]
    keep = fpr <= max_fpr
    x = np.concatenate([fpr[keep], [max_fpr]])
    y = np.concatenate([pro[keep], [np.interp(max_fpr, fpr, pro)]])
    return float(np.trapezoid(y, x) / max_fpr)


def best_f1_threshold(targets: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Threshold that maximizes F1 for 'score > threshold means defect'. Returns (threshold, f1)."""
    precision, recall, thresholds = precision_recall_curve(np.asarray(targets).ravel() > 0, np.asarray(scores).ravel())
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1]))  # last point (recall 0) has no threshold
    # precision_recall_curve uses 'score >= t'; nudge down halfway to the next lower score for '>'.
    t = thresholds[best]
    lower = thresholds[best - 1] if best > 0 else t - 1e-6
    return float((t + lower) / 2), float(f1[best])


def f1_iou_at(targets: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Precision, recall, F1 and IoU of 'score > threshold' against binary targets."""
    t = np.asarray(targets).ravel() > 0
    p = np.asarray(scores).ravel() > threshold
    tp = float(np.sum(t & p))
    fp = float(np.sum(~t & p))
    fn = float(np.sum(t & ~p))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}
