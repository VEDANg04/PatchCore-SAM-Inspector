"""PatchCore anomaly detection (via Anomalib) and heatmap -> mask -> box post-processing.

How PatchCore works, in four lines:
    1. Run every defect-free training image through a frozen pretrained CNN (WideResNet50)
       and keep the mid-level feature vector of every small patch (layer2 + layer3).
    2. Keep a representative 10% of those patch vectors (k-center-greedy "coreset"): the memory bank.
    3. For a test image, each patch's anomaly score = distance to its nearest neighbour in the bank.
    4. The patch scores, upsampled and blurred, are the heatmap; the image score is (roughly) the max.

We use Anomalib's PatchcoreModel (the torch module) directly with our own MVTecAD loader,
instead of Anomalib's Engine/Lightning wrapper. That keeps every step visible and lets the
heatmaps line up pixel-for-pixel with the masks from inspector.data.

Quick start:
    >>> from inspector.anomaly import PatchCoreDetector
    >>> det = PatchCoreDetector.load("models/patchcore/bottle.pt")
    >>> out = det.predict(batch_of_images)            # (N,3,256,256) ImageNet-normalized
    >>> out["scores"].shape, out["heatmaps"].shape    # (N,), (N,256,256)
    >>> mask = heatmap_to_mask(out["heatmaps"][0], det.pixel_threshold)
    >>> regions = mask_to_regions(mask)               # [{'box': (x0,y0,x1,y1), 'area': 412, ...}]
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch

DEFAULT_BACKBONE = "wide_resnet50_2"
DEFAULT_LAYERS = ("layer2", "layer3")


class PatchCoreDetector:
    """A trained PatchCore model for one category, plus its tuned thresholds.

    Args:
        backbone: timm backbone name.
        layers: backbone layers whose features form the patch embedding.
        coreset_ratio: fraction of training patch vectors kept in the memory bank.
        num_neighbors: neighbours used to re-weight the image score (PatchCore paper, eq. 7).
        device: torch device; defaults to inspector.device.get_device() (mps on a Mac).
        pre_trained: load ImageNet weights. Only tests turn this off.
    """

    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        layers: Sequence[str] = DEFAULT_LAYERS,
        coreset_ratio: float = 0.1,
        num_neighbors: int = 9,
        device: torch.device | str | None = None,
        pre_trained: bool = True,
    ) -> None:
        # Imported here so the post-processing helpers below work without anomalib installed.
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel

        from inspector.device import get_device

        self.config = {
            "backbone": backbone,
            "layers": list(layers),
            "coreset_ratio": coreset_ratio,
            "num_neighbors": num_neighbors,
        }
        self.device = torch.device(device) if device is not None else get_device()
        self.model = PatchcoreModel(
            layers=list(layers), backbone=backbone, pre_trained=pre_trained, num_neighbors=num_neighbors
        ).to(self.device)
        # Thresholds are tuned by eval/anomaly_eval.py and saved with the model.
        self.image_threshold: float | None = None
        self.pixel_threshold: float | None = None

    @torch.no_grad()
    def fit(self, images: Iterable[torch.Tensor]) -> None:
        """Build the memory bank from batches of defect-free images (N,3,H,W), ImageNet-normalized."""
        self.model.train()  # in train mode the model stores patch embeddings instead of scoring
        self.model.embedding_store.clear()
        for batch in images:
            self.model(batch.to(self.device))
        self.model.subsample_embedding(self.config["coreset_ratio"])
        self.model.eval()

    @property
    def memory_bank_size(self) -> int:
        return int(self.model.memory_bank.shape[0])

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> dict[str, np.ndarray]:
        """Score a batch (N,3,H,W). Returns {'scores': (N,), 'heatmaps': (N,H,W)} as float32 numpy."""
        self.model.eval()
        out = self.model(images.to(self.device))
        return {
            "scores": out.pred_score.flatten().float().cpu().numpy(),
            "heatmaps": out.anomaly_map[:, 0].float().cpu().numpy(),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.config,
                "memory_bank": self.model.memory_bank.cpu(),
                "image_threshold": self.image_threshold,
                "pixel_threshold": self.pixel_threshold,
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | Path, device: torch.device | str | None = None, pre_trained: bool = True
    ) -> PatchCoreDetector:
        state = torch.load(path, map_location="cpu", weights_only=True)
        det = cls(**state["config"], device=device, pre_trained=pre_trained)
        det.model.memory_bank = state["memory_bank"].to(det.device)
        det.model.eval()
        det.image_threshold = state["image_threshold"]
        det.pixel_threshold = state["pixel_threshold"]
        return det


def heatmap_to_mask(heatmap: np.ndarray, threshold: float, min_area: int = 0) -> np.ndarray:
    """Binary mask (uint8, 0/1) of pixels above threshold, dropping blobs smaller than min_area pixels."""
    mask = (np.asarray(heatmap) > threshold).astype(np.uint8)
    if min_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                mask[labels == i] = 0
    return mask


def mask_to_regions(mask: np.ndarray, heatmap: np.ndarray | None = None) -> list[dict]:
    """Connected components of a binary mask as candidate defect regions, largest first.

    Each region: {'box': (x0, y0, x1, y1) inclusive pixel coords, 'area': pixel count,
    'centroid': (x, y), 'peak': (x, y) of the hottest heatmap pixel or None, 'max_score': float or None}.
    The box and peak are what Phase 3 will feed to SAM 2 as prompts.
    """
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        region = {
            "box": (x, y, x + w - 1, y + h - 1),
            "area": area,
            "centroid": (float(centroids[i][0]), float(centroids[i][1])),
            "peak": None,
            "max_score": None,
        }
        if heatmap is not None:
            scores = np.where(labels == i, heatmap, -np.inf)
            py, px = np.unravel_index(np.argmax(scores), scores.shape)
            region["peak"] = (int(px), int(py))
            region["max_score"] = float(heatmap[py, px])
        regions.append(region)
    return sorted(regions, key=lambda r: r["area"], reverse=True)
