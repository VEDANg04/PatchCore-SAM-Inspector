"""MVTec AD dataset loading.

MVTec AD is laid out like this for every category:

    data/mvtec_ad/<category>/
        train/good/000.png ...             defect-free images only
        test/good/000.png ...              defect-free test images
        test/<defect_type>/000.png ...     defective test images, one folder per defect type
        ground_truth/<defect_type>/000_mask.png ...   white pixels = where the defect is

Quick start (from the repo root, after `pip install -e .`):

    >>> from inspector.data import load_sample
    >>> s = load_sample("screw", "test", 50)
    >>> s["image"].shape, s["label"], s["defect_type"], s["mask"].shape
    (torch.Size([3, 256, 256]), 1, 'manipulated_front', torch.Size([1, 256, 256]))
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CATEGORIES = ("bottle", "metal_nut", "screw")
GOOD = "good"

# Pretrained backbones (ResNet, WideResNet) expect images normalized with ImageNet statistics.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# src/inspector/data.py -> repo root is two folders up from src/.
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "mvtec_ad"


@dataclass(frozen=True)
class Sample:
    """One entry in the index: where the files are and what the image shows."""

    image_path: Path
    mask_path: Path | None  # None for good images (no defect, so no mask file)
    label: int  # 0 = good, 1 = defect
    defect_type: str  # "good" or a defect folder name such as "scratch"


class MVTecAD(Dataset):
    """One category and split of MVTec AD as a PyTorch Dataset.

    Each item is a dict:
        image        float tensor (3, H, W); ImageNet-normalized unless normalize=False
        mask         float tensor (1, H, W) with 0 = normal pixel, 1 = defect pixel
        label        int, 0 = good, 1 = defect
        defect_type  str, "good" or the defect name
        image_path   str, path of the source image

    Args:
        category: e.g. "bottle", "metal_nut", "screw".
        split: "train" (good images only) or "test" (good and defective).
        root: folder that holds the category folders. Defaults to <repo>/data/mvtec_ad.
        image_size: images and masks are resized to image_size x image_size.
            Pass None to keep the original size (700 to 1024 pixels, depending on category).
        normalize: apply ImageNet normalization. Set False to get 0-1 pixel values for plotting.
    """

    def __init__(
        self,
        category: str,
        split: str = "test",
        root: str | Path | None = None,
        image_size: int | None = 256,
        normalize: bool = True,
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        self.root = Path(root) if root is not None else DEFAULT_ROOT
        self.category = category
        self.split = split
        self.image_size = image_size
        self.normalize = normalize

        self.category_dir = self.root / category
        if not (self.category_dir / split).is_dir():
            raise FileNotFoundError(
                f"No '{split}' folder for category '{category}' in {self.root}. "
                f"Expected {self.category_dir / split}. Did you unpack {category}.tar.xz there?"
            )
        self.samples = self._index()

    def _index(self) -> list[Sample]:
        samples = []
        split_dir = self.category_dir / self.split
        for type_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            defect_type = type_dir.name
            for image_path in sorted(type_dir.glob("*.png")):
                if defect_type == GOOD:
                    samples.append(Sample(image_path, None, 0, GOOD))
                else:
                    mask_path = (
                        self.category_dir / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"
                    )
                    if not mask_path.exists():
                        raise FileNotFoundError(f"Missing mask for {image_path}: expected {mask_path}")
                    samples.append(Sample(image_path, mask_path, 1, defect_type))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        s = self.samples[index]

        # Some categories (screw, grid...) are grayscale; convert so every image has 3 channels.
        image = Image.open(s.image_path).convert("RGB")
        if s.mask_path is not None:
            mask = Image.open(s.mask_path).convert("L")
        else:
            mask = Image.new("L", image.size, 0)

        if self.image_size is not None:
            size = (self.image_size, self.image_size)
            image = image.resize(size, Image.BILINEAR)
            # NEAREST keeps the mask strictly 0/255; smoothing would invent half-defect pixels.
            mask = mask.resize(size, Image.NEAREST)

        image_t = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
        if self.normalize:
            mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
            image_t = (image_t - mean) / std
        mask_t = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))[None]

        return {
            "image": image_t,
            "mask": mask_t,
            "label": s.label,
            "defect_type": s.defect_type,
            "image_path": str(s.image_path),
        }

    @property
    def defect_types(self) -> list[str]:
        return sorted({s.defect_type for s in self.samples})

    def counts(self) -> dict[str, int]:
        """Number of images per defect type, e.g. {'good': 20, 'scratch': 23}."""
        return dict(sorted(Counter(s.defect_type for s in self.samples).items()))

    def indices_of(self, defect_type: str) -> list[int]:
        """Positions of all images of one defect type, handy for picking examples."""
        return [i for i, s in enumerate(self.samples) if s.defect_type == defect_type]

    def __repr__(self) -> str:
        return f"MVTecAD(category={self.category!r}, split={self.split!r}, n={len(self)})"


def load_sample(category: str, split: str = "test", index: int = 0, **kwargs) -> dict:
    """Load one image with its label, defect type and mask in one line."""
    return MVTecAD(category, split, **kwargs)[index]


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalization so an image can be shown with matplotlib (values 0-1)."""
    mean = torch.tensor(IMAGENET_MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image.device).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1)
