"""Find the most similar defect-free photo: DINOv2 embeddings + nearest-neighbour search.

DINOv2 turns a photo into 384 numbers (an "embedding") so that similar photos get similar numbers.
We store the embeddings of all good training photos and find the closest one. It is the same idea as
retrieval in a notes-search app, with photos instead of text.

Why not FAISS? On macOS, faiss-cpu and torch each bring their own copy of the OpenMP library and
crash when loaded together. With about 300 photos, a plain NumPy dot product gives the same exact
answer in well under a millisecond. FAISS starts to pay off with hundreds of thousands of vectors.

The index is built once per category (under a minute) and saved in models/references/.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inspector.data import DEFAULT_ROOT

EMBEDDER = "facebook/dinov2-small"
INDEX_DIR = Path(__file__).resolve().parents[2] / "models" / "references"


class DinoEmbedder:
    def __init__(self, model_id: str = EMBEDDER, device=None) -> None:
        from transformers import AutoImageProcessor, AutoModel

        from inspector.device import get_device

        self.device = torch.device(device) if device is not None else get_device()
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = AutoImageProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """(N, 384) embeddings of length 1, so a dot product is the cosine similarity."""
        # The default centre crop would cut off the edges of the part, so resize the whole photo.
        inputs = self.processor(images=images, do_center_crop=False, size={"height": 224, "width": 224}, return_tensors="pt")
        cls = self.model(inputs["pixel_values"].to(self.device)).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=1).cpu().numpy().astype(np.float32)


@dataclass
class Match:
    path: Path
    similarity: float  # 1.0 = identical
    typical: float  # how similar good parts usually are to their closest good neighbour


class ReferenceIndex:
    def __init__(self, embed: Callable[[list[Image.Image]], np.ndarray], vectors: np.ndarray, paths: list[Path]) -> None:
        self.embed, self.vectors, self.paths = embed, vectors, paths
        # How similar is each good photo to its closest *other* good photo?
        between = vectors @ vectors.T
        if len(paths) > 1:
            np.fill_diagonal(between, -1.0)
        self.typical = float(np.median(between.max(axis=1)))

    def closest(self, image: Image.Image) -> Match:
        similarity = self.vectors @ self.embed([image])[0]
        best = int(similarity.argmax())
        return Match(self.paths[best], float(similarity[best]), self.typical)

    @classmethod
    def for_category(cls, category: str, embed: Callable, root: Path = DEFAULT_ROOT, cache: Path = INDEX_DIR):
        """Load the saved embeddings of the good training photos, or compute and save them."""
        paths = sorted((root / category / "train" / "good").glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"No good training photos in {root / category / 'train' / 'good'}")
        names, vec_file, name_file = [p.name for p in paths], cache / f"{category}.npy", cache / f"{category}.json"
        if vec_file.exists() and name_file.exists() and json.loads(name_file.read_text()) == names:
            return cls(embed, np.load(vec_file), paths)
        batches = [paths[i : i + 16] for i in range(0, len(paths), 16)]
        vectors = np.concatenate([embed([Image.open(p).convert("RGB") for p in b]) for b in batches])
        cache.mkdir(parents=True, exist_ok=True)
        np.save(vec_file, vectors)
        name_file.write_text(json.dumps(names))
        return cls(embed, vectors, paths)
