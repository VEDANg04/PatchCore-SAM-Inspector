"""What the web page and the API share: load the models once, inspect one photo at a time, draw results."""

from __future__ import annotations

import io
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from inspector.pipeline import REPO, Inspector, LocatedPart
from inspector.schemas import DEFECT_TYPES, InspectionReport

RESULTS_DIR = REPO / "results" / "app"
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000
MIN_SIDE = 64
COLORS = {"scrap": (220, 38, 38), "rework": (234, 88, 12), "manual_review": (202, 138, 4), "accept": (22, 163, 74)}


class BadPhoto(ValueError):
    """The upload is not a usable photo. The message is shown to the user."""


def read_photo(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise BadPhoto(f"The file is too big. The limit is {MAX_BYTES // 1024 // 1024} MB.")
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:  # checked before the pixels are unpacked
            raise BadPhoto("The photo has too many pixels. The limit is 25 megapixels.")
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise BadPhoto("This file is not a photo I can read. Try a PNG or JPEG.") from e
    if min(image.size) < MIN_SIDE:
        raise BadPhoto(f"The photo is too small. Each side needs at least {MIN_SIDE} pixels.")
    return image


@dataclass
class Result:
    id: str
    report: InspectionReport
    overlay: Image.Image  # the photo with numbered defect outlines
    heatmap: Image.Image  # the photo with PatchCore's heatmap on top
    steps: list[dict]  # what the agent did; empty without the agent


def draw_overlay(part: LocatedPart, report: InspectionReport) -> Image.Image:
    canvas = np.array(part.image)
    width = max(2, part.image.width // 300)
    for d in report.defects:
        color = COLORS[d.recommended_action.value]
        mask = np.asarray(Image.open(part.out_dir / d.location.mask.path))
        outlines, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, outlines, -1, color, width)
        box, scale = d.location.bbox, part.image.width / 900
        at = (min(box.x_max + 2 * width, canvas.shape[1] - int(30 * scale)), max(box.y_min, int(30 * scale)))
        cv2.putText(canvas, str(d.id + 1), at, cv2.FONT_HERSHEY_SIMPLEX, scale, color, width, cv2.LINE_AA)
    return Image.fromarray(canvas)


def draw_heatmap(part: LocatedPart) -> Image.Image:
    # A fixed scale: the colour means the same in every photo, so a good part stays blue.
    heat = np.clip(part.heatmap / (1.5 * part.threshold), 0, 1)
    colors = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    colors = cv2.resize(colors, part.image.size, interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(cv2.addWeighted(np.array(part.image), 0.55, colors, 0.45, 0))


class InspectionService:
    def __init__(
        self,
        make_inspector: Callable[[str], Inspector] | None = None,
        make_agent: Callable[[Inspector], object] | None = None,
        results_dir: Path = RESULTS_DIR,
    ) -> None:
        self._make_inspector = make_inspector or self._real_inspector
        self._make_agent = make_agent or self._real_agent
        self.results_dir = results_dir
        self._inspectors: dict[str, Inspector] = {}
        self._agents: dict[str, object] = {}
        self._segmenter = None
        # The models share one GPU, so photos are inspected one after another.
        self._lock = threading.Lock()

    def _real_inspector(self, category: str) -> Inspector:
        from inspector.segment import Sam2Segmenter

        self._segmenter = self._segmenter or Sam2Segmenter()
        return Inspector(category, segmenter=self._segmenter)

    @staticmethod
    def _real_agent(inspector: Inspector):
        from inspector.agent import InspectionAgent

        return InspectionAgent(inspector)

    def inspect(self, image: Image.Image, category: str, use_agent: bool = False) -> Result:
        if category not in DEFECT_TYPES:
            raise BadPhoto(f"Unknown part type {category!r}. Choose one of: {', '.join(DEFECT_TYPES)}.")
        run_id = uuid.uuid4().hex  # our own name, never the uploaded file's name
        folder = self.results_dir / run_id
        with self._lock:
            if category not in self._inspectors:
                self._inspectors[category] = self._make_inspector(category)
            inspector = self._inspectors[category]
            folder.mkdir(parents=True)
            image.convert("RGB").save(folder / "photo.png")
            part, steps = inspector.locate(folder / "photo.png", folder), []
            if use_agent and part.flagged:
                if category not in self._agents:
                    self._agents[category] = self._make_agent(inspector)
                run = self._agents[category].run_part(part)
                report, steps = run.report, run.steps
            else:
                report = inspector.finish(part)
        overlay, heatmap = draw_overlay(part, report), draw_heatmap(part)
        overlay.save(folder / "overlay.png")
        heatmap.save(folder / "heatmap.png")
        return Result(run_id, report, overlay, heatmap, steps)
