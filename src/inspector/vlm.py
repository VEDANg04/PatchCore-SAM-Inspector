"""Ask a vision-language model (Qwen2.5-VL, running locally in Ollama) what a defect is.

The VLM sees two pictures: the whole part with a red box around the suspicious area, and a close-up
of that area. It must answer as JSON. Two safety nets keep the answer usable:
    1. Ollama gets our JSON schema and can only produce text that fits it.
    2. Pydantic checks the answer again. A bad one is sent back with the error, up to `retries`
       times; after that the defect is reported as 'unknown', which goes to a person.

Ollama must be running with the model pulled:  ollama pull qwen2.5vl:7b
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request

from PIL import Image, ImageDraw
from pydantic import ValidationError

from inspector.schemas import CATEGORY_SPECS, UNKNOWN, VLMDefectOutput, possible_types, vlm_output_model

DEFAULT_MODEL = "qwen2.5vl:7b"
# In Docker, Ollama runs outside the container, so docker-compose.yml sets another address.
DEFAULT_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")

# What each name means, as a factory's inspection guide would say it.
TYPE_HINTS: dict[str, dict[str, str]] = {
    "bottle": {
        "broken_large": "the glass rim is broken or shattered over a large area",
        "broken_small": "a small chip or crack in the glass rim",
        "contamination": "foreign material such as dirt, fibre or residue inside the bottle; the glass rim itself is intact",
    },
    "metal_nut": {
        "bent": "a tab is bent, twisted or broken, so its outline is different",
        "color": "a coloured or dark stain or paint on the surface; the shape is unchanged",
        "flip": "the whole nut lies upside down, so it looks different everywhere",
        "scratch": "scratch lines on the metal surface; the shape is unchanged",
    },
    "screw": {
        "manipulated_front": "the pointed tip is damaged, blunt or deformed",
        "scratch_head": "a scratch or scrape on the head",
        "scratch_neck": "a scratch or scrape on the smooth neck between head and thread",
        "thread_side": "the thread is damaged at its outer edge, seen on the side outline of the screw",
        "thread_top": "the thread is damaged on the face turned to the camera",
    },
}


PLACES = {
    "bottle": "the glass rim or the inside of the bottle",
    "metal_nut": "one tab, the flat ring, or the whole nut",
    "screw": "the head (wide end), the smooth neck, the thread (ridges), or the tip (pointed end)",
}


class OllamaError(RuntimeError):
    """Ollama is not running, or the model is missing."""


def build_prompt(category: str, area_fraction: float, with_reference: bool = False) -> str:
    types = "\n".join(f"- {t}: {TYPE_HINTS[category][t]}" for t in possible_types(category, area_fraction))
    part_no = 2 if with_reference else 1
    reference = "Image 1 is a good part without defects, for comparison. " if with_reference else ""
    compare = " and how it differs from the good part" if with_reference else ""
    return (
        f"You are a quality inspector. The part is a {CATEGORY_SPECS[category].part}. It may be rotated.\n"
        f"{reference}Image {part_no} is the part to inspect; a red box marks a suspicious area. "
        f"Image {part_no + 1} is a close-up of that area. The red box is not part of the object.\n"
        f"The suspicious area covers {100 * area_fraction:.1f}% of the photo.\n\n"
        f"Possible defect types:\n{types}\n- {UNKNOWN}: none of the above fits\n\n"
        f"First say where the marked area is: {PLACES[category]}. Then describe what you can actually see "
        f"there{compare}. Then choose the one defect type that fits both the place and what you see, and give "
        "your confidence from 0 to 1. Keep each text under 25 words. Answer in JSON."
    )


def make_views(image: Image.Image, box: tuple[int, int, int, int]) -> list[Image.Image]:
    """(full image with a red box, close-up). box is (x0, y0, x1, y1) in image pixels."""
    image = image.convert("RGB")
    full = image.copy()
    width = max(2, image.width // 250)
    pad = 2 * width  # draw the frame just outside the defect, so it does not cover it
    frame = (
        max(box[0] - pad, 0),
        max(box[1] - pad, 0),
        min(box[2] + pad, image.width - 1),
        min(box[3] + pad, image.height - 1),
    )
    ImageDraw.Draw(full).rectangle(frame, outline=(255, 0, 0), width=width)
    full.thumbnail((672, 672))

    # A square crop, twice the size of the defect and at least a fifth of the image, so there is context.
    side = max(2 * (box[2] - box[0]), 2 * (box[3] - box[1]), min(image.size) // 5)
    side = min(side, *image.size)
    cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    x0 = min(max(cx - side // 2, 0), image.width - side)
    y0 = min(max(cy - side // 2, 0), image.height - side)
    crop = image.crop((x0, y0, x0 + side, y0 + side)).resize((448, 448), Image.BICUBIC)
    return [full, crop]


def _encode(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def ollama_chat(url: str, body: dict, timeout: float) -> dict:
    """One call to Ollama's chat API. Returns the reply message (its text, and tool calls if any)."""
    request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)["message"]
    except urllib.error.HTTPError as e:
        raise OllamaError(f"Ollama refused the request: {e.read().decode(errors='replace')[:300]}") from e
    except urllib.error.URLError as e:
        raise OllamaError(f"Cannot reach Ollama at {url}. Open the Ollama app first. ({e.reason})") from e


class DefectDescriber:
    def __init__(
        self, model: str = DEFAULT_MODEL, url: str = DEFAULT_URL, retries: int = 2, timeout: float = 300
    ) -> None:
        self.model, self.url, self.retries, self.timeout = model, url.rstrip("/"), retries, timeout

    def _chat(self, messages: list[dict], schema: dict) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 400},
        }
        return ollama_chat(self.url, body, self.timeout)["content"]

    def describe(
        self,
        image: Image.Image,
        category: str,
        box: tuple[int, int, int, int],
        area_fraction: float,
        reference: Image.Image | None = None,
    ) -> tuple[VLMDefectOutput, int]:
        """Returns (answer, attempts used). Falls back to 'unknown' if every attempt is invalid.

        reference: a photo of a good part, shown first so the model can compare.
        """
        answer_model = vlm_output_model(category, area_fraction)
        prompt = build_prompt(category, area_fraction, with_reference=reference is not None)
        views = make_views(image, box)
        if reference is not None:
            reference = reference.convert("RGB")
            reference.thumbnail((448, 448))
            views.insert(0, reference)
        images, complaint = [_encode(v) for v in views], ""
        for attempt in range(1, self.retries + 2):
            messages = [{"role": "user", "content": prompt + complaint, "images": images}]
            raw = self._chat(messages, answer_model.model_json_schema())
            try:
                return answer_model.model_validate_json(raw), attempt
            except ValidationError as e:
                complaint = f"\n\nYour last answer was not valid: {str(e)[:500]}"
        fallback = VLMDefectOutput(
            description="The vision model gave no valid answer.",
            location_description="See the bounding box.",
            defect_type=UNKNOWN,
            confidence=0.0,
        )
        return fallback, self.retries + 1
