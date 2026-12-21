"""The web server: a page for people and an API for programs.

Start it from the repo root, with the Ollama app open:
    .venv/bin/uvicorn app.api:app

Then open http://127.0.0.1:8000 for the page, or http://127.0.0.1:8000/docs to try the API:
    POST /inspect                    a photo and a part type in, a report out
    GET  /results/{id}/{picture}     overlay.png or heatmap.png of an earlier inspection
    GET  /health                     is everything the app needs available?
"""

from __future__ import annotations

import json
import re
import urllib.request
from enum import Enum
from typing import Annotated

import gradio as gr
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.service import MAX_BYTES, BadPhoto, InspectionService, read_photo
from app.ui import build_page
from inspector.pipeline import REPO
from inspector.schemas import DEFECT_TYPES, InspectionReport
from inspector.vlm import DEFAULT_MODEL as VLM_MODEL
from inspector.vlm import DEFAULT_URL, OllamaError

PartType = Enum("PartType", {c: c for c in DEFECT_TYPES}, type=str)


class Picture(str, Enum):
    OVERLAY = "overlay.png"
    HEATMAP = "heatmap.png"


class InspectionResponse(BaseModel):
    id: str
    report: InspectionReport
    overlay_url: str
    heatmap_url: str


class Health(BaseModel):
    ok: bool
    ollama_running: bool
    vision_model_installed: bool
    trained_part_types: list[str]


def check_health() -> Health:
    try:
        with urllib.request.urlopen(f"{DEFAULT_URL}/api/tags", timeout=3) as r:
            names, running = [m["name"] for m in json.load(r)["models"]], True
    except OSError:
        names, running = [], False
    trained = [c for c in DEFECT_TYPES if (REPO / "models" / "patchcore" / f"{c}.pt").exists()]
    installed = VLM_MODEL in names
    return Health(ok=installed and bool(trained), ollama_running=running, vision_model_installed=installed,
                  trained_part_types=trained)


def create_app(service: InspectionService | None = None) -> FastAPI:
    service = service or InspectionService()
    app = FastAPI(title="Visual Inspection", description="Finds, outlines and names defects in photos of parts.")

    @app.get("/health")
    def health() -> Health:
        return check_health()

    # A plain "def", not "async def": FastAPI then runs this slow work in a side thread, and the
    # server can still answer /health in the meantime.
    @app.post("/inspect")
    def inspect(
        photo: Annotated[UploadFile, File(description="PNG or JPEG")],
        part_type: Annotated[PartType, Form()],
        use_agent: Annotated[bool, Form(description="Let the agent choose the steps (slower)")] = False,
    ) -> InspectionResponse:
        try:
            image = read_photo(photo.file.read(MAX_BYTES + 1))
            result = service.inspect(image, part_type.value, use_agent)
        except BadPhoto as e:
            raise HTTPException(422, str(e)) from e
        except OllamaError as e:
            raise HTTPException(503, str(e)) from e
        url = f"/results/{result.id}"
        return InspectionResponse(
            id=result.id, report=result.report, overlay_url=f"{url}/overlay.png", heatmap_url=f"{url}/heatmap.png"
        )

    @app.get("/results/{run_id}/{picture}")
    def picture(run_id: str, picture: Picture) -> FileResponse:
        path = service.results_dir / run_id / picture.value
        # Only our own ids, so nobody can ask for files outside the results folder.
        if not re.fullmatch(r"[0-9a-f]{32}", run_id) or not path.exists():
            raise HTTPException(404, "No such result")
        return FileResponse(path)

    return gr.mount_gradio_app(app, build_page(service), path="/")


app = create_app()
