"""Tests for the web app (no models, no Ollama)."""

import io

import numpy as np
import pytest
from PIL import Image

from app.service import MIN_SIDE, BadPhoto, InspectionService, read_photo
from inspector.pipeline import Inspector
from inspector.schemas import VLMDefectOutput
from inspector.vlm import OllamaError


def png(size=(300, 200), color="gray") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class FakeDetector:
    image_threshold, pixel_threshold = 10.0, 5.0

    def predict(self, batch):
        """Dark photos count as defective."""
        heat = np.ones((256, 256), np.float32)
        heat[100:110, 20:40] = 9
        return {"scores": np.array([20.0 if float(batch.mean()) < 0 else 1.0]), "heatmaps": heat[None]}


class FakeSam:
    def candidates(self, image, regions, shape, mode):
        return [(np.stack([r["mask"]] * 3), np.ones(3)) for r in regions]


class FakeDescriber:
    model = "fake"

    def describe(self, *args):
        return VLMDefectOutput(location_description="tab", description="bent", defect_type="bent", confidence=0.9), 1


class BrokenDescriber(FakeDescriber):
    def describe(self, *args):
        raise OllamaError("Cannot reach Ollama")


def make_service(tmp_path, describer=None):
    return InspectionService(
        lambda category: Inspector(category, FakeDetector(), FakeSam(), describer or FakeDescriber()),
        results_dir=tmp_path,
    )


def test_read_photo_refuses_bad_files():
    assert read_photo(png()).size == (300, 200)
    for data in (b"not a photo", b"", png((MIN_SIDE - 1, 200))):
        with pytest.raises(BadPhoto):
            read_photo(data)


def test_service_draws_the_result(tmp_path):
    result = make_service(tmp_path).inspect(Image.new("RGB", (300, 200), "black"), "metal_nut")
    assert result.report.decision.value == "reject"
    assert result.overlay.size == result.heatmap.size == (300, 200)
    assert np.asarray(result.overlay).any()  # an outline was drawn on the black photo
    assert (tmp_path / result.id / "overlay.png").exists()


def test_service_good_part_and_unknown_part_type(tmp_path):
    service = make_service(tmp_path)
    assert service.inspect(Image.new("RGB", (300, 200), "white"), "metal_nut").report.decision.value == "accept"
    with pytest.raises(BadPhoto):
        service.inspect(Image.new("RGB", (300, 200)), "banana")


@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient

    from app.api import create_app

    return lambda describer=None: TestClient(create_app(make_service(tmp_path, describer)))


def test_api_inspect_and_pictures(client):
    c = client()
    r = c.post("/inspect", files={"photo": ("../../evil.png", png(color="black"))}, data={"part_type": "metal_nut"})
    assert r.status_code == 200 and r.json()["report"]["decision"] == "reject"
    for key in ("overlay_url", "heatmap_url"):
        assert c.get(r.json()[key]).headers["content-type"] == "image/png"
    assert c.get(f"/results/{r.json()['id']}/photo.json").status_code == 422
    assert c.get("/results/..%2F..%2Fmodels/overlay.png").status_code == 404
    assert r.json()["steps"] == []
    assert c.get("/health").status_code == 200


def test_page_and_samples(client):
    c = client()
    page = c.get("/")
    assert page.status_code == 200 and "https://" not in page.text  # nothing is loaded from the internet
    for sample in c.get("/samples").json():  # an empty list without the dataset
        assert c.get(sample["url"]).headers["content-type"] == "image/png"
    assert c.get("/samples/99").status_code == 404 and c.get("/samples/-1").status_code == 404


def test_api_explains_errors(client):
    c = client(BrokenDescriber())
    bad = c.post("/inspect", files={"photo": ("a.png", b"hello")}, data={"part_type": "metal_nut"})
    assert bad.status_code == 422 and "not a photo" in bad.json()["detail"]
    assert c.post("/inspect", files={"photo": ("a.png", png())}, data={"part_type": "banana"}).status_code == 422
    down = c.post("/inspect", files={"photo": ("a.png", png(color="black"))}, data={"part_type": "metal_nut"})
    assert down.status_code == 503 and "Ollama" in down.json()["detail"]
