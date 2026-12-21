"""Tests for the report schema, the rules, the VLM client and the pipeline (no models, no Ollama)."""

import json

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from inspector.pipeline import Inspector, grid_region, mask_box, regrade
from inspector.schemas import (
    CATEGORY_SPECS,
    DEFECT_TYPES,
    Action,
    Decision,
    InspectionReport,
    Severity,
    decide,
    grade,
    possible_types,
    vlm_output_model,
)
from inspector.vlm import TYPE_HINTS, DefectDescriber, make_views


def answer(defect_type="scratch", confidence=0.9):
    return json.dumps(
        {"description": "a mark", "location_description": "top", "defect_type": defect_type, "confidence": confidence}
    )


class FakeDescriber(DefectDescriber):
    """Returns canned replies instead of calling Ollama."""

    def __init__(self, *replies):
        super().__init__(model="fake")
        self.replies, self.calls = list(replies), []

    def _chat(self, messages, schema):
        self.calls.append(messages[0]["content"])
        return self.replies.pop(0)


class FakeDetector:
    image_threshold, pixel_threshold = 10.0, 5.0

    def __init__(self, score, heatmap):
        self.out = {"scores": np.array([score]), "heatmaps": heatmap[None]}

    def predict(self, batch):
        assert batch.shape == (1, 3, 256, 256)
        return self.out


class FakeSam:
    def candidates(self, image, regions, shape, mode):
        return [(np.stack([r["mask"]] * 3), np.ones(3)) for r in regions]


def run(tmp_path, score, heatmap, *replies):
    Image.new("RGB", (512, 512), "gray").save(tmp_path / "part.png")
    inspector = Inspector("metal_nut", FakeDetector(score, heatmap), FakeSam(), FakeDescriber(*replies))
    return inspector.inspect(tmp_path / "part.png", tmp_path / "out")


def blob(value):
    heat = np.ones((256, 256), np.float32)
    heat[100:110, 20:40] = value
    return heat


def test_every_type_has_a_rule_and_a_hint():
    for category, types in DEFECT_TYPES.items():
        assert set(types) == set(CATEGORY_SPECS[category].rules) == set(TYPE_HINTS[category])


def test_rules():
    assert grade("metal_nut", "scratch", 0.01, 0.9)[:2] == (Severity.MINOR, Action.ACCEPT)
    assert grade("metal_nut", "scratch", 0.10, 0.9)[:2] == (Severity.MAJOR, Action.SCRAP)
    assert grade("metal_nut", "scratch", 0.01, 0.2)[1] == Action.MANUAL_REVIEW
    assert grade("metal_nut", "bent", 0.01, 0.9, weak_region=True)[1] == Action.MANUAL_REVIEW
    assert grade("metal_nut", "unknown", 0.01, 0.9)[1] == Action.MANUAL_REVIEW
    assert decide([], flagged=False) == Decision.ACCEPT
    assert decide([], flagged=True) == Decision.REVIEW


def test_vlm_may_only_use_names_of_its_category():
    model = vlm_output_model("metal_nut", 0.01)
    assert model.model_validate_json(answer("bent")).defect_type == "bent"
    with pytest.raises(ValidationError):
        model.model_validate_json(answer("thread_top"))


def test_measured_size_rules_out_types():
    assert possible_types("metal_nut", 0.48) == ("flip",)
    assert "flip" not in possible_types("metal_nut", 0.05)
    assert possible_types("bottle", 0.02) == ("broken_small", "contamination")
    assert possible_types("bottle", 0.12) == ("broken_large", "contamination")
    assert possible_types("screw", 0.5) == DEFECT_TYPES["screw"]


def test_retry_then_give_up():
    image = Image.new("RGB", (100, 100))
    describer = FakeDescriber("not json", answer())
    result, attempts = describer.describe(image, "metal_nut", (10, 10, 20, 20), 0.01)
    assert (result.defect_type, attempts) == ("scratch", 2)
    assert "not valid" not in describer.calls[0] and "not valid" in describer.calls[1]
    result, attempts = FakeDescriber("x", "x", "x").describe(image, "metal_nut", (10, 10, 20, 20), 0.01)
    assert (result.defect_type, result.confidence, attempts) == ("unknown", 0.0, 3)


@pytest.mark.parametrize("box", [(0, 0, 5, 5), (290, 190, 300, 200), (0, 0, 300, 200)])
def test_views_stay_inside_the_image(box):
    full, crop = make_views(Image.new("RGB", (300, 200)), box)
    assert crop.size == (448, 448) and max(full.size) <= 672


def test_box_helpers():
    mask = np.zeros((10, 10), bool)
    mask[2:4, 5:9] = True
    assert mask_box(mask) == (5, 2, 9, 4)
    assert grid_region((0, 0, 10, 10), (300, 300)).value == "top_left"
    assert grid_region((140, 290, 160, 300), (300, 300)).value == "bottom"


def test_report_for_a_defective_part(tmp_path):
    report = run(tmp_path, 20.0, blob(9), answer("bent"))
    (defect,) = report.defects
    assert report.decision == Decision.REJECT and defect.severity == Severity.CRITICAL
    box = defect.location.bbox
    assert (box.x_min, box.y_min, box.x_max, box.y_max) == (40, 200, 80, 220)  # scaled 256 -> 512
    assert defect.location.mask.area_px == 800
    assert Image.open(tmp_path / "out" / defect.location.mask.path).size == (512, 512)
    saved = InspectionReport.model_validate_json((tmp_path / "out" / "part.json").read_text())
    assert saved == report


def test_good_part_never_calls_the_vlm(tmp_path):
    report = run(tmp_path, 1.0, blob(9))
    assert report.defects == [] and report.decision == Decision.ACCEPT


def test_flagged_part_with_a_harmless_defect_is_reviewed_not_accepted(tmp_path):
    report = run(tmp_path, 20.0, blob(9), answer("scratch"))
    assert report.defects[0].recommended_action == Action.ACCEPT
    assert report.decision == Decision.REVIEW and "checked by a person" in report.decision_reason


def test_regrade_updates_an_old_verdict(tmp_path):
    report = run(tmp_path, 20.0, blob(9), answer("scratch"))
    old = {**report.model_dump(mode="json"), "decision": "accept", "decision_reason": "old rule"}
    assert regrade(old) == report


def test_flagged_part_without_a_clear_blob_goes_to_a_person(tmp_path):
    report = run(tmp_path, 20.0, blob(4), answer("bent"))
    assert report.decision == Decision.REVIEW
    assert report.defects[0].rule == "metal_nut.bent.weak_region"


def test_report_rejects_a_decision_that_breaks_the_rules(tmp_path):
    data = run(tmp_path, 20.0, blob(9), answer("bent")).model_dump()
    with pytest.raises(ValidationError):
        InspectionReport.model_validate({**data, "decision": "accept"})
