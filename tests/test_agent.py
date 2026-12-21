"""Tests for the tools, the agent loop and the reference index (no models, no Ollama)."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspector.agent import MAX_STEPS, InspectionAgent
from inspector.pipeline import Inspector, LocatedPart, SuspiciousArea
from inspector.references import Match, ReferenceIndex
from inspector.schemas import MaskRef, Region, VLMDefectOutput
from inspector.tools import Toolbox


class FakeDescriber:
    model = "fake"

    def __init__(self, defect_type="bent"):
        self.defect_type, self.references = defect_type, []

    def describe(self, image, category, box, area_fraction, reference=None):
        self.references.append(reference)
        return VLMDefectOutput(
            location_description="tab", description="mark", defect_type=self.defect_type, confidence=0.9
        ), 1


class FakeReferences:
    def __init__(self, path):
        self.path = path

    def closest(self, image):
        return Match(Path(self.path), 0.9, 0.97)


@pytest.fixture
def setup(tmp_path):
    Image.new("RGB", (100, 100), "gray").save(tmp_path / "good.png")

    def make(score=20.0, n_areas=2, defect_type="bent"):
        inspector = Inspector("metal_nut", object(), object(), FakeDescriber(defect_type))
        mask = MaskRef(path="m.png", source="sam2", area_px=100, area_fraction=0.01)
        areas = [SuspiciousArea(i, (10, 10, 20, 20), Region.CENTER, mask, 9.0, False) for i in range(n_areas)]
        part = LocatedPart(tmp_path / "part.png", tmp_path, Image.new("RGB", (100, 100)), score, 10.0, areas)
        inspector.locate = lambda image_path, out_dir: part
        return inspector, part, FakeReferences(tmp_path / "good.png")

    return make


def call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def run_agent(setup_result, *replies):
    inspector, _, references = setup_result
    agent, replies = InspectionAgent(inspector, references), list(replies)
    agent._chat = lambda messages: replies.pop(0) if len(replies) > 1 else replies[0]
    return agent.run("x", "x")


def test_tools_return_errors_instead_of_crashing(setup):
    box = Toolbox(*setup())
    assert "error" in box.call("no_such_tool", {})
    assert "error" in box.call("measure_defect", {})
    assert "error" in box.call("measure_defect", {"defect_id": 7})
    assert box.call("measure_defect", {"defect_id": "0", "extra": 1})["width_px"] == 10


def test_reference_photo_is_passed_to_the_vision_model(setup):
    inspector, part, references = setup()
    box = Toolbox(inspector, part, references)
    box.call("compare_with_reference", {})
    box.call("describe_defect", {"defect_id": 0})
    box.call("describe_defect", {"defect_id": 0})  # answered from memory
    assert len(inspector.describer.references) == 1 and inspector.describer.references[0].size == (100, 100)


def test_agent_happy_path(setup, tmp_path):
    run = run_agent(
        setup(),
        call("compare_with_reference"),
        call("describe_defect", defect_id=0),
        call("describe_defect", defect_id=1),
        call("get_category_spec"),
        call("submit_decision", decision="reject", reason="bent"),
    )
    assert run.finished and run.first_decision_correct and len(run.steps) == 5
    assert run.report.decision.value == "reject" and run.report.models["agent"] == "qwen3:4b"
    assert json.loads((tmp_path / "part_trace.json").read_text())["finished"]


def test_agent_cannot_decide_before_looking_or_against_the_rules(setup):
    run = run_agent(
        setup(n_areas=1),
        call("submit_decision", decision="review", reason="?"),  # refused: nothing described yet
        call("describe_defect", defect_id=0),
        call("submit_decision", decision="review", reason="?"),  # sent back: a bent tab means reject
        call("submit_decision", decision="review", reason="?"),  # the rules win
    )
    assert run.proposals == ["review", "review"] and run.first_decision_correct is False
    assert run.report.decision.value == "reject"


def test_agent_that_only_talks_still_gives_a_complete_report(setup):
    run = run_agent(setup(), {"role": "assistant", "content": "Looks fine to me!"})
    assert not run.finished and len(run.steps) == MAX_STEPS
    assert len(run.report.defects) == 2 and run.report.decision.value == "reject"


def test_unflagged_part_needs_no_agent(setup):
    run = run_agent(setup(score=1.0, n_areas=0), None)
    assert run.steps == [] and run.report.decision.value == "accept"


def test_reference_index(tmp_path):
    folder = tmp_path / "data" / "bottle" / "train" / "good"
    folder.mkdir(parents=True)
    for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        Image.new("RGB", (8, 8), color).save(folder / f"{i}.png")
    calls = []

    def embed(images):
        calls.append(len(images))
        v = np.stack([np.asarray(im, np.float32).mean((0, 1)) for im in images])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    for _ in range(2):  # the second time the saved embeddings are used
        index = ReferenceIndex.for_category("bottle", embed, tmp_path / "data", tmp_path / "cache")
    assert calls == [3]
    match = index.closest(Image.new("RGB", (8, 8), (10, 200, 10)))
    assert match.path.name == "1.png" and match.similarity > 0.99
