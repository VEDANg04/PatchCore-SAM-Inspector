"""Tests for the results summary (runs no evaluation and needs no MLflow)."""

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("run_all", Path(__file__).parents[1] / "eval" / "run_all.py")
run_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_all)


def test_summary_from_partial_results(tmp_path):
    vlm = {
        "category": "screw",
        "accuracy_end_to_end": 0.426,
        "decisions_defective": {"reject": 3, "accept": 1},
        "decisions_good": {"accept": 2},
    }
    (tmp_path / "vlm_metrics.json").write_text(json.dumps({"results": [vlm]}))
    metrics = run_all.collect(tmp_path)
    assert metrics == {"screw": {"vlm_type_accuracy": 0.426, "defects_not_accepted": 0.75, "good_accepted": 1.0}}
    run_all.write_summary(metrics, tmp_path / "SUMMARY.md")
    text = (tmp_path / "SUMMARY.md").read_text()
    assert "| 42.6 |" in text and "AUROC)" not in text.split("|---", 1)[1]  # rows without data are left out


def test_saved_results_can_be_summarized():
    """Catches an evaluation script changing its output without run_all.py knowing."""
    metrics = run_all.collect()
    assert set(metrics) == {"bottle", "metal_nut", "screw"}
    for values in metrics.values():
        assert set(values) == set(run_all.ROWS) and all(0 <= v <= 1 for v in values.values())
