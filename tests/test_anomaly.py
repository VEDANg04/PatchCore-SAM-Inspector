"""Tests for heatmap post-processing, metrics, and a tiny PatchCore fit/predict (no downloads)."""

import numpy as np
import pytest
import torch

from inspector.anomaly import heatmap_to_mask, mask_to_regions
from inspector.metrics import best_f1_threshold, f1_iou_at, image_auroc, pixel_auroc, pro_score


def two_blob_heatmap() -> np.ndarray:
    h = np.zeros((64, 64), dtype=np.float32)
    h[10:20, 10:30] = 0.9  # big blob, 200 px
    h[40:43, 50:53] = 0.8  # small blob, 9 px
    h[45, 52] = 0.95  # a single stray hot pixel: its own 1 px region
    return h


def test_heatmap_to_mask_threshold_and_min_area():
    h = two_blob_heatmap()
    mask = heatmap_to_mask(h, 0.5)
    assert mask.dtype == np.uint8 and set(np.unique(mask)) == {0, 1}
    assert mask.sum() == 200 + 9 + 1
    assert heatmap_to_mask(h, 0.5, min_area=50).sum() == 200


def test_mask_to_regions_boxes_sorted_by_area():
    h = two_blob_heatmap()
    regions = mask_to_regions(heatmap_to_mask(h, 0.5), h)
    assert len(regions) == 3
    big = regions[0]
    assert big["box"] == (10, 10, 29, 19)  # (x0, y0, x1, y1), inclusive
    assert big["area"] == 200
    assert big["max_score"] == pytest.approx(0.9)
    assert regions[-1]["peak"] == (52, 45)


def test_mask_to_regions_empty():
    assert mask_to_regions(np.zeros((8, 8), np.uint8)) == []


def test_perfect_and_random_metrics():
    rng = np.random.default_rng(0)
    masks = np.zeros((4, 64, 64), np.uint8)
    masks[1, 0:20, 0:20] = 1
    masks[2, 30:60, 30:60] = 1
    masks[2, 5:25, 40:60] = 1  # second region in the same image
    perfect = masks.astype(np.float32) + rng.random(masks.shape).astype(np.float32) * 0.1
    assert pixel_auroc(masks, perfect) == pytest.approx(1.0)
    assert pro_score(masks, perfect) == pytest.approx(1.0, abs=0.01)
    noise = rng.random(masks.shape)
    assert 0.4 < pixel_auroc(masks, noise) < 0.6
    # Random scores: overlap ~= FPR, so the normalized area up to 0.3 is ~0.15.
    assert pro_score(masks, noise) == pytest.approx(0.15, abs=0.05)
    assert image_auroc([0, 1, 1, 0], [0.1, 0.8, 0.9, 0.2]) == 1.0


def test_pro_weights_small_regions_equally():
    masks = np.zeros((1, 40, 40), np.uint8)
    masks[0, 0:20, 0:20] = 1  # 400 px region, fully found
    masks[0, 30:32, 30:32] = 1  # 4 px region, missed
    rng = np.random.default_rng(0)
    heat = 0.5 + 0.1 * rng.random(masks.shape)  # normal pixels: 0.5-0.6
    heat[0, 0:20, 0:20] = 1.0  # found: hotter than every normal pixel
    heat[0, 30:32, 30:32] = 0.0  # missed: colder than every normal pixel
    assert pixel_auroc(masks, heat) > 0.98  # pixel AUROC barely notices the missed scratch
    assert pro_score(masks, heat) == pytest.approx(0.5, abs=0.02)  # PRO does


def test_best_f1_threshold_uses_strict_greater():
    targets = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    t, f1 = best_f1_threshold(targets, scores)
    assert f1 == pytest.approx(1.0)
    assert 0.3 <= t < 0.7
    assert f1_iou_at(targets, scores, t) == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "iou": 1.0}


def test_patchcore_fit_predict_save_load(tmp_path):
    pytest.importorskip("anomalib")
    from inspector.anomaly import PatchCoreDetector

    torch.manual_seed(0)
    det = PatchCoreDetector(backbone="resnet18", coreset_ratio=0.5, device="cpu", pre_trained=False)
    det.fit([torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)])
    assert det.memory_bank_size > 0
    images = torch.randn(3, 3, 64, 64)
    out = det.predict(images)
    assert out["scores"].shape == (3,) and out["heatmaps"].shape == (3, 64, 64)

    det.pixel_threshold, det.image_threshold = 1.5, 2.5
    det.save(tmp_path / "m.pt")
    loaded = PatchCoreDetector.load(tmp_path / "m.pt", device="cpu", pre_trained=False)
    assert loaded.pixel_threshold == 1.5 and loaded.memory_bank_size == det.memory_bank_size
    # With pre_trained=False the reloaded backbone is a new random network, so only the
    # memory bank round trip is checked here, not identical scores.
    assert torch.equal(loaded.model.memory_bank, det.model.memory_bank)
