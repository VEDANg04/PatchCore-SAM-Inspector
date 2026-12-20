"""Tests for region proposals, SAM 2 mask picking, and the SAM 2 wrapper (no downloads)."""

import numpy as np
import pytest
from PIL import Image

from inspector.segment import Sam2Segmenter, mask_iou, pick_mask, propose_regions, refine, regions_to_mask


def square(y0, y1, x0, x1, size=64):
    m = np.zeros((size, size), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_propose_regions_above_threshold():
    heat = np.zeros((64, 64), np.float32)
    heat[10:20, 10:30] = 5
    heat[40:44, 40:44] = 9
    regions = propose_regions(heat, 4)
    assert [r["area"] for r in regions] == [200, 16]
    assert np.array_equal(regions_to_mask(regions, heat.shape), (heat > 4).astype(np.uint8))


def test_fallback_only_for_flagged_images():
    heat = np.ones((64, 64), np.float32)
    heat[30:34, 30:34] = 3  # faint: below the threshold of 4
    assert propose_regions(heat, 4) == []
    assert propose_regions(heat, 4, flagged=True, fallback_frac=None) == []
    (region,) = propose_regions(heat, 4, flagged=True)
    assert region["box"] == (30, 30, 33, 33)


def test_pick_mask_rules():
    blob = square(10, 20, 10, 20)
    tight, loose, whole_part = square(11, 19, 11, 19), square(8, 24, 8, 24), np.ones((64, 64), bool)
    cands, scores = np.stack([tight, loose, whole_part]), np.array([0.5, 0.8, 0.99])
    # The whole part scores best but is far bigger than the blob, so it is never used.
    assert np.array_equal(pick_mask(cands, scores, blob, "sam_score"), loose)
    assert np.array_equal(pick_mask(cands, scores, blob, "agreement"), tight)


def test_pick_mask_keeps_blob_when_nothing_fits():
    blob = square(10, 20, 10, 20)
    cands = np.stack([np.ones((64, 64), bool), square(50, 60, 50, 60), np.zeros((64, 64), bool)])
    assert np.array_equal(pick_mask(cands, np.ones(3), blob), blob)


def test_mask_iou():
    assert mask_iou(square(0, 10, 0, 10), square(0, 10, 5, 15)) == pytest.approx(50 / 150)
    assert mask_iou(np.zeros((4, 4)), np.zeros((4, 4))) == 0.0


@pytest.mark.parametrize("mode", ["box", "point", "box+point"])
def test_sam2_wrapper_shapes(mode):
    """Randomly initialised SAM 2: checks the plumbing, not the quality."""
    transformers = pytest.importorskip("transformers")
    from transformers.models.sam2.image_processing_sam2 import Sam2ImageProcessor

    model = transformers.Sam2Model(transformers.Sam2Config())
    sam = Sam2Segmenter(device="cpu", model=model, processor=transformers.Sam2Processor(Sam2ImageProcessor()))
    heat = np.zeros((128, 128), np.float32)
    heat[10:20, 10:30] = 5
    heat[40:50, 40:50] = 9
    regions = propose_regions(heat, 4)
    image = Image.new("RGB", (200, 300))
    cands = sam.candidates(image, regions, heat.shape, mode)
    assert len(cands) == 2
    assert cands[0][0].shape == (3, 128, 128) and cands[0][1].shape == (3,)
    assert refine(cands, regions, heat.shape).shape == (128, 128)
    assert sam.candidates(image, [], heat.shape, mode) == []
