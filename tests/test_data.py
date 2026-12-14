"""Tests for inspector.data.

Most tests build a tiny fake MVTec folder, so they run anywhere (including CI) without the real
dataset. The last test uses the real data in data/mvtec_ad/ and is skipped if it is not there.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from inspector.data import DEFAULT_ROOT, MVTecAD, denormalize, load_sample


def _png(path, size=(64, 48), value=128, mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = 3 if mode == "RGB" else 1
    arr = np.full((size[1], size[0], channels) if channels == 3 else (size[1], size[0]), value, np.uint8)
    Image.fromarray(arr, mode).save(path)


@pytest.fixture
def fake_root(tmp_path):
    cat = tmp_path / "widget"
    for i in range(3):
        _png(cat / "train" / "good" / f"{i:03d}.png")
    _png(cat / "test" / "good" / "000.png")
    _png(cat / "test" / "scratch" / "000.png", mode="L")  # grayscale like the screw category
    _png(cat / "test" / "scratch" / "001.png")
    # Masks: left half of the image is defect.
    for i in range(2):
        mask = np.zeros((48, 64), np.uint8)
        mask[:, :32] = 255
        p = cat / "ground_truth" / "scratch" / f"{i:03d}_mask.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask, "L").save(p)
    return tmp_path


def test_train_split_is_all_good(fake_root):
    ds = MVTecAD("widget", "train", root=fake_root)
    assert len(ds) == 3
    assert ds.counts() == {"good": 3}
    assert all(ds[i]["label"] == 0 for i in range(len(ds)))


def test_test_split_counts_and_types(fake_root):
    ds = MVTecAD("widget", "test", root=fake_root)
    assert ds.counts() == {"good": 1, "scratch": 2}
    assert ds.defect_types == ["good", "scratch"]
    assert ds.indices_of("scratch") == [1, 2]


def test_item_shapes_and_values(fake_root):
    ds = MVTecAD("widget", "test", root=fake_root, image_size=32)
    good, bad = ds[0], ds[1]
    assert good["image"].shape == (3, 32, 32)
    assert good["mask"].shape == (1, 32, 32)
    assert good["label"] == 0 and good["defect_type"] == "good"
    assert good["mask"].sum() == 0
    assert bad["label"] == 1 and bad["defect_type"] == "scratch"
    # Mask is strictly binary and covers about half of the image.
    assert set(bad["mask"].unique().tolist()) == {0.0, 1.0}
    assert bad["mask"].mean().item() == pytest.approx(0.5, abs=0.05)


def test_grayscale_image_becomes_three_channels(fake_root):
    ds = MVTecAD("widget", "test", root=fake_root, image_size=None)
    assert ds[1]["image"].shape == (3, 48, 64)


def test_normalize_off_gives_0_to_1_and_denormalize_inverts(fake_root):
    raw = MVTecAD("widget", "test", root=fake_root, normalize=False)[0]["image"]
    norm = MVTecAD("widget", "test", root=fake_root)[0]["image"]
    assert raw.min() >= 0 and raw.max() <= 1
    assert torch.allclose(denormalize(norm), raw, atol=1e-5)


def test_works_with_dataloader(fake_root):
    loader = torch.utils.data.DataLoader(MVTecAD("widget", "test", root=fake_root), batch_size=2)
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 3, 256, 256)
    assert batch["label"].tolist() == [0, 1]


def test_missing_category_gives_clear_error(fake_root):
    with pytest.raises(FileNotFoundError, match="Did you unpack"):
        MVTecAD("nope", "test", root=fake_root)


def test_bad_split_rejected(fake_root):
    with pytest.raises(ValueError):
        MVTecAD("widget", "val", root=fake_root)


@pytest.mark.skipif(not (DEFAULT_ROOT / "screw" / "test").is_dir(), reason="real MVTec data not present")
def test_real_data_one_liner():
    s = load_sample("screw", "test", 0)
    assert s["image"].shape == (3, 256, 256)
    assert s["mask"].shape == (1, 256, 256)
    assert s["label"] in (0, 1)
