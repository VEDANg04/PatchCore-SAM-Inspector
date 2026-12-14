"""Sanity check for the MVTec AD data.

Prints how many images each category has per defect type, checks that every defective test
image has a non-empty mask, and saves a grid (one example per defect type, mask in red) to
results/data_check_<category>.png.

Run from the repo root:  python scripts/check_data.py            (all three categories)
                         python scripts/check_data.py screw      (one category)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt

from inspector.data import CATEGORIES, MVTecAD, denormalize

OUT = Path(__file__).resolve().parents[1] / "results"


def check(category: str) -> bool:
    train = MVTecAD(category, "train")
    test = MVTecAD(category, "test")
    print(f"\n== {category} ==")
    print(f"train: {len(train)} images, all good: {set(train.counts()) == {'good'}}")
    print(f"test:  {len(test)} images")
    for name, n in test.counts().items():
        print(f"   {name:<20} {n}")

    empty = [
        test.samples[i].image_path.name
        for i in range(len(test))
        if test.samples[i].label == 1 and test[i]["mask"].sum() == 0
    ]
    if empty:
        print(f"WARNING: {len(empty)} defective images have an empty mask: {empty[:5]}")
    else:
        print("every defective test image has a non-empty mask")

    types = test.defect_types
    fig, axes = plt.subplots(1, len(types), figsize=(3 * len(types), 3.3))
    for ax, t in zip(axes, types):
        item = test[test.indices_of(t)[0]]
        ax.imshow(denormalize(item["image"]).permute(1, 2, 0).numpy())
        ax.imshow(item["mask"][0].numpy(), cmap="Reds", alpha=0.45 * item["mask"][0].numpy())
        ax.set_title(f"{t} (label {item['label']})", fontsize=9)
        ax.axis("off")
    fig.suptitle(category)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    path = OUT / f"data_check_{category}.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"saved {path.relative_to(OUT.parent)}")
    return not empty


if __name__ == "__main__":
    cats = sys.argv[1:] or CATEGORIES
    ok = all([check(c) for c in cats])
    sys.exit(0 if ok else 1)
