"""Phase 3: does SAM 2 make PatchCore's defect masks better?

Run from the repo root (needs models/patchcore/*.pt from eval/anomaly_eval.py):
    python eval/segment_eval.py
    python eval/segment_eval.py --categories screw --model facebook/sam2.1-hiera-base-plus

Compares three masks with the ground truth, at 256x256 as in Phase 2:
    patchcore   heatmap > pixel threshold (the Phase 2 mask, the number to beat)
    fallback    the same, but a flagged image with no blob gets the area around its hottest pixel
    sam2        SAM 2 outlines, prompted from the regions of one of the two above
'fallback' is listed separately so that its gain is not credited to SAM 2.

The SAM 2 settings (prompt type, pick rule, fallback on/off) are chosen per category on the "tune"
half of the test set and reported on the "held-out" half: same split and seed as Phase 2.

Region overlap = the share of each true defect region that is covered, averaged over regions. It is
PRO at one operating point; a yes/no mask has no thresholds to sweep, so the PRO area does not apply.

Outputs: eval/results/segment_table.md, eval/results/segment_metrics.json and
eval/results/figures/segment_<category>.png
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader

from anomaly_eval import stratified_halves
from inspector.anomaly import PatchCoreDetector
from inspector.data import CATEGORIES, MVTecAD
from inspector.metrics import f1_iou_at
from inspector.segment import (
    DEFAULT_MODEL,
    PICK_RULES,
    PROMPT_MODES,
    Sam2Segmenter,
    propose_regions,
    refine,
    regions_to_mask,
)

REPO = Path(__file__).resolve().parents[1]
METHODS = ("patchcore", "fallback", "sam2")


def region_overlap(truth: np.ndarray, pred: np.ndarray) -> float:
    """Mean fraction of each ground-truth region that is covered by the prediction."""
    overlaps = []
    for t, p in zip(truth, pred):
        labeled, n = ndimage.label(t, structure=np.ones((3, 3)))
        overlaps += [float((p[labeled == i] > 0).mean()) for i in range(1, n + 1)]
    return float(np.mean(overlaps)) if overlaps else 0.0


def scores_for(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {**f1_iou_at(truth, pred, 0.5), "region_overlap": region_overlap(truth, pred)}


def evaluate_category(category: str, sam: Sam2Segmenter, args: argparse.Namespace) -> dict:
    print(f"\n=== {category} ===")
    det = PatchCoreDetector.load(REPO / "models" / "patchcore" / f"{category}.pt", device=args.device)
    test = MVTecAD(category, "test", image_size=256)
    heat, img_scores, truth = [], [], []
    for batch in DataLoader(test, batch_size=8):
        out = det.predict(batch["image"])
        heat.append(out["heatmaps"])
        img_scores.append(out["scores"])
        truth.append(batch["mask"][:, 0].numpy().astype(np.uint8))
    heat, img_scores, truth = np.concatenate(heat), np.concatenate(img_scores), np.concatenate(truth)
    shape = heat.shape[1:]

    # Every SAM 2 setting we try: (fallback on?, prompt mode, pick rule) -> one mask per image.
    configs = list(itertools.product((False, True), PROMPT_MODES, PICK_RULES))
    preds = {c: np.zeros_like(truth) for c in configs}
    base = {False: np.zeros_like(truth), True: np.zeros_like(truth)}
    seconds, prompted = 0.0, 0
    for i, sample in enumerate(test.samples):
        image = Image.open(sample.image_path).convert("RGB")
        embeddings, seen = None, {}
        for fallback in (False, True):
            regions = propose_regions(
                heat[i],
                det.pixel_threshold,
                flagged=img_scores[i] > det.image_threshold,
                fallback_frac=args.fallback_frac if fallback else None,
            )
            base[fallback][i] = regions_to_mask(regions, shape)
            if not regions:
                continue
            if embeddings is None:
                t0 = time.perf_counter()
                embeddings = sam.embed(image)
                prompted += 1
            for mode in PROMPT_MODES:
                key = (mode, tuple(r["box"] for r in regions))
                if key not in seen:
                    seen[key] = sam.candidates(image, regions, shape, mode, embeddings)
                for rule in PICK_RULES:
                    preds[(fallback, mode, rule)][i] = refine(seen[key], regions, shape, rule, args.max_growth)
        if embeddings is not None:
            seconds += time.perf_counter() - t0
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(test)} images")

    types = [s.defect_type for s in test.samples]
    tune, held = stratified_halves(types, args.seed)
    tune_iou = {c: f1_iou_at(truth[tune], preds[c][tune], 0.5)["iou"] for c in configs}
    best = max(configs, key=tune_iou.get)
    masks = {"patchcore": base[False], "fallback": base[True], "sam2": preds[best]}

    held_types = np.array(types)[held]
    result = {
        "category": category,
        "model": args.model,
        "chosen": {"fallback": best[0], "prompt": best[1], "pick": best[2]},
        "tune_iou_by_config": {f"fallback={c[0]}, {c[1]}, {c[2]}": v for c, v in tune_iou.items()},
        "sam_ms_per_prompted_image_all_settings": round(1000 * seconds / max(prompted, 1), 1),
        "heldout": {m: scores_for(truth[held], masks[m][held]) for m in METHODS},
        "heldout_iou_by_type": {
            t: {m: f1_iou_at(truth[held][held_types == t], masks[m][held][held_types == t], 0.5)["iou"] for m in METHODS}
            for t in sorted(set(types) - {"good"})
        },
        # Good parts should come out empty; count the ones that do not.
        "good_images_with_mask": {
            m: int(sum(masks[m][i].any() for i in held if types[i] == "good")) for m in METHODS
        },
        "n_good_heldout": int((held_types == "good").sum()),
    }
    for m in METHODS:
        r = result["heldout"][m]
        print(f"  {m:10} F1 {r['f1']:.3f}  IoU {r['iou']:.3f}  region overlap {r['region_overlap']:.3f}")
    print(f"  chosen on tune half: {result['chosen']}")
    if not args.no_figures:
        save_figure(category, test, heat, truth, masks, held, types, args.out / "figures")
    return result


def save_figure(category, test, heat, truth, masks, held, types, out_dir: Path) -> None:
    """One row per defect type (its first held-out image): original | heatmap | PatchCore | SAM 2 | truth."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [next(i for i in held if types[i] == t) for t in sorted(set(types) - {"good"})]
    titles = ["original", "heatmap", "PatchCore mask", "SAM 2 mask", "ground truth"]
    fig, axes = plt.subplots(len(rows), 5, figsize=(12, 2.5 * len(rows)), squeeze=False)
    for ax_row, i in zip(axes, rows):
        image = np.asarray(Image.open(test.samples[i].image_path).convert("RGB").resize((256, 256)))
        for ax, title in zip(ax_row, titles):
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == rows[0]:
                ax.set_title(title)
        ax_row[0].set_ylabel(types[i])
        ax_row[1].imshow(heat[i], cmap="jet", alpha=0.5, vmin=heat.min(), vmax=heat.max())
        for ax, m in zip(ax_row[2:], (masks["patchcore"][i], masks["sam2"][i], truth[i])):
            ax.imshow(np.ma.masked_equal(m, 0), cmap="autumn", alpha=0.6, vmin=0, vmax=1)
    fig.suptitle(category)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"segment_{category}.png", dpi=110)
    plt.close(fig)


def write_table(results: list[dict], args: argparse.Namespace) -> Path:
    def pct(v: float) -> str:
        return f"{100 * v:.1f}"

    lines = [
        "# SAM 2 mask refinement on MVTec AD",
        "",
        f"`{args.model}`, masks compared at 256x256. SAM 2 settings are chosen on the tune half of the test "
        "set; all numbers are from the held-out half. Generated by `eval/segment_eval.py`.",
        "",
        "`patchcore` is the Phase 2 mask. `fallback` adds the area around the hottest pixel when an image is "
        "flagged but no pixel passes the threshold. `sam2` is the SAM 2 outline.",
        "",
        "| Category | Mask | Precision | Recall | Pixel F1 | Pixel IoU | Region overlap | Good parts with a mask |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        for m in METHODS:
            h = r["heldout"][m]
            cells = " | ".join(pct(h[k]) for k in ("precision", "recall", "f1", "iou", "region_overlap"))
            lines.append(f"| {r['category']} | {m} | {cells} | {r['good_images_with_mask'][m]}/{r['n_good_heldout']} |")
    lines += ["", "## Chosen SAM 2 settings", "", "| Category | Fallback | Prompt | Pick rule |", "|---|---|---|---|"]
    for r in results:
        c = r["chosen"]
        lines.append(f"| {r['category']} | {'on' if c['fallback'] else 'off'} | {c['prompt']} | {c['pick']} |")
    lines += ["", "## Pixel IoU by defect type", "", "| Category | Defect type | patchcore | fallback | sam2 |", "|---|---|---|---|---|"]
    for r in results:
        for t, v in r["heldout_iou_by_type"].items():
            lines.append(f"| {r['category']} | {t} | " + " | ".join(pct(v[m]) for m in METHODS) + " |")
    path = args.out / "segment_table.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fallback-frac", type=float, default=0.8)
    parser.add_argument("--max-growth", type=float, default=4.0)
    parser.add_argument("--device", default=None, help="mps, cuda or cpu (default: fastest available)")
    parser.add_argument("--seed", type=int, default=0, help="keep 0 to match the Phase 2 split")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--out", type=Path, default=REPO / "eval" / "results")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    sam = Sam2Segmenter(args.model, device=args.device)
    results = [evaluate_category(c, sam, args) for c in args.categories]
    (args.out / "segment_metrics.json").write_text(json.dumps(results, indent=2))
    path = write_table(results, args)
    print(f"\nWrote {path}\n\n{path.read_text()}")


if __name__ == "__main__":
    main()
