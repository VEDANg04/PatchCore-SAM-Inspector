"""Train PatchCore per category and write the Phase 2 metrics table.

Run from the repo root:
    python eval/anomaly_eval.py                          # bottle, metal_nut, screw
    python eval/anomaly_eval.py --categories screw --coreset-ratio 0.01

What it does for each category:
    1. Builds the PatchCore memory bank from train/good (defect-free images only).
    2. Scores every test image: image score + 256x256 heatmap.
    3. Threshold-free metrics on the full test set: image AUROC, pixel AUROC, PRO (FPR <= 0.3).
    4. Splits the test set in half (stratified by defect type, fixed seed). On the "tune" half it
       picks the heatmap threshold with the best pixel F1 (and the image-score threshold with the
       best image F1). It reports F1 / IoU on the other, "held-out" half, so those numbers are not
       measured on the images the threshold was chosen on.
    5. Saves the model and thresholds to models/patchcore/<category>.pt.

Outputs: eval/results/anomaly_table.md and eval/results/anomaly_metrics.json.

Pausing and resuming: each category's metrics are saved to eval/results/categories/<category>.json
as soon as it finishes, and finished categories are skipped on the next run. If a category's
model (models/patchcore/<category>.pt) exists but its metrics don't, the model is loaded instead
of rebuilt, which skips the slow coreset step. Pass --retrain to rebuild everything.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from inspector.anomaly import PatchCoreDetector
from inspector.data import CATEGORIES, MVTecAD
from inspector.metrics import best_f1_threshold, f1_iou_at, image_auroc, pixel_auroc, pro_score

REPO = Path(__file__).resolve().parents[1]


def stratified_halves(defect_types: list[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into two halves with the same mix of defect types in each."""
    rng = np.random.default_rng(seed)
    tune, held = [], []
    for t in sorted(set(defect_types)):
        idx = np.array([i for i, d in enumerate(defect_types) if d == t])
        rng.shuffle(idx)
        cut = len(idx) // 2
        tune.extend(idx[:cut])
        held.extend(idx[cut:])
    return np.sort(tune), np.sort(held)


def evaluate_category(category: str, args: argparse.Namespace) -> dict:
    print(f"\n=== {category} ===")
    train = MVTecAD(category, "train", image_size=args.image_size)
    test = MVTecAD(category, "test", image_size=args.image_size)

    model_path = REPO / "models" / "patchcore" / f"{category}.pt"
    if model_path.exists() and not args.retrain:
        det = PatchCoreDetector.load(model_path, device=args.device)
        if det.config["coreset_ratio"] != args.coreset_ratio:
            raise SystemExit(
                f"{model_path} was built with coreset {det.config['coreset_ratio']}, not {args.coreset_ratio}. "
                "Pass --retrain to rebuild it."
            )
        train_s = None
        print(f"device={det.device}  loaded saved memory bank ({det.memory_bank_size} patches) from {model_path}")
    else:
        det = PatchCoreDetector(coreset_ratio=args.coreset_ratio, device=args.device)
        print(f"device={det.device}  train={len(train)}  test={len(test)}")
        t0 = time.perf_counter()
        loader = DataLoader(train, batch_size=args.batch_size, num_workers=args.num_workers)
        det.fit(batch["image"] for batch in loader)
        train_s = round(time.perf_counter() - t0, 1)
        print(f"memory bank: {det.memory_bank_size} patches, built in {train_s}s")

    scores, heatmaps, masks, labels, types = [], [], [], [], []
    t0 = time.perf_counter()
    for batch in DataLoader(test, batch_size=args.batch_size, num_workers=args.num_workers):
        out = det.predict(batch["image"])
        scores.append(out["scores"])
        heatmaps.append(out["heatmaps"])
        masks.append(batch["mask"][:, 0].numpy().astype(np.uint8))
        labels.extend(int(v) for v in batch["label"])
        types.extend(batch["defect_type"])
    infer_ms = (time.perf_counter() - t0) / len(test) * 1000
    scores = np.concatenate(scores)
    heatmaps = np.concatenate(heatmaps)
    masks = np.concatenate(masks)
    labels = np.array(labels)

    result = {
        "category": category,
        "device": str(det.device),
        "n_train": len(train),
        "n_test": len(test),
        "n_defective": int(labels.sum()),
        "memory_bank": det.memory_bank_size,
        "coreset_ratio": det.config["coreset_ratio"],
        "train_seconds": train_s,
        "infer_ms_per_image": round(infer_ms, 1),
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(masks, heatmaps),
        "pro": pro_score(masks, heatmaps),
    }

    tune, held = stratified_halves(types, args.seed)
    pix_t, pix_f1_tune = best_f1_threshold(masks[tune], heatmaps[tune])
    img_t, _ = best_f1_threshold(labels[tune], scores[tune])
    pix_held = f1_iou_at(masks[held], heatmaps[held], pix_t)
    img_held = f1_iou_at(labels[held], scores[held], img_t)
    result.update(
        {
            "pixel_threshold": pix_t,
            "pixel_f1_tune": pix_f1_tune,
            "pixel_f1_heldout": pix_held["f1"],
            "pixel_iou_heldout": pix_held["iou"],
            "image_threshold": img_t,
            "image_f1_heldout": img_held["f1"],
            "image_precision_heldout": img_held["precision"],
            "image_recall_heldout": img_held["recall"],
            # Per defect type (that type's images plus the good ones, full test set).
            "pixel_auroc_by_type": {
                t: pixel_auroc(masks[sel], heatmaps[sel])
                for t in sorted(set(types) - {"good"})
                for sel in [np.array([d in (t, "good") for d in types])]
            },
        }
    )

    det.image_threshold, det.pixel_threshold = img_t, pix_t
    det.save(model_path)
    print(
        f"image AUROC {result['image_auroc']:.3f}  pixel AUROC {result['pixel_auroc']:.3f}  "
        f"PRO {result['pro']:.3f}  held-out pixel F1 {pix_held['f1']:.3f} IoU {pix_held['iou']:.3f}"
    )
    return result


def write_table(results: list[dict], args: argparse.Namespace, out_dir: Path) -> Path:
    def pct(v: float) -> str:
        return f"{100 * v:.1f}"

    lines = [
        "# PatchCore results on MVTec AD",
        "",
        f"WideResNet50 (layer2+layer3), coreset {args.coreset_ratio:.0%}, images resized to "
        f"{args.image_size}x{args.image_size}, device `{results[0].get('device', '')}`. "
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `eval/anomaly_eval.py`.",
        "",
        "Threshold-free metrics use the full test set. Thresholds are tuned for best F1 on half "
        "of the test set (stratified by defect type) and F1/IoU are reported on the other half.",
        "",
        "| Category | Image AUROC | Pixel AUROC | PRO | Pixel threshold | Pixel F1 (held-out) | "
        "Pixel IoU (held-out) | Image F1 (held-out) | Build (s) | ms / image |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['category']} | {pct(r['image_auroc'])} | {pct(r['pixel_auroc'])} | {pct(r['pro'])} | "
            f"{r['pixel_threshold']:.2f} | {pct(r['pixel_f1_heldout'])} | {pct(r['pixel_iou_heldout'])} | "
            f"{pct(r['image_f1_heldout'])} | {r['train_seconds'] if r['train_seconds'] is not None else 'n/a'} | "
            f"{r['infer_ms_per_image']} |"
        )
    mean = {k: np.mean([r[k] for r in results]) for k in ("image_auroc", "pixel_auroc", "pro", "pixel_f1_heldout", "pixel_iou_heldout", "image_f1_heldout")}
    lines.append(
        f"| **mean** | {pct(mean['image_auroc'])} | {pct(mean['pixel_auroc'])} | {pct(mean['pro'])} | | "
        f"{pct(mean['pixel_f1_heldout'])} | {pct(mean['pixel_iou_heldout'])} | {pct(mean['image_f1_heldout'])} | | |"
    )
    lines += ["", "## Pixel AUROC by defect type", "", "| Category | Defect type | Pixel AUROC |", "|---|---|---|"]
    for r in results:
        for t, v in r["pixel_auroc_by_type"].items():
            lines.append(f"| {r['category']} | {t} | {pct(v)} |")
    path = out_dir / "anomaly_table.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    parser.add_argument("--coreset-ratio", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None, help="mps, cuda or cpu (default: fastest available)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retrain", action="store_true", help="rebuild models and metrics even if saved")
    parser.add_argument("--out", type=Path, default=REPO / "eval" / "results")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    per_cat = args.out / "categories"
    per_cat.mkdir(exist_ok=True)
    results = []
    for category in args.categories:
        done = per_cat / f"{category}.json"
        model_file = REPO / "models" / "patchcore" / f"{category}.pt"  # not in git, so a fresh copy must build it
        if done.exists() and model_file.exists() and not args.retrain:
            r = json.loads(done.read_text())
            if r.get("coreset_ratio") == args.coreset_ratio:
                print(f"\n=== {category} === already done, using {done}")
                results.append(r)
                continue
        r = evaluate_category(category, args)
        done.write_text(json.dumps(r, indent=2))
        results.append(r)

    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "python": platform.python_version(), "torch": torch.__version__}
    (args.out / "anomaly_metrics.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    table = write_table(results, args, args.out)
    print(f"\nWrote {table}")
    print(table.read_text())


if __name__ == "__main__":
    main()
