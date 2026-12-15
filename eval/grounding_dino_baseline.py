"""Zero-shot baseline: Grounding DINO with defect text prompts, scored like PatchCore.

Grounding DINO is an open-vocabulary detector: give it an image and text such as
"scratch. crack. dent." and it returns boxes with a confidence score per box. It was never
trained on MVTec AD, so this measures how far a generic detector gets with no training at all.

To compare it with PatchCore on the same footing, its boxes are turned into a score map:
each pixel gets the highest score of any box covering it (0 if none). Then the same metrics run
as in eval/anomaly_eval.py: image AUROC (image score = best box score), pixel AUROC, PRO, and
held-out pixel F1 / IoU with a threshold tuned on the same half of the test set (same seed).

Run from the repo root (after eval/anomaly_eval.py, so the PatchCore numbers exist):
    python eval/grounding_dino_baseline.py
    python eval/grounding_dino_baseline.py --model IDEA-Research/grounding-dino-tiny --categories screw

Outputs: eval/results/categories/gdino_<category>.json and eval/results/baseline_comparison.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inspector.data import CATEGORIES, MVTecAD
from inspector.device import get_device
from inspector.metrics import best_f1_threshold, f1_iou_at, image_auroc, pixel_auroc, pro_score

REPO = Path(__file__).resolve().parents[1]

# Generic defect words, the same for every category. Using MVTec's own defect names per
# category would leak the answer key into the prompt, so they are deliberately not used.
DEFAULT_PROMPT = "scratch. crack. dent. hole. stain. broken part. defect."


def stratified_halves(defect_types: list[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Same split as eval/anomaly_eval.py (same function and seed), so both use the same images."""
    rng = np.random.default_rng(seed)
    tune, held = [], []
    for t in sorted(set(defect_types)):
        idx = np.array([i for i, d in enumerate(defect_types) if d == t])
        rng.shuffle(idx)
        cut = len(idx) // 2
        tune.extend(idx[:cut])
        held.extend(idx[cut:])
    return np.sort(tune), np.sort(held)


def boxes_to_score_map(boxes: np.ndarray, scores: np.ndarray, src_hw: tuple[int, int], size: int) -> np.ndarray:
    """Paint boxes (x0,y0,x1,y1 in source pixels) onto a size x size map, keeping the max score per pixel."""
    h, w = src_hw
    out = np.zeros((size, size), dtype=np.float32)
    for (x0, y0, x1, y1), s in zip(boxes, scores):
        c0, c1 = int(np.floor(x0 / w * size)), int(np.ceil(x1 / w * size))
        r0, r1 = int(np.floor(y0 / h * size)), int(np.ceil(y1 / h * size))
        region = out[max(r0, 0) : min(r1, size), max(c0, 0) : min(c1, size)]
        np.maximum(region, s, out=region)
    return out


def evaluate_category(category: str, model, processor, args: argparse.Namespace) -> dict:
    print(f"\n=== {category} ===")
    test = MVTecAD(category, "test", image_size=args.image_size)
    maps, masks, img_scores, labels, types = [], [], [], [], []
    kept_boxes, dropped_big = 0, 0
    t0 = time.perf_counter()
    for i, sample in enumerate(test.samples):
        image = Image.open(sample.image_path).convert("RGB")
        inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(args.device)
        with torch.no_grad():
            outputs = model(**inputs)
        det = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=args.box_threshold,
            text_threshold=args.box_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        boxes = det["boxes"].float().cpu().numpy().reshape(-1, 4)
        scores = det["scores"].float().cpu().numpy().ravel()
        # Grounding DINO often boxes the whole part ("defect" -> the bottle). Drop boxes that
        # cover more than max_box_frac of the image; they localize nothing.
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (image.size[0] * image.size[1])
        keep = area <= args.max_box_frac
        dropped_big += int((~keep).sum())
        boxes, scores = boxes[keep], scores[keep]
        kept_boxes += len(boxes)

        maps.append(boxes_to_score_map(boxes, scores, image.size[::-1], args.image_size))
        img_scores.append(float(scores.max()) if len(scores) else 0.0)
        masks.append(test[i]["mask"][0].numpy().astype(np.uint8))
        labels.append(sample.label)
        types.append(sample.defect_type)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(test)} images")
    infer_ms = (time.perf_counter() - t0) / len(test) * 1000

    maps, masks = np.stack(maps), np.stack(masks)
    labels, img_scores = np.array(labels), np.array(img_scores)
    tune, held = stratified_halves(types, args.seed)
    pix_t, _ = best_f1_threshold(masks[tune], maps[tune])
    img_t, _ = best_f1_threshold(labels[tune], img_scores[tune])
    pix_held = f1_iou_at(masks[held], maps[held], pix_t)
    result = {
        "category": category,
        "model": args.model,
        "prompt": args.prompt,
        "n_test": len(test),
        "boxes_kept": kept_boxes,
        "boxes_dropped_too_big": dropped_big,
        "infer_ms_per_image": round(infer_ms, 1),
        "image_auroc": image_auroc(labels, img_scores),
        "pixel_auroc": pixel_auroc(masks, maps),
        "pro": pro_score(masks, maps),
        "pixel_threshold": pix_t,
        "pixel_f1_heldout": pix_held["f1"],
        "pixel_iou_heldout": pix_held["iou"],
        "image_f1_heldout": f1_iou_at(labels[held], img_scores[held], img_t)["f1"],
    }
    print(
        f"image AUROC {result['image_auroc']:.3f}  pixel AUROC {result['pixel_auroc']:.3f}  "
        f"PRO {result['pro']:.3f}  held-out pixel F1 {pix_held['f1']:.3f}  "
        f"({kept_boxes} boxes kept, {dropped_big} whole-part boxes dropped)"
    )
    return result


def write_comparison(gdino: list[dict], out_dir: Path, args: argparse.Namespace) -> Path:
    patchcore = {}
    pc_dir = out_dir / "categories"
    for r in gdino:
        f = pc_dir / f"{r['category']}.json"
        if f.exists():
            patchcore[r["category"]] = json.loads(f.read_text())
    if not patchcore and (out_dir / "anomaly_metrics.json").exists():
        for r in json.loads((out_dir / "anomaly_metrics.json").read_text())["results"]:
            patchcore[r["category"]] = r

    def pct(v):
        return "n/a" if v is None else f"{100 * v:.1f}"

    keys = ("image_auroc", "pixel_auroc", "pro", "pixel_f1_heldout", "pixel_iou_heldout", "image_f1_heldout")
    lines = [
        "# PatchCore vs zero-shot Grounding DINO on MVTec AD",
        "",
        f"Grounding DINO: `{args.model}`, prompt `{args.prompt}`, box threshold {args.box_threshold}, "
        f"boxes larger than {args.max_box_frac:.0%} of the image dropped. Its boxes are painted into a score "
        "map (max box score per pixel) and scored with the same metrics and the same tune/held-out split "
        "as PatchCore.",
        "",
        "| Category | Method | Image AUROC | Pixel AUROC | PRO | Pixel F1 (held-out) | Pixel IoU (held-out) | "
        "Image F1 (held-out) | ms / image |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in gdino:
        pc = patchcore.get(r["category"])
        if pc:
            lines.append(
                f"| {r['category']} | PatchCore | " + " | ".join(pct(pc.get(k)) for k in keys)
                + f" | {pc.get('infer_ms_per_image', 'n/a')} |"
            )
        lines.append(
            f"| {r['category']} | Grounding DINO | " + " | ".join(pct(r[k]) for k in keys)
            + f" | {r['infer_ms_per_image']} |"
        )
    path = out_dir / "baseline_comparison.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    parser.add_argument("--model", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--box-threshold", type=float, default=0.05,
                        help="keep low: AUROC needs weak boxes too, the F1 threshold is tuned afterwards")
    parser.add_argument("--max-box-frac", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPO / "eval" / "results")
    args = parser.parse_args()
    args.device = torch.device(args.device) if args.device else get_device()

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model).to(args.device).eval()

    per_cat = args.out / "categories"
    per_cat.mkdir(parents=True, exist_ok=True)
    results = []
    for category in args.categories:
        r = evaluate_category(category, model, processor, args)
        (per_cat / f"gdino_{category}.json").write_text(json.dumps(r, indent=2))
        results.append(r)
    path = write_comparison(results, args.out, args)
    print(f"\nWrote {path}\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
