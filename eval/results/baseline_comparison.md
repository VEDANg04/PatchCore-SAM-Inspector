# PatchCore vs zero-shot Grounding DINO on MVTec AD

Grounding DINO: `IDEA-Research/grounding-dino-base`, prompt `scratch. crack. dent. hole. stain. broken part. defect.`, box threshold 0.05, boxes larger than 50% of the image dropped. Its boxes are painted into a score map (max box score per pixel) and scored with the same metrics and the same tune/held-out split as PatchCore.

| Category | Method | Image AUROC | Pixel AUROC | PRO | Pixel F1 (held-out) | Pixel IoU (held-out) | Image F1 (held-out) | ms / image |
|---|---|---|---|---|---|---|---|---|
| bottle | PatchCore | 100.0 | 98.5 | 94.3 | 72.8 | 57.2 | 100.0 | 106.5 |
| bottle | Grounding DINO | 63.8 | 79.3 | 39.8 | 21.9 | 12.3 | 86.5 | 962.6 |
| metal_nut | PatchCore | 99.8 | 98.7 | 94.1 | 83.8 | 72.1 | 100.0 | 96.8 |
| metal_nut | Grounding DINO | 51.6 | 70.5 | 48.1 | 35.4 | 21.5 | 84.0 | 943.3 |
| screw | PatchCore | 97.1 | 98.9 | 94.1 | 34.7 | 21.0 | 92.4 | 139.2 |
| screw | Grounding DINO | 57.8 | 81.1 | 45.4 | 0.4 | 0.2 | 85.3 | 1049.6 |
