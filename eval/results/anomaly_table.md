# PatchCore results on MVTec AD

WideResNet50 (layer2+layer3), coreset 10%, images resized to 256x256, device `mps`. Generated 2026-12-21 10:33 UTC by `eval/anomaly_eval.py`.

Threshold-free metrics use the full test set. Thresholds are tuned for best F1 on half of the test set (stratified by defect type) and F1/IoU are reported on the other half.

| Category | Image AUROC | Pixel AUROC | PRO | Pixel threshold | Pixel F1 (held-out) | Pixel IoU (held-out) | Image F1 (held-out) | Build (s) | ms / image |
|---|---|---|---|---|---|---|---|---|---|
| bottle | 100.0 | 98.5 | 94.3 | 37.25 | 72.8 | 57.2 | 100.0 | 640.4 | 106.5 |
| metal_nut | 99.8 | 98.7 | 94.1 | 38.34 | 83.8 | 72.1 | 100.0 | 856.0 | 96.8 |
| screw | 97.1 | 98.9 | 94.1 | 34.46 | 34.7 | 21.0 | 92.4 | 1759.4 | 139.2 |
| **mean** | 99.0 | 98.7 | 94.2 | | 63.8 | 50.1 | 97.5 | | |

## Pixel AUROC by defect type

| Category | Defect type | Pixel AUROC |
|---|---|---|
| bottle | broken_large | 99.2 |
| bottle | broken_small | 99.7 |
| bottle | contamination | 98.7 |
| metal_nut | bent | 99.6 |
| metal_nut | color | 99.0 |
| metal_nut | flip | 98.4 |
| metal_nut | scratch | 98.3 |
| screw | manipulated_front | 99.0 |
| screw | scratch_head | 99.6 |
| screw | scratch_neck | 99.9 |
| screw | thread_side | 98.0 |
| screw | thread_top | 99.6 |
