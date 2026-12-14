# Visual Inspection Agent

An AI system that inspects photos of industrial parts, finds defects, outlines them precisely and writes a structured inspection report: what is wrong, where it is, how severe it is and what to do.

Status: Phase 1 (data loading done). See [PLAN.md](PLAN.md) for the full roadmap.

## Pipeline (target)

```text
Image -> anomaly detection (PatchCore) -> heatmap -> candidate regions
      -> SAM 2 segmentation -> precise defect masks
      -> vision-language model (Qwen2.5-VL via Ollama) + tools
      -> validated JSON inspection report -> FastAPI / web UI
```

## Dataset

MVTec AD (industrial anomaly detection benchmark). Download it yourself from MVTec's site; it is licensed CC BY-NC-SA 4.0 (non-commercial) and is not stored in this repo.

Put each category in `data/mvtec_ad/<category>/` (for example `data/mvtec_ad/screw/train`, `.../test`, `.../ground_truth`).

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # makes `import inspector` work everywhere, including notebooks
pytest                      # unit tests (no dataset needed)
python scripts/check_data.py   # counts per defect type + example grids in results/
```

Load any test image with its mask and defect type in one line:

```python
from inspector.data import load_sample
sample = load_sample("screw", "test", 50)   # image, mask, label, defect_type, image_path
```
