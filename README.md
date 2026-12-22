# PatchCore-SAM Inspector

[![tests](https://github.com/VEDANg04/PatchCore-SAM-Inspector/actions/workflows/tests.yml/badge.svg)](https://github.com/VEDANg04/PatchCore-SAM-Inspector/actions/workflows/tests.yml)

Give it a photo of an industrial part. It finds the defects, outlines them, and writes an inspection report: what is wrong, where it is, how severe it is and what to do. Everything runs on your own computer; no photo is sent to a cloud service.

![A bent metal nut going through the pipeline: photo, heatmap, outlines, verdict](docs/demo.gif)

It works on three kinds of parts from the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset: bottles, metal nuts and screws. It is a learning project, not a product for a real factory.

## How it works

```mermaid
flowchart LR
    photo[Photo] --> patchcore[PatchCore<br/>what looks unusual?]
    patchcore -->|nothing unusual| accept[Accept]
    patchcore -->|unusual areas| sam[SAM 2<br/>exact outline]
    sam --> vlm[Qwen2.5-VL<br/>what is it?]
    vlm --> rules[Written rules<br/>how bad is it?]
    rules --> report[Report:<br/>reject or review]
```

1. **PatchCore** has only seen good parts. It compares each patch of the photo with them and makes a heatmap of what looks different, so it needs no defect photos to build.
2. **SAM 2** turns the blurry heatmap areas into outlines.
3. **Qwen2.5-VL**, a vision-language model running in Ollama, looks at each outlined area, names the defect and describes it.
4. **Rules written in code** ([schemas.py](src/inspector/schemas.py)) decide the severity and the action from the defect type and its measured size. The language model never makes the final decision, and a part that PatchCore flags is never accepted automatically: it is rejected or sent to a person.

There is also an optional **agent**: a small language model that chooses which tools to call (compare with a good part, measure, describe, read the rules) before it proposes a decision. The same rules check that decision.

## Results

Percentages, measured on MVTec AD. The first two rows use the whole test set. The other rows use the half of the test set that was not used to choose thresholds and settings (183 photos: 141 defective, 42 good).

| | Bottle | Metal nut | Screw |
|---|---|---|---|
| Telling good from defective, PatchCore (image AUROC) | 100.0 | 99.8 | 97.1 |
| The same, zero-shot Grounding DINO as a baseline | 63.8 | 51.6 | 57.8 |
| Outline quality, PatchCore alone (pixel F1) | 72.8 | 83.8 | 34.7 |
| Outline quality, PatchCore + SAM 2 (pixel F1) | 76.3 | 93.0 | 35.4 |
| Defect named correctly | 68.8 | 70.8 | 42.6 |
| The same, always guessing the most common defect | 34.4 | 27.1 | 21.3 |
| Defective parts rejected or sent to a person | 100.0 | 100.0 | 90.2 |
| Good parts accepted | 100.0 | 100.0 | 85.7 |

AUROC is 50 for a coin flip and 100 for perfect. All tables are in [eval/results](eval/results), and [the write-up](docs/WRITEUP.md) explains what worked and what did not.

## Limitations

- **Screws are the weak spot.** Their defects are tiny. The outlines are poor, fewer than half of the defects get the right name, and 6 of the 61 defective screws were accepted because PatchCore did not flag them.
- **It only understands photos like the ones in the dataset.** A phone photo on another background will probably be flagged, even if the part is fine.
- **The severity rules are examples I made up**, not real factory standards.
- **The decision numbers are slightly optimistic.** The rule "never accept a flagged part" was added after seeing results on the same photos.
- **It is slow.** On a MacBook Air (M4, 16 GB) a good part takes a few seconds and a defective one roughly 20 to 75 seconds. The agent needs about 4 minutes.

## Try it

You need Python 3.12 or newer, [Ollama](https://ollama.com) and about 15 GB of free disk space. It was tested with Python 3.14 on an Apple Silicon Mac; the unit tests also run on Linux.

**1. Install**

```bash
git clone https://github.com/VEDANg04/PatchCore-SAM-Inspector.git
cd PatchCore-SAM-Inspector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
ollama pull qwen2.5vl:7b
ollama pull qwen3:4b     # only for the agent
```

**2. Get the photos.** Download `bottle`, `metal_nut` and `screw` from [MVTec's site](https://www.mvtec.com/company/research/datasets/mvtec-ad) and put them in `data/mvtec_ad/`, so that you have for example `data/mvtec_ad/screw/train`, `test` and `ground_truth`. Then check them:

```bash
python scripts/check_data.py
```

**3. Build the PatchCore models.** This takes about an hour on an M4 MacBook Air:

```bash
python eval/anomaly_eval.py
```

**4. Start the web page**, with the Ollama app open, and go to http://127.0.0.1:8000. The first inspection also downloads SAM 2.

```bash
uvicorn app.api:app
```

![The web page after inspecting a bent nut: a red Reject tag with a close-up of each defect](docs/web_page.jpg)

The same address serves an API, with documentation at `/docs`:

```bash
curl -F photo=@data/mvtec_ad/metal_nut/test/bent/000.png -F part_type=metal_nut http://127.0.0.1:8000/inspect
```

**With Docker** instead of step 4: `docker compose up --build`. Ollama still runs outside the container. A container cannot use a Mac's GPU, so this is slower on a Mac. GitHub checks that the container builds and shows the page; a full inspection inside it has not been tested.

## Tests and evaluation

```bash
pytest                    # quick tests; they need no photos, models or Ollama
python eval/run_all.py    # reruns the evaluations, writes eval/results/SUMMARY.md and logs to MLflow
```

GitHub Actions runs the tests and builds the Docker image on every push.

## What is where

| Folder | What is in it |
|---|---|
| [src/inspector](src/inspector) | The pipeline: PatchCore, SAM 2, vision model, rules, tools and agent |
| [app](app) | Web page and API |
| [eval](eval) | Evaluation scripts and their results |
| [tests](tests) | Unit tests |
| [docs](docs) | Write-up and pictures |
| [PLAN.md](PLAN.md) | The roadmap I followed |

## Credits

The photos are from MVTec AD (Bergmann et al., CVPR 2019), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only. The pictures in this repository that show them (`docs/`, `eval/results/figures/`) are adapted from it and fall under the same license. The dataset itself is not included.

Built with [Anomalib](https://github.com/open-edge-platform/anomalib), [SAM 2](https://github.com/facebookresearch/sam2), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [Ollama](https://ollama.com) and [FastAPI](https://fastapi.tiangolo.com).
