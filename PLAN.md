# Visual Inspection Agent: Project Plan

Goal: a portfolio-grade AI engineering project that combines computer vision, multimodal Gen AI, agents and production engineering.

Pace: about 8 phases over 8-10 weeks at 8-10 hours a week, alongside college. Each phase has three parts:
**Learn** (concepts to study first), **Build** (code to write) and **Done when** (a checkable finish line).
Commit to git at the end of every phase.

---

## Key design decision: why anomaly detection comes first

MVTec AD's training set contains **only defect-free images**. Defects appear only in the test set (with pixel masks).
So the first stage is not a normal object detector (YOLO needs labeled defects to train on). It is an
**unsupervised anomaly detector** (PatchCore): it learns what "normal" looks like and flags anything different.
The anomaly heatmap then gives us regions, SAM 2 outlines them, and the VLM explains them.
A zero-shot detector (Grounding DINO) is used as a baseline to compare against.

---

## Phase 0: Setup and foundations (week 1)

**Learn**
- Images as tensors: shape (C, H, W), normalization, RGB vs BGR
- PyTorch basics: tensors, `nn.Module`, devices (`mps` on your Apple Silicon Mac, `cuda` on Colab)
- CNN basics: convolution, feature maps, pretrained backbones (ResNet, WideResNet)
- OpenCV basics: read, resize, draw boxes and masks, connected components

**Build**
- Python 3.11 virtual environment, `requirements.txt`, project package `src/inspector/`
- `notebooks/00_basics.ipynb`: load an image, run a pretrained ResNet on `mps`, visualize feature maps
- Install Ollama models you will need later (`ollama pull qwen2.5vl:7b`), check that it runs

**Done when:** a pretrained model runs on your Mac's GPU (`mps`) and you can explain what a feature map is.

---

## Phase 1: Data and exploration (week 2)

**Learn**
- How anomaly-detection datasets are organized (train = good only; test = good + defect types; ground-truth masks)
- PyTorch `Dataset` / `DataLoader`, data augmentation (and why to augment carefully for anomaly detection)

**Build**
- Download MVTec AD; start with **3 categories** (suggested: `bottle`, `metal_nut`, `screw`, easy to hard)
- `src/inspector/data.py`: dataset class returning image, label, defect type and mask
- `notebooks/01_eda.ipynb`: counts per defect type, sample grid with masks overlaid, image sizes

**Done when:** you can load any test image with its mask and defect type in one line of code.

---

## Phase 2: Anomaly detection (weeks 3-4)

**Learn**
- PatchCore: patch features from a pretrained backbone, memory bank, coreset subsampling, nearest-neighbour distance as the anomaly score
- Metrics: image-level AUROC, pixel-level AUROC, PRO score; thresholds and why they matter
- Zero-shot detection with Grounding DINO (text prompt -> boxes) as a baseline

**Build**
- Train PatchCore with **Anomalib** per category (on your Mac or Colab)
- `src/inspector/anomaly.py`: image -> anomaly score + heatmap
- Heatmap -> threshold -> binary mask -> connected components -> candidate boxes
- Baseline: Grounding DINO with prompts like "scratch", "crack", "dent"; compare against PatchCore on the same test images
- `eval/anomaly_eval.py`: writes a metrics table per category

**Done when:** you have a results table (image AUROC, pixel AUROC) for 3 categories and a comparison against the zero-shot baseline.

---

## Phase 3: Precise segmentation with SAM 2 (week 5)

**Learn**
- Promptable segmentation: point and box prompts, multimask output, mask scores
- IoU and Dice for comparing masks

**Build**
- `src/inspector/segment.py`: candidate boxes / heatmap peaks -> SAM 2 prompts -> refined masks
- Measure: IoU of (PatchCore mask) vs (SAM 2-refined mask) against ground truth
- Notebook figure: original | heatmap | PatchCore mask | SAM 2 mask | ground truth

**Done when:** you know, with numbers, whether SAM 2 refinement improves the masks, and for which defect types it does not.

---

## Phase 4: Vision-language reasoning and structured output (week 6)

**Learn**
- How VLMs work at a high level: vision encoder + projector + LLM
- Prompting VLMs with crops vs full images; hallucination and how to limit it
- Structured output: JSON schemas, Pydantic models, validation and retries

**Build**
- `src/inspector/schemas.py`: Pydantic `InspectionReport` (defect type, location, severity, area, confidence, recommended action)
- `src/inspector/vlm.py`: Qwen2.5-VL via Ollama with JSON-schema-constrained output
- Eval: does the VLM's defect type match MVTec's defect label? Report accuracy per category

**Done when:** every report validates against the schema, and you have a defect-type accuracy number.

---

## Phase 5: Agent with tools (week 7)

**Learn**
- Tool / function calling: how a model decides to call a tool, and how you return results to it
- Agent loops: plan -> call tool -> observe -> answer; stopping conditions
- Image embeddings (CLIP or DINOv2) and vector search with FAISS (same idea as your notes-qa RAG)

**Build** tools in `src/inspector/tools.py`:
- `measure_defect(mask)`: area, bounding box, position on the part
- `compare_with_reference(image)`: retrieves the most similar defect-free image via DINOv2 embeddings + FAISS
- `get_category_spec(category)`: acceptance rules (e.g. "any crack = reject")
- `src/inspector/agent.py`: a plain-Python agent loop first; optionally rebuild it with LangGraph afterwards to compare

**Done when:** for a test image, the agent calls the right tools and returns a validated report with an accept/reject decision.

---

## Phase 6: Serving and user interface (week 8)

**Learn**
- FastAPI: file uploads, response models, background tasks
- Docker: images, layers, multi-stage builds, docker compose

**Build**
- `app/api.py`: `POST /inspect` (image -> report + mask overlay), `GET /health`
- `app/ui.py`: Gradio or Streamlit UI (upload, see heatmap + masks + report)
- `Dockerfile` + `docker-compose.yml` (API + UI; Ollama on the host)

**Done when:** `docker compose up` gives you a working web demo.

---

## Phase 7: Testing, evaluation and CI (week 9)

**Learn**
- Unit vs integration tests; mocking slow models
- Experiment tracking (MLflow) and reproducible evaluation

**Build**
- pytest tests for data loading, mask post-processing, schemas, tools and the API (VLM mocked)
- GitHub Actions workflow running the tests on every push
- `eval/run_all.py`: one command that produces the full results table, logged to MLflow

**Done when:** CI is green and one command reproduces every number in the README.

---

## Phase 8: Polish and portfolio (week 10)

**Build**
- README: architecture diagram, results tables, demo GIF, setup steps, limitations
- Write-up of what worked and what did not (interviewers love this)
- Resume bullets with your **measured** numbers; push to GitHub, pin the repo

**Stretch goals (optional, later)**
- Fine-tune YOLO on defect boxes made from the test masks (proper train/test split) and compare with PatchCore
- LoRA fine-tune a small VLM on defect descriptions
- Add a second dataset (e.g. VisA) to show generalization

---

## Technologies

| Area | What you will learn and use |
|---|---|
| Core | Python 3.11, PyTorch (MPS on Mac, CUDA on Colab), NumPy, OpenCV, Pillow |
| Computer vision | Pretrained CNN backbones, PatchCore via Anomalib, Grounding DINO (zero-shot detection), SAM 2 (segmentation), DINOv2 / CLIP embeddings |
| Gen AI | Qwen2.5-VL (vision-language model) via Ollama, prompt design, JSON-schema structured output, tool calling, agent loops, optional LangGraph |
| Retrieval | FAISS vector search over image embeddings |
| Data and validation | MVTec AD, PyTorch Dataset/DataLoader, Pydantic |
| Evaluation | AUROC, PRO, IoU / Dice, classification accuracy, MLflow |
| Serving | FastAPI, Gradio or Streamlit, Docker, docker compose |
| Engineering | Git, pytest, GitHub Actions CI, Jupyter, Hugging Face Hub (model downloads) |
| Compute | Your Mac for inference and most training; Google Colab or Kaggle GPUs if PatchCore or SAM 2 is too slow |

## Folder structure

```text
visual-inspection-agent/
├── PLAN.md            this roadmap
├── README.md          project overview (grows as you build)
├── src/inspector/     the Python package: data, anomaly, segment, vlm, tools, agent, schemas
├── app/               FastAPI service and web UI
├── notebooks/         learning and exploration notebooks, one per phase
├── eval/              evaluation scripts and results
├── tests/             pytest tests
├── data/              MVTec AD (git-ignored)
└── docs/              diagrams, demo GIF, write-up
```
