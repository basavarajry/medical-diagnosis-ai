# Medical Diagnosis AI — Complete Project Guide (A to Z)

This document explains **why** you built this project, **what** it does, **how** every part fits together, and **what each file** in the repository is for. Use it as your portfolio reference, onboarding doc, or study guide.

> **Disclaimer:** This software is for **research and education only**. It is **not** a medical device and must not be used for real clinical diagnosis without validation, regulatory approval, and qualified clinicians.

---

## Table of contents

1. [Is the project “complete”?](#1-is-the-project-complete)
2. [Why you built this project](#2-why-you-built-this-project)
3. [What it is used for (real-world value)](#3-what-it-is-used-for-real-world-value)
4. [Technology stack (what you used and why)](#4-technology-stack-what-you-used-and-why)
5. [High-level architecture](#5-high-level-architecture)
6. [How the system works (end-to-end flow)](#6-how-the-system-works-end-to-end-flow)
7. [The dashboard (frontend) in detail](#7-the-dashboard-frontend-in-detail)
8. [Datasets (what, where, why)](#8-datasets-what-where-why)
9. [Machine learning models](#9-machine-learning-models)
10. [Training scripts](#10-training-scripts)
11. [API endpoints](#11-api-endpoints)
12. [Why Docker is included](#12-why-docker-is-included)
13. [AWS and production hooks](#13-aws-and-production-hooks)
14. [How to run (quick reference)](#14-how-to-run-quick-reference)
15. [Project folder tree](#15-project-folder-tree)
16. [Every file explained](#16-every-file-explained)
17. [What you can say in interviews / portfolio](#17-what-you-can-say-in-interviews--portfolio)

---

## 1. Is the project “complete”?

**Yes — as a full-stack AI application scaffold and demo system.** All planned phases (1–7) are implemented in code:

| Area | Status |
|------|--------|
| Backend API (FastAPI) | Done |
| Chest X-ray multi-label classifier | Done (train when NIH images are ready) |
| Brain MRI 4-class classifier | Done (you were training `train_mri_classifier.py`) |
| COVID-19 4-class chest classifier | Done |
| Grad-CAM explainability | Done |
| Segmentation (Mask R-CNN) | Done (demo / COCO-pretrained if not fine-tuned) |
| Radiology report generation (ViT + GPT-2) | Done (fallback text if not trained) |
| React dashboard | Done |
| Docker Compose | Done |
| Tests (`pytest`) | Done |
| Dataset download scripts | Done |

**What still depends on you (runtime, not code):**

- **Train models** so predictions are accurate (not random pretrained weights).
- **NIH chest images** (~40 GB) — download may take hours.
- **GPU** optional but speeds training greatly.
- **Clinical use** — explicitly out of scope without regulatory work.

---

## 2. Why you built this project

You built a **production-style AI medical imaging assistant** to learn and demonstrate how modern healthcare AI systems are structured — not just a single Jupyter notebook, but a **real application**:

1. **Multi-modality imaging** — Chest X-ray (2 tasks) + Brain MRI, matching how hospitals use different scanners and workflows.
2. **Explainable AI** — Grad-CAM heatmaps so users see *where* the model looked, not only a label.
3. **Beyond classification** — Segmentation (region highlighting) and report-style text generation for chest X-rays.
4. **Engineering best practices** — REST API, React UI, config via `.env`, Docker, tests, logging, audit trail, AWS stubs.
5. **Public datasets** — NIH, Kaggle MRI/COVID, Open-I — the same sources researchers use worldwide.

**In one sentence:**  
*You built an end-to-end pipeline from raw medical images → deep learning models → explainable predictions → a clinician-style web dashboard — the same shape as commercial radiology AI products, at portfolio scale.*

---

## 3. What it is used for (real-world value)

| Use case | How this project supports it |
|----------|------------------------------|
| **Second opinion / triage aid** | Flag possible findings (e.g. pneumonia, tumor type) for human review |
| **Teaching & research** | Experiment with architectures, metrics, and explainability |
| **Portfolio / interviews** | Shows full-stack ML + API + frontend + DevOps |
| **Prototype for a startup** | Base to add PACS integration, auth, HIPAA, model registry |
| **Dataset pipeline practice** | Download, layout, loaders, train/val split |

**What it is NOT (without extra work):** FDA-cleared software, HIPAA-compliant production deployment, or replacement for a radiologist.

---

## 4. Technology stack (what you used and why)

### Backend / ML

| Technology | Role in this project |
|------------|----------------------|
| **Python 3.10+** | Main language for ML and API |
| **PyTorch** | Deep learning (ResNet50, Mask R-CNN, training loops) |
| **torchvision** | Pretrained ResNet50, Mask R-CNN, transforms |
| **timm** | Optional vision backbones (extensibility) |
| **Albumentations** | Image augmentation for training |
| **FastAPI** | Fast, typed REST API with automatic OpenAPI docs |
| **Uvicorn** | ASGI server to run FastAPI |
| **Pydicom** | Read hospital DICOM files, normalize to arrays |
| **Pillow / OpenCV** | Image I/O and processing |
| **NumPy / Pandas** | Arrays and CSV metadata (NIH labels) |
| **scikit-learn** | Metrics helpers |
| **Hugging Face Transformers** | ViT encoder + GPT-2 for report generation |
| **NLTK** | BLEU score for report evaluation |
| **tqdm** | Training progress bars |
| **kagglehub** | Download Kaggle MRI and COVID datasets without manual unzip |
| **python-dotenv** | Load paths and secrets from `.env` |
| **SQLAlchemy** | Prepared for optional DB (audit / future) |
| **boto3** | AWS CloudWatch logging (optional) |
| **pytest / httpx** | Automated API and unit tests |

### Frontend

| Technology | Role |
|------------|------|
| **React 18** | Interactive UI components |
| **Vite** | Fast dev server and production build |
| **Material UI (MUI)** | Professional medical-dashboard look |
| **Axios** | HTTP calls to FastAPI |
| **React Router** | Page routing (dashboard at `/`) |

### DevOps

| Technology | Role |
|------------|------|
| **Docker** | Reproducible images for backend and frontend |
| **Docker Compose** | Run API + UI together with one command |
| **Nginx** | Serve built React app in production container |

---

## 5. High-level architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Browser — React Dashboard (Vite dev :5173 or Docker :80)       │
│  Upload image → select modality → view results                    │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTP (JSON + base64 images)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  FastAPI — backend/app/main.py + backend/api/routes.py          │
│  • /predict/xray   • /predict/mri   • /predict/covid            │
│  • /segment        • /generate_report   • /health                 │
└────────────────────────────┬────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
  ResNet50 (14-label      Mask R-CNN           ViT + GPT-2
  or 4-class softmax)     segmentation         report text
        │                    │                    │
        └──────── Grad-CAM explainability ───────┘
                             │
        ┌────────────────────┴────────────────────┐
        ▼                                         ▼
  Checkpoints (.pth)                      Audit SQLite + logs
  backend/checkpoints/                    data/audit.db, logs/
```

**Data flow:** User uploads PNG/JPEG/DICOM → API decodes to RGB 224×224 → model inference → JSON response with labels, scores, and base64 heatmap/overlay → dashboard renders cards.

---

## 6. How the system works (end-to-end flow)

1. **User** opens the dashboard and picks a **modality** (Chest X-ray, MRI, or COVID).
2. **User** uploads an image and clicks **Run analysis**.
3. **Frontend** (`frontend/src/services/api.js`) sends `multipart/form-data` to the correct endpoint.
4. **API** (`routes.py`) reads bytes, converts DICOM to grayscale→RGB if needed, runs the loaded model.
5. **Grad-CAM** (`utils/gradcam.py`) highlights important regions on the image.
6. **For chest only**, the dashboard also calls **segmentation** and **report** endpoints in parallel.
7. **Audit logger** records prediction metadata (who/when/what) for traceability.
8. **UI** shows probability bars, heatmap, mask overlay, and report text.

If checkpoints are missing, models still run using **ImageNet-pretrained** weights — predictions will look random until you train.

---

## 7. The dashboard (frontend) in detail

### Purpose

Give non-technical users (or clinicians in a demo) a **single place** to upload scans and see AI output without using curl or Python.

### Layout

| UI piece | File | What it does |
|----------|------|----------------|
| Top bar | `Navbar.jsx` | App title / branding |
| Left nav | `Sidebar.jsx` | Navigation (currently routes to dashboard) |
| Modality tabs | `ModalitySelector.jsx` | Switch **chest** \| **mri** \| **covid** |
| Upload zone | `ImageUploader.jsx` | Drag-and-drop or file picker |
| Run button | `Dashboard.jsx` | Triggers API calls |
| Results table/cards | `ClassificationResults.jsx` | Shows labels + probabilities (multi-label for chest, single class for MRI/COVID) |
| Heatmap | `GradCAMHeatmap.jsx` | Displays base64 Grad-CAM overlay |
| Segmentation | `SegmentationViewer.jsx` | Mask overlay (chest only) |
| Report | `ReportViewer.jsx` | Findings / impression text (chest only) |
| Loading | `LoadingSpinner.jsx` | Spinner during API calls |

### Modality behavior (`Dashboard.jsx`)

| Modality | API called | Extra features |
|----------|------------|----------------|
| **chest** | `POST /predict/xray` | Also `POST /segment` + `POST /generate_report` |
| **mri** | `POST /predict/mri` | Classification + Grad-CAM only |
| **covid** | `POST /predict/covid` | Classification + Grad-CAM only |

An info alert tells users that segmentation and reports are **chest-only** by design (those models were built for NIH chest workflow).

### Configuration

- Dev: Vite proxy or `VITE_API_URL=http://localhost:8000`
- Docker: built with `VITE_API_URL` pointing at backend service URL

---

## 8. Datasets (what, where, why)

Detailed download steps: **[DATASETS.md](./DATASETS.md)**

| Dataset | Folder | Modality | Task | Why used |
|---------|--------|----------|------|----------|
| **NIH ChestX-ray14** | `data/nih-chest-xrays/` | Chest X-ray | **Multi-label** — 14 diseases per image | Industry-standard benchmark; teaches multi-label BCE training |
| **Brain Tumor MRI** (Kaggle) | `data/brain-mri/` | MRI | **4 classes** — glioma, meningioma, pituitary, no tumor | Adds MRI modality; folder-based classification |
| **COVID-19 Radiography** (Kaggle) | `data/covid-radiography/` | Chest X-ray | **4 classes** — COVID, Normal, Viral Pneumonia, Lung Opacity | Pandemic imaging use case; separate from NIH labels |
| **Open-I** | `data/openi/` | Chest X-ray + text | **Report generation** | Pairs images with radiology report sentences |

### Expected folder layout

```
data/
├── nih-chest-xrays/
│   ├── Data_Entry_2017.csv
│   └── images/*.png
├── brain-mri/
│   ├── Training/{glioma,meningioma,pituitary,notumor}/
│   └── Testing/...
├── covid-radiography/
│   ├── COVID/images/
│   ├── Normal/images/
│   └── ...
└── openi/
    ├── images/
    └── reports.csv
```

### Download automation

| Script | Purpose |
|--------|---------|
| `scripts/download_datasets.py` | NIH CSV, NIH images (Hugging Face), orchestration |
| `scripts/download_brain_mri.py` | Kaggle brain MRI via `kagglehub` |
| `scripts/download_covid.py` | Kaggle COVID dataset |
| `scripts/parse_openi_reports.py` | Build `reports.csv` from Open-I XML |
| `scripts/setup_kaggle.ps1` | Help configure Kaggle API on Windows |

**Note:** Large datasets are **not in git** (see `.gitignore`). Paths in `.env` are relative to the **project root**; the backend resolves them correctly even when you run commands from `backend/`.

---

## 9. Machine learning models

| Model | Architecture | Loss | Output | Checkpoint file |
|-------|--------------|------|--------|-----------------|
| Chest classifier | ResNet50 + 14 sigmoid heads | `BCEWithLogitsLoss` | Multiple diseases per image | `classifier_best.pth` |
| MRI classifier | ResNet50 + 4 logits | `CrossEntropyLoss` | One tumor type | `mri_classifier_best.pth` |
| COVID classifier | ResNet50 + 4 logits | `CrossEntropyLoss` | One diagnosis class | `covid_classifier_best.pth` |
| Segmenter | Mask R-CNN (ResNet50-FPN) | Detection/segmentation losses | Masks + boxes | `segmenter_best.pth` |
| Report generator | ViT image encoder + GPT-2 decoder | Language modeling loss | Text report | `report_generator_best.pth` |

### Explainability

**Grad-CAM** (`utils/gradcam.py`) — Produces a heatmap over the input image showing which pixels influenced the top prediction. Critical for trust in medical AI demos.

### Metrics

| Script area | Metrics |
|-------------|---------|
| Chest | Macro ROC-AUC, Hamming accuracy (`utils/metrics.py`) |
| Segmentation | Dice, IoU (`utils/dice_metric.py`) |
| Reports | BLEU-1/2/4 (`utils/bleu_evaluator.py`) |

---

## 10. Training scripts

Run from `backend/` with venv active and `PYTHONPATH=.`:

| Script | Data needed | Output |
|--------|-------------|--------|
| `train_classifier.py` | NIH CSV + images | `classifier_best.pth` |
| `train_mri_classifier.py` | `data/brain-mri/` | `mri_classifier_best.pth` |
| `train_covid_classifier.py` | `data/covid-radiography/` | `covid_classifier_best.pth` |
| `train_segmenter.py` | Optional `data/segmentation/` (else synthetic) | `segmenter_best.pth` |
| `train_report_generator.py` | Open-I `reports.csv` (else synthetic) | `report_generator_best.pth` |

After training, **restart the API** so it loads new weights from `backend/checkpoints/`.

---

## 11. API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health check |
| POST | `/predict/xray` | 14-disease chest X-ray + Grad-CAM |
| POST | `/predict/mri` | Brain tumor type + Grad-CAM |
| POST | `/predict/covid` | COVID / Normal / Pneumonia / Lung opacity + Grad-CAM |
| POST | `/segment` | Instance segmentation overlay (chest workflow) |
| POST | `/generate_report` | Radiology-style text (chest workflow) |

Interactive docs: **http://localhost:8000/docs**

Optional header: `X-User-Id` for audit logging.

---

## 12. Why Docker is included

Docker answers: *“It works on my machine — will it work on yours or in the cloud?”*

| Benefit | How this project uses it |
|---------|---------------------------|
| **Reproducibility** | Same Python, PyTorch, and system libraries everywhere |
| **One-command demo** | `docker compose up --build` starts API + UI |
| **Deployment path** | Same images can run on AWS ECS, EC2, or a hospital VM |
| **Isolation** | ML dependencies don’t pollute the host OS |
| **GPU option** | `Dockerfile.backend` uses CUDA base image for NVIDIA GPUs |

### Files

| File | Role |
|------|------|
| `docker-compose.yml` | Defines `backend` and `frontend` services, ports, volumes for `data/` and `checkpoints/` |
| `docker/Dockerfile.backend` | PyTorch CUDA image + FastAPI on port 8000 |
| `docker/Dockerfile.frontend` | Build React with Node, serve with Nginx on port 80 |
| `docker/Dockerfile.api` | Alternate/alternate API image (if present) |
| `docker/nginx.conf` | SPA routing and static file serving |

**Volumes in Compose:** Mount `./data`, `./logs`, and `./backend/checkpoints` so training outside Docker still works inside containers.

---

## 13. AWS and production hooks

| Asset | Purpose |
|-------|---------|
| `aws/lambda_preprocess.py` | Example Lambda: DICOM uploaded to S3 → preprocess → store PNG |
| `utils/cloudwatch_logger.py` | Optional timing/metrics to CloudWatch |
| `utils/audit_logger.py` | SQLite audit trail of predictions (`data/audit.db`) |

These are **stubs/patterns** for a production roadmap — not a full deployed AWS stack.

---

## 14. How to run (quick reference)

See also: **`how to run.txt`** at project root.

```powershell
cd b:\Glowlogics\medical-diagnosis-ai
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Terminal 1 — API
cd backend
$env:PYTHONPATH = "."
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 — Dashboard
cd ..\frontend
npm install
npm run dev

# Train MRI (example)
cd ..\backend
python train_mri_classifier.py
```

**Docker:**

```bash
docker compose up --build
```

- API: http://localhost:8000  
- UI: http://localhost:80  

---

## 15. Project folder tree

```
medical-diagnosis-ai/
├── .env / .env.example          # Paths and settings
├── .gitignore
├── README.md                    # Technical readme (phases, API)
├── how to run.txt               # Short run commands
├── requirements.txt             # Python dependencies
├── docker-compose.yml
├── backend/                     # Python API + ML
├── frontend/                    # React dashboard
├── scripts/                     # Dataset download helpers
├── docs/                        # DATASETS.md, this guide
├── docker/                      # Dockerfiles + nginx
├── aws/                         # Lambda example
├── notebooks/                   # Placeholder for Jupyter EDA
├── data/                        # Datasets (local, not in git)
└── logs/                        # Training logs
```

---

## 16. Every file explained

Below is **every source/config file** in the repo (excluding `.venv`, `node_modules`, `__pycache__`, large `data/` image blobs, and generated `.pth` weights).

### Root

| File | Purpose |
|------|---------|
| `.env` | Your local paths (MRI, NIH, checkpoints) — not committed |
| `.env.example` | Template for all environment variables |
| `.gitignore` | Ignores venv, data, checkpoints, logs, node_modules |
| `README.md` | Main technical documentation and phase history |
| `how to run.txt` | Copy-paste commands for venv, API, frontend, training, Docker |
| `requirements.txt` | All Python packages for ML + API + tests |

### `docs/`

| File | Purpose |
|------|---------|
| `DATASETS.md` | Where to download each dataset and folder layout |
| `PROJECT_GUIDE.md` | This document — full A–Z explanation |

### `scripts/`

| File | Purpose |
|------|---------|
| `download_datasets.py` | Master downloader (NIH, Open-I, Kaggle flags) |
| `download_brain_mri.py` | Brain MRI via kagglehub → `data/brain-mri/` |
| `download_covid.py` | COVID dataset via kagglehub |
| `parse_openi_reports.py` | Parse Open-I XML into `reports.csv` |
| `setup_kaggle.ps1` | Windows helper for Kaggle API credentials |

### `docker/`

| File | Purpose |
|------|---------|
| `Dockerfile.backend` | CUDA PyTorch + FastAPI container |
| `Dockerfile.frontend` | Build React, serve with Nginx |
| `Dockerfile.api` | Alternate API image definition |
| `nginx.conf` | Nginx config for SPA and static assets |
| `docker-compose.yml` (root) | Orchestrates backend + frontend services |

### `aws/`

| File | Purpose |
|------|---------|
| `lambda_preprocess.py` | S3-triggered DICOM preprocessing example |
| `.gitkeep` | Keeps folder in git |

### `notebooks/`

| File | Purpose |
|------|---------|
| `.gitkeep` | Placeholder for future Jupyter notebooks (EDA, experiments) |

### `backend/app/` — FastAPI application

| File | Purpose |
|------|---------|
| `main.py` | App entry: CORS, lifespan, loads `.env`, mounts routes, `/health` |
| `services.py` | Lazy-loads classifiers, segmenter, report model (singleton pattern) |
| `state.py` | Global `app_state` — cached models, audit + CloudWatch loggers |
| `__init__.py` | Package marker |

### `backend/api/`

| File | Purpose |
|------|---------|
| `routes.py` | All REST endpoints: predict xray/mri/covid, segment, report |
| `__init__.py` | Package marker |

### `backend/configs/`

| File | Purpose |
|------|---------|
| `model_config.py` | Chest X-ray training paths, hyperparameters, `PROJECT_ROOT`, `resolve_project_path()` |
| `mri_config.py` | MRI training settings and checkpoint path |
| `covid_config.py` | COVID training settings |
| `datasets_config.py` | Central paths for all four datasets from `.env` |
| `segment_config.py` | Mask R-CNN paths and inference settings |
| `report_config.py` | ViT+GPT-2 report model paths |
| `__init__.py` | Package marker |

### `backend/models/`

| File | Purpose |
|------|---------|
| `classifier.py` | ResNet50 backbone + custom head; build/save/load checkpoint |
| `segmenter.py` | Mask R-CNN wrapper for lung/lesion-style masks |
| `report_generator.py` | Image encoder + text decoder for radiology reports |
| `__init__.py` | Package marker |

### `backend/preprocessing/`

| File | Purpose |
|------|---------|
| `dicom_loader.py` | Read DICOM, window/resize to tensor-ready numpy |
| `text_tokenizer.py` | Tokenize/detokenize report text for training |
| `__init__.py` | Package marker |

### `backend/utils/`

| File | Purpose |
|------|---------|
| `data_loader.py` | NIH ChestX-ray14 PyTorch Dataset + augmentations + DataLoaders |
| `mri_data_loader.py` | Brain MRI folder dataset (4 classes) |
| `covid_data_loader.py` | COVID folder dataset (4 classes) |
| `openi_data_loader.py` | Image–report pairs for report training |
| `inference.py` | Chest X-ray prediction class (`ChestXrayInference`) |
| `mri_inference.py` | MRI prediction wrapper |
| `covid_inference.py` | COVID prediction wrapper |
| `single_label_inference.py` | Shared softmax inference for MRI/COVID |
| `segmentation_inference.py` | Run segmenter, return mask + overlay base64 |
| `report_inference.py` | Generate report text from chest image |
| `gradcam.py` | Grad-CAM heatmap → base64 PNG |
| `metrics.py` | ROC-AUC, Hamming, training metrics |
| `dice_metric.py` | Dice/IoU for segmentation |
| `bleu_evaluator.py` | BLEU scores for generated reports |
| `audit_logger.py` | SQLite log of API predictions |
| `cloudwatch_logger.py` | Optional AWS CloudWatch timing logs |
| `__init__.py` | Package marker |

### `backend/` — training & tests

| File | Purpose |
|------|---------|
| `train_classifier.py` | Train NIH 14-label chest model |
| `train_mri_classifier.py` | Train brain MRI 4-class model |
| `train_covid_classifier.py` | Train COVID 4-class model |
| `train_segmenter.py` | Fine-tune or demo-train Mask R-CNN |
| `train_report_generator.py` | Train ViT+GPT-2 on Open-I reports |
| `pytest.ini` | Pytest configuration |
| `tests/test_health.py` | Health endpoint test |
| `tests/test_api.py` | General API tests |
| `tests/test_classifier.py` | Classifier unit tests |
| `tests/test_data_loader.py` | Dataset loader tests |
| `tests/test_dicom_loader.py` | DICOM preprocessing tests |
| `tests/test_gradcam.py` | Grad-CAM smoke tests |
| `tests/test_metrics.py` | Metric function tests |
| `tests/test_dice.py` | Dice metric tests |
| `tests/test_bleu.py` | BLEU evaluator tests |
| `tests/test_mri_covid_api.py` | MRI and COVID endpoint tests |
| `tests/__init__.py` | Test package |
| `checkpoints/.gitkeep` | Folder for `.pth` weights (weights gitignored) |

### `frontend/`

| File | Purpose |
|------|---------|
| `index.html` | HTML shell for Vite |
| `package.json` | npm dependencies and scripts |
| `package-lock.json` | Locked dependency versions |
| `vite.config.js` | Vite bundler config (dev server, proxy) |
| `.gitkeep` | Placeholder |
| `src/main.jsx` | React entry point — renders `App` |
| `src/App.jsx` | Router, layout with Navbar + Sidebar |
| `src/pages/Dashboard.jsx` | Main analysis page — upload, run, results |
| `src/components/Navbar.jsx` | Top navigation bar |
| `src/components/Sidebar.jsx` | Side navigation |
| `src/components/ModalitySelector.jsx` | Chest / MRI / COVID toggle |
| `src/components/ImageUploader.jsx` | File upload UI |
| `src/components/ClassificationResults.jsx` | Displays labels and probabilities |
| `src/components/GradCAMHeatmap.jsx` | Shows explainability heatmap |
| `src/components/SegmentationViewer.jsx` | Segmentation mask overlay |
| `src/components/ReportViewer.jsx` | Radiology report text panel |
| `src/components/LoadingSpinner.jsx` | Loading indicator |
| `src/services/api.js` | Axios wrappers for all backend endpoints |

### Runtime folders (not source code)

| Path | Purpose |
|------|---------|
| `data/` | All downloaded datasets |
| `logs/` | `train_*.log` files |
| `backend/checkpoints/*.pth` | Trained model weights |
| `.venv/` | Python virtual environment |

---

## 17. What you can say in interviews / portfolio

**Elevator pitch:**  
*“I built a full-stack medical imaging AI platform that classifies chest X-rays for 14 diseases, brain MRIs for tumor type, and COVID-era chest X-rays for four classes — with Grad-CAM explainability, optional segmentation and report generation, a React dashboard, FastAPI backend, Docker deployment, and automated dataset pipelines from NIH and Kaggle.”*

**Skills demonstrated:**

- Deep learning (PyTorch, transfer learning, multi-label vs single-label)
- Medical imaging (DICOM, preprocessing)
- MLOps basics (checkpoints, config, logging, tests)
- Full-stack (React + FastAPI)
- DevOps (Docker Compose)
- Responsible AI (disclaimers, explainability, audit log)

---

## Related documents

| Document | When to use it |
|----------|----------------|
| [README.md](../README.md) | API examples, phase list, metrics |
| [DATASETS.md](./DATASETS.md) | Download URLs and CSV formats |
| [how to run.txt](../how%20to%20run.txt) | Short terminal commands |

---

*Last updated: May 2026 — matches the Glowlogics `medical-diagnosis-ai` repository structure.*
