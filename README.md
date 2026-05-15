# Medical Diagnosis AI

Production-oriented AI assistant for **chest X-ray** multi-label classification and **MRI** abnormality workflows. This repository is built in phases; **Phase 1** covers project scaffolding, FastAPI bootstrap, DICOM preprocessing, and the NIH ChestX-ray14 data pipeline.

## Project structure

```
medical-diagnosis-ai/
├── backend/
│   ├── app/              # FastAPI application
│   ├── api/              # API routes (later phases)
│   ├── models/           # Model definitions (Phase 2+)
│   ├── preprocessing/    # DICOM & image preprocessing
│   ├── utils/            # Datasets, helpers
│   ├── checkpoints/      # Saved weights
│   └── tests/
├── frontend/             # React dashboard (Phase 6)
├── notebooks/            # EDA & training notebooks
├── aws/                  # AWS deployment assets
├── data/                 # Local datasets (not committed)
├── docker/
├── logs/
├── requirements.txt
└── docker-compose.yml
```

## Prerequisites

- **Python 3.10+** (3.11 recommended)
- **Git**
- Optional: **Docker** & **Docker Compose** for containerized runs

## Setup

### 1. Clone and enter the project

```bash
cd medical-diagnosis-ai
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Install PyTorch with CUDA only if you have a GPU — see [pytorch.org](https://pytorch.org/get-started/locally/) for the wheel matching your CUDA version.

### 4. Environment configuration

```bash
copy .env.example .env    # Windows
# cp .env.example .env    # macOS / Linux
```

Edit `.env` and set paths to your NIH ChestX-ray14 files when ready:

| Variable | Description |
|----------|-------------|
| `CHEST_XRAY_CSV` | Path to `Data_Entry_2017.csv` |
| `CHEST_XRAY_IMAGES_DIR` | Folder containing PNG images |
| `LOG_LEVEL` | e.g. `INFO`, `DEBUG` |
| `API_PORT` | Default `8000` |

### 5. Datasets

This project supports four datasets (download separately — not in git):

| Dataset | Purpose | ~Size |
|---------|---------|-------|
| **NIH ChestX-ray14** | Multi-label chest X-ray training | 112k images, 14 diseases |
| **Brain Tumor MRI** (Kaggle) | MRI tumor-type classification | ~7k MRI |
| **COVID-19 Radiography** (Kaggle) | 4-class chest X-ray | ~21k images |
| **Open-I** | X-rays + radiology reports | ~7k+ studies |

**Full download paths, folder layout, Kaggle commands, and CSV formats:**  
→ **[docs/DATASETS.md](docs/DATASETS.md)**

Quick NIH setup:

1. Download [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC).
2. Place `Data_Entry_2017.csv` and PNGs under `data/nih-chest-xrays/`.

## Running the API

From the **project root**, with the virtual environment active:

```bash
cd backend
set PYTHONPATH=.          # Windows CMD
# $env:PYTHONPATH="."     # Windows PowerShell
# export PYTHONPATH=.    # macOS / Linux

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)

Expected response:

```json
{"status": "healthy"}
```

### Docker (optional)

```bash
docker compose up --build
```

## Phase 1 components

| Component | Path | Purpose |
|-----------|------|---------|
| FastAPI app | `backend/app/main.py` | Health check & app bootstrap |
| DICOM loader | `backend/preprocessing/dicom_loader.py` | Load, normalize, resize DICOM → `numpy` |
| ChestX-ray14 dataset | `backend/utils/data_loader.py` | Multi-label PyTorch `Dataset` + augmentations |

### Example: DICOM preprocessing

```python
from preprocessing.dicom_loader import preprocess_dicom_to_array, load_dicom_metadata

array = preprocess_dicom_to_array("path/to/scan.dcm", target_size=(224, 224))
meta = load_dicom_metadata("path/to/scan.dcm")
```

### Example: ChestX-ray14 DataLoader

```python
from utils.data_loader import ChestXray14Dataset, create_chest_xray_dataloaders, get_train_transforms

dataset = ChestXray14Dataset(
    csv_path="data/nih-chest-xrays/Data_Entry_2017.csv",
    images_dir="data/nih-chest-xrays/images",
    transform=get_train_transforms(224),
)
image_tensor, label_tensor = dataset[0]

train_loader, val_loader = create_chest_xray_dataloaders(
    csv_path="data/nih-chest-xrays/Data_Entry_2017.csv",
    images_dir="data/nih-chest-xrays/images",
    batch_size=32,
)
```

## Tests

```bash
cd backend
pytest -v
```

---

## Phase 2 — Multi-label chest X-ray classification

ResNet50 (ImageNet pretrained) with a 14-class multi-label head, trained with `BCEWithLogitsLoss` on NIH ChestX-ray14.

### Dataset structure

```
data/nih-chest-xrays/
├── Data_Entry_2017.csv      # columns: Image Index, Finding Labels
└── images/
    ├── 00000001_000.png
    ├── 00000001_001.png
    └── ...
```

- **Image Index** must match PNG filenames under `images/`.
- **Finding Labels** are pipe-separated (e.g. `Pneumonia|Effusion`) or `No Finding`.
- Configure paths in `.env`:

```env
CHEST_XRAY_CSV=./data/nih-chest-xrays/Data_Entry_2017.csv
CHEST_XRAY_IMAGES_DIR=./data/nih-chest-xrays/images
```

### Training

From the project root (virtualenv active):

```powershell
cd backend
$env:PYTHONPATH = "."
python train_classifier.py
```

| Setting | Default | Env override |
|---------|---------|--------------|
| Epochs | 10 | `EPOCHS` |
| Batch size | 16 | `BATCH_SIZE` |
| Learning rate | 1e-4 | `LEARNING_RATE` |
| Checkpoint | `backend/checkpoints/classifier_best.pth` | `CLASSIFIER_CHECKPOINT_PATH` |
| Device | CUDA if available | `DEVICE=cuda` / `cpu` |

Training logs: `logs/train_classifier.log`. Best weights are saved when validation **macro ROC-AUC** improves (falls back to lowest val loss if AUC is undefined). **Early stopping** monitors validation loss (patience `5`).

Default hyperparameters live in `backend/configs/model_config.py`.

### Inference

After training, run predictions from Python:

```python
from utils.inference import ChestXrayInference, predict_image

# One-liner
result = predict_image("data/nih-chest-xrays/images/00000001_000.png")
print(result["predicted_labels"])
print(result["probabilities"])

# Reusable predictor (threshold default 0.5)
predictor = ChestXrayInference()  # loads backend/checkpoints/classifier_best.pth
out = predictor.predict("path/to/xray.png")
print(out.probabilities, out.confidence_scores)
```

Returns:

- **probabilities** — per-disease sigmoid scores in `[0, 1]`
- **predicted_labels** — labels with probability ≥ `0.5` (override via `PREDICTION_THRESHOLD`)
- **confidence_scores** — `p` for positive calls, `1 - p` otherwise

### Phase 2 components

| Component | Path |
|-----------|------|
| ResNet50 classifier | `backend/models/classifier.py` |
| Training script | `backend/train_classifier.py` |
| Metrics | `backend/utils/metrics.py` |
| Inference | `backend/utils/inference.py` |
| Config | `backend/configs/model_config.py` |

---

---

## Architecture

```
┌─────────────┐     REST      ┌──────────────────────────────────────┐
│ React (Vite)│ ────────────► │ FastAPI (backend/app/main.py)        │
│  Dashboard  │               │  POST /predict/xray  + Grad-CAM      │
└─────────────┘               │  POST /segment       + Mask R-CNN    │
                              │  POST /generate_report (ViT + GPT-2) │
                              └──────────┬───────────────────────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    ▼                    ▼                    ▼
             ResNet50 clf         Mask R-CNN seg      Report generator
                    │                    │                    │
             SQLite audit          S3 Lambda DICOM      CloudWatch logs
```

## API usage

Start the API (`cd backend`, `PYTHONPATH=.`, `uvicorn app.main:app --reload`).

### `POST /predict/xray`

Upload DICOM, PNG, or JPEG.

```bash
curl -X POST http://localhost:8000/predict/xray \
  -H "X-User-Id: clinician-1" \
  -F "file=@chest.png"
```

Response:

```json
{
  "probabilities": { "Pneumonia": 0.82, "Effusion": 0.31 },
  "predicted_labels": ["Pneumonia"],
  "confidence_scores": { "Pneumonia": 0.82 },
  "gradcam_heatmap": "<base64 PNG>",
  "filename": "chest.png"
}
```

### `POST /segment`

```bash
curl -X POST http://localhost:8000/segment -F "file=@chest.png"
```

Returns `segmentation_mask`, `overlay_image` (base64), `dice_confidence`.

### `POST /predict/mri`

Brain tumor type: `glioma`, `meningioma`, `pituitary`, `notumor`.

```bash
curl -X POST http://localhost:8000/predict/mri -F "file=@mri_slice.png"
```

### `POST /predict/covid`

Classes: `COVID`, `Normal`, `Viral Pneumonia`, `Lung_Opacity`.

```bash
curl -X POST http://localhost:8000/predict/covid -F "file=@chest.png"
```

### `POST /generate_report`

```bash
curl -X POST http://localhost:8000/generate_report -F "file=@chest.png"
```

Returns `findings`, `impression`, `report_text` (chest X-ray workflow).

### Train MRI and COVID models

```powershell
cd backend
$env:PYTHONPATH = "."
python train_mri_classifier.py    # uses data/brain-mri/
python train_covid_classifier.py  # uses data/covid-radiography/
```

Checkpoints: `mri_classifier_best.pth`, `covid_classifier_best.pth`. Restart API after training.

The dashboard **modality selector** routes uploads to `/predict/xray`, `/predict/mri`, or `/predict/covid`.

## Training (all models)

| Script | Output checkpoint |
|--------|-------------------|
| `python train_classifier.py` | `backend/checkpoints/classifier_best.pth` |
| `python train_segmenter.py` | `backend/checkpoints/segmenter_best.pth` |
| `python train_report_generator.py` | `backend/checkpoints/report_generator_best.pth` |

Segmenter uses **synthetic masks** when `data/segmentation/` is empty. Report trainer uses **synthetic samples** when Open-I CSV is missing.

## Frontend usage

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 — upload an image and run **full analysis** (classification, Grad-CAM, segmentation, report).

Set `VITE_API_URL=http://localhost:8000` in `frontend/.env` if needed.

### Screenshots

<!-- Add dashboard screenshot here -->
![Dashboard placeholder](docs/screenshots/dashboard.png)

## Docker

```bash
docker compose up --build
```

- Backend: http://localhost:8000  
- Frontend: http://localhost:80  

GPU: use `docker/Dockerfile.backend` with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

## AWS deployment

1. **S3** — raw DICOM under `raw/`, processed PNG under `processed/`.
2. **Lambda** — deploy `aws/lambda_preprocess.py` on S3 `ObjectCreated` (see IAM comments in file).
3. **ECS/EC2** — run `docker/Dockerfile.backend` with checkpoints mounted from S3/EFS.
4. **CloudWatch** — set `ENABLE_CLOUDWATCH=true`, `CLOUDWATCH_LOG_GROUP`, `AWS_REGION`.

Audit trail: SQLite at `data/audit.db` (`backend/utils/audit_logger.py`).

## Performance metrics (reference)

| Task | Metric | Notes |
|------|--------|-------|
| Classification | Macro ROC-AUC, Hamming accuracy | Logged during `train_classifier.py` |
| Segmentation | Dice, IoU | `train_segmenter.py` validation |
| Reports | BLEU-1/2/4 | `train_report_generator.py` |

## Future improvements

- MRI-specific classification and segmentation
- FHIR / PACS integration
- Federated learning and model registry (MLflow)
- Human-in-the-loop review UI
- Regulatory validation (FDA SaMD pathway)

## Roadmap

- ~~Phases 1–7: pipeline, API, frontend, Docker, AWS hooks~~ ✓
- MRI modality support
- Production hardening & clinical validation

## Disclaimer

This software is for **research and educational** purposes only. It is **not** a medical device and must not be used for clinical diagnosis without proper validation, regulatory approval, and oversight by qualified healthcare professionals.
