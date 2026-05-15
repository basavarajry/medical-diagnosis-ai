# Dataset Guide

This project supports four public datasets. **None are included in the repo** — download them separately and place files under `data/` as below.

| Dataset | Modality | Task | Images | Labels |
|---------|----------|------|--------|--------|
| [NIH ChestX-ray14](#1-nih-chestx-ray14) | Chest X-ray | Multi-label (14 diseases) | ~112,120 | CSV |
| [Brain Tumor MRI (Kaggle)](#2-brain-tumor-mri-kaggle) | MRI | 4-class tumor type | ~7k | Folder names |
| [COVID-19 Radiography (Kaggle)](#3-covid-19-radiography-database-kaggle) | Chest X-ray | 4-class | ~21,165 | Folder names |
| [Open-I](#4-open-i-chest-x-rays--reports) | Chest X-ray + text | Report generation | ~7k+ | CSV + images |

---

## Folder layout (recommended)

```
data/
├── nih-chest-xrays/
│   ├── Data_Entry_2017.csv
│   └── images/
│       └── *.png
├── brain-mri/
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── pituitary/
│   │   └── notumor/
│   └── Testing/
│       └── (same folders)
├── covid-radiography/
│   ├── COVID/images/
│   ├── Normal/images/
│   ├── Viral Pneumonia/images/
│   └── Lung_Opacity/images/
└── openi/
    ├── images/
    └── reports.csv
```

Copy `.env.example` → `.env` and set paths (see [Environment variables](#environment-variables)).

### Automated download (recommended)

```powershell
cd medical-diagnosis-ai
.\.venv\Scripts\Activate.ps1
pip install requests

# Labels + Open-I reports (small, ~minutes)
python scripts/download_datasets.py --only nih_csv,openi
python scripts/parse_openi_reports.py

# NIH images from Hugging Face (~40GB, hours)
python scripts/download_datasets.py --only nih_images_hf

# Kaggle: Brain MRI + COVID (requires API token)
.\scripts\setup_kaggle.ps1
python scripts/download_datasets.py --only kaggle_mri,kaggle_covid
```

---

## 1. NIH ChestX-ray14

**Use:** Train the main chest X-ray classifier (`train_classifier.py`).

| | |
|--|--|
| **Source** | [NIH Box download](https://nihcc.app.box.com/v/ChestXray-NIHCC) |
| **Paper** | Wang et al., CVPR 2017 |
| **Labels** | 14 thoracic diseases (multi-label per image) |

### Download

1. Download image archives (12 zip parts) from the NIH link.
2. Extract all PNGs into `data/nih-chest-xrays/images/`.
3. Download `Data_Entry_2017.csv` (metadata) into `data/nih-chest-xrays/`.

### CSV format

| Column | Example |
|--------|---------|
| `Image Index` | `00000001_000.png` |
| `Finding Labels` | `Cardiomegaly\|Emphysema` or `No Finding` |

### Code

```python
from utils.data_loader import create_chest_xray_dataloaders

train_loader, val_loader = create_chest_xray_dataloaders(
    csv_path="data/nih-chest-xrays/Data_Entry_2017.csv",
    images_dir="data/nih-chest-xrays/images",
    batch_size=16,
)
```

```powershell
python train_classifier.py
```

---

## 2. Brain Tumor MRI (Kaggle)

**Use:** MRI abnormality / tumor-type classification (loader ready; train script: future or custom).

| | |
|--|--|
| **Kaggle** | Search: **"Brain Tumor Classification (MRI)"** (e.g. `masoudnickparvar/brain-tumor-mri-dataset`) |
| **Classes** | `glioma`, `meningioma`, `pituitary`, `notumor` |
| **Size** | ~7,000 MRI slices (varies by release) |

### Download (kagglehub — recommended)

```python
import kagglehub
path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
print("Path to dataset files:", path)
```

Or from the project root:

```powershell
pip install kagglehub
python scripts/download_brain_mri.py
```

This copies `Training/` and `Testing/` into `data/brain-mri/`.

### Download (Kaggle CLI — alternative)

```bash
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/brain-mri --unzip
```

### Code

```python
from utils.mri_data_loader import create_mri_dataloaders, BRAIN_TUMOR_CLASSES

train_loader, val_loader = create_mri_dataloaders(batch_size=16)
```

**Note:** The current API (`/predict/xray`) targets chest X-rays. MRI training uses the same ResNet backbone pattern but requires a separate checkpoint and endpoint (roadmap).

---

## 3. COVID-19 Radiography Database (Kaggle)

**Use:** 4-class chest X-ray classification (COVID vs normal vs other).

| | |
|--|--|
| **Kaggle** | **"COVID-19 Radiography Database"** (e.g. `tawsifurrahman/covid19-radiography-database`) |
| **Classes** | COVID-19, Normal, Viral Pneumonia, Lung Opacity |
| **Size** | ~21,165 images |

### Download (kagglehub — recommended)

```python
import kagglehub
path = kagglehub.dataset_download("tawsifurrahman/covid19-radiography-database")
print("Path to dataset files:", path)
```

Or:

```powershell
python scripts/download_covid.py
```

Installs ~21k images under `data/covid-radiography/{COVID,Normal,Viral Pneumonia,Lung_Opacity}/images/`.

### Download (Kaggle CLI — alternative)

```bash
kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p data/covid-radiography --unzip
```

### Code

```python
from utils.covid_data_loader import create_covid_dataloaders, COVID_RADIOGRAPHY_CLASSES

train_loader, val_loader = create_covid_dataloaders(batch_size=16)
```

---

## 4. Open-I chest X-rays + reports

**Use:** Report generation (`train_report_generator.py`).

| | |
|--|--|
| **Source** | [Open-i.nlm.nih.gov](https://openi.nlm.nih.gov/) |
| **Content** | Chest X-rays with radiology reports (findings, impression) |

### Prepare data

1. **Images** — Export or download chest X-ray PNGs into `data/openi/images/`.
2. **Reports CSV** — Build `data/openi/reports.csv`:

```csv
uid,findings,impression,image_file
OPENI_123,"opacity in right lower lobe","likely pneumonia",optional_filename.png
```

- `uid` — study identifier (used to match image files).
- `findings` / `impression` — report sections (plain text).
- `image_file` — optional; if omitted, loader matches `uid` in filenames.

You can also use JSON:

```json
[{"uid": "123", "findings": "...", "impression": "..."}]
```

### Code

```python
from utils.openi_data_loader import create_openi_dataloaders

train_loader, val_loader = create_openi_dataloaders()
```

```powershell
python train_report_generator.py
```

---

## Environment variables

```env
DATA_DIR=./data

# NIH ChestX-ray14
CHEST_XRAY_CSV=./data/nih-chest-xrays/Data_Entry_2017.csv
CHEST_XRAY_IMAGES_DIR=./data/nih-chest-xrays/images

# Brain Tumor MRI (Kaggle)
MRI_TRAIN_DIR=./data/brain-mri/Training
MRI_TEST_DIR=./data/brain-mri/Testing

# COVID-19 Radiography (Kaggle)
COVID_DATA_DIR=./data/covid-radiography

# Open-I
OPENI_IMAGES_DIR=./data/openi/images
OPENI_REPORTS_PATH=./data/openi/reports.csv
OPENI_TOKENIZER_DIR=./data/openi/tokenizer
```

---

## Which script uses which dataset?

| Training script | Dataset | Loader module |
|-----------------|---------|---------------|
| `train_classifier.py` | NIH ChestX-ray14 | `utils/data_loader.py` |
| `train_segmenter.py` | Custom masks or synthetic | `train_segmenter.py` |
| `train_report_generator.py` | Open-I CSV (+ images) | `utils/openi_data_loader.py` |
| *(custom)* | Brain MRI | `utils/mri_data_loader.py` |
| *(custom)* | COVID radiography | `utils/covid_data_loader.py` |

**Inference API** does not require local datasets — users upload DICOM/PNG/JPG at runtime.

---

## Licensing & ethics

- Verify each dataset’s **license** and **citation** requirements before publication or clinical use.
- These tools are for **research/education** only, not cleared medical devices.
- Do not commit raw patient data to git (`data/` is gitignored except `.gitkeep`).

### Suggested citations

- NIH ChestX-ray14: Wang et al., CVPR 2017  
- COVID-19 Radiography: Chowdhury et al., 2020  
- Open-I: Demner-Fushman et al., 2012  
