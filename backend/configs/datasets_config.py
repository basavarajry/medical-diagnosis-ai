"""
Dataset path configuration for all supported medical imaging corpora.

Set paths in ``.env`` after downloading datasets (see ``docs/DATASETS.md``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from configs.model_config import PROJECT_ROOT, resolve_project_path


@dataclass
class DatasetsConfig:
    """Root paths and files for NIH, MRI, COVID-19, and Open-I datasets."""

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")

    # NIH ChestX-ray14 — multi-label chest X-ray (112,120 images, 14 diseases)
    nih_csv: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "nih-chest-xrays" / "Data_Entry_2017.csv"
    )
    nih_images_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "nih-chest-xrays" / "images"
    )

    # Brain Tumor MRI (Kaggle) — 4-class single-label MRI
    mri_train_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "brain-mri" / "Training"
    )
    mri_test_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "brain-mri" / "Testing"
    )

    # COVID-19 Radiography Database (Kaggle) — 4-class chest X-ray
    covid_data_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "covid-radiography"
    )

    # Open-I — chest X-rays + radiology reports
    openi_images_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "openi" / "images"
    )
    openi_reports_csv: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "openi" / "reports.csv"
    )
    openi_tokenizer_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "openi" / "tokenizer"
    )

    # Segmentation (optional custom masks)
    segmentation_images_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "segmentation" / "images"
    )
    segmentation_masks_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "segmentation" / "masks"
    )


def get_datasets_config() -> DatasetsConfig:
    """Build config from environment variables."""
    data = resolve_project_path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))
    return DatasetsConfig(
        data_dir=data,
        nih_csv=resolve_project_path(
            os.getenv("CHEST_XRAY_CSV", str(data / "nih-chest-xrays" / "Data_Entry_2017.csv"))
        ),
        nih_images_dir=resolve_project_path(
            os.getenv("CHEST_XRAY_IMAGES_DIR", str(data / "nih-chest-xrays" / "images"))
        ),
        mri_train_dir=resolve_project_path(
            os.getenv("MRI_TRAIN_DIR", str(data / "brain-mri" / "Training"))
        ),
        mri_test_dir=resolve_project_path(
            os.getenv("MRI_TEST_DIR", str(data / "brain-mri" / "Testing"))
        ),
        covid_data_dir=resolve_project_path(
            os.getenv("COVID_DATA_DIR", str(data / "covid-radiography"))
        ),
        openi_images_dir=resolve_project_path(
            os.getenv("OPENI_IMAGES_DIR", str(data / "openi" / "images"))
        ),
        openi_reports_csv=resolve_project_path(
            os.getenv("OPENI_REPORTS_PATH", str(data / "openi" / "reports.csv"))
        ),
        openi_tokenizer_dir=resolve_project_path(
            os.getenv("OPENI_TOKENIZER_DIR", str(data / "openi" / "tokenizer"))
        ),
        segmentation_images_dir=resolve_project_path(
            os.getenv("SEGMENTATION_IMAGES_DIR", str(data / "segmentation" / "images"))
        ),
        segmentation_masks_dir=resolve_project_path(
            os.getenv("SEGMENTATION_MASKS_DIR", str(data / "segmentation" / "masks"))
        ),
    )
