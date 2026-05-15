#!/usr/bin/env python3
"""
Download COVID-19 Radiography Database via kagglehub.

    pip install kagglehub
    python scripts/download_covid.py

Installs to data/covid-radiography/ with class folders (COVID, Normal, etc.)
and images/ subfolders expected by utils/covid_data_loader.py.
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_COVID = PROJECT_ROOT / "data" / "covid-radiography"
KAGGLE_SLUG = "tawsifurrahman/covid19-radiography-database"

# Kaggle folder names -> project loader names
CLASS_MAP = {
    "COVID": "COVID",
    "Normal": "Normal",
    "Viral Pneumonia": "Viral Pneumonia",
    "Lung_Opacity": "Lung_Opacity",
}


def _find_dataset_root(cache_path: Path) -> Path:
    """Locate COVID-19_Radiography_Dataset root inside kagglehub cache."""
    for name in ("COVID-19_Radiography_Dataset", "covid19-radiography-database"):
        candidate = cache_path / name
        if candidate.is_dir() and (candidate / "COVID").is_dir():
            return candidate
    for covid_dir in cache_path.rglob("COVID"):
        if covid_dir.is_dir() and covid_dir.parent.name in (
            "COVID-19_Radiography_Dataset",
            "covid19-radiography-database",
        ) or (covid_dir.parent / "Normal").is_dir():
            return covid_dir.parent
    # Direct children are class folders
    if (cache_path / "COVID").is_dir():
        return cache_path
    raise FileNotFoundError(f"Could not find COVID dataset layout under {cache_path}")


def _resolve_images_dir(class_dir: Path) -> Path:
    """Return directory containing PNGs (class_dir or class_dir/images)."""
    images = class_dir / "images"
    return images if images.is_dir() else class_dir


def download_and_install() -> Path:
    try:
        import kagglehub
    except ImportError:
        logger.error("Install kagglehub: pip install kagglehub")
        sys.exit(1)

    logger.info("Downloading %s via kagglehub...", KAGGLE_SLUG)
    cache_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    logger.info("Kaggle cache: %s", cache_path)

    dataset_root = _find_dataset_root(cache_path)
    logger.info("Dataset root: %s", dataset_root)

    DATA_COVID.mkdir(parents=True, exist_ok=True)
    total = 0

    for src_name, dest_name in CLASS_MAP.items():
        src_class = dataset_root / src_name
        if not src_class.is_dir():
            logger.warning("Missing class folder: %s", src_class)
            continue

        src_images = _resolve_images_dir(src_class)
        dest_images = DATA_COVID / dest_name / "images"
        if dest_images.exists():
            shutil.rmtree(dest_images)
        dest_images.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_images, dest_images)
        n = sum(1 for _ in dest_images.rglob("*.png")) + sum(1 for _ in dest_images.rglob("*.jpg"))
        total += n
        logger.info("Installed %s -> %s (%d images)", src_name, dest_images, n)

    logger.info("COVID-19 radiography ready: %s (%d images total)", DATA_COVID, total)
    return DATA_COVID


if __name__ == "__main__":
    download_and_install()
