#!/usr/bin/env python3
"""
Download Brain Tumor MRI dataset via kagglehub (no kaggle.json required if logged in via browser).

    pip install kagglehub
    python scripts/download_brain_mri.py
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_BRAIN = PROJECT_ROOT / "data" / "brain-mri"
KAGGLE_SLUG = "masoudnickparvar/brain-tumor-mri-dataset"


def download_and_install() -> Path:
    try:
        import kagglehub
    except ImportError:
        logger.error("Install kagglehub: pip install kagglehub")
        sys.exit(1)

    logger.info("Downloading %s via kagglehub...", KAGGLE_SLUG)
    cache_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    logger.info("Kaggle cache: %s", cache_path)

    # Resolve Training/Testing (may be at cache root or under versions/N/)
    if not (cache_path / "Training").is_dir():
        for candidate in cache_path.rglob("Training"):
            if (candidate / "glioma").is_dir() or any(candidate.iterdir()):
                cache_path = candidate.parent
                break

    for split in ("Training", "Testing"):
        src = cache_path / split
        dest = DATA_BRAIN / split
        if not src.is_dir():
            raise FileNotFoundError(f"Missing split folder: {split} under {cache_path}")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        n = sum(1 for _ in dest.rglob("*.jpg"))
        logger.info("Copied %s -> %s (%d images)", src, dest, n)

    logger.info("Brain MRI ready at: %s", DATA_BRAIN)
    return DATA_BRAIN


if __name__ == "__main__":
    download_and_install()
