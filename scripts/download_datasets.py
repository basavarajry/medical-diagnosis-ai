#!/usr/bin/env python3
"""
Download all project datasets into ./data/

Requires for Kaggle datasets (~30GB+ total):
  1. Create API token: https://www.kaggle.com/settings
  2. Save as %USERPROFILE%\\.kaggle\\kaggle.json  (Windows)
     or ~/.kaggle/kaggle.json (Linux/macOS)

Usage:
  python scripts/download_datasets.py
  python scripts/download_datasets.py --only nih_csv,openi
  python scripts/download_datasets.py --only kaggle_mri,kaggle_covid
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

try:
    import requests
except ImportError:
    print("Install requests: pip install requests")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"

# Kaggle dataset slugs (verified common releases)
KAGGLE_DATASETS = {
    "nih_kaggle": "nih-chest-xrays/data",  # fallback if available on account
    "brain_mri": "masoudnickparvar/brain-tumor-mri-dataset",
    "covid": "tawsifurrahman/covid19-radiography-database",
}

# NIH labels + images (Hugging Face mirror of NIH ChestX-ray14)
HF_REPO = "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data"
NIH_CSV_URLS = [
    f"{HF_REPO}/Data_Entry_2017_v2020.csv",
]
NIH_IMAGE_ZIPS = [f"{HF_REPO}/images/images_{i:03d}.zip" for i in range(1, 13)]

OPENI_REPORTS_URL = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _download_url(url: str, dest: Path, chunk_mb: int = 8) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        logger.info("Already exists: %s", dest)
        return True
    logger.info("Downloading %s -> %s", url, dest)
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            done = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = 100 * done / total
                            print(f"\r  {pct:.1f}%", end="", flush=True)
            print()
        return True
    except Exception as exc:
        logger.error("Failed %s: %s", url, exc)
        if dest.is_file():
            dest.unlink(missing_ok=True)
        return False


def download_nih_csv() -> bool:
    dest = DATA / "nih-chest-xrays" / "Data_Entry_2017.csv"
    for url in NIH_CSV_URLS:
        if _download_url(url, dest):
            logger.info("NIH CSV saved: %s", dest)
            return True
    logger.error("Could not download Data_Entry_2017.csv from mirrors")
    return False


def download_nih_images_hf(start: int = 1, end: int = 12) -> bool:
    """Download and extract NIH image zips from Hugging Face (~40GB total)."""
    import zipfile

    img_dir = DATA / "nih-chest-xrays" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ok_all = True
    for i in range(start, end + 1):
        url = NIH_IMAGE_ZIPS[i - 1]
        zip_path = DATA / "nih-chest-xrays" / f"images_{i:03d}.zip"
        if not _download_url(url, zip_path):
            ok_all = False
            continue
        logger.info("Extracting %s ...", zip_path.name)
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(img_dir)
            logger.info("Extracted %s", zip_path.name)
        except Exception as exc:
            logger.error("Extract failed %s: %s", zip_path, exc)
            ok_all = False
    return ok_all


def download_openi_reports() -> bool:
    dest_tgz = DATA / "openi" / "NLMCXR_reports.tgz"
    if not _download_url(OPENI_REPORTS_URL, dest_tgz):
        return False
    extract_dir = DATA / "openi" / "reports_raw"
    extract_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting Open-I reports...")
    with tarfile.open(dest_tgz, "r:gz") as tar:
        tar.extractall(extract_dir)
    logger.info("Open-I reports extracted to %s", extract_dir)
    logger.info(
        "Next: build data/openi/reports.csv and copy images — see docs/DATASETS.md"
    )
    return True


def _kaggle_configured() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.is_file() or (
        bool(os.getenv("KAGGLE_USERNAME")) and bool(os.getenv("KAGGLE_KEY"))
    )


def download_kaggle_dataset(slug: str, out_dir: Path) -> bool:
    if not _kaggle_configured():
        logger.error(
            "Kaggle API not configured. Create ~/.kaggle/kaggle.json — see docs/DATASETS.md"
        )
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        slug,
        "-p",
        str(out_dir),
        "--unzip",
    ]
    logger.info("Running: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        logger.error("Kaggle download failed for %s: %s", slug, exc)
        return False


def download_brain_mri_kagglehub() -> bool:
    """Download Brain Tumor MRI using kagglehub (see scripts/download_brain_mri.py)."""
    try:
        import kagglehub
    except ImportError:
        logger.error("pip install kagglehub")
        return False

    slug = KAGGLE_DATASETS["brain_mri"]
    logger.info("kagglehub: downloading %s", slug)
    cache_path = Path(kagglehub.dataset_download(slug))
    if not (cache_path / "Training").is_dir():
        for candidate in cache_path.rglob("Training"):
            if candidate.is_dir():
                cache_path = candidate.parent
                break

    for split in ("Training", "Testing"):
        src = cache_path / split
        dest = DATA / "brain-mri" / split
        if not src.is_dir():
            logger.error("Missing %s under %s", split, cache_path)
            return False
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        logger.info("Installed %s (%d files)", dest, sum(1 for _ in dest.rglob("*.*")))
    return True


def download_brain_mri() -> bool:
    """Download via kagglehub (preferred) or legacy Kaggle CLI."""
    if download_brain_mri_kagglehub():
        return True
    logger.warning("kagglehub failed, trying Kaggle CLI...")

    ok = download_kaggle_dataset(KAGGLE_DATASETS["brain_mri"], DATA / "brain-mri" / "_kaggle_zip")
    if not ok:
        return False
    src = DATA / "brain-mri" / "_kaggle_zip"
    for name in ("Training", "Testing"):
        found = list(src.rglob(name))
        if found:
            target = DATA / "brain-mri" / name
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(found[0]), str(target))
    return True


def download_covid_kagglehub() -> bool:
    """Download COVID-19 Radiography via kagglehub (see scripts/download_covid.py)."""
    script = PROJECT_ROOT / "scripts" / "download_covid.py"
    try:
        subprocess.run([sys.executable, str(script)], check=True)
        return True
    except (subprocess.CalledProcessError, Exception) as exc:
        logger.error("kagglehub COVID download failed: %s", exc)
        return False


def download_covid() -> bool:
    if download_covid_kagglehub():
        return True
    logger.warning("kagglehub failed, trying Kaggle CLI...")
    ok = download_kaggle_dataset(KAGGLE_DATASETS["covid"], DATA / "covid-radiography" / "_kaggle_zip")
    if not ok:
        return False
    src = DATA / "covid-radiography" / "_kaggle_zip"
    root = DATA / "covid-radiography"
    for item in src.iterdir():
        dest = root / item.name
        if item.is_dir() and not dest.exists():
            shutil.move(str(item), str(dest))
    return True


def download_nih_images_kaggle() -> bool:
    """Try common Kaggle NIH chest x-ray bundles (large ~40GB)."""
    slugs = [
        "nih-chest-xrays/data",
        "paultimothymooney/chest-xray-pneumonia",  # smaller subset fallback
    ]
    for slug in slugs:
        logger.info("Trying Kaggle dataset: %s", slug)
        if download_kaggle_dataset(slug, DATA / "nih-chest-xrays" / "_kaggle"):
            # Move images to images/
            img_dir = DATA / "nih-chest-xrays" / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            src = DATA / "nih-chest-xrays" / "_kaggle"
            for png in src.rglob("*.png"):
                target = img_dir / png.name
                if not target.exists():
                    shutil.copy2(png, target)
            logger.info("NIH images copied to %s", img_dir)
            return True
    return False


TASKS = {
    "nih_csv": download_nih_csv,
    "nih_images_hf": lambda: download_nih_images_hf(1, 12),
    "openi": download_openi_reports,
    "kaggle_mri": download_brain_mri,
    "brain_mri_hub": download_brain_mri_kagglehub,
    "kaggle_covid": download_covid,
    "covid_hub": download_covid_kagglehub,
    "nih_images": download_nih_images_kaggle,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download medical AI datasets")
    parser.add_argument(
        "--only",
        type=str,
        default=",".join(TASKS.keys()),
        help=f"Comma-separated: {','.join(TASKS.keys())}",
    )
    args = parser.parse_args()
    selected = [t.strip() for t in args.only.split(",") if t.strip()]

    DATA.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in selected:
        if name not in TASKS:
            logger.warning("Unknown task: %s", name)
            continue
        logger.info("=== Task: %s ===", name)
        results[name] = TASKS[name]()

    logger.info("--- Summary ---")
    for name, ok in results.items():
        logger.info("  %s: %s", name, "OK" if ok else "FAILED")

    if not _kaggle_configured():
        logger.warning(
            "Kaggle not configured — MRI, COVID, and full NIH images were skipped. "
            "Add kaggle.json and re-run: python scripts/download_datasets.py"
        )


if __name__ == "__main__":
    main()
