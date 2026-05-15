"""
Open-I chest X-ray dataset — image + radiology report pairs.

Used for report generation training and optional multimodal experiments.

Expected layout:

    data/openi/
    ├── images/           # PNG from Open-I (filename or uid.png)
    └── reports.csv       # uid, findings, impression [, image_file]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from configs.datasets_config import get_datasets_config
from preprocessing.text_tokenizer import clean_medical_text, load_openi_reports
from utils.data_loader import get_train_transforms, get_val_transforms

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _find_image(images_dir: Path, uid: str, image_file: Optional[str]) -> Optional[Path]:
    if image_file:
        p = images_dir / image_file
        if p.is_file():
            return p
    for ext in _IMAGE_EXTENSIONS:
        for candidate in [images_dir / f"{uid}{ext}", images_dir / uid / f"image{ext}"]:
            if candidate.is_file():
                return candidate
    # Prefix search (Open-I uids often embedded in filenames)
    matches = list(images_dir.glob(f"*{uid}*"))
    for m in matches:
        if m.suffix.lower() in _IMAGE_EXTENSIONS:
            return m
    return None


class OpenIChestDataset(Dataset):
    """
    Open-I image–report pairs for vision-language training.

    CSV columns: ``uid``, ``findings``, ``impression`` (optional ``image_file``).
    """

    def __init__(
        self,
        images_dir: Union[str, Path],
        reports_csv: Union[str, Path],
        transform: Optional[Callable[..., dict]] = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.transform = transform
        records = load_openi_reports(Path(reports_csv))
        self.records: list[dict] = []

        for rec in records:
            uid = str(rec.get("uid", ""))
            img_path = _find_image(self.images_dir, uid, rec.get("image_file"))
            if img_path is None:
                continue
            self.records.append(
                {
                    "uid": uid,
                    "image_path": str(img_path),
                    "findings": rec.get("findings", ""),
                    "impression": rec.get("impression", ""),
                    "full_text": rec.get("full_text", ""),
                }
            )

        if not self.records:
            raise FileNotFoundError(
                f"No matched Open-I image/report pairs. "
                f"Check {images_dir} and {reports_csv}. See docs/DATASETS.md."
            )
        logger.info("Open-I dataset: %d paired samples", len(self.records))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        rec = self.records[index]
        image = np.array(Image.open(rec["image_path"]).convert("RGB"))
        if self.transform:
            image = self.transform(image=image)["image"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        text = clean_medical_text(rec["full_text"])
        return image, text


def create_openi_dataloaders(
    images_dir: Optional[Union[str, Path]] = None,
    reports_csv: Optional[Union[str, Path]] = None,
    batch_size: int = 4,
    image_size: int = 224,
    val_split: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Train/val DataLoaders for Open-I (collate returns images + text list)."""
    cfg = get_datasets_config()
    images_dir = Path(images_dir or cfg.openi_images_dir)
    reports_csv = Path(reports_csv or cfg.openi_reports_csv)

    full = OpenIChestDataset(images_dir, reports_csv, transform=None)
    n_val = max(1, int(len(full) * val_split))
    n_train = len(full) - n_val
    train_idx, val_idx = torch.utils.data.random_split(
        range(len(full)),
        [n_train, n_val],
        generator=torch.Generator().manual_seed(seed),
    )

    def _make_subset(indices, transforms):
        class Sub(Dataset):
            def __len__(self):
                return len(indices)

            def __getitem__(self, i):
                rec = full.records[indices[i]]
                image = np.array(Image.open(rec["image_path"]).convert("RGB"))
                if transforms:
                    image = transforms(image=image)["image"]
                else:
                    image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
                return image, clean_medical_text(rec["full_text"])

        return Sub()

    def _collate(batch):
        images, texts = zip(*batch)
        return torch.stack(images), list(texts)

    train_loader = DataLoader(
        _make_subset(train_idx.indices, get_train_transforms(image_size)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        _make_subset(val_idx.indices, get_val_transforms(image_size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
