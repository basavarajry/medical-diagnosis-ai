"""
COVID-19 Radiography Database loader (Kaggle).

Expected layout (COVID-19 Radiography Database, ~21k chest X-rays):

    data/covid-radiography/
    ├── COVID/images/
    ├── Normal/images/
    ├── Viral Pneumonia/images/
    └── Lung_Opacity/images/

4-class **single-label** chest X-ray classification.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from configs.datasets_config import get_datasets_config
from utils.data_loader import get_train_transforms, get_val_transforms

logger = logging.getLogger(__name__)

COVID_RADIOGRAPHY_CLASSES: tuple[str, ...] = (
    "COVID",
    "Normal",
    "Viral Pneumonia",
    "Lung_Opacity",
)

# Folder names as they appear in the Kaggle zip (with fallbacks)
_CLASS_FOLDER_ALIASES: dict[str, tuple[str, ...]] = {
    "COVID": ("COVID", "covid"),
    "Normal": ("Normal", "normal"),
    "Viral Pneumonia": ("Viral Pneumonia", "Viral_Pneumonia", "viral pneumonia"),
    "Lung_Opacity": ("Lung_Opacity", "Lung Opacity", "lung_opacity"),
}

CLASS_TO_INDEX = {c: i for i, c in enumerate(COVID_RADIOGRAPHY_CLASSES)}
NUM_COVID_CLASSES = len(COVID_RADIOGRAPHY_CLASSES)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _resolve_class_dir(root: Path, class_name: str) -> Optional[Path]:
    """Find class directory (handles nested ``images/`` subfolder from Kaggle)."""
    aliases = _CLASS_FOLDER_ALIASES.get(class_name, (class_name,))
    for alias in aliases:
        for candidate in [
            root / alias,
            root / alias / "images",
            root / class_name / "images",
        ]:
            if candidate.is_dir():
                return candidate
    return None


def _collect_covid_samples(root: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for class_name, idx in CLASS_TO_INDEX.items():
        class_dir = _resolve_class_dir(root, class_name)
        if class_dir is None:
            logger.warning("COVID dataset class folder not found: %s under %s", class_name, root)
            continue
        for path in class_dir.rglob("*"):
            if path.suffix.lower() in _IMAGE_EXTENSIONS:
                samples.append((path, idx))
    return samples


class CovidRadiographyDataset(Dataset):
    """COVID-19 Radiography Database — single-label chest X-ray classification."""

    def __init__(
        self,
        data_dir: Union[str, Path],
        transform: Optional[Callable[..., dict]] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = _collect_covid_samples(self.data_dir)
        if not self.samples:
            raise FileNotFoundError(
                f"No COVID radiography images under {self.data_dir}. "
                "See docs/DATASETS.md for Kaggle setup."
            )
        logger.info("COVID radiography: %d images from %s", len(self.samples), self.data_dir)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label_idx = self.samples[index]
        image = np.array(Image.open(path).convert("RGB"))
        if self.transform:
            image = self.transform(image=image)["image"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image, torch.tensor(label_idx, dtype=torch.long)


def create_covid_dataloaders(
    data_dir: Optional[Union[str, Path]] = None,
    batch_size: int = 16,
    image_size: int = 224,
    val_split: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Random train/val split over the full COVID radiography corpus."""
    cfg = get_datasets_config()
    root = Path(data_dir or cfg.covid_data_dir)
    full = CovidRadiographyDataset(root, transform=None)

    n_val = max(1, int(len(full) * val_split))
    n_train = len(full) - n_val
    train_idx, val_idx = torch.utils.data.random_split(
        range(len(full)),
        [n_train, n_val],
        generator=torch.Generator().manual_seed(seed),
    )

    class _Subset(Dataset):
        def __init__(self, indices, transform):
            self.base = full
            self.indices = list(indices)
            self.transform = transform

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            path, label = self.base.samples[self.indices[i]]
            image = np.array(Image.open(path).convert("RGB"))
            if self.transform:
                image = self.transform(image=image)["image"]
            else:
                image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            return image, torch.tensor(label, dtype=torch.long)

    train_loader = DataLoader(
        _Subset(train_idx.indices, get_train_transforms(image_size)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        _Subset(val_idx.indices, get_val_transforms(image_size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
