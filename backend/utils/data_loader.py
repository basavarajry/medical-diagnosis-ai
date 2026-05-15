"""
NIH ChestX-ray14 PyTorch dataset and DataLoader utilities.

Reads ``Data_Entry_2017.csv``, supports multi-label classification with
one-hot encoding over 14 disease classes, and applies training augmentations.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

# Official NIH ChestX-ray14 disease labels (fixed order for one-hot encoding)
CHEST_XRAY14_LABELS: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
)

LABEL_TO_INDEX: dict[str, int] = {label: i for i, label in enumerate(CHEST_XRAY14_LABELS)}
NUM_CLASSES: int = len(CHEST_XRAY14_LABELS)

# ImageNet normalization (common for torchvision / timm backbones)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def parse_finding_labels(finding_labels: str) -> list[str]:
    """
    Parse pipe-separated finding string from CSV.

    ``No Finding`` maps to an empty label list (all-zero multi-hot).

    Args:
        finding_labels: Raw ``Finding Labels`` column value.

    Returns:
        List of disease names present in the sample.
    """
    if pd.isna(finding_labels) or not str(finding_labels).strip():
        return []

    text = str(finding_labels).strip()
    if text.lower() == "no finding":
        return []

    return [part.strip() for part in text.split("|") if part.strip()]


def labels_to_multihot(
    labels: Sequence[str],
    num_classes: int = NUM_CLASSES,
    label_to_index: Optional[dict[str, int]] = None,
) -> np.ndarray:
    """
    One-hot (multi-hot) encode disease labels.

    Args:
        labels: Disease names for one image.
        num_classes: Number of output dimensions.
        label_to_index: Optional custom mapping; defaults to ChestX-ray14.

    Returns:
        Float32 array of shape ``(num_classes,)`` with 1.0 per present label.
    """
    mapping = label_to_index or LABEL_TO_INDEX
    vector = np.zeros(num_classes, dtype=np.float32)
    for label in labels:
        idx = mapping.get(label)
        if idx is not None:
            vector[idx] = 1.0
        else:
            logger.warning("Unknown label ignored: %s", label)
    return vector


def _resolve_image_path(images_dir: Path, image_index: str) -> Path:
    """Resolve PNG path from ``Image Index`` column (e.g. ``00000001_000.png``)."""
    return images_dir / image_index


def get_train_transforms(image_size: int = 224) -> A.Compose:
    """Training augmentations: resize, horizontal flip, normalize, tensor."""
    return A.Compose(
        [
            A.Resize(image_size, image_size, interpolation=cv2.INTER_AREA),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transforms(image_size: int = 224) -> A.Compose:
    """Validation / test transforms: resize and normalize only."""
    return A.Compose(
        [
            A.Resize(image_size, image_size, interpolation=cv2.INTER_AREA),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class ChestXray14Dataset(Dataset):
    """
    PyTorch ``Dataset`` for NIH ChestX-ray14 multi-label classification.

    Expects:
        - CSV with columns ``Image Index`` and ``Finding Labels``
        - PNG images under ``images_dir`` matching ``Image Index`` filenames
    """

    def __init__(
        self,
        csv_path: Union[str, Path],
        images_dir: Union[str, Path],
        transform: Optional[Callable[..., dict]] = None,
        label_names: Sequence[str] = CHEST_XRAY14_LABELS,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.label_names = tuple(label_names)
        self.label_to_index = {name: i for i, name in enumerate(self.label_names)}
        self.num_classes = len(self.label_names)

        if not self.csv_path.is_file():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")

        self.df = pd.read_csv(self.csv_path)
        required = {"Image Index", "Finding Labels"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")

        # Keep only rows whose image file exists
        valid_mask = self.df["Image Index"].apply(
            lambda name: _resolve_image_path(self.images_dir, name).is_file()
        )
        n_dropped = (~valid_mask).sum()
        if n_dropped > 0:
            logger.warning(
                "Dropped %d rows with missing image files under %s",
                n_dropped,
                self.images_dir,
            )
        self.df = self.df.loc[valid_mask].reset_index(drop=True)
        logger.info("Loaded %d samples from %s", len(self.df), self.csv_path)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[index]
        image_name: str = row["Image Index"]
        findings: str = row["Finding Labels"]

        image_path = _resolve_image_path(self.images_dir, image_name)
        try:
            image = np.array(Image.open(image_path).convert("RGB"))
        except Exception as exc:
            logger.error("Failed to load image %s: %s", image_path, exc)
            raise OSError(f"Cannot load image: {image_path}") from exc

        labels = parse_finding_labels(findings)
        target = labels_to_multihot(
            labels,
            num_classes=self.num_classes,
            label_to_index=self.label_to_index,
        )

        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented["image"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        return image, torch.from_numpy(target)


def create_chest_xray_dataloaders(
    csv_path: Union[str, Path],
    images_dir: Union[str, Path],
    batch_size: int = 32,
    image_size: int = 224,
    val_split: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """
    Build train and validation ``DataLoader`` instances with a random split.

    Args:
        csv_path: Path to ``Data_Entry_2017.csv``.
        images_dir: Directory containing chest X-ray PNG files.
        batch_size: Batch size for both loaders.
        image_size: Spatial size after resize.
        val_split: Fraction of data used for validation.
        num_workers: PyTorch DataLoader workers.
        seed: Random seed for reproducible split.

    Returns:
        ``(train_loader, val_loader)``
    """
    full_dataset = ChestXray14Dataset(
        csv_path=csv_path,
        images_dir=images_dir,
        transform=None,
    )
    n_total = len(full_dataset)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = torch.utils.data.random_split(
        full_dataset,
        [n_train, n_val],
        generator=generator,
    )

    # Attach transforms via wrapper datasets
    train_ds = _SubsetWithTransform(train_subset, get_train_transforms(image_size))
    val_ds = _SubsetWithTransform(val_subset, get_val_transforms(image_size))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


class _SubsetWithTransform(Dataset):
    """Applies albumentations to a ``Subset`` of ``ChestXray14Dataset``."""

    def __init__(
        self,
        subset: torch.utils.data.Subset,
        transform: Callable[..., dict],
    ) -> None:
        self.subset = subset
        self.transform = transform
        base: ChestXray14Dataset = subset.dataset  # type: ignore[assignment]
        self.base = base

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        real_idx = self.subset.indices[index]
        row = self.base.df.iloc[real_idx]
        image_path = _resolve_image_path(self.base.images_dir, row["Image Index"])
        image = np.array(Image.open(image_path).convert("RGB"))
        labels = parse_finding_labels(row["Finding Labels"])
        target = labels_to_multihot(
            labels,
            num_classes=self.base.num_classes,
            label_to_index=self.base.label_to_index,
        )
        augmented = self.transform(image=image)
        return augmented["image"], torch.from_numpy(target)


def load_chest_xray_paths_from_env() -> tuple[Path, Path]:
    """Resolve CSV and images directory from environment variables."""
    csv_path = Path(os.getenv("CHEST_XRAY_CSV", "./data/nih-chest-xrays/Data_Entry_2017.csv"))
    images_dir = Path(os.getenv("CHEST_XRAY_IMAGES_DIR", "./data/nih-chest-xrays/images"))
    return csv_path, images_dir
