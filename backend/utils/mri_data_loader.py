"""
Brain Tumor MRI dataset loader (Kaggle).

Expected layout (common Kaggle release, e.g. "Brain Tumor Classification (MRI)"):

    data/brain-mri/
    ├── Training/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── pituitary/
    │   └── notumor/
    └── Testing/
        └── (same class folders)

4-class **single-label** classification for MRI abnormality type.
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

BRAIN_TUMOR_CLASSES: tuple[str, ...] = (
    "glioma",
    "meningioma",
    "pituitary",
    "notumor",
)

CLASS_TO_INDEX = {c: i for i, c in enumerate(BRAIN_TUMOR_CLASSES)}
NUM_MRI_CLASSES = len(BRAIN_TUMOR_CLASSES)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _collect_class_images(root: Path) -> list[tuple[Path, int]]:
    """Walk class subfolders and collect (path, label_index) pairs."""
    samples: list[tuple[Path, int]] = []
    if not root.is_dir():
        return samples

    for class_name in BRAIN_TUMOR_CLASSES:
        class_dir = root / class_name
        if not class_dir.is_dir():
            # Case-insensitive fallback (Kaggle zips vary)
            for sub in root.iterdir():
                if sub.is_dir() and sub.name.lower() == class_name.lower():
                    class_dir = sub
                    break
        if not class_dir.is_dir():
            logger.warning("MRI class folder missing: %s under %s", class_name, root)
            continue
        idx = CLASS_TO_INDEX[class_name]
        for path in class_dir.rglob("*"):
            if path.suffix.lower() in _IMAGE_EXTENSIONS:
                samples.append((path, idx))
    return samples


class BrainTumorMRIDataset(Dataset):
    """
    Kaggle Brain Tumor MRI — single-label Dataset.

    Returns:
        ``(image_tensor, label_index)`` for classification heads with 4 outputs.
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        transform: Optional[Callable[..., dict]] = None,
        class_names: Sequence[str] = BRAIN_TUMOR_CLASSES,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.class_names = tuple(class_names)
        self.samples = _collect_class_images(self.root_dir)
        if not self.samples:
            raise FileNotFoundError(
                f"No MRI images found under {self.root_dir}. "
                "See docs/DATASETS.md for Kaggle download and folder layout."
            )
        logger.info("Brain MRI dataset: %d images from %s", len(self.samples), self.root_dir)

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


def create_mri_dataloaders(
    train_dir: Optional[Union[str, Path]] = None,
    test_dir: Optional[Union[str, Path]] = None,
    batch_size: int = 16,
    image_size: int = 224,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """
    Build train and test DataLoaders from Kaggle folder structure.

    Uses ``Testing/`` as validation if present; otherwise splits ``Training/`` 80/20.
    """
    cfg = get_datasets_config()
    train_root = Path(train_dir or cfg.mri_train_dir)
    test_root = Path(test_dir or cfg.mri_test_dir)

    train_ds = BrainTumorMRIDataset(train_root, transform=get_train_transforms(image_size))

    if test_root.is_dir() and _collect_class_images(test_root):
        val_ds = BrainTumorMRIDataset(test_root, transform=get_val_transforms(image_size))
    else:
        n = len(train_ds)
        n_val = max(1, int(0.2 * n))
        n_train = n - n_val
        train_sub, val_sub = torch.utils.data.random_split(
            train_ds,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        # Re-wrap with val transforms for validation subset
        train_ds = train_sub
        val_ds = val_sub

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
