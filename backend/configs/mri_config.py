"""Configuration for Brain Tumor MRI classification."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from configs.model_config import BACKEND_ROOT, PROJECT_ROOT, _resolve_device, resolve_project_path


@dataclass
class MriConfig:
    image_size: int = 224
    num_classes: int = 4
    batch_size: int = 16
    epochs: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    dropout: float = 0.5
    prediction_threshold: float = 0.5
    train_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "brain-mri" / "Training")
    test_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "brain-mri" / "Testing")
    checkpoint_path: Path = field(
        default_factory=lambda: BACKEND_ROOT / "checkpoints" / "mri_classifier_best.pth"
    )
    log_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    device: torch.device = field(default_factory=lambda: _resolve_device())
    num_workers: int = 0
    seed: int = 42


def get_mri_config() -> MriConfig:
    ckpt = resolve_project_path(os.getenv("CHECKPOINT_DIR", str(BACKEND_ROOT / "checkpoints")))
    return MriConfig(
        checkpoint_path=resolve_project_path(
            os.getenv("MRI_CHECKPOINT_PATH", str(ckpt / "mri_classifier_best.pth"))
        ),
        train_dir=resolve_project_path(
            os.getenv("MRI_TRAIN_DIR", str(PROJECT_ROOT / "data" / "brain-mri" / "Training"))
        ),
        test_dir=resolve_project_path(
            os.getenv("MRI_TEST_DIR", str(PROJECT_ROOT / "data" / "brain-mri" / "Testing"))
        ),
        batch_size=int(os.getenv("MRI_BATCH_SIZE", "16")),
        epochs=int(os.getenv("MRI_EPOCHS", "10")),
        learning_rate=float(os.getenv("MRI_LR", "1e-4")),
        device=_resolve_device(os.getenv("DEVICE") if os.getenv("DEVICE") not in (None, "auto") else None),
    )
