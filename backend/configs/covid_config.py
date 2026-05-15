"""Configuration for COVID-19 Radiography classification."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from configs.model_config import BACKEND_ROOT, PROJECT_ROOT, _resolve_device, resolve_project_path


@dataclass
class CovidConfig:
    image_size: int = 224
    num_classes: int = 4
    batch_size: int = 16
    epochs: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    val_split: float = 0.2
    dropout: float = 0.5
    prediction_threshold: float = 0.5
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "covid-radiography")
    checkpoint_path: Path = field(
        default_factory=lambda: BACKEND_ROOT / "checkpoints" / "covid_classifier_best.pth"
    )
    log_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    device: torch.device = field(default_factory=lambda: _resolve_device())
    num_workers: int = 0
    seed: int = 42


def get_covid_config() -> CovidConfig:
    ckpt = resolve_project_path(os.getenv("CHECKPOINT_DIR", str(BACKEND_ROOT / "checkpoints")))
    return CovidConfig(
        checkpoint_path=resolve_project_path(
            os.getenv("COVID_CHECKPOINT_PATH", str(ckpt / "covid_classifier_best.pth"))
        ),
        data_dir=resolve_project_path(
            os.getenv("COVID_DATA_DIR", str(PROJECT_ROOT / "data" / "covid-radiography"))
        ),
        batch_size=int(os.getenv("COVID_BATCH_SIZE", "16")),
        epochs=int(os.getenv("COVID_EPOCHS", "10")),
        learning_rate=float(os.getenv("COVID_LR", "1e-4")),
        device=_resolve_device(os.getenv("DEVICE") if os.getenv("DEVICE") not in (None, "auto") else None),
    )
