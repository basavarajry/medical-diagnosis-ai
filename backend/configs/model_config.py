"""
Central configuration for chest X-ray multi-label classification.

Values can be overridden via environment variables (see ``get_model_config``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

# backend/ directory (parent of configs/)
BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent


def resolve_project_path(path: str | Path) -> Path:
    """
    Resolve paths from ``.env`` that are documented as relative to the project root.

    Training and the API are often started from ``backend/``; without this helper,
    ``./data/...`` would incorrectly resolve against the current working directory.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def _resolve_device(device: str | None = None) -> torch.device:
    """Pick CUDA when available unless explicitly overridden."""
    if device is not None and device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ModelConfig:
    """Hyperparameters and paths for classifier training and inference."""

    # Data
    image_size: int = 224
    num_classes: int = 14
    batch_size: int = 16
    val_split: float = 0.2
    num_workers: int = 0

    # Optimization
    epochs: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    scheduler_patience: int = 3
    scheduler_factor: float = 0.5
    early_stopping_patience: int = 5

    # Model
    dropout: float = 0.5
    pretrained: bool = True

    # Inference
    prediction_threshold: float = 0.5

    # Paths
    csv_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "nih-chest-xrays" / "Data_Entry_2017.csv"
    )
    images_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "nih-chest-xrays" / "images"
    )
    checkpoint_path: Path = field(
        default_factory=lambda: BACKEND_ROOT / "checkpoints" / "classifier_best.pth"
    )
    log_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")

    # Runtime
    device: torch.device = field(default_factory=lambda: _resolve_device())
    seed: int = 42

    def __post_init__(self) -> None:
        self.csv_path = Path(self.csv_path)
        self.images_dir = Path(self.images_dir)
        self.checkpoint_path = Path(self.checkpoint_path)
        self.log_dir = Path(self.log_dir)
        if not isinstance(self.device, torch.device):
            self.device = torch.device(str(self.device))


def get_model_config() -> ModelConfig:
    """
    Build :class:`ModelConfig` from defaults and optional ``.env`` overrides.

    Environment variables:
        CHEST_XRAY_CSV, CHEST_XRAY_IMAGES_DIR, CHECKPOINT_DIR,
        CLASSIFIER_CHECKPOINT, BATCH_SIZE, LEARNING_RATE, EPOCHS, DEVICE
    """
    checkpoint_dir = resolve_project_path(
        os.getenv("CHECKPOINT_DIR", str(BACKEND_ROOT / "checkpoints"))
    )
    checkpoint_name = os.getenv("CLASSIFIER_CHECKPOINT", "classifier_best.pth")
    checkpoint_path = resolve_project_path(
        os.getenv("CLASSIFIER_CHECKPOINT_PATH", str(checkpoint_dir / checkpoint_name))
    )

    device_str = os.getenv("DEVICE", "auto")

    return ModelConfig(
        image_size=int(os.getenv("IMAGE_SIZE", "224")),
        num_classes=int(os.getenv("NUM_CLASSES", "14")),
        batch_size=int(os.getenv("BATCH_SIZE", "16")),
        epochs=int(os.getenv("EPOCHS", "10")),
        learning_rate=float(os.getenv("LEARNING_RATE", "1e-4")),
        csv_path=resolve_project_path(
            os.getenv("CHEST_XRAY_CSV", str(PROJECT_ROOT / "data" / "nih-chest-xrays" / "Data_Entry_2017.csv"))
        ),
        images_dir=resolve_project_path(
            os.getenv(
                "CHEST_XRAY_IMAGES_DIR",
                str(PROJECT_ROOT / "data" / "nih-chest-xrays" / "images"),
            )
        ),
        checkpoint_path=checkpoint_path,
        log_dir=resolve_project_path(os.getenv("LOG_DIR", str(PROJECT_ROOT / "logs"))),
        device=_resolve_device(device_str if device_str != "auto" else None),
        seed=int(os.getenv("SEED", "42")),
        num_workers=int(os.getenv("NUM_WORKERS", "0")),
        early_stopping_patience=int(os.getenv("EARLY_STOPPING_PATIENCE", "5")),
        prediction_threshold=float(os.getenv("PREDICTION_THRESHOLD", "0.5")),
    )
