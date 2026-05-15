"""Configuration for Mask R-CNN segmentation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from configs.model_config import BACKEND_ROOT, PROJECT_ROOT, _resolve_device


@dataclass
class SegmentConfig:
    image_size: int = 512
    batch_size: int = 2
    epochs: int = 5
    learning_rate: float = 1e-4
    val_split: float = 0.2
    num_workers: int = 0
    score_threshold: float = 0.5
    synthetic_samples: int = 200
    checkpoint_path: Path = field(
        default_factory=lambda: BACKEND_ROOT / "checkpoints" / "segmenter_best.pth"
    )
    masks_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "segmentation" / "masks")
    images_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "segmentation" / "images")
    log_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    device: torch.device = field(default_factory=lambda: _resolve_device())
    seed: int = 42


def get_segment_config() -> SegmentConfig:
    ckpt_dir = Path(os.getenv("CHECKPOINT_DIR", str(BACKEND_ROOT / "checkpoints")))
    return SegmentConfig(
        checkpoint_path=Path(
            os.getenv("SEGMENTER_CHECKPOINT_PATH", str(ckpt_dir / "segmenter_best.pth"))
        ),
        epochs=int(os.getenv("SEGMENT_EPOCHS", "5")),
        batch_size=int(os.getenv("SEGMENT_BATCH_SIZE", "2")),
        learning_rate=float(os.getenv("SEGMENT_LR", "1e-4")),
        device=_resolve_device(os.getenv("DEVICE") if os.getenv("DEVICE") not in (None, "auto") else None),
    )
