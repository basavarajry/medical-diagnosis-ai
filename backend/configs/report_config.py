"""Configuration for radiology report generation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from configs.model_config import BACKEND_ROOT, PROJECT_ROOT, _resolve_device


@dataclass
class ReportConfig:
    image_size: int = 224
    batch_size: int = 4
    epochs: int = 3
    learning_rate: float = 5e-5
    max_length: int = 128
    reports_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "openi" / "reports.csv")
    tokenizer_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "openi" / "tokenizer")
    checkpoint_path: Path = field(
        default_factory=lambda: BACKEND_ROOT / "checkpoints" / "report_generator_best.pth"
    )
    log_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    device: torch.device = field(default_factory=lambda: _resolve_device())
    seed: int = 42


def get_report_config() -> ReportConfig:
    ckpt = Path(os.getenv("CHECKPOINT_DIR", str(BACKEND_ROOT / "checkpoints")))
    return ReportConfig(
        checkpoint_path=Path(os.getenv("REPORT_CHECKPOINT_PATH", str(ckpt / "report_generator_best.pth"))),
        reports_path=Path(os.getenv("OPENI_REPORTS_PATH", str(PROJECT_ROOT / "data" / "openi" / "reports.csv"))),
        device=_resolve_device(os.getenv("DEVICE") if os.getenv("DEVICE") not in (None, "auto") else None),
    )
