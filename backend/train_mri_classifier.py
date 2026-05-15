"""
Train Brain Tumor MRI classifier (4-class single-label ResNet50).

Usage:
    cd backend && set PYTHONPATH=. && python train_mri_classifier.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.mri_config import MriConfig, get_mri_config
from models.classifier import ChestXrayClassifier, build_classifier, save_checkpoint
from utils.mri_data_loader import BRAIN_TUMOR_CLASSES, create_mri_dataloaders

logger = logging.getLogger(__name__)
BACKEND_ROOT = Path(__file__).resolve().parent


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "train_mri_classifier.log", encoding="utf-8"),
        ],
        force=True,
    )


@torch.inference_mode()
def evaluate(
    model: ChestXrayClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += float(loss.item())
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)
    return {
        "loss": total_loss / max(len(loader), 1),
        "accuracy": correct / max(total, 1),
    }


def train(config: Optional[MriConfig] = None) -> Path:
    config = config or get_mri_config()
    setup_logging(config.log_dir)
    torch.manual_seed(config.seed)

    train_loader, val_loader = create_mri_dataloaders(
        train_dir=config.train_dir,
        test_dir=config.test_dir,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers,
    )
    logger.info("MRI train batches=%d val batches=%d", len(train_loader), len(val_loader))

    model = build_classifier(
        num_classes=config.num_classes,
        dropout=config.dropout,
        pretrained=True,
        device=config.device,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_acc = -1.0
    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        for images, labels in tqdm(train_loader, desc=f"MRI epoch {epoch}"):
            images, labels = images.to(config.device), labels.to(config.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running += float(loss.item())

        metrics = evaluate(model, val_loader, criterion, config.device)
        scheduler.step(metrics["loss"])
        logger.info(
            "Epoch %d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f",
            epoch,
            running / max(len(train_loader), 1),
            metrics["loss"],
            metrics["accuracy"],
        )
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            save_checkpoint(
                config.checkpoint_path,
                model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=metrics,
                config={"modality": "brain_mri", "labels": list(BRAIN_TUMOR_CLASSES)},
            )
            logger.info("Saved best MRI model -> %s", config.checkpoint_path)

    return config.checkpoint_path


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(BACKEND_ROOT.parent / ".env")
    train()
