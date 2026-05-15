"""
Train the NIH ChestX-ray14 multi-label ResNet50 classifier.

Usage (from ``backend/`` with ``PYTHONPATH=.``):

    python train_classifier.py

Override paths via ``.env`` or environment variables (see ``configs.model_config``).
"""

from __future__ import annotations

import logging
import random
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

from configs.model_config import ModelConfig, get_model_config
from models.classifier import ChestXrayClassifier, build_classifier, save_checkpoint
from utils.data_loader import create_chest_xray_dataloaders, load_chest_xray_paths_from_env
from utils.metrics import compute_roc_auc, exact_match_ratio, multilabel_accuracy

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
BACKEND_ROOT = Path(__file__).resolve().parent


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "train_classifier.log"

    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Reproducibility for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate(
    model: ChestXrayClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Validation pass: loss, Hamming accuracy, exact-match ratio, macro ROC-AUC.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_labels: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += float(loss.item())
        n_batches += 1

        all_labels.append(labels.cpu().numpy())
        all_logits.append(logits.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    y_logits = np.concatenate(all_logits, axis=0)
    avg_loss = total_loss / max(n_batches, 1)

    return {
        "loss": avg_loss,
        "accuracy": multilabel_accuracy(y_true, y_logits, threshold=threshold),
        "exact_match": exact_match_ratio(y_true, y_logits, threshold=threshold),
        "auc": compute_roc_auc(y_true, y_logits, average="macro"),
    }


def train_one_epoch(
    model: ChestXrayClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Single training epoch; returns mean batch loss."""
    model.train()
    running_loss = 0.0
    n_batches = 0

    progress = tqdm(loader, desc="Train", leave=False)
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_loss = float(loss.item())
        running_loss += batch_loss
        n_batches += 1
        progress.set_postfix(loss=f"{batch_loss:.4f}")

    return running_loss / max(n_batches, 1)


class EarlyStopping:
    """Stop training when validation loss does not improve."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: Optional[float] = None
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> None:
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
            logger.info("Early stopping triggered (patience=%d)", self.patience)


def train(config: Optional[ModelConfig] = None) -> Path:
    """
    Full training loop with checkpointing and early stopping.

    Returns:
        Path to the best saved checkpoint.
    """
    config = config or get_model_config()
    setup_logging(config.log_dir)
    set_seed(config.seed)

    csv_path, images_dir = load_chest_xray_paths_from_env()
    if config.csv_path.exists():
        csv_path = config.csv_path
    if config.images_dir.is_dir():
        images_dir = config.images_dir

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}. Download NIH ChestX-ray14 and set CHEST_XRAY_CSV."
        )
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Images directory not found: {images_dir}. Set CHEST_XRAY_IMAGES_DIR."
        )

    logger.info("Device: %s", config.device)
    logger.info("CSV: %s | Images: %s", csv_path, images_dir)

    train_loader, val_loader = create_chest_xray_dataloaders(
        csv_path=csv_path,
        images_dir=images_dir,
        batch_size=config.batch_size,
        image_size=config.image_size,
        val_split=config.val_split,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))

    model = build_classifier(
        num_classes=config.num_classes,
        dropout=config.dropout,
        pretrained=config.pretrained,
        device=config.device,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
        verbose=True,
    )
    early_stop = EarlyStopping(patience=config.early_stopping_patience)

    best_auc = -1.0
    best_metrics: dict[str, float] = {}

    for epoch in range(1, config.epochs + 1):
        logger.info("Epoch %d/%d", epoch, config.epochs)
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, config.device)
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            config.device,
            threshold=config.prediction_threshold,
        )
        scheduler.step(val_metrics["loss"])

        logger.info(
            "Epoch %d | train_loss=%.4f | val_loss=%.4f | acc=%.4f | exact=%.4f | auc=%.4f",
            epoch,
            train_loss,
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics["exact_match"],
            val_metrics["auc"],
        )

        # Save checkpoint with best macro AUC (fallback to lowest val loss if AUC is nan)
        current_auc = val_metrics["auc"]
        is_best = False
        if not np.isnan(current_auc) and current_auc > best_auc:
            best_auc = current_auc
            best_metrics = val_metrics.copy()
            is_best = True
        elif np.isnan(current_auc) and (
            not best_metrics or val_metrics["loss"] < best_metrics.get("loss", float("inf"))
        ):
            best_metrics = val_metrics.copy()
            is_best = True

        if is_best:
            save_checkpoint(
                config.checkpoint_path,
                model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=val_metrics,
                config={
                    "image_size": config.image_size,
                    "num_classes": config.num_classes,
                    "learning_rate": config.learning_rate,
                    "batch_size": config.batch_size,
                },
            )
            logger.info("Saved best checkpoint → %s", config.checkpoint_path)

        early_stop.step(val_metrics["loss"])
        if early_stop.should_stop:
            logger.info("Stopping early at epoch %d", epoch)
            break

    if not config.checkpoint_path.is_file():
        logger.warning("No improvement recorded; saving final weights.")
        save_checkpoint(config.checkpoint_path, model, optimizer=optimizer, epoch=config.epochs)

    logger.info("Training complete. Best checkpoint: %s", config.checkpoint_path)
    return config.checkpoint_path


def main() -> None:
    from dotenv import load_dotenv

    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")
    train()


if __name__ == "__main__":
    main()
