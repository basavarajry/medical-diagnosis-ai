"""
ResNet50-based multi-label chest X-ray disease classifier.

Supports training, inference, and checkpoint load/save with configurable
class count and dropout.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

logger = logging.getLogger(__name__)


class ChestXrayClassifier(nn.Module):
    """
    ResNet50 backbone with a dropout-regularized classification head.

    The head outputs raw logits (use ``BCEWithLogitsLoss`` during training
    and ``torch.sigmoid`` at inference).
    """

    def __init__(
        self,
        num_classes: int = 14,
        dropout: float = 0.5,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout_p = dropout

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet50(weights=weights)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Batch of images ``(N, 3, H, W)``.

        Returns:
            Logits of shape ``(N, num_classes)``.
        """
        return self.backbone(x)

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probabilities for a batch."""
        self.eval()
        return torch.sigmoid(self.forward(x))


def build_classifier(
    num_classes: int = 14,
    dropout: float = 0.5,
    pretrained: bool = True,
    device: Optional[torch.device | str] = None,
) -> ChestXrayClassifier:
    """
    Construct a classifier and optionally move it to ``device``.

    Args:
        num_classes: Number of disease labels.
        dropout: Dropout probability before the final linear layer.
        pretrained: Load ImageNet weights for the ResNet50 backbone.
        device: Target device; if ``None``, model stays on CPU until moved.

    Returns:
        Initialized :class:`ChestXrayClassifier`.
    """
    model = ChestXrayClassifier(
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
    )
    if device is not None:
        model = model.to(device)
        logger.info("Model moved to %s", device)
    return model


def save_checkpoint(
    path: Path | str,
    model: ChestXrayClassifier,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    metrics: Optional[dict[str, float]] = None,
    config: Optional[dict[str, Any]] = None,
) -> None:
    """
    Persist model (and optional training state) to disk.

    Args:
        path: Output ``.pth`` file.
        model: Classifier instance.
        optimizer: Optional optimizer for resume training.
        epoch: Last completed epoch index.
        metrics: Validation metrics at save time.
        config: Serializable hyperparameter snapshot.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "dropout": model.dropout_p,
        "metrics": metrics or {},
        "config": config or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(payload, path)
    logger.info("Checkpoint saved: %s", path)


def load_checkpoint(
    path: Path | str,
    model: Optional[ChestXrayClassifier] = None,
    *,
    device: Optional[torch.device | str] = None,
    strict: bool = True,
) -> tuple[ChestXrayClassifier, dict[str, Any]]:
    """
    Load weights from a checkpoint file.

    If ``model`` is ``None``, a new :class:`ChestXrayClassifier` is created
    using ``num_classes`` and ``dropout`` stored in the checkpoint.

    Args:
        path: Checkpoint ``.pth`` path.
        model: Existing model instance to load into.
        device: Map location for ``torch.load``.
        strict: Passed to ``load_state_dict``.

    Returns:
        ``(model, checkpoint_dict)`` with keys like ``epoch``, ``metrics``, ``config``.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    map_location = device if device is not None else "cpu"
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)

    num_classes = int(checkpoint.get("num_classes", 14))
    dropout = float(checkpoint.get("dropout", 0.5))

    if model is None:
        model = ChestXrayClassifier(num_classes=num_classes, dropout=dropout, pretrained=False)
    elif model.num_classes != num_classes:
        logger.warning(
            "Model num_classes=%d differs from checkpoint num_classes=%d",
            model.num_classes,
            num_classes,
        )

    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)

    if device is not None:
        model = model.to(device)

    model.eval()
    logger.info("Loaded checkpoint from %s (epoch=%s)", path, checkpoint.get("epoch", "?"))
    return model, checkpoint
