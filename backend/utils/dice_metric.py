"""
Dice coefficient and IoU metrics for segmentation evaluation.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import numpy as np
import torch

logger = logging.getLogger(__name__)

ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_binary(arr: ArrayLike, threshold: float = 0.5) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    if arr.max() > 1.0 or arr.min() < 0.0:
        arr = 1.0 / (1.0 + np.exp(-np.clip(arr, -50, 50)))
    return (arr >= threshold).astype(np.uint8)


def dice_coefficient(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> float:
    """
    Dice similarity coefficient (F1 on pixels).

    Args:
        y_true: Ground-truth mask.
        y_pred: Predicted mask or logits.
        threshold: Binarization threshold.
        smooth: Stabilizer for empty masks.

    Returns:
        Dice score in [0, 1].
    """
    gt = _to_binary(y_true, threshold)
    pred = _to_binary(y_pred, threshold)
    intersection = float((gt & pred).sum())
    return (2.0 * intersection + smooth) / (gt.sum() + pred.sum() + smooth)


def iou_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> float:
    """
    Intersection-over-Union (Jaccard index).

    Returns:
        IoU in [0, 1].
    """
    gt = _to_binary(y_true, threshold)
    pred = _to_binary(y_pred, threshold)
    intersection = float((gt & pred).sum())
    union = float((gt | pred).sum())
    return (intersection + smooth) / (union + smooth)


def batch_mean_dice(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    threshold: float = 0.5,
) -> float:
    """Mean Dice across batch dimension ``(N, H, W)`` or ``(N, 1, H, W)``."""
    gt = _to_binary(y_true, threshold)
    pred = _to_binary(y_pred, threshold)
    if gt.ndim == 4:
        gt = gt.squeeze(1)
        pred = pred.squeeze(1)
    scores = [dice_coefficient(gt[i], pred[i], threshold=0.5) for i in range(gt.shape[0])]
    return float(np.mean(scores)) if scores else 0.0


def batch_mean_iou(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    threshold: float = 0.5,
) -> float:
    """Mean IoU across a batch."""
    gt = _to_binary(y_true, threshold)
    pred = _to_binary(y_pred, threshold)
    if gt.ndim == 4:
        gt = gt.squeeze(1)
        pred = pred.squeeze(1)
    scores = [iou_score(gt[i], pred[i], threshold=0.5) for i in range(gt.shape[0])]
    return float(np.mean(scores)) if scores else 0.0


def segmentation_confidence_from_dice(dice: float) -> float:
    """Map Dice score to a display confidence in [0, 1]."""
    return float(np.clip(dice, 0.0, 1.0))
