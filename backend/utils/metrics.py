"""
Evaluation metrics for multi-label chest X-ray classification.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

logger = logging.getLogger(__name__)

ArrayLike = Union[np.ndarray, list]


def _to_numpy(arr: ArrayLike) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64)


def multilabel_accuracy(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    threshold: float = 0.5,
) -> float:
    """
    Element-wise label accuracy (Hamming-style mean correctness).

    Compares binarized predictions to ground truth across all label dimensions.

    Args:
        y_true: Ground truth, shape ``(N, C)`` (binary or probabilities).
        y_pred: Predictions (logits or probabilities), same shape.
        threshold: Binarization threshold when ``y_pred`` are continuous scores.

    Returns:
        Mean fraction of correctly predicted labels in ``[0, 1]``.
    """
    y_true_bin = _to_numpy(y_true)
    y_pred_arr = _to_numpy(y_pred)

    if y_pred_arr.max() > 1.0 or y_pred_arr.min() < 0.0:
        # Assume logits
        y_pred_bin = (y_pred_arr >= 0.0).astype(np.float64)
    elif y_pred_arr.max() <= 1.0 and y_pred_arr.min() >= 0.0 and not np.array_equal(
        y_pred_arr, y_pred_arr.astype(int)
    ):
        y_pred_bin = (y_pred_arr >= threshold).astype(np.float64)
    else:
        y_pred_bin = (y_pred_arr >= threshold).astype(np.float64)

    y_true_bin = (y_true_bin >= 0.5).astype(np.float64)
    return float((y_true_bin == y_pred_bin).mean())


def exact_match_ratio(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    threshold: float = 0.5,
) -> float:
    """
    Fraction of samples where every label matches (subset accuracy).

    Args:
        y_true: Shape ``(N, C)``.
        y_pred: Logits or probabilities, shape ``(N, C)``.
        threshold: Binarization threshold for predictions.

    Returns:
        Exact-match ratio in ``[0, 1]``.
    """
    y_true_bin = (_to_numpy(y_true) >= 0.5).astype(np.int8)
    y_pred_arr = _to_numpy(y_pred)
    if y_pred_arr.max() > 1.0 or y_pred_arr.min() < 0.0:
        y_pred_bin = (y_pred_arr >= 0.0).astype(np.int8)
    else:
        y_pred_bin = (y_pred_arr >= threshold).astype(np.int8)
    return float((y_true_bin == y_pred_bin).all(axis=1).mean())


def compute_roc_auc(
    y_true: ArrayLike,
    y_scores: ArrayLike,
    average: str = "macro",
) -> float:
    """
    Compute ROC-AUC for multi-label targets.

    Uses ``sklearn.metrics.roc_auc_score`` with macro averaging by default.
    Returns ``nan`` and logs a warning when AUC cannot be computed (e.g. a
    class has only one label value in the batch).

    Args:
        y_true: Binary ground truth, shape ``(N, C)``.
        y_scores: Predicted scores (probabilities or logits), shape ``(N, C)``.
        average: ``'macro'``, ``'micro'``, or ``'weighted'``.

    Returns:
        ROC-AUC score, or ``float('nan')`` if undefined.
    """
    y_true_arr = _to_numpy(y_true)
    y_scores_arr = _to_numpy(y_scores)

    # Sigmoid logits if values look unbounded
    if y_scores_arr.min() < 0.0 or y_scores_arr.max() > 1.0:
        y_scores_arr = 1.0 / (1.0 + np.exp(-np.clip(y_scores_arr, -50, 50)))

    try:
        auc = roc_auc_score(y_true_arr, y_scores_arr, average=average)
        return float(auc)
    except ValueError as exc:
        logger.warning("ROC-AUC could not be computed: %s", exc)
        return float("nan")


def multilabel_confusion_matrices(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    threshold: float = 0.5,
    label_names: Optional[list[str]] = None,
) -> dict[str, np.ndarray]:
    """
    Per-label 2×2 confusion matrices (TN, FP / FN, TP layout from sklearn).

    Args:
        y_true: Binary labels, shape ``(N, C)``.
        y_pred: Scores or binary predictions, shape ``(N, C)``.
        threshold: Threshold for continuous predictions.
        label_names: Optional names for each column in ``y_true``.

    Returns:
        Mapping ``label_name -> confusion_matrix`` (each matrix is 2×2).
    """
    y_true_arr = (_to_numpy(y_true) >= 0.5).astype(np.int64)
    y_pred_arr = _to_numpy(y_pred)
    if y_pred_arr.max() > 1.0 or y_pred_arr.min() < 0.0:
        y_pred_bin = (y_pred_arr >= 0.0).astype(np.int64)
    else:
        y_pred_bin = (y_pred_arr >= threshold).astype(np.int64)

    n_classes = y_true_arr.shape[1]
    names = label_names or [f"class_{i}" for i in range(n_classes)]
    if len(names) != n_classes:
        raise ValueError(f"Expected {n_classes} label names, got {len(names)}")

    matrices: dict[str, np.ndarray] = {}
    for idx, name in enumerate(names):
        matrices[name] = confusion_matrix(
            y_true_arr[:, idx],
            y_pred_bin[:, idx],
            labels=[0, 1],
        )
    return matrices


def aggregate_confusion_summary(
    confusion_matrices: dict[str, np.ndarray],
) -> dict[str, dict[str, int]]:
    """
    Summarize per-label confusion matrices into TP/FP/TN/FN counts.

    Args:
        confusion_matrices: Output of :func:`multilabel_confusion_matrices`.

    Returns:
        Nested dict ``{label: {tp, fp, tn, fn}}``.
    """
    summary: dict[str, dict[str, int]] = {}
    for label, cm in confusion_matrices.items():
        if cm.shape != (2, 2):
            logger.warning("Skipping %s: unexpected confusion matrix shape %s", label, cm.shape)
            continue
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        summary[label] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    return summary
