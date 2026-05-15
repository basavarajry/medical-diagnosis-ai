"""Metrics unit tests."""

import numpy as np

from utils.metrics import (
    compute_roc_auc,
    exact_match_ratio,
    multilabel_accuracy,
    multilabel_confusion_matrices,
)


def test_multilabel_accuracy_perfect() -> None:
    y = np.array([[1, 0], [0, 1]], dtype=np.float32)
    assert multilabel_accuracy(y, y, threshold=0.5) == 1.0


def test_exact_match_ratio() -> None:
    y_true = np.array([[1, 0], [0, 1]])
    y_pred = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert exact_match_ratio(y_true, y_pred, threshold=0.5) == 1.0


def test_compute_roc_auc_macro() -> None:
    y_true = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
    y_scores = np.array([[0.9, 0.1, 0.8], [0.2, 0.85, 0.3], [0.75, 0.4, 0.2]])
    auc = compute_roc_auc(y_true, y_scores, average="macro")
    assert auc > 0.5


def test_confusion_matrices_keys() -> None:
    y_true = np.array([[1, 0], [0, 1]])
    y_pred = np.array([[1, 0], [0, 1]])
    cms = multilabel_confusion_matrices(y_true, y_pred, label_names=["a", "b"])
    assert set(cms.keys()) == {"a", "b"}
    assert cms["a"].shape == (2, 2)
