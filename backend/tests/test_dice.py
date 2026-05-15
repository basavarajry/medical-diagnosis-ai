"""Dice and IoU metric tests."""

import numpy as np

from utils.dice_metric import dice_coefficient, iou_score


def test_perfect_dice() -> None:
    m = np.ones((32, 32), dtype=np.uint8)
    assert dice_coefficient(m, m) == 1.0
    assert iou_score(m, m) == 1.0


def test_zero_overlap() -> None:
    gt = np.zeros((16, 16), dtype=np.uint8)
    gt[0:8, 0:8] = 1
    pred = np.zeros((16, 16), dtype=np.uint8)
    pred[8:16, 8:16] = 1
    assert dice_coefficient(gt, pred) < 0.5
