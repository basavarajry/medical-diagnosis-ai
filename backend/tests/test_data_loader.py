"""ChestX-ray14 data loader unit tests."""

import numpy as np

from utils.data_loader import (
    CHEST_XRAY14_LABELS,
    labels_to_multihot,
    parse_finding_labels,
)


def test_parse_finding_labels_multilabel() -> None:
    raw = "Pneumonia|Effusion|Infiltration"
    labels = parse_finding_labels(raw)
    assert labels == ["Pneumonia", "Effusion", "Infiltration"]


def test_parse_no_finding() -> None:
    assert parse_finding_labels("No Finding") == []


def test_labels_to_multihot_shape_and_values() -> None:
    vec = labels_to_multihot(["Hernia"])
    assert vec.shape == (len(CHEST_XRAY14_LABELS),)
    assert vec[CHEST_XRAY14_LABELS.index("Hernia")] == 1.0
    assert vec.sum() == 1.0


def test_unknown_label_warns_but_continues() -> None:
    vec = labels_to_multihot(["UnknownDisease", "Edema"])
    assert vec[CHEST_XRAY14_LABELS.index("Edema")] == 1.0
    assert vec.sum() == 1.0
