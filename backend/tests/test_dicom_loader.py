"""DICOM loader unit tests."""

from pathlib import Path

import numpy as np
import pytest

from preprocessing.dicom_loader import (
    DicomLoadError,
    normalize_pixel_array,
    preprocess_dicom_to_array,
    resize_image,
)


def test_resize_image_2d() -> None:
    image = np.random.rand(512, 512).astype(np.float32)
    out = resize_image(image, (224, 224))
    assert out.shape == (224, 224)


def test_normalize_pixel_array_range() -> None:
    arr = np.array([[0, 128], [255, 64]], dtype=np.uint8)
    out = normalize_pixel_array(arr)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_preprocess_missing_file_raises() -> None:
    with pytest.raises(DicomLoadError):
        preprocess_dicom_to_array(Path("/nonexistent/file.dcm"))


def test_labels_to_multihot() -> None:
    from utils.data_loader import labels_to_multihot

    vec = labels_to_multihot(["Pneumonia", "Effusion"])
    assert vec.sum() == 2.0
    assert len(vec) == 14
