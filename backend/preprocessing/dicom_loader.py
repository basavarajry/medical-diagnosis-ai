"""
DICOM loading and preprocessing for model inference pipelines.

Handles metadata extraction, pixel normalization, grayscale conversion,
and resizing to a fixed spatial resolution.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Union

import cv2
import numpy as np
import pydicom
from pydicom.dataset import FileDataset
from pydicom.errors import InvalidDicomError

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

DEFAULT_TARGET_SIZE: tuple[int, int] = (224, 224)


class DicomLoadError(Exception):
    """Raised when a DICOM file cannot be read or preprocessed."""


def load_dicom(file_path: PathLike) -> FileDataset:
    """
    Load a DICOM file with pydicom.

    Args:
        file_path: Path to the ``.dcm`` file.

    Returns:
        pydicom ``FileDataset``.

    Raises:
        DicomLoadError: If the file is missing, corrupt, or not valid DICOM.
    """
    path = Path(file_path)
    if not path.is_file():
        raise DicomLoadError(f"DICOM file not found: {path}")

    try:
        dataset = pydicom.dcmread(str(path), force=False)
    except InvalidDicomError as exc:
        logger.error("Invalid DICOM format: %s", path)
        raise DicomLoadError(f"Invalid DICOM file: {path}") from exc
    except Exception as exc:
        logger.error("Failed to read DICOM %s: %s", path, exc)
        raise DicomLoadError(f"Could not read DICOM file: {path}") from exc

    if not hasattr(dataset, "pixel_array"):
        raise DicomLoadError(f"DICOM file has no pixel data: {path}")

    return dataset


def load_dicom_metadata(file_path: PathLike) -> dict[str, Any]:
    """
    Extract clinically relevant metadata from a DICOM study.

    Args:
        file_path: Path to the DICOM file.

    Returns:
        Dictionary of metadata fields (string-safe values).

    Raises:
        DicomLoadError: On read failure.
    """
    dataset = load_dicom(file_path)

    def _safe_get(tag: str, default: Any = None) -> Any:
        value = getattr(dataset, tag, default)
        if value is None:
            return default
        # Multi-value elements and pydicom types → JSON-serializable
        if hasattr(value, "original_string"):
            return str(value)
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value]
        return str(value) if not isinstance(value, (int, float, bool)) else value

    metadata: dict[str, Any] = {
        "patient_id": _safe_get("PatientID", ""),
        "study_date": _safe_get("StudyDate", ""),
        "modality": _safe_get("Modality", ""),
        "body_part": _safe_get("BodyPartExamined", ""),
        "study_description": _safe_get("StudyDescription", ""),
        "series_description": _safe_get("SeriesDescription", ""),
        "manufacturer": _safe_get("Manufacturer", ""),
        "rows": int(getattr(dataset, "Rows", 0) or 0),
        "columns": int(getattr(dataset, "Columns", 0) or 0),
        "photometric_interpretation": _safe_get("PhotometricInterpretation", ""),
        "window_center": _safe_get("WindowCenter"),
        "window_width": _safe_get("WindowWidth"),
        "rescale_intercept": float(getattr(dataset, "RescaleIntercept", 0.0) or 0.0),
        "rescale_slope": float(getattr(dataset, "RescaleSlope", 1.0) or 1.0),
    }
    return metadata


def _apply_rescale(pixel_array: np.ndarray, dataset: FileDataset) -> np.ndarray:
    """Apply DICOM rescale slope and intercept when present."""
    slope = float(getattr(dataset, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0) or 0.0)
    return pixel_array.astype(np.float32) * slope + intercept


def _to_grayscale_uint8(pixel_array: np.ndarray, dataset: FileDataset) -> np.ndarray:
    """
    Convert pixel data to single-channel uint8.

    Handles MONOCHROME1 (inverted) and multi-frame / RGB inputs.
    """
    arr = np.asarray(pixel_array)

    # Multi-frame: use first frame
    if arr.ndim == 3 and arr.shape[0] < arr.shape[-1]:
        arr = arr[0]

    # RGB or multi-channel → luminance
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = cv2.cvtColor(arr.astype(np.float32), cv2.COLOR_BGR2GRAY if arr.shape[-1] == 3 else cv2.COLOR_BGRA2GRAY)

    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise DicomLoadError(f"Unsupported pixel array shape: {arr.shape}")

    photometric = str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2"))
    arr = arr.astype(np.float32)

    # Windowing: use DICOM window if available, else min-max
    wc = getattr(dataset, "WindowCenter", None)
    ww = getattr(dataset, "WindowWidth", None)
    if wc is not None and ww is not None:
        wc = float(wc[0]) if hasattr(wc, "__len__") and not isinstance(wc, (str, bytes)) else float(wc)
        ww = float(ww[0]) if hasattr(ww, "__len__") and not isinstance(ww, (str, bytes)) else float(ww)
        low = wc - ww / 2.0
        high = wc + ww / 2.0
        arr = np.clip(arr, low, high)
    else:
        p_low, p_high = np.percentile(arr, (1, 99))
        if p_high > p_low:
            arr = np.clip(arr, p_low, p_high)

    arr = arr - arr.min()
    denom = arr.max() - arr.min()
    if denom > 1e-8:
        arr = arr / denom
    else:
        arr = np.zeros_like(arr)

    if photometric.upper() == "MONOCHROME1":
        arr = 1.0 - arr

    return (arr * 255.0).astype(np.uint8)


def normalize_pixel_array(
    pixel_array: np.ndarray,
    dataset: FileDataset | None = None,
) -> np.ndarray:
    """
    Normalize raw DICOM pixels to float32 in [0, 1].

    Args:
        pixel_array: Raw or rescaled pixel data.
        dataset: Optional dataset for rescale and photometric rules.

    Returns:
        Normalized 2D float32 array in [0, 1].
    """
    if dataset is not None:
        pixel_array = _apply_rescale(pixel_array, dataset)
        gray = _to_grayscale_uint8(pixel_array, dataset)
    else:
        gray = pixel_array.astype(np.float32)
        if gray.max() > 1.0:
            gray = gray / 255.0 if gray.max() <= 255.0 else (gray - gray.min()) / (gray.max() - gray.min() + 1e-8)
        gray = (gray * 255).astype(np.uint8) if gray.max() <= 1.0 else gray.astype(np.uint8)

    normalized = gray.astype(np.float32) / 255.0
    return np.clip(normalized, 0.0, 1.0)


def resize_image(
    image: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> np.ndarray:
    """
    Resize a 2D image to ``target_size`` (width, height) using area interpolation.

    Args:
        image: 2D array (H, W) or (H, W, C).
        target_size: ``(width, height)``.

    Returns:
        Resized array with same channel semantics as input.
    """
    width, height = target_size
    if image.ndim == 2:
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def preprocess_dicom_to_array(
    file_path: PathLike,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> np.ndarray:
    """
    Full DICOM preprocessing pipeline for model input.

    Load → rescale → grayscale → normalize → resize.

    Args:
        file_path: Path to DICOM file.
        target_size: Output spatial size ``(width, height)``.

    Returns:
        Float32 numpy array of shape ``(H, W)`` with values in [0, 1].

    Raises:
        DicomLoadError: On corrupt or unsupported files.
    """
    try:
        dataset = load_dicom(file_path)
        raw = dataset.pixel_array
        normalized = normalize_pixel_array(raw, dataset)
        resized = resize_image(normalized, target_size)
        return resized.astype(np.float32)
    except DicomLoadError:
        raise
    except Exception as exc:
        logger.exception("DICOM preprocessing failed for %s", file_path)
        raise DicomLoadError(f"Preprocessing failed: {file_path}") from exc


# Convenience alias matching task spec
def load_and_preprocess(
    file_path: PathLike,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> np.ndarray:
    """Alias for :func:`preprocess_dicom_to_array`."""
    return preprocess_dicom_to_array(file_path, target_size=target_size)
