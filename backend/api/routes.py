"""
REST API routes for classification, segmentation, and report generation.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from PIL import Image

from app.services import (
    get_covid_predictor,
    get_mri_predictor,
    get_report_generator,
    get_segmenter,
    get_xray_predictor,
)
from app.state import app_state
from preprocessing.dicom_loader import DicomLoadError, preprocess_dicom_to_array
from utils.cloudwatch_logger import timed_inference
from utils.gradcam import gradcam_primary_base64

logger = logging.getLogger(__name__)

router = APIRouter()


def _suffix(filename: str) -> str:
    return Path(filename).suffix.lower()


async def _read_upload(file: UploadFile) -> tuple[bytes, str]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file upload")
    return data, file.filename or "upload"


def _bytes_to_rgb_array(data: bytes, filename: str) -> np.ndarray:
    suffix = _suffix(filename)
    if suffix in {".dcm", ".dicom"}:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            gray = preprocess_dicom_to_array(tmp_path, target_size=(224, 224))
            rgb = np.stack([gray, gray, gray], axis=-1)
            return (rgb * 255).astype(np.uint8)
        except DicomLoadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    try:
        import io

        pil = Image.open(io.BytesIO(data)).convert("RGB")
        return np.array(pil)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Unsupported image format: {exc}") from exc


@router.post("/predict/xray")
async def predict_xray(
    file: UploadFile = File(...),
    user_id: Optional[str] = Header(default="anonymous", alias="X-User-Id"),
) -> dict:
    """
    Classify chest X-ray with Grad-CAM explainability.

    Accepts DICOM, PNG, or JPEG uploads.
    """
    data, filename = await _read_upload(file)
    rgb = _bytes_to_rgb_array(data, filename)

    with timed_inference(app_state.cloudwatch, "/predict/xray", filename=filename):
        predictor = get_xray_predictor()
        tensor = predictor.preprocess(rgb)
        result = predictor.predict_tensor(tensor)
        gradcam_b64 = gradcam_primary_base64(
            predictor.model,
            tensor,
            rgb,
            result.probabilities,
        )

    response = {
        "probabilities": result.probabilities,
        "predicted_labels": result.predicted_labels,
        "confidence_scores": result.confidence_scores,
        "gradcam_heatmap": gradcam_b64,
        "filename": filename,
    }
    app_state.audit.log_prediction(filename, response, user_id=user_id or "anonymous", endpoint="/predict/xray")
    return response


@router.post("/predict/mri")
async def predict_mri(
    file: UploadFile = File(...),
    user_id: Optional[str] = Header(default="anonymous", alias="X-User-Id"),
) -> dict:
    """Classify brain MRI (glioma, meningioma, pituitary, notumor) with Grad-CAM."""
    data, filename = await _read_upload(file)
    rgb = _bytes_to_rgb_array(data, filename)

    with timed_inference(app_state.cloudwatch, "/predict/mri", filename=filename):
        predictor = get_mri_predictor()
        tensor = predictor.preprocess(rgb)
        result = predictor.predict_tensor(tensor)
        gradcam_b64 = gradcam_primary_base64(
            predictor.model,
            tensor,
            rgb,
            result.probabilities,
        )

    response = result.to_dict()
    response["gradcam_heatmap"] = gradcam_b64
    response["filename"] = filename
    app_state.audit.log_prediction(filename, response, user_id=user_id or "anonymous", endpoint="/predict/mri")
    return response


@router.post("/predict/covid")
async def predict_covid(
    file: UploadFile = File(...),
    user_id: Optional[str] = Header(default="anonymous", alias="X-User-Id"),
) -> dict:
    """Classify chest X-ray for COVID-19 radiography labels."""
    data, filename = await _read_upload(file)
    rgb = _bytes_to_rgb_array(data, filename)

    with timed_inference(app_state.cloudwatch, "/predict/covid", filename=filename):
        predictor = get_covid_predictor()
        tensor = predictor.preprocess(rgb)
        result = predictor.predict_tensor(tensor)
        gradcam_b64 = gradcam_primary_base64(
            predictor.model,
            tensor,
            rgb,
            result.probabilities,
        )

    response = result.to_dict()
    response["gradcam_heatmap"] = gradcam_b64
    response["filename"] = filename
    app_state.audit.log_prediction(filename, response, user_id=user_id or "anonymous", endpoint="/predict/covid")
    return response


@router.post("/segment")
async def segment_image(
    file: UploadFile = File(...),
    user_id: Optional[str] = Header(default="anonymous", alias="X-User-Id"),
) -> dict:
    """Run abnormality segmentation and return mask + overlay."""
    data, filename = await _read_upload(file)
    rgb = _bytes_to_rgb_array(data, filename)

    with timed_inference(app_state.cloudwatch, "/segment", filename=filename):
        try:
            seg_result = get_segmenter().predict(rgb)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    response = {
        "segmentation_mask": seg_result.mask_base64,
        "overlay_image": seg_result.overlay_base64,
        "dice_confidence": seg_result.dice_confidence,
        "filename": filename,
    }
    app_state.audit.log_prediction(filename, {"dice_confidence": seg_result.dice_confidence}, user_id=user_id or "anonymous", endpoint="/segment")
    return response


@router.post("/generate_report")
async def generate_report(
    file: UploadFile = File(...),
    user_id: Optional[str] = Header(default="anonymous", alias="X-User-Id"),
) -> dict:
    """Generate radiology-style findings and impression from an image."""
    data, filename = await _read_upload(file)
    rgb = _bytes_to_rgb_array(data, filename)

    with timed_inference(app_state.cloudwatch, "/generate_report", filename=filename):
        try:
            predictor = get_xray_predictor()
            tensor = predictor.preprocess(rgb)
            xray_result = predictor.predict_tensor(tensor)
            report = get_report_generator().generate(
                Image.fromarray(rgb),
                predicted_labels=xray_result.predicted_labels,
                probabilities=xray_result.probabilities,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Report generation failed")
            raise HTTPException(status_code=500, detail=f"Report generation failed: {exc}") from exc

    response = report.to_dict()
    response["filename"] = filename
    app_state.audit.log_prediction(filename, response, user_id=user_id or "anonymous", endpoint="/generate_report")
    return response
