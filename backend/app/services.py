"""Lazy-load ML models for the API."""

from __future__ import annotations

import logging

from app.state import app_state
from configs.model_config import get_model_config
from configs.report_config import get_report_config
from configs.segment_config import get_segment_config
from utils.inference import ChestXrayInference
from utils.segmentation_inference import SegmentationInference

logger = logging.getLogger(__name__)


def get_xray_predictor() -> ChestXrayInference:
    if app_state.xray_predictor is None:
        config = get_model_config()
        if not config.checkpoint_path.is_file():
            logger.warning("Classifier checkpoint missing: %s", config.checkpoint_path)
        app_state.xray_predictor = ChestXrayInference(config=config)
    return app_state.xray_predictor


def get_segmenter() -> SegmentationInference:
    if app_state.segmenter is None:
        config = get_segment_config()
        if not config.checkpoint_path.is_file():
            logger.warning("Segmenter checkpoint missing: %s", config.checkpoint_path)
        app_state.segmenter = SegmentationInference(config=config)
    return app_state.segmenter


def get_mri_predictor():
    from utils.mri_inference import get_mri_predictor as _factory

    if app_state.mri_predictor is None:
        app_state.mri_predictor = _factory()
    return app_state.mri_predictor


def get_covid_predictor():
    from utils.covid_inference import get_covid_predictor as _factory

    if app_state.covid_predictor is None:
        app_state.covid_predictor = _factory()
    return app_state.covid_predictor


def get_report_generator():
    from utils.report_inference import ReportInference

    if app_state.report_generator is None:
        config = get_report_config()
        if not config.checkpoint_path.is_file():
            logger.warning("Report checkpoint missing: %s", config.checkpoint_path)
        app_state.report_generator = ReportInference(config=config)
    return app_state.report_generator
