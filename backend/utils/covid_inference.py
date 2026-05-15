"""COVID-19 radiography inference."""

from __future__ import annotations

from typing import Optional

from configs.covid_config import CovidConfig, get_covid_config
from utils.covid_data_loader import COVID_RADIOGRAPHY_CLASSES
from utils.single_label_inference import SingleLabelClassifierInference, SingleLabelResult

__all__ = ["CovidConfig", "get_covid_config", "get_covid_predictor", "predict_covid_image", "SingleLabelResult"]


def get_covid_predictor(config: Optional[CovidConfig] = None) -> SingleLabelClassifierInference:
    cfg = config or get_covid_config()
    return SingleLabelClassifierInference(
        label_names=COVID_RADIOGRAPHY_CLASSES,
        checkpoint_path=cfg.checkpoint_path,
        modality="covid19",
        num_classes=cfg.num_classes,
        device=cfg.device,
        image_size=cfg.image_size,
        threshold=cfg.prediction_threshold,
    )


def predict_covid_image(image_path: str, config: Optional[CovidConfig] = None) -> dict:
    return get_covid_predictor(config).predict(image_path).to_dict()
