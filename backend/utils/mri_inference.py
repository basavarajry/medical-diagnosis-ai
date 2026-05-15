"""Brain Tumor MRI inference."""

from __future__ import annotations

from typing import Optional

from configs.mri_config import MriConfig, get_mri_config
from utils.mri_data_loader import BRAIN_TUMOR_CLASSES
from utils.single_label_inference import SingleLabelClassifierInference, SingleLabelResult


def get_mri_predictor(config: Optional[MriConfig] = None) -> SingleLabelClassifierInference:
    cfg = config or get_mri_config()
    return SingleLabelClassifierInference(
        label_names=BRAIN_TUMOR_CLASSES,
        checkpoint_path=cfg.checkpoint_path,
        modality="brain_mri",
        num_classes=cfg.num_classes,
        device=cfg.device,
        image_size=cfg.image_size,
        threshold=cfg.prediction_threshold,
    )


def predict_mri_image(image_path: str, config: Optional[MriConfig] = None) -> dict:
    return get_mri_predictor(config).predict(image_path).to_dict()
