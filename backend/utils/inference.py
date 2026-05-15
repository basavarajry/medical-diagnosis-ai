"""
Inference utilities for the chest X-ray multi-label classifier.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image

from configs.model_config import ModelConfig, get_model_config
from models.classifier import ChestXrayClassifier, build_classifier, load_checkpoint
from utils.data_loader import CHEST_XRAY14_LABELS, get_val_transforms

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


@dataclass
class PredictionResult:
    """Structured output from a single-image inference."""

    probabilities: dict[str, float]
    predicted_labels: list[str]
    confidence_scores: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "probabilities": self.probabilities,
            "predicted_labels": self.predicted_labels,
            "confidence_scores": self.confidence_scores,
        }


class ChestXrayInference:
    """
    Load a trained checkpoint and run multi-label prediction on chest X-rays.
    """

    def __init__(
        self,
        checkpoint_path: Optional[PathLike] = None,
        config: Optional[ModelConfig] = None,
        label_names: tuple[str, ...] = CHEST_XRAY14_LABELS,
    ) -> None:
        self.config = config or get_model_config()
        self.checkpoint_path = Path(checkpoint_path or self.config.checkpoint_path)
        self.label_names = label_names
        self.threshold = self.config.prediction_threshold
        self.device = self.config.device

        if self.checkpoint_path.is_file():
            self.model, self._checkpoint_meta = load_checkpoint(
                self.checkpoint_path,
                device=self.device,
            )
        else:
            logger.warning(
                "Classifier checkpoint not found: %s — using ImageNet-pretrained weights",
                self.checkpoint_path,
            )
            self.model = build_classifier(
                num_classes=self.config.num_classes,
                dropout=self.config.dropout,
                pretrained=True,
                device=self.device,
            )
            self._checkpoint_meta = {}
        self.model.eval()
        self.transform = get_val_transforms(self.config.image_size)
        logger.info(
            "Inference ready | checkpoint=%s | device=%s | threshold=%.2f",
            self.checkpoint_path,
            self.device,
            self.threshold,
        )

    def preprocess(self, image: Union[PathLike, np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Load and transform an image into a model-ready tensor ``(1, 3, H, W)``.

        Args:
            image: File path, PIL image, or RGB ``numpy`` array ``(H, W, 3)``.

        Returns:
            Batch tensor on ``self.device``.
        """
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image).convert("RGB")
            array = np.array(pil_image)
        elif isinstance(image, Image.Image):
            array = np.array(image.convert("RGB"))
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            array = arr

        tensor = self.transform(image=array)["image"]
        return tensor.unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict_tensor(self, batch: torch.Tensor) -> PredictionResult:
        """
        Run inference on a preprocessed batch of shape ``(1, 3, H, W)``.

        Returns:
            :class:`PredictionResult` for the first item in the batch.
        """
        logits = self.model(batch)
        probs = torch.sigmoid(logits)[0].cpu().numpy()
        return self._probs_to_result(probs)

    def predict(self, image: Union[PathLike, np.ndarray, Image.Image]) -> PredictionResult:
        """
        End-to-end prediction from an image path or array.

        Returns:
            Probabilities, active labels (thresholded), and per-label confidences.
        """
        batch = self.preprocess(image)
        return self.predict_tensor(batch)

    def predict_batch(
        self,
        images: list[Union[PathLike, np.ndarray, Image.Image]],
    ) -> list[PredictionResult]:
        """Run inference on multiple images sequentially."""
        return [self.predict(img) for img in images]

    def _probs_to_result(self, probs: np.ndarray) -> PredictionResult:
        prob_map = {
            name: float(probs[i]) for i, name in enumerate(self.label_names) if i < len(probs)
        }
        predicted = [name for name, p in prob_map.items() if p >= self.threshold]
        # Confidence = probability for positive predictions; for negatives, 1 - p
        confidence = {
            name: float(p if p >= self.threshold else 1.0 - p)
            for name, p in prob_map.items()
        }
        return PredictionResult(
            probabilities=prob_map,
            predicted_labels=predicted,
            confidence_scores=confidence,
        )


def load_predictor(
    checkpoint_path: Optional[PathLike] = None,
    config: Optional[ModelConfig] = None,
) -> ChestXrayInference:
    """Factory for :class:`ChestXrayInference`."""
    return ChestXrayInference(checkpoint_path=checkpoint_path, config=config)


def predict_image(
    image_path: PathLike,
    checkpoint_path: Optional[PathLike] = None,
    threshold: float = 0.5,
) -> dict:
    """
    Convenience function: load model once and predict a single image.

    Args:
        image_path: Path to PNG/JPEG chest X-ray.
        checkpoint_path: Optional override for ``.pth`` weights.
        threshold: Decision threshold (updates config before inference).

    Returns:
        Dictionary with probabilities, predicted labels, and confidence scores.
    """
    config = get_model_config()
    config.prediction_threshold = threshold
    predictor = ChestXrayInference(checkpoint_path=checkpoint_path, config=config)
    return predictor.predict(image_path).to_dict()
