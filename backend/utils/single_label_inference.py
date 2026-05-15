"""
Shared single-label classifier inference (Brain MRI, COVID-19 radiography).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from models.classifier import ChestXrayClassifier, build_classifier, load_checkpoint
from utils.data_loader import get_val_transforms

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


@dataclass
class SingleLabelResult:
    """Single-label prediction with full probability distribution."""

    predicted_class: str
    predicted_index: int
    confidence: float
    probabilities: dict[str, float]
    modality: str

    def to_dict(self) -> dict:
        return {
            "modality": self.modality,
            "predicted_class": self.predicted_class,
            "predicted_label": self.predicted_class,
            "predicted_index": self.predicted_index,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            # Frontend compatibility with chest multi-label view
            "predicted_labels": [self.predicted_class],
            "confidence_scores": {self.predicted_class: self.confidence},
        }


class SingleLabelClassifierInference:
    """ResNet50 single-label inference for MRI or COVID chest X-ray models."""

    def __init__(
        self,
        label_names: Sequence[str],
        checkpoint_path: PathLike,
        modality: str,
        *,
        num_classes: Optional[int] = None,
        device: Optional[torch.device] = None,
        image_size: int = 224,
        threshold: float = 0.5,
    ) -> None:
        self.label_names = tuple(label_names)
        self.modality = modality
        self.checkpoint_path = Path(checkpoint_path)
        self.image_size = image_size
        self.threshold = threshold
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_classes = num_classes or len(self.label_names)

        if self.checkpoint_path.is_file():
            self.model, _ = load_checkpoint(self.checkpoint_path, device=self.device)
        else:
            logger.warning(
                "%s checkpoint missing (%s); using ImageNet-pretrained ResNet50 (%d classes)",
                modality,
                self.checkpoint_path,
                n_classes,
            )
            self.model = build_classifier(
                num_classes=n_classes,
                pretrained=True,
                device=self.device,
            )

        self.model.eval()

    def preprocess(self, image: Union[PathLike, np.ndarray, Image.Image]) -> torch.Tensor:
        if isinstance(image, (str, Path)):
            array = np.array(Image.open(image).convert("RGB"))
        elif isinstance(image, Image.Image):
            array = np.array(image.convert("RGB"))
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            array = arr

        tensor = get_val_transforms(self.image_size)(image=array)["image"]
        return tensor.unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict_tensor(self, batch: torch.Tensor) -> SingleLabelResult:
        logits = self.model(batch)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        prob_map = {name: float(probs[i]) for i, name in enumerate(self.label_names) if i < len(probs)}
        predicted = self.label_names[idx]
        confidence = float(probs[idx])
        return SingleLabelResult(
            predicted_class=predicted,
            predicted_index=idx,
            confidence=confidence,
            probabilities=prob_map,
            modality=self.modality,
        )

    def predict(self, image: Union[PathLike, np.ndarray, Image.Image]) -> SingleLabelResult:
        return self.predict_tensor(self.preprocess(image))
