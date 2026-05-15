"""
Mask R-CNN segmenter for abnormal region detection.

Two classes: background (0) and abnormal region (1).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

logger = logging.getLogger(__name__)

NUM_CLASSES = 2  # background + abnormal


class AbnormalitySegmenter(nn.Module):
    """
    Wrapper around ``maskrcnn_resnet50_fpn`` for binary abnormality segmentation.
    """

    def __init__(self, pretrained: bool = True, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.num_classes = num_classes
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        self.model = maskrcnn_resnet50_fpn(weights=weights)

        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        in_features_mask = self.model.roi_heads.mask_predictor.conv5_mask.in_channels
        self.model.roi_heads.mask_predictor = MaskRCNNPredictor(
            in_features_mask, 256, num_classes
        )

    def forward(
        self,
        images: list[torch.Tensor],
        targets: Optional[list[dict[str, torch.Tensor]]] = None,
    ) -> Any:
        return self.model(images, targets)

    @torch.inference_mode()
    def predict_masks(self, image: torch.Tensor, score_threshold: float = 0.5) -> torch.Tensor:
        """
        Run inference and return a single combined binary mask ``(H, W)``.

        Args:
            image: CHW float tensor in [0, 1].
            score_threshold: Minimum detection score to include.

        Returns:
            Float mask ``(H, W)`` with values in {0, 1}.
        """
        self.eval()
        outputs = self.model([image])[0]
        h, w = image.shape[-2:]
        combined = torch.zeros((h, w), device=image.device)

        if len(outputs["masks"]) == 0:
            return combined.cpu()

        for mask, score, label in zip(outputs["masks"], outputs["scores"], outputs["labels"]):
            if score < score_threshold:
                continue
            if int(label) == 0:
                continue
            m = mask.squeeze() > 0.5
            combined = torch.maximum(combined, m.float())

        return combined.cpu()


def build_segmenter(
    pretrained: bool = True,
    device: Optional[torch.device | str] = None,
) -> AbnormalitySegmenter:
    model = AbnormalitySegmenter(pretrained=pretrained)
    if device is not None:
        model = model.to(device)
    return model


def save_segmenter_checkpoint(
    path: Path | str,
    model: AbnormalitySegmenter,
    *,
    epoch: int = 0,
    metrics: Optional[dict[str, float]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "metrics": metrics or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)
    logger.info("Segmenter checkpoint saved: %s", path)


def load_segmenter_checkpoint(
    path: Path | str,
    model: Optional[AbnormalitySegmenter] = None,
    device: Optional[torch.device | str] = None,
) -> tuple[AbnormalitySegmenter, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Segmenter checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device or "cpu", weights_only=False)
    if model is None:
        model = AbnormalitySegmenter(pretrained=False, num_classes=int(checkpoint.get("num_classes", NUM_CLASSES)))
    model.load_state_dict(checkpoint["model_state_dict"])
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, checkpoint
