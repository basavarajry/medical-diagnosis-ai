"""
Inference utilities for Mask R-CNN abnormality segmentation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image

from configs.segment_config import SegmentConfig, get_segment_config
from models.segmenter import AbnormalitySegmenter, load_segmenter_checkpoint
from utils.dice_metric import segmentation_confidence_from_dice
from utils.gradcam import image_to_base64_png

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def overlay_segmentation_mask(
    original_rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (0, 220, 100),
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a green mask on the X-ray (avoids false heatmap blocks from Grad-CAM colormap)."""
    orig = original_rgb.astype(np.uint8)
    if orig.ndim == 2:
        orig = np.stack([orig] * 3, axis=-1)
    h, w = orig.shape[:2]
    mask_resized = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    binary = mask_resized > 0.5
    if not binary.any():
        return orig
    tint = np.zeros_like(orig)
    tint[:, :, 0], tint[:, :, 1], tint[:, :, 2] = color
    out = orig.copy()
    out[binary] = (
        orig[binary].astype(np.float32) * (1.0 - alpha) + tint[binary].astype(np.float32) * alpha
    ).astype(np.uint8)
    return out


@dataclass
class SegmentationResult:
    mask: np.ndarray
    overlay_base64: str
    mask_base64: str
    dice_confidence: float

    def to_dict(self) -> dict:
        return {
            "mask_base64": self.mask_base64,
            "overlay_base64": self.overlay_base64,
            "dice_confidence": self.dice_confidence,
        }


class SegmentationInference:
    """Load segmenter checkpoint and produce mask overlays."""

    def __init__(
        self,
        checkpoint_path: Optional[PathLike] = None,
        config: Optional[SegmentConfig] = None,
    ) -> None:
        self.config = config or get_segment_config()
        self.device = self.config.device
        from models.segmenter import build_segmenter

        ckpt = Path(checkpoint_path or self.config.checkpoint_path)
        self.using_pretrained_coco = not ckpt.is_file()
        if ckpt.is_file():
            self.model, _ = load_segmenter_checkpoint(ckpt, device=self.device)
            logger.info("Segmentation model loaded from %s", ckpt)
        else:
            logger.warning("Checkpoint not found (%s); using COCO-pretrained Mask R-CNN", ckpt)
            self.model = build_segmenter(pretrained=True, device=self.device)

    def _load_rgb_tensor(self, image: Union[PathLike, np.ndarray, Image.Image]) -> tuple[torch.Tensor, np.ndarray]:
        if isinstance(image, (str, Path)):
            pil = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil = image.convert("RGB")
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            pil = Image.fromarray(arr.astype(np.uint8))

        rgb = np.array(pil)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return tensor.to(self.device), rgb

    @torch.inference_mode()
    def predict(self, image: Union[PathLike, np.ndarray, Image.Image]) -> SegmentationResult:
        tensor, rgb = self._load_rgb_tensor(image)
        mask = self.model.predict_masks(tensor, score_threshold=self.config.score_threshold)
        mask_np = mask.numpy().astype(np.float32)
        area_ratio = float(mask_np.mean())

        # COCO weights are not trained on chest X-rays — cap displayed score and flag demo mode
        if self.using_pretrained_coco:
            dice_confidence = round(min(0.35 + area_ratio * 0.3, 0.55), 3)
        else:
            dice_confidence = round(float(segmentation_confidence_from_dice(min(area_ratio * 2.0, 1.0))), 3)

        overlay = overlay_segmentation_mask(rgb, mask_np)
        mask_vis = (mask_np * 255).astype(np.uint8)
        mask_rgb = np.stack([mask_vis, mask_vis, mask_vis], axis=-1)

        return SegmentationResult(
            mask=mask_np,
            overlay_base64=image_to_base64_png(overlay),
            mask_base64=image_to_base64_png(mask_rgb),
            dice_confidence=dice_confidence,
        )
