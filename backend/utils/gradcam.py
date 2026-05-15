"""
Grad-CAM explainability for ResNet50-based chest X-ray classifiers.

Hooks ``layer4`` activations and gradients to produce pathology-specific
heatmaps overlaid on the input image, returned as base64 PNG.
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Optional, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from models.classifier import ChestXrayClassifier
from utils.data_loader import CHEST_XRAY14_LABELS

logger = logging.getLogger(__name__)


def normalize_heatmap(cam: np.ndarray) -> np.ndarray:
    """Scale CAM to [0, 1] with numerical stability."""
    cam = np.asarray(cam, dtype=np.float32)
    cam = cam - cam.min()
    denom = cam.max()
    if denom > 1e-8:
        cam = cam / denom
    return cam


def apply_colormap(heatmap: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """
    Apply an OpenCV colormap to a normalized heatmap.

    Returns:
        RGB uint8 image ``(H, W, 3)``.
    """
    heat_uint8 = (normalize_heatmap(heatmap) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_uint8, colormap)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def overlay_heatmap(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Blend a colormap heatmap onto an RGB image.

    Args:
        original_rgb: ``(H, W, 3)`` uint8 or float.
        heatmap: 2D CAM, any range (will be normalized).
        alpha: Heatmap blend weight.

    Returns:
        Blended RGB uint8 ``(H, W, 3)``.
    """
    if original_rgb.dtype != np.uint8:
        orig = (np.clip(original_rgb, 0, 1) * 255).astype(np.uint8)
    else:
        orig = original_rgb.copy()

    if orig.ndim == 2:
        orig = cv2.cvtColor(orig, cv2.COLOR_GRAY2RGB)

    h, w = orig.shape[:2]
    heat_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    colored = apply_colormap(heat_resized)
    blended = cv2.addWeighted(orig, 1.0 - alpha, colored, alpha, 0)
    return blended


def numpy_to_pil(image: np.ndarray) -> Image.Image:
    """Convert RGB or grayscale numpy array to PIL."""
    if image.ndim == 2:
        return Image.fromarray(image.astype(np.uint8), mode="L")
    return Image.fromarray(image.astype(np.uint8), mode="RGB")


def image_to_base64_png(image: Union[np.ndarray, Image.Image]) -> str:
    """Encode an image as a base64 PNG data URL payload (raw base64 string)."""
    if isinstance(image, np.ndarray):
        pil = numpy_to_pil(image)
    else:
        pil = image
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


class GradCAM:
    """
    Grad-CAM for :class:`ChestXrayClassifier` (ResNet50 ``layer4``).
    """

    def __init__(self, model: ChestXrayClassifier) -> None:
        self.model = model
        self.model.eval()
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._hooks: list = []
        target_layer = model.backbone.layer4
        self._register_hooks(target_layer)

    def _register_hooks(self, layer: nn.Module) -> None:
        def forward_hook(_module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
            self._activations = output.detach()

        def backward_hook(_module: nn.Module, _gin: tuple, grad_out: tuple) -> None:
            self._gradients = grad_out[0].detach()

        self._hooks.append(layer.register_forward_hook(forward_hook))
        self._hooks.append(layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
    ) -> np.ndarray:
        """
        Compute a 2D Grad-CAM map for ``target_class``.

        Args:
            input_tensor: ``(1, 3, H, W)`` on the same device as the model.
            target_class: Disease index (0–13 for ChestX-ray14).

        Returns:
            Normalized heatmap ``(h, w)`` in [0, 1].
        """
        self.model.zero_grad(set_to_none=True)
        input_tensor = input_tensor.requires_grad_(True)
        logits = self.model(input_tensor)
        score = logits[0, target_class]
        score.backward(retain_graph=False)

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1).squeeze(0)
        cam = torch.relu(cam).cpu().numpy()
        return normalize_heatmap(cam)

    def visualize_pathology(
        self,
        input_tensor: torch.Tensor,
        original_rgb: np.ndarray,
        target_class: int,
        label_name: Optional[str] = None,
    ) -> dict[str, Union[str, int, np.ndarray]]:
        """
        Pathology-specific Grad-CAM overlay.

        Returns:
            Dict with heatmap, overlay, label, and base64 PNG.
        """
        if label_name is None:
            label_name = CHEST_XRAY14_LABELS[target_class] if target_class < len(CHEST_XRAY14_LABELS) else str(target_class)

        cam = self.generate_cam(input_tensor, target_class)
        overlay = overlay_heatmap(original_rgb, cam)
        return {
            "target_class": target_class,
            "label": label_name,
            "heatmap": cam,
            "overlay": overlay,
            "overlay_base64": image_to_base64_png(overlay),
        }


def generate_gradcam_for_prediction(
    model: ChestXrayClassifier,
    input_tensor: torch.Tensor,
    original_rgb: np.ndarray,
    probabilities: dict[str, float],
    top_k: int = 1,
) -> list[dict]:
    """
    Generate Grad-CAM overlays for the top-k predicted pathologies.

    Args:
        model: Trained classifier.
        input_tensor: Preprocessed batch ``(1, 3, H, W)``.
        original_rgb: Original image for overlay (H, W, 3).
        probabilities: Label → probability mapping.
        top_k: Number of pathologies to visualize.

    Returns:
        List of visualization dicts (each includes ``overlay_base64``).
    """
    label_to_idx = {name: i for i, name in enumerate(CHEST_XRAY14_LABELS)}
    sorted_labels = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    top_labels = [name for name, _ in sorted_labels[:top_k] if name in label_to_idx]

    gradcam = GradCAM(model)
    results: list[dict] = []
    try:
        for label in top_labels:
            idx = label_to_idx[label]
            vis = gradcam.visualize_pathology(input_tensor, original_rgb, idx, label_name=label)
            results.append(
                {
                    "label": vis["label"],
                    "target_class": vis["target_class"],
                    "overlay_base64": vis["overlay_base64"],
                }
            )
    finally:
        gradcam.remove_hooks()
    return results


def gradcam_primary_base64(
    model: ChestXrayClassifier,
    input_tensor: torch.Tensor,
    original_rgb: np.ndarray,
    probabilities: dict[str, float],
) -> str:
    """Return base64 PNG for the highest-probability pathology."""
    visualizations = generate_gradcam_for_prediction(
        model, input_tensor, original_rgb, probabilities, top_k=1
    )
    if not visualizations:
        # Fallback: class 0
        gradcam = GradCAM(model)
        try:
            vis = gradcam.visualize_pathology(input_tensor, original_rgb, 0)
            return vis["overlay_base64"]
        finally:
            gradcam.remove_hooks()
    return visualizations[0]["overlay_base64"]
