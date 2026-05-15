"""Grad-CAM utility tests."""

import numpy as np
import torch

from models.classifier import build_classifier
from utils.gradcam import GradCAM, normalize_heatmap, overlay_heatmap


def test_normalize_heatmap() -> None:
    cam = np.array([[0, 2], [4, 8]], dtype=np.float32)
    out = normalize_heatmap(cam)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_overlay_shape() -> None:
    rgb = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    heat = np.random.rand(224, 224).astype(np.float32)
    out = overlay_heatmap(rgb, heat)
    assert out.shape == (224, 224, 3)


def test_gradcam_forward() -> None:
    model = build_classifier(num_classes=14, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    rgb = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    gc = GradCAM(model)
    try:
        vis = gc.visualize_pathology(x, rgb, target_class=0)
        assert "overlay_base64" in vis
        assert len(vis["overlay_base64"]) > 0
    finally:
        gc.remove_hooks()
