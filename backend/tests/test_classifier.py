"""Classifier model unit tests."""

import torch

from models.classifier import ChestXrayClassifier, build_classifier, load_checkpoint, save_checkpoint


def test_forward_output_shape() -> None:
    model = build_classifier(num_classes=14, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 14)


def test_predict_proba_range(tmp_path) -> None:
    model = build_classifier(num_classes=14, pretrained=False)
    x = torch.randn(1, 3, 224, 224)
    probs = model.predict_proba(x)
    assert probs.shape == (1, 14)
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0


def test_checkpoint_roundtrip(tmp_path) -> None:
    path = tmp_path / "test_ckpt.pth"
    model = build_classifier(num_classes=14, pretrained=False)
    save_checkpoint(path, model, epoch=1, metrics={"auc": 0.5})
    loaded, meta = load_checkpoint(path)
    assert meta["epoch"] == 1
    assert loaded.num_classes == 14
    x = torch.randn(1, 3, 224, 224)
    assert loaded(x).shape == (1, 14)
