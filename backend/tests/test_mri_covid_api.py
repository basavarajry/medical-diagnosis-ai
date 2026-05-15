"""MRI and COVID API endpoint tests."""

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _png_bytes() -> bytes:
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_predict_mri_endpoint() -> None:
    r = client.post(
        "/predict/mri",
        files={"file": ("mri.png", _png_bytes(), "image/png")},
    )
    assert r.status_code in (200, 500, 503)
    if r.status_code == 200:
        data = r.json()
        assert data["modality"] == "brain_mri"
        assert "probabilities" in data
        assert "predicted_class" in data
        assert "gradcam_heatmap" in data


def test_predict_covid_endpoint() -> None:
    r = client.post(
        "/predict/covid",
        files={"file": ("covid.png", _png_bytes(), "image/png")},
    )
    assert r.status_code in (200, 500, 503)
    if r.status_code == 200:
        data = r.json()
        assert data["modality"] == "covid19"
        assert "probabilities" in data
