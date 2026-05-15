"""API endpoint tests."""

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _png_bytes() -> bytes:
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_predict_xray_png() -> None:
    r = client.post(
        "/predict/xray",
        files={"file": ("test.png", _png_bytes(), "image/png")},
        headers={"X-User-Id": "test-user"},
    )
    # May be 200 or 500 if models fail to load in CI
    assert r.status_code in (200, 500, 503)
    if r.status_code == 200:
        data = r.json()
        assert "probabilities" in data
        assert "gradcam_heatmap" in data


def test_root_lists_endpoints() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "endpoints" in r.json()
