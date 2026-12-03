import base64
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.render import DISPLAY_SCALE


def _client_for(monkeypatch, model_path=None) -> TestClient:
    # Clear anything set in the developer's shell, so tests never reach S3.
    monkeypatch.delenv("S3_BUCKET_NAME", raising=False)
    if model_path is None:
        monkeypatch.delenv("MODEL_PATH", raising=False)
    else:
        monkeypatch.setenv("MODEL_PATH", str(model_path))
    return TestClient(app)


def _predict(client: TestClient, image_bytes: bytes):
    return client.post("/predict", files={"file": ("image.png", image_bytes, "image/png")})


@pytest.fixture
def client(monkeypatch, half_model_path):
    # The "with" block runs the lifespan handler, which loads the model.
    with _client_for(monkeypatch, half_model_path) as client:
        yield client


def test_health_reports_the_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert len(body["model_version"]) == 12
    assert body["threshold"] is None  # no metrics.json next to the model


def test_predict_on_sample_image(client, sample_image_bytes):
    response = _predict(client, sample_image_bytes)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"anomaly_score", "threshold", "is_anomaly", "decoded_image", "heatmap"}
    assert 0.0 <= body["anomaly_score"] <= 1.0
    assert body["is_anomaly"] is None  # no threshold, no verdict
    for key in ("decoded_image", "heatmap"):
        image = Image.open(io.BytesIO(base64.b64decode(body[key])))
        assert image.size == (28 * DISPLAY_SCALE, 28 * DISPLAY_SCALE)


def test_predict_gives_verdict_from_threshold(monkeypatch, half_model_path, sample_image_bytes):
    (half_model_path.parent / "metrics.json").write_text(json.dumps({"threshold": 0.0}))
    with _client_for(monkeypatch, half_model_path) as client:
        body = _predict(client, sample_image_bytes).json()
    assert body["threshold"] == 0.0
    # The half model never reconstructs perfectly, so any score is above 0.
    assert body["is_anomaly"] is True


def test_predict_rejects_a_file_that_is_not_an_image(client):
    response = _predict(client, b"definitely not a png")
    assert response.status_code == 400


def test_service_reports_503_without_a_model(monkeypatch, sample_image_bytes):
    with _client_for(monkeypatch, model_path=None) as client:
        assert client.get("/health").status_code == 503
        assert _predict(client, sample_image_bytes).status_code == 503
