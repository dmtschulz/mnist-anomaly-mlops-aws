import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from app.model_store import DEFAULT_METRICS_KEY, DEFAULT_MODEL_KEY, resolve_model

BUCKET = "test-bucket"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("S3_BUCKET_NAME", raising=False)
    monkeypatch.delenv("MODEL_S3_KEY", raising=False)
    monkeypatch.delenv("METRICS_S3_KEY", raising=False)
    # Downloads land in the test's own folder, not in the real temp dir.
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))


def _fake_s3(objects: dict[str, bytes]) -> MagicMock:
    """An S3 client whose download_file serves the given keys and 404s otherwise."""

    def download_file(bucket, key, filename):
        assert bucket == BUCKET
        if key not in objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        Path(filename).write_bytes(objects[key])

    s3 = MagicMock()
    s3.download_file.side_effect = download_file
    return s3


def test_local_model_path_wins_and_s3_is_not_touched(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"onnx")
    (tmp_path / "metrics.json").write_text(json.dumps({"threshold": 0.01}))
    monkeypatch.setenv("MODEL_PATH", str(model))
    monkeypatch.setenv("S3_BUCKET_NAME", BUCKET)

    with patch("boto3.client") as client:
        path, metrics = resolve_model()

    assert path == model
    assert metrics == {"threshold": 0.01}
    client.assert_not_called()


def test_missing_local_model_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nope.onnx"))
    with pytest.raises(FileNotFoundError):
        resolve_model()


def test_no_model_source_configured_fails_loudly():
    with pytest.raises(RuntimeError):
        resolve_model()


def test_downloads_model_and_metrics_from_s3(monkeypatch):
    monkeypatch.setenv("S3_BUCKET_NAME", BUCKET)
    s3 = _fake_s3({DEFAULT_MODEL_KEY: b"onnx", DEFAULT_METRICS_KEY: b'{"threshold": 0.02}'})

    with patch("boto3.client", return_value=s3):
        path, metrics = resolve_model()

    assert path.read_bytes() == b"onnx"
    assert metrics == {"threshold": 0.02}


def test_missing_metrics_in_s3_is_not_fatal(monkeypatch):
    monkeypatch.setenv("S3_BUCKET_NAME", BUCKET)
    s3 = _fake_s3({DEFAULT_MODEL_KEY: b"onnx"})

    with patch("boto3.client", return_value=s3):
        path, metrics = resolve_model()

    assert path.read_bytes() == b"onnx"
    assert metrics == {}
