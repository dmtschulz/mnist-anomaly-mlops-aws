"""Find the model files: a local path first, S3 as a fallback.

Local: MODEL_PATH=models/model.onnx (metrics.json is read from the same folder).
S3:    S3_BUCKET_NAME, optionally MODEL_S3_KEY and METRICS_S3_KEY.
"""

import json
import logging
import os
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_MODEL_KEY = "models/best_model.onnx"
DEFAULT_METRICS_KEY = "models/best_metrics.json"


def resolve_model() -> tuple[Path, dict]:
    """Return the path to the ONNX model and its metrics (empty dict if there are none)."""
    local = os.environ.get("MODEL_PATH")
    if local:
        model_path = Path(local)
        if not model_path.is_file():
            raise FileNotFoundError(f"MODEL_PATH does not exist: {model_path}")
        log.info("Using local model %s", model_path)
        return model_path, _read_metrics(model_path.parent / "metrics.json")

    bucket = os.environ.get("S3_BUCKET_NAME")
    if not bucket:
        raise RuntimeError("Set MODEL_PATH for a local model or S3_BUCKET_NAME to load from S3.")
    return _download_from_s3(bucket)


def _download_from_s3(bucket: str) -> tuple[Path, dict]:
    import boto3  # imported here so local runs do not need AWS libraries
    from botocore.exceptions import ClientError

    s3 = boto3.client("s3")
    # The system temp dir is /tmp on Lambda, the only writable path there.
    target = Path(tempfile.gettempdir()) / "model"
    target.mkdir(exist_ok=True)
    model_path = target / "model.onnx"
    metrics_path = target / "metrics.json"

    model_key = os.environ.get("MODEL_S3_KEY", DEFAULT_MODEL_KEY)
    log.info("Downloading s3://%s/%s", bucket, model_key)
    s3.download_file(bucket, model_key, str(model_path))

    metrics_key = os.environ.get("METRICS_S3_KEY", DEFAULT_METRICS_KEY)
    try:
        s3.download_file(bucket, metrics_key, str(metrics_path))
    except ClientError as error:
        log.warning("No metrics at s3://%s/%s: %s", bucket, metrics_key, error)
    return model_path, _read_metrics(metrics_path)


def _read_metrics(path: Path) -> dict:
    if not path.is_file():
        log.warning("No metrics file at %s, the anomaly threshold is unknown", path)
        return {}
    return json.loads(path.read_text())
