import io
import json

import pytest
from botocore.exceptions import ClientError

from src.gating import BEST_METRICS_KEY, CANDIDATE_METRICS_KEY, gate, should_promote

BUCKET = "test-bucket"


class FakeS3:
    """In-memory stand-in for the two S3 calls gating makes."""

    def __init__(self, objects: dict[str, bytes], error_code: str | None = None):
        self.objects = dict(objects)
        self.error_code = error_code  # forces get_object to fail with this code

    def get_object(self, Bucket, Key):
        if self.error_code:
            raise ClientError({"Error": {"Code": self.error_code, "Message": ""}}, "GetObject")
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": ""}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def copy_object(self, Bucket, CopySource, Key):
        self.objects[Key] = self.objects[CopySource["Key"]]


def _bucket(candidate_loss: float, best_loss: float | None = None) -> dict[str, bytes]:
    objects = {
        "models/candidate_model.pth": b"candidate pth",
        "models/candidate_model.onnx": b"candidate onnx",
        CANDIDATE_METRICS_KEY: json.dumps({"val_loss": candidate_loss}).encode(),
    }
    if best_loss is not None:
        objects |= {
            "models/best_model.pth": b"best pth",
            "models/best_model.onnx": b"best onnx",
            BEST_METRICS_KEY: json.dumps({"val_loss": best_loss}).encode(),
        }
    return objects


@pytest.mark.parametrize(
    ("candidate", "best", "expected"),
    [(0.5, None, True), (0.1, 0.2, True), (0.3, 0.2, False), (0.2, 0.2, False)],
)
def test_should_promote(candidate, best, expected):
    assert should_promote(candidate, best) is expected


def test_first_model_is_promoted_with_onnx_and_metrics():
    s3 = FakeS3(_bucket(candidate_loss=0.5))
    assert gate(s3, BUCKET) is True
    assert s3.objects["models/best_model.pth"] == b"candidate pth"
    assert s3.objects["models/best_model.onnx"] == b"candidate onnx"
    assert json.loads(s3.objects[BEST_METRICS_KEY]) == {"val_loss": 0.5}


def test_better_candidate_replaces_the_best_model():
    s3 = FakeS3(_bucket(candidate_loss=0.1, best_loss=0.2))
    assert gate(s3, BUCKET) is True
    assert s3.objects["models/best_model.onnx"] == b"candidate onnx"


def test_worse_candidate_is_not_promoted():
    # Regression test: the old gating read a key the metrics did not have, so
    # the best loss was always 99999 and this candidate won.
    s3 = FakeS3(_bucket(candidate_loss=0.5, best_loss=0.001))
    assert gate(s3, BUCKET) is False
    assert s3.objects["models/best_model.onnx"] == b"best onnx"
    assert json.loads(s3.objects[BEST_METRICS_KEY]) == {"val_loss": 0.001}


def test_model_without_val_loss_is_replaced():
    # Models from before the validation split only have a test loss.
    objects = _bucket(candidate_loss=0.5, best_loss=0.001)
    objects[BEST_METRICS_KEY] = json.dumps({"test_loss": 0.001}).encode()
    s3 = FakeS3(objects)
    assert gate(s3, BUCKET) is True
    assert s3.objects["models/best_model.onnx"] == b"candidate onnx"


def test_s3_errors_fail_instead_of_promoting():
    # Missing permissions must not look like "no best model yet".
    s3 = FakeS3(_bucket(candidate_loss=0.5, best_loss=0.001), error_code="AccessDenied")
    with pytest.raises(ClientError):
        gate(s3, BUCKET)
    assert s3.objects["models/best_model.onnx"] == b"best onnx"


def test_missing_candidate_metrics_fail():
    s3 = FakeS3({})
    with pytest.raises(RuntimeError):
        gate(s3, BUCKET)
