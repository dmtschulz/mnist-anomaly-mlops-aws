import importlib
import json
from unittest.mock import MagicMock

import pytest

from app import main


def _function_url_event(method: str, path: str) -> dict:
    """A minimal Lambda Function URL event (payload format 2.0)."""
    return {
        "version": "2.0",
        "routeKey": "$default",
        "rawPath": path,
        "rawQueryString": "",
        "headers": {"host": "example.lambda-url.eu-central-1.on.aws"},
        "requestContext": {
            "http": {
                "method": method,
                "path": path,
                "protocol": "HTTP/1.1",
                "sourceIp": "203.0.113.1",
                "userAgent": "pytest",
            },
            "domainName": "example.lambda-url.eu-central-1.on.aws",
            "requestId": "test",
            "stage": "$default",
        },
        "isBase64Encoded": False,
    }


@pytest.fixture
def lambda_handler(monkeypatch, half_model_path):
    monkeypatch.delenv("S3_BUCKET_NAME", raising=False)
    monkeypatch.setenv("MODEL_PATH", str(half_model_path))
    main.state.clear()
    # Importing the module is the cold start: it loads the model.
    module = importlib.reload(importlib.import_module("app.lambda_handler"))
    yield module
    main.state.clear()


def test_cold_start_loads_the_model_once(lambda_handler):
    session = main.state["session"]
    for _ in range(3):
        lambda_handler.handler(_function_url_event("GET", "/health"), MagicMock())
    # Warm invocations reuse the session instead of loading the model again.
    assert main.state["session"] is session


def test_health_through_function_url_event(lambda_handler):
    response = lambda_handler.handler(_function_url_event("GET", "/health"), MagicMock())
    assert response["statusCode"] == 200
    assert json.loads(response["body"])["status"] == "ok"
