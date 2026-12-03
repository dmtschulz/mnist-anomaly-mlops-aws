"""FastAPI inference service. The model runs on ONNX Runtime; no PyTorch."""

import base64
import hashlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import UnidentifiedImageError

from app.inference import anomaly_score, load_session, preprocess, reconstruct
from app.model_store import resolve_model
from app.render import heatmap_png, reconstruction_png

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Filled once at startup and reused by every request. On Lambda this module
# stays in memory between warm invocations, so the model is loaded once per
# cold start.
state: dict = {}


def load_model() -> None:
    """Load the model into `state`. Failures are logged, not raised."""
    try:
        model_path, metrics = resolve_model()
        state["session"] = load_session(model_path)
        state["metrics"] = metrics
        # Hash of the ONNX file: identifies exactly which model is served.
        state["model_version"] = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
        log.info("Model %s loaded", state["model_version"])
    except Exception:
        # Keep the service up so /health can report the failure with a 503.
        log.exception("Model failed to load")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Used by uvicorn. On Lambda, app/lambda_handler.py loads the model instead.
    load_model()
    yield
    state.clear()


app = FastAPI(title="MNIST anomaly detection", lifespan=lifespan)


def _require_model():
    if "session" not in state:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return state["session"]


@app.get("/health")
def health():
    _require_model()
    return {
        "status": "ok",
        "model_version": state["model_version"],
        "threshold": state["metrics"].get("threshold"),
    }


@app.post("/predict")
def predict(file: UploadFile):
    session = _require_model()
    try:
        batch = preprocess(file.file.read())
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="File is not a readable image")

    reconstruction = reconstruct(session, batch)
    score = anomaly_score(batch, reconstruction)
    threshold = state["metrics"].get("threshold")
    return {
        "anomaly_score": score,
        "threshold": threshold,
        "is_anomaly": None if threshold is None else score > threshold,
        "decoded_image": base64.b64encode(reconstruction_png(reconstruction)).decode(),
        "heatmap": base64.b64encode(heatmap_png(batch, reconstruction)).decode(),
    }
