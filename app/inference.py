"""Model inference with ONNX Runtime. No PyTorch, no training code."""

import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGE_SIZE = (28, 28)


def load_session(model_path: str | Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Turn any image file into the (1, 1, 28, 28) float32 batch the model expects.

    Mirrors training: grayscale, 28x28, pixel values scaled to [0, 1].
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("L")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels[np.newaxis, np.newaxis, :, :]


def reconstruct(session: ort.InferenceSession, batch: np.ndarray) -> np.ndarray:
    # The input name comes from the graph itself, so nothing here depends on
    # how the model was exported or which architecture it has.
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: batch})[0]


def anomaly_score(batch: np.ndarray, reconstruction: np.ndarray) -> float:
    """Mean squared reconstruction error, the same metric as the training loss."""
    return float(np.mean((batch - reconstruction) ** 2))
