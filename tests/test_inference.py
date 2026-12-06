import io

import numpy as np
import pytest
from PIL import Image

from app.inference import anomaly_score, load_session, preprocess, reconstruct
from app.render import DISPLAY_SCALE, heatmap_png, reconstruction_png

DISPLAY_SIZE = (28 * DISPLAY_SCALE, 28 * DISPLAY_SCALE)


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_preprocess_sample_gives_model_input(sample_image_bytes):
    batch = preprocess(sample_image_bytes)
    assert batch.shape == (1, 1, 28, 28)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 1.0


def test_preprocess_resizes_and_greys_any_image():
    colour_image = Image.new("RGB", (100, 60), color=(255, 255, 255))
    batch = preprocess(_png_bytes(colour_image))
    assert batch.shape == (1, 1, 28, 28)
    assert batch == pytest.approx(1.0)


def test_reconstruct_runs_the_graph(half_model_path):
    session = load_session(half_model_path)
    batch = np.random.default_rng(0).random((1, 1, 28, 28), dtype=np.float32)
    np.testing.assert_allclose(reconstruct(session, batch), batch * 0.5)


def test_anomaly_score_is_mean_squared_error():
    zeros = np.zeros((1, 1, 28, 28), dtype=np.float32)
    assert anomaly_score(zeros, zeros) == 0.0
    assert anomaly_score(zeros, zeros + 0.5) == pytest.approx(0.25)


def test_reconstruction_png_is_upscaled_greyscale():
    image = Image.open(io.BytesIO(reconstruction_png(np.full((1, 1, 28, 28), 0.5))))
    assert image.size == DISPLAY_SIZE
    assert image.mode == "L"


def test_heatmap_is_black_when_reconstruction_is_perfect():
    batch = np.random.default_rng(0).random((1, 1, 28, 28), dtype=np.float32)
    image = Image.open(io.BytesIO(heatmap_png(batch, batch)))
    assert image.size == DISPLAY_SIZE
    assert image.mode == "RGB"
    assert np.asarray(image).max() == 0
