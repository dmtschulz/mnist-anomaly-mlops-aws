"""Render model outputs as PNG images with NumPy and Pillow (no matplotlib)."""

import io

import numpy as np
from PIL import Image

DISPLAY_SCALE = 8  # 28x28 -> 224x224, nearest neighbour keeps pixels sharp


def _to_png(pixels: np.ndarray) -> bytes:
    """uint8 array of shape (H, W) or (H, W, 3) -> PNG bytes, upscaled for display."""
    image = Image.fromarray(pixels)
    size = (image.width * DISPLAY_SCALE, image.height * DISPLAY_SCALE)
    image = image.resize(size, Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _hot_colormap(values: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB like matplotlib's "hot": black, red, yellow, white."""
    r = np.clip(values / 0.365, 0, 1)
    g = np.clip((values - 0.365) / 0.381, 0, 1)
    b = np.clip((values - 0.746) / 0.254, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def reconstruction_png(reconstruction: np.ndarray) -> bytes:
    """The image as the model redrew it. Input: (1, 1, 28, 28) in [0, 1]."""
    pixels = (np.clip(reconstruction[0, 0], 0, 1) * 255).astype(np.uint8)
    return _to_png(pixels)


def heatmap_png(batch: np.ndarray, reconstruction: np.ndarray) -> bytes:
    """Per-pixel absolute error: bright where the model failed to redraw the input.

    Drawn on a fixed 0..1 scale rather than normalised per image, so small
    background noise stays dark and heatmaps of different images are comparable.
    """
    error = np.abs(batch[0, 0] - reconstruction[0, 0])
    return _to_png(_hot_colormap(np.clip(error, 0, 1)))
