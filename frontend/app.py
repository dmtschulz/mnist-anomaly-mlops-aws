"""Gradio UI: upload a digit, get the anomaly score, reconstruction and heatmap.

The API address comes from API_URL, for example the Lambda Function URL.

    python frontend/app.py
"""

import base64
import io
import os

import gradio as gr
import requests
from PIL import Image

try:
    import spaces  # only available on Hugging Face ZeroGPU Spaces
except ImportError:
    spaces = None

if spaces is not None:
    # ZeroGPU Spaces refuse to start without at least one @spaces.GPU function,
    # and the free tier offers no CPU hardware for Gradio. Inference runs on
    # AWS Lambda, so this function only passes that check: it is never called
    # and uses no GPU quota.
    @spaces.GPU
    def _zero_gpu_placeholder() -> None:
        pass


API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/").rstrip("/")
TIMEOUT = 30  # seconds: the first request after an idle period hits a Lambda cold start


def _decode(png_base64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(png_base64)))


def model_info() -> str:
    try:
        response = requests.get(f"{API_URL}/health", timeout=TIMEOUT)
        response.raise_for_status()
    except requests.RequestException:
        return f"The API at {API_URL} is not reachable."
    health = response.json()
    threshold = health["threshold"]
    threshold_text = f"{threshold:.5f}" if threshold is not None else "not calibrated"
    return f"Model `{health['model_version']}` · anomaly threshold `{threshold_text}`"


def check(image_path: str | None):
    if image_path is None:
        raise gr.Error("Upload an image first.")
    try:
        with open(image_path, "rb") as file:
            response = requests.post(
                f"{API_URL}/predict",
                files={"file": (os.path.basename(image_path), file)},
                timeout=TIMEOUT,
            )
        response.raise_for_status()
    except requests.RequestException as error:
        raise gr.Error(f"Prediction failed: {error}")

    result = response.json()
    score = result["anomaly_score"]
    if result["is_anomaly"] is None:
        verdict = f"Anomaly score **{score:.5f}** (no threshold, so no verdict)"
    elif result["is_anomaly"]:
        verdict = f"🚨 **Anomaly**: score {score:.5f} is above the threshold {result['threshold']:.5f}"
    else:
        verdict = f"✅ **Looks normal**: score {score:.5f} is below the threshold {result['threshold']:.5f}"
    return verdict, _decode(result["decoded_image"]), _decode(result["heatmap"])


with gr.Blocks(title="MNIST anomaly detection") as demo:
    gr.Markdown(
        "# MNIST anomaly detection\n"
        "Upload a handwritten digit. An autoencoder trained on MNIST tries to redraw it: "
        "the worse the reconstruction, the higher the anomaly score."
    )
    info = gr.Markdown()
    with gr.Row():
        original = gr.Image(type="filepath", format="png", label="Original")
        reconstruction = gr.Image(label="Reconstruction", interactive=False)
        heatmap = gr.Image(label="Error heatmap", interactive=False)
    check_button = gr.Button("Check", variant="primary")
    verdict = gr.Markdown()
    gr.Markdown(
        "Heatmap: dark red is the usual blur of an autoencoder; "
        "yellow and white mark the parts it could not redraw."
    )

    check_button.click(check, inputs=original, outputs=[verdict, reconstruction, heatmap])
    demo.load(model_info, outputs=info)

if __name__ == "__main__":
    demo.launch()
