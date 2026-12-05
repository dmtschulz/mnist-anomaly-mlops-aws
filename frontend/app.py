"""Streamlit UI: upload a digit, get the anomaly score, reconstruction and heatmap.

The API address comes from API_URL, for example the Lambda Function URL.
"""

import base64
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/").rstrip("/")
TIMEOUT = 30  # seconds: the first request after an idle period hits a Lambda cold start


@st.cache_data(ttl=300)
def get_health() -> dict | None:
    try:
        response = requests.get(f"{API_URL}/health", timeout=TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


st.set_page_config(page_title="MNIST anomaly detection", page_icon="🔍")
st.title("MNIST anomaly detection")
st.markdown(
    "Upload a handwritten digit. An autoencoder trained on MNIST tries to redraw it: "
    "the worse the reconstruction, the higher the anomaly score."
)

health = get_health()
if health is None:
    st.error(f"The API at {API_URL} is not reachable.")
    st.stop()

threshold = health["threshold"]
threshold_text = f"{threshold:.5f}" if threshold is not None else "not calibrated"
st.caption(f"Model {health['model_version']} · anomaly threshold {threshold_text}")

uploaded = st.file_uploader("Image (PNG or JPEG, ideally a 28x28 grayscale digit)", type=["png", "jpg", "jpeg"])

if uploaded and st.button("Check"):
    with st.spinner("Analyzing..."):
        try:
            response = requests.post(
                f"{API_URL}/predict",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                timeout=TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            st.error(f"Prediction failed: {error}")
            st.stop()

    result = response.json()
    score = result["anomaly_score"]
    if result["is_anomaly"] is None:
        st.info(f"Anomaly score {score:.5f} (no threshold, so no verdict)")
    elif result["is_anomaly"]:
        st.error(f"Anomaly: score {score:.5f} is above the threshold {result['threshold']:.5f}")
    else:
        st.success(f"Looks normal: score {score:.5f} is below the threshold {result['threshold']:.5f}")

    original, reconstruction, heatmap = st.columns(3)
    original.image(uploaded, caption="Original", width=150)
    reconstruction.image(base64.b64decode(result["decoded_image"]), caption="Reconstruction", width=150)
    heatmap.image(base64.b64decode(result["heatmap"]), caption="Error heatmap", width=150)
    st.caption(
        "Heatmap: dark red is the usual blur of an autoencoder; "
        "yellow and white mark the parts it could not redraw."
    )
