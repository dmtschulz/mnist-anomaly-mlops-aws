# MNIST anomaly detection: serverless MLOps on AWS

An autoencoder trained on MNIST scores how malformed a handwritten digit is by
how badly it can reconstruct it. The model is small on purpose. The project is
about the pipeline around it: training in CI, metric-based promotion, ONNX
export, serverless inference on AWS Lambda and a live demo.

**Demo:** https://huggingface.co/spaces/dmtschulz/mnist-anomaly-detection

## Architecture

```mermaid
flowchart LR
    subgraph GH[GitHub Actions]
        T["train.yml<br/>train, export ONNX, gate"]
        D["deploy.yml<br/>test, build zip, update Lambda"]
    end
    S3[("S3<br/>models and metrics")]
    L["AWS Lambda<br/>FastAPI + ONNX Runtime<br/>Function URL"]
    UI["Gradio UI<br/>Hugging Face Spaces"]
    U((User))

    T -- OIDC --> S3
    D -- OIDC --> L
    S3 -- best model on cold start --> L
    U --> UI -- "POST /predict" --> L
```

- **Training** (`train.yml`) runs `src/train.py` on a GitHub-hosted CPU runner,
  exports the candidate to ONNX and checks that ONNX Runtime matches PyTorch.
- **Gating** (`src/gating.py`) promotes the candidate only if its validation
  loss is lower than the current model's. The test set is used only for the
  numbers below. Checkpoint, ONNX model and metrics are
  promoted together. After a promotion, `train.yml` updates the Lambda
  configuration so that warm instances still holding the old model are
  replaced, then checks that `/health` reports the hash of the new model.
- **Deploy** (`deploy.yml`) runs the tests, builds a zip package for Lambda,
  ships it through S3 and smoke-tests `/health`. New Lambda instances load the
  current best model from S3 on a cold start.
- **Inference** uses ONNX Runtime, NumPy and Pillow. There is no PyTorch in the
  Lambda package, and the inference code depends only on the ONNX graph, not on
  the model architecture.
- **Credentials:** GitHub Actions gets short-lived AWS credentials through OIDC.
  No AWS keys are stored in the repository settings.

## Numbers

| | |
|---|---|
| Model | 784 → 2048 → 32 → 2048 → 784, about 3.2M parameters, 13.4 MB as ONNX |
| Test loss (MSE, 15 epochs) | 0.00608 |
| Anomaly threshold | 0.01883, the 99th percentile of per-image error on a validation split (5,000 images cut from the training set) |
| False positive rate on the test set | 0.86% of normal test digits score above the threshold (target: 1%) |
| Lambda package | 50.1 MB zipped, 145 MB unzipped (limit: 250 MB unzipped) |
| Cold start | about 2 s Lambda init, 3.2 s for the first request from a client |
| Warm latency, Lambda only | about 20 ms per `/predict` |
| Warm latency, client in Germany | p50 160 ms, p95 180 ms (100 sequential requests, new TLS connection each) |
| Cost per 1,000 requests | about $0.0006 beyond the free tier (1024 MB, 21 ms billed) |
| Tests | 28, no network access (S3 is mocked) |

Most of the client latency is the network round trip to `eu-north-1`, not the
model. Latency is measured with `scripts/benchmark.py`.

## API

- `GET /health`: `status`, `model_version` (first 12 characters of the ONNX
  file's SHA-256) and `threshold`. Returns 503 if no model is loaded.
- `POST /predict` with an image file: `anomaly_score`, `threshold`,
  `is_anomaly`, plus the reconstruction and an error heatmap as base64 PNGs.

How to read the heatmap: dark red is the usual blur of an autoencoder; yellow
and white mark the parts it could not redraw.

## Run locally

With Docker, once `models/model.onnx` exists (see the training steps below), the
API and the UI start without AWS credentials:

```bash
docker compose up --build    # UI at http://127.0.0.1:7860, API at http://127.0.0.1:8000
```

Without Docker:

```bash
conda create --name mnist_aws python=3.12
conda activate mnist_aws

# Training. For an NVIDIA GPU, install torch from the CUDA index instead,
# for example --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-train.txt
python src/train.py --epochs 10        # writes models/candidate_model.pth and metrics.json
python src/export_onnx.py              # writes models/model.onnx and checks it against PyTorch

# API, using the local model instead of S3
pip install -r requirements-backend.txt
conda env config vars set MODEL_PATH=models/model.onnx -n mnist_aws   # then re-activate the env
uvicorn app.main:app --port 8000

# UI (API_URL defaults to http://127.0.0.1:8000/)
pip install -r requirements-frontend.txt
python frontend/app.py

# Tests
pip install -r requirements-dev.txt
pytest -q
```

## Limitations

- All MNIST digits are normal, so only the false positive rate can be
  measured. How many real anomalies the model misses is unknown without
  labelled anomalies.
- The first request after an idle period hits a Lambda cold start, and the
  free Hugging Face Space sleeps when it is not used.
- The free Hugging Face tier only offers ZeroGPU hardware for Gradio Spaces.
  `frontend/app.py` therefore defines a placeholder `@spaces.GPU` function that
  is never called.

## Architecture history

Version 1 ran training and inference on EC2 instances driven through AWS SSM.
It is preserved in tag
[`v1.0-ec2-ssm`](https://github.com/dmtschulz/mnist-anomaly-mlops-aws/tree/v1.0-ec2-ssm).
[ADR 0001](docs/adr/0001-ec2-to-lambda.md) explains why it moved to Lambda.
