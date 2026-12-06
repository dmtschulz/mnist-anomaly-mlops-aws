"""Export a trained autoencoder checkpoint to ONNX and verify it.

    # local checkpoint
    python src/export_onnx.py --checkpoint models/candidate_model.pth

    # checkpoint in S3; the ONNX file is uploaded back to S3
    python src/export_onnx.py --s3-bucket my-bucket
"""

import argparse
import logging
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from train import load_model

log = logging.getLogger(__name__)

INPUT_NAME = "image"
OUTPUT_NAME = "reconstruction"
OPSET = 17


def export(checkpoint: Path, output: Path) -> None:
    model = load_model(checkpoint).cpu().eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.zeros(1, 1, 28, 28),
        output,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(output))
    verify(model, output)
    log.info("Exported %s (%.1f MB)", output, output.stat().st_size / 1e6)


def verify(model: torch.nn.Module, onnx_path: Path, atol: float = 1e-5) -> None:
    """Fail if ONNX Runtime and PyTorch disagree, for more than one batch size."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for batch_size in (1, 8):
        x = torch.rand(batch_size, 1, 28, 28)
        with torch.no_grad():
            expected = model(x).numpy()
        actual = session.run([OUTPUT_NAME], {INPUT_NAME: x.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=atol)
        log.info("batch=%d max abs diff: %.2e", batch_size, np.abs(actual - expected).max())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export the autoencoder to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/candidate_model.pth"))
    parser.add_argument("--output", type=Path, default=Path("models/model.onnx"))
    parser.add_argument("--s3-bucket", help="Read the checkpoint from S3 and upload the ONNX file.")
    # The candidate is exported before gating, so promotion moves the
    # checkpoint, the ONNX model and the metrics together.
    parser.add_argument("--s3-key", default="models/candidate_model.pth")
    parser.add_argument("--s3-onnx-key", default="models/candidate_model.onnx")
    args = parser.parse_args(argv)

    if not args.s3_bucket:
        export(args.checkpoint, args.output)
        return

    import boto3  # imported here so local runs do not need AWS libraries

    s3 = boto3.client("s3")
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "checkpoint.pth"
        log.info("Downloading s3://%s/%s", args.s3_bucket, args.s3_key)
        s3.download_file(args.s3_bucket, args.s3_key, str(checkpoint))
        export(checkpoint, args.output)
    log.info("Uploading to s3://%s/%s", args.s3_bucket, args.s3_onnx_key)
    s3.upload_file(str(args.output), args.s3_bucket, args.s3_onnx_key)


if __name__ == "__main__":
    main()
