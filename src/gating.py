"""Promote the candidate model in S3 if it beats the current best one.

Models are compared by validation loss (lower is better); the test set is only
for reporting. Validation losses are comparable because train.py cuts the same
validation split every time (fixed --seed and --val-size). On promotion the
candidate checkpoint, ONNX model and metrics are copied over the "best" keys
together, so the API never serves a model with another model's threshold.

    python src/gating.py --s3-bucket my-bucket
"""

import argparse
import json
import logging
import os

import boto3
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

CANDIDATE_METRICS_KEY = "metrics/metrics.json"
BEST_METRICS_KEY = "models/best_metrics.json"

# Candidate key -> best key. Metrics go last, so the threshold changes only
# after the model it belongs to is in place.
PROMOTIONS = {
    "models/candidate_model.pth": "models/best_model.pth",
    "models/candidate_model.onnx": "models/best_model.onnx",
    CANDIDATE_METRICS_KEY: BEST_METRICS_KEY,
}


def should_promote(candidate_loss: float, best_loss: float | None) -> bool:
    return best_loss is None or candidate_loss < best_loss


def read_json(s3, bucket: str, key: str) -> dict | None:
    """Return the JSON object stored at key, or None if the key does not exist.

    Any other error (missing permissions, wrong bucket) is raised: treating it
    as "no best model yet" would promote every candidate.
    """
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as error:
        if error.response["Error"]["Code"] == "NoSuchKey":
            return None
        raise
    return json.loads(body)


def gate(s3, bucket: str) -> bool:
    """Promote the candidate if it is better. Returns True if it was promoted."""
    candidate = read_json(s3, bucket, CANDIDATE_METRICS_KEY)
    if candidate is None:
        raise RuntimeError(f"No candidate metrics at s3://{bucket}/{CANDIDATE_METRICS_KEY}")
    best = read_json(s3, bucket, BEST_METRICS_KEY)

    candidate_loss = candidate["val_loss"]
    best_loss = None if best is None else best.get("val_loss")
    if best is not None and best_loss is None:
        # Models trained before the validation split have only a test loss,
        # which is not comparable. Their threshold was calibrated on the test
        # set, so replacing them is the intended outcome.
        log.warning("The current model has no validation loss, replacing it")
    log.info("Candidate val loss: %.6f, best: %s", candidate_loss, best_loss)

    if not should_promote(candidate_loss, best_loss):
        log.info("Candidate is not better, keeping the current model")
        return False

    for source, target in PROMOTIONS.items():
        log.info("Promoting %s -> %s", source, target)
        s3.copy_object(Bucket=bucket, CopySource={"Bucket": bucket, "Key": source}, Key=target)
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Promote the candidate model if it is better.")
    parser.add_argument("--s3-bucket", required=True)
    args = parser.parse_args(argv)

    promoted = gate(boto3.client("s3"), args.s3_bucket)

    # Lets later workflow steps check steps.<id>.outputs.promoted.
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a") as file:
            file.write(f"promoted={'true' if promoted else 'false'}\n")


if __name__ == "__main__":
    main()
