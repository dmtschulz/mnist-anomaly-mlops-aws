"""Measure /predict latency of a deployed API.

    python scripts/benchmark.py https://<function-url>/ --requests 100

Requests are sent one after another, so this measures latency, not throughput.
Each request opens a new connection, as the frontend does. The first request is
reported separately: after an idle period it includes a Lambda cold start.
Client-side numbers include the network round trip.
"""

import argparse
import statistics
import time
from pathlib import Path

import requests

SAMPLE_IMAGE = Path(__file__).resolve().parent.parent / "data" / "sample_mnist.png"


def timed_predict(url: str, image: bytes) -> float:
    """Send one /predict request and return its latency in milliseconds."""
    start = time.perf_counter()
    response = requests.post(
        f"{url}/predict", files={"file": ("sample.png", image, "image/png")}, timeout=60
    )
    response.raise_for_status()
    return (time.perf_counter() - start) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure /predict latency.")
    parser.add_argument("url", help="Base URL of the API, e.g. the Lambda Function URL.")
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args()

    url = args.url.rstrip("/")
    image = SAMPLE_IMAGE.read_bytes()

    first = timed_predict(url, image)
    latencies = [timed_predict(url, image) for _ in range(args.requests)]
    percentiles = statistics.quantiles(latencies, n=100)

    print(f"First request: {first:.0f} ms (includes a cold start if the function was idle)")
    print(
        f"{args.requests} warm requests: p50 {percentiles[49]:.0f} ms, "
        f"p95 {percentiles[94]:.0f} ms, max {max(latencies):.0f} ms"
    )


if __name__ == "__main__":
    main()
