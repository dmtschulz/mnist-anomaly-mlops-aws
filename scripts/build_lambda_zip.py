"""Build the AWS Lambda zip package for the inference API.

    python scripts/build_lambda_zip.py

Dependencies are downloaded as Linux wheels for the Lambda runtime, so the
package can be built on any OS, including Windows. Lambda handler setting:
app.lambda_handler.handler
"""

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
PACKAGE_DIR = BUILD_DIR / "package"
ZIP_PATH = BUILD_DIR / "lambda.zip"

# Must match the runtime and architecture of the Lambda function. The python3.12
# runtime runs on Amazon Linux 2023 (glibc 2.34), so wheels built for glibc 2.28
# (onnxruntime) and for the older manylinux2014 (glibc 2.17) both work.
PYTHON_VERSION = "3.12"
PLATFORMS = ["manylinux_2_28_x86_64", "manylinux2014_x86_64"]

# Not needed to run an InferenceSession: test suites and offline tooling.
PRUNE = [
    "numpy/**/tests",
    "onnxruntime/transformers",
    "onnxruntime/tools",
    "onnxruntime/quantization",
    "onnxruntime/datasets",
]

MB = 1024 * 1024
MAX_UNZIPPED_MB = 250  # hard Lambda limit for zip packages
MAX_DIRECT_UPLOAD_MB = 50  # larger zips have to be uploaded through S3


def install_dependencies() -> None:
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--quiet",
            "--requirement", str(ROOT / "requirements-backend.txt"),
            "--target", str(PACKAGE_DIR),
            *[arg for platform in PLATFORMS for arg in ("--platform", platform)],
            "--python-version", PYTHON_VERSION,
            "--implementation", "cp",
            "--only-binary=:all:",
        ],
        check=True,
    )


def prune() -> None:
    for pattern in PRUNE:
        for path in list(PACKAGE_DIR.glob(pattern)):
            if path.is_dir():
                shutil.rmtree(path)


def copy_app() -> None:
    shutil.copytree(ROOT / "app", PACKAGE_DIR / "app", ignore=shutil.ignore_patterns("__pycache__"))


def make_zip() -> int:
    """Zip the package directory and return its unzipped size in bytes."""
    unzipped = 0
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE_DIR.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(PACKAGE_DIR))
                unzipped += path.stat().st_size
    return unzipped


def main() -> None:
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    PACKAGE_DIR.mkdir(parents=True)
    install_dependencies()
    prune()
    copy_app()
    unzipped = make_zip()
    zipped = ZIP_PATH.stat().st_size

    print(f"{ZIP_PATH.relative_to(ROOT)}: {zipped / MB:.1f} MB zipped, {unzipped / MB:.1f} MB unzipped")
    if unzipped > MAX_UNZIPPED_MB * MB:
        sys.exit(f"Unzipped size is above the {MAX_UNZIPPED_MB} MB Lambda limit")
    if zipped > MAX_DIRECT_UPLOAD_MB * MB:
        print(f"Above {MAX_DIRECT_UPLOAD_MB} MB zipped: deploy it through S3, not as a direct upload")


if __name__ == "__main__":
    main()
