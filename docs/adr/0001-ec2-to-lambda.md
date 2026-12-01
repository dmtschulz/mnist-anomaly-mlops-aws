# ADR 0001: Move from EC2 to AWS Lambda

Status: accepted, 2026-12-01. Previous version: tag
[`v1.0-ec2-ssm`](https://github.com/dmtschulz/mnist-anomaly-mlops-aws/tree/v1.0-ec2-ssm).

**Context.** v1.0 ran training and serving on EC2 and was paid for with AWS
credits that are now used up. EC2 bills by uptime, while the demo is idle almost
all the time.

**Decision.** Serve the model from AWS Lambda (zip package, Function URL) on
ONNX Runtime instead of PyTorch. Run the same `src/train.py` locally and in
GitHub Actions. Host the Streamlit UI on Hugging Face Spaces. Keep artifacts in
S3, and let CI authenticate to AWS through OIDC.

**Alternatives.** A Lambda container image needs ECR, whose storage is billed.
Fargate and App Runner are billed while idle. Running everything on Hugging Face
Spaces is free but takes the project off AWS.

**Consequences.** Nothing is billed by uptime, and S3 storage costs cents per
month. PyTorch does not fit Lambda's 250 MB zip limit, so the model is exported
to ONNX. The first request after an idle period hits a cold start.
