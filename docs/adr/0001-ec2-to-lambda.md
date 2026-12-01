# ADR 0001: Move from EC2 to AWS Lambda

- **Status:** Accepted
- **Date:** 2026-12-01
- **Previous version:** tag
  [`v1.0-ec2-ssm`](https://github.com/dmtschulz/mnist-anomaly-mlops-aws/tree/v1.0-ec2-ssm)

## Context

v1.0 trained the model on one EC2 instance, which GitHub Actions started and
drove over SSM. It served FastAPI and Streamlit from a second EC2 instance that
ran 24/7. AWS promotional credits paid for this, and they are used up. EC2 bills
by uptime, while the demo sits idle almost all the time.

## Decision

- **Inference:** AWS Lambda with a zip package and a Function URL. The model
  runs on ONNX Runtime instead of PyTorch, and NumPy and Pillow replace
  torchvision and matplotlib. The model is loaded from S3 on a cold start and
  cached between invocations.
- **Training:** `src/train.py` runs directly on the GitHub Actions runner. The
  same script runs locally without AWS, and the workflow only wraps it.
- **Contract:** inference depends only on the ONNX graph and `metrics.json`,
  not on the model architecture.
- **Frontend:** Streamlit on Hugging Face Spaces (free CPU tier), calling the
  Function URL.
- **Auth:** GitHub OIDC with an IAM role instead of static access keys.
- **Artifacts:** S3.
- **Cost protection:** Lambda reserved concurrency of 5 and an AWS Budget alert
  at €1.

## Alternatives considered

- **Lambda container image:** requires ECR, which bills storage per GB-month.
- **ECS on Fargate, App Runner:** billed while running, even with zero traffic.
- **Everything on Hugging Face Spaces:** free, but moves the project off AWS
  and would need static AWS keys in the Space to read from S3.
- **API Gateway:** unnecessary for a single function. A Function URL is free.

## Consequences

- No resource is billed by uptime. S3 storage is the only regular charge,
  because S3 has no Always Free allowance. It is expected to stay well under €1
  per month.
- PyTorch does not fit Lambda's 250 MB limit for unzipped packages, which is
  why inference uses ONNX Runtime. The export step checks that ONNX Runtime and
  PyTorch produce the same output.
- Cold starts: the first request after an idle period loads the model from S3.
  The free Hugging Face Space also sleeps when idle.
- The Function URL is public, and reserved concurrency limits the cost of
  abuse. Setting it may first require raising the account's Lambda concurrency
  quota.
