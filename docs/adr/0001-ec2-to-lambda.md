# ADR 0001: Move serving from EC2 to AWS Lambda and training to GitHub Actions

- **Status:** Accepted
- **Date:** 2026-12-01
- **Previous architecture:** tag
  [`v1.0-ec2-ssm`](https://github.com/dmtschulz/mnist-anomaly-mlops-aws/tree/v1.0-ec2-ssm),
  also kept on branch `legacy/ec2-ssm`

Cost figures marked _TBD_ are filled in from the AWS bill and from measurements
taken after the migration.

## Context

### Architecture in `v1.0-ec2-ssm`

- **Training.** A GitHub Actions workflow built a trainer image and pushed it to
  GHCR, started a stopped EC2 instance, ran the container on it through
  `aws ssm send-command`, and stopped the instance again. The container
  downloaded MNIST from S3, trained the autoencoder and uploaded
  `models/candidate_model.pth` and `metrics/metrics.json` to S3. A follow-up job
  (`src/gating.py`) compared metrics and copied the candidate to
  `models/best_model.pth`.
- **Serving.** A second EC2 instance ran 24/7 with docker-compose: a FastAPI
  backend (PyTorch, torchvision, matplotlib) that loaded `best_model.pth` from S3
  at startup through the instance role, and a Streamlit frontend exposed on port
  8501 through a security group. The deploy workflow pushed both images to GHCR
  and ran `docker-compose pull` and `up` on the instance through SSM.
- **Credentials.** Both workflows authenticated to AWS with long-lived IAM user
  access keys stored in GitHub Secrets.

### What changed

The EC2 setup ran on AWS promotional credits. The credits are used up and
cannot be obtained again. From now on every component that is billed by uptime
costs money whether or not anyone opens the demo:

- compute hours of the serving instance, 24 hours a day;
- EBS volumes of both instances, including the training instance while it is
  stopped;
- the public IPv4 address of the serving instance (billed per hour since
  February 2024).

The workload is a portfolio demo. It receives a handful of requests on the days
someone opens the link and none otherwise. Paying for idle capacity is the worst
fit for that traffic profile.

### Defects found in `v1.0-ec2-ssm`

A review before the migration found defects that the new design either removes
or has to fix:

- **Gating never gated.** The stored best metric is read with the key `loss`
  but written with the key `test_loss`, so the baseline is always 99999 and
  every candidate is promoted.
- **Training could use a stale image.** The training job did not wait for the
  image build (`needs` was commented out), and it pulled the image under a
  different name than the one the build pushed.
- **Instance readiness was a fixed `sleep 20`** instead of waiting for the
  instance state and the SSM agent.
- **The anomaly threshold was a hard-coded `0.02`** in the frontend, not derived
  from data.
- **Inference depended on training code.** The API imported `src/train.py` and
  with it torchvision, the MNIST dataset class and tqdm.

### Requirements

1. No resource is billed by uptime. At the expected traffic the monthly bill
   stays at or near €0.
2. The project stays on AWS (Lambda and S3). The repository name and links that
   have already been shared refer to AWS.
3. The MLOps loop stays intact: training in CI, metric-based promotion,
   versioned artifacts in S3, automated deployment and a live demo link.
4. Public traffic cannot generate unbounded cost.
5. Training stays runnable on a laptop without an AWS account.

## Decision

1. **Serve the model from AWS Lambda, packaged as a zip archive and exposed
   through a Lambda Function URL.**
   - The model runs on ONNX Runtime. PyTorch is not part of the inference
     package. Image pre- and post-processing use NumPy and Pillow instead of
     torchvision and matplotlib.
   - On a cold start the function downloads the ONNX model and its
     `metrics.json` from S3 into `/tmp`. It keeps the inference session in a
     module-level variable, so warm invocations reuse it.
   - The endpoint is a Function URL rather than API Gateway. Function URLs are
     a Lambda feature with no additional charge, and a single-function API
     needs nothing more.
   - Reserved concurrency is set to 5. This caps parallel executions and
     therefore the worst-case cost of abusive traffic. An AWS Budget alert at
     €1 reports any other spend.
2. **Train on the GitHub Actions runner.** The workflow runs
   `python src/train.py` directly on `ubuntu-latest` (CPU), without a trainer
   image, EC2 or SSM. The model (784 → 2048 → 32 → 2048 → 784, about 3.2M
   parameters) trains on MNIST on a CPU well within a job's time limit.
3. **Use one training entry point for the laptop and for CI.** `src/train.py`
   downloads MNIST through torchvision and writes all outputs locally by
   default. Uploading to S3 is optional and controlled by flags. The workflow is
   a thin wrapper around the same script, not a second implementation.
4. **Make the ONNX graph the contract between training and serving.** The
   inference code knows only the graph's input and output (a batch of 28×28
   grayscale images in [0, 1] in, a reconstruction of the same shape out) and
   the threshold stored in `metrics.json`. Changing the architecture or its
   hyperparameters and retraining requires no change to the inference code.
5. **Host the Streamlit frontend on Hugging Face Spaces (free CPU tier).** The
   frontend calls the Function URL, which it reads from an environment
   variable. It holds no credentials and no model.
6. **Authenticate GitHub Actions to AWS through OIDC.** Workflows assume an IAM
   role (`role-to-assume`) whose trust policy accepts only this repository. The
   role's permissions cover only the S3 prefixes the pipeline uses and updating
   the code of one Lambda function. The static access keys are deleted.
7. **Keep S3** as the store for models and metrics.

## Alternatives considered

### Keep EC2 and stop the serving instance when idle

This is the smallest change. It was rejected because a demo link that works only
after someone starts an instance by hand is not a demo link, and EBS volumes are
billed even while an instance is stopped. Any always-on variant violates
requirement 1.

### Lambda with a container image

Container images may be up to 10 GB, so PyTorch could stay and one Dockerfile
could serve both local development and production. This was rejected because
Lambda pulls container images only from Amazon ECR, and ECR storage is billed
per GB-month. An image that includes PyTorch would be billed every month for as
long as the function exists.

The zip route becomes possible only after PyTorch is replaced. The CPU-only
PyTorch build alone unpacks to more than the 250 MB limit for zip packages,
while ONNX Runtime, NumPy and Pillow fit well inside it.

### ECS on Fargate

This was rejected because Fargate bills per vCPU and per GB of memory for as long
as a task runs, which is billing by uptime. A public endpoint also needs either a
public IPv4 address on the task or an Application Load Balancer, and both are
billed per hour. Scaling to zero between requests is not built in.

### AWS App Runner

This was rejected because App Runner bills for the provisioned memory of an
active service every hour, even with zero traffic. It would remove instance
management but not the idle cost.

### Everything on Hugging Face Spaces

Serving the API and the UI from one Space on the free CPU tier is the simplest
option that costs nothing, and it was the strongest alternative. It was
rejected for three reasons:

- The project exists to demonstrate deployment and an MLOps loop on AWS. Moving
  serving off AWS would leave S3 as the only AWS component and make the
  repository name misleading.
- Reading models from S3 inside a Space would require long-lived AWS access keys
  stored as Space secrets, the opposite of decision 6. The other option is to
  move the artifacts to the Hugging Face Hub, which removes AWS entirely.
- A free Space goes to sleep after a period without traffic, and the first
  visitor waits for it to restart.

The frontend does move to Spaces (decision 5). It holds no credentials, so only
the last reason applies to it.

### API Gateway in front of Lambda

This is not needed. The project has one function, no API keys, no usage plans
and no custom domain. A Function URL provides HTTPS and CORS at no extra charge.
API Gateway would add a billed service and configuration without any benefit
here.

## Consequences

### Positive

- Nothing is billed by uptime. When the system is idle, S3 storage is the only
  billed item (see [Cost before and after](#cost-before-and-after)).
- The worst-case bill is bounded. Reserved concurrency limits parallel
  executions, and the budget alert reports any spend.
- GitHub stores no long-lived AWS credentials.
- The inference package contains neither PyTorch nor training code. A new model
  architecture is deployed by retraining and exporting it, without touching the
  inference code.
- Training runs the same way on a laptop and in CI.
- The instance lifecycle scripting of v1.0 disappears, and with it the
  stale-image and `sleep 20` defects.

### Negative and risks

- **Cold starts.** The first request after an idle period pays for runtime
  initialisation, the model download from S3 and the creation of the ONNX
  Runtime session. Measured cold start: _TBD_. A sleeping Hugging Face Space
  adds its own wake-up time for the first visitor to the demo.
- **Package size limits.** A zip package may be at most 250 MB unzipped. When
  uploaded directly it may be at most 50 MB zipped, and a larger archive has to
  be deployed through S3. Dependencies have to fit within these limits, which
  rules out PyTorch and matplotlib.
- **Two runtimes for one model.** Training runs in PyTorch and serving in ONNX
  Runtime. The export step has to verify that both produce the same output
  within a tolerance.
- **Public endpoint without authentication.** The Function URL uses auth type
  `NONE`. Abuse is limited by reserved concurrency (throttled requests receive
  HTTP 429), not by authentication.
- **Account concurrency quota.** Lambda keeps a minimum amount of unreserved
  concurrency per account. On an account whose concurrency quota is still at a
  low default (reported as 10 for new accounts), reserving any concurrency for a
  function fails. The quota has to be checked in Service Quotas before
  deployment. Requesting an increase is free.
- **S3 is not free indefinitely.** The 5 GB S3 allowance is a 12-month Free Tier
  offer, not one of the Always Free allowances. S3 storage and requests are
  billed at standard rates. At this project's volume the amount is small but not
  zero, and keeping the bucket small (for example by expiring old candidate
  models) keeps it that way.
- **CPU-only training** runs on GitHub-hosted runners with a 6-hour job limit.
  This is enough for this model. A substantially larger model would need a
  different training environment.
- **Runtime maintenance.** AWS deprecates Lambda Python runtimes on a schedule,
  so the function's runtime has to be upgraded periodically.

## Cost before and after

Region: _TBD_. All amounts are per month unless stated otherwise.

| Component | Billing basis | Before (`v1.0-ec2-ssm`) | After |
|---|---|---|---|
| Serving compute | EC2: per instance-hour. Lambda: per request and per GB-second | _TBD_ (instance type _TBD_, 24/7) | _TBD_ |
| Serving instance storage | EBS: per GB-month | _TBD_ (_TBD_ GB) | none |
| Public IPv4 address | per hour while attached | _TBD_ | none |
| Training compute | EC2: per instance-hour while running. GitHub Actions: hosted runner | _TBD_ (instance type _TBD_) | _TBD_ |
| Training instance storage | EBS: per GB-month, also while stopped | _TBD_ (_TBD_ GB) | none |
| Artifact storage (S3) | per GB-month and per request | _TBD_ | _TBD_ |
| Container registry (GHCR) | public packages | _TBD_ | none |
| Frontend hosting | Before: on the serving instance. After: Hugging Face Spaces CPU basic | included above | _TBD_ |
| Logs (CloudWatch) | per GB ingested and stored | _TBD_ | _TBD_ |
| **Total** | | **_TBD_** | **_TBD_** |

Additional figures for the new architecture:

- Cost per 1,000 requests beyond the Lambda free allowance: _TBD_ (memory size
  _TBD_ MB, mean billed duration _TBD_ ms).
- Monthly Lambda usage at current traffic: _TBD_ requests and _TBD_ GB-seconds,
  against the Always Free allowance of 1M requests and 400,000 GB-seconds.

## References

- Previous architecture: tag
  [`v1.0-ec2-ssm`](https://github.com/dmtschulz/mnist-anomaly-mlops-aws/tree/v1.0-ec2-ssm)
- [Lambda quotas](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html)
- [Configuring reserved concurrency](https://docs.aws.amazon.com/lambda/latest/dg/configuration-concurrency.html)
- [Lambda function URLs](https://docs.aws.amazon.com/lambda/latest/dg/lambda-urls.html)
- [AWS Free Tier](https://aws.amazon.com/free/)
- [`aws-actions/configure-aws-credentials` (OIDC)](https://github.com/aws-actions/configure-aws-credentials)
