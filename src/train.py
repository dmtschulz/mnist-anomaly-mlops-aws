"""Train the MNIST autoencoder.

Runs locally without AWS: MNIST is downloaded through torchvision and all
outputs go to --output-dir. With --s3-bucket the checkpoint and the metrics
are additionally uploaded to S3.

    python src/train.py --epochs 1
"""

import argparse
import json
import logging
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms as T
from torchvision.datasets import MNIST
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

loss_fn = nn.MSELoss()


class Autoencoder(nn.Module):
    def __init__(self, h: int = 32, n_wide: int = 2048):
        super().__init__()
        # Stored in the checkpoint, so the model can be rebuilt for export
        # without knowing which hyperparameters it was trained with.
        self.config = {"h": h, "n_wide": n_wide}
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, n_wide),
            nn.Dropout(0.2),
            nn.LeakyReLU(),
            nn.Linear(n_wide, h),
            nn.LeakyReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h, n_wide),
            nn.Dropout(0.2),
            nn.LeakyReLU(),
            nn.Linear(n_wide, 784),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)  # (N, 784)
        return self.decoder(self.encoder(x)).view(-1, 1, 28, 28)


def get_data_loaders(
    data_dir: Path, batch_size: int, val_size: int, seed: int
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Train, validation and test loaders.

    The validation set is cut from the MNIST training set with a fixed seed. It
    calibrates the threshold and selects models, so the test set is only used
    to report numbers on data that neither the model nor the threshold saw.
    """
    transform = T.ToTensor()
    full_train = MNIST(data_dir, train=True, download=True, transform=transform)
    test_set = MNIST(data_dir, train=False, download=True, transform=transform)
    train_set, val_set = random_split(
        full_train,
        [len(full_train) - val_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=batch_size),
        DataLoader(test_set, batch_size=batch_size),
    )


def train(model: nn.Module, loader: DataLoader, epochs: int, lr: float) -> None:
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(1, epochs + 1):
        # disable=None hides the bar when output is not a terminal (CI logs),
        # where every update would otherwise become a separate line.
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", disable=None)
        total = 0.0
        for batch, _ in pbar:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        log.info("Epoch %d/%d: mean train loss %.6f", epoch, epochs, total / len(loader))


def reconstruction_errors(model: nn.Module, loader: DataLoader) -> torch.Tensor:
    """Mean squared error per image: the same anomaly score the API returns."""
    model.eval()
    errors = []
    with torch.no_grad():
        for batch, _ in loader:
            batch = batch.to(DEVICE)
            errors.append(((model(batch) - batch) ** 2).mean(dim=(1, 2, 3)).cpu())
    return torch.cat(errors)


def save_checkpoint(model: Autoencoder, path: Path) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_model(path: str | Path) -> Autoencoder:
    checkpoint = torch.load(path, map_location=DEVICE)
    model = Autoencoder(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(DEVICE).eval()


def upload_to_s3(bucket: str, files: dict[Path, str]) -> None:
    import boto3  # imported here so local runs do not need AWS libraries

    s3 = boto3.client("s3")
    for local_path, key in files.items():
        log.info("Uploading %s to s3://%s/%s", local_path, bucket, key)
        s3.upload_file(str(local_path), bucket, key)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the MNIST autoencoder.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--h-dim", type=int, default=32, help="Bottleneck size.")
    parser.add_argument("--n-wide", type=int, default=2048, help="Hidden layer size.")
    parser.add_argument(
        "--threshold-percentile", type=float, default=99.0,
        help="Percentile of validation errors used as the anomaly threshold.",
    )
    parser.add_argument("--val-size", type=int, default=5000, help="Images cut from the training set.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--s3-bucket", help="Upload outputs to this bucket. Local only if omitted.")
    parser.add_argument("--s3-key-model", default="models/candidate_model.pth")
    parser.add_argument("--s3-key-metrics", default="metrics/metrics.json")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    log.info("Using device: %s", DEVICE)

    train_loader, val_loader, test_loader = get_data_loaders(
        args.data_dir, args.batch_size, args.val_size, args.seed
    )
    model = Autoencoder(h=args.h_dim, n_wide=args.n_wide).to(DEVICE)
    train(model, train_loader, args.epochs, args.lr)

    # All MNIST digits are normal, so the threshold is the score that only
    # (100 - percentile)% of normal validation digits exceed.
    val_errors = reconstruction_errors(model, val_loader)
    val_loss = val_errors.mean().item()
    threshold = torch.quantile(val_errors, args.threshold_percentile / 100).item()

    # On unseen test digits the share above the threshold is the real false
    # positive rate. On the validation set it would match the percentile by construction.
    test_errors = reconstruction_errors(model, test_loader)
    test_loss = test_errors.mean().item()
    test_fpr = (test_errors > threshold).float().mean().item()
    log.info(
        "Val loss: %.6f, threshold (p%g): %.6f, test loss: %.6f, test false positive rate: %.2f%%",
        val_loss, args.threshold_percentile, threshold, test_loss, test_fpr * 100,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "candidate_model.pth"
    metrics_path = args.output_dir / "metrics.json"
    save_checkpoint(model, model_path)
    metrics = {
        "val_loss": val_loss,
        "test_loss": test_loss,
        "threshold": threshold,
        "threshold_percentile": args.threshold_percentile,
        "test_false_positive_rate": test_fpr,
        "epochs": args.epochs,
        "model_config": model.config,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    log.info("Saved %s and %s", model_path, metrics_path)

    if args.s3_bucket:
        upload_to_s3(args.s3_bucket, {model_path: args.s3_key_model, metrics_path: args.s3_key_metrics})


if __name__ == "__main__":
    main()
