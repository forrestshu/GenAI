from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.datasets.folder import default_loader
from torchvision.utils import make_grid
from tqdm import tqdm


@dataclass
class TrainConfig:
    data_dir: str
    output_dir: str = "outputs"
    image_size: int = 64
    batch_size: int = 128
    latent_dim: int = 100
    beta: float = 1.0
    epochs: int = 25
    learning_rate: float = 1e-3
    val_ratio: float = 0.1
    num_workers: int = 0
    seed: int = 42
    limit_images: int | None = None


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a VAE on CelebA face images.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/Users/forrestshu/Database/Coursework Datasets/Face_Attributes_Data/Image",
        help="Directory containing face images.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for artifacts.")
    parser.add_argument("--image-size", type=int, default=64, help="Image size after resizing.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent dimension.")
    parser.add_argument("--beta", type=float, default=1.0, help="KL loss weight.")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="AdamW learning rate.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--limit-images",
        type=int,
        default=None,
        help="Optional cap for fast experiments or smoke tests.",
    )
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FlatImageFolder(Dataset[torch.Tensor]):
    def __init__(self, root: str | Path, transform: transforms.Compose, limit: int | None = None) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Data directory not found: {self.root}")

        valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.image_paths = sorted(
            path for path in self.root.iterdir() if path.is_file() and path.suffix.lower() in valid_suffixes
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No image files found in: {self.root}")
        if limit is not None:
            self.image_paths = self.image_paths[:limit]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = default_loader(str(self.image_paths[index]))
        return self.transform(image)


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 100) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, 256 * 4 * 4)
        self.dec_block1 = nn.Sequential(nn.Conv2d(256, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True))
        self.dec_block2 = nn.Sequential(nn.Conv2d(128, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True))
        self.dec_block3 = nn.Sequential(nn.Conv2d(64, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True))
        self.output_layer = nn.Sequential(nn.Conv2d(32, 3, kernel_size=3, padding=1), nn.Sigmoid())

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(x)
        flattened = torch.flatten(features, start_dim=1)
        mu = self.fc_mu(flattened)
        logvar = self.fc_logvar(flattened)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.decoder_input(z).view(-1, 256, 4, 4)
        x = F.interpolate(x, size=(8, 8), mode="bilinear", align_corners=False)
        x = self.dec_block1(x)
        x = F.interpolate(x, size=(16, 16), mode="bilinear", align_corners=False)
        x = self.dec_block2(x)
        x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        x = self.dec_block3(x)
        x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
        x = self.output_layer(x)
        return x

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar


def vae_loss(
    x: torch.Tensor,
    reconstruction: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mse = F.mse_loss(reconstruction, x, reduction="mean")
    kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    total = mse + beta * kl
    return total, mse, kl


def build_dataloaders(config: TrainConfig) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
        ]
    )
    dataset = FlatImageFolder(config.data_dir, transform=transform, limit=config.limit_images)
    val_size = max(1, int(len(dataset) * config.val_ratio))
    train_size = len(dataset) - val_size
    if train_size <= 0:
        raise ValueError("Dataset is too small for the requested validation ratio.")

    generator = torch.Generator().manual_seed(config.seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def save_grid(images: torch.Tensor, output_path: Path, nrow: int = 8, title: str | None = None) -> None:
    grid = make_grid(images.cpu(), nrow=nrow)
    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0).clamp(0, 1))
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def train_one_epoch(
    model: VAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    beta: float,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_kl = 0.0
    num_samples = 0

    progress = tqdm(loader, desc="Train", leave=False)
    for batch in progress:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        reconstruction, mu, logvar = model(batch)
        loss, mse, kl = vae_loss(batch, reconstruction, mu, logvar, beta)
        loss.backward()
        optimizer.step()

        batch_size = batch.size(0)
        total_loss += loss.item() * batch_size
        total_mse += mse.item() * batch_size
        total_kl += kl.item() * batch_size
        num_samples += batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}", mse=f"{mse.item():.4f}", kl=f"{kl.item():.4f}")

    return {
        "loss": total_loss / num_samples,
        "mse": total_mse / num_samples,
        "kl": total_kl / num_samples,
    }


@torch.no_grad()
def evaluate(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    beta: float,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_kl = 0.0
    num_samples = 0

    for batch in tqdm(loader, desc="Val", leave=False):
        batch = batch.to(device)
        reconstruction, mu, logvar = model(batch)
        loss, mse, kl = vae_loss(batch, reconstruction, mu, logvar, beta)

        batch_size = batch.size(0)
        total_loss += loss.item() * batch_size
        total_mse += mse.item() * batch_size
        total_kl += kl.item() * batch_size
        num_samples += batch_size

    return {
        "loss": total_loss / num_samples,
        "mse": total_mse / num_samples,
        "kl": total_kl / num_samples,
    }


def plot_history(history: dict[str, list[float]], output_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_mse"], label="Train MSE")
    axes[0].plot(epochs, history["val_mse"], label="Val MSE")
    axes[0].plot(epochs, history["train_kl"], label="Train KL")
    axes[0].plot(epochs, history["val_kl"], label="Val KL")
    axes[0].set_title("MSE and KL Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_loss"], label="Train Total Loss")
    axes[1].plot(epochs, history["val_loss"], label="Val Total Loss")
    axes[1].set_title("Total Loss Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def save_reconstructions(model: VAE, loader: DataLoader, device: torch.device, output_path: Path) -> None:
    model.eval()
    batch = next(iter(loader)).to(device)
    reconstruction, _, _ = model(batch)
    originals = batch[:8].cpu()
    reconstructions = reconstruction[:8].cpu()
    comparison = torch.cat([originals, reconstructions], dim=0)
    save_grid(comparison, output_path, nrow=8, title="Top: Original, Bottom: Reconstruction")


@torch.no_grad()
def save_generated_samples(
    model: VAE,
    device: torch.device,
    latent_dim: int,
    output_path: Path,
    num_samples: int = 64,
) -> None:
    model.eval()
    z = torch.randn(num_samples, latent_dim, device=device)
    samples = model.decode(z)
    save_grid(samples, output_path, nrow=8, title="Generated Samples")


@torch.no_grad()
def save_interpolation(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    steps: int,
    output_path: Path,
) -> None:
    model.eval()
    batch = next(iter(loader)).to(device)
    mu, logvar = model.encode(batch[:2])
    z1 = model.reparameterize(mu[:1], logvar[:1])
    z2 = model.reparameterize(mu[1:2], logvar[1:2])

    alphas = torch.linspace(0, 1, steps, device=device).view(-1, 1)
    interpolated = (1 - alphas) * z1 + alphas * z2
    samples = model.decode(interpolated)
    save_grid(samples, output_path, nrow=steps, title="Latent Space Interpolation")


def dump_json(data: dict, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def main() -> None:
    config = parse_args()
    set_seed(config.seed)
    device = resolve_device()

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_dataloaders(config)
    first_batch = next(iter(train_loader))
    save_grid(first_batch[:64], output_dir / "train_batch_grid.png", nrow=8, title="Training Batch Preview")

    model = VAE(latent_dim=config.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_mse": [],
        "val_mse": [],
        "train_kl": [],
        "val_kl": [],
    }
    best_val_loss = float("inf")
    best_model_path = output_dir / "best_vae.pt"

    for epoch in range(1, config.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, config.beta)
        val_metrics = evaluate(model, val_loader, device, config.beta)

        for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
            history[f"{prefix}_loss"].append(metrics["loss"])
            history[f"{prefix}_mse"].append(metrics["mse"])
            history[f"{prefix}_kl"].append(metrics["kl"])

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train loss={train_metrics['loss']:.4f} mse={train_metrics['mse']:.4f} kl={train_metrics['kl']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} mse={val_metrics['mse']:.4f} kl={val_metrics['kl']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "best_val_loss": best_val_loss,
                },
                best_model_path,
            )

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    plot_history(history, output_dir / "loss_curves.png")
    save_reconstructions(model, val_loader, device, output_dir / "reconstructions.png")
    save_generated_samples(model, device, config.latent_dim, output_dir / "generated_samples.png")
    save_interpolation(model, val_loader, device, steps=10, output_path=output_dir / "latent_interpolation.png")

    summary = {
        "device": str(device),
        "dataset_size": len(train_loader.dataset) + len(val_loader.dataset),
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "best_val_loss": best_val_loss,
        "config": asdict(config),
        "history": history,
    }
    dump_json(summary, output_dir / "training_summary.json")
    dump_json(asdict(config), output_dir / "config.json")

    print(f"Artifacts saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
