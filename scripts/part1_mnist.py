from __future__ import annotations

import json
import math
import platform
import random
import ssl
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import certifi
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    model_kind: str
    batch_size: int
    learning_rate: float
    max_epochs: int = 4
    optimizer_kind: str = "adam"
    momentum: float = 0.9
    use_one_cycle: bool = False


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def hardware_summary() -> dict[str, str]:
    chip = platform.processor() or "unknown"
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        pass

    summary = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": chip,
        "torch_version": torch.__version__,
        "device": str(get_device()),
        "mps_available": str(torch.backends.mps.is_available()),
    }
    return summary


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self, batch_norm: bool) -> None:
        super().__init__()
        norm1 = nn.BatchNorm2d(32) if batch_norm else nn.Identity()
        norm2 = nn.BatchNorm2d(64) if batch_norm else nn.Identity()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            norm1,
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            norm2,
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(kind: str) -> nn.Module:
    if kind == "mlp":
        return MLP()
    if kind == "cnn":
        return SmallCNN(batch_norm=False)
    if kind == "cnn_bn":
        return SmallCNN(batch_norm=True)
    raise ValueError(f"Unsupported model kind: {kind}")


def get_loaders(batch_size: int) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_ds = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=1024, shuffle=False, num_workers=0, pin_memory=False
    )
    return train_loader, test_loader


def get_in_memory_loaders(batch_size: int) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_ds = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)

    train_images = torch.stack([image for image, _ in train_ds])
    train_labels = torch.tensor([label for _, label in train_ds], dtype=torch.long)
    test_images = torch.stack([image for image, _ in test_ds])
    test_labels = torch.tensor([label for _, label in test_ds], dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        TensorDataset(test_images, test_labels),
        batch_size=1024,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    return train_loader, test_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 1,
    repeats: int = 100,
) -> float:
    model.eval()
    sample = torch.randn(batch_size, 1, 28, 28, device=device)

    with torch.inference_mode():
        for _ in range(10):
            _ = model(sample)
        synchronize(device)

        latencies_ms = []
        for _ in range(repeats):
            start = time.perf_counter()
            _ = model(sample)
            synchronize(device)
            latencies_ms.append((time.perf_counter() - start) * 1000)

    return statistics.median(latencies_ms)


def train_until_target(
    config: ExperimentConfig,
    target_accuracy: float = 0.97,
) -> dict[str, object]:
    device = get_device()
    train_loader, test_loader = get_in_memory_loaders(config.batch_size)
    model = build_model(config.model_kind).to(device)
    if config.optimizer_kind == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    elif config.optimizer_kind == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=config.learning_rate, momentum=config.momentum
        )
    else:
        raise ValueError(f"Unsupported optimizer kind: {config.optimizer_kind}")
    criterion = nn.CrossEntropyLoss()
    scheduler = None
    if config.use_one_cycle:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.learning_rate,
            epochs=config.max_epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.3,
            anneal_strategy="cos",
        )

    # Warm up the backend and kernels before measuring time-to-target.
    warmup_images, warmup_labels = next(iter(train_loader))
    warmup_images = warmup_images.to(device)
    warmup_labels = warmup_labels.to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    warmup_logits = model(warmup_images)
    warmup_loss = criterion(warmup_logits, warmup_labels)
    warmup_loss.backward()
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    synchronize(device)

    history: list[dict[str, float]] = []
    start = time.perf_counter()
    time_to_target = None

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        train_loss = running_loss / seen
        test_loss, test_accuracy = evaluate(model, test_loader, device)
        elapsed = time.perf_counter() - start
        history.append(
            {
                "epoch": epoch,
                "elapsed_seconds": elapsed,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
            }
        )

        if time_to_target is None and test_accuracy >= target_accuracy:
            time_to_target = elapsed
            break

    single_latency_ms = benchmark_inference(model, device, batch_size=1, repeats=60)
    batch_latency_ms = benchmark_inference(model, device, batch_size=1024, repeats=20)

    return {
        "config": asdict(config),
        "history": history,
        "time_to_target_seconds": time_to_target,
        "reached_target": time_to_target is not None,
        "final_test_accuracy": history[-1]["test_accuracy"],
        "final_elapsed_seconds": history[-1]["elapsed_seconds"],
        "single_image_latency_ms": single_latency_ms,
        "batch_1024_latency_ms": batch_latency_ms,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def default_experiments() -> list[ExperimentConfig]:
    return [
        ExperimentConfig(
            name="MLP Adam bs=256",
            model_kind="mlp",
            batch_size=256,
            learning_rate=1e-3,
        ),
        ExperimentConfig(
            name="CNN Adam bs=256",
            model_kind="cnn",
            batch_size=256,
            learning_rate=1e-3,
        ),
        ExperimentConfig(
            name="CNN+BatchNorm Adam bs=512",
            model_kind="cnn_bn",
            batch_size=512,
            learning_rate=1e-3,
        ),
        ExperimentConfig(
            name="CNN Adam bs=128",
            model_kind="cnn",
            batch_size=128,
            learning_rate=1e-3,
        ),
        ExperimentConfig(
            name="CNN Adam bs=512",
            model_kind="cnn",
            batch_size=512,
            learning_rate=1e-3,
        ),
        ExperimentConfig(
            name="CNN Adam lr=5e-4",
            model_kind="cnn",
            batch_size=256,
            learning_rate=5e-4,
        ),
        ExperimentConfig(
            name="CNN Adam lr=2e-3",
            model_kind="cnn",
            batch_size=256,
            learning_rate=2e-3,
        ),
        ExperimentConfig(
            name="CNN SGD+OneCycle",
            model_kind="cnn",
            batch_size=256,
            learning_rate=0.3,
            optimizer_kind="sgd",
            use_one_cycle=True,
        ),
    ]


def run_suite(output_path: str | Path = ARTIFACTS_DIR / "part1_results.json") -> dict[str, object]:
    set_seed(42)
    results = [train_until_target(config) for config in default_experiments()]
    payload = {
        "hardware": hardware_summary(),
        "target_accuracy": 0.97,
        "results": results,
    }
    output_path = Path(output_path)
    output_path.write_text(json.dumps(payload, indent=2))
    return payload


def plot_results(payload: dict[str, object]) -> list[Path]:
    results = payload["results"]
    figures: list[Path] = []

    plt.figure(figsize=(9, 5))
    for result in results:
        xs = [step["elapsed_seconds"] for step in result["history"]]
        ys = [step["test_accuracy"] for step in result["history"]]
        if len(xs) > 1:
            plt.plot(xs, ys, marker="o", label=result["config"]["name"])
        else:
            plt.scatter(xs, ys, s=60, label=result["config"]["name"])
        for step in result["history"]:
            plt.annotate(
                f"E{step['epoch']}",
                (step["elapsed_seconds"], step["test_accuracy"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )
    plt.axhline(payload["target_accuracy"], color="black", linestyle="--", linewidth=1)
    plt.xlabel("Elapsed training time (s)")
    plt.ylabel("Test accuracy")
    plt.title("MNIST accuracy versus elapsed time by epoch")
    plt.legend()
    plt.tight_layout()
    accuracy_plot = ARTIFACTS_DIR / "part1_accuracy_vs_time.png"
    plt.savefig(accuracy_plot, dpi=180)
    plt.close()
    figures.append(accuracy_plot)

    labels = [result["config"]["name"] for result in results]
    values = [
        result["time_to_target_seconds"]
        if result["time_to_target_seconds"] is not None
        else math.nan
        for result in results
    ]
    plt.figure(figsize=(9, 5))
    plt.bar(labels, values, color=["#7aa6c2", "#df8f44", "#7cbe7b"])
    plt.ylabel("Seconds to 97% test accuracy")
    plt.title("Time-to-target comparison")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    bar_plot = ARTIFACTS_DIR / "part1_time_to_target.png"
    plt.savefig(bar_plot, dpi=180)
    plt.close()
    figures.append(bar_plot)

    return figures
