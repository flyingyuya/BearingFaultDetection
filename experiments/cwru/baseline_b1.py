"""Run the B1 raw-vibration lightweight 1D CNN baseline."""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data.cwru.pipeline import (
    SignalWindow,
    fit_normalization,
    load_cwru_records,
    make_temporal_windows,
    normalize_signal,
)
from .metrics import classification_metrics


class Lightweight1DCNN(nn.Module):
    """Compact convolutional classifier for 4096-sample vibration windows."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def _load_splits(
    data_root: Path, window_size: int, stride: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    records = load_cwru_records(data_root)
    class_names = [record.class_name for record in records]
    windows_by_split: dict[str, list[SignalWindow]] = {
        "train": [],
        "validation": [],
    }

    for record in records:
        split_windows = make_temporal_windows(
            record, window_size=window_size, stride=stride
        )
        for split in windows_by_split:
            windows_by_split[split].extend(split_windows[split])

    normalization = fit_normalization(windows_by_split["train"])
    features: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    expected_labels = np.arange(len(class_names))
    for split, windows in windows_by_split.items():
        features[split] = np.stack(
            [normalize_signal(window.values, normalization) for window in windows]
        )
        labels[split] = np.asarray(
            [window.label for window in windows], dtype=np.int64
        )
        if not np.array_equal(np.unique(labels[split]), expected_labels):
            raise ValueError(f"{split} split does not contain every configured class.")
    return features, labels, class_names


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_targets: list[torch.Tensor] = []
    all_predictions: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            all_targets.append(targets)
            all_predictions.append(logits.argmax(dim=1).cpu())
    return (
        torch.cat(all_targets).numpy(),
        torch.cat(all_predictions).numpy(),
    )


def _run_seed(
    features: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    class_names: list[str],
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    _seed_everything(seed)
    train_dataset = TensorDataset(
        torch.from_numpy(features["train"]).unsqueeze(1),
        torch.from_numpy(labels["train"]),
    )
    validation_dataset = TensorDataset(
        torch.from_numpy(features["validation"]).unsqueeze(1),
        torch.from_numpy(labels["validation"]),
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=generator
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False
    )

    model = Lightweight1DCNN(len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    training_started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(inputs), targets)
            loss.backward()
            optimizer.step()

        target_values, predicted_values = _predict(model, validation_loader, device)
        accuracy = float(np.mean(target_values == predicted_values))
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    training_seconds = time.perf_counter() - training_started
    if best_state is None:
        raise RuntimeError("Training completed without a validation checkpoint.")
    model.load_state_dict(best_state)
    target_values, predicted_values = _predict(model, validation_loader, device)
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "validation": classification_metrics(
            target_values, predicted_values, class_names
        ),
        "train_and_validation_selection_seconds": training_seconds,
    }


def run_b1(
    data_root: Path,
    seeds: list[int],
    epochs: int = 50,
    batch_size: int = 32,
    device_name: str = "auto",
    window_size: int = 4096,
    stride: int = 2048,
) -> dict[str, Any]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("At least one unique random seed is required.")
    if epochs <= 0 or batch_size <= 0 or window_size < 3 or stride <= 0:
        raise ValueError("Epochs, batch size, and stride must be positive.")

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    features, labels, class_names = _load_splits(data_root, window_size, stride)
    runs = [
        _run_seed(features, labels, class_names, seed, epochs, batch_size, device)
        for seed in seeds
    ]
    metric_names = (
        "accuracy_percent",
        "balanced_accuracy_percent",
        "macro_f1_percent",
    )
    summary = {
        metric: {
            "mean": float(
                np.mean([run["validation"][metric] for run in runs])
            ),
            "std": float(
                np.std(
                    [run["validation"][metric] for run in runs],
                    ddof=1 if len(runs) > 1 else 0,
                )
            ),
        }
        for metric in metric_names
    }
    model = Lightweight1DCNN(len(class_names))
    return {
        "baseline": "B1",
        "model": "Lightweight1DCNN",
        "architecture": "Conv1d 1-16-32-64, adaptive average pooling",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "window_size": window_size,
        "stride": stride,
        "normalization": "global mean/std fitted from training raw windows only",
        "optimizer": {"name": "AdamW", "learning_rate": 1e-3, "weight_decay": 1e-4},
        "epochs": epochs,
        "batch_size": batch_size,
        "device": str(device),
        "samples": {split: int(values.size) for split, values in labels.items()},
        "class_names": class_names,
        "runs": runs,
        "validation_summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("Datasets/CWRU"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--window-size", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=2048)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = run_b1(
        args.data_root,
        args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device_name=args.device,
        window_size=args.window_size,
        stride=args.stride,
    )
    output = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
