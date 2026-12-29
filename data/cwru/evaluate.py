"""Evaluate a frozen KAT checkpoint on the CWRU test cache."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from timm.models import create_model, load_checkpoint
from torch.utils.data import DataLoader

from .dataset import CWRUFeatureDataset
from models import kavisiontransformer


DEFAULT_MODEL = "kat_tiny_swish_patch16_256x128"


def _load_class_names(
    cache_dir: Path, targets: np.ndarray, num_classes: int
) -> list[str]:
    split_path = cache_dir / "test.npz"
    with np.load(split_path, allow_pickle=False) as split_data:
        if "class_names" not in split_data.files:
            raise ValueError(f"Test cache is missing class names: {split_path}")
        cache_labels = np.asarray(split_data["labels"], dtype=np.int64)
        cache_names = np.asarray(split_data["class_names"], dtype=str)

    if cache_labels.shape != targets.shape or not np.array_equal(cache_labels, targets):
        raise ValueError("Test cache labels do not match the loaded test dataset.")
    if cache_names.shape != cache_labels.shape:
        raise ValueError("Test cache class names and labels have incompatible shapes.")

    names_by_label: dict[int, str] = {}
    labels_by_name: dict[str, int] = {}
    for label, name in zip(cache_labels, cache_names):
        label = int(label)
        name = str(name)
        if not name:
            raise ValueError("Test cache contains an empty class name.")
        if label in names_by_label and names_by_label[label] != name:
            raise ValueError(f"Label {label} maps to multiple class names.")
        if name in labels_by_name and labels_by_name[name] != label:
            raise ValueError(f"Class name {name!r} maps to multiple labels.")
        names_by_label[label] = name
        labels_by_name[name] = label

    expected_labels = set(range(num_classes))
    if set(names_by_label) != expected_labels:
        raise ValueError("Test cache must contain every class label exactly by index.")
    return [names_by_label[label] for label in range(num_classes)]


def _summarize_predictions(
    targets: np.ndarray, scores: np.ndarray, class_names: list[str]
) -> dict[str, object]:
    targets = np.asarray(targets, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    num_classes = len(class_names)
    if (
        targets.ndim != 1
        or scores.ndim != 2
        or scores.shape != (targets.size, num_classes)
        or targets.size == 0
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Predictions must be finite scores matching non-empty targets.")
    if np.any(targets < 0) or np.any(targets >= num_classes):
        raise ValueError("Test labels are outside the model's class range.")

    support = np.bincount(targets, minlength=num_classes)
    if np.any(support == 0):
        missing = np.flatnonzero(support == 0).tolist()
        raise ValueError(f"Test split is missing class labels: {missing}")

    predictions = scores.argmax(axis=1)
    top_k = min(5, num_classes)
    top_k_predictions = np.argsort(scores, axis=1)[:, -top_k:]
    top_k_correct = np.any(top_k_predictions == targets[:, None], axis=1)
    precision, recall, f1, class_support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=np.arange(num_classes),
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=np.arange(num_classes))

    return {
        "sample_count": int(targets.size),
        "top1_accuracy_percent": float(np.mean(predictions == targets) * 100),
        "top5_accuracy_percent": float(np.mean(top_k_correct) * 100),
        "top_k": top_k,
        "balanced_accuracy_percent": float(
            balanced_accuracy_score(targets, predictions) * 100
        ),
        "macro_f1_percent": float(
            f1_score(
                targets,
                predictions,
                labels=np.arange(num_classes),
                average="macro",
                zero_division=0,
            )
            * 100
        ),
        "per_class": [
            {
                "label": label,
                "class_name": class_names[label],
                "support": int(class_support[label]),
                "precision_percent": float(precision[label] * 100),
                "recall_percent": float(recall[label] * 100),
                "f1_percent": float(f1[label] * 100),
            }
            for label in range(num_classes)
        ],
        "confusion_matrix_labels": class_names,
        "confusion_matrix": matrix.tolist(),
    }


def evaluate_test_split(
    data_dir: Path,
    checkpoint: Path,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
    device_name: str = "cuda",
) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "This KAT model uses Triton CUDA activations; test evaluation requires CUDA."
        )

    dataset = CWRUFeatureDataset(data_dir, split="test")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    model = create_model(
        model_name,
        pretrained=False,
        in_chans=dataset.input_shape[0],
        num_classes=dataset.num_classes,
    )
    load_checkpoint(model, str(checkpoint), use_ema=False, strict=True)
    model.to(device).eval()

    all_targets: list[torch.Tensor] = []
    all_scores: list[torch.Tensor] = []
    loss_total = 0.0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            scores = model(inputs)
            if scores.ndim != 2 or scores.shape[1] != dataset.num_classes:
                raise ValueError("Model output shape does not match the test labels.")
            loss_total += float(
                torch.nn.functional.cross_entropy(
                    scores, targets, reduction="sum"
                ).item()
            )
            all_targets.append(targets.cpu())
            all_scores.append(scores.cpu())

    targets = torch.cat(all_targets).numpy()
    scores = torch.cat(all_scores).numpy()
    class_names = _load_class_names(data_dir, targets, dataset.num_classes)
    metrics = _summarize_predictions(targets, scores, class_names)
    metrics.update(
        {
            "split": "test",
            "checkpoint": str(checkpoint.resolve()),
            "model": model_name,
            "mean_cross_entropy": loss_total / targets.size,
        }
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("Datasets/ProcessedCWRU_py/raw-stft"),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = evaluate_test_split(
        args.data_dir,
        args.checkpoint,
        model_name=args.model,
        batch_size=args.batch_size,
        device_name=args.device,
    )
    output = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
