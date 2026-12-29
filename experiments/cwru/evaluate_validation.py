"""Evaluate a saved classifier checkpoint on the CWRU validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from timm.models import create_model, load_checkpoint
from torch.utils.data import DataLoader

from data.cwru.dataset import CWRUFeatureDataset
from models import kavisiontransformer as _kavisiontransformer
from .metrics import classification_metrics


def _class_names_for_split(
    data_dir: Path, split: str, labels: np.ndarray, num_classes: int
) -> list[str]:
    with np.load(data_dir / f"{split}.npz", allow_pickle=False) as cached:
        cache_labels = np.asarray(cached["labels"], dtype=np.int64)
        names = np.asarray(cached["class_names"], dtype=str)
    if not np.array_equal(labels, cache_labels) or names.shape != labels.shape:
        raise ValueError(f"{split} cache class names do not match its labels.")

    names_by_label: dict[int, str] = {}
    for label, name in zip(labels, names):
        label, name = int(label), str(name)
        if not name:
            raise ValueError("Cache contains an empty class name.")
        if label in names_by_label and names_by_label[label] != name:
            raise ValueError(f"Label {label} maps to multiple class names.")
        names_by_label[label] = name
    if set(names_by_label) != set(range(num_classes)):
        raise ValueError("Validation cache must contain all configured classes.")
    return [names_by_label[label] for label in range(num_classes)]


def evaluate_validation_checkpoint(
    data_dir: Path,
    checkpoint: Path,
    model_name: str = "resnet18",
    batch_size: int = 32,
    device_name: str = "cuda",
) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    dataset = CWRUFeatureDataset(data_dir, split="validation")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = create_model(
        model_name,
        pretrained=False,
        in_chans=dataset.input_shape[0],
        num_classes=dataset.num_classes,
    )
    load_checkpoint(model, str(checkpoint), use_ema=False, strict=True)
    model.to(device).eval()

    targets: list[torch.Tensor] = []
    predictions: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, batch_targets in loader:
            logits = model(inputs.to(device))
            if logits.ndim != 2 or logits.shape[1] != dataset.num_classes:
                raise ValueError("Model output shape does not match the class count.")
            targets.append(batch_targets)
            predictions.append(logits.argmax(dim=1).cpu())

    target_values = torch.cat(targets).numpy()
    predicted_values = torch.cat(predictions).numpy()
    class_names = _class_names_for_split(
        data_dir, "validation", target_values, dataset.num_classes
    )
    result = classification_metrics(target_values, predicted_values, class_names)
    result.update(
        {
            "split": "validation",
            "checkpoint": str(checkpoint.resolve()),
            "model": model_name,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("Datasets/ProcessedCWRU_py/raw-stft"),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = evaluate_validation_checkpoint(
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
