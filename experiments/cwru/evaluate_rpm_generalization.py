"""Evaluate a frozen CWRU feature model on a held-out motor speed."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from timm.models import create_model, load_checkpoint
from torch.utils.data import DataLoader, TensorDataset

from data.cwru.pipeline import CWRURecord, load_cwru_records
from data.cwru.preprocess import (
    FMD_CWT_CONFIG,
    FMD_STFT_CONFIG,
    FIXED_FILTERBANK_BANDS_HZ,
    RAW_CWT_CONFIG,
    fmd_cwt_features,
    fmd_cwt_config,
    fmd_stft_features,
    fixed_filterbank_components,
    log_magnitude_stft,
    raw_cwt_features,
)
from models import kavisiontransformer as _kavisiontransformer  # Register KAT models.
from .metrics import classification_metrics


def _load_training_reference(
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], dict[str, Any]]:
    metadata_path = cache_dir / "metadata.json"
    train_path = cache_dir / "train.npz"
    normalization_path = cache_dir / "normalization.npz"
    for path in (metadata_path, train_path, normalization_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing training reference file: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    method = metadata.get("method")
    if method not in (
        "raw-stft",
        "filterbank-stft",
        "raw-cwt",
        "fmd-stft",
        "fmd-cwt",
    ):
        raise ValueError(
            "Reference cache must use raw-stft, filterbank-stft, raw-cwt, "
            "fmd-stft, or fmd-cwt."
        )
    if metadata.get("normalization_fit_split") != "train":
        raise ValueError("Reference normalization must be fitted on the train split.")
    fmd_cwt_settings = metadata.get("fmd_cwt")
    fmd_mode_num = FMD_CWT_CONFIG["mode_num"]
    if method == "fmd-cwt":
        if not isinstance(fmd_cwt_settings, dict):
            raise ValueError("Reference cache has missing FMD-CWT settings.")
        fmd_mode_num = fmd_cwt_settings.get("mode_num")
        if type(fmd_mode_num) is not int or fmd_mode_num <= 0:
            raise ValueError("Reference cache has an invalid FMD mode count.")
        if fmd_cwt_settings != fmd_cwt_config(fmd_mode_num):
            raise ValueError("Reference cache uses incompatible FMD-CWT settings.")

    expected_channels = {
        "raw-stft": 1,
        "filterbank-stft": len(FIXED_FILTERBANK_BANDS_HZ),
        "raw-cwt": 1,
        "fmd-stft": FMD_STFT_CONFIG["mode_num"],
        "fmd-cwt": fmd_mode_num,
    }[method]

    with np.load(train_path, allow_pickle=False) as train_data:
        labels = np.asarray(train_data["labels"], dtype=np.int64)
        names = np.asarray(train_data["class_names"], dtype=str)
        sources = np.asarray(train_data["sources"], dtype=str)
        features = np.asarray(train_data["features"])
    if (
        labels.ndim != 1
        or names.shape != labels.shape
        or sources.shape != labels.shape
        or features.ndim != 4
        or features.shape[0] != labels.size
        or features.shape[1:] != (expected_channels, 256, 128)
    ):
        raise ValueError("Training reference cache has incompatible data shapes.")

    names_by_label: dict[int, str] = {}
    for label, name in zip(labels, names):
        label, name = int(label), str(name)
        if not name or (label in names_by_label and names_by_label[label] != name):
            raise ValueError("Training reference has an invalid label-to-class mapping.")
        names_by_label[label] = name
    if set(names_by_label) != set(range(len(names_by_label))):
        raise ValueError("Training reference labels must be contiguous from zero.")
    class_names = [names_by_label[label] for label in range(len(names_by_label))]

    training_rpms = sorted(
        {
            Path(source).parent.name
            for source in sources
            if Path(source).parent.name.isdigit()
        }
    )
    if not training_rpms:
        raise ValueError("Could not determine the training RPM from cached sources.")

    with np.load(normalization_path, allow_pickle=False) as stats:
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
    if (
        mean.shape != (features.shape[1],)
        or std.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(std <= 0)
    ):
        raise ValueError("Training normalization statistics are invalid.")

    expected_stft = {
        "window_size": 512,
        "overlap": 480,
        "nfft": 512,
        "frequency_bins": 256,
        "time_frames_after_padding": 128,
    }
    stft_settings = metadata.get("stft", {})
    if method == "raw-cwt":
        if metadata.get("raw_cwt") != RAW_CWT_CONFIG:
            raise ValueError("Reference cache uses incompatible raw-CWT settings.")
    elif method == "fmd-stft":
        expected_fmd_stft = {**FMD_STFT_CONFIG, "stft": expected_stft}
        if metadata.get("fmd_stft") != expected_fmd_stft:
            raise ValueError("Reference cache uses incompatible FMD-STFT settings.")
    if method in ("raw-stft", "filterbank-stft", "fmd-stft") and any(
        stft_settings.get(key) != value for key, value in expected_stft.items()
    ):
        raise ValueError("Reference cache uses incompatible STFT settings.")
    if method == "filterbank-stft":
        filterbank = metadata.get("filterbank", {})
        if (
            filterbank.get("type") != "zero-phase Butterworth"
            or filterbank.get("order") != 4
            or filterbank.get("bands_hz")
            != [list(band) for band in FIXED_FILTERBANK_BANDS_HZ]
            or filterbank.get("fixed_channel_count")
            != len(FIXED_FILTERBANK_BANDS_HZ)
        ):
            raise ValueError("Reference cache uses incompatible filter-bank settings.")
    return mean, std, class_names, training_rpms, metadata


def build_rpm_evaluation_features(
    records: list[CWRURecord],
    expected_class_names: list[str],
    window_size: int = 4096,
    stride: int = 2048,
    method: str = "raw-stft",
    fmd_mode_num: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    """Create all fixed-size evaluation windows without splitting target records."""
    if window_size <= 0 or stride <= 0:
        raise ValueError("Window size and stride must be positive.")
    if method not in (
        "raw-stft",
        "filterbank-stft",
        "raw-cwt",
        "fmd-stft",
        "fmd-cwt",
    ):
        raise ValueError(f"Unsupported evaluation feature method: {method}")
    if method == "fmd-cwt":
        fmd_cwt_config(fmd_mode_num)
    records_by_label = {record.label: record for record in records}
    if len(records_by_label) != len(records):
        raise ValueError("Evaluation records contain duplicate class labels.")
    if set(records_by_label) != set(range(len(expected_class_names))):
        raise ValueError("Evaluation records do not cover the training class labels.")
    if [
        records_by_label[label].class_name
        for label in range(len(expected_class_names))
    ] != expected_class_names:
        raise ValueError("Evaluation class names/order do not match the training task.")

    feature_rows: list[np.ndarray] = []
    label_rows: list[int] = []
    source_rows: list[str] = []
    counts_by_class: dict[str, int] = {}
    for label in range(len(expected_class_names)):
        record = records_by_label[label]
        if record.signal.size < window_size:
            raise ValueError(
                f"Signal for {record.class_name} is shorter than window_size."
            )
        components = (
            fixed_filterbank_components(record.signal)
            if method == "filterbank-stft"
            else record.signal[np.newaxis, :]
        )
        starts = range(0, record.signal.size - window_size + 1, stride)
        if method in ("raw-cwt", "fmd-stft", "fmd-cwt"):
            window_starts = list(starts)
            if not window_starts:
                raise ValueError(
                    f"No evaluation windows generated for {record.class_name}."
                )
            windows = np.stack(
                [
                    record.signal[start : start + window_size]
                    for start in window_starts
                ]
            )
            if method == "raw-cwt":
                window_features = raw_cwt_features(windows)
            elif method == "fmd-stft":
                window_features = fmd_stft_features(windows)
            elif method == "fmd-cwt":
                window_features = fmd_cwt_features(
                    windows, mode_num=fmd_mode_num
                )
            else:
                raise ValueError(f"Unsupported evaluation feature method: {method}")
            feature_rows.extend(window_features)
            label_rows.extend([label] * len(window_starts))
            source_rows.extend([str(record.path)] * len(window_starts))
            counts_by_class[record.class_name] = len(window_starts)
            continue

        count = 0
        for start in starts:
            feature_rows.append(
                np.stack(
                    [
                        log_magnitude_stft(component[start : start + window_size])
                        for component in components
                    ],
                    axis=0,
                )
            )
            label_rows.append(label)
            source_rows.append(str(record.path))
            count += 1
        if count == 0:
            raise ValueError(f"No evaluation windows generated for {record.class_name}.")
        counts_by_class[record.class_name] = count

    return (
        np.stack(feature_rows).astype(np.float32),
        np.asarray(label_rows, dtype=np.int64),
        source_rows,
        counts_by_class,
    )


def evaluate_rpm_generalization(
    data_root: Path,
    reference_cache: Path,
    checkpoint: Path,
    rpm: str,
    model_name: str,
    batch_size: int = 32,
    device_name: str = "cuda",
    window_size: int = 4096,
    stride: int = 2048,
) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    mean, std, class_names, training_rpms, metadata = _load_training_reference(
        reference_cache
    )
    if window_size != metadata.get("window_size") or stride != metadata.get("stride"):
        raise ValueError(
            "Evaluation window size and stride must match the training reference cache."
        )
    if rpm in training_rpms:
        raise ValueError(
            f"RPM {rpm} appears in the training cache; choose a held-out RPM."
        )

    records = load_cwru_records(data_root, rpm=rpm)
    features, labels, sources, counts_by_class = build_rpm_evaluation_features(
        records,
        class_names,
        window_size=window_size,
        stride=stride,
        method=metadata["method"],
        fmd_mode_num=(
            metadata["fmd_cwt"]["mode_num"]
            if metadata["method"] == "fmd-cwt"
            else FMD_CWT_CONFIG["mode_num"]
        ),
    )
    features = (features - mean[None, :, None, None]) / std[None, :, None, None]
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(features)),
        torch.from_numpy(labels),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = create_model(
        model_name,
        pretrained=False,
        in_chans=features.shape[1],
        num_classes=len(class_names),
    )
    load_checkpoint(model, str(checkpoint), use_ema=False, strict=True)
    model.to(device).eval()

    targets: list[torch.Tensor] = []
    predictions: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, batch_targets in loader:
            logits = model(inputs.to(device))
            if logits.ndim != 2 or logits.shape[1] != len(class_names):
                raise ValueError("Model output shape does not match the class count.")
            targets.append(batch_targets)
            predictions.append(logits.argmax(dim=1).cpu())

    result = classification_metrics(
        torch.cat(targets).numpy(),
        torch.cat(predictions).numpy(),
        class_names,
    )
    result.update(
        {
            "split": "held_out_rpm",
            "training_rpms": training_rpms,
            "evaluation_rpm": rpm,
            "source_record_count": len(set(sources)),
            "windows_per_class": counts_by_class,
            "window_size": window_size,
            "stride": stride,
            "normalization_source": str((reference_cache / "normalization.npz").resolve()),
            "checkpoint": str(checkpoint.resolve()),
            "model": model_name,
            "feature_method": metadata["method"],
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("Datasets/CWRU"))
    parser.add_argument(
        "--reference-cache",
        type=Path,
        default=Path("Datasets/ProcessedCWRU_py/raw-stft"),
    )
    parser.add_argument("--rpm", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--window-size", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=2048)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = evaluate_rpm_generalization(
        args.data_root,
        args.reference_cache,
        args.checkpoint,
        rpm=args.rpm,
        model_name=args.model,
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
