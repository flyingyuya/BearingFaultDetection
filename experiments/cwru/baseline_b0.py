"""Run the B0 time-domain statistics and RBF-SVM validation baseline."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data.cwru.pipeline import load_cwru_records, make_temporal_windows
from .metrics import classification_metrics


FEATURE_NAMES = (
    "mean",
    "std",
    "rms",
    "peak_to_peak",
    "peak_absolute",
    "skewness",
    "kurtosis_pearson",
    "crest_factor",
    "shape_factor",
    "impulse_factor",
    "clearance_factor",
)


def extract_time_domain_features(signal: np.ndarray) -> np.ndarray:
    """Extract fixed time-domain statistics from one raw signal window."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size < 3 or not np.isfinite(values).all():
        raise ValueError("A feature window must be a finite 1D signal of length >= 3.")

    standard_deviation = float(values.std())
    if standard_deviation <= np.finfo(np.float64).eps:
        raise ValueError("Time-domain features are undefined for a constant window.")

    rms = float(np.sqrt(np.mean(np.square(values))))
    peak = float(np.max(np.abs(values)))
    mean_absolute = float(np.mean(np.abs(values)))
    mean_sqrt_absolute = float(np.mean(np.sqrt(np.abs(values))))
    epsilon = np.finfo(np.float64).eps
    features = np.asarray(
        [
            values.mean(),
            standard_deviation,
            rms,
            np.ptp(values),
            peak,
            skew(values, bias=False),
            kurtosis(values, fisher=False, bias=False),
            peak / max(rms, epsilon),
            rms / max(mean_absolute, epsilon),
            peak / max(mean_absolute, epsilon),
            peak / max(mean_sqrt_absolute**2, epsilon),
        ],
        dtype=np.float64,
    )
    if not np.isfinite(features).all():
        raise ValueError("Time-domain feature extraction produced non-finite values.")
    return features


def _build_splits(
    data_root: Path, window_size: int, stride: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    records = load_cwru_records(data_root)
    class_names = [record.class_name for record in records]
    feature_rows: dict[str, list[np.ndarray]] = {
        "train": [],
        "validation": [],
    }
    label_rows: dict[str, list[int]] = {"train": [], "validation": []}

    for record in records:
        windows = make_temporal_windows(
            record, window_size=window_size, stride=stride
        )
        for split in feature_rows:
            for window in windows[split]:
                feature_rows[split].append(extract_time_domain_features(window.values))
                label_rows[split].append(window.label)

    features = {
        split: np.stack(rows)
        for split, rows in feature_rows.items()
    }
    labels = {
        split: np.asarray(rows, dtype=np.int64)
        for split, rows in label_rows.items()
    }
    expected_labels = np.arange(len(class_names))
    for split, split_labels in labels.items():
        if not np.array_equal(np.unique(split_labels), expected_labels):
            raise ValueError(f"{split} split does not contain every configured class.")
    return features, labels, class_names


def run_b0(
    data_root: Path,
    window_size: int = 4096,
    stride: int = 2048,
) -> dict[str, object]:
    """Fit B0 on train windows and report validation-only metrics."""
    if window_size < 3 or stride <= 0:
        raise ValueError("Window size must be >= 3 and stride must be positive.")

    features, labels, class_names = _build_splits(data_root, window_size, stride)
    classifier = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1.0, gamma="scale"),
    )
    train_started = time.perf_counter()
    classifier.fit(features["train"], labels["train"])
    training_seconds = time.perf_counter() - train_started

    inference_started = time.perf_counter()
    predictions = classifier.predict(features["validation"])
    inference_seconds = time.perf_counter() - inference_started

    return {
        "baseline": "B0",
        "model": "StandardScaler + RBF-SVM",
        "features": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
        "hyperparameters": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        "window_size": window_size,
        "stride": stride,
        "normalization": "StandardScaler fit on training windows only",
        "samples": {
            split: int(split_labels.size) for split, split_labels in labels.items()
        },
        "class_names": class_names,
        "validation": classification_metrics(
            labels["validation"], predictions, class_names
        ),
        "support_vector_count": int(
            classifier.named_steps["svc"].support_vectors_.shape[0]
        ),
        "training_seconds": training_seconds,
        "validation_inference_seconds": inference_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("Datasets/CWRU"))
    parser.add_argument("--window-size", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=2048)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = run_b0(args.data_root, args.window_size, args.stride)
    output = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
