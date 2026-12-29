"""Raw CWRU loading and leakage-safe temporal window splitting."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.io import loadmat


DEFAULT_EXPERIMENT = "12DriveEndFault"
DEFAULT_NORMAL_EXPERIMENT = "NormalBaseline"
DEFAULT_RPM = "1797"
DEFAULT_INCHES = ("0.007", "0.014", "0.021")
DEFAULT_FAULTS = ("Ball", "InnerRace", "OuterRace6")
DEFAULT_SIGNAL_LENGTH = 119_808
SUPPORTED_RPMS = ("1797", "1772", "1750", "1730")
NORMAL_DE_KEYS_BY_RPM = {
    "1797": "X097_DE_time",
    "1772": "X098_DE_time",
    "1750": "X099_DE_time",
    "1730": "X100_DE_time",
}


@dataclass(frozen=True)
class CWRURecord:
    class_name: str
    label: int
    path: Path
    signal: np.ndarray


@dataclass(frozen=True)
class SignalWindow:
    class_name: str
    label: int
    source: Path
    split: str
    start: int
    values: np.ndarray


@dataclass(frozen=True)
class NormalizationStats:
    mean: float
    std: float


def load_cwru_records(
    data_root: str | Path,
    experiment: str = DEFAULT_EXPERIMENT,
    normal_experiment: str = DEFAULT_NORMAL_EXPERIMENT,
    rpm: str = DEFAULT_RPM,
    inches: Iterable[str] = DEFAULT_INCHES,
    faults: Iterable[str] = DEFAULT_FAULTS,
    max_samples: int | None = DEFAULT_SIGNAL_LENGTH,
) -> list[CWRURecord]:
    """Load the configured 10-class CWRU DE-time task from raw MATLAB files."""
    if max_samples is not None and max_samples <= 0:
        raise ValueError("Maximum signal length must be positive.")

    root = Path(data_root)
    records: list[CWRURecord] = []
    class_specs = [("Normal", normal_experiment, "Normal.mat")]
    class_specs.extend(
        (
            f"{fault}_{inch.replace('0.', '')}",
            experiment,
            f"{inch}-{fault}.mat",
        )
        for inch in inches
        for fault in faults
    )

    for label, (class_name, experiment_name, filename) in enumerate(class_specs):
        path = root / experiment_name / rpm / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing CWRU signal file: {path}")

        mat = loadmat(path)
        signal_keys = [key for key in mat if "DE_time" in key]
        if experiment_name == normal_experiment:
            expected_key = NORMAL_DE_KEYS_BY_RPM.get(rpm)
            if expected_key is None:
                raise ValueError(f"Unsupported CWRU RPM: {rpm}")
            if expected_key not in signal_keys:
                raise ValueError(
                    f"Expected normal-signal variable {expected_key} in {path}, "
                    f"found {signal_keys}"
                )
            signal_key = expected_key
        elif len(signal_keys) == 1:
            signal_key = signal_keys[0]
        else:
            raise ValueError(
                f"Expected exactly one DE_time variable in {path}, found {signal_keys}"
            )

        signal = np.asarray(mat[signal_key], dtype=np.float64).squeeze()
        if signal.ndim != 1 or signal.size == 0:
            raise ValueError(
                f"Expected a non-empty 1D DE_time signal in {path}, "
                f"got shape {signal.shape}"
            )
        if not np.isfinite(signal).all():
            raise ValueError(f"DE_time signal contains non-finite values: {path}")
        if max_samples is not None:
            if signal.size < max_samples:
                raise ValueError(
                    f"Signal in {path} has {signal.size} samples; "
                    f"{max_samples} are required"
                )
            signal = signal[:max_samples]

        records.append(CWRURecord(class_name, label, path, signal))

    return records


def temporal_split_ranges(
    signal_length: int,
    window_size: int,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    guard_samples: int | None = None,
) -> dict[str, tuple[int, int]]:
    """Return chronological, non-overlapping split ranges with a boundary guard.

    ``guard_samples`` is the total excluded distance around each split boundary,
    divided evenly between the two adjacent splits.
    """
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(ratio <= 0 for ratio in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError("Train, validation, and test ratios must be positive and sum to 1.")
    if signal_length <= 0 or window_size <= 0:
        raise ValueError("Signal length and window size must be positive.")

    guard = window_size if guard_samples is None else guard_samples
    if guard < 0:
        raise ValueError("Guard size cannot be negative.")

    first_boundary = int(signal_length * train_ratio)
    second_boundary = int(signal_length * (train_ratio + validation_ratio))
    half_guard = guard // 2
    ranges = {
        "train": (0, first_boundary - half_guard),
        "validation": (first_boundary + half_guard, second_boundary - half_guard),
        "test": (second_boundary + half_guard, signal_length),
    }
    for split, (start, stop) in ranges.items():
        if stop - start < window_size:
            raise ValueError(
                f"{split} block has {max(0, stop - start)} samples; "
                f"at least {window_size} are required"
            )
    return ranges


def make_temporal_windows(
    record: CWRURecord,
    window_size: int = 4096,
    stride: int = 2048,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    guard_samples: int | None = None,
) -> dict[str, list[SignalWindow]]:
    """Split a raw record before windowing so no window crosses a split boundary."""
    if stride <= 0:
        raise ValueError("Window stride must be positive.")
    ranges = temporal_split_ranges(
        record.signal.size,
        window_size,
        train_ratio,
        validation_ratio,
        test_ratio,
        guard_samples,
    )
    windows: dict[str, list[SignalWindow]] = {}
    for split, (block_start, block_stop) in ranges.items():
        starts = range(block_start, block_stop - window_size + 1, stride)
        windows[split] = [
            SignalWindow(
                record.class_name,
                record.label,
                record.path,
                split,
                start,
                record.signal[start : start + window_size],
            )
            for start in starts
        ]
        if not windows[split]:
            raise ValueError(
                f"No windows generated for {record.class_name} {split} split"
            )
    return windows


def fit_normalization(windows: Iterable[SignalWindow]) -> NormalizationStats:
    """Fit scalar signal normalization from training windows only."""
    count = 0
    value_sum = 0.0
    square_sum = 0.0
    for window in windows:
        if window.split != "train":
            raise ValueError("Normalization statistics may only use training windows.")
        values = np.asarray(window.values, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError("Normalization requires finite, non-empty 1D windows.")
        count += values.size
        value_sum += float(values.sum(dtype=np.float64))
        square_sum += float(np.square(values).sum(dtype=np.float64))

    if count == 0:
        raise ValueError("Cannot fit normalization on an empty training split.")
    mean = value_sum / count
    variance = square_sum / count - mean * mean
    std = float(np.sqrt(max(variance, 0.0)))
    if not np.isfinite(std) or std <= np.finfo(np.float64).eps:
        raise ValueError("Training windows have zero or invalid standard deviation.")
    return NormalizationStats(mean, std)


def normalize_signal(values: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    """Apply training-fitted standardization to a signal window."""
    return ((np.asarray(values, dtype=np.float32) - stats.mean) / stats.std).astype(
        np.float32
    )
