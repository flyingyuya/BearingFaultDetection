"""Generate split-safe time-frequency caches from raw CWRU recordings."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, resample, sosfiltfilt, stft

from .pipeline import (
    CWRURecord,
    DEFAULT_RPM,
    SUPPORTED_RPMS,
    load_cwru_records,
    temporal_split_ranges,
)
from .iceemdan import iceemdan


SPLITS = ("train", "validation", "test")
SPLIT_IDS = {name: index for index, name in enumerate(SPLITS)}
FIXED_FILTERBANK_BANDS_HZ = (
    (0.0, 750.0),
    (750.0, 1500.0),
    (1500.0, 3000.0),
    (3000.0, 5900.0),
)
FMD_CWT_CONFIG = {
    "mode_num": 2,
    "filter_size": 30,
    "cut_num": 7,
    "max_iter_num": 20,
    "mode_ordering": "ascending spectral centroid with stable ties",
    "wavelet": "gmw",
    "scale_range": [1.0, 128.0],
    "scale_count": 256,
    "frequency_axis": "ascending",
    "amplitude_transform": "log1p(abs(coefficients))",
    "time_frames": 128,
    "time_resampling": "scipy.signal.resample",
    "cwt_batch_size": 4,
}
RAW_CWT_CONFIG = {
    key: FMD_CWT_CONFIG[key]
    for key in (
        "wavelet",
        "scale_range",
        "scale_count",
        "frequency_axis",
        "amplitude_transform",
        "time_frames",
        "time_resampling",
        "cwt_batch_size",
    )
}
FMD_STFT_CONFIG = {
    key: FMD_CWT_CONFIG[key]
    for key in ("mode_num", "filter_size", "cut_num", "max_iter_num", "mode_ordering")
}


def fmd_cwt_config(mode_num: int = 2) -> dict[str, Any]:
    if type(mode_num) is not int or mode_num <= 0:
        raise ValueError("FMD mode count must be positive.")
    if mode_num > FMD_CWT_CONFIG["cut_num"]:
        raise ValueError(
            f"FMD mode count cannot exceed cut_num "
            f"({FMD_CWT_CONFIG['cut_num']})."
        )
    return {**FMD_CWT_CONFIG, "mode_num": mode_num}


def log_magnitude_stft(
    values: np.ndarray,
    sample_rate: int = 12_000,
    window_size: int = 512,
    overlap: int = 480,
    nfft: int = 512,
    target_time_frames: int = 128,
) -> np.ndarray:
    """Compute a fixed-size log-magnitude STFT image for one signal window."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("STFT input must be a finite 1D signal.")
    if (
        sample_rate <= 0
        or values.size < window_size
        or window_size <= 0
        or overlap < 0
        or overlap >= window_size
        or nfft < window_size
        or target_time_frames <= 0
    ):
        raise ValueError("Invalid STFT window, overlap, or FFT size.")
    _, _, spectrum = stft(
        values,
        fs=sample_rate,
        nperseg=window_size,
        noverlap=overlap,
        nfft=nfft,
        boundary=None,
        padded=False,
    )
    spectrum = spectrum[: nfft // 2]
    feature = np.log1p(np.abs(spectrum)).astype(np.float32)
    if feature.shape[1] > target_time_frames:
        raise ValueError(
            f"STFT produced {feature.shape[1]} time frames; "
            f"target allows {target_time_frames}"
        )
    return np.pad(
        feature,
        ((0, 0), (0, target_time_frames - feature.shape[1])),
    )


def fixed_filterbank_components(
    values: np.ndarray,
    sample_rate: int = 12_000,
    bands_hz: tuple[tuple[float, float], ...] = FIXED_FILTERBANK_BANDS_HZ,
    order: int = 4,
) -> np.ndarray:
    """Split a real signal into a fixed number of zero-phase Butterworth bands."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 32 or not np.isfinite(values).all():
        raise ValueError(
            "Filter-bank input must be a finite 1D signal of at least 32 samples."
        )
    if sample_rate <= 0 or order <= 0 or not bands_hz:
        raise ValueError("Sample rate, filter order, and band count must be positive.")

    nyquist = sample_rate / 2
    components = []
    previous_high = 0.0
    for low, high in bands_hz:
        if (
            low < 0
            or high <= low
            or high >= nyquist
            or not np.isclose(low, previous_high)
        ):
            raise ValueError("Filter bands must be contiguous, ordered, and below Nyquist.")
        if low == 0:
            sos = butter(order, high, btype="lowpass", fs=sample_rate, output="sos")
        else:
            sos = butter(
                order,
                (low, high),
                btype="bandpass",
                fs=sample_rate,
                output="sos",
            )
        components.append(sosfiltfilt(sos, values))
        previous_high = high

    if previous_high < nyquist * 0.95:
        raise ValueError("Filter bands must cover at least 95% of Nyquist.")
    return np.stack(components)


def _sort_modes_by_spectral_centroid(
    modes: np.ndarray, sample_rate: int
) -> np.ndarray:
    modes = np.asarray(modes, dtype=np.float64)
    if (
        modes.ndim != 2
        or modes.shape[0] == 0
        or modes.shape[1] == 0
        or not np.isfinite(modes).all()
        or sample_rate <= 0
    ):
        raise ValueError("FMD modes must be a finite 2D array and sample rate positive.")

    power = np.abs(np.fft.rfft(modes, axis=-1)) ** 2
    total_power = power.sum(axis=-1)
    if (
        not np.isfinite(total_power).all()
        or np.any(total_power <= np.finfo(np.float64).eps)
    ):
        raise ValueError("FMD produced a mode with zero or invalid spectral power.")
    frequencies = np.fft.rfftfreq(modes.shape[-1], d=1 / sample_rate)
    centroids = (power * frequencies).sum(axis=-1) / total_power
    if not np.isfinite(centroids).all():
        raise ValueError("FMD produced invalid spectral centroids.")
    return modes[np.argsort(centroids, kind="stable")]


def _fmd_modes(
    windows: np.ndarray, sample_rate: int, mode_num: int
) -> np.ndarray:
    windows = np.asarray(windows, dtype=np.float64)
    if (
        windows.ndim != 2
        or windows.shape[0] == 0
        or windows.shape[1] < FMD_CWT_CONFIG["filter_size"]
        or not np.isfinite(windows).all()
    ):
        raise ValueError("FMD input must be a finite (N, T) array of valid windows.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")
    fmd_cwt_config(mode_num)

    from pysdkit import FMD

    modes = []
    for window in windows:
        decomposer = FMD(
            fs=sample_rate,
            mode_num=mode_num,
            filter_size=FMD_CWT_CONFIG["filter_size"],
            cut_num=FMD_CWT_CONFIG["cut_num"],
            max_iter_num=FMD_CWT_CONFIG["max_iter_num"],
        )
        window_modes = decomposer.fit_transform(window)
        expected_shape = (mode_num, window.size)
        if window_modes.shape != expected_shape or not np.isfinite(window_modes).all():
            raise ValueError(
                f"FMD returned invalid modes: expected {expected_shape}, "
                f"got {window_modes.shape}"
            )
        modes.append(
            _sort_modes_by_spectral_centroid(window_modes, sample_rate).astype(
                np.float32
            )
        )
    return np.stack(modes)


def _cwt_features(
    signals: np.ndarray,
    sample_rate: int,
    batch_size: int,
) -> np.ndarray:
    signals = np.asarray(signals, dtype=np.float32)
    if (
        signals.ndim != 3
        or signals.shape[0] == 0
        or signals.shape[1] == 0
        or signals.shape[2] == 0
        or not np.isfinite(signals).all()
    ):
        raise ValueError("CWT input must be a finite (N, C, T) array.")
    if sample_rate <= 0 or batch_size <= 0:
        raise ValueError("Sample rate and CWT batch size must be positive.")

    from ssqueezepy import cwt

    scales = np.geomspace(
        *FMD_CWT_CONFIG["scale_range"], FMD_CWT_CONFIG["scale_count"]
    )
    feature_batches = []
    for batch_start in range(0, signals.shape[0], batch_size):
        batch_signals = signals[batch_start : batch_start + batch_size]
        coefficients, _ = cwt(
            batch_signals.reshape(-1, batch_signals.shape[-1]),
            wavelet=FMD_CWT_CONFIG["wavelet"],
            scales=scales,
            astensor=False,
            l1_norm=True,
            padtype="reflect",
        )
        expected_shape = (
            batch_signals.shape[0] * signals.shape[1],
            FMD_CWT_CONFIG["scale_count"],
            signals.shape[-1],
        )
        if coefficients.shape != expected_shape or not np.isfinite(coefficients).all():
            raise ValueError(
                f"CWT returned invalid coefficients: expected {expected_shape}, "
                f"got {coefficients.shape}"
            )
        magnitudes = np.log1p(np.abs(coefficients)).reshape(
            batch_signals.shape[0],
            signals.shape[1],
            FMD_CWT_CONFIG["scale_count"],
            signals.shape[-1],
        )
        magnitudes = np.flip(magnitudes, axis=2)
        feature_batches.append(
            resample(
                magnitudes,
                FMD_CWT_CONFIG["time_frames"],
                axis=-1,
            ).astype(np.float32)
        )

    features = np.concatenate(feature_batches, axis=0)
    if not np.isfinite(features).all():
        raise ValueError("CWT features contain non-finite values.")
    return features


def fmd_cwt_features(
    windows: np.ndarray,
    sample_rate: int = 12_000,
    batch_size: int = 4,
    mode_num: int = 2,
) -> np.ndarray:
    """Build fixed-size FMD-CWT features independently for each signal window."""
    mode_array = _fmd_modes(windows, sample_rate, mode_num)
    return _cwt_features(mode_array, sample_rate, batch_size)


def raw_cwt_features(
    windows: np.ndarray,
    sample_rate: int = 12_000,
    batch_size: int = 4,
) -> np.ndarray:
    """Build fixed-size CWT features directly from each raw signal window."""
    windows = np.asarray(windows, dtype=np.float32)
    if (
        windows.ndim != 2
        or windows.shape[0] == 0
        or windows.shape[1] == 0
        or not np.isfinite(windows).all()
    ):
        raise ValueError("Raw CWT input must be a finite (N, T) array.")
    return _cwt_features(windows[:, np.newaxis, :], sample_rate, batch_size)


def fmd_stft_features(
    windows: np.ndarray,
    sample_rate: int = 12_000,
) -> np.ndarray:
    """Build fixed-size STFT features for the ordered FMD modes of each window."""
    mode_array = _fmd_modes(windows, sample_rate, FMD_STFT_CONFIG["mode_num"])
    features = np.stack(
        [
            np.stack(
                [
                    log_magnitude_stft(mode, sample_rate=sample_rate)
                    for mode in window_modes
                ],
                axis=0,
            )
            for window_modes in mode_array
        ],
        axis=0,
    )
    return features.astype(np.float32)


def fit_feature_normalization(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel normalization using training features only."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 4 or features.shape[0] == 0:
        raise ValueError("Training features must have shape (N, C, F, T) and N > 0.")
    if not np.isfinite(features).all():
        raise ValueError("Training features contain non-finite values.")

    mean = features.mean(axis=(0, 2, 3))
    std = features.std(axis=(0, 2, 3))
    std = np.where(std > np.finfo(np.float64).eps, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def _write_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as output_file:
        np.savez_compressed(output_file, **arrays)
    os.replace(temporary_path, path)


def build_split_manifest(
    records: list[CWRURecord], window_size: int, stride: int
) -> dict[str, Any]:
    """Describe each source record's chronological ranges and generated windows."""
    if window_size <= 0 or stride <= 0:
        raise ValueError("Window size and stride must be positive.")

    manifest_records = []
    for record in records:
        ranges = temporal_split_ranges(record.signal.size, window_size)
        split_details = {}
        for split, (range_start, range_stop) in ranges.items():
            starts = list(range(range_start, range_stop - window_size + 1, stride))
            if not starts:
                raise ValueError(f"No {split} windows generated for {record.class_name}.")
            split_details[split] = {
                "range_start": range_start,
                "range_stop_exclusive": range_stop,
                "window_count": len(starts),
                "window_starts": starts,
            }
        manifest_records.append(
            {
                "source": str(record.path),
                "rpm": record.path.parent.name,
                "class_name": record.class_name,
                "label": record.label,
                "signal_length": int(record.signal.size),
                "splits": split_details,
            }
        )

    return {
        "version": 1,
        "split_policy": "chronological per-source split before windowing",
        "split_ratios": {"train": 0.7, "validation": 0.15, "test": 0.15},
        "guard_samples_total": window_size,
        "window_size": window_size,
        "stride": stride,
        "records": manifest_records,
    }


def _record_split_features(
    record: CWRURecord,
    method: str,
    window_size: int,
    stride: int,
    n_imfs: int,
    realizations: int,
    max_iterations: int,
    seed: int,
    fmd_mode_num: int,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[int]], dict[str, int]]:
    ranges = temporal_split_ranges(record.signal.size, window_size)
    features_by_split = {split: [] for split in SPLITS}
    starts_by_split = {split: [] for split in SPLITS}
    imf_counts: dict[str, int] = {}

    for split, (block_start, block_stop) in ranges.items():
        block = record.signal[block_start:block_stop]
        starts = list(range(block_start, block_stop - window_size + 1, stride))
        if not starts:
            raise ValueError(f"No {split} windows generated for {record.class_name}.")

        if method in ("raw-cwt", "fmd-cwt", "fmd-stft"):
            print(
                f"{method} {record.class_name} RPM {record.path.parent.name} "
                f"split={split} windows={len(starts)}",
                flush=True,
            )
            windows = np.stack(
                [record.signal[start : start + window_size] for start in starts]
            )
            if method == "raw-cwt":
                split_features = raw_cwt_features(windows)
            elif method == "fmd-stft":
                split_features = fmd_stft_features(windows)
            else:
                split_features = fmd_cwt_features(windows, mode_num=fmd_mode_num)
            features_by_split[split].extend(split_features)
            starts_by_split[split].extend(starts)
            imf_counts[split] = 0
            continue

        if method == "iceemdan-stft":
            print(
                f"ICEEMDAN {record.class_name} RPM {record.path.parent.name} "
                f"split={split} samples={block.size}",
                flush=True,
            )
            modes, _ = iceemdan(
                block,
                realizations=realizations,
                max_iterations=max_iterations,
                seed=(
                    seed
                    + record.label * 1_000_003
                    + (
                        int(record.path.parent.name) * 1_000_033
                        if record.path.parent.name != DEFAULT_RPM
                        else 0
                    )
                    + SPLIT_IDS[split]
                ),
                max_modes=n_imfs,
            )
            imfs = modes[:-1]
            imf_counts[split] = int(imfs.shape[0])
            fixed_modes = np.zeros((n_imfs, block.size), dtype=np.float64)
            selected = min(n_imfs, imfs.shape[0])
            fixed_modes[:selected] = imfs[:selected]
            mode_signals = fixed_modes
        elif method == "filterbank-stft":
            mode_signals = fixed_filterbank_components(block)
            imf_counts[split] = 0
        else:
            mode_signals = block[np.newaxis, :]
            imf_counts[split] = 0

        for start in starts:
            local_start = start - block_start
            end = local_start + window_size
            sample_features = np.stack(
                [
                    log_magnitude_stft(mode_signal[local_start:end])
                    for mode_signal in mode_signals
                ],
                axis=0,
            )
            features_by_split[split].append(sample_features)
            starts_by_split[split].append(start)

        if not features_by_split[split]:
            raise ValueError(
                f"No {split} windows generated for {record.class_name}."
            )

    return features_by_split, starts_by_split, imf_counts


def preprocess_cwru(
    data_root: str | Path,
    output_root: str | Path,
    method: str = "raw-stft",
    window_size: int = 4096,
    stride: int = 2048,
    n_imfs: int = 5,
    realizations: int = 200,
    max_iterations: int = 500,
    seed: int = 42,
    rpms: tuple[str, ...] | list[str] | None = None,
    fmd_mode_num: int = 2,
) -> dict[str, Any]:
    """Build train/validation/test caches with splitting before preprocessing."""
    if method not in (
        "raw-stft",
        "filterbank-stft",
        "iceemdan-stft",
        "raw-cwt",
        "fmd-stft",
        "fmd-cwt",
    ):
        raise ValueError(
            "Method must be 'raw-stft', 'filterbank-stft', 'iceemdan-stft', "
            "'raw-cwt', 'fmd-stft', or 'fmd-cwt'."
        )
    if window_size <= 0 or stride <= 0:
        raise ValueError("Window size and stride must be positive.")
    if method == "iceemdan-stft" and realizations <= 0:
        raise ValueError("ICEEMDAN realizations must be positive.")
    if method == "iceemdan-stft" and (n_imfs <= 0 or max_iterations <= 0):
        raise ValueError("ICEEMDAN IMF count and iteration limit must be positive.")
    if method == "fmd-cwt":
        fmd_cwt_config(fmd_mode_num)

    rpm_values = tuple(dict.fromkeys(rpms or (DEFAULT_RPM,)))
    invalid_rpms = sorted(set(rpm_values) - set(SUPPORTED_RPMS))
    if not rpm_values or invalid_rpms:
        raise ValueError(
            f"RPMs must be selected from {SUPPORTED_RPMS}; invalid values: {invalid_rpms}"
        )
    records = [
        record
        for rpm in rpm_values
        for record in load_cwru_records(data_root, rpm=rpm)
    ]
    features_by_split: dict[str, list[np.ndarray]] = {split: [] for split in SPLITS}
    labels_by_split: dict[str, list[int]] = {split: [] for split in SPLITS}
    class_names_by_split: dict[str, list[str]] = {split: [] for split in SPLITS}
    sources_by_split: dict[str, list[str]] = {split: [] for split in SPLITS}
    starts_by_split: dict[str, list[int]] = {split: [] for split in SPLITS}
    mode_counts: dict[str, dict[str, dict[str, int]]] = {}
    samples_by_rpm_split: dict[str, dict[str, int]] = {
        rpm: {split: 0 for split in SPLITS} for rpm in rpm_values
    }

    for record in records:
        record_features, record_starts, record_mode_counts = _record_split_features(
            record,
            method,
            window_size,
            stride,
            n_imfs,
            realizations,
            max_iterations,
            seed,
            fmd_mode_num,
        )
        rpm = record.path.parent.name
        mode_counts.setdefault(record.class_name, {})[rpm] = record_mode_counts
        for split in SPLITS:
            features_by_split[split].extend(record_features[split])
            labels_by_split[split].extend([record.label] * len(record_features[split]))
            class_names_by_split[split].extend(
                [record.class_name] * len(record_features[split])
            )
            sources_by_split[split].extend(
                [str(record.path)] * len(record_features[split])
            )
            starts_by_split[split].extend(record_starts[split])
            samples_by_rpm_split[rpm][split] += len(record_features[split])

    arrays_by_split = {
        split: np.stack(features_by_split[split]).astype(np.float32)
        for split in SPLITS
    }
    mean, std = fit_feature_normalization(arrays_by_split["train"])

    rpm_suffix = "-".join(rpm_values)
    method_cache_name = (
        f"fmd-cwt-modes-{fmd_mode_num}"
        if method == "fmd-cwt" and fmd_mode_num != FMD_CWT_CONFIG["mode_num"]
        else method
    )
    cache_name = (
        method_cache_name
        if rpm_values == (DEFAULT_RPM,)
        else f"{method_cache_name}-rpm-{rpm_suffix}"
    )
    output_dir = Path(output_root) / cache_name
    output_dir.mkdir(parents=True, exist_ok=True)
    split_manifest = build_split_manifest(records, window_size, stride)
    manifest_path = output_dir / "split_manifest.json"
    temporary_manifest_path = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary_manifest_path.write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_manifest_path, manifest_path)
    for split in SPLITS:
        _write_npz(
            output_dir / f"{split}.npz",
            features=arrays_by_split[split],
            labels=np.asarray(labels_by_split[split], dtype=np.int64),
            class_names=np.asarray(class_names_by_split[split]),
            sources=np.asarray(sources_by_split[split]),
            starts=np.asarray(starts_by_split[split], dtype=np.int64),
        )
    _write_npz(output_dir / "normalization.npz", mean=mean, std=std)

    metadata: dict[str, Any] = {
        "method": method,
        "rpms": list(rpm_values),
        "output_dir": str(output_dir),
        "sample_rate": 12_000,
        "window_size": window_size,
        "stride": stride,
        "stft": (
            {
                "window_size": 512,
                "overlap": 480,
                "nfft": 512,
                "frequency_bins": 256,
                "nyquist_bin_included": False,
                "time_frames_before_padding": 113,
                "time_frames_after_padding": 128,
            }
            if method not in ("raw-cwt", "fmd-cwt")
            else None
        ),
        "filterbank": (
            {
                "type": "zero-phase Butterworth",
                "order": 4,
                "bands_hz": [list(band) for band in FIXED_FILTERBANK_BANDS_HZ],
                "fixed_channel_count": len(FIXED_FILTERBANK_BANDS_HZ),
            }
            if method == "filterbank-stft"
            else None
        ),
        "fmd_cwt": fmd_cwt_config(fmd_mode_num) if method == "fmd-cwt" else None,
        "raw_cwt": RAW_CWT_CONFIG if method == "raw-cwt" else None,
        "fmd_stft": (
            {
                **FMD_STFT_CONFIG,
                "stft": {
                    "window_size": 512,
                    "overlap": 480,
                    "nfft": 512,
                    "frequency_bins": 256,
                    "time_frames_after_padding": 128,
                },
            }
            if method == "fmd-stft"
            else None
        ),
        "split_ratios": {"train": 0.7, "validation": 0.15, "test": 0.15},
        "guard_samples": window_size,
        "normalization_fit_split": "train",
        "split_manifest": "split_manifest.json",
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "seed": seed,
        "n_imfs": n_imfs if method == "iceemdan-stft" else None,
        "realizations": realizations if method == "iceemdan-stft" else None,
        "max_iterations": max_iterations if method == "iceemdan-stft" else None,
        "imf_counts_by_class_rpm_split": mode_counts,
        "samples_by_rpm_split": samples_by_rpm_split,
        "samples_per_split": {
            split: int(arrays_by_split[split].shape[0]) for split in SPLITS
        },
    }
    metadata_path = output_dir / "metadata.json"
    temporary_metadata_path = metadata_path.with_name(metadata_path.name + ".tmp")
    temporary_metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_metadata_path, metadata_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="Datasets/CWRU")
    parser.add_argument("--output-root", default="Datasets/ProcessedCWRU_py")
    parser.add_argument(
        "--method",
        choices=(
            "raw-stft",
            "filterbank-stft",
            "iceemdan-stft",
            "raw-cwt",
            "fmd-stft",
            "fmd-cwt",
        ),
        default="raw-stft",
    )
    parser.add_argument("--window-size", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=2048)
    parser.add_argument("--n-imfs", type=int, default=5)
    parser.add_argument("--realizations", type=int, default=200)
    parser.add_argument("--max-iterations", type=int, default=500)
    parser.add_argument(
        "--fmd-mode-num",
        type=int,
        default=2,
        help="Number of FMD modes for --method fmd-cwt.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rpms",
        nargs="+",
        choices=SUPPORTED_RPMS,
        default=[DEFAULT_RPM],
        help="RPM records to preprocess. Other RPMs are not added to this cache.",
    )
    args = parser.parse_args()

    metadata = preprocess_cwru(
        args.data_root,
        args.output_root,
        method=args.method,
        window_size=args.window_size,
        stride=args.stride,
        n_imfs=args.n_imfs,
        realizations=args.realizations,
        max_iterations=args.max_iterations,
        seed=args.seed,
        rpms=tuple(args.rpms),
        fmd_mode_num=args.fmd_mode_num,
    )
    print(metadata["output_dir"])
    print(json.dumps(metadata["samples_per_split"], indent=2))


if __name__ == "__main__":
    main()
