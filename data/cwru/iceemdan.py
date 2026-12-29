"""A NumPy/SciPy ICEEMDAN implementation for real-valued signals."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks


def _extrema(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    maxima, _ = find_peaks(values)
    minima, _ = find_peaks(-values)
    return minima, maxima


def _envelope(values: np.ndarray) -> np.ndarray:
    length = values.size
    padded = np.pad(values, (length, length), mode="reflect")
    padded_extrema, _ = find_peaks(padded)
    left = np.searchsorted(padded_extrema, length, side="right") - 1
    right = np.searchsorted(padded_extrema, 2 * length - 1, side="left")
    knots = padded_extrema[max(left, 0) : min(right + 1, padded_extrema.size)]
    if knots.size < 2:
        raise ValueError("Unable to construct a boundary-extended envelope.")

    envelope = CubicSpline(knots, padded[knots])(np.arange(length, 2 * length))
    return np.asarray(envelope, dtype=np.float64)


def _envelope_pair(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    minima, maxima = _extrema(values)
    if minima.size < 2 or maxima.size < 2:
        raise ValueError("Signal has too few extrema to construct both envelopes.")
    return -_envelope(-values), _envelope(values)


def _zero_crossing_count(values: np.ndarray) -> int:
    nonzero_signs = np.sign(values[values != 0])
    return int(np.count_nonzero(nonzero_signs[1:] != nonzero_signs[:-1]))


def _sift_mode(
    residual: np.ndarray,
    max_iterations: int,
    stop_threshold: float,
    stop_threshold2: float,
    tolerance: float,
) -> tuple[np.ndarray, int] | None:
    mode = residual.copy()
    for iteration in range(max_iterations + 1):
        minima, maxima = _extrema(mode)
        extrema_count = minima.size + maxima.size
        if extrema_count < 3:
            return None

        try:
            lower, upper = _envelope_pair(mode)
        except ValueError:
            return None

        envelope_mean = (upper + lower) / 2
        envelope_amplitude = np.maximum(np.abs(upper - lower) / 2, np.finfo(float).eps)
        stop_measure = np.abs(envelope_mean) / envelope_amplitude
        zero_crossings = _zero_crossing_count(mode)
        should_stop = (
            np.mean(stop_measure > stop_threshold) <= tolerance
            and np.all(stop_measure <= stop_threshold2)
            and abs(zero_crossings - extrema_count) <= 1
        )
        if should_stop or iteration == max_iterations:
            return mode, iteration
        mode -= envelope_mean
    return mode, max_iterations


def emd(
    signal: np.ndarray,
    max_modes: int | None = None,
    max_iterations: int = 2000,
    stop_threshold: float = 0.05,
    stop_threshold2: float = 0.5,
    tolerance: float = 0.05,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Decompose a real signal into IMFs followed by its residual.

    Envelopes use cubic splines over reflected boundary extensions. The
    stopping thresholds follow the default Rilling/Flandrin criterion used by
    the repository's MATLAB EMD implementation.
    """
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size < 4:
        raise ValueError("EMD input must be a 1D signal with at least four samples.")
    if not np.isfinite(values).all():
        raise ValueError("EMD input must contain only finite values.")
    if max_modes is not None and max_modes <= 0:
        raise ValueError("Maximum IMF count must be positive or None.")
    if max_iterations <= 0:
        raise ValueError("Maximum sifting iterations must be positive.")

    residual = values.copy()
    modes: list[np.ndarray] = []
    iteration_counts: list[int] = []
    while max_modes is None or len(modes) < max_modes:
        mode_result = _sift_mode(
            residual,
            max_iterations,
            stop_threshold,
            stop_threshold2,
            tolerance,
        )
        if mode_result is None:
            break
        mode, iterations = mode_result
        modes.append(mode)
        iteration_counts.append(iterations)
        residual -= mode

    modes.append(residual)
    return np.stack(modes), tuple(iteration_counts)


def iceemdan(
    signal: np.ndarray,
    noise_std: float = 0.2,
    realizations: int = 200,
    max_iterations: int = 500,
    snr_flag: int = 1,
    seed: int = 0,
    max_modes: int | None = None,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Compute ICEEMDAN modes and the final residual for a real signal.

    This ports the ensemble/noise-IMF construction from the repository's
    MATLAB implementation. Its Python EMD core uses reflected cubic-spline
    boundaries, so numerical parity with MATLAB's `emd.m` is not guaranteed.
    """
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size < 4:
        raise ValueError("ICEEMDAN input must be a 1D signal with at least four samples.")
    if not np.isfinite(values).all():
        raise ValueError("ICEEMDAN input must contain only finite values.")
    if noise_std <= 0:
        raise ValueError("Noise standard deviation must be positive.")
    if realizations <= 0:
        raise ValueError("Number of noise realizations must be positive.")
    if snr_flag not in (1, 2):
        raise ValueError("SNR flag must be 1 or 2.")
    if max_modes is not None and max_modes <= 0:
        raise ValueError("Maximum IMF count must be positive or None.")

    signal_std = float(np.std(values, ddof=1))
    if not np.isfinite(signal_std) or signal_std <= np.finfo(np.float64).eps:
        raise ValueError("ICEEMDAN requires a non-constant signal.")
    normalized = values / signal_std

    rng = np.random.default_rng(seed)
    noise_decompositions: list[np.ndarray] = []
    iteration_log: list[tuple[int, ...]] = []
    for _ in range(realizations):
        decomposition, iterations = emd(
            rng.standard_normal(values.size),
            max_modes=max_modes,
            max_iterations=2000,
        )
        noise_decompositions.append(decomposition)
        iteration_log.append(iterations)

    first_residual = np.zeros_like(normalized)
    for noise_modes in noise_decompositions:
        first_noise = noise_modes[0]
        noise_scale = float(np.std(first_noise, ddof=1))
        if noise_scale <= np.finfo(np.float64).eps:
            raise ValueError("A generated noise IMF has zero standard deviation.")
        noisy_signal = normalized + noise_std * first_noise / noise_scale
        signal_modes, iterations = emd(
            noisy_signal,
            max_modes=1,
            max_iterations=max_iterations,
        )
        first_residual += (noisy_signal - signal_modes[0]) / realizations
        iteration_log.append(iterations)

    modes = [normalized - first_residual]
    residual = first_residual
    mode_index = 1
    while (max_modes is None or len(modes) < max_modes) and len(
        emd(residual, max_modes=1, max_iterations=max_iterations)[0]
    ) > 1:
        local_means = np.zeros_like(residual)
        for noise_modes in noise_decompositions:
            if noise_modes.shape[0] >= mode_index + 1:
                noise = noise_modes[mode_index]
                if snr_flag == 2:
                    noise_scale = float(np.std(noise, ddof=1))
                    if noise_scale <= np.finfo(np.float64).eps:
                        raise ValueError("A generated noise IMF has zero standard deviation.")
                    noise = noise / noise_scale
                perturbed = residual + np.std(residual, ddof=1) * noise_std * noise
            else:
                perturbed = residual

            perturbed_modes, iterations = emd(
                perturbed,
                max_modes=1,
                max_iterations=max_iterations,
            )
            iteration_log.append(iterations)
            local_means += perturbed_modes[-1] / realizations

        modes.append(residual - local_means)
        residual = local_means
        mode_index += 1

    modes.append(residual)
    return np.stack(modes) * signal_std, tuple(iteration_log)
