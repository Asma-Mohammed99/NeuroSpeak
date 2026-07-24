from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import joblib
import mne
import numpy as np
import pandas as pd
from scipy import signal



# Official event-table mapping in the Thinking Out Loud dataset.
OFFICIAL_EVENT_COMMANDS = {
    0: "Up",
    1: "Down",
    2: "Right",
    3: "Left",
}

CONDITION_NAMES = {
    0: "Pronounced speech",
    1: "Visualized speech",
    2: "Inner speech",
}

REQUIRED_PACKAGE_KEYS = {
    "project",
    "model_type",
    "subject",
    "models",
    "scaler",
    "selected_indices",
    "channel_names",
    "features_per_channel",
    "total_feature_count",
    "commands",
    "preprocessing",
}


def load_package(source: str | Path | io.BytesIO) -> dict[str, Any]:
    package = joblib.load(source)
    validate_package(package)
    return package


def validate_package(package: Any) -> None:
    if not isinstance(package, dict):
        raise TypeError("The deployment model must be a dictionary package.")

    missing = sorted(REQUIRED_PACKAGE_KEYS.difference(package))
    if missing:
        raise ValueError("The model package is missing: " + ", ".join(missing))

    if package.get("model_type") != "personalized_feature_lr_ensemble":
        raise ValueError(
            "This app expects a personalized feature-based Logistic Regression ensemble."
        )

    models = package.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("The model package does not contain an ensemble.")

    for model in models:
        if not hasattr(model, "predict_proba"):
            raise TypeError("Every ensemble member must provide predict_proba().")

    selected = np.asarray(package["selected_indices"])
    if selected.ndim != 1 or len(selected) == 0:
        raise ValueError("selected_indices must be a non-empty one-dimensional array.")

    channels = list(package["channel_names"])
    if len(channels) != 128:
        raise ValueError(
            f"The package expects 128 EEG channels, but contains {len(channels)} names."
        )

    commands = list(package["commands"])
    if len(commands) != 4:
        raise ValueError("The package must contain four command names.")

    if int(package["total_feature_count"]) != (
        len(channels) * int(package["features_per_channel"])
    ):
        raise ValueError("The package feature dimensions are inconsistent.")


def inspect_epoch_file(path: str | Path) -> dict[str, Any]:
    epochs = mne.read_epochs(path, preload=False, verbose="ERROR")
    info = {
        "n_epochs": int(len(epochs)),
        "n_channels": int(len(epochs.ch_names)),
        "sfreq": float(epochs.info["sfreq"]),
        "tmin": float(epochs.times[0]),
        "tmax": float(epochs.times[-1]),
        "channel_names": list(epochs.ch_names),
    }
    del epochs
    return info


def read_true_event_label(
    event_bytes: bytes,
    epoch_index: int,
    expected_epochs: int,
) -> dict[str, Any]:
    try:
        event_object = pd.read_pickle(io.BytesIO(event_bytes))
    except Exception as exc:
        raise ValueError(
            "The matching *_events.dat file could not be read."
        ) from exc

    values = np.asarray(event_object)
    if values.ndim != 2 or values.shape[1] < 4:
        raise ValueError(
            "The events table must contain sample, command, condition, and session."
        )
    if len(values) != expected_epochs:
        raise ValueError(
            f"The events file has {len(values)} rows, but the FIF file has "
            f"{expected_epochs} epochs."
        )

    command_id = int(values[epoch_index, 1])
    condition_id = int(values[epoch_index, 2])
    session_id = int(values[epoch_index, 3])

    if command_id not in OFFICIAL_EVENT_COMMANDS:
        raise ValueError(f"Unexpected event command ID: {command_id}")

    return {
        "official_command_id": command_id,
        "command_name": OFFICIAL_EVENT_COMMANDS[command_id],
        "condition_id": condition_id,
        "condition_name": CONDITION_NAMES.get(
            condition_id, f"Unknown condition ({condition_id})"
        ),
        "session": session_id,
    }


def center_crop_or_pad(data: np.ndarray, target_samples: int) -> np.ndarray:
    current = data.shape[-1]
    if current > target_samples:
        start = (current - target_samples) // 2
        return data[..., start : start + target_samples]
    if current < target_samples:
        left = (target_samples - current) // 2
        right = target_samples - current - left
        return np.pad(data, ((0, 0), (left, right)), mode="edge")
    return data


def _array_notch_filter(
    data: np.ndarray,
    sfreq: float,
    frequency: float,
) -> np.ndarray:
    if frequency <= 0 or sfreq <= 2.0 * frequency:
        return data

    # Match the notebook's FIR zero-phase notch whenever MNE supports it.
    try:
        return mne.filter.notch_filter(
            data,
            Fs=sfreq,
            freqs=[frequency],
            method="fir",
            phase="zero",
            copy=True,
            verbose="ERROR",
        )
    except TypeError:
        try:
            return mne.filter.notch_filter(
                data,
                sfreq=sfreq,
                freqs=[frequency],
                method="fir",
                phase="zero",
                copy=True,
                verbose="ERROR",
            )
        except Exception:
            pass
    except Exception:
        pass

    # Compatibility fallback for unusual MNE builds.
    b, a = signal.iirnotch(w0=frequency, Q=30.0, fs=sfreq)
    return signal.filtfilt(b, a, data, axis=-1)


def preprocess_single_epoch(
    fif_path: str | Path,
    epoch_index: int,
    package: dict[str, Any],
) -> tuple[np.ndarray, list[str], list[str]]:
    """Return notebook-matched EEG with shape channels × samples."""
    validate_package(package)
    config = package["preprocessing"]
    expected_channels = [str(name) for name in package["channel_names"]]
    notes: list[str] = []

    epochs = mne.read_epochs(fif_path, preload=False, verbose="ERROR")
    if epoch_index < 0 or epoch_index >= len(epochs):
        raise IndexError(
            f"Epoch {epoch_index} is outside 0–{len(epochs) - 1}."
        )

    trial = epochs[[epoch_index]].copy()
    trial.load_data()
    trial.pick("eeg")

    missing = [name for name in expected_channels if name not in trial.ch_names]
    if missing:
        raise ValueError(
            "The EEG recording is missing model channels: "
            + ", ".join(missing[:12])
        )
    trial.pick(expected_channels)

    if bool(config.get("common_average_reference", True)):
        trial.set_eeg_reference(
            ref_channels="average",
            projection=False,
            verbose="ERROR",
        )

    source_sfreq = float(trial.info["sfreq"])
    data = trial.get_data(copy=True)[0].astype(np.float64, copy=False)

    notch = float(config["notch_frequency_hz"])
    data = _array_notch_filter(data, source_sfreq, notch)

    high = min(
        float(config["high_frequency_hz"]),
        0.45 * source_sfreq,
    )
    low = float(config["low_frequency_hz"])
    if high <= low:
        raise ValueError(
            f"Sampling rate {source_sfreq:g} Hz is too low for the configured band."
        )

    try:
        data = mne.filter.filter_data(
            data,
            sfreq=source_sfreq,
            l_freq=low,
            h_freq=high,
            method="fir",
            phase="zero",
            fir_design="firwin",
            copy=True,
            verbose="ERROR",
        )
    except Exception:
        # Stable zero-phase Butterworth fallback.
        sos = signal.butter(
            4,
            [low, high],
            btype="bandpass",
            fs=source_sfreq,
            output="sos",
        )
        data = signal.sosfiltfilt(sos, data, axis=-1)
        notes.append(
            "The local MNE FIR filter was unavailable; a zero-phase "
            "Butterworth compatibility filter was used."
        )

    tmin = float(config["action_tmin_seconds"])
    tmax = float(config["action_tmax_seconds"])
    source_times = np.asarray(trial.times)

    mask = (source_times >= tmin) & (source_times < tmax)
    if not np.any(mask):
        duration = data.shape[-1] / source_sfreq
        expected_duration = tmax - tmin
        if abs(duration - expected_duration) <= 0.1:
            notes.append(
                "The epoch appears pre-cropped and was treated as the action interval."
            )
        else:
            raise ValueError(
                f"The EEG epoch does not contain the required {tmin}–{tmax} s "
                f"window. Available range: {source_times[0]:.3f}–"
                f"{source_times[-1]:.3f} s."
            )
    else:
        data = data[:, mask]

    target_sfreq = float(config["target_sampling_rate_hz"])
    if not np.isclose(source_sfreq, target_sfreq):
        new_samples = int(round(data.shape[-1] * target_sfreq / source_sfreq))
        data = signal.resample(data, new_samples, axis=-1)

    target_samples = int(round((tmax - tmin) * target_sfreq))
    data = center_crop_or_pad(data, target_samples)

    if not np.isfinite(data).all():
        raise ValueError("The preprocessed trial contains NaN or infinite values.")

    del trial, epochs
    return data.astype(np.float32, copy=False), expected_channels, notes


# ---------------------------------------------------------------------------
# VMD cleaning: matched to the latest notebook
# ---------------------------------------------------------------------------

def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median)) + 1e-12
    return (values - median) / mad


def vmd_decompose(
    signal_1d: np.ndarray,
    alpha: float = 2000.0,
    tau: float = 0.0,
    K: int = 6,
    DC: bool = False,
    init: int = 1,
    tol: float = 1e-6,
    max_iter: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(signal_1d, dtype=np.float64).ravel()
    original_length = len(f)
    if original_length < 32:
        raise ValueError("Signal is too short for VMD.")
    if original_length % 2:
        f = f[:-1]

    half = len(f) // 2
    mirrored = np.concatenate([f[:half][::-1], f, f[-half:][::-1]])
    total_length = len(mirrored)
    freqs = np.arange(total_length, dtype=np.float64) / total_length - 0.5
    f_hat = np.fft.fftshift(np.fft.fft(mirrored))
    f_hat_plus = f_hat.copy()
    f_hat_plus[: total_length // 2] = 0

    alpha_vector = np.full(K, float(alpha), dtype=np.float64)
    u_hat = np.zeros((total_length, K), dtype=np.complex128)
    previous = np.zeros_like(u_hat)
    lambda_hat = np.zeros(total_length, dtype=np.complex128)
    omega = np.zeros(K, dtype=np.float64)

    if init == 1:
        omega = 0.5 / K * np.arange(K)
    elif init == 2:
        rng = np.random.default_rng(42)
        omega = np.sort(
            np.exp(
                np.log(1.0 / total_length)
                + (
                    np.log(0.5) - np.log(1.0 / total_length)
                )
                * rng.random(K)
            )
        )
    if DC:
        omega[0] = 0.0

    eps = np.finfo(float).eps
    for _ in range(int(max_iter)):
        previous[:] = u_hat
        total = u_hat.sum(axis=1)

        for mode_index in range(K):
            residual = (
                f_hat_plus
                - (total - u_hat[:, mode_index])
                - lambda_hat / 2.0
            )
            new_mode = residual / (
                1.0
                + alpha_vector[mode_index]
                * np.square(freqs - omega[mode_index])
            )
            total += new_mode - u_hat[:, mode_index]
            u_hat[:, mode_index] = new_mode

            if not (DC and mode_index == 0):
                positive = slice(total_length // 2, total_length)
                power = np.abs(u_hat[positive, mode_index]) ** 2
                omega[mode_index] = (
                    np.sum(freqs[positive] * power)
                    / (np.sum(power) + eps)
                )

        lambda_hat = lambda_hat + tau * (
            u_hat.sum(axis=1) - f_hat_plus
        )
        difference = (
            np.sum(np.abs(u_hat - previous) ** 2) / total_length
        )
        if difference < tol:
            break

    full_hat = np.zeros_like(u_hat)
    full_hat[total_length // 2 :, :] = u_hat[total_length // 2 :, :]
    positive_part = u_hat[total_length // 2 + 1 :, :]
    full_hat[1 : total_length // 2, :] = np.conj(
        positive_part[::-1, :]
    )
    full_hat[0, :] = np.conj(full_hat[-1, :])

    modes = np.real(
        np.fft.ifft(
            np.fft.ifftshift(full_hat, axes=0),
            axis=0,
        )
    ).T
    modes = modes[:, total_length // 4 : 3 * total_length // 4]

    if original_length % 2:
        modes = np.pad(modes, ((0, 0), (0, 1)), mode="edge")

    return modes[:, :original_length], omega


def artifact_channel_scores(
    trial: np.ndarray,
    sfreq: float,
    low_ratio_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = np.abs(np.mean(trial, axis=-1))
    standard_deviations = np.std(trial, axis=-1)
    peak_to_peak = np.ptp(trial, axis=-1)

    frequencies, psd = signal.welch(
        trial,
        fs=sfreq,
        nperseg=min(256, trial.shape[-1]),
        axis=-1,
    )
    low_mask = (frequencies >= 0.5) & (frequencies < 2.0)
    neural_mask = (frequencies >= 2.0) & (frequencies <= 40.0)

    low_power = np.trapezoid(
        psd[:, low_mask],
        frequencies[low_mask],
        axis=-1,
    )
    neural_power = (
        np.trapezoid(
            psd[:, neural_mask],
            frequencies[neural_mask],
            axis=-1,
        )
        + 1e-18
    )
    low_ratio = low_power / (low_power + neural_power)

    score = np.maximum.reduce(
        [
            np.abs(robust_z(means)),
            np.abs(robust_z(standard_deviations)),
            np.abs(robust_z(peak_to_peak)),
            6.0 * np.maximum(low_ratio - low_ratio_threshold, 0.0),
        ]
    )
    return score, low_ratio


def clean_trial_flagged_vmd(
    trial: np.ndarray,
    sfreq: float,
    package: dict[str, Any],
) -> tuple[np.ndarray, list[int]]:
    config = package["preprocessing"]
    if not bool(config.get("use_vmd", False)):
        return trial.astype(np.float32, copy=False), []

    low_ratio_threshold = float(config["low_frequency_ratio_threshold"])
    artifact_threshold = float(config["artifact_z_threshold"])

    cleaned = np.array(trial, dtype=np.float64, copy=True)
    scores, low_ratio = artifact_channel_scores(
        cleaned,
        sfreq,
        low_ratio_threshold,
    )
    flagged = (
        (scores > artifact_threshold)
        | (low_ratio > low_ratio_threshold)
    )
    candidates = np.where(flagged)[0]

    if len(candidates) == 0:
        return cleaned.astype(np.float32), []

    maximum_channels = int(config["vmd_max_channels_per_trial"])
    candidates = candidates[
        np.argsort(scores[candidates])[::-1]
    ][:maximum_channels]

    cleaned_channels: list[int] = []

    for channel_index in candidates:
        try:
            modes, omega = vmd_decompose(
                cleaned[channel_index],
                alpha=float(config["vmd_alpha"]),
                K=int(config["vmd_modes"]),
                tol=float(config["vmd_tolerance"]),
                max_iter=int(config["vmd_max_iterations"]),
            )
            lowest_mode = int(np.argmin(np.abs(omega)))
            cleaned[channel_index] = (
                cleaned[channel_index] - modes[lowest_mode]
            )
        except Exception:
            sos = signal.butter(
                4,
                1.5,
                btype="lowpass",
                fs=sfreq,
                output="sos",
            )
            drift = signal.sosfiltfilt(
                sos,
                cleaned[channel_index],
            )
            cleaned[channel_index] = (
                cleaned[channel_index] - drift
            )

        cleaned_channels.append(int(channel_index))

    return cleaned.astype(np.float32), cleaned_channels


# ---------------------------------------------------------------------------
# Exact 191-feature structure from the latest notebook
# ---------------------------------------------------------------------------

N_TIME_FEATURES = 50
N_FREQUENCY_FEATURES = 24
N_TIME_FREQUENCY_FEATURES = 117
FEATURES_PER_CHANNEL = 191


def moment_skew_kurt(
    values: np.ndarray,
    axis: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=axis, keepdims=True)
    centered = values - mean
    std = np.sqrt(
        np.mean(centered ** 2, axis=axis) + 1e-18
    )
    skew = (
        np.mean(centered ** 3, axis=axis)
        / (std ** 3 + 1e-18)
    )
    kurtosis = (
        np.mean(centered ** 4, axis=axis)
        / (std ** 4 + 1e-18)
        - 3.0
    )
    return skew, kurtosis


def entropy_from_energy(
    values: np.ndarray,
    axis: int = -1,
) -> np.ndarray:
    energy = np.square(values)
    probabilities = energy / (
        np.sum(energy, axis=axis, keepdims=True) + 1e-18
    )
    return -np.sum(
        probabilities * np.log(probabilities + 1e-18),
        axis=axis,
    )


def time_domain_features(
    values: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    diff1 = np.diff(values, axis=-1)
    diff2 = np.diff(diff1, axis=-1)

    mean = np.mean(values, axis=-1)
    std = np.std(values, axis=-1)
    variance = np.var(values, axis=-1)
    minimum = np.min(values, axis=-1)
    maximum = np.max(values, axis=-1)
    median = np.median(values, axis=-1)
    peak_to_peak = np.ptp(values, axis=-1)
    rms = np.sqrt(np.mean(values ** 2, axis=-1))
    mean_absolute = np.mean(np.abs(values), axis=-1)
    max_absolute = np.max(np.abs(values), axis=-1)

    q05, q25, q75, q95 = np.quantile(
        values,
        [0.05, 0.25, 0.75, 0.95],
        axis=-1,
    )
    iqr = q75 - q25
    skew, kurtosis = moment_skew_kurt(values)
    energy = np.mean(values ** 2, axis=-1)
    line_length = np.mean(np.abs(diff1), axis=-1)
    zero_cross = np.mean(
        (values[:, 1:] * values[:, :-1]) < 0,
        axis=-1,
    )
    slope_sign = np.mean(
        (diff1[:, 1:] * diff1[:, :-1]) < 0,
        axis=-1,
    )
    activity = variance
    mobility = np.sqrt(
        (np.var(diff1, axis=-1) + 1e-18)
        / (activity + 1e-18)
    )
    complexity = (
        np.sqrt(
            (np.var(diff2, axis=-1) + 1e-18)
            / (np.var(diff1, axis=-1) + 1e-18)
        )
        / (mobility + 1e-18)
    )
    absolute_integral = np.mean(np.abs(values), axis=-1)
    square_integral = np.mean(values ** 2, axis=-1)
    log_detector = np.exp(
        np.mean(np.log(np.abs(values) + 1e-12), axis=-1)
    )
    root_amplitude = np.square(
        np.mean(
            np.sqrt(np.abs(values) + 1e-18),
            axis=-1,
        )
    )
    average_amplitude_change = np.mean(
        np.abs(diff1),
        axis=-1,
    )
    difference_absolute_std = np.std(
        np.abs(diff1),
        axis=-1,
    )
    threshold = std[:, None]
    willison_05 = np.mean(
        np.abs(diff1) > 0.5 * threshold,
        axis=-1,
    )
    willison_10 = np.mean(
        np.abs(diff1) > threshold,
        axis=-1,
    )
    peaks = np.mean(
        (values[:, 1:-1] > values[:, :-2])
        & (values[:, 1:-1] > values[:, 2:]),
        axis=-1,
    )

    envelope = np.abs(signal.hilbert(values, axis=-1))
    envelope_diff = np.diff(envelope, axis=-1)
    envelope_mean = np.mean(envelope, axis=-1)
    envelope_std = np.std(envelope, axis=-1)
    envelope_variance = np.var(envelope, axis=-1)
    envelope_minimum = np.min(envelope, axis=-1)
    envelope_maximum = np.max(envelope, axis=-1)
    envelope_median = np.median(envelope, axis=-1)
    envelope_peak_to_peak = np.ptp(envelope, axis=-1)
    envelope_rms = np.sqrt(
        np.mean(envelope ** 2, axis=-1)
    )
    envelope_mean_absolute = np.mean(
        np.abs(envelope),
        axis=-1,
    )
    envelope_q25, envelope_q75 = np.quantile(
        envelope,
        [0.25, 0.75],
        axis=-1,
    )
    envelope_iqr = envelope_q75 - envelope_q25
    envelope_skew, envelope_kurtosis = moment_skew_kurt(
        envelope
    )
    envelope_energy = np.mean(
        envelope ** 2,
        axis=-1,
    )
    envelope_line_length = np.mean(
        np.abs(envelope_diff),
        axis=-1,
    )

    names = [
        "mean", "std", "variance", "minimum", "maximum", "median",
        "peak_to_peak", "rms", "mean_absolute", "max_absolute",
        "q05", "q25", "q75", "q95", "iqr", "skewness",
        "kurtosis", "energy", "line_length", "zero_crossing_rate",
        "slope_sign_change_rate", "hjorth_activity",
        "hjorth_mobility", "hjorth_complexity", "absolute_integral",
        "simple_square_integral", "log_detector", "root_amplitude",
        "average_amplitude_change", "difference_absolute_std",
        "willison_0_5std", "willison_1_0std", "peak_rate",
        "envelope_mean", "envelope_std", "envelope_variance",
        "envelope_minimum", "envelope_maximum", "envelope_median",
        "envelope_peak_to_peak", "envelope_rms",
        "envelope_mean_absolute", "envelope_q25", "envelope_q75",
        "envelope_iqr", "envelope_skewness", "envelope_kurtosis",
        "envelope_energy", "envelope_line_length", "signal_entropy",
    ]

    feature_values = [
        mean, std, variance, minimum, maximum, median, peak_to_peak,
        rms, mean_absolute, max_absolute, q05, q25, q75, q95, iqr,
        skew, kurtosis, energy, line_length, zero_cross, slope_sign,
        activity, mobility, complexity, absolute_integral,
        square_integral, log_detector, root_amplitude,
        average_amplitude_change, difference_absolute_std,
        willison_05, willison_10, peaks, envelope_mean, envelope_std,
        envelope_variance, envelope_minimum, envelope_maximum,
        envelope_median, envelope_peak_to_peak, envelope_rms,
        envelope_mean_absolute, envelope_q25, envelope_q75,
        envelope_iqr, envelope_skew, envelope_kurtosis,
        envelope_energy, envelope_line_length,
        entropy_from_energy(values),
    ]

    output = np.stack(feature_values, axis=1)
    if (
        output.shape[1] != N_TIME_FEATURES
        or len(names) != N_TIME_FEATURES
    ):
        raise RuntimeError("Unexpected time-feature count.")
    return output, names


def frequency_domain_features(
    values: np.ndarray,
    sfreq: float,
    low_frequency: float,
    high_frequency: float,
) -> tuple[np.ndarray, list[str]]:
    frequencies, psd = signal.welch(
        values,
        fs=sfreq,
        nperseg=min(256, values.shape[-1]),
        noverlap=128,
        axis=-1,
    )
    psd = np.maximum(psd, 1e-20)

    total_mask = (
        (frequencies >= low_frequency)
        & (frequencies <= high_frequency)
    )
    total_power = (
            np.trapezoid(
            psd[:, total_mask],
            frequencies[total_mask],
            axis=-1,
        )
        + 1e-20
    )

    bands = [
        ("delta", 0.5, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("low_beta", 13.0, 20.0),
        ("high_beta", 20.0, 30.0),
        ("gamma_30_45", 30.0, 45.0),
        ("gamma_45_70", 45.0, 70.0),
        ("gamma_70_100", 70.0, 100.0),
    ]

    feature_values: list[np.ndarray] = []
    names: list[str] = []

    absolute_powers: list[np.ndarray] = []
    for band_name, lower, upper in bands:
        mask = (
            (frequencies >= lower)
            & (frequencies < upper)
        )
        if mask.sum() > 1:
            power = np.trapezoid(
                psd[:, mask],
                frequencies[mask],
                axis=-1,
            )
        else:
            power = np.zeros(len(values))
        absolute_powers.append(power)
        feature_values.append(power)
        names.append(f"absolute_power_{band_name}")

    for (band_name, _, _), power in zip(
        bands,
        absolute_powers,
    ):
        feature_values.append(power / total_power)
        names.append(f"relative_power_{band_name}")

    selected_psd = psd[:, total_mask]
    selected_frequencies = frequencies[total_mask]
    normalized = selected_psd / (
        np.sum(selected_psd, axis=-1, keepdims=True) + 1e-20
    )

    centroid = np.sum(
        normalized * selected_frequencies[None, :],
        axis=-1,
    )
    spread = np.sqrt(
        np.sum(
            normalized
            * (
                selected_frequencies[None, :]
                - centroid[:, None]
            )
            ** 2,
            axis=-1,
        )
        + 1e-20
    )
    spectral_skewness = np.sum(
        normalized
        * (
            (
                selected_frequencies[None, :]
                - centroid[:, None]
            )
            / (spread[:, None] + 1e-20)
        )
        ** 3,
        axis=-1,
    )
    spectral_kurtosis = (
        np.sum(
            normalized
            * (
                (
                    selected_frequencies[None, :]
                    - centroid[:, None]
                )
                / (spread[:, None] + 1e-20)
            )
            ** 4,
            axis=-1,
        )
        - 3.0
    )
    spectral_entropy = (
        -np.sum(
            normalized * np.log(normalized + 1e-20),
            axis=-1,
        )
        / np.log(normalized.shape[-1])
    )
    cumulative = np.cumsum(normalized, axis=-1)
    rolloff = selected_frequencies[
        np.argmax(cumulative >= 0.85, axis=-1)
    ]
    dominant = selected_frequencies[
        np.argmax(selected_psd, axis=-1)
    ]
    flatness = (
        np.exp(np.mean(np.log(selected_psd), axis=-1))
        / (np.mean(selected_psd, axis=-1) + 1e-20)
    )

    feature_values.extend(
        [
            dominant,
            centroid,
            spread,
            spectral_skewness,
            spectral_kurtosis,
            spectral_entropy,
            rolloff,
            flatness,
        ]
    )
    names.extend(
        [
            "dominant_frequency",
            "spectral_centroid",
            "spectral_spread",
            "spectral_skewness",
            "spectral_kurtosis",
            "spectral_entropy",
            "spectral_rolloff_85",
            "spectral_flatness",
        ]
    )

    output = np.stack(feature_values, axis=1)
    if (
        output.shape[1] != N_FREQUENCY_FEATURES
        or len(names) != N_FREQUENCY_FEATURES
    ):
        raise RuntimeError("Unexpected frequency-feature count.")
    return output, names


def representation_features(
    representation: np.ndarray,
) -> np.ndarray:
    difference = np.diff(representation, axis=-1)
    energy = np.mean(representation ** 2, axis=-1)
    mean_absolute = np.mean(
        np.abs(representation),
        axis=-1,
    )
    waveform_length = np.mean(
        np.abs(difference),
        axis=-1,
    )
    rms = np.sqrt(
        np.mean(representation ** 2, axis=-1)
    )
    std = np.std(representation, axis=-1)
    fractal_length = np.mean(
        np.sqrt(1.0 + difference ** 2),
        axis=-1,
    )
    entropy = entropy_from_energy(representation)
    skewness, kurtosis = moment_skew_kurt(representation)

    return np.stack(
        [
            energy,
            mean_absolute,
            waveform_length,
            rms,
            std,
            fractal_length,
            entropy,
            skewness,
            kurtosis,
        ],
        axis=1,
    )


DB4_LO = (
    np.asarray(
        [
            -0.010597401785069032,
            0.032883011666982945,
            0.030841381835560764,
            -0.18703481171888114,
            -0.02798376941698385,
            0.6308807679298587,
            0.7148465705529154,
            0.2303778133088965,
        ],
        dtype=np.float64,
    )
    / np.sqrt(2.0)
)

DB4_HI = (
    np.asarray(
        [
            -0.2303778133088965,
            0.7148465705529154,
            -0.6308807679298587,
            -0.02798376941698385,
            0.18703481171888114,
            0.030841381835560764,
            -0.032883011666982945,
            -0.010597401785069032,
        ],
        dtype=np.float64,
    )
    / np.sqrt(2.0)
)


def periodic_dilated_filter(
    values: np.ndarray,
    coefficients: np.ndarray,
    dilation: int,
) -> np.ndarray:
    output = np.zeros_like(values, dtype=np.float64)
    for tap, coefficient in enumerate(coefficients):
        output += coefficient * np.roll(
            values,
            shift=tap * dilation,
            axis=-1,
        )
    return output


def stationary_db4_representations(
    values: np.ndarray,
    levels: int = 6,
) -> list[tuple[np.ndarray, np.ndarray]]:
    current = np.asarray(values, dtype=np.float64)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []

    for level in range(1, levels + 1):
        dilation = 2 ** (level - 1)
        approximation = periodic_dilated_filter(
            current,
            DB4_LO,
            dilation,
        )
        detail = periodic_dilated_filter(
            current,
            DB4_HI,
            dilation,
        )
        pairs.append((approximation, detail))
        current = approximation

    return pairs


def time_frequency_features(
    values: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    stationary_wavelets = stationary_db4_representations(
        values,
        levels=6,
    )
    representations = [values]
    labels = ["raw"]

    for level, (approximation, detail) in enumerate(
        stationary_wavelets,
        start=1,
    ):
        representations.extend([approximation, detail])
        labels.extend(
            [
                f"swt_L{level}_approx",
                f"swt_L{level}_detail",
            ]
        )

    blocks: list[np.ndarray] = []
    names: list[str] = []
    statistic_names = [
        "power",
        "mean_absolute",
        "waveform_length",
        "rms",
        "std",
        "fractal_length",
        "entropy",
        "skewness",
        "kurtosis",
    ]

    for label, representation in zip(
        labels,
        representations,
    ):
        blocks.append(
            representation_features(representation)
        )
        names.extend(
            [
                f"{label}_{statistic}"
                for statistic in statistic_names
            ]
        )

    output = np.concatenate(blocks, axis=1)
    if (
        output.shape[1] != N_TIME_FREQUENCY_FEATURES
        or len(names) != N_TIME_FREQUENCY_FEATURES
    ):
        raise RuntimeError(
            "Unexpected time-frequency-feature count."
        )
    return output, names


def extract_trial_features(
    trial: np.ndarray,
    sfreq: float,
    low_frequency: float,
    high_frequency: float,
) -> tuple[np.ndarray, list[str]]:
    time_features, time_names = time_domain_features(trial)
    frequency_features, frequency_names = frequency_domain_features(
        trial,
        sfreq,
        low_frequency,
        high_frequency,
    )
    time_frequency, time_frequency_names = time_frequency_features(
        trial
    )

    matrix = np.concatenate(
        [
            time_features,
            frequency_features,
            time_frequency,
        ],
        axis=1,
    )

    expected_shape = (
        trial.shape[0],
        FEATURES_PER_CHANNEL,
    )
    if matrix.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected feature matrix: {matrix.shape}; "
            f"expected {expected_shape}."
        )

    matrix = np.nan_to_num(
        matrix,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)

    return (
        matrix.reshape(-1),
        time_names + frequency_names + time_frequency_names,
    )


def predict_personalized_ensemble(
    processed_trial: np.ndarray,
    package: dict[str, Any],
) -> dict[str, Any]:
    validate_package(package)
    config = package["preprocessing"]
    target_sfreq = float(config["target_sampling_rate_hz"])

    cleaned, cleaned_channel_indices = clean_trial_flagged_vmd(
        processed_trial,
        target_sfreq,
        package,
    )

    features, base_feature_names = extract_trial_features(
        cleaned,
        target_sfreq,
        float(config["low_frequency_hz"]),
        float(config["high_frequency_hz"]),
    )

    expected_total = int(package["total_feature_count"])
    if len(features) != expected_total:
        raise RuntimeError(
            f"Feature extractor returned {len(features)} values; "
            f"the model expects {expected_total}."
        )

    selected_indices = np.asarray(
        package["selected_indices"],
        dtype=np.int64,
    )
    selected_features = features[selected_indices][None, :]
    scaled = package["scaler"].transform(selected_features)

    commands = [str(name) for name in package["commands"]]
    aligned_probabilities: list[np.ndarray] = []

    for model in package["models"]:
        probabilities = np.asarray(
            model.predict_proba(scaled),
            dtype=np.float64,
        )[0]
        classes = np.asarray(model.classes_, dtype=np.int64)

        aligned = np.zeros(len(commands), dtype=np.float64)
        for class_id, probability in zip(classes, probabilities):
            if 0 <= int(class_id) < len(commands):
                aligned[int(class_id)] = float(probability)
        aligned_probabilities.append(aligned)

    ensemble_probability = np.mean(
        np.stack(aligned_probabilities, axis=0),
        axis=0,
    )
    prediction_id = int(np.argmax(ensemble_probability))

    feature_names = [
        f"{channel}__{feature}"
        for channel in package["channel_names"]
        for feature in base_feature_names
    ]

    selected_names = [
        feature_names[index]
        for index in selected_indices
    ]

    return {
        "prediction_id": prediction_id,
        "prediction_name": commands[prediction_id],
        "probabilities": ensemble_probability,
        "commands": commands,
        "cleaned_trial": cleaned,
        "cleaned_channel_indices": cleaned_channel_indices,
        "selected_feature_names": selected_names,
        "all_feature_count": int(len(features)),
        "selected_feature_count": int(len(selected_indices)),
    }


def expected_events_filename(fif_filename: str) -> str:
    return re.sub(
        r"_eeg-epo\.fif$",
        "_events.dat",
        fif_filename,
        flags=re.IGNORECASE,
    )
