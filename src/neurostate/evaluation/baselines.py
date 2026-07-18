"""Handcrafted and raw-signal baselines for matched trajectory experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BANDS_HZ = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 75.0))


def _safe_ratio(
    numerator: NDArray[np.floating], denominator: NDArray[np.floating]
) -> NDArray[np.float64]:
    output = np.asarray(numerator / np.maximum(denominator, 1e-12), dtype=np.float64)
    return output


def handcrafted_features(
    signal_uv: NDArray[np.floating], sampling_rate: float
) -> NDArray[np.float32]:
    """Return all required per-channel time, Hjorth, and spectral features."""
    signal = np.asarray(signal_uv, dtype=np.float64)
    if signal.ndim != 2 or signal.shape[1] < 4:
        raise ValueError("baseline signal must have shape [channels, time>=4]")
    rms = np.sqrt(np.mean(signal**2, axis=1))
    variance = np.var(signal, axis=1)
    difference = np.diff(signal, axis=1)
    line_length = np.mean(np.abs(difference), axis=1)
    zero_crossings = np.mean(signal[:, :-1] * signal[:, 1:] < 0, axis=1)
    derivative_variance = np.var(difference, axis=1)
    second_variance = np.var(np.diff(difference, axis=1), axis=1)
    mobility = np.sqrt(_safe_ratio(derivative_variance, variance))
    derivative_mobility = np.sqrt(_safe_ratio(second_variance, derivative_variance))
    complexity = _safe_ratio(derivative_mobility, mobility)

    frequencies, density = welch(
        signal,
        fs=sampling_rate,
        axis=1,
        nperseg=min(signal.shape[1], round(2 * sampling_rate)),
    )
    valid = (frequencies >= 0.5) & (frequencies <= min(75.0, sampling_rate / 2))
    total_power = np.asarray(
        np.trapezoid(density[:, valid], frequencies[valid], axis=1), dtype=np.float64
    )
    band_powers = np.stack(
        [
            np.trapezoid(
                density[:, (frequencies >= low) & (frequencies < high)],
                frequencies[(frequencies >= low) & (frequencies < high)],
                axis=1,
            )
            for low, high in BANDS_HZ
        ],
        axis=1,
    )
    relative_powers = _safe_ratio(band_powers, total_power[:, None])
    normalized_spectrum = _safe_ratio(density[:, valid], density[:, valid].sum(axis=1)[:, None])
    spectral_entropy = -np.sum(
        normalized_spectrum * np.log(np.maximum(normalized_spectrum, 1e-12)), axis=1
    ) / np.log(normalized_spectrum.shape[1])
    per_channel = np.column_stack(
        [
            rms,
            variance,
            line_length,
            zero_crossings,
            variance,
            mobility,
            complexity,
            band_powers,
            spectral_entropy,
            relative_powers,
        ]
    )
    return per_channel.astype(np.float32).ravel()


def covariance_tangent_features(signal_uv: NDArray[np.floating]) -> NDArray[np.float32]:
    """Log-Euclidean covariance tangent vector with sqrt(2) off-diagonal scaling."""
    signal = np.asarray(signal_uv, dtype=np.float64)
    centered = signal - signal.mean(axis=1, keepdims=True)
    standard = centered / np.maximum(centered.std(axis=1, keepdims=True), 1e-8)
    covariance = np.cov(standard) + np.eye(len(standard)) * 1e-6
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    log_covariance = (eigenvectors * np.log(np.maximum(eigenvalues, 1e-12))) @ eigenvectors.T
    rows, columns = np.triu_indices(len(signal))
    values = log_covariance[rows, columns]
    values[rows != columns] *= np.sqrt(2.0)
    return cast(NDArray[np.float32], values.astype(np.float32))


def baseline_trajectory(
    signal_uv: NDArray[np.floating],
    sampling_rate: float,
    *,
    window_seconds: float = 5.0,
    stride_seconds: float = 1.25,
) -> dict[str, NDArray[np.float32]]:
    """Build aligned handcrafted, covariance, and flattened-signal trajectories."""
    window = round(window_seconds * sampling_rate)
    stride = round(stride_seconds * sampling_rate)
    starts = range(0, signal_uv.shape[1] - window + 1, stride)
    segments = [np.asarray(signal_uv[:, start : start + window]) for start in starts]
    if not segments:
        raise ValueError("recording is shorter than one baseline window")
    return {
        "handcrafted": np.stack(
            [handcrafted_features(segment, sampling_rate) for segment in segments]
        ),
        "covariance_tangent": np.stack(
            [covariance_tangent_features(segment) for segment in segments]
        ),
        "raw_flattened": np.stack([segment.astype(np.float32).ravel() for segment in segments]),
    }


@dataclass
class RawPcaBaseline:
    scaler: StandardScaler
    pca: PCA

    @classmethod
    def fit(
        cls, train_windows: NDArray[np.floating], dimensions: int = 128, seed: int = 42
    ) -> RawPcaBaseline:
        scaler = StandardScaler().fit(train_windows)
        maximum = min(dimensions, train_windows.shape[0] - 1, train_windows.shape[1])
        if maximum < 1:
            raise ValueError("raw PCA requires at least two training windows")
        pca = PCA(n_components=maximum, random_state=seed).fit(
            scaler.transform(train_windows)
        )
        return cls(scaler, pca)

    def transform(self, windows: NDArray[np.floating]) -> NDArray[np.float32]:
        return np.asarray(self.pca.transform(self.scaler.transform(windows)), dtype=np.float32)
