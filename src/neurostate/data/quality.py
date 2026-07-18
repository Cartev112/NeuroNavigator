"""Label-independent EEG window quality metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class QualityThresholds:
    flat_peak_to_peak_uv: float = 1.0
    clipped_amplitude_uv: float = 500.0
    max_flat_channel_fraction: float = 0.5
    high_frequency_cutoff_hz: float = 40.0
    min_channels: int = 8


@dataclass(frozen=True)
class WindowQuality:
    nonfinite_fraction: float
    flat_channel_fraction: float
    clipped_fraction: float
    peak_to_peak_uv: NDArray[np.float64]
    rms_uv: NDArray[np.float64]
    line_length_uv: NDArray[np.float64]
    high_frequency_power_fraction: float
    valid_channel_count: int
    quality_score: float
    is_valid: bool
    invalid_reasons: tuple[str, ...]


DEFAULT_QUALITY_THRESHOLDS = QualityThresholds()


def assess_window_quality(
    signal_uv: NDArray[np.floating],
    sampling_rate: float,
    thresholds: QualityThresholds = DEFAULT_QUALITY_THRESHOLDS,
) -> WindowQuality:
    if signal_uv.ndim != 2:
        raise ValueError("quality input must have shape [C,T]")
    channels, samples = signal_uv.shape
    if channels == 0 or samples == 0:
        raise ValueError("quality input cannot be empty")

    signal = np.asarray(signal_uv, dtype=np.float64)
    finite = np.isfinite(signal)
    nonfinite_fraction = float(1.0 - finite.mean())
    safe = np.where(finite, signal, np.nan)
    with np.errstate(invalid="ignore"):
        peak_to_peak = np.nanmax(safe, axis=1) - np.nanmin(safe, axis=1)
        rms = np.sqrt(np.nanmean(safe**2, axis=1))
        line_length = np.nanmean(np.abs(np.diff(safe, axis=1)), axis=1)

    channel_finite = finite.all(axis=1)
    flat = (~np.isfinite(peak_to_peak)) | (peak_to_peak < thresholds.flat_peak_to_peak_uv)
    valid_channels = channel_finite & ~flat
    flat_fraction = float(flat.mean())
    clipped_fraction = float(
        np.mean(np.abs(np.where(finite, signal, 0.0)) >= thresholds.clipped_amplitude_uv)
    )

    centered = np.where(finite, signal, 0.0)
    spectrum = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(samples, d=1.0 / sampling_rate)
    total_power = float(spectrum.sum())
    hf_power = float(spectrum[:, frequencies >= thresholds.high_frequency_cutoff_hz].sum())
    hf_fraction = hf_power / total_power if total_power > 0 else 0.0

    reasons: list[str] = []
    if nonfinite_fraction > 0:
        reasons.append("nonfinite_data")
    if int(valid_channels.sum()) < thresholds.min_channels:
        reasons.append("insufficient_valid_channels")
    if flat_fraction > thresholds.max_flat_channel_fraction:
        reasons.append("over_half_flat_channels")

    # Continuous score for filtering/ranking; hard invalidity is reported
    # separately and never silently deletes a window.
    penalty = (
        min(1.0, nonfinite_fraction * 20.0) * 0.40
        + flat_fraction * 0.25
        + min(1.0, clipped_fraction * 20.0) * 0.20
        + min(1.0, hf_fraction) * 0.15
    )
    score = float(np.clip(1.0 - penalty, 0.0, 1.0))
    return WindowQuality(
        nonfinite_fraction=nonfinite_fraction,
        flat_channel_fraction=flat_fraction,
        clipped_fraction=clipped_fraction,
        peak_to_peak_uv=peak_to_peak,
        rms_uv=rms,
        line_length_uv=line_length,
        high_frequency_power_fraction=hf_fraction,
        valid_channel_count=int(valid_channels.sum()),
        quality_score=score,
        is_valid=not reasons,
        invalid_reasons=tuple(reasons),
    )
