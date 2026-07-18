"""LuMamba-domain EEG preprocessing with aligned window generation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import mne
import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, resample_poly, sosfiltfilt

from neurostate.data.montage import ChannelResolution, normalize_channel_name, resolve_channels
from neurostate.data.quality import QualityThresholds, WindowQuality, assess_window_quality

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreprocessingConfig:
    sampling_rate: int = 256
    low_cut_hz: float = 0.1
    high_cut_hz: float = 75.0
    notch_hz: float = 60.0
    window_samples: int = 1280
    stride_samples: int = 320
    patch_samples: int = 40
    min_channels: int = 8

    def __post_init__(self) -> None:
        if self.window_samples % self.patch_samples:
            raise ValueError("window_samples must be divisible by patch_samples")
        if self.stride_samples % self.patch_samples:
            raise ValueError("stride_samples must be divisible by patch_samples")


@dataclass(frozen=True)
class ProcessedRecording:
    signal_uv: NDArray[np.float32]
    channel_names: tuple[str, ...]
    channel_locations: NDArray[np.float32]
    sampling_rate: float
    resolutions: tuple[ChannelResolution, ...]
    duplicate_channels: tuple[str, ...]


@dataclass(frozen=True)
class PreparedWindow:
    start_sample: int
    end_sample: int
    signal_zscored: NDArray[np.float32]
    quality: WindowQuality


DEFAULT_PREPROCESSING_CONFIG = PreprocessingConfig()


def aligned_window_starts(
    sample_count: int, window_samples: int = 1280, stride_samples: int = 320
) -> list[int]:
    if sample_count < window_samples:
        return []
    return list(range(0, sample_count - window_samples + 1, stride_samples))


def channelwise_zscore(
    signal_uv: NDArray[np.floating], epsilon: float = 1e-6
) -> NDArray[np.float32]:
    signal = np.asarray(signal_uv, dtype=np.float32)
    mean = signal.mean(axis=-1, keepdims=True)
    standard_deviation = signal.std(axis=-1, keepdims=True)
    normalized = ((signal - mean) / np.maximum(standard_deviation, epsilon)).astype(np.float32)
    return cast(NDArray[np.float32], normalized)


def _drop_duplicates(
    signal: NDArray[np.float64], names: list[str]
) -> tuple[NDArray[np.float64], list[str], list[str]]:
    kept_indices: list[int] = []
    duplicates: list[str] = []
    for index, name in enumerate(names):
        duplicate = next(
            (
                kept
                for kept in kept_indices
                if names[kept] == name
                and np.array_equal(signal[kept], signal[index], equal_nan=True)
            ),
            None,
        )
        if duplicate is None:
            kept_indices.append(index)
        else:
            duplicates.append(name)
            LOGGER.warning("dropping exact duplicate EEG channel %s at index %d", name, index)
    return signal[kept_indices], [names[index] for index in kept_indices], duplicates


def preprocess_array(
    signal_volts: NDArray[np.floating],
    channel_names: list[str],
    original_sampling_rate: float,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
) -> ProcessedRecording:
    if signal_volts.ndim != 2 or signal_volts.shape[0] != len(channel_names):
        raise ValueError("signal must have shape [len(channel_names), T]")
    if not np.isfinite(signal_volts).all():
        raise ValueError("raw EEG contains nonfinite values")
    if original_sampling_rate <= 2 * max(config.high_cut_hz, config.notch_hz):
        raise ValueError("original sampling rate is too low for requested filters")

    resolutions = resolve_channels(channel_names)
    retained = [index for index, item in enumerate(resolutions) if item.coordinate is not None]
    if len(retained) < config.min_channels:
        excluded = [item.original_name for item in resolutions if item.coordinate is None]
        raise ValueError(
            f"only {len(retained)} resolvable EEG channels; need {config.min_channels}; "
            f"excluded={excluded}"
        )
    signal = np.asarray(signal_volts, dtype=np.float64)[retained] * 1e6
    names = [resolutions[index].canonical_name for index in retained]
    signal, names, duplicates = _drop_duplicates(signal, names)
    if signal.shape[0] < config.min_channels:
        raise ValueError("fewer than minimum channels remain after exact duplicate removal")

    nyquist = original_sampling_rate / 2.0
    bandpass = butter(
        4,
        [config.low_cut_hz / nyquist, config.high_cut_hz / nyquist],
        btype="bandpass",
        output="sos",
    )
    # Zero-phase IIR notch; Q=30 bandwidth represented as a narrow stop band.
    notch_width = config.notch_hz / 30.0
    notch = butter(
        2,
        [
            (config.notch_hz - notch_width / 2) / nyquist,
            (config.notch_hz + notch_width / 2) / nyquist,
        ],
        btype="bandstop",
        output="sos",
    )
    # Filter one channel at a time. Whole-recording sosfiltfilt creates
    # multiple [channels, samples] float64 work arrays and can exceed memory on
    # long CHB-MIT recordings.
    filtered = np.empty_like(signal)
    for channel_index in range(len(signal)):
        bandpassed = sosfiltfilt(bandpass, signal[channel_index])
        filtered[channel_index] = sosfiltfilt(notch, bandpassed)
    source_rate = round(original_sampling_rate)
    if not np.isclose(source_rate, original_sampling_rate):
        raise ValueError("non-integer source sampling rates are not supported")
    resampled = (
        filtered
        if source_rate == config.sampling_rate
        else resample_poly(filtered, config.sampling_rate, source_rate, axis=-1)
    )
    if not np.isfinite(resampled).all():
        raise ValueError("preprocessing produced nonfinite values")
    name_to_location = {
        resolutions[index].canonical_name: resolutions[index].coordinate for index in retained
    }
    coordinate_rows = [name_to_location[name] for name in names]
    if any(coordinate is None for coordinate in coordinate_rows):
        raise RuntimeError("internal error: retained channel has no coordinate")
    kept_locations = np.stack(coordinate_rows).astype(np.float32)  # type: ignore[arg-type]
    return ProcessedRecording(
        signal_uv=resampled.astype(np.float32),
        channel_names=tuple(names),
        channel_locations=kept_locations,
        sampling_rate=float(config.sampling_rate),
        resolutions=tuple(resolutions),
        duplicate_channels=tuple(duplicates),
    )


def preprocess_edf(
    path: Path,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
    allowed_channels: list[str] | None = None,
) -> ProcessedRecording:
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR", infer_types=True)
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if allowed_channels is not None:
        allowed: set[str] = set()
        for name in allowed_channels:
            try:
                allowed.add(normalize_channel_name(name))
            except ValueError as error:
                LOGGER.warning("excluding invalid manifest channel %r: %s", name, error)
        retained_picks: list[int] = []
        for index in picks:
            try:
                if normalize_channel_name(raw.ch_names[index]) in allowed:
                    retained_picks.append(int(index))
            except ValueError as error:
                LOGGER.warning(
                    "excluding invalid EDF channel %r: %s", raw.ch_names[index], error
                )
        picks = np.asarray(retained_picks)
    if len(picks) < config.min_channels:
        raise ValueError(f"EDF has only {len(picks)} EEG channels")
    return preprocess_array(
        raw.get_data(picks=picks),
        [raw.ch_names[index] for index in picks],
        float(raw.info["sfreq"]),
        config,
    )


def iter_windows(
    recording: ProcessedRecording,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING_CONFIG,
    thresholds: QualityThresholds | None = None,
) -> list[PreparedWindow]:
    quality_thresholds = thresholds or QualityThresholds(min_channels=config.min_channels)
    windows: list[PreparedWindow] = []
    for start in aligned_window_starts(
        recording.signal_uv.shape[-1], config.window_samples, config.stride_samples
    ):
        end = start + config.window_samples
        signal = recording.signal_uv[:, start:end]
        quality = assess_window_quality(signal, recording.sampling_rate, quality_thresholds)
        windows.append(PreparedWindow(start, end, channelwise_zscore(signal), quality))
    return windows
