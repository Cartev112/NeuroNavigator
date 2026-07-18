"""Deterministic channel-domain robustness interventions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def random_channel_dropout(
    signal: NDArray[np.floating], fraction: float, seed: int
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    if not 0 <= fraction < 1:
        raise ValueError("dropout fraction must be in [0, 1)")
    output = np.asarray(signal, dtype=np.float32).copy()
    rng = np.random.default_rng(seed)
    count = round(len(output) * fraction)
    mask = np.zeros(len(output), dtype=bool)
    if count:
        mask[rng.choice(len(output), count, replace=False)] = True
        output[mask] = 0
    return output, mask


def remove_named_regions(
    signal: NDArray[np.floating], channel_names: list[str], region: str
) -> tuple[NDArray[np.float32], list[str]]:
    prefixes = {
        "temporal": ("T", "FT", "TP"),
        "frontal": ("F", "FP", "AF"),
    }
    if region not in prefixes:
        raise ValueError("region must be temporal or frontal")
    removed = [
        index
        for index, name in enumerate(channel_names)
        if any(part.startswith(prefixes[region]) for part in name.upper().split("-"))
    ]
    output = np.asarray(signal, dtype=np.float32).copy()
    output[removed] = 0
    return output, [channel_names[index] for index in removed]


def additive_gaussian_noise(
    signal: NDArray[np.floating], standard_deviations: float, seed: int
) -> NDArray[np.float32]:
    values = np.asarray(signal, dtype=np.float32)
    noise_scale = values.std(axis=1, keepdims=True) * standard_deviations
    noise = np.random.default_rng(seed).normal(size=values.shape) * noise_scale
    return np.asarray(values + noise, dtype=np.float32)


def permute_channels_consistently(
    signal: NDArray[np.floating],
    locations: NDArray[np.floating],
    seed: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]]:
    if len(signal) != len(locations):
        raise ValueError("signals and locations must have the same channel count")
    order = np.random.default_rng(seed).permutation(len(signal))
    return (
        np.asarray(signal[order], dtype=np.float32),
        np.asarray(locations[order], dtype=np.float32),
        np.asarray(order, dtype=np.int64),
    )


def amplitude_scale(
    signal: NDArray[np.floating], factor: float
) -> NDArray[np.float32]:
    if factor <= 0:
        raise ValueError("amplitude scale must be positive")
    return np.asarray(signal, dtype=np.float32) * factor


def invert_derivation_polarity(
    signal: NDArray[np.floating], channel_index: int
) -> NDArray[np.float32]:
    if not 0 <= channel_index < len(signal):
        raise IndexError("channel index is outside signal")
    output = np.asarray(signal, dtype=np.float32).copy()
    output[channel_index] *= -1
    return output
