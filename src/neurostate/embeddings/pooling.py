"""Fixed-size and sequence-preserving episode representations."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def mean_pool(sequence: NDArray[np.floating]) -> NDArray[np.float32]:
    if sequence.ndim != 2 or not len(sequence):
        raise ValueError("episode sequence must be nonempty [time, features]")
    return np.asarray(sequence.mean(axis=0), dtype=np.float32)


def statistical_pool(sequence: NDArray[np.floating]) -> NDArray[np.float32]:
    mean = sequence.mean(axis=0)
    standard_deviation = sequence.std(axis=0)
    delta = np.abs(np.diff(sequence, axis=0)).mean(axis=0) if len(sequence) > 1 else np.zeros(
        sequence.shape[1]
    )
    return np.concatenate([mean, standard_deviation, delta]).astype(np.float32)


def temporal_pyramid_pool(sequence: NDArray[np.floating]) -> NDArray[np.float32]:
    if sequence.ndim != 2 or not len(sequence):
        raise ValueError("episode sequence must be nonempty [time, features]")
    pooled = [part.mean(axis=0) for bins in (1, 2, 4) for part in np.array_split(sequence, bins)]
    return np.concatenate(pooled).astype(np.float32)


def resample_sequence(
    sequence: NDArray[np.floating], maximum_points: int = 128
) -> NDArray[np.float32]:
    values = np.asarray(sequence, dtype=np.float32)
    if len(values) <= maximum_points:
        return values.copy()
    original = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, maximum_points)
    output = np.stack(
        [np.interp(target, original, values[:, feature]) for feature in range(values.shape[1])],
        axis=1,
    )
    return output.astype(np.float32)

