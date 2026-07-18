"""Gap-aware smoothing and diagnostic latent change scores."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d


def contiguous_runs(valid: NDArray[np.bool_]) -> list[tuple[int, int]]:
    padded = np.pad(valid.astype(np.int8), (1, 1))
    changes = np.flatnonzero(np.diff(padded))
    return list(zip(changes[::2], changes[1::2], strict=True))


def smooth_trajectory(
    trajectory: NDArray[np.floating],
    sigma_seconds: float,
    samples_per_second: float = 6.4,
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    values = np.asarray(trajectory, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("trajectory must have shape [patches, features]")
    valid = np.ones(len(values), dtype=bool) if valid_mask is None else valid_mask.astype(bool)
    if len(valid) != len(values):
        raise ValueError("valid_mask length does not match trajectory")
    output = values.copy()
    sigma = sigma_seconds * samples_per_second
    if sigma <= 0:
        return output
    for start, end in contiguous_runs(valid):
        output[start:end] = gaussian_filter1d(
            values[start:end], sigma=sigma, axis=0, mode="nearest"
        )
    output[~valid] = np.nan
    return output


def local_change_score(
    trajectory: NDArray[np.floating], valid_mask: NDArray[np.bool_] | None = None
) -> NDArray[np.float32]:
    values = np.asarray(trajectory, dtype=np.float32)
    score = np.zeros(len(values), dtype=np.float32)
    score[1:] = np.linalg.norm(np.diff(values, axis=0), axis=1)
    valid = np.ones(len(values), dtype=bool) if valid_mask is None else valid_mask.astype(bool)
    score[~valid] = np.nan
    score[1:][~(valid[1:] & valid[:-1])] = np.nan
    return score


def context_change_score(
    trajectory: NDArray[np.floating],
    context_seconds: float = 5.0,
    samples_per_second: float = 6.4,
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    values = np.asarray(trajectory, dtype=np.float64)
    context = max(1, round(context_seconds * samples_per_second))
    valid = np.ones(len(values), dtype=bool) if valid_mask is None else valid_mask.astype(bool)
    score = np.full(len(values), np.nan, dtype=np.float32)
    for run_start, run_end in contiguous_runs(valid):
        if run_end - run_start < context * 2:
            continue
        run = values[run_start:run_end]
        cumulative = np.vstack([np.zeros((1, run.shape[1])), np.cumsum(run, axis=0)])
        for local_index in range(context, len(run) - context + 1):
            left = (cumulative[local_index] - cumulative[local_index - context]) / context
            right = (cumulative[local_index + context] - cumulative[local_index]) / context
            score[run_start + local_index] = np.linalg.norm(left - right)
    return score


def standardized_boundary_confidence(context_score: NDArray[np.floating]) -> NDArray[np.float32]:
    score = np.asarray(context_score, dtype=np.float64)
    finite = np.isfinite(score)
    output = np.zeros(len(score), dtype=np.float32)
    if not finite.any():
        return output
    median = np.median(score[finite])
    mad = np.median(np.abs(score[finite] - median))
    output[finite] = ((score[finite] - median) / (mad + 1e-8)).astype(np.float32)
    return output
