"""Nonzero edge-tapered overlap-add on the absolute model patch grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class StitchedTrajectory:
    latent: NDArray[np.float32]
    overlap_weights: NDArray[np.float32]
    patch_timestamps: NDArray[np.float64]
    quality_scores: NDArray[np.float32]
    local_rms_uv: NDArray[np.float32]
    local_line_length_uv: NDArray[np.float32]


def sqrt_hann_weights(token_count: int = 32, minimum: float = 0.1) -> NDArray[np.float32]:
    if token_count < 2:
        raise ValueError("token_count must be at least two")
    if not 0 < minimum <= 1:
        raise ValueError("minimum must be in (0, 1]")
    weights = np.maximum(np.sqrt(np.hanning(token_count)), minimum)
    return weights.astype(np.float32)


class OverlapAddStitcher:
    def __init__(
        self,
        total_patches: int,
        feature_count: int,
        *,
        patch_samples: int = 40,
        sampling_rate: float = 256.0,
        minimum_weight: float = 0.1,
    ) -> None:
        if total_patches <= 0 or feature_count <= 0:
            raise ValueError("trajectory dimensions must be positive")
        self.patch_samples = patch_samples
        self.sampling_rate = sampling_rate
        self.weights = sqrt_hann_weights(32, minimum_weight)
        self._latent_sum = np.zeros((total_patches, feature_count), dtype=np.float64)
        self._weight_sum = np.zeros(total_patches, dtype=np.float64)
        self._quality_sum = np.zeros(total_patches, dtype=np.float64)
        self._rms_sum = np.zeros(total_patches, dtype=np.float64)
        self._line_length_sum = np.zeros(total_patches, dtype=np.float64)

    def add(
        self,
        window_start_sample: int,
        latent: NDArray[np.floating],
        *,
        quality_score: float = 1.0,
        local_rms_uv: float = 0.0,
        local_line_length_uv: float = 0.0,
    ) -> None:
        if window_start_sample % self.patch_samples:
            raise ValueError("window start is not aligned to the global patch grid")
        if latent.ndim != 2 or latent.shape[0] != len(self.weights):
            raise ValueError(f"latent window must have shape [{len(self.weights)}, D]")
        first = window_start_sample // self.patch_samples
        last = first + latent.shape[0]
        if first < 0 or last > len(self._weight_sum):
            raise IndexError("latent window falls outside the trajectory")
        weight = self.weights.astype(np.float64)
        self._latent_sum[first:last] += np.asarray(latent, dtype=np.float64) * weight[:, None]
        self._weight_sum[first:last] += weight
        self._quality_sum[first:last] += quality_score * weight
        self._rms_sum[first:last] += local_rms_uv * weight
        self._line_length_sum[first:last] += local_line_length_uv * weight

    def finalize(self) -> StitchedTrajectory:
        if np.any(self._weight_sum <= 0):
            missing = np.flatnonzero(self._weight_sum <= 0)
            raise RuntimeError(f"stitching left {len(missing)} patches with zero weight")
        divisor = self._weight_sum[:, None]
        timestamps = (
            np.arange(len(self._weight_sum), dtype=np.float64)
            * self.patch_samples
            / self.sampling_rate
        )
        return StitchedTrajectory(
            latent=(self._latent_sum / divisor).astype(np.float32),
            overlap_weights=self._weight_sum.astype(np.float32),
            patch_timestamps=timestamps,
            quality_scores=(self._quality_sum / self._weight_sum).astype(np.float32),
            local_rms_uv=(self._rms_sum / self._weight_sum).astype(np.float32),
            local_line_length_uv=(self._line_length_sum / self._weight_sum).astype(np.float32),
        )

