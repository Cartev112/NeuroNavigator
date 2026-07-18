"""Gap-aware, blockwise RBF-PELT segmentation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import ruptures as rpt
import torch
import zarr
from numpy.typing import NDArray
from ruptures.base import BaseCost
from ruptures.costs import CostRbf
from ruptures.exceptions import NotEnoughPoints

from neurostate.data.manifests import read_manifest, write_manifest
from neurostate.pipeline_state import check_or_refuse_reuse, write_completion_marker
from neurostate.reproducibility import configuration_hash
from neurostate.schemas import BoundaryRecord, RecordingRecord
from neurostate.segmentation.change_scores import (
    context_change_score,
    contiguous_runs,
    local_change_score,
    smooth_trajectory,
    standardized_boundary_confidence,
)
from neurostate.segmentation.postprocess import (
    enforce_episode_durations,
    merge_close_boundaries,
)


@dataclass(frozen=True)
class SegmentationConfig:
    cost: Literal["rbf", "l2"] = "rbf"
    signal: Literal["latent_pca", "normalized_latent_derivative"] = "latent_pca"
    sigma_seconds: float = 0.5
    context_seconds: float = 5.0
    min_segment_seconds: float = 2.0
    minimum_boundary_separation_seconds: float = 2.0
    maximum_episode_seconds: float = 300.0
    penalty_multiplier: float = 4.0
    jump: int = 1
    analysis_block_seconds: float = 1800.0
    analysis_overlap_seconds: float = 120.0
    merge_boundary_seconds: float = 2.0
    samples_per_second: float = 6.4
    rbf_device: str = "cpu"


DEFAULT_SEGMENTATION_CONFIG = SegmentationConfig()


@dataclass(frozen=True)
class SegmentationResult:
    boundaries: list[int]
    forced_gap_boundaries: set[int]
    smoothed: NDArray[np.float32]
    local_score: NDArray[np.float32]
    context_score: NDArray[np.float32]
    confidence: NDArray[np.float32]


class SummedAreaRbfCost(CostRbf):  # type: ignore[misc]
    """Exact CostRbf with O(1) segment sums instead of repeated submatrix scans."""

    def __init__(self, gamma: float | None = None, *, device: str = "cpu") -> None:
        super().__init__(gamma=gamma)
        self.gamma: float | None = gamma
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA RBF cost was requested but this PyTorch build cannot access CUDA"
            )

    def fit(self, signal: NDArray[np.floating]) -> SummedAreaRbfCost:
        if self.device.type == "cpu":
            super().fit(signal)
        else:
            self.signal = signal.reshape(-1, 1) if signal.ndim == 1 else signal
            values = torch.as_tensor(self.signal, dtype=torch.float32, device=self.device)
            squared_condensed = torch.pdist(values, p=2).square_()
            if self.gamma is None:
                median = float(torch.median(squared_condensed).item())
                self.gamma = 1.0 if median == 0 else 1.0 / median
            norms = values.square().sum(dim=1)
            squared = norms[:, None] + norms[None, :] - 2 * (values @ values.T)
            squared.clamp_min_(0).mul_(float(self.gamma)).clamp_(1e-2, 1e2).neg_().exp_()
            squared.fill_diagonal_(1.0)
            # The full kernel is exact (not sampled or approximated). Keep the
            # PELT recurrence on CPU, where its scalar branching is efficient.
            self._gram = squared.cpu().numpy().astype(np.float64, copy=False)
            del squared_condensed, squared, values
        gram = self.gram
        self._integral = np.empty_like(gram)
        np.cumsum(gram, axis=0, out=self._integral)
        np.cumsum(self._integral, axis=1, out=self._integral)
        self._diagonal_prefix = np.cumsum(np.diagonal(gram))
        return self

    def error(self, start: int, end: int) -> float:
        if end - start < self.min_size:
            raise NotEnoughPoints
        square_sum = float(self._integral[end - 1, end - 1])
        diagonal_sum = float(self._diagonal_prefix[end - 1])
        if start:
            square_sum -= float(self._integral[start - 1, end - 1])
            square_sum -= float(self._integral[end - 1, start - 1])
            square_sum += float(self._integral[start - 1, start - 1])
            diagonal_sum -= float(self._diagonal_prefix[start - 1])
        return diagonal_sum - square_sum / (end - start)

    def errors(self, starts: NDArray[np.int64], end: int) -> NDArray[np.float64]:
        end_index = end - 1
        square = np.full(len(starts), self._integral[end_index, end_index], dtype=np.float64)
        diagonal = np.full(
            len(starts), self._diagonal_prefix[end_index], dtype=np.float64
        )
        nonzero = starts > 0
        previous = starts[nonzero] - 1
        square[nonzero] -= self._integral[previous, end_index]
        square[nonzero] -= self._integral[end_index, previous]
        square[nonzero] += self._integral[previous, previous]
        diagonal[nonzero] -= self._diagonal_prefix[previous]
        return diagonal - square / (end - starts)


class SummedAreaL2Cost(BaseCost):  # type: ignore[misc]
    """Exact L2 mean-shift cost with vectorized O(1) segment queries."""

    model = "l2"
    min_size = 2

    def fit(self, signal: NDArray[np.floating]) -> SummedAreaL2Cost:
        values = np.asarray(signal, dtype=np.float64)
        self.signal = values.reshape(-1, 1) if values.ndim == 1 else values
        self._prefix = np.vstack(
            [np.zeros((1, self.signal.shape[1])), np.cumsum(self.signal, axis=0)]
        )
        squared_norm = np.sum(self.signal * self.signal, axis=1)
        self._squared_prefix = np.concatenate([[0.0], np.cumsum(squared_norm)])
        return self

    def error(self, start: int, end: int) -> float:
        if end - start < self.min_size:
            raise NotEnoughPoints
        count = end - start
        total = self._prefix[end] - self._prefix[start]
        squared = self._squared_prefix[end] - self._squared_prefix[start]
        return float(squared - float(total @ total) / count)

    def errors(self, starts: NDArray[np.int64], end: int) -> NDArray[np.float64]:
        counts = end - starts
        totals = self._prefix[end] - self._prefix[starts]
        squared = self._squared_prefix[end] - self._squared_prefix[starts]
        return np.asarray(
            squared - np.sum(totals * totals, axis=1) / counts,
            dtype=np.float64,
        )


class EfficientPelt(rpt.Pelt):  # type: ignore[misc]
    """Exact PELT recurrence using numeric backpointers instead of copied dicts."""

    def _seg(self, pen: float) -> dict[tuple[int, int], float]:
        total_cost = np.full(self.n_samples + 1, np.inf, dtype=np.float64)
        previous = np.full(self.n_samples + 1, -1, dtype=np.int64)
        total_cost[0] = 0.0
        admissible: list[int] = []
        endpoints = list(range(self.min_size, self.n_samples, self.jump))
        endpoints.append(self.n_samples)
        for end in endpoints:
            new_start = ((end - self.min_size) // self.jump) * self.jump
            if not admissible or admissible[-1] != new_start:
                admissible.append(new_start)
            starts = np.asarray(
                [start for start in admissible if np.isfinite(total_cost[start])],
                dtype=np.int64,
            )
            segment_cost = self.cost.errors(starts, end)
            candidate_cost = total_cost[starts] + segment_cost + pen
            best_index = int(np.argmin(candidate_cost))
            total_cost[end] = candidate_cost[best_index]
            previous[end] = starts[best_index]
            admissible = starts[candidate_cost <= total_cost[end] + pen].tolist()

        partition: dict[tuple[int, int], float] = {}
        end = self.n_samples
        while end > 0:
            start = int(previous[end])
            if start < 0:
                raise RuntimeError("PELT backpointer reconstruction failed")
            partition[(start, end)] = float(self.cost.error(start, end) + pen)
            end = start
        return partition


def _pelt_block(values: NDArray[np.floating], config: SegmentationConfig) -> list[int]:
    minimum = max(2, round(config.min_segment_seconds * config.samples_per_second))
    if len(values) < minimum * 2:
        return []
    cost_scale = 1.0
    if config.cost == "l2":
        center = np.median(values, axis=0)
        cost_scale = max(
            1e-8,
            float(np.median(np.sum((values - center) ** 2, axis=1))),
        )
    penalty = config.penalty_multiplier * cost_scale * math.log(len(values))
    cost = (
        SummedAreaRbfCost(device=config.rbf_device)
        if config.cost == "rbf"
        else SummedAreaL2Cost()
    )
    predicted = (
        EfficientPelt(custom_cost=cost, min_size=minimum, jump=config.jump)
        .fit(values)
        .predict(pen=penalty)
    )
    return cast(list[int], predicted[:-1])


def _blockwise_pelt(
    values: NDArray[np.floating], context_score: NDArray[np.floating], config: SegmentationConfig
) -> list[int]:
    block = round(config.analysis_block_seconds * config.samples_per_second)
    overlap = round(config.analysis_overlap_seconds * config.samples_per_second)
    if len(values) <= block:
        return _pelt_block(values, config)
    if overlap >= block:
        raise ValueError("analysis overlap must be shorter than the analysis block")
    step = block - overlap
    candidates: list[int] = []
    starts = list(range(0, len(values), step))
    for start in starts:
        end = min(len(values), start + block)
        if end - start < round(config.min_segment_seconds * config.samples_per_second) * 2:
            continue
        local_boundaries = _pelt_block(values[start:end], config)
        central_start = start if start == 0 else start + overlap // 2
        central_end = end if end == len(values) else end - overlap // 2
        candidates.extend(
            start + boundary
            for boundary in local_boundaries
            if central_start <= start + boundary < central_end
        )
        if end == len(values):
            break
    merge_patches = max(1, round(config.merge_boundary_seconds * config.samples_per_second))
    return merge_close_boundaries(candidates, context_score, merge_patches)


def segment_trajectory(
    trajectory: NDArray[np.floating],
    valid_mask: NDArray[np.bool_] | None = None,
    config: SegmentationConfig = DEFAULT_SEGMENTATION_CONFIG,
) -> SegmentationResult:
    values = np.asarray(trajectory, dtype=np.float32)
    valid = np.ones(len(values), dtype=bool) if valid_mask is None else valid_mask.astype(bool)
    if config.signal == "normalized_latent_derivative":
        derivative = np.zeros_like(values)
        derivative[1:] = values[1:] - values[:-1]
        norms = np.linalg.norm(derivative, axis=1, keepdims=True)
        values = np.asarray(
            derivative / np.maximum(norms, 1e-6),
            dtype=np.float32,
        )
        valid[1:] &= valid[:-1]
    smoothed = smooth_trajectory(
        values, config.sigma_seconds, config.samples_per_second, valid
    )
    local = local_change_score(smoothed, valid)
    context = context_change_score(
        smoothed, config.context_seconds, config.samples_per_second, valid
    )
    candidates: list[int] = []
    runs = contiguous_runs(valid)
    forced: set[int] = set()
    for run_index, (start, end) in enumerate(runs):
        run_context = context[start:end]
        candidates.extend(
            start + boundary
            for boundary in _blockwise_pelt(smoothed[start:end], run_context, config)
        )
        if run_index > 0:
            forced.add(start)
        if run_index < len(runs) - 1:
            forced.add(end)
    separation = max(
        1, round(config.minimum_boundary_separation_seconds * config.samples_per_second)
    )
    candidates = merge_close_boundaries(candidates, context, separation)
    # Gap edges are structural constraints, not optional PELT candidates; never
    # merge either edge away even when a short invalid gap is under two seconds.
    candidates = sorted(set(candidates) | forced)
    candidates = enforce_episode_durations(
        candidates,
        np.nan_to_num(smoothed),
        context,
        minimum_duration=max(1, round(config.min_segment_seconds * config.samples_per_second)),
        maximum_duration=max(2, round(config.maximum_episode_seconds * config.samples_per_second)),
        protected_boundaries=forced,
    )
    confidence = standardized_boundary_confidence(context)
    return SegmentationResult(candidates, forced, smoothed, local, context, confidence)


def segment_recording(
    recording: RecordingRecord,
    trajectory_path: Path,
    output_root: Path,
    config: SegmentationConfig = DEFAULT_SEGMENTATION_CONFIG,
) -> Path:
    target = output_root / recording.recording_id
    boundaries_path = target / "boundaries.parquet"
    scores_path = target / "scores.npz"
    group = zarr.open_group(str(trajectory_path), mode="r")
    payload = {"recording_id": recording.recording_id, **asdict(config)}
    input_hashes = {str(trajectory_path.resolve()): configuration_hash(dict(group.attrs))}
    if check_or_refuse_reuse(target, "segment", payload, input_hashes):
        return boundaries_path
    if "latent_pca" not in group:
        raise ValueError(f"trajectory {trajectory_path} has not been PCA transformed")
    trajectory = np.asarray(group["latent_pca"], dtype=np.float32)
    quality = np.asarray(group["quality_scores"])
    valid = np.isfinite(trajectory).all(axis=1) & np.isfinite(quality) & (quality > 0)
    result = segment_trajectory(trajectory, valid, config)
    records = [
        BoundaryRecord(
            boundary_id=f"{recording.recording_id}:{patch}",
            recording_id=recording.recording_id,
            subject_id=recording.subject_id,
            patch_index=patch,
            time_seconds=patch / config.samples_per_second,
            confidence=float(result.confidence[patch]),
            local_change_score=float(np.nan_to_num(result.local_score[patch])),
            context_change_score=float(np.nan_to_num(result.context_score[patch])),
            forced_invalid_gap=patch in result.forced_gap_boundaries,
        )
        for patch in result.boundaries
    ]
    if not records:
        raise RuntimeError("segmentation produced no boundaries after maximum-duration enforcement")
    target.mkdir(parents=True, exist_ok=True)
    write_manifest(records, boundaries_path)
    np.savez_compressed(
        scores_path,
        local_change_score=result.local_score,
        context_change_score=result.context_score,
        confidence=result.confidence,
    )
    write_completion_marker(
        target, "segment", payload, input_hashes, [boundaries_path, scores_path]
    )
    return boundaries_path


def segment_available_trajectories(
    recordings_path: Path,
    trajectory_root: Path,
    output_root: Path,
    config: SegmentationConfig = DEFAULT_SEGMENTATION_CONFIG,
) -> list[Path]:
    recordings = read_manifest(recordings_path, RecordingRecord)
    outputs: list[Path] = []
    for recording in recordings:
        trajectory_path = trajectory_root / recording.recording_id / "trajectory.zarr"
        if trajectory_path.exists():
            outputs.append(segment_recording(recording, trajectory_path, output_root, config))
    if not outputs:
        raise ValueError("no PCA-transformed trajectories are available for segmentation")
    return outputs
