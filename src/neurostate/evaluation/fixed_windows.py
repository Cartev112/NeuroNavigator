"""Development-only fixed-window diagnostic for episode-definition failure."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import zarr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

from neurostate.data.manifests import read_manifest
from neurostate.embeddings.pooling import resample_sequence, temporal_pyramid_pool
from neurostate.evaluation.retrieval import ranking_metrics
from neurostate.evaluation.statistics import subject_bootstrap_interval
from neurostate.retrieval.soft_dtw import soft_dtw
from neurostate.schemas import EventRecord, RecordingRecord


@dataclass(frozen=True)
class FixedWindow:
    recording_id: str
    subject_id: str
    start_seconds: float
    end_seconds: float
    ictal_fraction: float
    start_patch: int
    end_patch: int


def fixed_window_bounds(
    sample_count: int, window_samples: int, stride_samples: int
) -> list[tuple[int, int]]:
    """Return full, overlapping windows without manufacturing padded data."""
    if sample_count < 1 or window_samples < 1 or stride_samples < 1:
        raise ValueError("sample and window sizes must be positive")
    if sample_count < window_samples:
        return []
    return [
        (start, start + window_samples)
        for start in range(0, sample_count - window_samples + 1, stride_samples)
    ]


def ictal_overlap_fraction(
    start_seconds: float, end_seconds: float, events: list[EventRecord]
) -> float:
    """Fraction of a candidate interval covered by the union of ictal annotations."""
    duration = end_seconds - start_seconds
    if duration <= 0:
        raise ValueError("interval end must exceed start")
    clipped = sorted(
        (
            max(start_seconds, event.start_seconds),
            min(end_seconds, event.end_seconds),
        )
        for event in events
        if event.event_type == "seizure"
        and min(end_seconds, event.end_seconds) > max(start_seconds, event.start_seconds)
    )
    merged: list[tuple[float, float]] = []
    for start, end in clipped:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return float(sum(end - start for start, end in merged) / duration)


def graded_ndcg_at_k(grades: np.ndarray, *, k: int) -> float:
    """NDCG using continuous ictal-overlap fraction as the relevance gain."""
    values = np.asarray(grades, dtype=np.float64)[:k]
    if not len(values):
        return 0.0
    discounts = np.log2(np.arange(2, len(values) + 2))
    dcg = float(np.sum(values / discounts))
    ideal = np.sort(np.asarray(grades, dtype=np.float64))[::-1][:k]
    idcg = float(np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2))))
    return dcg / idcg if idcg > 0 else 0.0


def _pooled_interval(
    raw: np.ndarray, timestamps: np.ndarray, start_seconds: float, end_seconds: float
) -> np.ndarray:
    start = int(np.searchsorted(timestamps, start_seconds, side="left"))
    end = int(np.searchsorted(timestamps, end_seconds, side="right"))
    if end <= start:
        raise ValueError("interval contains no latent patches")
    return temporal_pyramid_pool(raw[start:end])


def _random_metrics(
    grades: np.ndarray, *, trials: int, seed: int
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    graded: list[float] = []
    binary: list[float] = []
    total_relevant = int(np.sum(grades > 0))
    for _ in range(trials):
        shuffled = grades[rng.permutation(len(grades))]
        graded.append(graded_ndcg_at_k(shuffled, k=20))
        binary.append(ranking_metrics((shuffled > 0).tolist()[:20], total_relevant)["ap_at_20"])
    return {
        "graded_ndcg_at_20": float(np.mean(graded)),
        "binary_any_overlap_ap_at_20": float(np.mean(binary)),
    }


def _evaluate_duration(
    recordings: list[RecordingRecord],
    events: list[EventRecord],
    trajectory_root: Path,
    *,
    duration_seconds: int,
    pca_dimensions: int,
    random_trials: int,
    seed: int,
    query_mode: Literal["annotated_interval", "best_overlap_fixed_window"],
    rerank: bool,
    candidate_count: int,
    alpha: float,
    gamma: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events_by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_recording[event.recording_id].append(event)

    windows: list[FixedWindow] = []
    pooled: list[np.ndarray] = []
    trajectory_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for recording in recordings:
        path = trajectory_root / recording.recording_id / "trajectory.zarr"
        if not path.exists():
            continue
        group = zarr.open_group(str(path), mode="r")
        raw = np.asarray(group["latent_final"], dtype=np.float32)
        reduced = np.asarray(group["latent_pca"][:, :32], dtype=np.float32)
        timestamps = np.asarray(group["patch_timestamps"], dtype=np.float64)
        trajectory_cache[recording.recording_id] = (raw, reduced, timestamps)
        samples_per_second = len(raw) / recording.duration_seconds
        window_samples = max(1, round(duration_seconds * samples_per_second))
        stride_samples = max(1, round(0.5 * duration_seconds * samples_per_second))
        for start, end in fixed_window_bounds(len(raw), window_samples, stride_samples):
            start_seconds = float(timestamps[start])
            end_seconds = float(
                timestamps[end - 1] + np.median(np.diff(timestamps))
                if len(timestamps) > 1
                else recording.duration_seconds
            )
            windows.append(
                FixedWindow(
                    recording.recording_id,
                    recording.subject_id,
                    start_seconds,
                    end_seconds,
                    ictal_overlap_fraction(
                        start_seconds,
                        end_seconds,
                        events_by_recording[recording.recording_id],
                    ),
                    start,
                    end,
                )
            )
            pooled.append(temporal_pyramid_pool(raw[start:end]))
    if not windows:
        raise ValueError("no complete fixed windows were generated")

    matrix = np.stack(pooled)
    train_indices = np.asarray(
        [
            index
            for index, window in enumerate(windows)
            if next(
                recording.split
                for recording in recordings
                if recording.recording_id == window.recording_id
            )
            == "train"
        ]
    )
    dimensions = min(pca_dimensions, len(train_indices) - 1, matrix.shape[1])
    if dimensions < 2:
        raise ValueError("not enough training windows for dimensionality reduction")
    scaler = StandardScaler().fit(matrix[train_indices])
    pca = PCA(
        n_components=dimensions,
        svd_solver="randomized",
        random_state=seed,
    ).fit(scaler.transform(matrix[train_indices]))
    vectors = normalize(pca.transform(scaler.transform(matrix))).astype(np.float32)
    subjects = np.asarray([window.subject_id for window in windows])
    recording_ids = np.asarray([window.recording_id for window in windows])
    grades = np.asarray([window.ictal_fraction for window in windows])

    rows: list[dict[str, Any]] = []
    sequence_cache: dict[int, np.ndarray] = {}
    for event_index, event in enumerate(events):
        if query_mode == "annotated_interval":
            raw, reduced, timestamps = trajectory_cache[event.recording_id]
            query_pooled = _pooled_interval(
                raw, timestamps, event.start_seconds, event.end_seconds
            )[None, :]
            query = normalize(pca.transform(scaler.transform(query_pooled)))[0].astype(
                np.float32
            )
            query_start = event.start_seconds
            query_end = event.end_seconds
            query_ictal_fraction = 1.0
            sequence_start = int(
                np.searchsorted(timestamps, event.start_seconds, side="left")
            )
            sequence_end = int(
                np.searchsorted(timestamps, event.end_seconds, side="right")
            )
            query_sequence = resample_sequence(
                reduced[sequence_start:sequence_end],
                128,
            )
        else:
            candidates = np.flatnonzero(recording_ids == event.recording_id)
            overlaps = np.asarray(
                [
                    max(
                        0.0,
                        min(windows[index].end_seconds, event.end_seconds)
                        - max(windows[index].start_seconds, event.start_seconds),
                    )
                    for index in candidates
                ]
            )
            if not np.any(overlaps > 0):
                raise ValueError(f"no fixed window overlaps query event {event.event_id}")
            query_index = int(candidates[int(np.argmax(overlaps))])
            query = vectors[query_index]
            query_start = windows[query_index].start_seconds
            query_end = windows[query_index].end_seconds
            query_ictal_fraction = float(
                overlaps[int(np.argmax(overlaps))]
                / (query_end - query_start)
            )
            _, reduced, _ = trajectory_cache[event.recording_id]
            query_sequence = resample_sequence(
                reduced[
                    windows[query_index].start_patch : windows[query_index].end_patch
                ],
                128,
            )
        eligible = np.flatnonzero(subjects != event.subject_id)
        eligible_grades = grades[eligible]
        similarities = vectors[eligible] @ query
        order = np.argsort(-similarities, kind="stable")
        ranked_grades = eligible_grades[order]
        total_relevant = int(np.sum(eligible_grades > 0))
        random = _random_metrics(
            eligible_grades,
            trials=random_trials,
            seed=seed + event_index,
        )
        reranked_grades = np.asarray([], dtype=np.float64)
        if rerank:
            stage_one = order[:candidate_count]
            candidate_indices = eligible[stage_one]
            distances: list[float] = []
            for candidate_index in candidate_indices:
                index = int(candidate_index)
                if index not in sequence_cache:
                    window = windows[index]
                    _, candidate_reduced, _ = trajectory_cache[window.recording_id]
                    sequence_cache[index] = resample_sequence(
                        candidate_reduced[window.start_patch : window.end_patch],
                        128,
                    )
                distances.append(
                    soft_dtw(query_sequence, sequence_cache[index], gamma)
                )
            distance_values = np.asarray(distances)
            distance_range = float(distance_values.max() - distance_values.min())
            normalized_distances = (
                (distance_values - distance_values.min()) / distance_range
                if distance_range > 0
                else np.zeros_like(distance_values)
            )
            candidate_similarities = similarities[stage_one]
            combined = (
                alpha * (1.0 - candidate_similarities)
                + (1.0 - alpha) * normalized_distances
            )
            reranked_order = np.argsort(combined, kind="stable")
            reranked_grades = eligible_grades[stage_one][reranked_order]
        row = {
            "event_id": event.event_id,
            "subject_id": event.subject_id,
            "recording_id": event.recording_id,
            "window_seconds": duration_seconds,
            "query_mode": query_mode,
            "query_start_seconds": query_start,
            "query_end_seconds": query_end,
            "query_ictal_fraction": query_ictal_fraction,
            "gallery_count": len(eligible),
            "relevant_window_count": total_relevant,
            "graded_ndcg_at_20": graded_ndcg_at_k(ranked_grades, k=20),
            "binary_any_overlap_ap_at_20": ranking_metrics(
                (ranked_grades > 0).tolist()[:20], total_relevant
            )["ap_at_20"],
            "random_graded_ndcg_at_20": random["graded_ndcg_at_20"],
            "random_binary_any_overlap_ap_at_20": random[
                "binary_any_overlap_ap_at_20"
            ],
        }
        if rerank:
            row.update(
                {
                    "soft_dtw_graded_ndcg_at_20": graded_ndcg_at_k(
                        reranked_grades, k=20
                    ),
                    "soft_dtw_binary_any_overlap_ap_at_20": ranking_metrics(
                        (reranked_grades > 0).tolist()[:20],
                        total_relevant,
                    )["ap_at_20"],
                }
            )
        rows.append(
            row
        )
    return rows, {
        "window_seconds": duration_seconds,
        "window_count": len(windows),
        "train_window_count": len(train_indices),
        "pca_dimensions": dimensions,
        "mean_ictal_fraction_positive_windows": float(
            np.mean(grades[grades > 0]) if np.any(grades > 0) else 0.0
        ),
    }


def evaluate_fixed_multiscale_windows(
    recordings_path: Path,
    events_path: Path,
    trajectory_root: Path,
    output_root: Path,
    *,
    durations_seconds: tuple[int, ...] = (10, 30, 60, 120),
    pca_dimensions: int = 128,
    random_trials: int = 500,
    seed: int = 42,
    query_mode: Literal[
        "annotated_interval", "best_overlap_fixed_window"
    ] = "annotated_interval",
    rerank: bool = False,
    candidate_count: int = 100,
    alpha: float = 0.5,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Evaluate exact seizure queries against cross-subject fixed-window galleries."""
    recordings = read_manifest(recordings_path, RecordingRecord)
    events = [
        event
        for event in read_manifest(events_path, EventRecord)
        if event.event_type == "seizure"
    ]
    all_rows: list[dict[str, Any]] = []
    scales: list[dict[str, Any]] = []
    for duration_seconds in durations_seconds:
        rows, scale = _evaluate_duration(
            recordings,
            events,
            trajectory_root,
            duration_seconds=duration_seconds,
            pca_dimensions=pca_dimensions,
            random_trials=random_trials,
            seed=seed,
            query_mode=query_mode,
            rerank=rerank,
            candidate_count=candidate_count,
            alpha=alpha,
            gamma=gamma,
        )
        all_rows.extend(rows)
        scales.append(scale)

    frame = pd.DataFrame(all_rows)
    summaries: list[dict[str, Any]] = []
    for duration_seconds in durations_seconds:
        subset = frame.loc[frame.window_seconds == duration_seconds]
        by_subject = subset.groupby("subject_id").mean(numeric_only=True)
        differences = (
            by_subject["graded_ndcg_at_20"]
            - by_subject["random_graded_ndcg_at_20"]
        ).to_dict()
        binary_differences = (
            by_subject["binary_any_overlap_ap_at_20"]
            - by_subject["random_binary_any_overlap_ap_at_20"]
        ).to_dict()
        soft_dtw_summary: dict[str, Any] = {}
        if rerank:
            soft_dtw_differences = (
                by_subject["soft_dtw_graded_ndcg_at_20"]
                - by_subject["random_graded_ndcg_at_20"]
            ).to_dict()
            soft_dtw_increment = (
                by_subject["soft_dtw_graded_ndcg_at_20"]
                - by_subject["graded_ndcg_at_20"]
            ).to_dict()
            soft_dtw_summary = {
                "event_macro_soft_dtw_graded_ndcg_at_20": float(
                    subset["soft_dtw_graded_ndcg_at_20"].mean()
                ),
                "event_macro_soft_dtw_binary_any_overlap_ap_at_20": float(
                    subset["soft_dtw_binary_any_overlap_ap_at_20"].mean()
                ),
                "subject_bootstrap_soft_dtw_graded_ndcg_lift": (
                    subject_bootstrap_interval(
                        {
                            str(key): float(value)
                            for key, value in soft_dtw_differences.items()
                        },
                        resamples=20_000,
                        seed=seed,
                    )
                ),
                "subject_bootstrap_soft_dtw_minus_vector_graded_ndcg": (
                    subject_bootstrap_interval(
                        {
                            str(key): float(value)
                            for key, value in soft_dtw_increment.items()
                        },
                        resamples=20_000,
                        seed=seed + 1,
                    )
                ),
                "subjects_with_positive_soft_dtw_increment": int(
                    sum(float(value) > 0 for value in soft_dtw_increment.values())
                ),
            }
        summaries.append(
            {
                "window_seconds": duration_seconds,
                "event_macro_graded_ndcg_at_20": float(
                    subset["graded_ndcg_at_20"].mean()
                ),
                "event_macro_random_graded_ndcg_at_20": float(
                    subset["random_graded_ndcg_at_20"].mean()
                ),
                "event_macro_binary_any_overlap_ap_at_20": float(
                    subset["binary_any_overlap_ap_at_20"].mean()
                ),
                "event_macro_random_binary_any_overlap_ap_at_20": float(
                    subset["random_binary_any_overlap_ap_at_20"].mean()
                ),
                "subject_bootstrap_graded_ndcg_lift": subject_bootstrap_interval(
                    {str(key): float(value) for key, value in differences.items()},
                    resamples=20_000,
                    seed=seed,
                ),
                "subjects_positive": int(
                    sum(float(value) > 0 for value in differences.values())
                ),
                "subject_bootstrap_binary_any_overlap_ap20_lift": (
                    subject_bootstrap_interval(
                        {
                            str(key): float(value)
                            for key, value in binary_differences.items()
                        },
                        resamples=20_000,
                        seed=seed,
                    )
                ),
                **soft_dtw_summary,
            }
        )
    report: dict[str, Any] = {
        "evaluation": "development_fixed_multiscale_windows",
        "development_subject_count": len({event.subject_id for event in events}),
        "event_count": len(events),
        "query_contract": query_mode,
        "gallery_contract": {
            "same_subject_excluded": True,
            "window_stride_fraction": 0.5,
            "duration_filter": None,
            "graded_relevance": "union ictal seconds divided by window duration",
            "primary_metric": "graded_ndcg_at_20",
            "binary_secondary_metric": "any ictal overlap AP_at_20",
            "primary_method": "vector_only",
            "soft_dtw_secondary": rerank,
            "soft_dtw_candidate_count": candidate_count if rerank else None,
            "soft_dtw_alpha": alpha if rerank else None,
            "soft_dtw_gamma": gamma if rerank else None,
        },
        "selection_rule": (
            "diagnostic only; do not select a final method from retrieval AP alone"
        ),
        "scales": scales,
        "summaries": summaries,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_root / "per_event_metrics.csv", index=False)
    (output_root / "fixed_multiscale_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report
