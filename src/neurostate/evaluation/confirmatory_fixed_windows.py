"""Locked confirmatory fixed-window retrieval using development-only fitting."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import zarr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

from neurostate.data.manifests import read_manifest
from neurostate.embeddings.pooling import resample_sequence, temporal_pyramid_pool
from neurostate.evaluation.fixed_windows import (
    FixedWindow,
    _random_metrics,
    fixed_window_bounds,
    graded_ndcg_at_k,
    ictal_overlap_fraction,
)
from neurostate.evaluation.retrieval import ranking_metrics
from neurostate.evaluation.statistics import subject_bootstrap_interval
from neurostate.retrieval.soft_dtw import soft_dtw
from neurostate.schemas import EventRecord, RecordingRecord


def _collect_windows(
    recordings: list[RecordingRecord],
    events: list[EventRecord],
    trajectory_root: Path,
    *,
    duration_seconds: int,
) -> tuple[
    list[FixedWindow],
    np.ndarray,
    dict[str, tuple[np.ndarray, np.ndarray]],
]:
    events_by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_recording[event.recording_id].append(event)
    windows: list[FixedWindow] = []
    pooled: list[np.ndarray] = []
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for recording in recordings:
        group = zarr.open_group(
            str(trajectory_root / recording.recording_id / "trajectory.zarr"),
            mode="r",
        )
        raw = np.asarray(group["latent_final"], dtype=np.float32)
        reduced = np.asarray(group["latent_pca"][:, :32], dtype=np.float32)
        timestamps = np.asarray(group["patch_timestamps"], dtype=np.float64)
        cache[recording.recording_id] = (reduced, timestamps)
        samples_per_second = len(raw) / recording.duration_seconds
        window_samples = max(1, round(duration_seconds * samples_per_second))
        stride_samples = max(1, round(0.5 * duration_seconds * samples_per_second))
        timestamp_step = float(np.median(np.diff(timestamps)))
        for start, end in fixed_window_bounds(len(raw), window_samples, stride_samples):
            start_seconds = float(timestamps[start])
            end_seconds = float(timestamps[end - 1] + timestamp_step)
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
        del raw, reduced, timestamps, group
    return windows, np.stack(pooled), cache


def _evaluate_scale(
    development_recordings: list[RecordingRecord],
    development_trajectory_root: Path,
    confirmatory_recordings: list[RecordingRecord],
    confirmatory_events: list[EventRecord],
    confirmatory_trajectory_root: Path,
    output_root: Path,
    *,
    duration_seconds: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    training_recordings = [
        recording for recording in development_recordings if recording.split == "train"
    ]
    _, training_matrix, _training_cache = _collect_windows(
        training_recordings,
        [],
        development_trajectory_root,
        duration_seconds=duration_seconds,
    )
    scaler = StandardScaler().fit(training_matrix)
    pca = PCA(
        n_components=128,
        svd_solver="randomized",
        random_state=seed,
    ).fit(scaler.transform(training_matrix))
    training_window_count = len(training_matrix)
    del training_matrix, _training_cache
    windows, matrix, cache = _collect_windows(
        confirmatory_recordings,
        confirmatory_events,
        confirmatory_trajectory_root,
        duration_seconds=duration_seconds,
    )
    vectors = normalize(pca.transform(scaler.transform(matrix))).astype(np.float32)
    transform_root = output_root / f"{duration_seconds}s_transform"
    transform_root.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, transform_root / "standard_scaler.joblib")
    joblib.dump(pca, transform_root / "pca.joblib")

    subjects = np.asarray([window.subject_id for window in windows])
    recording_ids = np.asarray([window.recording_id for window in windows])
    grades = np.asarray([window.ictal_fraction for window in windows])
    sequence_cache: dict[int, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for event_index, event in enumerate(confirmatory_events):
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
        query_offset = int(np.argmax(overlaps))
        if overlaps[query_offset] <= 0:
            raise ValueError(f"no fixed window overlaps {event.event_id}")
        query_index = int(candidates[query_offset])
        query_window = windows[query_index]
        query = vectors[query_index]
        query_reduced, _ = cache[event.recording_id]
        query_sequence = resample_sequence(
            query_reduced[query_window.start_patch : query_window.end_patch],
            128,
        )
        eligible = np.flatnonzero(subjects != event.subject_id)
        eligible_grades = grades[eligible]
        similarities = vectors[eligible] @ query
        vector_order = np.argsort(-similarities, kind="stable")
        vector_grades = eligible_grades[vector_order]
        total_relevant = int(np.sum(eligible_grades > 0))

        stage_one = vector_order[:100]
        candidate_indices = eligible[stage_one]
        distances: list[float] = []
        for candidate_index in candidate_indices:
            index = int(candidate_index)
            if index not in sequence_cache:
                window = windows[index]
                reduced, _ = cache[window.recording_id]
                sequence_cache[index] = resample_sequence(
                    reduced[window.start_patch : window.end_patch],
                    128,
                )
            distances.append(soft_dtw(query_sequence, sequence_cache[index], 1.0))
        distance_values = np.asarray(distances)
        distance_range = float(distance_values.max() - distance_values.min())
        normalized_distances = (
            (distance_values - distance_values.min()) / distance_range
            if distance_range > 0
            else np.zeros_like(distance_values)
        )
        combined = (
            0.5 * (1.0 - similarities[stage_one])
            + 0.5 * normalized_distances
        )
        reranked_grades = eligible_grades[stage_one][
            np.argsort(combined, kind="stable")
        ]
        random = _random_metrics(
            eligible_grades,
            trials=500,
            seed=seed + event_index,
        )
        rows.append(
            {
                "event_id": event.event_id,
                "subject_id": event.subject_id,
                "recording_id": event.recording_id,
                "window_seconds": duration_seconds,
                "query_window_id": (
                    f"{query_window.recording_id}:"
                    f"{query_window.start_patch}-{query_window.end_patch}"
                ),
                "query_ictal_fraction": float(
                    overlaps[query_offset]
                    / (query_window.end_seconds - query_window.start_seconds)
                ),
                "gallery_count": len(eligible),
                "relevant_window_count": total_relevant,
                "vector_graded_ndcg_at_20": graded_ndcg_at_k(
                    vector_grades, k=20
                ),
                "vector_any_overlap_ap_at_20": ranking_metrics(
                    (vector_grades > 0).tolist()[:20],
                    total_relevant,
                )["ap_at_20"],
                "soft_dtw_graded_ndcg_at_20": graded_ndcg_at_k(
                    reranked_grades, k=20
                ),
                "soft_dtw_any_overlap_ap_at_20": ranking_metrics(
                    (reranked_grades > 0).tolist()[:20],
                    total_relevant,
                )["ap_at_20"],
                "random_graded_ndcg_at_20": random["graded_ndcg_at_20"],
                "random_any_overlap_ap_at_20": random[
                    "binary_any_overlap_ap_at_20"
                ],
            }
        )
    frame = pd.DataFrame(rows)
    by_subject = frame.groupby("subject_id").mean(numeric_only=True)
    vector_graded_lift = (
        by_subject["vector_graded_ndcg_at_20"]
        - by_subject["random_graded_ndcg_at_20"]
    ).to_dict()
    vector_ap_lift = (
        by_subject["vector_any_overlap_ap_at_20"]
        - by_subject["random_any_overlap_ap_at_20"]
    ).to_dict()
    soft_dtw_increment = (
        by_subject["soft_dtw_graded_ndcg_at_20"]
        - by_subject["vector_graded_ndcg_at_20"]
    ).to_dict()
    summary = {
        "window_seconds": duration_seconds,
        "training_window_count": training_window_count,
        "confirmatory_window_count": len(windows),
        "event_count": len(rows),
        "vector_event_macro_graded_ndcg_at_20": float(
            frame["vector_graded_ndcg_at_20"].mean()
        ),
        "random_event_macro_graded_ndcg_at_20": float(
            frame["random_graded_ndcg_at_20"].mean()
        ),
        "vector_event_macro_any_overlap_ap_at_20": float(
            frame["vector_any_overlap_ap_at_20"].mean()
        ),
        "random_event_macro_any_overlap_ap_at_20": float(
            frame["random_any_overlap_ap_at_20"].mean()
        ),
        "subject_bootstrap_vector_graded_lift": subject_bootstrap_interval(
            {str(key): float(value) for key, value in vector_graded_lift.items()},
            resamples=20_000,
            seed=seed,
        ),
        "subject_bootstrap_vector_ap20_lift": subject_bootstrap_interval(
            {str(key): float(value) for key, value in vector_ap_lift.items()},
            resamples=20_000,
            seed=seed,
        ),
        "subjects_with_positive_vector_graded_lift": sum(
            float(value) > 0 for value in vector_graded_lift.values()
        ),
        "subject_median_vector_graded_lift": float(
            np.median(list(vector_graded_lift.values()))
        ),
        "soft_dtw_event_macro_graded_ndcg_at_20": float(
            frame["soft_dtw_graded_ndcg_at_20"].mean()
        ),
        "subject_bootstrap_soft_dtw_minus_vector": subject_bootstrap_interval(
            {str(key): float(value) for key, value in soft_dtw_increment.items()},
            resamples=20_000,
            seed=seed + 1,
        ),
    }
    return rows, summary


def evaluate_confirmatory_fixed_windows(
    development_recordings_path: Path,
    development_trajectory_root: Path,
    confirmatory_recordings_path: Path,
    confirmatory_events_path: Path,
    confirmatory_trajectory_root: Path,
    output_root: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    development_recordings = read_manifest(
        development_recordings_path,
        RecordingRecord,
    )
    confirmatory_recordings = read_manifest(
        confirmatory_recordings_path,
        RecordingRecord,
    )
    confirmatory_events = [
        event
        for event in read_manifest(confirmatory_events_path, EventRecord)
        if event.event_type == "seizure"
    ]
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for duration in (10, 30):
        rows, summary = _evaluate_scale(
            development_recordings,
            development_trajectory_root,
            confirmatory_recordings,
            confirmatory_events,
            confirmatory_trajectory_root,
            output_root,
            duration_seconds=duration,
            seed=seed,
        )
        all_rows.extend(rows)
        summaries.append(summary)
    primary = next(item for item in summaries if item["window_seconds"] == 10)
    primary_graded = primary["subject_bootstrap_vector_graded_lift"]
    primary_ap = primary["subject_bootstrap_vector_ap20_lift"]
    report: dict[str, Any] = {
        "evaluation": "once_only_locked_confirmatory_fixed_windows",
        "confirmatory_subject_count": 7,
        "event_count": len(confirmatory_events),
        "primary_window_seconds": 10,
        "secondary_window_seconds": 30,
        "fit_scope": "development_train_subjects_only",
        "primary_method": "vector_only",
        "soft_dtw_may_rescue_primary_failure": False,
        "decision_rule": {
            "graded_lift_bootstrap_lower_gt_0": True,
            "positive_subjects_at_least_5_of_7": True,
            "subject_median_graded_lift_gt_0": True,
            "any_overlap_ap20_lift_at_least_0_015": True,
        },
        "summaries": summaries,
        "primary_gate_passed": bool(
            float(primary_graded["lower"]) > 0
            and int(primary["subjects_with_positive_vector_graded_lift"]) >= 5
            and float(primary["subject_median_vector_graded_lift"]) > 0
            and float(primary_ap["estimate"]) >= 0.015
        ),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(output_root / "per_event_metrics.csv", index=False)
    (output_root / "confirmatory_fixed_window_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report
