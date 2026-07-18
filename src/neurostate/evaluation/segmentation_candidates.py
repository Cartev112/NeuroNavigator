"""Predeclared development-only comparison of unsupervised segment definitions."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from neurostate.data.manifests import read_manifest
from neurostate.evaluation.boundaries import evaluate_boundary_manifests
from neurostate.evaluation.statistics import subject_bootstrap_interval
from neurostate.schemas import BoundaryRecord, EventRecord, RecordingRecord
from neurostate.segmentation.pelt import (
    SegmentationConfig,
    segment_available_trajectories,
)

CANDIDATES: dict[str, SegmentationConfig] = {
    "rbf_position_baseline": SegmentationConfig(),
    "rbf_position_conservative": SegmentationConfig(
        cost="rbf",
        signal="latent_pca",
        sigma_seconds=1.0,
        penalty_multiplier=8.0,
        min_segment_seconds=5.0,
        jump=4,
    ),
    "l2_position": SegmentationConfig(
        cost="l2",
        signal="latent_pca",
        sigma_seconds=0.5,
        penalty_multiplier=4.0,
        min_segment_seconds=2.0,
        jump=4,
    ),
    "l2_normalized_derivative": SegmentationConfig(
        cost="l2",
        signal="normalized_latent_derivative",
        sigma_seconds=0.5,
        penalty_multiplier=4.0,
        min_segment_seconds=2.0,
        jump=4,
    ),
}


def _overlap(start: float, end: float, other_start: float, other_end: float) -> float:
    return max(0.0, min(end, other_end) - max(start, other_start))


def boundary_episode_purity(
    recordings: list[RecordingRecord],
    events: list[EventRecord],
    segmentation_root: Path,
) -> dict[str, Any]:
    recordings_by_id = {recording.recording_id: recording for recording in recordings}
    events_by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        if event.event_type == "seizure":
            events_by_recording[event.recording_id].append(event)
    rows: list[dict[str, Any]] = []
    for recording_id, recording_events in events_by_recording.items():
        boundaries = read_manifest(
            segmentation_root / recording_id / "boundaries.parquet",
            BoundaryRecord,
        )
        points = [
            0.0,
            *sorted(boundary.time_seconds for boundary in boundaries),
            recordings_by_id[recording_id].duration_seconds,
        ]
        segments = list(pairwise(points))
        for event in recording_events:
            overlapping = [
                (start, end)
                for start, end in segments
                if _overlap(start, end, event.start_seconds, event.end_seconds) > 0
            ]
            primary = max(
                overlapping,
                key=lambda interval: _overlap(
                    interval[0],
                    interval[1],
                    event.start_seconds,
                    event.end_seconds,
                ),
            )
            overlap = _overlap(
                primary[0],
                primary[1],
                event.start_seconds,
                event.end_seconds,
            )
            rows.append(
                {
                    "event_id": event.event_id,
                    "subject_id": event.subject_id,
                    "purity": overlap / (primary[1] - primary[0]),
                    "overlapping_segment_count": len(overlapping),
                }
            )
    purities = np.asarray([float(row["purity"]) for row in rows])
    return {
        "event_count": len(rows),
        "median_seizure_episode_purity": float(np.median(purities)),
        "mean_seizure_episode_purity": float(np.mean(purities)),
        "fraction_purity_at_least_0_5": float(np.mean(purities >= 0.5)),
        "fraction_split_across_segments": float(
            np.mean([int(row["overlapping_segment_count"]) > 1 for row in rows])
        ),
    }


def evaluate_segmentation_candidates(
    recordings_path: Path,
    events_path: Path,
    trajectory_root: Path,
    baseline_segmentation_root: Path,
    candidate_root: Path,
    report_root: Path,
    *,
    candidate_names: tuple[str, ...] = tuple(CANDIDATES),
) -> dict[str, Any]:
    """Run candidates selected without consulting retrieval outcomes."""
    unknown = set(candidate_names) - set(CANDIDATES)
    if unknown:
        raise ValueError(f"unknown segmentation candidates: {sorted(unknown)}")
    recordings = read_manifest(recordings_path, RecordingRecord)
    events = read_manifest(events_path, EventRecord)
    rows: list[dict[str, Any]] = []
    f1_by_candidate: dict[str, dict[str, float]] = {}
    for name in candidate_names:
        config = CANDIDATES[name]
        segmentation_root = (
            baseline_segmentation_root
            if name == "rbf_position_baseline"
            else candidate_root / name
        )
        if name != "rbf_position_baseline":
            segment_available_trajectories(
                recordings_path,
                trajectory_root,
                segmentation_root,
                config,
            )
        boundary_report = evaluate_boundary_manifests(
            recordings_path,
            events_path,
            segmentation_root,
            report_root / name / "boundaries.json",
        )
        purity = boundary_episode_purity(
            recordings,
            events,
            segmentation_root,
        )
        macro = boundary_report["subject_macro"]
        if not isinstance(macro, dict):
            raise TypeError("boundary report subject_macro must be a mapping")
        per_subject = boundary_report["per_subject"]
        if not isinstance(per_subject, dict):
            raise TypeError("boundary report per_subject must be a mapping")
        f1_by_candidate[name] = {
            str(subject): float(metrics["f1_at_10s"])
            for subject, metrics in per_subject.items()
            if isinstance(metrics, dict)
        }
        rows.append(
            {
                "candidate": name,
                "config": asdict(config),
                "subject_macro_boundary_f1_at_10s": float(macro["f1_at_10s"]),
                "subject_macro_onset_recall_at_10s": float(
                    macro["onset_recall_at_10s"]
                ),
                "subject_macro_offset_recall_at_10s": float(
                    macro["offset_recall_at_10s"]
                ),
                "subject_macro_false_boundaries_per_hour": float(
                    macro["false_boundaries_per_hour"]
                ),
                **purity,
            }
        )
    ordered = sorted(
        rows,
        key=lambda row: (
            -float(row["subject_macro_boundary_f1_at_10s"]),
            -float(row["median_seizure_episode_purity"]),
        ),
    )
    baseline_f1 = f1_by_candidate.get("rbf_position_baseline")
    comparisons: dict[str, Any] = {}
    if baseline_f1 is not None:
        for name, values in f1_by_candidate.items():
            if name == "rbf_position_baseline":
                continue
            differences = {
                subject: values[subject] - baseline_f1[subject]
                for subject in sorted(baseline_f1.keys() & values.keys())
            }
            comparisons[f"{name}_minus_rbf_position_baseline"] = {
                "subject_bootstrap_f1_at_10s_difference": (
                    subject_bootstrap_interval(
                        differences,
                        resamples=20_000,
                        seed=42,
                    )
                ),
                "subjects_positive": sum(value > 0 for value in differences.values()),
                "subjects_total": len(differences),
            }
    report: dict[str, Any] = {
        "evaluation": "development_predeclared_unsupervised_segmentation_candidates",
        "candidate_names": list(candidate_names),
        "selection_rule": (
            "maximize subject-macro boundary F1@10s; break exact ties using "
            "median seizure-episode purity; retrieval metrics are excluded"
        ),
        "retrieval_metrics_used_for_selection": False,
        "ranking": [row["candidate"] for row in ordered],
        "paired_subject_comparisons": comparisons,
        "candidates": rows,
    }
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "segmentation_candidate_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report
