"""Robust multi-control oracle retrieval evaluation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from neurostate.data.manifests import read_manifest
from neurostate.evaluation.retrieval import ranking_metrics
from neurostate.evaluation.retrieval_gate import (
    OracleInterval,
    OracleRepresentation,
    _encode_interval,
    _matched_random_metrics,
)
from neurostate.evaluation.statistics import subject_bootstrap_interval
from neurostate.retrieval.service import RetrievalService
from neurostate.schemas import EventRecord, RecordingRecord

ControlDomain = Literal[
    "same_recording_distant_interictal",
    "other_seizure_recording_same_subject",
    "clean_background_same_subject",
]
CONTROL_DOMAINS: tuple[ControlDomain, ...] = (
    "same_recording_distant_interictal",
    "other_seizure_recording_same_subject",
    "clean_background_same_subject",
)


def _stable_event_seed(event_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{event_id}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _candidate_controls(
    recording: RecordingRecord,
    duration_seconds: float,
    events: list[EventRecord],
    *,
    guard_seconds: float,
) -> list[tuple[str, float, float]]:
    available = recording.duration_seconds - duration_seconds
    if available <= 0:
        return []
    step = max(1.0, duration_seconds / 4.0)
    starts = np.arange(0.0, available + 1e-9, step)
    candidates: list[tuple[str, float, float]] = []
    for start in starts:
        end = float(start + duration_seconds)
        guarded_overlap = any(
            min(end, event.end_seconds + guard_seconds)
            > max(float(start), event.start_seconds - guard_seconds)
            for event in events
            if event.event_type == "seizure"
        )
        if not guarded_overlap:
            candidates.append((recording.recording_id, float(start), end))
    return candidates


def _sample_distinct_controls(
    candidates: list[tuple[str, float, float]],
    *,
    count: int,
    seed: int,
) -> list[tuple[str, float, float]]:
    if count < 1:
        raise ValueError("control count must be positive")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(candidates))
    selected: list[tuple[str, float, float]] = []
    selected_indices: set[int] = set()
    for index in order:
        candidate = candidates[int(index)]
        if all(
            candidate[0] != existing[0]
            or min(candidate[2], existing[2]) <= max(candidate[1], existing[1])
            for existing in selected
        ):
            selected.append(candidate)
            selected_indices.add(int(index))
            if len(selected) == count:
                return selected
    # Preserve distinct starts and the full seizure-exclusion guard even when a
    # short recording cannot supply the requested number of mutually disjoint
    # equal-duration controls.
    for index in order:
        if int(index) not in selected_indices:
            selected.append(candidates[int(index)])
            selected_indices.add(int(index))
            if len(selected) == count:
                return selected
    raise ValueError(f"only {len(selected)} distinct controls available; required {count}")


def build_oracle_control_intervals(
    recordings: list[RecordingRecord],
    events: list[EventRecord],
    *,
    domain: ControlDomain,
    controls_per_seizure: int = 3,
    guard_seconds: float = 300.0,
    seed: int = 7,
) -> list[OracleInterval]:
    """Build equal-duration controls from one prespecified nuisance domain."""
    seizure_events = sorted(
        (event for event in events if event.event_type == "seizure"),
        key=lambda event: event.event_id,
    )
    recording_by_id = {recording.recording_id: recording for recording in recordings}
    recordings_by_subject: dict[str, list[RecordingRecord]] = defaultdict(list)
    events_by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for recording in recordings:
        recordings_by_subject[recording.subject_id].append(recording)
    for event in seizure_events:
        events_by_recording[event.recording_id].append(event)

    intervals: list[OracleInterval] = [
        OracleInterval(
            interval_id=event.event_id,
            recording_id=event.recording_id,
            subject_id=event.subject_id,
            label="seizure",
            start_seconds=event.start_seconds,
            end_seconds=event.end_seconds,
        )
        for event in seizure_events
    ]
    for event in seizure_events:
        duration = event.end_seconds - event.start_seconds
        subject_recordings = recordings_by_subject[event.subject_id]
        if domain == "same_recording_distant_interictal":
            sources = [recording_by_id[event.recording_id]]
        elif domain == "other_seizure_recording_same_subject":
            sources = [
                recording
                for recording in subject_recordings
                if recording.has_seizure and recording.recording_id != event.recording_id
            ]
        else:
            sources = [recording for recording in subject_recordings if not recording.has_seizure]
        candidates = [
            candidate
            for recording in sorted(sources, key=lambda item: item.recording_id)
            for candidate in _candidate_controls(
                recording,
                duration,
                events_by_recording[recording.recording_id],
                guard_seconds=guard_seconds,
            )
        ]
        selected = _sample_distinct_controls(
            candidates,
            count=controls_per_seizure,
            seed=_stable_event_seed(event.event_id, seed),
        )
        intervals.extend(
            OracleInterval(
                interval_id=f"{event.event_id}:control:{domain}:{index}",
                recording_id=recording_id,
                subject_id=event.subject_id,
                label="non_seizure",
                start_seconds=start,
                end_seconds=end,
            )
            for index, (recording_id, start, end) in enumerate(selected, start=1)
        )
    return intervals


def _vector_query_row(
    query_index: int,
    representations: list[OracleRepresentation],
    *,
    k: int,
    random_iterations: int,
    seed: int,
) -> dict[str, Any]:
    query = representations[query_index]
    eligible = [
        item
        for index, item in enumerate(representations)
        if index != query_index
        and item.interval.subject_id != query.interval.subject_id
        and 0.25
        <= item.interval.duration_seconds / query.interval.duration_seconds
        <= 4.0
    ]
    grades = np.asarray(
        [item.interval.label == "seizure" for item in eligible],
        dtype=bool,
    )
    total_relevant = int(grades.sum())
    if total_relevant == 0:
        return {
            "query_id": query.interval.interval_id,
            "subject_id": query.interval.subject_id,
            "eligible_gallery_count": len(eligible),
            "relevant_gallery_count": 0,
            "status": "excluded_no_relevant_cross_subject_gallery",
        }
    similarities = np.asarray([float(query.vector @ item.vector) for item in eligible])
    order = np.argsort(-similarities, kind="stable")
    ranked = grades[order]
    return {
        "query_id": query.interval.interval_id,
        "subject_id": query.interval.subject_id,
        "eligible_gallery_count": len(eligible),
        "relevant_gallery_count": total_relevant,
        "status": "scored",
        "vector": ranking_metrics(ranked.tolist()[:k], total_relevant),
        "random": _matched_random_metrics(
            grades,
            total_relevant,
            k=k,
            iterations=random_iterations,
            seed=seed + query_index,
        ),
    }


def _summarize_seed(rows: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    subjects = sorted({str(row["subject_id"]) for row in rows})
    subject_metrics: dict[str, dict[str, float]] = {}
    for subject in subjects:
        subset = [row for row in rows if row["subject_id"] == subject]
        subject_metrics[subject] = {
            "vector_ap_at_20": float(
                np.mean([row["vector"]["ap_at_20"] for row in subset])
            ),
            "random_ap_at_20": float(
                np.mean([row["random"]["ap_at_20"] for row in subset])
            ),
        }
    differences = {
        subject: metrics["vector_ap_at_20"] - metrics["random_ap_at_20"]
        for subject, metrics in subject_metrics.items()
    }
    return {
        "seed": seed,
        "query_count": len(rows),
        "event_macro_vector_ap_at_20": float(
            np.mean([row["vector"]["ap_at_20"] for row in rows])
        ),
        "event_macro_random_ap_at_20": float(
            np.mean([row["random"]["ap_at_20"] for row in rows])
        ),
        "subject_macro_vector_ap_at_20": float(
            np.mean([value["vector_ap_at_20"] for value in subject_metrics.values()])
        ),
        "subject_macro_random_ap_at_20": float(
            np.mean([value["random_ap_at_20"] for value in subject_metrics.values()])
        ),
        "subject_bootstrap_vector_lift": subject_bootstrap_interval(
            differences,
            resamples=20_000,
            seed=seed,
        ),
        "subjects_positive": sum(value > 0 for value in differences.values()),
        "subject_median_vector_lift": float(np.median(list(differences.values()))),
        "subject_metrics": subject_metrics,
    }


def evaluate_oracle_control_hierarchy(
    service: RetrievalService,
    recordings_path: Path,
    events_path: Path,
    output_root: Path,
    *,
    controls_per_seizure: int = 3,
    guard_seconds: float = 300.0,
    seeds: tuple[int, ...] = (7, 23, 101, 2026),
    k: int = 20,
    random_iterations: int = 500,
) -> dict[str, Any]:
    """Evaluate each control domain separately under repeated fixed seeds."""
    recordings = read_manifest(recordings_path, RecordingRecord)
    events = read_manifest(events_path, EventRecord)
    domains: dict[str, Any] = {}
    for domain in CONTROL_DOMAINS:
        seed_summaries: list[dict[str, Any]] = []
        for seed in seeds:
            intervals = build_oracle_control_intervals(
                recordings,
                events,
                domain=domain,
                controls_per_seizure=controls_per_seizure,
                guard_seconds=guard_seconds,
                seed=seed,
            )
            representations = [_encode_interval(service, interval) for interval in intervals]
            seizure_indices = [
                index
                for index, representation in enumerate(representations)
                if representation.interval.label == "seizure"
            ]
            query_rows = [
                _vector_query_row(
                    index,
                    representations,
                    k=k,
                    random_iterations=random_iterations,
                    seed=seed,
                )
                for index in seizure_indices
            ]
            rows = [row for row in query_rows if row["status"] == "scored"]
            exclusions = [row for row in query_rows if row["status"] != "scored"]
            if not rows:
                raise ValueError(f"domain {domain} seed {seed} has no scorable queries")
            summary = _summarize_seed(rows, seed=seed)
            summary["rows"] = rows
            summary["candidate_query_count"] = len(query_rows)
            summary["excluded_query_count"] = len(exclusions)
            summary["excluded_queries"] = exclusions
            seed_summaries.append(summary)
        lifts = np.asarray(
            [
                float(item["subject_bootstrap_vector_lift"]["estimate"])
                for item in seed_summaries
            ]
        )
        domains[domain] = {
            "seed_summaries": seed_summaries,
            "control_selection_variance": {
                "mean_subject_macro_lift": float(lifts.mean()),
                "standard_deviation": float(lifts.std()),
                "minimum": float(lifts.min()),
                "maximum": float(lifts.max()),
            },
            "passes_practical_oracle_lift_threshold_all_seeds": bool(
                np.all(lifts >= 0.10)
            ),
            "passes_full_confirmatory_gate_all_seeds": bool(
                all(
                    float(item["subject_bootstrap_vector_lift"]["estimate"]) >= 0.10
                    and float(item["subject_bootstrap_vector_lift"]["lower"]) > 0
                    and int(item["subjects_positive"]) >= 5
                    and float(item["subject_median_vector_lift"]) > 0
                    for item in seed_summaries
                )
            ),
        }
    report: dict[str, Any] = {
        "evaluation": "development_multi_control_oracle_hierarchy",
        "controls_per_seizure": controls_per_seizure,
        "controls_distinct_but_may_overlap_within_seizure": True,
        "seizure_level_weighting": True,
        "guard_seconds_before_and_after_any_seizure": guard_seconds,
        "fixed_seeds": list(seeds),
        "same_subject_excluded_from_gallery": True,
        "duration_ratio": [0.25, 4.0],
        "query_exclusion_policy": (
            "exclude and enumerate queries with no relevant cross-subject seizure "
            "inside the frozen duration-ratio gallery"
        ),
        "primary_method": "vector_only",
        "practical_oracle_ap20_lift_threshold": 0.10,
        "primary_domain": "same_recording_distant_interictal",
        "domains_reported_separately": True,
        "domains": domains,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "oracle_control_hierarchy.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report
