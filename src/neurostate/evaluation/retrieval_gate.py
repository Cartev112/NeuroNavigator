"""Matched retrieval gate separating representation and segmentation effects."""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import zarr
from sklearn.preprocessing import normalize

from neurostate.data.manifests import read_manifest
from neurostate.embeddings.pooling import resample_sequence, temporal_pyramid_pool
from neurostate.evaluation.retrieval import episode_labels, ranking_metrics
from neurostate.evaluation.statistics import subject_bootstrap_interval
from neurostate.retrieval.service import RetrievalService
from neurostate.retrieval.soft_dtw import soft_dtw
from neurostate.schemas import EventRecord, RecordingRecord


@dataclass(frozen=True)
class OracleInterval:
    interval_id: str
    recording_id: str
    subject_id: str
    label: Literal["seizure", "non_seizure"]
    start_seconds: float
    end_seconds: float

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class OracleRepresentation:
    interval: OracleInterval
    vector: np.ndarray
    sequence: np.ndarray


def build_matched_oracle_intervals(
    recordings: list[RecordingRecord], events: list[EventRecord]
) -> list[OracleInterval]:
    """Pair every seizure with an equal-duration clean-background control."""
    background_by_subject: dict[str, RecordingRecord] = {}
    for recording in recordings:
        if not recording.has_seizure:
            background_by_subject.setdefault(recording.subject_id, recording)
    seizure_events = [event for event in events if event.event_type == "seizure"]
    by_subject: dict[str, list[EventRecord]] = defaultdict(list)
    for event in seizure_events:
        by_subject[event.subject_id].append(event)
    intervals: list[OracleInterval] = []
    for subject_id, subject_events in sorted(by_subject.items()):
        background = background_by_subject.get(subject_id)
        if background is None:
            raise ValueError(f"subject {subject_id} has no clean background recording")
        ordered = sorted(subject_events, key=lambda item: item.event_id)
        for index, event in enumerate(ordered):
            duration = event.end_seconds - event.start_seconds
            available = background.duration_seconds - duration
            if available <= 0:
                raise ValueError(f"background recording {background.recording_id} is too short")
            # Evenly spaced deterministic controls avoid cherry-picking and
            # preserve exact seizure-duration matching within every subject.
            control_start = available * (index + 0.5) / len(ordered)
            intervals.extend(
                [
                    OracleInterval(
                        interval_id=event.event_id,
                        recording_id=event.recording_id,
                        subject_id=event.subject_id,
                        label="seizure",
                        start_seconds=event.start_seconds,
                        end_seconds=event.end_seconds,
                    ),
                    OracleInterval(
                        interval_id=f"{event.event_id}:matched-background",
                        recording_id=background.recording_id,
                        subject_id=event.subject_id,
                        label="non_seizure",
                        start_seconds=control_start,
                        end_seconds=control_start + duration,
                    ),
                ]
            )
    return intervals


def _encode_interval(
    service: RetrievalService, interval: OracleInterval
) -> OracleRepresentation:
    if service.trajectory_root is None:
        raise ValueError("trajectory_root is required for oracle interval encoding")
    path = service.trajectory_root / interval.recording_id / "trajectory.zarr"
    group = zarr.open_group(str(path), mode="r")
    timestamps = np.asarray(group["patch_timestamps"])
    start = int(np.searchsorted(timestamps, interval.start_seconds, side="left"))
    end = int(np.searchsorted(timestamps, interval.end_seconds, side="right"))
    if end <= start:
        raise ValueError(f"oracle interval contains no patches: {interval.interval_id}")
    raw = np.asarray(group["latent_final"][start:end], dtype=np.float32)
    reduced = np.asarray(group["latent_pca"][start:end, :32], dtype=np.float32)
    if not np.isfinite(raw).all() or not np.isfinite(reduced).all():
        raise ValueError(f"oracle interval contains nonfinite values: {interval.interval_id}")
    pyramid = temporal_pyramid_pool(raw)[None, :]
    vector = normalize(service.pca.transform(service.scaler.transform(pyramid)))[0].astype(
        np.float32
    )
    return OracleRepresentation(interval, vector, resample_sequence(reduced, 128))


def _matched_random_metrics(
    relevance: np.ndarray,
    total_relevant: int,
    *,
    k: int,
    iterations: int,
    seed: int,
) -> dict[str, float]:
    if not len(relevance) or total_relevant <= 0:
        raise ValueError("random baseline requires a nonempty gallery with relevant items")
    rng = np.random.default_rng(seed)
    rows = [
        ranking_metrics(rng.permutation(relevance).tolist()[:k], total_relevant)
        for _ in range(iterations)
    ]
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _oracle_query_row(
    query_index: int,
    representations: list[OracleRepresentation],
    *,
    k: int,
    candidate_count: int,
    alpha: float,
    gamma: float,
    random_iterations: int,
    seed: int,
) -> dict[str, Any]:
    query = representations[query_index]
    eligible = [
        index
        for index, item in enumerate(representations)
        if index != query_index
        and item.interval.subject_id != query.interval.subject_id
        and 0.25
        <= item.interval.duration_seconds / query.interval.duration_seconds
        <= 4.0
    ]
    relevance = np.asarray(
        [representations[index].interval.label == query.interval.label for index in eligible],
        dtype=bool,
    )
    total_relevant = int(relevance.sum())
    if total_relevant == 0:
        raise ValueError(
            f"no relevant cross-subject oracle gallery for {query.interval.interval_id}"
        )
    similarities = np.asarray(
        [float(query.vector @ representations[index].vector) for index in eligible]
    )
    stage_one = np.argsort(-similarities, kind="stable")[:candidate_count]
    candidate_indices = [eligible[index] for index in stage_one]
    candidate_similarities = similarities[stage_one]
    distances = np.asarray(
        [
            soft_dtw(query.sequence, representations[index].sequence, gamma)
            for index in candidate_indices
        ]
    )
    distance_range = float(distances.max() - distances.min())
    normalized_distances = (
        (distances - distances.min()) / distance_range
        if distance_range > 0
        else np.zeros_like(distances)
    )
    combined = alpha * (1.0 - candidate_similarities) + (1.0 - alpha) * normalized_distances
    reranked_order = np.argsort(combined, kind="stable")
    vector_relevance = [
        representations[index].interval.label == query.interval.label
        for index in candidate_indices[:k]
    ]
    reranked_relevance = [
        representations[candidate_indices[index]].interval.label == query.interval.label
        for index in reranked_order[:k]
    ]
    return {
        "query_id": query.interval.interval_id,
        "subject_id": query.interval.subject_id,
        "duration_seconds": query.interval.duration_seconds,
        "eligible_gallery_count": len(eligible),
        "relevant_gallery_count": total_relevant,
        "vector": ranking_metrics(vector_relevance, total_relevant),
        "reranked": ranking_metrics(reranked_relevance, total_relevant),
        "random": _matched_random_metrics(
            relevance,
            total_relevant,
            k=k,
            iterations=random_iterations,
            seed=seed + query_index,
        ),
    }


def _discovered_query_row(
    event: EventRecord,
    service: RetrievalService,
    labels: dict[str, str],
    *,
    k: int,
    candidate_count: int,
    random_iterations: int,
    seed: int,
) -> dict[str, Any]:
    duration = event.end_seconds - event.start_seconds
    eligible = [
        item
        for item in service.episodes
        if item.subject_id != event.subject_id
        and 0.25 <= item.duration_seconds / duration <= 4.0
    ]
    relevance = np.asarray([labels[item.episode_id] == "seizure" for item in eligible])
    total_relevant = int(relevance.sum())
    if total_relevant == 0:
        raise ValueError(f"no relevant discovered gallery for {event.event_id}")
    vector = service.query_range(
        event.recording_id,
        event.start_seconds,
        event.end_seconds,
        k=k,
        candidate_count=candidate_count,
        rerank=False,
    )
    reranked = service.query_range(
        event.recording_id,
        event.start_seconds,
        event.end_seconds,
        k=k,
        candidate_count=candidate_count,
        rerank=True,
    )
    return {
        "query_id": event.event_id,
        "subject_id": event.subject_id,
        "duration_seconds": duration,
        "eligible_gallery_count": len(eligible),
        "relevant_gallery_count": total_relevant,
        "vector": ranking_metrics(
            [labels[item.episode_id] == "seizure" for item in vector], total_relevant
        ),
        "reranked": ranking_metrics(
            [labels[item.episode_id] == "seizure" for item in reranked], total_relevant
        ),
        "random": _matched_random_metrics(
            relevance,
            total_relevant,
            k=k,
            iterations=random_iterations,
            seed=seed + sum(ord(character) for character in event.event_id),
        ),
    }


def _summarize_rows(rows: list[dict[str, Any]], *, bootstrap_resamples: int) -> dict[str, Any]:
    methods = ("vector", "reranked", "random")
    metric_names = tuple(rows[0]["vector"])
    macro = {
        method: {
            metric: float(np.mean([row[method][metric] for row in rows]))
            for metric in metric_names
        }
        for method in methods
    }
    subjects = sorted({str(row["subject_id"]) for row in rows})
    subject_macro = {
        subject: {
            method: {
                metric: float(
                    np.mean(
                        [
                            row[method][metric]
                            for row in rows
                            if row["subject_id"] == subject
                        ]
                    )
                )
                for metric in metric_names
            }
            for method in methods
        }
        for subject in subjects
    }
    best_method = max(("vector", "reranked"), key=lambda method: macro[method]["ap_at_20"])
    lift_by_subject = {
        subject: subject_macro[subject][best_method]["ap_at_20"]
        - subject_macro[subject]["random"]["ap_at_20"]
        for subject in subjects
    }
    rerank_delta_by_subject = {
        subject: subject_macro[subject]["reranked"]["ap_at_20"]
        - subject_macro[subject]["vector"]["ap_at_20"]
        for subject in subjects
    }
    lift_interval = subject_bootstrap_interval(
        lift_by_subject, resamples=bootstrap_resamples, seed=42
    )
    rerank_interval = subject_bootstrap_interval(
        rerank_delta_by_subject, resamples=bootstrap_resamples, seed=43
    )
    positive_subjects = sum(value > 0 for value in lift_by_subject.values())
    scale_gate_passed = bool(lift_interval["lower"] > 0 and positive_subjects >= 5)
    ordered = sorted(
        rows,
        key=lambda row: row[best_method]["ap_at_20"] - row["random"]["ap_at_20"],
    )
    return {
        "query_count": len(rows),
        "subject_count": len(subjects),
        "macro_metrics": macro,
        "subject_macro_metrics": subject_macro,
        "selected_method": best_method,
        "selected_ap20_minus_random_subject_bootstrap": lift_interval,
        "reranked_ap20_minus_vector_subject_bootstrap": rerank_interval,
        "subjects_with_positive_selected_lift": positive_subjects,
        "scale_gate_rule": (
            "lower_95pct_subject_bootstrap_lift_gt_0_and_"
            "positive_lift_in_5_of_7_subjects"
        ),
        "scale_gate_passed": scale_gate_passed,
        "worst_five_queries": ordered[:5],
        "best_five_queries": ordered[-5:][::-1],
    }


def evaluate_retrieval_scale_gate(
    service: RetrievalService,
    recordings_path: Path,
    events_path: Path,
    output_root: Path,
    *,
    workers: int = 4,
    k: int = 50,
    candidate_count: int = 100,
    alpha: float = 0.5,
    gamma: float = 1.0,
    random_iterations: int = 500,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the pre-scale representation and segmentation retrieval gates."""
    recordings = read_manifest(recordings_path, RecordingRecord)
    events = read_manifest(events_path, EventRecord)
    seizure_events = [event for event in events if event.event_type == "seizure"]
    intervals = build_matched_oracle_intervals(recordings, events)
    representations = [_encode_interval(service, interval) for interval in intervals]
    seizure_indices = [
        index
        for index, representation in enumerate(representations)
        if representation.interval.label == "seizure"
    ]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        oracle_rows = list(
            executor.map(
                lambda index: _oracle_query_row(
                    index,
                    representations,
                    k=k,
                    candidate_count=candidate_count,
                    alpha=alpha,
                    gamma=gamma,
                    random_iterations=random_iterations,
                    seed=seed,
                ),
                seizure_indices,
            )
        )
    labels = episode_labels(service.episodes, events)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        discovered_rows = list(
            executor.map(
                lambda event: _discovered_query_row(
                    event,
                    service,
                    labels,
                    k=k,
                    candidate_count=candidate_count,
                    random_iterations=random_iterations,
                    seed=seed,
                ),
                seizure_events,
            )
        )
    oracle_summary = _summarize_rows(
        oracle_rows, bootstrap_resamples=bootstrap_resamples
    )
    discovered_summary = _summarize_rows(
        discovered_rows, bootstrap_resamples=bootstrap_resamples
    )
    report = {
        "configuration": {
            "same_subject_excluded": True,
            "duration_ratio": [0.25, 4.0],
            "k": k,
            "candidate_count": candidate_count,
            "alpha": alpha,
            "soft_dtw_gamma": gamma,
            "random_iterations": random_iterations,
            "bootstrap_unit": "subject",
            "bootstrap_resamples": bootstrap_resamples,
            "seed": seed,
        },
        "oracle_definition": (
            "58 annotated seizure intervals plus one deterministic equal-duration clean-background "
            "control per seizure, matched within subject; queries are seizures and gallery "
            "excludes the query subject"
        ),
        "oracle_representation_gate": oracle_summary,
        "annotated_query_discovered_gallery_gate": discovered_summary,
        "scale_decision": {
            "passed": bool(
                oracle_summary["scale_gate_passed"]
                and discovered_summary["scale_gate_passed"]
            ),
            "rule": "both_representation_and_discovered_gallery_gates_must_pass",
        },
        "oracle_rows": oracle_rows,
        "discovered_rows": discovered_rows,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "retrieval_scale_gate.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_root / "oracle_retrieval.json").write_text(
        json.dumps(
            {
                "evaluation": "oracle_ground_truth_derived_balanced_intervals",
                "definition": report["oracle_definition"],
                "configuration": report["configuration"],
                **oracle_summary,
                "rows": oracle_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_root / "oracle_to_discovered_retrieval.json").write_text(
        json.dumps(
            {
                "evaluation": "annotated_queries_discovered_gallery",
                "configuration": report["configuration"],
                **discovered_summary,
                "rows": discovered_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_path = output_root / "retrieval_scale_gate_summary.json"
    summary_path.write_text(
        json.dumps(
            {key: value for key, value in report.items() if not key.endswith("_rows")},
            indent=2,
        ),
        encoding="utf-8",
    )
    return report
