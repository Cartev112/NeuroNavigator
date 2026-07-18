"""Retrieval evaluation kept separate for oracle and discovered episodes."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from neurostate.data.manifests import read_manifest
from neurostate.retrieval.service import RetrievalService
from neurostate.schemas import EpisodeRecord, EventRecord


def episode_labels(
    episodes: list[EpisodeRecord], events: list[EventRecord]
) -> dict[str, str]:
    """Assign seizure/non-seizure labels strictly as an evaluation overlay."""
    by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        by_recording[event.recording_id].append(event)
    labels: dict[str, str] = {}
    for episode in episodes:
        seizure_overlap = any(
            min(episode.end_seconds, event.end_seconds)
            > max(episode.start_seconds, event.start_seconds)
            for event in by_recording[episode.recording_id]
            if event.event_type == "seizure"
        )
        labels[episode.episode_id] = "seizure" if seizure_overlap else "non_seizure"
    return labels


def ranking_metrics(relevance: list[bool], total_relevant: int) -> dict[str, float]:
    """Compute metrics for one ranked list without treating windows as samples."""
    result: dict[str, float] = {}
    for cutoff in (10, 20, 50):
        prefix = relevance[:cutoff]
        precision_sum = 0.0
        hits = 0
        for rank, relevant in enumerate(prefix, start=1):
            if relevant:
                hits += 1
                precision_sum += hits / rank
        result[f"ap_at_{cutoff}"] = precision_sum / max(1, min(total_relevant, cutoff))
    for cutoff in (1, 5, 10):
        result[f"recall_at_{cutoff}"] = sum(relevance[:cutoff]) / max(1, total_relevant)
    for cutoff in (10, 20):
        gains = np.asarray(relevance[:cutoff], dtype=np.float64)
        discounts = np.log2(np.arange(2, len(gains) + 2))
        dcg = float(np.sum(gains / discounts))
        ideal_count = min(total_relevant, cutoff)
        ideal = float(np.sum(np.ones(ideal_count) / np.log2(np.arange(2, ideal_count + 2))))
        result[f"ndcg_at_{cutoff}"] = dcg / ideal if ideal else 0.0
    first = next((rank for rank, value in enumerate(relevance, start=1) if value), None)
    result["reciprocal_rank"] = 0.0 if first is None else 1.0 / first
    return result


def _macro(rows: list[dict[str, float]]) -> dict[str, float | None]:
    if not rows:
        return {}
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def evaluate_retrieval(
    service: RetrievalService,
    events_path: Path,
    output_root: Path,
    *,
    k: int = 50,
    workers: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write distinct oracle-range and end-to-end-discovered reports."""
    if workers < 1:
        raise ValueError("workers must be at least one")
    events = read_manifest(events_path, EventRecord)
    labels = episode_labels(service.episodes, events)
    subjects = {episode.subject_id for episode in service.episodes}
    event_subjects = {event.subject_id for event in events if event.event_type == "seizure"}

    label_counts: dict[str, int] = defaultdict(int)
    subject_label_counts: dict[tuple[str, str], int] = defaultdict(int)
    for episode in service.episodes:
        label = labels[episode.episode_id]
        label_counts[label] += 1
        subject_label_counts[(episode.subject_id, label)] += 1

    def evaluate_discovered(query: EpisodeRecord) -> dict[str, float] | None:
        label = labels[query.episode_id]
        relevant_count = label_counts[label] - subject_label_counts[(query.subject_id, label)]
        if relevant_count == 0:
            return None
        results = service.query_episode(query.episode_id, k=k)
        return ranking_metrics(
            [labels[item.episode_id] == label for item in results], relevant_count
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        discovered_results = list(executor.map(evaluate_discovered, service.episodes))
    discovered_rows = [row for row in discovered_results if row is not None]
    eligible_discovered = len(discovered_rows)
    end_to_end: dict[str, Any] = {
        "evaluation": "end_to_end_discovered_episodes",
        "same_subject_excluded": True,
        "query_count": len(service.episodes),
        "eligible_query_count": eligible_discovered,
        "subject_count": len(subjects),
        "metrics": _macro(discovered_rows),
        "status": "complete" if discovered_rows else "insufficient_cross_subject_gallery",
    }

    seizure_events = [event for event in events if event.event_type == "seizure"]

    def evaluate_oracle(event: EventRecord) -> dict[str, float] | None:
        relevant_count = label_counts["seizure"] - subject_label_counts[
            (event.subject_id, "seizure")
        ]
        if relevant_count == 0:
            return None
        results = service.query_range(
            event.recording_id, event.start_seconds, event.end_seconds, k=k
        )
        return ranking_metrics(
            [labels[item.episode_id] == "seizure" for item in results], relevant_count
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        oracle_results = list(executor.map(evaluate_oracle, seizure_events))
    oracle_rows = [row for row in oracle_results if row is not None]
    eligible_oracle = len(oracle_rows)
    oracle_to_discovered: dict[str, Any] = {
        "evaluation": "annotated_queries_discovered_gallery",
        "same_subject_excluded": True,
        "query_count": len(seizure_events),
        "eligible_query_count": eligible_oracle,
        "event_subject_count": len(event_subjects),
        "metrics": _macro(oracle_rows),
        "status": "complete" if oracle_rows else "insufficient_cross_subject_gallery",
    }
    if any(
        math.isnan(value)
        for report in (oracle_to_discovered, end_to_end)
        for value in report["metrics"].values()
    ):
        raise ValueError("retrieval evaluation produced NaN")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "oracle_to_discovered_retrieval.json").write_text(
        json.dumps(oracle_to_discovered, indent=2), encoding="utf-8"
    )
    (output_root / "end_to_end_retrieval.json").write_text(
        json.dumps(end_to_end, indent=2), encoding="utf-8"
    )
    return oracle_to_discovered, end_to_end
