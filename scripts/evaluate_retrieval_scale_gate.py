"""Run the bounded seven-subject retrieval scale-decision experiment."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from neurostate.data.manifests import read_manifest
from neurostate.evaluation.retrieval import episode_labels, ranking_metrics
from neurostate.paths import ARTIFACT_ROOT
from neurostate.retrieval.service import RetrievalService
from neurostate.schemas import EpisodeRecord, EventRecord

METRIC_NAMES = (
    "ap_at_10",
    "ap_at_20",
    "ap_at_50",
    "recall_at_1",
    "recall_at_5",
    "recall_at_10",
    "ndcg_at_10",
    "ndcg_at_20",
    "reciprocal_rank",
)


def _macro(rows: list[dict[str, float]]) -> dict[str, float]:
    return {name: float(np.mean([row[name] for row in rows])) for name in METRIC_NAMES}


def _eligible_gallery(
    episodes: list[EpisodeRecord], event: EventRecord
) -> list[EpisodeRecord]:
    duration = event.end_seconds - event.start_seconds
    return [
        episode
        for episode in episodes
        if episode.subject_id != event.subject_id
        and 0.25 <= episode.duration_seconds / duration <= 4.0
    ]


def _random_metrics(
    gallery: list[EpisodeRecord],
    labels: dict[str, str],
    *,
    trials: int,
    seed: int,
) -> dict[str, float]:
    relevant = np.asarray(
        [labels[episode.episode_id] == "seizure" for episode in gallery], dtype=bool
    )
    total_relevant = int(relevant.sum())
    rng = np.random.default_rng(seed)
    trial_rows: list[dict[str, float]] = []
    for _ in range(trials):
        order = rng.permutation(len(gallery))[:50]
        trial_rows.append(ranking_metrics(relevant[order].tolist(), total_relevant))
    return _macro(trial_rows)


def _bootstrap_subject_difference(
    rows: pd.DataFrame,
    first: str,
    second: str,
    *,
    metric: str = "ap_at_20",
    seed: int = 42,
    samples: int = 20_000,
) -> dict[str, float | int]:
    pivot = rows.pivot_table(index="subject_id", columns="method", values=metric, aggfunc="mean")
    differences = (pivot[first] - pivot[second]).to_numpy()
    rng = np.random.default_rng(seed)
    boot = differences[rng.integers(0, len(differences), size=(samples, len(differences)))].mean(
        axis=1
    )
    return {
        "mean_difference": float(differences.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "subjects_positive": int((differences > 0).sum()),
        "subjects_total": len(differences),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="chbmit_gate")
    parser.add_argument("--random-trials", type=int, default=500)
    args = parser.parse_args()

    dataset = args.dataset
    manifest_root = ARTIFACT_ROOT / "manifests" / dataset
    output_root = ARTIFACT_ROOT / "reports" / "retrieval_scale_gate" / dataset
    service = RetrievalService(
        ARTIFACT_ROOT / "episodes" / dataset,
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "indexes" / dataset,
        ARTIFACT_ROOT / "embeddings" / dataset,
    )
    events = [
        event
        for event in read_manifest(manifest_root / "events.parquet", EventRecord)
        if event.event_type == "seizure"
    ]
    labels = episode_labels(service.episodes, events)
    rows: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    for event_index, event in enumerate(events):
        gallery = _eligible_gallery(service.episodes, event)
        total_relevant = sum(labels[item.episode_id] == "seizure" for item in gallery)
        if total_relevant == 0:
            continue
        method_results: dict[str, list[Any]] = {}
        for method, rerank in (("vector_only", False), ("soft_dtw", True)):
            results = service.query_range(
                event.recording_id,
                event.start_seconds,
                event.end_seconds,
                k=50,
                candidate_count=100,
                rerank=rerank,
            )
            method_results[method] = results
            metrics = ranking_metrics(
                [labels[item.episode_id] == "seizure" for item in results], total_relevant
            )
            rows.append(
                {
                    "event_id": event.event_id,
                    "subject_id": event.subject_id,
                    "recording_id": event.recording_id,
                    "duration_seconds": event.end_seconds - event.start_seconds,
                    "eligible_gallery": len(gallery),
                    "eligible_relevant": total_relevant,
                    "returned": len(results),
                    "method": method,
                    **metrics,
                }
            )
        random = _random_metrics(
            gallery, labels, trials=args.random_trials, seed=42 + event_index
        )
        rows.append(
            {
                "event_id": event.event_id,
                "subject_id": event.subject_id,
                "recording_id": event.recording_id,
                "duration_seconds": event.end_seconds - event.start_seconds,
                "eligible_gallery": len(gallery),
                "eligible_relevant": total_relevant,
                "returned": min(50, len(gallery)),
                "method": "duration_matched_random",
                **random,
            }
        )
        examples.append(
            {
                "event_id": event.event_id,
                "subject_id": event.subject_id,
                "recording_id": event.recording_id,
                "vector_top5": [
                    {**asdict(item), "relevant": labels[item.episode_id] == "seizure"}
                    for item in method_results["vector_only"][:5]
                ],
                "soft_dtw_top5": [
                    {**asdict(item), "relevant": labels[item.episode_id] == "seizure"}
                    for item in method_results["soft_dtw"][:5]
                ],
            }
        )

    frame = pd.DataFrame(rows)
    methods: dict[str, dict[str, float]] = {}
    for method in ("vector_only", "soft_dtw", "duration_matched_random"):
        method_frame = frame.loc[frame.method == method, list(METRIC_NAMES)]
        method_rows = [
            {name: float(row[name]) for name in METRIC_NAMES}
            for _, row in method_frame.iterrows()
        ]
        methods[method] = _macro(method_rows)
    by_subject = (
        frame.groupby(["subject_id", "method"])[list(METRIC_NAMES)]
        .mean()
        .reset_index()
    )
    vector_vs_random = _bootstrap_subject_difference(
        frame, "vector_only", "duration_matched_random"
    )
    soft_dtw_vs_random = _bootstrap_subject_difference(
        frame, "soft_dtw", "duration_matched_random"
    )
    soft_dtw_vs_vector = _bootstrap_subject_difference(frame, "soft_dtw", "vector_only")
    best_method = max(("vector_only", "soft_dtw"), key=lambda name: methods[name]["ap_at_20"])
    best_comparison = vector_vs_random if best_method == "vector_only" else soft_dtw_vs_random
    passes = bool(
        best_comparison["ci95_low"] > 0
        and best_comparison["subjects_positive"] >= 5
    )

    event_ap = frame.pivot_table(index="event_id", columns="method", values="ap_at_20")
    event_ap["soft_dtw_minus_vector"] = event_ap["soft_dtw"] - event_ap["vector_only"]
    example_by_id = {item["event_id"]: item for item in examples}
    selected_ids = [
        *event_ap.nlargest(3, "soft_dtw").index,
        *event_ap.nsmallest(3, "soft_dtw").index,
        *event_ap.nlargest(3, "soft_dtw_minus_vector").index,
        *event_ap.nsmallest(3, "soft_dtw_minus_vector").index,
    ]
    selected_examples = [example_by_id[event_id] for event_id in dict.fromkeys(selected_ids)]
    report = {
        "dataset": dataset,
        "event_count": len(events),
        "eligible_event_count": int(frame.event_id.nunique()),
        "random_trials_per_event": args.random_trials,
        "gallery_contract": {
            "same_subject_excluded": True,
            "minimum_duration_ratio": 0.25,
            "maximum_duration_ratio": 4.0,
            "relevance": "candidate episode overlaps a seizure annotation",
        },
        "macro_metrics": methods,
        "paired_subject_bootstrap_ap_at_20": {
            "vector_only_minus_random": vector_vs_random,
            "soft_dtw_minus_random": soft_dtw_vs_random,
            "soft_dtw_minus_vector_only": soft_dtw_vs_vector,
        },
        "decision_rule": (
            "best method CI95 lower bound > 0 and improvement in at least 5/7 subjects"
        ),
        "best_method": best_method,
        "scale_gate_passed": passes,
        "decision": "scale_subject_count" if passes else "do_not_scale_fix_retrieval",
        "representative_examples": selected_examples,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_root / "per_event_metrics.csv", index=False)
    by_subject.to_csv(output_root / "per_subject_metrics.csv", index=False)
    (output_root / "scale_gate_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
