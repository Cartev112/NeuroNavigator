"""Per-recording state transitions and held-out next-state evaluation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from neurostate.data.manifests import read_manifest
from neurostate.pipeline_state import check_or_refuse_reuse, write_completion_marker
from neurostate.reproducibility import sha256_file
from neurostate.schemas import EpisodeRecord, RecordingRecord


def transition_observations(
    episodes: list[EpisodeRecord],
) -> list[tuple[EpisodeRecord, EpisodeRecord]]:
    """Return adjacent pairs grouped strictly within each recording."""
    grouped: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for episode in episodes:
        grouped[episode.recording_id].append(episode)
    observations: list[tuple[EpisodeRecord, EpisodeRecord]] = []
    for recording_episodes in grouped.values():
        ordered = sorted(recording_episodes, key=lambda item: item.start_seconds)
        observations.extend(pairwise(ordered))
    return observations


def transition_counts(
    observations: list[tuple[EpisodeRecord, EpisodeRecord]], labels: list[int]
) -> np.ndarray:
    position = {label: index for index, label in enumerate(labels)}
    counts = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for current, following in observations:
        if current.cluster_id in position and following.cluster_id in position:
            counts[position[current.cluster_id], position[following.cluster_id]] += 1
    return counts


def smoothed_probabilities(counts: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    if alpha <= 0:
        raise ValueError("Laplace alpha must be positive")
    if counts.ndim != 2 or counts.shape[0] != counts.shape[1]:
        raise ValueError("transition counts must be a square matrix")
    return np.asarray(
        (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * len(counts)),
        dtype=np.float64,
    )


def _heldout_metrics(
    observations: list[tuple[EpisodeRecord, EpisodeRecord]],
    probabilities: np.ndarray,
    labels: list[int],
) -> dict[str, Any]:
    position = {label: index for index, label in enumerate(labels)}
    encoded = [
        (position[current.cluster_id], position[following.cluster_id])
        for current, following in observations
        if current.cluster_id in position and following.cluster_id in position
    ]
    if not encoded:
        return {"status": "insufficient_heldout_transitions", "transition_count": 0}
    top1 = top3 = 0
    nll: list[float] = []
    brier: list[float] = []
    for current, target in encoded:
        row = probabilities[current]
        ranking = np.argsort(row)[::-1]
        top1 += int(target == ranking[0])
        top3 += int(target in ranking[:3])
        nll.append(float(-np.log(max(row[target], np.finfo(float).tiny))))
        one_hot = np.zeros(len(labels))
        one_hot[target] = 1.0
        brier.append(float(np.mean((row - one_hot) ** 2)))
    targets = np.asarray([target for _, target in encoded])
    unigram = np.bincount(targets, minlength=len(labels)) / len(targets)
    unigram_top1 = int(np.argmax(unigram))
    return {
        "status": "complete",
        "transition_count": len(encoded),
        "top_1_accuracy": top1 / len(encoded),
        "top_3_accuracy": top3 / len(encoded),
        "negative_log_likelihood": float(np.mean(nll)),
        "brier_score": float(np.mean(brier)),
        "unigram_top_1_accuracy": float(np.mean(targets == unigram_top1)),
        "remain_current_accuracy": float(
            np.mean([current == target for current, target in encoded])
        ),
    }


def build_transition_graph(
    episodes_path: Path,
    recordings_path: Path,
    prototypes_path: Path,
    output_root: Path,
    *,
    laplace_alpha: float = 1.0,
) -> dict[str, Any]:
    payload = {"laplace_alpha": laplace_alpha}
    input_hashes = {
        str(episodes_path.resolve()): sha256_file(episodes_path),
        str(recordings_path.resolve()): sha256_file(recordings_path),
        str(prototypes_path.resolve()): sha256_file(prototypes_path),
    }
    if check_or_refuse_reuse(
        output_root, "build-transition-graph", payload, input_hashes
    ):
        reused = json.loads((output_root / "graph.json").read_text(encoding="utf-8"))
        if not isinstance(reused, dict):
            raise ValueError("transition graph must be a JSON object")
        return reused
    episodes = read_manifest(episodes_path, EpisodeRecord)
    recordings_list = read_manifest(recordings_path, RecordingRecord)
    recordings = {item.recording_id: item for item in recordings_list}
    prototypes = json.loads(prototypes_path.read_text(encoding="utf-8"))
    labels = sorted(
        {
            item.cluster_id
            for item in episodes
            if item.cluster_id is not None and item.cluster_id >= 0
        }
    )
    if not labels:
        raise ValueError("no non-noise clusters are available for a transition graph")
    all_observations = transition_observations(episodes)
    train_observations = [
        pair for pair in all_observations if recordings[pair[0].recording_id].split == "train"
    ]
    heldout_observations = [
        pair for pair in all_observations if recordings[pair[0].recording_id].split != "train"
    ]
    counts = transition_counts(train_observations, labels)
    probabilities = smoothed_probabilities(counts, laplace_alpha)
    position = {label: index for index, label in enumerate(labels)}
    edges: list[dict[str, Any]] = []
    for source in labels:
        for target in labels:
            matching = [
                pair
                for pair in all_observations
                if pair[0].cluster_id == source and pair[1].cluster_id == target
            ]
            if not matching:
                continue
            subjects = sorted({pair[0].subject_id for pair in matching})
            latencies = np.asarray(
                [pair[1].start_seconds - pair[0].start_seconds for pair in matching]
            )
            datasets = Counter(recordings[pair[0].recording_id].dataset for pair in matching)
            edges.append(
                {
                    "source_cluster_id": source,
                    "target_cluster_id": target,
                    "transition_count": len(matching),
                    "train_transition_count": int(counts[position[source], position[target]]),
                    "transition_probability": float(
                        probabilities[position[source], position[target]]
                    ),
                    "supporting_subjects": subjects,
                    "subject_support_count": len(subjects),
                    "median_time_to_transition_seconds": float(np.median(latencies)),
                    "latency_q1_seconds": float(np.quantile(latencies, 0.25)),
                    "latency_q3_seconds": float(np.quantile(latencies, 0.75)),
                    "dataset_breakdown": dict(sorted(datasets.items())),
                }
            )
    report = {
        "node_count": len(labels),
        "edge_count": len(edges),
        "nodes": prototypes,
        "edges": edges,
        "construction": "adjacent episodes grouped within recording",
        "default_ui_minimum_subject_support": 3,
        "heldout_evaluation": _heldout_metrics(heldout_observations, probabilities, labels),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    np.save(output_root / "train_transition_counts.npy", counts, allow_pickle=False)
    np.save(output_root / "train_transition_probabilities.npy", probabilities, allow_pickle=False)
    (output_root / "graph.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_completion_marker(
        output_root,
        "build-transition-graph",
        payload,
        input_hashes,
        [
            output_root / "train_transition_counts.npy",
            output_root / "train_transition_probabilities.npy",
            output_root / "graph.json",
        ],
    )
    return report
