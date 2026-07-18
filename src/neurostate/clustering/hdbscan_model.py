"""HDBSCAN fitting, held-out assignment, and cluster prototypes."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import hdbscan
import joblib
import numpy as np

from neurostate.data.manifests import read_manifest, write_manifest
from neurostate.evaluation.retrieval import episode_labels
from neurostate.pipeline_state import check_or_refuse_reuse, write_completion_marker
from neurostate.reproducibility import sha256_file
from neurostate.schemas import EpisodeRecord, EventRecord, RecordingRecord


def _prototype(
    label: int,
    member_indices: np.ndarray,
    vectors: np.ndarray,
    episodes: list[EpisodeRecord],
    recordings: dict[str, RecordingRecord],
    evaluation_labels: dict[str, str],
) -> tuple[np.ndarray, dict[str, Any]]:
    member_vectors = vectors[member_indices]
    centroid = member_vectors.mean(axis=0)
    distances = np.linalg.norm(member_vectors - centroid, axis=1)
    ordered = member_indices[np.argsort(distances)]
    members = [episodes[int(index)] for index in member_indices]
    durations = np.asarray([item.duration_seconds for item in members])
    label_counts = Counter(evaluation_labels.get(item.episode_id, "unknown") for item in members)
    return centroid, {
        "cluster_id": label,
        "size": len(members),
        "medoid_episode_id": episodes[int(ordered[0])].episode_id,
        "representative_episode_ids": [episodes[int(index)].episode_id for index in ordered[:5]],
        "duration_seconds": {
            "q1": float(np.quantile(durations, 0.25)),
            "median": float(np.median(durations)),
            "q3": float(np.quantile(durations, 0.75)),
        },
        "subjects": sorted({item.subject_id for item in members}),
        "datasets": sorted({recordings[item.recording_id].dataset for item in members}),
        "mean_quality": float(np.mean([item.quality_score for item in members])),
        "evaluation_label_counts": dict(sorted(label_counts.items())),
        "average_query_channel_attention": None,
        "attention_status": "not_available_from_current_adapter",
    }


def fit_clusters(
    episodes_root: Path,
    index_root: Path,
    recordings_path: Path,
    output_root: Path,
    *,
    events_path: Path | None = None,
    min_cluster_size: int = 20,
    min_samples: int = 10,
    metric: str = "euclidean",
    cluster_selection_method: str = "eom",
) -> dict[str, Any]:
    """Fit only training episodes and assign non-training episodes by prediction."""
    episodes_path = episodes_root / "episodes.parquet"
    episodes = read_manifest(episodes_path, EpisodeRecord)
    recordings_list = read_manifest(recordings_path, RecordingRecord)
    recordings = {item.recording_id: item for item in recordings_list}
    vectors_128 = np.asarray(np.load(index_root / "vectors_128.npy"), dtype=np.float32)
    payload = {
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "metric": metric,
        "cluster_selection_method": cluster_selection_method,
    }
    input_hashes = {
        str(episodes_path.resolve()): sha256_file(episodes_path),
        str((index_root / "vectors_128.npy").resolve()): sha256_file(
            index_root / "vectors_128.npy"
        ),
    }
    if check_or_refuse_reuse(output_root, "fit-clusters", payload, input_hashes):
        reused = json.loads((output_root / "summary.json").read_text(encoding="utf-8"))
        if not isinstance(reused, dict):
            raise ValueError("cluster summary must be a JSON object")
        return reused
    train_indices = np.asarray(
        [
            index
            for index, item in enumerate(episodes)
            if recordings[item.recording_id].split == "train"
        ],
        dtype=np.int64,
    )
    if len(train_indices) < min_cluster_size:
        raise ValueError(
            f"need at least {min_cluster_size} training episodes, found {len(train_indices)}"
        )
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
        cluster_selection_method=cluster_selection_method,
        prediction_data=True,
    ).fit(vectors_128[train_indices])
    labels = np.full(len(episodes), -1, dtype=np.int32)
    strengths = np.zeros(len(episodes), dtype=np.float32)
    labels[train_indices] = model.labels_
    strengths[train_indices] = model.probabilities_
    heldout_indices = np.setdiff1d(np.arange(len(episodes)), train_indices)
    if len(heldout_indices):
        predicted, predicted_strength = hdbscan.approximate_predict(
            model, vectors_128[heldout_indices]
        )
        labels[heldout_indices] = predicted
        strengths[heldout_indices] = predicted_strength

    updated = [
        item.model_copy(update={"cluster_id": int(labels[index])})
        for index, item in enumerate(episodes)
    ]
    output_root.mkdir(parents=True, exist_ok=True)
    write_manifest(updated, output_root / "episodes.parquet")
    evaluation_labels: dict[str, str] = {}
    if events_path is not None and events_path.exists():
        evaluation_labels = episode_labels(updated, read_manifest(events_path, EventRecord))
    cluster_labels = sorted(int(item) for item in set(labels.tolist()) if item >= 0)
    centroids: list[np.ndarray] = []
    prototypes: list[dict[str, Any]] = []
    for label in cluster_labels:
        centroid, prototype = _prototype(
            label,
            np.flatnonzero(labels == label),
            vectors_128,
            updated,
            recordings,
            evaluation_labels,
        )
        centroids.append(centroid)
        prototypes.append(prototype)
    joblib.dump(model, output_root / "hdbscan.joblib")
    np.save(output_root / "labels.npy", labels, allow_pickle=False)
    np.save(output_root / "membership_strengths.npy", strengths, allow_pickle=False)
    np.save(
        output_root / "centroids.npy",
        np.stack(centroids) if centroids else np.empty((0, vectors_128.shape[1])),
        allow_pickle=False,
    )
    (output_root / "prototypes.json").write_text(
        json.dumps(prototypes, indent=2), encoding="utf-8"
    )
    report = {
        "fit_scope": "training_subjects_only",
        "training_episode_count": len(train_indices),
        "heldout_episode_count": len(heldout_indices),
        "cluster_count": len(cluster_labels),
        "noise_count": int(np.sum(labels < 0)),
        "non_noise_fraction": float(np.mean(labels >= 0)),
        "cluster_sizes": dict(sorted(Counter(labels[labels >= 0].tolist()).items())),
    }
    (output_root / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_completion_marker(
        output_root,
        "fit-clusters",
        payload,
        input_hashes,
        [
            output_root / "episodes.parquet",
            output_root / "hdbscan.joblib",
            output_root / "labels.npy",
            output_root / "membership_strengths.npy",
            output_root / "centroids.npy",
            output_root / "prototypes.json",
            output_root / "summary.json",
        ],
    )
    return report
