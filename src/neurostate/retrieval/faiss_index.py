"""Train-only temporal-pyramid reduction and FAISS IndexFlatIP construction."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

from neurostate.data.manifests import read_manifest
from neurostate.pipeline_state import check_or_refuse_reuse, write_completion_marker
from neurostate.reproducibility import sha256_file
from neurostate.schemas import EpisodeRecord, RecordingRecord


def build_faiss_index(
    episodes_root: Path,
    recordings_path: Path,
    output_root: Path,
    *,
    dimensions: int = 128,
    seed: int = 42,
) -> Path:
    episodes = read_manifest(episodes_root / "episodes.parquet", EpisodeRecord)
    recordings = read_manifest(recordings_path, RecordingRecord)
    split_by_recording = {item.recording_id: item.split for item in recordings}
    pyramid = np.load(episodes_root / "temporal_pyramid_2688.npy")
    train_indices = np.asarray(
        [
            index
            for index, item in enumerate(episodes)
            if split_by_recording[item.recording_id] == "train"
        ]
    )
    if len(train_indices) <= dimensions:
        raise ValueError(
            f"need more than {dimensions} training episodes for PCA, found {len(train_indices)}"
        )
    payload = {"dimensions": dimensions, "seed": seed}
    input_hashes = {
        str((episodes_root / "episodes.parquet").resolve()): sha256_file(
            episodes_root / "episodes.parquet"
        ),
        str((episodes_root / "temporal_pyramid_2688.npy").resolve()): sha256_file(
            episodes_root / "temporal_pyramid_2688.npy"
        ),
    }
    index_path = output_root / "episodes.faiss"
    outputs = [
        index_path,
        output_root / "vectors_128.npy",
        output_root / "pyramid_scaler.joblib",
        output_root / "pyramid_pca.joblib",
        output_root / "metadata.json",
    ]
    if check_or_refuse_reuse(output_root, "build-index", payload, input_hashes):
        return index_path
    scaler = StandardScaler().fit(pyramid[train_indices])
    pca = PCA(n_components=dimensions, svd_solver="randomized", random_state=seed).fit(
        scaler.transform(pyramid[train_indices])
    )
    vectors = normalize(pca.transform(scaler.transform(pyramid))).astype(np.float32)
    index = faiss.IndexFlatIP(dimensions)
    index.add(vectors)
    output_root.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    np.save(output_root / "vectors_128.npy", vectors, allow_pickle=False)
    joblib.dump(scaler, output_root / "pyramid_scaler.joblib")
    joblib.dump(pca, output_root / "pyramid_pca.joblib")
    metadata = {
        "index_type": "IndexFlatIP",
        "dimensions": dimensions,
        "episode_count": len(episodes),
        "train_episode_count": len(train_indices),
        "train_recordings": sorted(
            {
                item.recording_id
                for item in episodes
                if split_by_recording[item.recording_id] == "train"
            }
        ),
        "index_sha256": sha256_file(index_path),
    }
    (output_root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_completion_marker(output_root, "build-index", payload, input_hashes, outputs)
    return index_path
