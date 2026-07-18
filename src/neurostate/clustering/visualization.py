"""Two-dimensional UMAP artifacts used only for interactive visualization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import umap

from neurostate.data.manifests import read_manifest
from neurostate.schemas import EpisodeRecord


def build_umap_visualization(
    episodes_path: Path, vectors_path: Path, output_root: Path, *, seed: int = 42
) -> Path:
    episodes = read_manifest(episodes_path, EpisodeRecord)
    vectors = np.asarray(np.load(vectors_path), dtype=np.float32)
    if len(episodes) != len(vectors):
        raise ValueError("episode and index vector counts differ")
    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=seed)
    coordinates = np.asarray(reducer.fit_transform(vectors), dtype=np.float32)
    rows = [
        {
            "episode_id": item.episode_id,
            "recording_id": item.recording_id,
            "subject_id": item.subject_id,
            "cluster_id": item.cluster_id,
            "x": float(coordinates[index, 0]),
            "y": float(coordinates[index, 1]),
        }
        for index, item in enumerate(episodes)
    ]
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / "umap.json"
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output_root / "umap_metadata.json").write_text(
        json.dumps(
            {
                "purpose": "visualization_only",
                "prohibited_uses": ["retrieval", "clustering", "metrics", "transitions"],
                "seed": seed,
                "input_dimensions": vectors.shape[1],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output
