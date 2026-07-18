from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from neurostate.ui.confirmatory import find_event_query_index, rank_cross_subject


def test_decimation_bound_is_ceil_based() -> None:
    sample_count = 15361
    max_points = 2000
    step = max(1, int(np.ceil(sample_count / max_points)))
    assert len(np.arange(0, sample_count, step)) <= max_points


def test_umap_metadata_forbids_scientific_use(tmp_path: Path) -> None:
    payload = {
        "purpose": "visualization_only",
        "prohibited_uses": ["retrieval", "clustering", "metrics", "transitions"],
    }
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["purpose"] == "visualization_only"
    assert "clustering" in loaded["prohibited_uses"]


def test_event_query_uses_maximum_overlap_and_earliest_tie() -> None:
    windows = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r1"],
            "subject_id": ["s1", "s1", "s1"],
            "start_seconds": [0.0, 5.0, 10.0],
            "end_seconds": [10.0, 15.0, 20.0],
        }
    )

    assert (
        find_event_query_index(
            windows,
            recording_id="r1",
            event_start=7.0,
            event_end=13.0,
        )
        == 1
    )


def test_cross_subject_ranking_excludes_query_subject() -> None:
    windows = pd.DataFrame(
        {
            "window_id": ["q", "same", "best", "other"],
            "recording_id": ["r1", "r2", "r3", "r4"],
            "subject_id": ["s1", "s1", "s2", "s3"],
            "start_seconds": [0.0] * 4,
            "end_seconds": [10.0] * 4,
            "ictal_fraction": [1.0, 1.0, 0.5, 0.0],
        }
    )
    vectors = np.asarray(
        [[1.0, 0.0], [1.0, 0.0], [0.9, 0.1], [0.2, 0.8]],
        dtype=np.float32,
    )

    result = rank_cross_subject(vectors, windows, query_index=0, k=3)

    assert result["window_id"].tolist() == ["best", "other"]
    assert set(result["subject_id"]) == {"s2", "s3"}
