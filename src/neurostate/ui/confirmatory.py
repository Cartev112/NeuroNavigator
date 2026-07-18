"""Data helpers for the confirmatory fixed-window Streamlit demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd


def read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object."""
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def find_event_query_index(
    windows: pd.DataFrame,
    *,
    recording_id: str,
    event_start: float,
    event_end: float,
) -> int:
    """Select the maximum-overlap fixed window with the earliest tie break."""
    candidates = windows.loc[windows["recording_id"] == recording_id]
    if candidates.empty:
        raise ValueError(f"no windows exist for recording {recording_id}")
    overlap = np.maximum(
        0.0,
        np.minimum(candidates["end_seconds"].to_numpy(), event_end)
        - np.maximum(candidates["start_seconds"].to_numpy(), event_start),
    )
    if float(overlap.max()) <= 0:
        raise ValueError("no fixed window overlaps the selected event")
    return int(candidates.index[int(np.argmax(overlap))])


def rank_cross_subject(
    vectors: np.ndarray,
    windows: pd.DataFrame,
    *,
    query_index: int,
    k: int,
) -> pd.DataFrame:
    """Return exact inner-product neighbors while excluding the query subject."""
    if query_index < 0 or query_index >= len(windows):
        raise IndexError("query index is outside the fixed-window gallery")
    if vectors.shape[0] != len(windows):
        raise ValueError("vector and window counts differ")
    if k < 1:
        raise ValueError("k must be positive")
    query_subject = str(windows.iloc[query_index]["subject_id"])
    eligible = np.flatnonzero(windows["subject_id"].to_numpy() != query_subject)
    similarities = np.asarray(vectors[eligible] @ vectors[query_index], dtype=np.float32)
    order = np.argsort(-similarities, kind="stable")[:k]
    result = windows.iloc[eligible[order]].copy()
    result.insert(0, "similarity", similarities[order])
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result.reset_index(names="gallery_index")

