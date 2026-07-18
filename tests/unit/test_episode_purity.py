from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from neurostate.evaluation.episode_purity import (
    analyze_seizure_event,
    subject_cluster_bootstrap_correlation,
)
from neurostate.schemas import EpisodeRecord, EventRecord


def _episode(identifier: str, start: float, end: float) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=identifier,
        recording_id="r1",
        subject_id="s1",
        start_patch=int(start),
        end_patch=int(end),
        start_seconds=start,
        end_seconds=end,
        duration_seconds=end - start,
        cluster_id=None,
        quality_score=1,
        vector_store_index=0,
        dominant_evaluation_label=None,
        label_overlap_fraction=None,
        previous_episode_id=None,
        next_episode_id=None,
    )


def _event() -> EventRecord:
    return EventRecord(
        event_id="e1",
        recording_id="r1",
        subject_id="s1",
        event_type="seizure",
        start_seconds=40,
        end_seconds=60,
        source_annotation="test",
        confidence=1,
    )


def test_event_audit_detects_swallowed_low_purity_seizure() -> None:
    event = _event()
    row = analyze_seizure_event(
        event,
        [_episode("ep", 0, 100)],
        [event],
        np.asarray([10, 90]),
        {
            "vector": {"ap_at_20": 0.1},
            "reranked": {"ap_at_20": 0.2},
            "random": {"ap_at_20": 0.05},
        },
    )
    assert row["query_seizure_purity"] == 0.2
    assert row["onset_padding_seconds"] == 40
    assert row["offset_padding_seconds"] == 40
    assert row["structural_mode"] == "swallowed_by_single_low_purity_episode"
    assert row["boundary_mode"] == "neither_edge_within_10s"
    assert row["reranked_ap20_lift"] == pytest.approx(0.15)


def test_event_audit_detects_split_seizure_and_both_edges() -> None:
    event = _event()
    row = analyze_seizure_event(
        event,
        [_episode("left", 0, 50), _episode("right", 50, 100)],
        [event],
        np.asarray([39, 61]),
        {
            "vector": {"ap_at_20": 0.1},
            "reranked": {"ap_at_20": 0.2},
            "random": {"ap_at_20": 0.05},
        },
    )
    assert row["overlapping_episode_count"] == 2
    assert row["structural_mode"] == "split_across_multiple_episodes"
    assert row["boundary_mode"] == "both_edges_within_10s"


def test_cluster_bootstrap_correlation_is_deterministic_and_subject_clustered() -> None:
    frame = pd.DataFrame(
        {
            "subject_id": ["a", "a", "b", "b", "c", "c"],
            "purity": [0.1, 0.2, 0.2, 0.5, 0.6, 0.9],
            "lift": [0.0, 0.1, 0.2, 0.4, 0.5, 0.8],
        }
    )
    first = subject_cluster_bootstrap_correlation(
        frame, "purity", "lift", resamples=200, seed=7
    )
    second = subject_cluster_bootstrap_correlation(
        frame, "purity", "lift", resamples=200, seed=7
    )
    assert first == second
    assert first["subject_count"] == 3
    assert float(first["rho"]) > 0.98
