from __future__ import annotations

import numpy as np

from neurostate.evaluation.oracle_controls import (
    _sample_distinct_controls,
    _stable_event_seed,
    _vector_query_row,
)
from neurostate.evaluation.retrieval_gate import (
    OracleInterval,
    OracleRepresentation,
)


def test_event_seed_is_stable_and_changes_with_seed() -> None:
    assert _stable_event_seed("event", 7) == _stable_event_seed("event", 7)
    assert _stable_event_seed("event", 7) != _stable_event_seed("event", 23)


def test_control_sampler_is_deterministic_and_distinct() -> None:
    candidates = [
        ("r", 0.0, 10.0),
        ("r", 5.0, 15.0),
        ("r", 20.0, 30.0),
        ("r", 40.0, 50.0),
    ]
    first = _sample_distinct_controls(candidates, count=3, seed=42)
    second = _sample_distinct_controls(candidates, count=3, seed=42)
    assert first == second
    assert len(set(first)) == 3


def test_vector_query_records_ineligible_gallery_instead_of_scoring() -> None:
    query = OracleRepresentation(
        OracleInterval("q", "r1", "s1", "seizure", 0.0, 100.0),
        np.asarray([1.0, 0.0], dtype=np.float32),
        np.zeros((2, 2), dtype=np.float32),
    )
    duration_mismatched_seizure = OracleRepresentation(
        OracleInterval("g", "r2", "s2", "seizure", 0.0, 10.0),
        np.asarray([1.0, 0.0], dtype=np.float32),
        np.zeros((2, 2), dtype=np.float32),
    )

    row = _vector_query_row(
        0,
        [query, duration_mismatched_seizure],
        k=20,
        random_iterations=10,
        seed=7,
    )

    assert row["status"] == "excluded_no_relevant_cross_subject_gallery"
    assert row["relevant_gallery_count"] == 0
    assert "vector" not in row
