from __future__ import annotations

import numpy as np

from neurostate.evaluation.fixed_windows import (
    fixed_window_bounds,
    graded_ndcg_at_k,
    ictal_overlap_fraction,
)
from neurostate.schemas import EventRecord


def _event(start: float, end: float) -> EventRecord:
    return EventRecord(
        event_id=f"e:{start}",
        recording_id="r",
        subject_id="s",
        event_type="seizure",
        start_seconds=start,
        end_seconds=end,
        source_annotation="test",
        confidence=1.0,
    )


def test_fixed_window_bounds_returns_only_full_windows() -> None:
    assert fixed_window_bounds(25, 10, 5) == [(0, 10), (5, 15), (10, 20), (15, 25)]
    assert fixed_window_bounds(9, 10, 5) == []


def test_ictal_overlap_fraction_uses_union() -> None:
    assert ictal_overlap_fraction(0, 10, [_event(2, 6), _event(5, 8)]) == 0.6
    assert ictal_overlap_fraction(0, 10, [_event(20, 30)]) == 0.0


def test_graded_ndcg_rewards_order_and_handles_no_relevance() -> None:
    ideal = graded_ndcg_at_k(np.asarray([1.0, 0.5, 0.0]), k=3)
    reversed_score = graded_ndcg_at_k(np.asarray([0.0, 0.5, 1.0]), k=3)
    assert ideal == 1.0
    assert 0 < reversed_score < ideal
    assert graded_ndcg_at_k(np.zeros(3), k=3) == 0.0
