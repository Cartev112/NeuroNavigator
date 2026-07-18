from __future__ import annotations

import numpy as np

from neurostate.clustering.transitions import (
    smoothed_probabilities,
    transition_counts,
    transition_observations,
)
from neurostate.schemas import EpisodeRecord


def _episode(identifier: str, recording: str, start: float, cluster: int) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=identifier,
        recording_id=recording,
        subject_id=recording,
        start_patch=int(start),
        end_patch=int(start) + 1,
        start_seconds=start,
        end_seconds=start + 1,
        duration_seconds=1,
        cluster_id=cluster,
        quality_score=1,
        vector_store_index=0,
        dominant_evaluation_label=None,
        label_overlap_fraction=None,
        previous_episode_id=None,
        next_episode_id=None,
    )


def test_transition_counts_never_cross_recording_boundaries() -> None:
    episodes = [
        _episode("a", "r1", 0, 0),
        _episode("b", "r1", 1, 1),
        _episode("c", "r2", 0, 1),
        _episode("d", "r2", 1, 0),
    ]
    observations = transition_observations(episodes)
    assert [(a.episode_id, b.episode_id) for a, b in observations] == [("a", "b"), ("c", "d")]
    np.testing.assert_array_equal(transition_counts(observations, [0, 1]), [[0, 1], [1, 0]])


def test_laplace_transition_rows_sum_to_one() -> None:
    probabilities = smoothed_probabilities(np.asarray([[2, 0], [1, 1]]), alpha=1)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
