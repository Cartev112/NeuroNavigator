from __future__ import annotations

import numpy as np

from neurostate.evaluation.eventness_upper_bound import (
    eventness_features,
    ictal_patch_labels,
)
from neurostate.schemas import EventRecord


def test_eventness_features_shapes_and_normalizes_derivative() -> None:
    latent = np.asarray([[0, 0], [3, 4], [3, 6]], dtype=np.float32)
    position = eventness_features(latent, "latent_position")
    derivative = eventness_features(latent, "latent_derivative")
    combined = eventness_features(latent, "position_plus_derivative")
    assert position.shape == (3, 2)
    assert derivative.shape == (3, 2)
    assert combined.shape == (3, 4)
    assert np.linalg.norm(derivative[1]) == np.float32(1)
    assert np.all(derivative[0] == 0)


def test_ictal_patch_labels_include_annotation_endpoints() -> None:
    event = EventRecord(
        event_id="e",
        recording_id="r",
        subject_id="s",
        event_type="seizure",
        start_seconds=2,
        end_seconds=4,
        source_annotation="test",
        confidence=1,
    )
    labels = ictal_patch_labels(np.asarray([1, 2, 3, 4, 5]), [event])
    assert labels.tolist() == [False, True, True, True, False]
