import numpy as np

from neurostate.segmentation.change_scores import (
    context_change_score,
    local_change_score,
    smooth_trajectory,
    standardized_boundary_confidence,
)


def test_smoothing_does_not_cross_invalid_gap() -> None:
    values = np.concatenate([np.zeros((20, 1)), np.full((20, 1), 100.0)])
    valid = np.ones(40, dtype=bool)
    valid[19:21] = False
    smoothed = smooth_trajectory(
        values, sigma_seconds=1.0, samples_per_second=1.0, valid_mask=valid
    )
    assert np.isnan(smoothed[19:21]).all()
    assert smoothed[18, 0] == 0.0
    assert smoothed[21, 0] == 100.0


def test_local_and_context_scores_peak_at_step_change() -> None:
    values = np.concatenate([np.zeros((100, 2)), np.ones((100, 2))])
    local = local_change_score(values)
    context = context_change_score(values, context_seconds=10, samples_per_second=1)
    assert int(np.nanargmax(local)) == 100
    assert int(np.nanargmax(context)) == 100


def test_boundary_confidence_uses_median_absolute_deviation() -> None:
    score = np.array([1.0, 1.0, 1.0, 10.0, np.nan])
    confidence = standardized_boundary_confidence(score)
    assert confidence[3] > 0
    assert confidence[0] == 0
    assert confidence[4] == 0
