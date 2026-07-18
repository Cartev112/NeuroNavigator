from __future__ import annotations

import numpy as np

from neurostate.evaluation.baselines import (
    baseline_trajectory,
    covariance_tangent_features,
    handcrafted_features,
)
from neurostate.evaluation.robustness import (
    amplitude_scale,
    invert_derivation_polarity,
    permute_channels_consistently,
    random_channel_dropout,
)


def test_required_baseline_dimensions_and_finiteness() -> None:
    signal = np.random.default_rng(42).normal(size=(4, 1280))
    handcrafted = handcrafted_features(signal, 256)
    covariance = covariance_tangent_features(signal)
    assert handcrafted.shape == (4 * 18,)
    assert covariance.shape == (4 * 5 // 2,)
    assert np.isfinite(handcrafted).all()
    assert np.isfinite(covariance).all()


def test_baseline_trajectory_alignment() -> None:
    signal = np.random.default_rng(42).normal(size=(3, 1600))
    trajectories = baseline_trajectory(signal, 256)
    assert {len(value) for value in trajectories.values()} == {2}


def test_channel_dropout_is_seeded_and_exact() -> None:
    signal = np.ones((10, 20))
    first, mask = random_channel_dropout(signal, 0.5, 7)
    second, second_mask = random_channel_dropout(signal, 0.5, 7)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(mask, second_mask)
    assert mask.sum() == 5


def test_remaining_channel_interventions() -> None:
    signal = np.arange(24, dtype=np.float32).reshape(3, 8)
    locations = np.arange(9, dtype=np.float32).reshape(3, 3)
    permuted_signal, permuted_locations, order = permute_channels_consistently(
        signal, locations, 42
    )
    np.testing.assert_array_equal(permuted_signal, signal[order])
    np.testing.assert_array_equal(permuted_locations, locations[order])
    np.testing.assert_array_equal(amplitude_scale(signal, 2), signal * 2)
    inverted = invert_derivation_polarity(signal, 1)
    np.testing.assert_array_equal(inverted[1], -signal[1])
