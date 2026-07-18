import numpy as np
import pytest
import ruptures as rpt
import torch

from neurostate.segmentation.pelt import (
    EfficientPelt,
    SegmentationConfig,
    SummedAreaL2Cost,
    SummedAreaRbfCost,
    segment_trajectory,
)
from neurostate.segmentation.postprocess import enforce_episode_durations


def test_rbf_pelt_detects_synthetic_state_transition_without_labels() -> None:
    rng = np.random.default_rng(42)
    values = np.concatenate(
        [rng.normal(0, 0.05, (200, 4)), rng.normal(3, 0.05, (200, 4))]
    )
    result = segment_trajectory(
        values,
        config=SegmentationConfig(
            sigma_seconds=0,
            context_seconds=5,
            min_segment_seconds=2,
            maximum_episode_seconds=1000,
            penalty_multiplier=4,
            samples_per_second=1,
        ),
    )
    assert any(abs(boundary - 200) <= 2 for boundary in result.boundaries)


def test_optimized_rbf_pelt_is_exactly_equivalent_to_stock_implementation() -> None:
    rng = np.random.default_rng(23)
    values = np.concatenate(
        [rng.normal(0, 0.1, (80, 3)), rng.normal(2, 0.1, (80, 3))]
    )
    for penalty in (1.0, 8.0, 20.0):
        stock = rpt.Pelt(model="rbf", min_size=4, jump=1).fit(values).predict(pen=penalty)
        optimized = (
            EfficientPelt(custom_cost=SummedAreaRbfCost(), min_size=4, jump=1)
            .fit(values)
            .predict(pen=penalty)
        )
        assert optimized == stock


def test_optimized_l2_pelt_is_equivalent_to_stock_implementation() -> None:
    rng = np.random.default_rng(31)
    values = np.concatenate(
        [rng.normal(0, 0.1, (80, 3)), rng.normal(2, 0.1, (80, 3))]
    )
    for penalty in (1.0, 8.0, 20.0):
        stock = rpt.Pelt(model="l2", min_size=4, jump=1).fit(values).predict(pen=penalty)
        optimized = (
            EfficientPelt(custom_cost=SummedAreaL2Cost(), min_size=4, jump=1)
            .fit(values)
            .predict(pen=penalty)
        )
        assert optimized == stock


def test_derivative_signal_detects_transition_without_using_labels() -> None:
    values = np.zeros((400, 4), dtype=np.float32)
    values[200:] = 3
    result = segment_trajectory(
        values,
        config=SegmentationConfig(
            cost="l2",
            signal="normalized_latent_derivative",
            sigma_seconds=0,
            min_segment_seconds=2,
            maximum_episode_seconds=1000,
            penalty_multiplier=0.1,
            samples_per_second=1,
        ),
    )
    assert any(abs(boundary - 200) <= 2 for boundary in result.boundaries)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_rbf_cost_matches_cpu_boundaries_and_segment_costs() -> None:
    rng = np.random.default_rng(29)
    values = np.concatenate(
        [rng.normal(0, 0.1, (96, 8)), rng.normal(2, 0.1, (96, 8))]
    ).astype(np.float32)
    cpu = SummedAreaRbfCost(device="cpu").fit(values)
    gpu = SummedAreaRbfCost(device="cuda").fit(values)
    for start, end in ((0, 32), (17, 111), (96, 192)):
        np.testing.assert_allclose(gpu.error(start, end), cpu.error(start, end), rtol=2e-5)
    cpu_boundaries = EfficientPelt(custom_cost=cpu, min_size=4, jump=1).fit(values).predict(8.0)
    gpu_boundaries = EfficientPelt(custom_cost=gpu, min_size=4, jump=1).fit(values).predict(8.0)
    assert gpu_boundaries == cpu_boundaries


def test_postprocessing_splits_overlong_episode_at_strongest_internal_change() -> None:
    values = np.zeros((100, 2))
    score = np.zeros(100)
    score[60] = 10
    boundaries = enforce_episode_durations(
        [], values, score, minimum_duration=10, maximum_duration=70
    )
    assert boundaries == [60]


def test_postprocessing_merges_short_episode_with_closer_centroid() -> None:
    values = np.concatenate(
        [np.zeros((20, 1)), np.full((3, 1), 0.1), np.full((20, 1), 10.0)]
    )
    boundaries = enforce_episode_durations(
        [20, 23], values, np.zeros(len(values)), minimum_duration=5, maximum_duration=100
    )
    assert boundaries == [23]


def test_invalid_gap_boundaries_are_forced() -> None:
    values = np.zeros((100, 2))
    valid = np.ones(100, dtype=bool)
    valid[40:50] = False
    result = segment_trajectory(
        values,
        valid,
        SegmentationConfig(
            sigma_seconds=0,
            maximum_episode_seconds=1000,
            samples_per_second=1,
        ),
    )
    assert {40, 50}.issubset(result.forced_gap_boundaries)
    assert {40, 50}.issubset(result.boundaries)
