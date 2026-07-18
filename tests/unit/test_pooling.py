import numpy as np

from neurostate.embeddings.pooling import (
    mean_pool,
    resample_sequence,
    statistical_pool,
    temporal_pyramid_pool,
)


def test_pooling_dimensions() -> None:
    sequence = np.arange(20 * 384, dtype=np.float32).reshape(20, 384)
    assert mean_pool(sequence).shape == (384,)
    assert statistical_pool(sequence).shape == (1152,)
    assert temporal_pyramid_pool(sequence).shape == (2688,)


def test_temporal_pyramid_bin_order_is_global_halves_then_quarters() -> None:
    sequence = np.arange(8, dtype=np.float32)[:, None]
    pooled = temporal_pyramid_pool(sequence)
    np.testing.assert_allclose(pooled, [3.5, 1.5, 5.5, 0.5, 2.5, 4.5, 6.5])


def test_sequence_resampling_preserves_endpoints_and_limit() -> None:
    sequence = np.arange(200, dtype=np.float32)[:, None]
    resampled = resample_sequence(sequence, 128)
    assert resampled.shape == (128, 1)
    assert resampled[0, 0] == 0
    assert resampled[-1, 0] == 199

