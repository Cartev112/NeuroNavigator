import numpy as np
import pytest

from neurostate.embeddings.stitch import OverlapAddStitcher, sqrt_hann_weights


def test_sqrt_hann_weights_are_edge_tapered_and_never_zero() -> None:
    weights = sqrt_hann_weights(32, minimum=0.1)
    assert np.all(weights >= 0.1)
    assert weights[15] > weights[0]
    np.testing.assert_allclose(weights, weights[::-1])


def test_overlap_add_recovers_global_patch_indices_exactly() -> None:
    stitcher = OverlapAddStitcher(48, 2)
    for first_patch in (0, 8, 16):
        indices = np.arange(first_patch, first_patch + 32, dtype=np.float32)
        latent = np.stack([indices, indices], axis=1)
        stitcher.add(first_patch * 40, latent)
    trajectory = stitcher.finalize()
    expected = np.arange(48, dtype=np.float32)
    np.testing.assert_allclose(trajectory.latent[:, 0], expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(trajectory.latent[:, 1], expected, rtol=0, atol=1e-6)
    assert np.all(trajectory.overlap_weights > 0)


def test_patch_timestamps_map_to_absolute_raw_samples() -> None:
    stitcher = OverlapAddStitcher(32, 1, patch_samples=40, sampling_rate=256)
    stitcher.add(0, np.zeros((32, 1), dtype=np.float32))
    trajectory = stitcher.finalize()
    assert trajectory.patch_timestamps[0] == 0.0
    assert trajectory.patch_timestamps[1] == 40 / 256
    assert trajectory.patch_timestamps[-1] == 31 * 40 / 256


def test_misaligned_window_start_is_rejected() -> None:
    stitcher = OverlapAddStitcher(32, 1)
    with pytest.raises(ValueError, match="global patch grid"):
        stitcher.add(1, np.zeros((32, 1)))

