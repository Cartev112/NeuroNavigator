import numpy as np
import pytest

from neurostate.data.preprocessing import (
    PreprocessingConfig,
    aligned_window_starts,
    channelwise_zscore,
    iter_windows,
    preprocess_array,
)

CHANNELS = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
]


def test_window_alignment_uses_patch_compatible_global_grid() -> None:
    starts = aligned_window_starts(2560)
    assert starts == [0, 320, 640, 960, 1280]
    assert all(start % 40 == 0 for start in starts)


def test_preprocessing_configuration_rejects_misaligned_stride() -> None:
    with pytest.raises(ValueError, match="stride_samples"):
        PreprocessingConfig(stride_samples=321)


def test_channelwise_normalization() -> None:
    signal = np.array([[1.0, 2.0, 3.0], [10.0, 12.0, 14.0]])
    normalized = channelwise_zscore(signal)
    np.testing.assert_allclose(normalized.mean(axis=1), 0.0, atol=1e-7)
    np.testing.assert_allclose(normalized.std(axis=1), 1.0, atol=1e-6)


def test_synthetic_recording_preprocesses_and_windows_without_channel_loss() -> None:
    rng = np.random.default_rng(42)
    signal_volts = rng.normal(0, 20e-6, size=(8, 2560))
    recording = preprocess_array(signal_volts, CHANNELS, 256.0)
    assert recording.signal_uv.shape == (8, 2560)
    assert recording.channel_names == tuple(CHANNELS)
    assert recording.channel_locations.shape == (8, 3)
    assert recording.duplicate_channels == ()
    windows = iter_windows(recording)
    assert len(windows) == 5
    assert windows[0].signal_zscored.shape == (8, 1280)
    assert np.isfinite(windows[0].signal_zscored).all()


def test_unresolved_channels_are_reported_before_minimum_channel_failure() -> None:
    signal = np.zeros((8, 2560))
    names = [*CHANNELS[:7], "FP1-UNKNOWN"]
    with pytest.raises(ValueError, match=r"excluded=.*FP1-UNKNOWN"):
        preprocess_array(signal, names, 256.0)
