import numpy as np

from neurostate.data.quality import QualityThresholds, assess_window_quality


def test_quality_flags_nonfinite_flat_and_insufficient_channels() -> None:
    signal = np.zeros((8, 1280))
    signal[0, 0] = np.nan
    result = assess_window_quality(signal, 256.0)
    assert not result.is_valid
    assert "nonfinite_data" in result.invalid_reasons
    assert "insufficient_valid_channels" in result.invalid_reasons
    assert "over_half_flat_channels" in result.invalid_reasons


def test_quality_score_and_clipping_are_bounded() -> None:
    rng = np.random.default_rng(7)
    signal = rng.normal(0, 20, size=(8, 1280))
    signal[:, :10] = 1000
    result = assess_window_quality(signal, 256.0, QualityThresholds(min_channels=8))
    assert 0.0 <= result.quality_score <= 1.0
    assert result.clipped_fraction > 0
    assert result.valid_channel_count == 8

