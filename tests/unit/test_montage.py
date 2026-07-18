import numpy as np
import pytest

from neurostate.data.montage import (
    UnresolvedChannelError,
    bipolar_coordinate,
    normalize_channel_name,
    normalize_electrode_name,
    resolve_channels,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("EEG FP1-F7-REF", "FP1-F7"),
        ("eeg t3-t5-le", "T7-P7"),
        ("T4-T6-0", "T8-P8"),
        (" FP2 - F8 ", "FP2-F8"),
    ],
)
def test_channel_name_normalization(raw: str, expected: str) -> None:
    assert normalize_channel_name(raw) == expected


def test_legacy_aliases_are_modernized() -> None:
    assert normalize_electrode_name("T3") == "T7"
    assert normalize_electrode_name("T4") == "T8"
    assert normalize_electrode_name("T5") == "P7"
    assert normalize_electrode_name("T6") == "P8"


def test_bipolar_coordinate_is_order_independent_midpoint_but_name_preserves_polarity() -> None:
    positions = {
        "FP1": np.array([0.0, 2.0, 4.0]),
        "F7": np.array([2.0, 4.0, 6.0]),
    }
    np.testing.assert_allclose(bipolar_coordinate("FP1-F7", positions), [1.0, 3.0, 5.0])
    assert normalize_channel_name("F7-FP1") == "F7-FP1"


def test_unknown_endpoint_fails_explicitly_and_resolution_records_exclusion() -> None:
    with pytest.raises(UnresolvedChannelError, match="UNKNOWN"):
        bipolar_coordinate("FP1-UNKNOWN")
    resolution = resolve_channels(["FP1-F7", "FP1-UNKNOWN"])
    assert resolution[0].coordinate is not None
    assert resolution[1].coordinate is None
    assert "UNKNOWN" in (resolution[1].excluded_reason or "")


def test_common_reference_channel_uses_active_electrode_coordinate() -> None:
    positions = {"F7": np.array([1.0, 2.0, 3.0])}
    np.testing.assert_allclose(bipolar_coordinate("F7-CS2", positions), positions["F7"])
    resolved = resolve_channels(["F7-CS2"])
    assert resolved[0].coordinate is not None
