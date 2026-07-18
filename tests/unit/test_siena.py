from __future__ import annotations

from neurostate.data.montage import resolve_channels
from neurostate.data.siena import parse_siena_annotation


def test_siena_clock_annotations_become_recording_relative() -> None:
    text = """PN00
Data Sampling Rate: 512 Hz
Channel 1: Fp1
Channel 2: T3
Channel 33: EKG 1

Seizure n 1
File name: PN00-1.edf
Registration start time: 23.59.50
Registration end time: 00.10.00
Seizure start time: 00.00.10
Seizure end time: 00.00.30
"""
    channels, annotations = parse_siena_annotation(text)
    assert channels == ["FP1", "T7"]
    assert annotations[0].recording_id == "PN00-1"
    assert annotations[0].start_seconds == 20
    assert annotations[0].end_seconds == 40


def test_referential_channels_use_electrode_coordinates() -> None:
    resolutions = resolve_channels(["Fp1", "T3", "not-an-electrode"])
    assert resolutions[0].coordinate is not None
    assert resolutions[1].canonical_name == "T7"
    assert resolutions[1].coordinate is not None
    assert resolutions[2].coordinate is None
