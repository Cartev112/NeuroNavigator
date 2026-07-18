from __future__ import annotations

import numpy as np

from neurostate.evaluation.retrieval_gate import (
    _matched_random_metrics,
    build_matched_oracle_intervals,
)
from neurostate.schemas import EventRecord, RecordingRecord


def _recording(identifier: str, subject: str, *, seizure: bool) -> RecordingRecord:
    return RecordingRecord(
        dataset="test",
        recording_id=identifier,
        subject_id=subject,
        session_id=identifier,
        edf_path=f"{identifier}.edf",
        duration_seconds=1000,
        original_sfreq=256,
        processed_sfreq=256,
        channel_names=["A-B"],
        channel_count=1,
        montage_type="bipolar",
        annotation_path=None,
        has_seizure=seizure,
        split="train",
        file_sha256="0" * 64,
    )


def test_oracle_controls_are_deterministic_and_duration_matched() -> None:
    recordings = [
        _recording("seizure", "s1", seizure=True),
        _recording("background", "s1", seizure=False),
    ]
    events = [
        EventRecord(
            event_id="event-1",
            recording_id="seizure",
            subject_id="s1",
            event_type="seizure",
            start_seconds=100,
            end_seconds=140,
            source_annotation="test",
            confidence=1,
        )
    ]
    intervals = build_matched_oracle_intervals(recordings, events)
    assert len(intervals) == 2
    assert intervals[0].label == "seizure"
    assert intervals[1].label == "non_seizure"
    assert intervals[0].duration_seconds == intervals[1].duration_seconds == 40
    assert intervals[1].recording_id == "background"


def test_matched_random_baseline_is_deterministic() -> None:
    relevance = np.asarray([True, False, True, False, True, False])
    first = _matched_random_metrics(relevance, 3, k=6, iterations=100, seed=42)
    second = _matched_random_metrics(relevance, 3, k=6, iterations=100, seed=42)
    assert first == second
    assert 0 < first["ap_at_20"] < 1
