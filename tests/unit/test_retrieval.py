from __future__ import annotations

from neurostate.evaluation.retrieval import ranking_metrics
from neurostate.retrieval.service import RetrievalFilters, RetrievalService
from neurostate.schemas import EpisodeRecord, RecordingRecord


def _episode(
    identifier: str, subject: str, recording: str, duration: float = 10.0
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=identifier,
        recording_id=recording,
        subject_id=subject,
        start_patch=0,
        end_patch=64,
        start_seconds=0,
        end_seconds=duration,
        duration_seconds=duration,
        cluster_id=None,
        quality_score=1.0,
        vector_store_index=0,
        dominant_evaluation_label=None,
        label_overlap_fraction=None,
        previous_episode_id=None,
        next_episode_id=None,
    )


def _recording(identifier: str, subject: str, dataset: str = "chbmit") -> RecordingRecord:
    return RecordingRecord(
        dataset=dataset,
        recording_id=identifier,
        subject_id=subject,
        session_id=identifier,
        edf_path="x.edf",
        duration_seconds=100,
        original_sfreq=256,
        processed_sfreq=256,
        channel_names=["A-B"],
        channel_count=1,
        montage_type="bipolar",
        annotation_path=None,
        has_seizure=False,
        split="train",
        file_sha256="0" * 64,
    )


def test_subject_exclusion_and_duration_filters() -> None:
    service = object.__new__(RetrievalService)
    service.recordings = {
        "r1": _recording("r1", "s1"),
        "r2": _recording("r2", "s1"),
        "r3": _recording("r3", "s2"),
    }
    query = _episode("q", "s1", "r1")
    assert not service._allowed(query, _episode("same-subject", "s1", "r2"), RetrievalFilters())
    assert service._allowed(query, _episode("other", "s2", "r3"), RetrievalFilters())
    assert not service._allowed(query, _episode("long", "s2", "r3", 50), RetrievalFilters())


def test_ranking_metrics_perfect_order() -> None:
    metrics = ranking_metrics([True, True, False], total_relevant=2)
    assert metrics["ap_at_20"] == 1.0
    assert metrics["recall_at_5"] == 1.0
    assert metrics["reciprocal_rank"] == 1.0
