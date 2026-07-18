from pathlib import Path

from neurostate.data.manifests import read_manifest, write_manifest
from neurostate.schemas import EpisodeRecord


def test_nullable_parquet_fields_round_trip_as_none(tmp_path: Path) -> None:
    record = EpisodeRecord(
        episode_id="recording:0-10",
        recording_id="recording",
        subject_id="subject",
        start_patch=0,
        end_patch=10,
        start_seconds=0,
        end_seconds=1.5625,
        duration_seconds=1.5625,
        cluster_id=None,
        quality_score=1,
        vector_store_index=0,
        dominant_evaluation_label=None,
        label_overlap_fraction=None,
        previous_episode_id=None,
        next_episode_id=None,
    )
    path = tmp_path / "episodes.parquet"
    write_manifest([record], path)
    assert read_manifest(path, EpisodeRecord) == [record]

