"""Stable tabular contracts shared by every pipeline stage."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecordingRecord(StrictRecord):
    dataset: str
    recording_id: str
    subject_id: str
    session_id: str
    edf_path: str
    duration_seconds: float = Field(gt=0)
    original_sfreq: float = Field(gt=0)
    processed_sfreq: float = Field(gt=0)
    channel_names: list[str]
    channel_count: int = Field(ge=1)
    montage_type: str
    annotation_path: str | None
    has_seizure: bool
    split: str
    file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_channel_count(self) -> RecordingRecord:
        if self.channel_count != len(self.channel_names):
            raise ValueError("channel_count does not match channel_names")
        return self


class EventRecord(StrictRecord):
    event_id: str
    recording_id: str
    subject_id: str
    event_type: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    source_annotation: str
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_interval(self) -> EventRecord:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("event end_seconds must exceed start_seconds")
        return self


class WindowRecord(StrictRecord):
    window_id: str
    recording_id: str
    subject_id: str
    start_sample: int = Field(ge=0)
    end_sample: int = Field(gt=0)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    quality_score: float = Field(ge=0, le=1)
    flat_channel_fraction: float = Field(ge=0, le=1)
    clipped_fraction: float = Field(ge=0, le=1)
    contains_annotation: bool
    latent_store_index: int | None = Field(default=None, ge=0)


class EpisodeRecord(StrictRecord):
    episode_id: str
    recording_id: str
    subject_id: str
    start_patch: int = Field(ge=0)
    end_patch: int = Field(gt=0)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    duration_seconds: float = Field(gt=0)
    cluster_id: int | None
    quality_score: float = Field(ge=0, le=1)
    vector_store_index: int | None = Field(default=None, ge=0)
    dominant_evaluation_label: str | None
    label_overlap_fraction: float | None = Field(default=None, ge=0, le=1)
    previous_episode_id: str | None
    next_episode_id: str | None


class BoundaryRecord(StrictRecord):
    boundary_id: str
    recording_id: str
    subject_id: str
    patch_index: int = Field(gt=0)
    time_seconds: float = Field(gt=0)
    confidence: float
    local_change_score: float = Field(ge=0)
    context_change_score: float = Field(ge=0)
    forced_invalid_gap: bool = False

