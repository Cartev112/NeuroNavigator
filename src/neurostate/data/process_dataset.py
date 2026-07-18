"""Recording-level preprocessing persistence and window metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neurostate.data.manifests import read_manifest, write_manifest
from neurostate.data.preprocessing import PreprocessingConfig, iter_windows, preprocess_edf
from neurostate.pipeline_state import check_or_refuse_reuse, write_completion_marker
from neurostate.schemas import EventRecord, RecordingRecord, WindowRecord


def _overlaps_event(start: float, end: float, events: list[EventRecord]) -> bool:
    return any(start < event.end_seconds and end > event.start_seconds for event in events)


def preprocess_manifest(
    recordings_path: Path,
    events_path: Path,
    output_root: Path,
    config: PreprocessingConfig,
    *,
    limit: int | None = None,
) -> list[Path]:
    recordings = read_manifest(recordings_path, RecordingRecord)
    events = read_manifest(events_path, EventRecord)
    if limit is not None:
        recordings = recordings[:limit]
    events_by_recording: dict[str, list[EventRecord]] = {}
    for event in events:
        events_by_recording.setdefault(event.recording_id, []).append(event)

    completed: list[Path] = []
    for recording in recordings:
        target = output_root / recording.recording_id
        stage = "preprocess"
        config_payload = {
            "config": config.__dict__,
            "recording_id": recording.recording_id,
        }
        input_hashes = {recording.edf_path: recording.file_sha256}
        if check_or_refuse_reuse(target, stage, config_payload, input_hashes):
            completed.append(target)
            continue
        processed = preprocess_edf(
            Path(recording.edf_path), config, allowed_channels=recording.channel_names
        )
        target.mkdir(parents=True, exist_ok=True)
        signal_path = target / "signal_uv.npy"
        locations_path = target / "channel_locations.npy"
        metadata_path = target / "metadata.json"
        windows_path = target / "windows.parquet"
        np.save(signal_path, processed.signal_uv, allow_pickle=False)
        np.save(locations_path, processed.channel_locations, allow_pickle=False)
        metadata = {
            "recording_id": recording.recording_id,
            "subject_id": recording.subject_id,
            "sampling_rate": processed.sampling_rate,
            "channel_names": processed.channel_names,
            "duplicate_channels": processed.duplicate_channels,
            "channel_resolutions": [
                {
                    "original_name": item.original_name,
                    "canonical_name": item.canonical_name,
                    "coordinate": item.coordinate.tolist() if item.coordinate is not None else None,
                    "excluded_reason": item.excluded_reason,
                }
                for item in processed.resolutions
            ],
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        recording_events = events_by_recording.get(recording.recording_id, [])
        window_records: list[WindowRecord] = []
        for window in iter_windows(processed, config):
            start_seconds = window.start_sample / processed.sampling_rate
            end_seconds = window.end_sample / processed.sampling_rate
            window_records.append(
                WindowRecord(
                    window_id=f"{recording.recording_id}:{window.start_sample}",
                    recording_id=recording.recording_id,
                    subject_id=recording.subject_id,
                    start_sample=window.start_sample,
                    end_sample=window.end_sample,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    quality_score=window.quality.quality_score,
                    flat_channel_fraction=window.quality.flat_channel_fraction,
                    clipped_fraction=window.quality.clipped_fraction,
                    contains_annotation=_overlaps_event(
                        start_seconds, end_seconds, recording_events
                    ),
                    latent_store_index=None,
                )
            )
        write_manifest(window_records, windows_path)
        write_completion_marker(
            target,
            stage,
            config_payload,
            input_hashes,
            [signal_path, locations_path, metadata_path, windows_path],
        )
        completed.append(target)
    return completed
