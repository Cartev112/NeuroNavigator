"""Bounded interval loaders shared by Streamlit and FastAPI."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import zarr

from neurostate.data.manifests import read_manifest
from neurostate.paths import ARTIFACT_ROOT
from neurostate.schemas import BoundaryRecord, EpisodeRecord, EventRecord


def recording_timeline(
    recording_id: str,
    *,
    start_seconds: float,
    end_seconds: float,
    max_points: int = 2000,
    dataset: str = "chbmit",
) -> dict[str, Any]:
    """Load and decimate only the requested raw interval."""
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("timeline range is invalid")
    processed = ARTIFACT_ROOT / "processed" / dataset / recording_id
    metadata_path = processed / "metadata.json"
    signal_path = processed / "signal_uv.npy"
    if not metadata_path.exists() or not signal_path.exists():
        raise FileNotFoundError(f"processed recording is unavailable: {recording_id}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sampling_rate = float(metadata["sampling_rate"])
    signal = np.load(signal_path, mmap_mode="r")
    start_sample = max(0, round(start_seconds * sampling_rate))
    end_sample = min(signal.shape[1], round(end_seconds * sampling_rate))
    step = max(1, int(np.ceil((end_sample - start_sample) / max_points)))
    sample_indices = np.arange(start_sample, end_sample, step)
    raw = np.asarray(signal[:, sample_indices], dtype=np.float32)

    manifest_root = ARTIFACT_ROOT / "manifests" / dataset
    events = [
        item.model_dump(mode="json")
        for item in read_manifest(manifest_root / "events.parquet", EventRecord)
        if item.recording_id == recording_id
        and item.end_seconds >= start_seconds
        and item.start_seconds <= end_seconds
    ]
    episode_path = ARTIFACT_ROOT / "episodes" / dataset / "episodes.parquet"
    episodes = (
        [
            item.model_dump(mode="json")
            for item in read_manifest(episode_path, EpisodeRecord)
            if item.recording_id == recording_id
            and item.end_seconds >= start_seconds
            and item.start_seconds <= end_seconds
        ]
        if episode_path.exists()
        else []
    )
    boundary_path = ARTIFACT_ROOT / "segmentation" / dataset / recording_id / "boundaries.parquet"
    boundaries = (
        [
            item.model_dump(mode="json")
            for item in read_manifest(boundary_path, BoundaryRecord)
            if start_seconds <= item.time_seconds <= end_seconds
        ]
        if boundary_path.exists()
        else []
    )
    trajectory_path = ARTIFACT_ROOT / "embeddings" / dataset / recording_id / "trajectory.zarr"
    trajectory = zarr.open_group(str(trajectory_path), mode="r")
    patch_times = np.asarray(trajectory["patch_timestamps"])
    patch_selection = (patch_times >= start_seconds) & (patch_times <= end_seconds)
    return {
        "recording_id": recording_id,
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "sampling_rate": sampling_rate,
        "decimation": step,
        "channel_names": metadata["channel_names"],
        "times_seconds": (sample_indices / sampling_rate).tolist(),
        "signal_uv": raw.tolist(),
        "events": events,
        "episodes": episodes,
        "boundaries": boundaries,
        "patch_times_seconds": patch_times[patch_selection].tolist(),
        "quality_scores": np.asarray(trajectory["quality_scores"])[patch_selection].tolist(),
    }
