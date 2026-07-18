"""Construct discovered episodes and persist all representation contracts."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import zarr

from neurostate.data.manifests import read_manifest, write_manifest
from neurostate.embeddings.pooling import (
    mean_pool,
    resample_sequence,
    statistical_pool,
    temporal_pyramid_pool,
)
from neurostate.pipeline_state import check_or_refuse_reuse, write_completion_marker
from neurostate.reproducibility import sha256_file
from neurostate.schemas import BoundaryRecord, EpisodeRecord, RecordingRecord


def build_episodes(
    recordings_path: Path,
    trajectory_root: Path,
    segmentation_root: Path,
    output_root: Path,
    *,
    samples_per_second: float = 6.4,
) -> list[EpisodeRecord]:
    recordings = read_manifest(recordings_path, RecordingRecord)
    payload = {"samples_per_second": samples_per_second}
    input_paths = [recordings_path]
    for recording in recordings:
        for path in (
            trajectory_root / recording.recording_id / ".extract.complete.json",
            segmentation_root / recording.recording_id / ".segment.complete.json",
        ):
            if path.exists():
                input_paths.append(path)
    input_hashes = {str(path.resolve()): sha256_file(path) for path in input_paths}
    outputs = [
        output_root / "episodes.parquet",
        output_root / "mean_384.npy",
        output_root / "statistical_1152.npy",
        output_root / "temporal_pyramid_2688.npy",
        output_root / "sequences.zarr",
    ]
    if check_or_refuse_reuse(output_root, "build-episodes", payload, input_hashes):
        return read_manifest(output_root / "episodes.parquet", EpisodeRecord)
    episodes: list[EpisodeRecord] = []
    mean_vectors: list[np.ndarray] = []
    statistical_vectors: list[np.ndarray] = []
    pyramid_vectors: list[np.ndarray] = []
    sequence_values: list[np.ndarray] = []
    sequence_offsets = [0]
    for recording in recordings:
        boundary_path = segmentation_root / recording.recording_id / "boundaries.parquet"
        trajectory_path = trajectory_root / recording.recording_id / "trajectory.zarr"
        if not boundary_path.exists() or not trajectory_path.exists():
            continue
        boundaries = read_manifest(boundary_path, BoundaryRecord)
        group = zarr.open_group(str(trajectory_path), mode="r")
        raw = np.asarray(group["latent_final"], dtype=np.float32)
        reduced = np.asarray(group["latent_pca"], dtype=np.float32)
        quality = np.asarray(group["quality_scores"], dtype=np.float32)
        points = [0, *[item.patch_index for item in boundaries], len(raw)]
        recording_episode_ids = [
            f"{recording.recording_id}:{start}-{end}"
            for start, end in pairwise(points)
        ]
        for local_index, (start, end) in enumerate(pairwise(points)):
            store_index = len(episodes)
            episode_id = recording_episode_ids[local_index]
            sequence = raw[start:end]
            sequence32 = resample_sequence(reduced[start:end, :32], 128)
            episodes.append(
                EpisodeRecord(
                    episode_id=episode_id,
                    recording_id=recording.recording_id,
                    subject_id=recording.subject_id,
                    start_patch=start,
                    end_patch=end,
                    start_seconds=start / samples_per_second,
                    end_seconds=end / samples_per_second,
                    duration_seconds=(end - start) / samples_per_second,
                    cluster_id=None,
                    quality_score=float(quality[start:end].mean()),
                    vector_store_index=store_index,
                    dominant_evaluation_label=None,
                    label_overlap_fraction=None,
                    previous_episode_id=(
                        recording_episode_ids[local_index - 1] if local_index > 0 else None
                    ),
                    next_episode_id=(
                        recording_episode_ids[local_index + 1]
                        if local_index + 1 < len(recording_episode_ids)
                        else None
                    ),
                )
            )
            mean_vectors.append(mean_pool(sequence))
            statistical_vectors.append(statistical_pool(sequence))
            pyramid_vectors.append(temporal_pyramid_pool(sequence))
            sequence_values.append(sequence32)
            sequence_offsets.append(sequence_offsets[-1] + len(sequence32))
    if not episodes:
        raise ValueError("no segmented trajectories are available to build episodes")
    output_root.mkdir(parents=True, exist_ok=True)
    write_manifest(episodes, output_root / "episodes.parquet")
    np.save(output_root / "mean_384.npy", np.stack(mean_vectors), allow_pickle=False)
    np.save(output_root / "statistical_1152.npy", np.stack(statistical_vectors), allow_pickle=False)
    np.save(
        output_root / "temporal_pyramid_2688.npy",
        np.stack(pyramid_vectors),
        allow_pickle=False,
    )
    sequences = zarr.open_group(str(output_root / "sequences.zarr"), mode="w")
    sequences.create_dataset("values", data=np.concatenate(sequence_values), chunks=(2048, 32))
    sequences.create_dataset("offsets", data=np.asarray(sequence_offsets, dtype=np.int64))
    write_completion_marker(
        output_root, "build-episodes", payload, input_hashes, outputs
    )
    return episodes
