"""Zarr trajectory persistence with explicit arrays and attributes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr
from numcodecs import Blosc

from neurostate.embeddings.stitch import StitchedTrajectory


def write_trajectory(
    path: Path,
    trajectory: StitchedTrajectory,
    *,
    recording_id: str,
    source_sampling_rate: float,
    patch_samples: int = 40,
    chunk_patches: int = 2048,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    group = zarr.open_group(str(path), mode="w")
    compressor = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    feature_chunks = (min(chunk_patches, len(trajectory.latent)), trajectory.latent.shape[1])
    group.create_dataset(
        "latent_final",
        data=trajectory.latent.astype(np.float16),
        chunks=feature_chunks,
        compressor=compressor,
        overwrite=True,
    )
    for name, data in (
        ("patch_timestamps", trajectory.patch_timestamps),
        ("overlap_weights", trajectory.overlap_weights),
        ("quality_scores", trajectory.quality_scores),
        ("local_rms_uv", trajectory.local_rms_uv),
        ("local_line_length_uv", trajectory.local_line_length_uv),
    ):
        group.create_dataset(
            name,
            data=data,
            chunks=(min(chunk_patches, len(data)),),
            compressor=compressor,
            overwrite=True,
        )
    group.attrs.update(
        recording_id=recording_id,
        source_sampling_rate=source_sampling_rate,
        patch_samples=patch_samples,
        latent_samples_per_second=source_sampling_rate / patch_samples,
        storage_dtype="float16",
    )
    return path


def open_trajectory(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode)

