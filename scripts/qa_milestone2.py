"""Run and record the real one-hour Milestone 2 acceptance checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr

from neurostate.data.manifests import read_manifest
from neurostate.embeddings.extract import ExtractionConfig, extract_manifest
from neurostate.models.checkpoint import CHECKPOINT_FILENAME
from neurostate.paths import ARTIFACT_ROOT
from neurostate.schemas import RecordingRecord


def main() -> None:
    manifest_root = ARTIFACT_ROOT / "manifests" / "chbmit"
    processed_root = ARTIFACT_ROOT / "processed" / "chbmit"
    primary_root = ARTIFACT_ROOT / "embeddings" / "chbmit"
    repeat_root = ARTIFACT_ROOT / "embeddings_repro" / "chbmit"
    checkpoint = ARTIFACT_ROOT / "checkpoints" / "lumamba" / CHECKPOINT_FILENAME
    repo_root = Path(__file__).resolve().parents[1]
    recordings = read_manifest(manifest_root / "recordings.parquet", RecordingRecord)
    recording = recordings[0]
    config = ExtractionConfig(batch_size=64)
    repeated = extract_manifest(
        manifest_root / "recordings.parquet",
        processed_root,
        repeat_root,
        repo_root / "third_party" / "BioFoundation",
        checkpoint,
        config,
        limit=1,
    )[0]
    primary_path = primary_root / recording.recording_id / "trajectory.zarr"
    primary = zarr.open_group(str(primary_path), mode="r")
    repeat = zarr.open_group(str(repeated), mode="r")
    primary_latent = np.asarray(primary["latent_final"])
    repeat_latent = np.asarray(repeat["latent_final"])
    timestamps = np.asarray(primary["patch_timestamps"])
    weights = np.asarray(primary["overlap_weights"])
    raw_signal = np.load(processed_root / recording.recording_id / "signal_uv.npy", mmap_mode="r")
    expected_patches = raw_signal.shape[-1] // 40
    reducer_metadata = json.loads(
        (
            ARTIFACT_ROOT
            / "embeddings"
            / "reducers"
            / "chbmit"
            / "pca_64"
            / "metadata.json"
        ).read_text(encoding="utf-8")
    )
    summary = {
        "recording_id": recording.recording_id,
        "raw_samples": raw_signal.shape[-1],
        "expected_patches": expected_patches,
        "latent_shape": list(primary_latent.shape),
        "pca_shape": list(primary["latent_pca"].shape),
        "finite": bool(np.isfinite(primary_latent).all()),
        "minimum_overlap_weight": float(weights.min()),
        "maximum_overlap_weight": float(weights.max()),
        "first_timestamp": float(timestamps[0]),
        "last_timestamp": float(timestamps[-1]),
        "expected_last_timestamp": (expected_patches - 1) * 40 / 256,
        "repeat_bitwise_equal": bool(np.array_equal(primary_latent, repeat_latent)),
        "reducer_train_subjects": reducer_metadata["train_subjects"],
        "reducer_sample_count": reducer_metadata["sample_count"],
    }
    if primary_latent.shape != (expected_patches, 384):
        raise AssertionError("stitched trajectory shape does not cover the recording patch grid")
    if not summary["repeat_bitwise_equal"]:
        raise AssertionError("repeated real-checkpoint extraction is not bitwise deterministic")
    if not np.allclose(timestamps, np.arange(expected_patches) * 40 / 256):
        raise AssertionError("patch timestamps do not map to the raw EEG sample grid")
    output_root = ARTIFACT_ROOT / "reports" / "milestone2_qa"
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / "summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

