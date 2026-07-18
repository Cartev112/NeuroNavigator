"""Train-subject-only StandardScaler and incremental PCA reduction."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import zarr
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler

from neurostate.data.manifests import read_manifest
from neurostate.pipeline_state import check_or_refuse_reuse, write_completion_marker
from neurostate.reproducibility import configuration_hash, sha256_file
from neurostate.schemas import RecordingRecord


@dataclass(frozen=True)
class ReductionConfig:
    dimensions: int = 64
    max_patches: int = 1_000_000
    fit_batch_size: int = 8192
    seed: int = 42


DEFAULT_REDUCTION_CONFIG = ReductionConfig()


def _trajectory_path(root: Path, recording_id: str) -> Path:
    return root / recording_id / "trajectory.zarr"


def fit_reducer(
    recordings_path: Path,
    trajectory_root: Path,
    output_root: Path,
    config: ReductionConfig = DEFAULT_REDUCTION_CONFIG,
) -> tuple[Path, Path]:
    recordings = [
        recording
        for recording in read_manifest(recordings_path, RecordingRecord)
        if recording.split == "train"
        and _trajectory_path(trajectory_root, recording.recording_id).exists()
    ]
    if not recordings:
        raise ValueError("no training-subject trajectories are available")
    trajectories = [_trajectory_path(trajectory_root, item.recording_id) for item in recordings]
    input_hashes = {
        str(path.resolve()): configuration_hash(dict(zarr.open_group(str(path), mode="r").attrs))
        for path in trajectories
    }
    payload = {
        "config": asdict(config),
        "train_subjects": sorted({recording.subject_id for recording in recordings}),
    }
    scaler_path = output_root / "standard_scaler.joblib"
    pca_path = output_root / "pca.joblib"
    metadata_path = output_root / "metadata.json"
    if check_or_refuse_reuse(output_root, "fit-reducer", payload, input_hashes):
        return scaler_path, pca_path

    counts = [len(zarr.open_group(str(path), mode="r")["latent_final"]) for path in trajectories]
    total = sum(counts)
    sample_count = min(config.max_patches, total)
    if sample_count < config.dimensions:
        raise ValueError("not enough training patches for requested PCA dimensionality")
    rng = np.random.default_rng(config.seed)
    selected = np.sort(rng.choice(total, size=sample_count, replace=False))
    output_root.mkdir(parents=True, exist_ok=True)
    sample_path = output_root / "pca_samples.float32.mmap"
    samples = np.memmap(sample_path, mode="w+", dtype=np.float32, shape=(sample_count, 384))
    global_offset = 0
    sample_offset = 0
    for path, count in zip(trajectories, counts, strict=True):
        mask = (selected >= global_offset) & (selected < global_offset + count)
        local = selected[mask] - global_offset
        if len(local):
            group = zarr.open_group(str(path), mode="r")
            values = np.asarray(
                group["latent_final"].get_orthogonal_selection((local, slice(None)))
            )
            samples[sample_offset : sample_offset + len(local)] = values
            sample_offset += len(local)
        global_offset += count
    samples.flush()

    scaler = StandardScaler()
    for start in range(0, sample_count, config.fit_batch_size):
        scaler.partial_fit(np.asarray(samples[start : start + config.fit_batch_size]))
    pca = IncrementalPCA(n_components=config.dimensions, batch_size=config.fit_batch_size)
    # Keep the last partial batch large enough for IncrementalPCA.
    starts = list(range(0, sample_count, config.fit_batch_size))
    if len(starts) > 1 and sample_count - starts[-1] < config.dimensions:
        starts.pop()
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else sample_count
        pca.partial_fit(scaler.transform(np.asarray(samples[start:end])))
    joblib.dump(scaler, scaler_path)
    joblib.dump(pca, pca_path)
    metadata = {
        **payload,
        "sample_count": sample_count,
        "total_training_patches": total,
        "scaler_sha256": sha256_file(scaler_path),
        "pca_sha256": sha256_file(pca_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    del samples
    sample_path.unlink()
    write_completion_marker(
        output_root,
        "fit-reducer",
        payload,
        input_hashes,
        [scaler_path, pca_path, metadata_path],
    )
    return scaler_path, pca_path


def transform_trajectories(
    trajectory_root: Path,
    scaler_path: Path,
    pca_path: Path,
    *,
    chunk_size: int = 8192,
) -> list[Path]:
    scaler: StandardScaler = joblib.load(scaler_path)
    pca: IncrementalPCA = joblib.load(pca_path)
    scaler_hash = sha256_file(scaler_path)
    pca_hash = sha256_file(pca_path)
    outputs: list[Path] = []
    for path in sorted(trajectory_root.glob("*/trajectory.zarr")):
        group = zarr.open_group(str(path), mode="a")
        source = group["latent_final"]
        if "latent_pca" in group:
            previous_scaler = group.attrs.get("reducer_scaler_sha256")
            previous_pca = group.attrs.get("reducer_pca_sha256")
            if previous_scaler == scaler_hash and previous_pca == pca_hash:
                outputs.append(path)
                continue
            if previous_scaler is not None or previous_pca is not None:
                raise RuntimeError(
                    f"refusing to overwrite {path} with a mismatched fitted reducer"
                )
        reduced = group.require_dataset(
            "latent_pca",
            shape=(len(source), pca.n_components_),
            dtype="f2",
            chunks=(min(chunk_size, len(source)), pca.n_components_),
            overwrite=True,
        )
        for start in range(0, len(source), chunk_size):
            values = np.asarray(source[start : start + chunk_size], dtype=np.float32)
            reduced[start : start + chunk_size] = pca.transform(scaler.transform(values)).astype(
                np.float16
            )
        group.attrs["reducer_scaler_sha256"] = scaler_hash
        group.attrs["reducer_pca_sha256"] = pca_hash
        outputs.append(path)
    if not outputs:
        raise ValueError("no trajectories found to transform")
    return outputs
