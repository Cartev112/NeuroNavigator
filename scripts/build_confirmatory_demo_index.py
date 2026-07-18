"""Build the compact 10-second fixed-window gallery used by the Streamlit demo."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import zarr
from sklearn.preprocessing import normalize

from neurostate.data.manifests import read_manifest
from neurostate.embeddings.pooling import temporal_pyramid_pool
from neurostate.evaluation.fixed_windows import fixed_window_bounds, ictal_overlap_fraction
from neurostate.paths import ARTIFACT_ROOT
from neurostate.schemas import EventRecord, RecordingRecord


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    dataset = "chbmit_confirmatory"
    duration_seconds = 10
    manifest_root = ARTIFACT_ROOT / "manifests" / dataset
    trajectory_root = ARTIFACT_ROOT / "embeddings" / dataset
    report_root = ARTIFACT_ROOT / "reports" / "confirmatory_fixed_windows"
    transform_root = report_root / f"{duration_seconds}s_transform"
    output_root = ARTIFACT_ROOT / "ui" / dataset / f"{duration_seconds}s"
    vector_path = output_root / "vectors.npy"
    window_path = output_root / "windows.parquet"
    metadata_path = output_root / "metadata.json"
    if any(path.exists() for path in (vector_path, window_path, metadata_path)):
        raise FileExistsError(f"refusing to overwrite existing demo index in {output_root}")

    recordings = read_manifest(manifest_root / "recordings.parquet", RecordingRecord)
    events = read_manifest(manifest_root / "events.parquet", EventRecord)
    events_by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_recording[event.recording_id].append(event)
    scaler = joblib.load(transform_root / "standard_scaler.joblib")
    pca = joblib.load(transform_root / "pca.joblib")

    rows: list[dict[str, object]] = []
    vector_chunks: list[np.ndarray] = []
    for recording in recordings:
        group = zarr.open_group(
            str(trajectory_root / recording.recording_id / "trajectory.zarr"),
            mode="r",
        )
        raw = np.asarray(group["latent_final"], dtype=np.float32)
        timestamps = np.asarray(group["patch_timestamps"], dtype=np.float64)
        samples_per_second = len(raw) / recording.duration_seconds
        window_samples = max(1, round(duration_seconds * samples_per_second))
        stride_samples = max(1, round(0.5 * duration_seconds * samples_per_second))
        timestamp_step = float(np.median(np.diff(timestamps)))
        bounds = fixed_window_bounds(len(raw), window_samples, stride_samples)
        pooled = np.stack(
            [temporal_pyramid_pool(raw[start:end]) for start, end in bounds]
        )
        vector_chunks.append(
            normalize(pca.transform(scaler.transform(pooled))).astype(np.float32)
        )
        for start, end in bounds:
            start_seconds = float(timestamps[start])
            end_seconds = float(timestamps[end - 1] + timestamp_step)
            rows.append(
                {
                    "window_id": f"{recording.recording_id}:{start}-{end}",
                    "recording_id": recording.recording_id,
                    "subject_id": recording.subject_id,
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                    "ictal_fraction": ictal_overlap_fraction(
                        start_seconds,
                        end_seconds,
                        events_by_recording[recording.recording_id],
                    ),
                }
            )
        del raw, timestamps, pooled, group

    vectors = np.concatenate(vector_chunks, axis=0)
    windows = pd.DataFrame(rows)
    if len(vectors) != len(windows):
        raise RuntimeError("demo index vector and metadata counts differ")
    output_root.mkdir(parents=True, exist_ok=True)
    np.save(vector_path, vectors)
    windows.to_parquet(window_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "window_seconds": duration_seconds,
                "stride_fraction": 0.5,
                "window_count": len(windows),
                "vector_dimensions": vectors.shape[1],
                "primary_method": "exact_inner_product_vector",
                "same_subject_excluded": True,
                "fit_scope": "development_train_subjects_only",
                "source_report": str(
                    report_root / "confirmatory_fixed_window_report.json"
                ),
                "source_report_sha256": _sha256(
                    report_root / "confirmatory_fixed_window_report.json"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_root": str(output_root),
                "windows": len(windows),
                "vector_shape": list(vectors.shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
