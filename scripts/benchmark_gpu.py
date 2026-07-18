"""Benchmark CPU versus CUDA LuMamba extraction and exact RBF-PELT on one recording."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zarr

from neurostate.data.manifests import read_manifest
from neurostate.data.preprocessing import channelwise_zscore
from neurostate.embeddings.extract import ExtractionConfig, extract_recording
from neurostate.models.checkpoint import CHECKPOINT_FILENAME
from neurostate.models.lumamba_adapter import LuMambaAdapter
from neurostate.paths import ARTIFACT_ROOT
from neurostate.schemas import RecordingRecord
from neurostate.segmentation.pelt import EfficientPelt, SummedAreaRbfCost


def _timed_extraction(
    recording: RecordingRecord,
    processed_root: Path,
    output_root: Path,
    upstream: Path,
    checkpoint: Path,
    device: str,
    batch_size: int,
) -> tuple[Path, float]:
    adapter = LuMambaAdapter(upstream, checkpoint, capture_attention=False)
    if device == "cuda":
        signal = np.load(processed_root / recording.recording_id / "signal_uv.npy", mmap_mode="r")
        locations = np.load(processed_root / recording.recording_id / "channel_locations.npy")
        warm_signal = torch.as_tensor(
            channelwise_zscore(np.asarray(signal[:, :1280])), dtype=torch.float32, device=device
        ).unsqueeze(0)
        warm_locations = torch.as_tensor(locations, dtype=torch.float32, device=device).unsqueeze(0)
        adapter.to(device).encode(warm_signal, warm_locations)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    path = extract_recording(
        recording,
        processed_root,
        output_root,
        adapter,
        checkpoint,
        ExtractionConfig(batch_size=batch_size),
        device=device,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    return path, time.perf_counter() - started


def _compare_trajectories(cpu_path: Path, gpu_path: Path) -> dict[str, Any]:
    cpu = np.asarray(zarr.open_group(str(cpu_path), mode="r")["latent_final"], dtype=np.float32)
    gpu = np.asarray(zarr.open_group(str(gpu_path), mode="r")["latent_final"], dtype=np.float32)
    difference = np.abs(cpu - gpu)
    return {
        "shape": list(cpu.shape),
        "max_abs_error": float(difference.max()),
        "mean_abs_error": float(difference.mean()),
        "allclose_rtol_1e-3_atol_1e-3": bool(np.allclose(cpu, gpu, rtol=1e-3, atol=1e-3)),
    }


def _benchmark_rbf(values: np.ndarray, minimum: int, penalty: float) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    costs: dict[str, SummedAreaRbfCost] = {}
    boundaries: dict[str, list[int]] = {}
    for device in ("cpu", "cuda"):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        cost = SummedAreaRbfCost(device=device)
        started = time.perf_counter()
        predicted = (
            EfficientPelt(custom_cost=cost, min_size=minimum, jump=1)
            .fit(values)
            .predict(pen=penalty)
        )
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        costs[device] = cost
        boundaries[device] = predicted
        outputs[device] = {
            "seconds": elapsed,
            "boundary_count": len(predicted) - 1,
            "peak_gpu_memory_mb": (
                torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0
            ),
        }
    rng = np.random.default_rng(42)
    errors: list[float] = []
    for _ in range(100):
        start = int(rng.integers(0, len(values) - minimum))
        end = int(rng.integers(start + minimum, len(values) + 1))
        errors.append(abs(costs["cpu"].error(start, end) - costs["cuda"].error(start, end)))
    outputs["speedup"] = outputs["cpu"]["seconds"] / outputs["cuda"]["seconds"]
    outputs["boundaries_identical"] = boundaries["cpu"] == boundaries["cuda"]
    outputs["maximum_segment_cost_abs_error"] = max(errors)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording-id", default="chb01_03")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rbf-patches", type=int, default=11_520)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment")

    manifest_root = ARTIFACT_ROOT / "manifests" / "chbmit_gate"
    recordings = read_manifest(manifest_root / "recordings.parquet", RecordingRecord)
    recording = next(item for item in recordings if item.recording_id == args.recording_id)
    processed_root = ARTIFACT_ROOT / "processed" / "chbmit_gate"
    checkpoint = ARTIFACT_ROOT / "checkpoints" / "lumamba" / CHECKPOINT_FILENAME
    upstream = Path(__file__).resolve().parents[1] / "third_party" / "BioFoundation"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_root = ARTIFACT_ROOT / "reports" / "gpu_benchmark" / stamp

    paths: dict[str, Path] = {}
    extraction: dict[str, Any] = {}
    for device in ("cpu", "cuda"):
        path, elapsed = _timed_extraction(
            recording,
            processed_root,
            output_root / "extraction" / device,
            upstream,
            checkpoint,
            device,
            args.batch_size,
        )
        paths[device] = path
        extraction[device] = {"seconds": elapsed}
        if device == "cuda":
            extraction[device]["peak_gpu_memory_mb"] = (
                torch.cuda.max_memory_allocated() / 1024**2
            )
    extraction["speedup"] = extraction["cpu"]["seconds"] / extraction["cuda"]["seconds"]
    extraction["parity"] = _compare_trajectories(paths["cpu"], paths["cuda"])

    source_path = (
        ARTIFACT_ROOT
        / "embeddings"
        / "chbmit_gate"
        / recording.recording_id
        / "trajectory.zarr"
    )
    source_group = zarr.open_group(str(source_path), mode="r")
    latent = np.asarray(source_group["latent_pca"], dtype=np.float32)
    quality = np.asarray(source_group["quality_scores"])
    valid = np.isfinite(latent).all(axis=1) & np.isfinite(quality) & (quality > 0)
    valid_values = latent[valid][: args.rbf_patches]
    minimum = 13
    rbf = _benchmark_rbf(valid_values, minimum, 4.0 * math.log(len(valid_values)))

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "recording_id": recording.recording_id,
        "batch_size": args.batch_size,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "extraction": extraction,
        "rbf_exact_pelt": {"patches": len(valid_values), **rbf},
    }
    output_root.mkdir(parents=True, exist_ok=True)
    report_path = output_root / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({**report, "report_path": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
