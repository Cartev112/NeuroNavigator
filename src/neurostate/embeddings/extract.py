"""Batched LuMamba extraction and recording-level overlap-add stitching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from neurostate.data.manifests import read_manifest
from neurostate.data.preprocessing import channelwise_zscore
from neurostate.data.quality import assess_window_quality
from neurostate.embeddings.stitch import OverlapAddStitcher
from neurostate.embeddings.storage import write_trajectory
from neurostate.models.lumamba_adapter import LuMambaAdapter
from neurostate.pipeline_state import check_or_refuse_reuse, write_completion_marker
from neurostate.reproducibility import seed_everything, sha256_file
from neurostate.schemas import RecordingRecord, WindowRecord


@dataclass(frozen=True)
class ExtractionConfig:
    batch_size: int = 16
    window_samples: int = 1280
    patch_samples: int = 40
    sampling_rate: int = 256
    minimum_stitch_weight: float = 0.1
    chunk_patches: int = 2048
    seed: int = 42


DEFAULT_EXTRACTION_CONFIG = ExtractionConfig()


def resolve_device(device: torch.device | str) -> torch.device:
    """Resolve an explicit device or select CUDA when ``auto`` is requested."""
    requested = str(device)
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    resolved = torch.device(requested)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch build cannot access it; "
            "install a CUDA-enabled PyTorch build"
        )
    return resolved


def extract_recording(
    recording: RecordingRecord,
    processed_root: Path,
    output_root: Path,
    adapter: LuMambaAdapter,
    checkpoint_path: Path,
    config: ExtractionConfig = DEFAULT_EXTRACTION_CONFIG,
    *,
    device: torch.device | str = "cpu",
) -> Path:
    source = processed_root / recording.recording_id
    target = output_root / recording.recording_id
    trajectory_path = target / "trajectory.zarr"
    signal_path = source / "signal_uv.npy"
    locations_path = source / "channel_locations.npy"
    windows_path = source / "windows.parquet"
    input_hashes = {
        str(signal_path.resolve()): sha256_file(signal_path),
        str(locations_path.resolve()): sha256_file(locations_path),
        str(checkpoint_path.resolve()): sha256_file(checkpoint_path),
    }
    model_device = resolve_device(device)
    payload = {
        "recording_id": recording.recording_id,
        "device_type": model_device.type,
        **asdict(config),
    }
    if check_or_refuse_reuse(target, "extract", payload, input_hashes):
        return trajectory_path

    seed_everything(config.seed)
    signal = np.load(signal_path, mmap_mode="r")
    locations = np.load(locations_path)
    windows = read_manifest(windows_path, WindowRecord)
    if not windows:
        raise ValueError(f"recording {recording.recording_id} has no complete windows")
    final_patch = windows[-1].start_sample // config.patch_samples + 32
    stitcher = OverlapAddStitcher(
        final_patch,
        384,
        patch_samples=config.patch_samples,
        sampling_rate=config.sampling_rate,
        minimum_weight=config.minimum_stitch_weight,
    )
    adapter.to(model_device)
    use_cuda = model_device.type == "cuda"
    for batch_start in range(0, len(windows), config.batch_size):
        batch_records = windows[batch_start : batch_start + config.batch_size]
        raw_windows = [
            np.asarray(signal[:, item.start_sample : item.end_sample]) for item in batch_records
        ]
        normalized = np.stack([channelwise_zscore(window) for window in raw_windows])
        model_signal = torch.as_tensor(normalized, dtype=torch.float32)
        model_locations = torch.as_tensor(locations, dtype=torch.float32).unsqueeze(0).expand(
            len(batch_records), -1, -1
        )
        if use_cuda:
            model_signal = model_signal.pin_memory()
            model_locations = model_locations.contiguous().pin_memory()
        model_signal = model_signal.to(model_device, non_blocking=use_cuda)
        model_locations = model_locations.to(model_device, non_blocking=use_cuda)
        output = adapter.encode(model_signal, model_locations).final.to(
            "cpu", non_blocking=use_cuda
        )
        if use_cuda:
            torch.cuda.synchronize(model_device)
        output_array = output.numpy()
        for item, latent, raw_window in zip(
            batch_records, output_array, raw_windows, strict=True
        ):
            quality = assess_window_quality(raw_window, config.sampling_rate)
            stitcher.add(
                item.start_sample,
                latent,
                quality_score=item.quality_score,
                local_rms_uv=float(np.nanmean(quality.rms_uv)),
                local_line_length_uv=float(np.nanmean(quality.line_length_uv)),
            )
    trajectory = stitcher.finalize()
    write_trajectory(
        trajectory_path,
        trajectory,
        recording_id=recording.recording_id,
        source_sampling_rate=config.sampling_rate,
        patch_samples=config.patch_samples,
        chunk_patches=config.chunk_patches,
    )
    write_completion_marker(target, "extract", payload, input_hashes, [trajectory_path])
    return trajectory_path


def extract_manifest(
    recordings_path: Path,
    processed_root: Path,
    output_root: Path,
    upstream_root: Path,
    checkpoint_path: Path,
    config: ExtractionConfig = DEFAULT_EXTRACTION_CONFIG,
    *,
    limit: int | None = None,
    device: torch.device | str = "cpu",
) -> list[Path]:
    recordings = read_manifest(recordings_path, RecordingRecord)
    if limit is not None:
        recordings = recordings[:limit]
    adapter = LuMambaAdapter(upstream_root, checkpoint_path, capture_attention=False)
    return [
        extract_recording(
            recording,
            processed_root,
            output_root,
            adapter,
            checkpoint_path,
            config,
            device=device,
        )
        for recording in recordings
    ]
