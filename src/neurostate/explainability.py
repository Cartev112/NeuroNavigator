"""On-demand channel attention and channel-dropout stability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from neurostate.data.preprocessing import channelwise_zscore
from neurostate.models.lumamba_adapter import LuMambaAdapter


def explain_interval(
    adapter: LuMambaAdapter,
    processed_recording_root: Path,
    start_seconds: float,
    end_seconds: float,
) -> dict[str, Any]:
    """Explain the central five-second model window within an interval."""
    metadata = json.loads(
        (processed_recording_root / "metadata.json").read_text(encoding="utf-8")
    )
    sampling_rate = int(metadata["sampling_rate"])
    window_samples = 5 * sampling_rate
    center = (start_seconds + end_seconds) / 2
    start_sample = max(0, round(center * sampling_rate - window_samples / 2))
    signal = np.load(processed_recording_root / "signal_uv.npy", mmap_mode="r")
    start_sample = min(start_sample, signal.shape[1] - window_samples)
    window = np.asarray(signal[:, start_sample : start_sample + window_samples])
    normalized = channelwise_zscore(window)
    locations = np.load(processed_recording_root / "channel_locations.npy")
    model_signal = torch.from_numpy(normalized).unsqueeze(0)
    model_locations = torch.from_numpy(locations).unsqueeze(0)
    baseline = adapter.encode(model_signal, model_locations)
    if baseline.attention is None:
        raise RuntimeError("adapter attention capture is disabled")
    attention = baseline.attention.mean(dim=(0, 1, 2)).cpu().numpy()

    channel_count = len(normalized)
    dropout_batch = np.repeat(normalized[None, :, :], channel_count, axis=0)
    dropout_batch[np.arange(channel_count), np.arange(channel_count), :] = 0
    dropout_locations = model_locations.expand(channel_count, -1, -1)
    dropped = adapter.encode(torch.from_numpy(dropout_batch), dropout_locations).final.mean(dim=1)
    reference = baseline.final.mean(dim=1).expand(channel_count, -1)
    stability = cosine_similarity(reference, dropped, dim=1).cpu().numpy()
    return {
        "window_start_seconds": start_sample / sampling_rate,
        "window_end_seconds": (start_sample + window_samples) / sampling_rate,
        "channel_names": metadata["channel_names"],
        "mean_query_attention": attention.tolist(),
        "channel_dropout_cosine_stability": stability.tolist(),
    }
