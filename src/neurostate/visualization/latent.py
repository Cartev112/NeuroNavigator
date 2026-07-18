"""Latent change-score timeline visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neurostate.schemas import BoundaryRecord, EventRecord


def render_segmentation_timeline(
    recording_id: str,
    local_score: np.ndarray,
    context_score: np.ndarray,
    boundaries: list[BoundaryRecord],
    events: list[EventRecord],
    output_path: Path,
    *,
    samples_per_second: float = 6.4,
) -> Path:
    times = np.arange(len(local_score)) / samples_per_second
    figure, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True, constrained_layout=True)
    axes[0].plot(times, local_score, linewidth=0.7, label="local L2 change")
    axes[1].plot(times, context_score, linewidth=0.7, label="5 s context change")
    for axis in axes:
        for boundary in boundaries:
            axis.axvline(boundary.time_seconds, color="grey", alpha=0.25, linewidth=0.6)
        for event in events:
            axis.axvspan(event.start_seconds, event.end_seconds, color="red", alpha=0.12)
            axis.axvline(event.start_seconds, color="red", linewidth=1.5)
            axis.axvline(event.end_seconds, color="darkorange", linewidth=1.5)
        axis.legend(loc="upper right")
    axes[0].set_title(
        f"{recording_id}: label-free latent segmentation; labels overlaid for QA only"
    )
    axes[1].set_xlabel("Seconds from EDF start")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    return output_path
