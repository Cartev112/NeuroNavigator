"""Generate deterministic visual and machine-readable Milestone 1 QA artifacts."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from neurostate.data.manifests import read_manifest
from neurostate.paths import ARTIFACT_ROOT
from neurostate.schemas import EventRecord, RecordingRecord, WindowRecord


def main() -> None:
    manifest_root = ARTIFACT_ROOT / "manifests" / "chbmit"
    processed_root = ARTIFACT_ROOT / "processed" / "chbmit"
    output_root = ARTIFACT_ROOT / "reports" / "milestone1_qa"
    output_root.mkdir(parents=True, exist_ok=True)
    recordings = read_manifest(manifest_root / "recordings.parquet", RecordingRecord)
    events = read_manifest(manifest_root / "events.parquet", EventRecord)
    recording_by_id = {record.recording_id: record for record in recordings}
    summary: dict[str, object] = {
        "recording_count": len(recordings),
        "event_count": len(events),
        "recordings": {},
    }

    for recording in recordings:
        directory = processed_root / recording.recording_id
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        windows = read_manifest(directory / "windows.parquet", WindowRecord)
        summary["recordings"][recording.recording_id] = {  # type: ignore[index]
            "processed_channels": len(metadata["channel_names"]),
            "duplicate_channels": metadata["duplicate_channels"],
            "window_count": len(windows),
            "invalid_quality_windows": sum(window.quality_score == 0 for window in windows),
            "annotation_windows": sum(window.contains_annotation for window in windows),
        }

    for event in events:
        recording = recording_by_id[event.recording_id]
        directory = processed_root / event.recording_id
        signal = np.load(directory / "signal_uv.npy", mmap_mode="r")
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        sampling_rate = float(metadata["sampling_rate"])
        start = max(0.0, event.start_seconds - 30.0)
        end = min(recording.duration_seconds, event.end_seconds + 30.0)
        start_sample = round(start * sampling_rate)
        end_sample = round(end * sampling_rate)
        step = 8
        times = np.arange(start_sample, end_sample, step) / sampling_rate
        channels = min(8, signal.shape[0])
        panel = np.asarray(signal[:channels, start_sample:end_sample:step])
        scale = max(float(np.nanpercentile(np.abs(panel), 95)), 1.0) * 3.0

        figure, axis = plt.subplots(figsize=(14, 7), constrained_layout=True)
        for channel in range(channels):
            axis.plot(times, panel[channel] + channel * scale, linewidth=0.6)
        axis.axvline(event.start_seconds, color="red", linewidth=2, label="seizure onset")
        axis.axvline(event.end_seconds, color="darkorange", linewidth=2, label="seizure offset")
        axis.axvspan(event.start_seconds, event.end_seconds, color="red", alpha=0.08)
        axis.set_yticks(np.arange(channels) * scale)
        axis.set_yticklabels(metadata["channel_names"][:channels])
        axis.set_xlabel("Seconds from EDF start")
        axis.set_title(f"{event.recording_id}: raw-aligned preprocessed EEG and summary annotation")
        axis.legend(loc="upper right")
        figure.savefig(output_root / f"{event.recording_id}_seizure_alignment.png", dpi=140)
        plt.close(figure)

    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
