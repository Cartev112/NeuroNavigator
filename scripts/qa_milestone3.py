"""Render and validate real-data Milestone 3 segmentation artifacts."""

from __future__ import annotations

import json

import numpy as np

from neurostate.data.manifests import read_manifest
from neurostate.paths import ARTIFACT_ROOT
from neurostate.schemas import BoundaryRecord, EventRecord
from neurostate.visualization.latent import render_segmentation_timeline


def main() -> None:
    manifest_root = ARTIFACT_ROOT / "manifests" / "chbmit"
    segmentation_root = ARTIFACT_ROOT / "segmentation" / "chbmit"
    events = read_manifest(manifest_root / "events.parquet", EventRecord)
    events_by_recording: dict[str, list[EventRecord]] = {}
    for event in events:
        events_by_recording.setdefault(event.recording_id, []).append(event)
    report = json.loads(
        (
            ARTIFACT_ROOT / "reports" / "segmentation" / "chbmit" / "boundaries.json"
        ).read_text(encoding="utf-8")
    )
    summary: dict[str, object] = {
        "subject_macro": report["subject_macro"],
        "recordings": {},
    }
    output_root = ARTIFACT_ROOT / "reports" / "milestone3_qa"
    for directory in sorted(segmentation_root.iterdir()):
        if not directory.is_dir():
            continue
        boundaries = read_manifest(directory / "boundaries.parquet", BoundaryRecord)
        scores = np.load(directory / "scores.npz")
        points = [0.0, *[item.time_seconds for item in boundaries], 3600.0]
        durations = np.diff(points)
        if durations.max() > 300.0 + 1 / 6.4:
            raise AssertionError(f"maximum episode duration violated in {directory.name}")
        if durations.min() < 2.0 - 1 / 6.4:
            raise AssertionError(f"minimum episode duration violated in {directory.name}")
        summary["recordings"][directory.name] = {  # type: ignore[index]
            "boundary_count": len(boundaries),
            "minimum_episode_seconds": float(durations.min()),
            "maximum_episode_seconds": float(durations.max()),
            "forced_gap_boundaries": sum(item.forced_invalid_gap for item in boundaries),
        }
        if directory.name in events_by_recording:
            render_segmentation_timeline(
                directory.name,
                scores["local_change_score"],
                scores["context_change_score"],
                boundaries,
                events_by_recording[directory.name],
                output_root / f"{directory.name}_timeline.png",
            )
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / "summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

