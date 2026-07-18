"""Reproduce the metadata-only CHB-MIT confirmatory cohort freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from neurostate.data.annotations import parse_chbmit_summary

DEVELOPMENT = {"chb01", "chb02", "chb03", "chb15", "chb16", "chb19", "chb20"}
ALIASES = {"chb21"}
FEATURES = (
    "seizure_count",
    "seizure_recording_count",
    "median_seizure_seconds",
    "seizure_duration_iqr_seconds",
    "recording_count",
    "max_channel_index",
    "channel_change_sections",
)


def _metadata(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_chbmit_summary(text)
    durations = np.asarray(
        [event.end_seconds - event.start_seconds for events in parsed.values() for event in events],
        dtype=np.float64,
    )
    seizure_recordings = sum(bool(events) for events in parsed.values())
    if durations.size:
        q25, q75 = np.percentile(durations, [25.0, 75.0])
        median = float(np.median(durations))
        iqr = float(q75 - q25)
    else:
        median = 0.0
        iqr = 0.0
    raw = path.read_bytes()
    return {
        "subject": path.name.removesuffix("-summary.txt"),
        "seizure_count": int(durations.size),
        "seizure_recording_count": int(seizure_recordings),
        "median_seizure_seconds": median,
        "seizure_duration_iqr_seconds": iqr,
        "recording_count": len(parsed),
        "max_channel_index": max(map(int, re.findall(r"Channel (\d+):", text))),
        "channel_change_sections": text.count("Channels changed:"),
        "summary_sha256": hashlib.sha256(raw).hexdigest(),
    }


def select_cohort(metadata_root: Path) -> dict[str, Any]:
    rows = sorted(
        (
            _metadata(path)
            for path in metadata_root.glob("chb*-summary.txt")
            if path.name.removesuffix("-summary.txt") not in DEVELOPMENT | ALIASES
        ),
        key=lambda row: row["subject"],
    )
    if len(rows) < 7:
        raise ValueError(f"Need at least seven eligible summaries, found {len(rows)}")
    matrix = np.asarray([[float(row[key]) for key in FEATURES] for row in rows])
    standardized = StandardScaler().fit_transform(matrix)
    model = KMeans(n_clusters=7, random_state=42, n_init=50).fit(standardized)

    selected: list[dict[str, Any]] = []
    for stratum, center in enumerate(model.cluster_centers_):
        candidates = np.flatnonzero(model.labels_ == stratum)
        distances = np.linalg.norm(standardized[candidates] - center, axis=1)
        best_distance = float(np.min(distances))
        tied = [
            int(index)
            for index, distance in zip(candidates, distances, strict=True)
            if np.isclose(distance, best_distance)
        ]
        index = min(tied, key=lambda item: str(rows[item]["subject"]))
        selected.append({**rows[index], "stratum": stratum})

    return {
        "selection_date": "2026-07-17",
        "status": "frozen_not_downloaded",
        "development_subjects": sorted(DEVELOPMENT),
        "excluded_aliases": sorted(ALIASES),
        "features": list(FEATURES),
        "algorithm": {
            "scaler": "StandardScaler",
            "clusterer": "KMeans",
            "n_clusters": 7,
            "random_state": 42,
            "n_init": 50,
            "representative": "nearest_to_centroid",
            "tie_break": "lexicographic_subject_id",
        },
        "selected_subjects": sorted(row["subject"] for row in selected),
        "selected_metadata": sorted(selected, key=lambda row: row["subject"]),
        "all_candidate_metadata": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata-root",
        type=Path,
        default=Path("D:/NeuroNavigator/data/metadata/chbmit/1.0.0"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(select_cohort(args.metadata_root), indent=2) + "\n"
    if args.output is None:
        print(payload, end="")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
