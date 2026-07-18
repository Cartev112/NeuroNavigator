"""Subject-macro seizure onset/offset boundary evaluation."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from neurostate.data.manifests import read_manifest
from neurostate.schemas import BoundaryRecord, EventRecord, RecordingRecord


def match_boundaries(
    predicted: list[float], truth: list[float], tolerance_seconds: float
) -> list[tuple[float, float]]:
    candidates = sorted(
        (
            (abs(prediction - target), prediction_index, truth_index)
            for prediction_index, prediction in enumerate(predicted)
            for truth_index, target in enumerate(truth)
            if abs(prediction - target) <= tolerance_seconds
        )
    )
    used_predictions: set[int] = set()
    used_truth: set[int] = set()
    matches: list[tuple[float, float]] = []
    for _, prediction_index, truth_index in candidates:
        if prediction_index in used_predictions or truth_index in used_truth:
            continue
        used_predictions.add(prediction_index)
        used_truth.add(truth_index)
        matches.append((predicted[prediction_index], truth[truth_index]))
    return matches


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _recording_covering(
    predicted: list[float], truth: list[float], duration: float, samples_per_second: float = 6.4
) -> float:
    length = max(1, round(duration * samples_per_second))
    predicted_points = [
        *sorted({round(value * samples_per_second) for value in predicted if 0 < value < duration}),
        length,
    ]
    truth_points = [
        *sorted({round(value * samples_per_second) for value in truth if 0 < value < duration}),
        length,
    ]
    predicted_segments = list(pairwise([0, *predicted_points]))
    truth_segments = list(pairwise([0, *truth_points]))
    weighted = 0.0
    for truth_start, truth_end in truth_segments:
        best = 0.0
        for predicted_start, predicted_end in predicted_segments:
            intersection = max(0, min(truth_end, predicted_end) - max(truth_start, predicted_start))
            union = max(truth_end, predicted_end) - min(truth_start, predicted_start)
            best = max(best, intersection / union if union else 0.0)
        weighted += (truth_end - truth_start) * best
    return weighted / length


def evaluate_boundary_manifests(
    recordings_path: Path,
    events_path: Path,
    segmentation_root: Path,
    output_path: Path,
) -> dict[str, object]:
    recordings = read_manifest(recordings_path, RecordingRecord)
    events = read_manifest(events_path, EventRecord)
    events_by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_recording[event.recording_id].append(event)
    subject_rows: dict[str, dict[str, list[float] | float]] = defaultdict(
        lambda: defaultdict(list)
    )
    per_recording: dict[str, object] = {}
    for recording in recordings:
        path = segmentation_root / recording.recording_id / "boundaries.parquet"
        if not path.exists():
            continue
        boundaries = read_manifest(path, BoundaryRecord)
        predicted = [boundary.time_seconds for boundary in boundaries]
        recording_events = events_by_recording.get(recording.recording_id, [])
        onsets = [event.start_seconds for event in recording_events]
        offsets = [event.end_seconds for event in recording_events]
        truth = sorted([*onsets, *offsets])
        metrics: dict[str, float] = {}
        for tolerance in (1.0, 5.0, 10.0):
            matches = match_boundaries(predicted, truth, tolerance)
            precision = _safe_ratio(len(matches), len(predicted))
            recall = _safe_ratio(len(matches), len(truth)) if truth else float("nan")
            metrics[f"precision_at_{int(tolerance)}s"] = precision
            metrics[f"recall_at_{int(tolerance)}s"] = recall
            metrics[f"f1_at_{int(tolerance)}s"] = (
                _safe_ratio(2 * precision * recall, precision + recall)
                if truth
                else float("nan")
            )
        matches_10 = match_boundaries(predicted, truth, 10.0)
        errors = [abs(prediction - target) for prediction, target in matches_10]
        metrics["mean_absolute_boundary_error_seconds"] = (
            float(np.mean(errors)) if errors else float("nan")
        )
        metrics["false_boundaries_per_hour"] = _safe_ratio(
            max(0, len(predicted) - len(matches_10)), recording.duration_seconds / 3600
        )
        metrics["onset_recall_at_10s"] = (
            _safe_ratio(len(match_boundaries(predicted, onsets, 10.0)), len(onsets))
            if onsets
            else float("nan")
        )
        metrics["offset_recall_at_10s"] = (
            _safe_ratio(len(match_boundaries(predicted, offsets, 10.0)), len(offsets))
            if offsets
            else float("nan")
        )
        metrics["segmentation_covering"] = _recording_covering(
            predicted, truth, recording.duration_seconds
        )
        per_recording[recording.recording_id] = metrics
        for name, value in metrics.items():
            subject_rows[recording.subject_id][name].append(value)  # type: ignore[union-attr]

    per_subject = {
        subject: {
            name: float(np.nanmean(values))
            for name, values in metrics.items()
        }
        for subject, metrics in subject_rows.items()
    }
    metric_names = sorted({name for metrics in per_subject.values() for name in metrics})
    macro = {
        name: float(
            np.nanmean([metrics[name] for metrics in per_subject.values() if name in metrics])
        )
        for name in metric_names
    }
    report: dict[str, object] = {
        "per_recording": per_recording,
        "per_subject": per_subject,
        "subject_macro": macro,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=True), encoding="utf-8")
    return report
