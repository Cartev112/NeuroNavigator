"""Subject-disjoint linear eventness upper bound on frozen latent trajectories."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import zarr
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from neurostate.data.manifests import read_manifest
from neurostate.evaluation.statistics import subject_bootstrap_interval
from neurostate.schemas import EventRecord, RecordingRecord

FeatureVariant = Literal[
    "latent_position",
    "latent_derivative",
    "position_plus_derivative",
]
FEATURE_VARIANTS: tuple[FeatureVariant, ...] = (
    "latent_position",
    "latent_derivative",
    "position_plus_derivative",
)


def ictal_patch_labels(
    timestamps: np.ndarray, events: list[EventRecord]
) -> np.ndarray:
    labels = np.zeros(len(timestamps), dtype=bool)
    for event in events:
        if event.event_type == "seizure":
            labels |= (timestamps >= event.start_seconds) & (timestamps <= event.end_seconds)
    return labels


def eventness_features(
    latent: np.ndarray, variant: FeatureVariant
) -> np.ndarray:
    values = np.asarray(latent, dtype=np.float32)
    if values.ndim != 2 or not len(values):
        raise ValueError("latent trajectory must be nonempty [patches, features]")
    derivative = np.zeros_like(values)
    derivative[1:] = values[1:] - values[:-1]
    norms = np.linalg.norm(derivative, axis=1, keepdims=True)
    derivative = np.asarray(
        derivative / np.maximum(norms, 1e-6),
        dtype=np.float32,
    )
    if variant == "latent_position":
        return values
    if variant == "latent_derivative":
        return derivative
    if variant == "position_plus_derivative":
        return np.concatenate([values, derivative], axis=1)
    raise ValueError(f"unsupported feature variant: {variant}")


def _training_indices(
    labels: np.ndarray,
    *,
    background_ratio: int,
    seed: int,
) -> np.ndarray:
    positive = np.flatnonzero(labels)
    negative = np.flatnonzero(~labels)
    if not len(positive) or not len(negative):
        raise ValueError("eventness training requires both ictal and background patches")
    rng = np.random.default_rng(seed)
    count = min(len(negative), background_ratio * len(positive))
    sampled_negative = rng.choice(negative, size=count, replace=False)
    return rng.permutation(np.concatenate([positive, sampled_negative]))


def _event_recall_at_background_fpr(
    scores: np.ndarray,
    labels: np.ndarray,
    recording_ids: np.ndarray,
    timestamps: np.ndarray,
    events: list[EventRecord],
    *,
    false_positive_rate: float = 0.01,
) -> tuple[float, float]:
    background = scores[~labels]
    if not len(background):
        raise ValueError("event recall requires background patches")
    threshold = float(np.quantile(background, 1.0 - false_positive_rate))
    detected = 0
    onset_errors: list[float] = []
    for event in events:
        mask = (
            (recording_ids == event.recording_id)
            & (timestamps >= event.start_seconds)
            & (timestamps <= event.end_seconds)
        )
        event_scores = scores[mask]
        if len(event_scores) and np.any(event_scores >= threshold):
            detected += 1
            detected_times = timestamps[mask][event_scores >= threshold]
            onset_errors.append(float(np.min(np.abs(detected_times - event.start_seconds))))
    recall = detected / len(events) if events else 0.0
    median_error = float(np.median(onset_errors)) if onset_errors else float("nan")
    return recall, median_error


def evaluate_eventness_upper_bound(
    recordings_path: Path,
    events_path: Path,
    trajectory_root: Path,
    output_root: Path,
    *,
    background_ratio: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run LOSO linear diagnostics without accessing confirmatory subjects."""
    recordings = read_manifest(recordings_path, RecordingRecord)
    events = [
        event
        for event in read_manifest(events_path, EventRecord)
        if event.event_type == "seizure"
    ]
    events_by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_recording[event.recording_id].append(event)

    latent_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    subject_parts: list[np.ndarray] = []
    recording_parts: list[np.ndarray] = []
    timestamp_parts: list[np.ndarray] = []
    for recording in recordings:
        path = trajectory_root / recording.recording_id / "trajectory.zarr"
        if not path.exists():
            continue
        group = zarr.open_group(str(path), mode="r")
        latent = np.asarray(group["latent_pca"], dtype=np.float32)
        timestamps = np.asarray(group["patch_timestamps"], dtype=np.float64)
        valid = np.isfinite(latent).all(axis=1)
        latent_parts.append(latent[valid])
        timestamp_parts.append(timestamps[valid])
        label_parts.append(
            ictal_patch_labels(
                timestamps[valid],
                events_by_recording[recording.recording_id],
            )
        )
        subject_parts.append(np.repeat(recording.subject_id, int(valid.sum())))
        recording_parts.append(np.repeat(recording.recording_id, int(valid.sum())))
    latent_all = np.concatenate(latent_parts)
    labels_all = np.concatenate(label_parts)
    subjects_all = np.concatenate(subject_parts)
    recordings_all = np.concatenate(recording_parts)
    timestamps_all = np.concatenate(timestamp_parts)
    subjects = sorted(set(subjects_all.tolist()))

    rows: list[dict[str, Any]] = []
    for variant in FEATURE_VARIANTS:
        features = eventness_features(latent_all, variant)
        for fold_index, held_out in enumerate(subjects):
            train_mask = subjects_all != held_out
            test_mask = ~train_mask
            sampled = _training_indices(
                labels_all[train_mask],
                background_ratio=background_ratio,
                seed=seed + fold_index,
            )
            train_features = features[train_mask][sampled]
            train_labels = labels_all[train_mask][sampled]
            scaler = StandardScaler().fit(train_features)
            classifier = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=1e-4,
                max_iter=2000,
                tol=1e-4,
                class_weight="balanced",
                average=True,
                random_state=seed,
            ).fit(scaler.transform(train_features), train_labels)
            test_scores = classifier.predict_proba(
                scaler.transform(features[test_mask])
            )[:, 1]
            held_out_events = [event for event in events if event.subject_id == held_out]
            event_recall, onset_error = _event_recall_at_background_fpr(
                test_scores,
                labels_all[test_mask],
                recordings_all[test_mask],
                timestamps_all[test_mask],
                held_out_events,
            )
            rows.append(
                {
                    "variant": variant,
                    "held_out_subject": held_out,
                    "train_patch_count": len(sampled),
                    "test_patch_count": int(test_mask.sum()),
                    "test_ictal_fraction": float(labels_all[test_mask].mean()),
                    "patch_average_precision": float(
                        average_precision_score(labels_all[test_mask], test_scores)
                    ),
                    "patch_roc_auc": float(
                        roc_auc_score(labels_all[test_mask], test_scores)
                    ),
                    "event_recall_at_1pct_patch_fpr": event_recall,
                    "median_detected_onset_error_seconds": onset_error,
                }
            )
    frame = pd.DataFrame(rows)
    variants: list[dict[str, Any]] = []
    for variant in FEATURE_VARIANTS:
        subset = frame.loc[frame["variant"] == variant]
        values = {
            str(row["held_out_subject"]): float(row["patch_average_precision"])
            for _, row in subset.iterrows()
        }
        variants.append(
            {
                "variant": variant,
                "subject_macro_patch_average_precision": float(
                    subset["patch_average_precision"].mean()
                ),
                "subject_macro_patch_roc_auc": float(
                    subset["patch_roc_auc"].mean()
                ),
                "subject_macro_event_recall_at_1pct_patch_fpr": float(
                    subset["event_recall_at_1pct_patch_fpr"].mean()
                ),
                "subject_bootstrap_patch_average_precision": (
                    subject_bootstrap_interval(values, resamples=20_000, seed=seed)
                ),
            }
        )
    report: dict[str, Any] = {
        "evaluation": "development_subject_disjoint_linear_eventness_upper_bound",
        "subject_count": len(subjects),
        "event_count": len(events),
        "patch_count": len(labels_all),
        "ictal_patch_fraction": float(labels_all.mean()),
        "validation": "leave_one_subject_out",
        "training_background_to_ictal_ratio": background_ratio,
        "primary_metric": "subject_macro_patch_average_precision",
        "thresholded_secondary_metric": (
            "event recall at held-out subject background patch FPR of 1 percent"
        ),
        "interpretation": (
            "diagnostic upper bound only; annotations are used for fitting and this "
            "is not an unsupervised candidate"
        ),
        "variants": variants,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_root / "per_subject_metrics.csv", index=False)
    (output_root / "eventness_upper_bound_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report
