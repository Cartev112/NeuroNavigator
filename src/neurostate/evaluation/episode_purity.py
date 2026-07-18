"""Seizure-level episode purity and segmentation failure-mode audit."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from neurostate.data.manifests import read_manifest
from neurostate.schemas import BoundaryRecord, EpisodeRecord, EventRecord


def _overlap(start: float, end: float, other_start: float, other_end: float) -> float:
    return max(0.0, min(end, other_end) - max(start, other_start))


def analyze_seizure_event(
    event: EventRecord,
    episodes: list[EpisodeRecord],
    recording_events: list[EventRecord],
    boundary_times: np.ndarray,
    retrieval_row: dict[str, Any],
) -> dict[str, Any]:
    """Describe how one seizure is represented by discovered episodes."""
    overlapping = [
        episode
        for episode in episodes
        if _overlap(
            episode.start_seconds,
            episode.end_seconds,
            event.start_seconds,
            event.end_seconds,
        )
        > 0
    ]
    if not overlapping:
        raise ValueError(f"seizure has no overlapping episode: {event.event_id}")
    primary = max(
        overlapping,
        key=lambda episode: _overlap(
            episode.start_seconds,
            episode.end_seconds,
            event.start_seconds,
            event.end_seconds,
        ),
    )
    query_overlap = _overlap(
        primary.start_seconds,
        primary.end_seconds,
        event.start_seconds,
        event.end_seconds,
    )
    total_ictal = sum(
        _overlap(
            primary.start_seconds,
            primary.end_seconds,
            item.start_seconds,
            item.end_seconds,
        )
        for item in recording_events
        if item.event_type == "seizure"
    )
    onset_episode = next(
        (
            episode
            for episode in overlapping
            if episode.start_seconds <= event.start_seconds < episode.end_seconds
        ),
        None,
    )
    offset_episode = next(
        (
            episode
            for episode in overlapping
            if episode.start_seconds < event.end_seconds <= episode.end_seconds
        ),
        None,
    )
    nearest_onset = (
        float(np.min(np.abs(boundary_times - event.start_seconds)))
        if len(boundary_times)
        else float("inf")
    )
    nearest_offset = (
        float(np.min(np.abs(boundary_times - event.end_seconds)))
        if len(boundary_times)
        else float("inf")
    )
    onset_hit = nearest_onset <= 10.0
    offset_hit = nearest_offset <= 10.0
    if onset_hit and offset_hit:
        boundary_mode = "both_edges_within_10s"
    elif onset_hit:
        boundary_mode = "onset_only_within_10s"
    elif offset_hit:
        boundary_mode = "offset_only_within_10s"
    else:
        boundary_mode = "neither_edge_within_10s"

    query_purity = query_overlap / primary.duration_seconds
    if len(overlapping) > 1:
        structural_mode = "split_across_multiple_episodes"
    elif query_purity >= 0.5:
        structural_mode = "single_high_purity_episode"
    else:
        structural_mode = "swallowed_by_single_low_purity_episode"
    return {
        "event_id": event.event_id,
        "recording_id": event.recording_id,
        "subject_id": event.subject_id,
        "seizure_duration_seconds": event.end_seconds - event.start_seconds,
        "overlapping_episode_count": len(overlapping),
        "primary_episode_id": primary.episode_id,
        "primary_episode_duration_seconds": primary.duration_seconds,
        "query_seizure_overlap_seconds": query_overlap,
        "query_seizure_purity": query_purity,
        "total_ictal_purity": min(1.0, total_ictal / primary.duration_seconds),
        "onset_padding_seconds": (
            event.start_seconds - onset_episode.start_seconds
            if onset_episode is not None
            else float("nan")
        ),
        "offset_padding_seconds": (
            offset_episode.end_seconds - event.end_seconds
            if offset_episode is not None
            else float("nan")
        ),
        "nearest_onset_boundary_seconds": nearest_onset,
        "nearest_offset_boundary_seconds": nearest_offset,
        "onset_boundary_within_10s": onset_hit,
        "offset_boundary_within_10s": offset_hit,
        "structural_mode": structural_mode,
        "boundary_mode": boundary_mode,
        "vector_ap_at_20": float(retrieval_row["vector"]["ap_at_20"]),
        "reranked_ap_at_20": float(retrieval_row["reranked"]["ap_at_20"]),
        "random_ap_at_20": float(retrieval_row["random"]["ap_at_20"]),
        "reranked_ap20_lift": float(
            retrieval_row["reranked"]["ap_at_20"]
            - retrieval_row["random"]["ap_at_20"]
        ),
    }


def _correlation(frame: pd.DataFrame, column: str, target: str) -> dict[str, float]:
    valid = frame[[column, target]].replace([np.inf, -np.inf], np.nan).dropna()
    statistic = spearmanr(valid[column], valid[target])
    return {
        "rho": float(statistic.statistic),
        "pvalue": float(statistic.pvalue),
        "event_count": len(valid),
    }


def subject_cluster_bootstrap_correlation(
    frame: pd.DataFrame,
    column: str,
    target: str,
    *,
    resamples: int = 20_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Bootstrap whole subjects to preserve within-subject event dependence."""
    valid = (
        frame[["subject_id", column, target]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    subjects = sorted(valid["subject_id"].unique())
    if len(subjects) < 2:
        raise ValueError("clustered correlation requires at least two subjects")
    by_subject = {
        subject: valid.loc[valid["subject_id"] == subject, [column, target]]
        for subject in subjects
    }
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(resamples):
        sampled = rng.choice(subjects, size=len(subjects), replace=True)
        bootstrap = pd.concat([by_subject[str(subject)] for subject in sampled])
        statistic = float(spearmanr(bootstrap[column], bootstrap[target]).statistic)
        if np.isfinite(statistic):
            estimates.append(statistic)
    if not estimates:
        raise ValueError("all clustered bootstrap correlation estimates were nonfinite")
    values = np.asarray(estimates)
    observed = float(spearmanr(valid[column], valid[target]).statistic)
    nonpositive_fraction = float(np.mean(values <= 0))
    nonnegative_fraction = float(np.mean(values >= 0))
    return {
        "rho": observed,
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "bootstrap_two_sided_p": float(
            min(1.0, 2.0 * min(nonpositive_fraction, nonnegative_fraction))
        ),
        "subject_count": len(subjects),
        "event_count": len(valid),
        "resamples_requested": resamples,
        "resamples_finite": len(estimates),
    }


def _plot_diagnostics(frame: pd.DataFrame, path: Path) -> None:
    columns = [
        ("query_seizure_purity", "Episode purity"),
        ("onset_padding_seconds", "Onset padding (s)"),
        ("offset_padding_seconds", "Offset padding (s)"),
        ("primary_episode_duration_seconds", "Episode duration (s)"),
    ]
    subjects = sorted(frame["subject_id"].unique())
    color_map = plt.get_cmap("tab10")
    colors = {subject: color_map(index) for index, subject in enumerate(subjects)}
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, (column, label) in zip(axes.flat, columns, strict=True):
        for subject in subjects:
            rows = frame[frame["subject_id"] == subject]
            axis.scatter(
                rows[column],
                rows["reranked_ap20_lift"],
                label=subject,
                color=colors[subject],
                alpha=0.8,
                s=34,
            )
        axis.axhline(0, color="0.4", linewidth=1)
        axis.set_xlabel(label)
        axis.set_ylabel("Reranked AP@20 lift over random")
        rho = _correlation(frame, column, "reranked_ap20_lift")["rho"]
        axis.set_title(f"Spearman rho = {rho:.2f}")
        axis.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=len(subjects))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def evaluate_episode_purity(
    episodes_path: Path,
    events_path: Path,
    segmentation_root: Path,
    retrieval_gate_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Run the seizure-level purity audit and persist tables, summary, and plot."""
    episodes = read_manifest(episodes_path, EpisodeRecord)
    events = read_manifest(events_path, EventRecord)
    seizure_events = [event for event in events if event.event_type == "seizure"]
    episodes_by_recording: dict[str, list[EpisodeRecord]] = defaultdict(list)
    events_by_recording: dict[str, list[EventRecord]] = defaultdict(list)
    for episode in episodes:
        episodes_by_recording[episode.recording_id].append(episode)
    for event in seizure_events:
        events_by_recording[event.recording_id].append(event)
    gate = json.loads(retrieval_gate_path.read_text(encoding="utf-8"))
    retrieval_by_event = {row["query_id"]: row for row in gate["discovered_rows"]}
    boundary_cache: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for event in seizure_events:
        if event.recording_id not in boundary_cache:
            path = segmentation_root / event.recording_id / "boundaries.parquet"
            boundaries = read_manifest(path, BoundaryRecord)
            boundary_cache[event.recording_id] = np.asarray(
                [boundary.time_seconds for boundary in boundaries], dtype=np.float64
            )
        rows.append(
            analyze_seizure_event(
                event,
                episodes_by_recording[event.recording_id],
                events_by_recording[event.recording_id],
                boundary_cache[event.recording_id],
                retrieval_by_event[event.event_id],
            )
        )
    frame = pd.DataFrame(rows).sort_values(["subject_id", "event_id"]).reset_index(drop=True)
    correlations = {
        column: _correlation(frame, column, "reranked_ap20_lift")
        for column in (
            "query_seizure_purity",
            "total_ictal_purity",
            "onset_padding_seconds",
            "offset_padding_seconds",
            "primary_episode_duration_seconds",
        )
    }
    clustered_correlations = {
        column: subject_cluster_bootstrap_correlation(
            frame,
            column,
            "reranked_ap20_lift",
        )
        for column in (
            "query_seizure_purity",
            "total_ictal_purity",
            "onset_padding_seconds",
            "offset_padding_seconds",
            "primary_episode_duration_seconds",
        )
    }
    subject_summary = (
        frame.groupby("subject_id")
        .agg(
            seizure_count=("event_id", "count"),
            median_query_purity=("query_seizure_purity", "median"),
            median_episode_duration_seconds=(
                "primary_episode_duration_seconds",
                "median",
            ),
            onset_hit_rate=("onset_boundary_within_10s", "mean"),
            offset_hit_rate=("offset_boundary_within_10s", "mean"),
            median_reranked_ap20_lift=("reranked_ap20_lift", "median"),
        )
        .reset_index()
    )
    summary: dict[str, Any] = {
        "event_count": len(frame),
        "query_seizure_purity": {
            "median": float(frame["query_seizure_purity"].median()),
            "mean": float(frame["query_seizure_purity"].mean()),
            "lower_quartile": float(frame["query_seizure_purity"].quantile(0.25)),
            "upper_quartile": float(frame["query_seizure_purity"].quantile(0.75)),
            "fraction_at_least_0_5": float((frame["query_seizure_purity"] >= 0.5).mean()),
        },
        "overlapping_episode_count": {
            "median": float(frame["overlapping_episode_count"].median()),
            "maximum": int(frame["overlapping_episode_count"].max()),
            "fraction_split": float((frame["overlapping_episode_count"] > 1).mean()),
        },
        "boundary_hit_rates": {
            "onset_within_10s": float(frame["onset_boundary_within_10s"].mean()),
            "offset_within_10s": float(frame["offset_boundary_within_10s"].mean()),
            "both_within_10s": float(
                (
                    frame["onset_boundary_within_10s"]
                    & frame["offset_boundary_within_10s"]
                ).mean()
            ),
            "neither_within_10s": float(
                (
                    ~frame["onset_boundary_within_10s"]
                    & ~frame["offset_boundary_within_10s"]
                ).mean()
            ),
        },
        "structural_modes": dict(Counter(frame["structural_mode"])),
        "boundary_modes": dict(Counter(frame["boundary_mode"])),
        "spearman_vs_reranked_ap20_lift": correlations,
        "subject_cluster_bootstrap_spearman_vs_reranked_ap20_lift": (
            clustered_correlations
        ),
        "subject_summary": subject_summary.to_dict(orient="records"),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_root / "per_event_purity.csv", index=False)
    subject_summary.to_csv(output_root / "per_subject_purity.csv", index=False)
    (output_root / "episode_purity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _plot_diagnostics(frame, output_root / "purity_retrieval_diagnostics.png")
    return summary
