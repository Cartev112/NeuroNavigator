"""Streamlit interface for the locked seven-subject confirmatory prototype."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from neurostate.data.manifests import read_manifest
from neurostate.paths import ARTIFACT_ROOT
from neurostate.schemas import EventRecord, RecordingRecord
from neurostate.ui.confirmatory import (
    find_event_query_index,
    rank_cross_subject,
    read_json,
)
from neurostate.ui.data import recording_timeline

DATASET = "chbmit_confirmatory"
MANIFEST_ROOT = ARTIFACT_ROOT / "manifests" / DATASET
REPORT_ROOT = ARTIFACT_ROOT / "reports"
DEMO_INDEX_ROOT = ARTIFACT_ROOT / "ui" / DATASET / "10s"


@st.cache_data(show_spinner=False)
def records() -> list[RecordingRecord]:
    return read_manifest(MANIFEST_ROOT / "recordings.parquet", RecordingRecord)


@st.cache_data(show_spinner=False)
def seizure_events() -> list[EventRecord]:
    return [
        event
        for event in read_manifest(MANIFEST_ROOT / "events.parquet", EventRecord)
        if event.event_type == "seizure"
    ]


@st.cache_data(show_spinner=False)
def fixed_window_report() -> dict[str, Any]:
    return read_json(
        REPORT_ROOT
        / "confirmatory_fixed_windows"
        / "confirmatory_fixed_window_report.json"
    )


@st.cache_data(show_spinner=False)
def decision_report() -> dict[str, Any]:
    return read_json(REPORT_ROOT / "confirmatory_decision" / "decision.json")


@st.cache_data(show_spinner=False)
def per_event_metrics() -> pd.DataFrame:
    return pd.read_csv(
        REPORT_ROOT / "confirmatory_fixed_windows" / "per_event_metrics.csv"
    )


@st.cache_data(show_spinner=False)
def gallery_windows() -> pd.DataFrame:
    return pd.read_parquet(DEMO_INDEX_ROOT / "windows.parquet")


@st.cache_resource
def gallery_vectors() -> np.ndarray:
    return cast(
        np.ndarray,
        np.load(DEMO_INDEX_ROOT / "vectors.npy", mmap_mode="r"),
    )


@st.cache_data(show_spinner=False)
def timeline(recording_id: str, start: float, end: float) -> dict[str, Any]:
    return recording_timeline(
        recording_id,
        start_seconds=start,
        end_seconds=end,
        dataset=DATASET,
    )


def eeg_figure(payload: dict[str, Any], *, height: int = 620) -> go.Figure:
    times = np.asarray(payload["times_seconds"])
    signal = np.asarray(payload["signal_uv"])
    names = list(payload["channel_names"])
    scale = max(float(np.nanpercentile(np.abs(signal), 99)), 1.0)
    figure = go.Figure()
    for index, name in enumerate(names):
        figure.add_trace(
            go.Scattergl(
                x=times,
                y=signal[index] / scale + index * 3,
                mode="lines",
                line={"width": 0.7, "color": "#23395d"},
                name=name,
                hovertemplate=f"{name}<br>%{{x:.2f}} s<br>%{{customdata:.1f}} µV",
                customdata=signal[index],
            )
        )
    for event in payload["events"]:
        figure.add_vrect(
            x0=event["start_seconds"],
            x1=event["end_seconds"],
            fillcolor="#ef4444",
            opacity=0.18,
            line_width=0,
            annotation_text="annotated seizure",
        )
    figure.update_layout(
        height=height,
        margin={"l": 20, "r": 20, "t": 28, "b": 20},
        xaxis_title="Time (seconds)",
        yaxis={"showticklabels": False, "title": "Bipolar channels (offset)"},
        showlegend=False,
        hovermode="x unified",
    )
    return figure


def results_dashboard() -> None:
    report = fixed_window_report()
    decision = decision_report()
    primary = next(
        item
        for item in report["summaries"]
        if item["window_seconds"] == report["primary_window_seconds"]
    )
    secondary = next(
        item
        for item in report["summaries"]
        if item["window_seconds"] == report["secondary_window_seconds"]
    )
    graded = primary["subject_bootstrap_vector_graded_lift"]
    ap_lift = primary["subject_bootstrap_vector_ap20_lift"]
    parity_cosine = decision["cuda_execution_validation"][
        "pooled_retrieval_vector_cosine_similarity"
    ]

    st.subheader("Locked confirmatory result")
    st.success(
        "The frozen 10-second vector system passed every prespecified confirmatory gate "
        "on seven previously held-out CHB-MIT subjects."
    )
    columns = st.columns(4)
    columns[0].metric("Held-out subjects", "7", "7/7 positive")
    columns[1].metric(
        "Graded nDCG@20",
        f"{primary['vector_event_macro_graded_ndcg_at_20']:.3f}",
        f"{graded['estimate']:+.3f} vs random",
    )
    columns[2].metric(
        "Any-overlap AP@20",
        f"{primary['vector_event_macro_any_overlap_ap_at_20']:.3f}",
        f"{ap_lift['estimate']:+.3f} vs random",
    )
    columns[3].metric(
        "CUDA parity",
        "Passed",
        f"cosine {parity_cosine:.6f}",
    )

    metric_rows = pd.DataFrame(
        [
            {
                "Window": "10 s · primary",
                "Metric": "Graded nDCG@20",
                "Vector": primary["vector_event_macro_graded_ndcg_at_20"],
                "Random": primary["random_event_macro_graded_ndcg_at_20"],
            },
            {
                "Window": "10 s · primary",
                "Metric": "Any-overlap AP@20",
                "Vector": primary["vector_event_macro_any_overlap_ap_at_20"],
                "Random": primary["random_event_macro_any_overlap_ap_at_20"],
            },
            {
                "Window": "30 s · sensitivity",
                "Metric": "Graded nDCG@20",
                "Vector": secondary["vector_event_macro_graded_ndcg_at_20"],
                "Random": secondary["random_event_macro_graded_ndcg_at_20"],
            },
            {
                "Window": "30 s · sensitivity",
                "Metric": "Any-overlap AP@20",
                "Vector": secondary["vector_event_macro_any_overlap_ap_at_20"],
                "Random": secondary["random_event_macro_any_overlap_ap_at_20"],
            },
        ]
    )
    chart_data = metric_rows.melt(
        id_vars=["Window", "Metric"],
        value_vars=["Vector", "Random"],
        var_name="Method",
        value_name="Score",
    )
    figure = px.bar(
        chart_data,
        x="Metric",
        y="Score",
        color="Method",
        facet_col="Window",
        barmode="group",
        color_discrete_map={"Vector": "#2563eb", "Random": "#94a3b8"},
        title="Absolute retrieval performance—not just pass/fail",
    )
    figure.update_layout(height=410, legend_title_text="")
    st.plotly_chart(figure, width="stretch")

    frame = per_event_metrics()
    primary_rows = frame.loc[frame["window_seconds"] == 10].copy()
    subject_rows = (
        primary_rows.groupby("subject_id", as_index=False)[
            ["vector_graded_ndcg_at_20", "random_graded_ndcg_at_20"]
        ]
        .mean()
        .assign(
            lift=lambda value: value["vector_graded_ndcg_at_20"]
            - value["random_graded_ndcg_at_20"]
        )
    )
    subject_figure = px.bar(
        subject_rows,
        x="subject_id",
        y="lift",
        color="lift",
        color_continuous_scale=["#cbd5e1", "#2563eb"],
        labels={"subject_id": "Held-out subject", "lift": "nDCG@20 lift over random"},
        title=(
            f"Subject-level primary lift · 95% bootstrap CI "
            f"[{graded['lower']:+.3f}, {graded['upper']:+.3f}]"
        ),
    )
    subject_figure.update_layout(height=360, coloraxis_showscale=False)
    st.plotly_chart(subject_figure, width="stretch")

    st.info(
        "**Plain-language interpretation:** the representation carries reproducible "
        "cross-subject seizure information and ranks above chance, but absolute ranking "
        "quality remains modest. This is a validated research prototype—not a clinical "
        "retrieval system."
    )


def fixed_window_retrieval() -> None:
    st.subheader("Explore the validated 10-second retrieval system")
    st.caption(
        "Choose an annotated seizure. The app maps it to the same fixed-grid query "
        "window used in evaluation and performs exact cosine retrieval while excluding "
        "every window from the query subject."
    )
    if not (DEMO_INDEX_ROOT / "vectors.npy").exists():
        st.error("The compact confirmatory demo index has not been built.")
        return
    events = seizure_events()
    labels = {
        event.event_id: (
            f"{event.subject_id} · {event.recording_id} · "
            f"{event.start_seconds:.0f}-{event.end_seconds:.0f} s"
        )
        for event in events
    }
    selected_id = st.selectbox(
        "Annotated seizure query",
        list(labels),
        format_func=lambda event_id: labels[event_id],
    )
    k = st.slider("Neighbors to retrieve", 5, 20, 10)
    event = next(item for item in events if item.event_id == selected_id)
    windows = gallery_windows()
    vectors = gallery_vectors()
    query_index = find_event_query_index(
        windows,
        recording_id=event.recording_id,
        event_start=event.start_seconds,
        event_end=event.end_seconds,
    )
    query = windows.iloc[query_index]
    results = rank_cross_subject(vectors, windows, query_index=query_index, k=k)
    results["content"] = np.where(
        results["ictal_fraction"] > 0,
        "seizure overlap",
        "background",
    )
    st.markdown(
        f"**Query window:** `{query['window_id']}` · "
        f"{float(query['ictal_fraction']):.0%} annotated seizure overlap"
    )
    st.dataframe(
        results[
            [
                "rank",
                "similarity",
                "subject_id",
                "recording_id",
                "start_seconds",
                "end_seconds",
                "ictal_fraction",
                "content",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "similarity": st.column_config.NumberColumn(format="%.3f"),
            "start_seconds": st.column_config.NumberColumn(format="%.1f"),
            "end_seconds": st.column_config.NumberColumn(format="%.1f"),
            "ictal_fraction": st.column_config.ProgressColumn(
                "Seizure overlap", min_value=0.0, max_value=1.0, format="%.0%%"
            ),
        },
    )

    query_payload = timeline(
        event.recording_id,
        float(query["start_seconds"]),
        float(query["end_seconds"]),
    )
    st.markdown("#### Query EEG")
    st.plotly_chart(eeg_figure(query_payload, height=460), width="stretch")

    result_options = results["gallery_index"].astype(int).tolist()
    preview_labels = {
        index: f"Rank {rank} · {subject} · {recording}"
        for index, rank, subject, recording in zip(
            results["gallery_index"].astype(int).tolist(),
            results["rank"].astype(int).tolist(),
            results["subject_id"].astype(str).tolist(),
            results["recording_id"].astype(str).tolist(),
            strict=True,
        )
    }
    preview_index = st.selectbox(
        "Preview retrieved neighbor",
        result_options,
        format_func=lambda index: preview_labels[index],
    )
    preview = windows.iloc[int(preview_index)]
    preview_payload = timeline(
        str(preview["recording_id"]),
        float(preview["start_seconds"]),
        float(preview["end_seconds"]),
    )
    st.plotly_chart(eeg_figure(preview_payload, height=460), width="stretch")


def recording_browser() -> None:
    st.subheader("Confirmatory EEG browser")
    available = records()
    selected = st.selectbox(
        "Recording",
        [item.recording_id for item in available],
        key="browser_recording",
    )
    record = next(item for item in available if item.recording_id == selected)
    start = st.slider(
        "Interval start (seconds)",
        0.0,
        max(0.0, record.duration_seconds - 5),
        0.0,
        step=5.0,
    )
    duration = st.select_slider("Visible duration", [10, 30, 60, 120], value=60)
    end = min(record.duration_seconds, start + duration)
    payload = timeline(selected, start, end)
    st.plotly_chart(eeg_figure(payload), width="stretch")
    quality = np.asarray(payload["quality_scores"])
    patch_times = np.asarray(payload["patch_times_seconds"])
    quality_figure = px.line(
        x=patch_times,
        y=quality,
        labels={"x": "Time (seconds)", "y": "Patch quality"},
    )
    quality_figure.update_layout(
        height=180,
        margin={"l": 20, "r": 20, "t": 10, "b": 20},
    )
    st.plotly_chart(quality_figure, width="stretch")
    st.caption(
        f"Loaded {len(payload['times_seconds'])} decimated points/channel "
        f"(factor {payload['decimation']}); the full recording is never sent to the browser."
    )


def limitations() -> None:
    st.subheader("What survived—and what did not")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            #### Supported by the confirmatory run

            - Frozen LuMamba embeddings contain cross-subject seizure information.
            - Exact vector retrieval beats matched random baselines.
            - The 10-second primary passed in all seven held-out subjects.
            - The oracle control gate passed across four fixed seeds.
            - CUDA and CPU retrieval vectors agree to the locked tolerance.
            """
        )
    with right:
        st.markdown(
            """
            #### Not supported

            - PELT boundaries did not recover seizure episodes reliably.
            - The old two-state transition map came from one subject and is retired.
            - Soft-DTW did not improve the confirmatory vector ranking.
            - The 30-second sensitivity result does not replace the frozen primary.
            - Nothing here establishes clinical performance or broad generalization.
            """
        )
    st.warning(
        "The previous Latent map and Transitions tabs were intentionally removed. "
        "They displayed one-subject PELT clusters that failed the later purity and "
        "boundary audits and were not part of the successful confirmatory system."
    )


def main() -> None:
    st.set_page_config(
        page_title="NeuroState Navigator",
        page_icon="🧠",
        layout="wide",
    )
    st.title("NeuroState Navigator")
    st.caption(
        "Seven-subject confirmatory prototype · fixed-window cross-subject seizure retrieval"
    )
    tabs = st.tabs(
        [
            "Confirmatory results",
            "Fixed-window retrieval",
            "EEG browser",
            "Scope & limitations",
        ]
    )
    with tabs[0]:
        results_dashboard()
    with tabs[1]:
        fixed_window_retrieval()
    with tabs[2]:
        recording_browser()
    with tabs[3]:
        limitations()


if __name__ == "__main__":
    main()
