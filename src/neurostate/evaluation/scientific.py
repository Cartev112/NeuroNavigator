"""Scientific-evaluation readiness, available metrics, provenance, and report."""

from __future__ import annotations

import html
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from omegaconf import OmegaConf

from neurostate.data.manifests import read_manifest
from neurostate.evaluation.retrieval import episode_labels
from neurostate.evaluation.statistics import clustering_metrics
from neurostate.models.checkpoint import CHECKPOINT_SHA256S, verify_checkpoint
from neurostate.reproducibility import sha256_file
from neurostate.schemas import EpisodeRecord, EventRecord, RecordingRecord


def _git_value(arguments: list[str], cwd: Path) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=cwd, text=True, capture_output=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def collect_provenance(
    workspace: Path,
    artifact_root: Path,
    config_path: Path,
) -> dict[str, Any]:
    checkpoint_root = artifact_root / "checkpoints" / "lumamba"
    recordings_path = artifact_root / "manifests" / "chbmit" / "recordings.parquet"
    recordings = (
        read_manifest(recordings_path, RecordingRecord) if recordings_path.exists() else []
    )
    index_path = artifact_root / "indexes" / "chbmit" / "episodes.faiss"
    pca_path = artifact_root / "indexes" / "chbmit" / "pyramid_pca.joblib"
    cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "project_git_commit": _git_value(["rev-parse", "HEAD"], workspace),
        "project_git_status": _git_value(["status", "--short"], workspace),
        "biofoundation_git_commit": _git_value(
            ["-C", "third_party/BioFoundation", "rev-parse", "HEAD"], workspace
        ),
        "checkpoints": {
            filename: {
                "path": str(checkpoint_root / filename),
                "sha256": verify_checkpoint(checkpoint_root / filename),
            }
            for filename in CHECKPOINT_SHA256S
            if (checkpoint_root / filename).exists()
        },
        "dataset_version": "chbmit/1.0.0",
        "raw_file_hashes": {item.recording_id: item.file_sha256 for item in recordings},
        "configuration": OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_model": cuda_name,
        "subject_split": {
            split: sorted({item.subject_id for item in recordings if item.split == split})
            for split in ("train", "validation", "test")
        },
        "pca_checksum": sha256_file(pca_path) if pca_path.exists() else None,
        "faiss_index_checksum": sha256_file(index_path) if index_path.exists() else None,
        "faiss_version": faiss.__version__,
    }


def evaluate_available_artifacts(
    workspace: Path,
    artifact_root: Path,
    config_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    chb_path = artifact_root / "manifests" / "chbmit" / "recordings.parquet"
    siena_path = artifact_root / "manifests" / "siena" / "recordings.parquet"
    recordings = read_manifest(chb_path, RecordingRecord) if chb_path.exists() else []
    siena = read_manifest(siena_path, RecordingRecord) if siena_path.exists() else []
    episode_path = artifact_root / "episodes" / "chbmit" / "episodes.parquet"
    event_path = artifact_root / "manifests" / "chbmit" / "events.parquet"
    episodes = read_manifest(episode_path, EpisodeRecord) if episode_path.exists() else []
    events = read_manifest(event_path, EventRecord) if event_path.exists() else []
    cluster_report: dict[str, Any] = {"status": "not_available"}
    if episodes and events and any(item.cluster_id is not None for item in episodes):
        overlay = episode_labels(episodes, events)
        target_names = sorted(set(overlay.values()))
        target_index = {name: index for index, name in enumerate(target_names)}
        cluster_report = {
            "status": "diagnostic_only_single_subject"
            if len({item.subject_id for item in episodes}) < 2
            else "complete",
            **clustering_metrics(
                np.asarray([item.cluster_id for item in episodes], dtype=np.int64),
                np.asarray([target_index[overlay[item.episode_id]] for item in episodes]),
            ),
        }
    checkpoint_status = {
        filename: (
            verify_checkpoint(artifact_root / "checkpoints" / "lumamba" / filename)
            if (artifact_root / "checkpoints" / "lumamba" / filename).exists()
            else None
        )
        for filename in CHECKPOINT_SHA256S
    }
    chb_subjects = {item.subject_id for item in recordings}
    report: dict[str, Any] = {
        "status": (
            "complete"
            if len(chb_subjects) >= 23 and len({item.subject_id for item in siena}) == 14
            else "partial_data"
        ),
        "data_readiness": {
            "chbmit_recordings": len(recordings),
            "chbmit_subjects": len(chb_subjects),
            "chbmit_expected_independent_subjects": 23,
            "siena_recordings": len(siena),
            "siena_subjects": len({item.subject_id for item in siena}),
            "siena_expected_subjects": 14,
        },
        "checkpoint_ablation": {
            "all_verified": all(checkpoint_status.values()),
            "sha256": checkpoint_status,
            "metrics_status": "awaiting_full_multi_subject_trajectories",
        },
        "signal_baselines": {
            "implemented": [
                "rms_variance_line_length_zero_crossings",
                "hjorth_activity_mobility_complexity",
                "welch_band_powers",
                "spectral_entropy",
                "relative_band_powers",
                "covariance_tangent_space",
                "raw_signal_pca",
            ],
            "metrics_status": "awaiting_full_multi_subject_trajectories",
        },
        "clustering": cluster_report,
        "retrieval": {
            "oracle_report": str(
                artifact_root / "reports" / "retrieval" / "chbmit" / "oracle_retrieval.json"
            ),
            "end_to_end_report": str(
                artifact_root
                / "reports"
                / "retrieval"
                / "chbmit"
                / "end_to_end_retrieval.json"
            ),
            "primary_metric": "cross_subject_map_at_20",
        },
        "robustness": {
            "implemented": [
                "random_channel_dropout",
                "temporal_channel_removal",
                "frontal_channel_removal",
                "channel_order_permutation",
                "gaussian_noise",
                "amplitude_scaling",
                "single_derivation_polarity_inversion",
            ],
            "metrics_status": "awaiting_full_multi_subject_trajectories",
        },
        "external_evaluation": {
            "dataset": "siena",
            "tuning_permitted": False,
            "status": "complete" if siena else "dataset_not_downloaded_or_processed",
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    provenance = collect_provenance(workspace, artifact_root, config_path)
    (output_root / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return report


def write_scientific_report(summary_path: Path, output_path: Path) -> Path:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    readiness = summary["data_readiness"]
    rows = "".join(
        f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>"
        for key, value in readiness.items()
    )
    sections = "".join(
        f"<h2>{html.escape(name.replace('_', ' ').title())}</h2>"
        f"<pre>{html.escape(json.dumps(value, indent=2))}</pre>"
        for name, value in summary.items()
        if name not in {"status", "data_readiness"}
    )
    document = f"""<!doctype html><html><head><meta charset='utf-8'>
<title>NeuroState Navigator Scientific Evaluation</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:40px auto;line-height:1.5}}
table{{border-collapse:collapse}}th,td{{border:1px solid #ccc;padding:8px;text-align:left}}
pre{{background:#f6f8fa;padding:16px;overflow:auto}}.status{{font-weight:700}}</style></head>
<body><h1>NeuroState Navigator Scientific Evaluation</h1>
<p class='status'>Run status: {html.escape(summary['status'])}</p>
<p>Unavailable primary metrics are reported as unavailable; no single-subject diagnostic is
presented as cross-subject evidence.</p><h2>Data readiness</h2>
<table>{rows}</table>{sections}</body></html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path
