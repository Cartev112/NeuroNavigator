"""NeuroState Navigator command-line interface."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, cast

import torch
import typer
from omegaconf import OmegaConf

from neurostate.clustering.hdbscan_model import fit_clusters
from neurostate.clustering.transitions import build_transition_graph
from neurostate.clustering.visualization import build_umap_visualization
from neurostate.data.chbmit import build_chbmit_manifests
from neurostate.data.download import download_chbmit
from neurostate.data.preprocessing import PreprocessingConfig
from neurostate.data.process_dataset import preprocess_manifest
from neurostate.data.siena import build_siena_manifests, download_siena
from neurostate.embeddings.extract import ExtractionConfig, extract_manifest
from neurostate.embeddings.reduction import (
    ReductionConfig,
    fit_reducer,
    transform_trajectories,
)
from neurostate.evaluation.boundaries import evaluate_boundary_manifests
from neurostate.evaluation.episode_purity import evaluate_episode_purity
from neurostate.evaluation.retrieval import evaluate_retrieval
from neurostate.evaluation.retrieval_gate import evaluate_retrieval_scale_gate
from neurostate.evaluation.scientific import (
    evaluate_available_artifacts,
    write_scientific_report,
)
from neurostate.models.checkpoint import CHECKPOINT_FILENAME
from neurostate.models.lumamba_adapter import LuMambaAdapter
from neurostate.paths import ARTIFACT_ROOT, DATA_ROOT
from neurostate.pipeline_state import (
    check_or_refuse_reuse,
    write_completion_marker,
)
from neurostate.reproducibility import configuration_hash, seed_everything, sha256_file
from neurostate.retrieval.faiss_index import build_faiss_index
from neurostate.retrieval.service import RetrievalFilters, RetrievalService
from neurostate.segmentation.episodes import build_episodes
from neurostate.segmentation.pelt import SegmentationConfig, segment_available_trajectories

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Offline EEG latent-state discovery and retrieval pipeline."""


@app.command("verify-model")
def verify_model(
    checkpoint: Annotated[Path, typer.Option(exists=False, dir_okay=False)] = Path(
        ARTIFACT_ROOT / "checkpoints" / "lumamba" / CHECKPOINT_FILENAME
    ),
    upstream: Annotated[Path, typer.Option(file_okay=False)] = Path(
        "third_party/BioFoundation"
    ),
    batch_size: Annotated[int, typer.Option(min=1)] = 2,
) -> None:
    """Load the released checkpoint and verify shape, finiteness, and determinism."""
    output_dir = ARTIFACT_ROOT / "logs" / "model_verification"
    output_path = output_dir / "result.json"
    config_payload = {"batch_size": batch_size, "upstream": str(upstream.resolve())}
    input_hashes = {str(checkpoint.resolve()): sha256_file(checkpoint)}
    if check_or_refuse_reuse(output_dir, "verify-model", config_payload, input_hashes):
        typer.echo(output_path.read_text(encoding="utf-8"))
        return
    seed_everything(42)
    adapter = LuMambaAdapter(upstream, checkpoint)
    signal = torch.randn(batch_size, 8, 1280)
    locations = torch.randn(batch_size, 8, 3)
    first = adapter.encode(signal, locations)
    second = adapter.encode(signal, locations)
    deterministic = torch.equal(first.final, second.final)
    if not deterministic:
        typer.echo("determinism verification failed", err=True)
        raise typer.Exit(code=1)
    payload = {
        "checkpoint": str(checkpoint),
        "sha256": adapter.checkpoint_result.sha256 if adapter.checkpoint_result else None,
        "input_shape": list(signal.shape),
        "output_shape": list(first.final.shape),
        "finite": bool(torch.isfinite(first.final).all()),
        "deterministic": deterministic,
        "all_frozen": all(not item.requires_grad for item in adapter.parameters()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_completion_marker(
        output_dir, "verify-model", config_payload, input_hashes, [output_path]
    )
    typer.echo(json.dumps(payload, indent=2))


def _load_dataset_config(path: Path, dataset: str) -> dict[str, Any]:
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(config, dict) or config.get("dataset") != dataset:
        raise typer.BadParameter(f"expected a {dataset} configuration at {path}")
    return cast(dict[str, Any], config)


@app.command("download-data")
def download_data(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    limit: Annotated[int | None, typer.Option(min=1)] = None,
    case: Annotated[list[str] | None, typer.Option()] = None,
    recording: Annotated[list[str] | None, typer.Option()] = None,
) -> None:
    """Download raw data to D: with official checksum verification."""
    if not dataset.startswith("chbmit") and dataset != "siena":
        raise typer.BadParameter("dataset must be chbmit or siena")
    payload = _load_dataset_config(config, dataset)
    root = Path(str(payload.get("raw_root", DATA_ROOT / "raw/chbmit/1.0.0")))
    configured_recordings = [str(item) for item in payload.get("recordings", [])]
    requested_recordings = recording or configured_recordings or None
    selection = {
        "dataset": dataset,
        "limit": limit,
        "cases": sorted(case or []),
        "recordings": sorted(requested_recordings or []),
    }
    stage = f"download-{configuration_hash(selection)[:12]}"
    # Selection-specific markers permit a verified MVP subset followed by the
    # full corpus without treating the intentional expansion as stale reuse.
    if (root / f".{stage}.complete.json").exists():
        typer.echo(f"already complete: {root}")
        return
    outputs = (
        download_chbmit(
            root,
            limit=limit,
            cases=set(case) if case else None,
            recordings=set(requested_recordings) if requested_recordings else None,
        )
        if dataset.startswith("chbmit")
        else download_siena(root, limit=limit)
    )
    input_hashes = {"official_base_url": str(payload.get("base_url"))}
    write_completion_marker(root, stage, selection, input_hashes, outputs)
    typer.echo(f"downloaded and verified {len(outputs)} files beneath {root}")


@app.command("build-manifest")
def build_manifest(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
) -> None:
    """Build validated recording and event Parquet manifests."""
    if not dataset.startswith("chbmit") and dataset != "siena":
        raise typer.BadParameter("dataset must be chbmit or siena")
    payload = _load_dataset_config(config, dataset)
    raw_root = Path(str(payload["raw_root"]))
    output = Path(str(payload["manifest_root"]))
    input_paths = (
        sorted(raw_root.glob("chb*/*.edf"))
        + sorted(raw_root.glob("chb*/chb*-summary.txt"))
        if dataset.startswith("chbmit")
        else sorted(raw_root.glob("PN*/*.edf"))
        + sorted(raw_root.glob("PN*/Seizures-list-PN*.txt"))
    )
    if dataset.startswith("chbmit") and payload.get("recordings"):
        selected_ids = {Path(str(item)).stem for item in payload["recordings"]}
        selected_cases = {identifier.split("_", maxsplit=1)[0] for identifier in selected_ids}
        input_paths = [
            path
            for path in input_paths
            if (path.suffix.lower() == ".edf" and path.stem in selected_ids)
            or (path.suffix.lower() == ".txt" and path.parent.name in selected_cases)
        ]
    input_hashes = {str(path.resolve()): sha256_file(path) for path in input_paths}
    if check_or_refuse_reuse(output, "build-manifest", payload, input_hashes):
        typer.echo(f"already complete: {output}")
        return
    if dataset.startswith("chbmit"):
        split = payload["split"]
        aliases = payload.get("subject_aliases", {})
        if not isinstance(split, dict) or not isinstance(aliases, dict):
            raise typer.BadParameter("split and subject_aliases must be mappings")
        recordings, events = build_chbmit_manifests(
            raw_root,
            output,
            {name: list(cases) for name, cases in split.items()},
            {str(key): str(value) for key, value in aliases.items()},
            float(payload["sampling_rate"]),
            selected_recordings=set(payload.get("recordings", [])) or None,
        )
    else:
        recordings, events, _issues = build_siena_manifests(
            raw_root, output, float(payload["sampling_rate"])
        )
    outputs = [output / "recordings.parquet", output / "events.parquet"]
    if dataset == "siena":
        outputs.append(output / "annotation_issues.json")
    write_completion_marker(output, "build-manifest", payload, input_hashes, outputs)
    typer.echo(f"wrote {len(recordings)} recordings and {len(events)} events to {output}")


@app.command("preprocess")
def preprocess(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    limit: Annotated[int | None, typer.Option(min=1)] = None,
) -> None:
    """Preprocess manifest recordings independently and resume at recording boundaries."""
    if not dataset.startswith("chbmit") and dataset != "siena":
        raise typer.BadParameter("dataset must be chbmit or siena")
    payload = _load_dataset_config(config, dataset)
    bandpass = payload["bandpass_hz"]
    if not isinstance(bandpass, list) or len(bandpass) != 2:
        raise typer.BadParameter("bandpass_hz must contain [low, high]")
    preprocessing_config = PreprocessingConfig(
        sampling_rate=int(payload["sampling_rate"]),
        low_cut_hz=float(bandpass[0]),
        high_cut_hz=float(bandpass[1]),
        notch_hz=float(payload["notch_hz"]),
        window_samples=int(payload["window_samples"]),
        stride_samples=int(payload["stride_samples"]),
        patch_samples=int(payload["patch_samples"]),
        min_channels=int(payload["min_channels"]),
    )
    manifest_root = Path(str(payload["manifest_root"]))
    completed = preprocess_manifest(
        manifest_root / "recordings.parquet",
        manifest_root / "events.parquet",
        Path(str(payload["processed_root"])),
        preprocessing_config,
        limit=limit,
    )
    typer.echo(f"preprocessed {len(completed)} recordings using {asdict(preprocessing_config)}")


@app.command("extract")
def extract(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    checkpoint: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = (
        ARTIFACT_ROOT / "checkpoints" / "lumamba" / CHECKPOINT_FILENAME
    ),
    upstream: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(
        "third_party/BioFoundation"
    ),
    batch_size: Annotated[int, typer.Option(min=1)] = 16,
    limit: Annotated[int | None, typer.Option(min=1)] = None,
    device: Annotated[str, typer.Option()] = "auto",
) -> None:
    """Extract and stitch temporally resolved LuMamba trajectories."""
    if not dataset.startswith("chbmit") and dataset != "siena":
        raise typer.BadParameter("dataset must be chbmit or siena")
    payload = _load_dataset_config(config, dataset)
    extraction_config = ExtractionConfig(
        batch_size=batch_size,
        window_samples=int(payload["window_samples"]),
        patch_samples=int(payload["patch_samples"]),
        sampling_rate=int(payload["sampling_rate"]),
    )
    manifest_root = Path(str(payload["manifest_root"]))
    outputs = extract_manifest(
        manifest_root / "recordings.parquet",
        Path(str(payload["processed_root"])),
        ARTIFACT_ROOT / "embeddings" / dataset,
        upstream,
        checkpoint,
        extraction_config,
        limit=limit,
        device=device,
    )
    typer.echo(f"extracted {len(outputs)} stitched trajectories")


@app.command("fit-reducer")
def fit_reducer_command(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    dimensions: Annotated[int, typer.Option(min=1)] = 64,
    max_patches: Annotated[int, typer.Option(min=1)] = 1_000_000,
) -> None:
    """Fit StandardScaler and PCA using training-subject patches only."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    scaler, pca = fit_reducer(
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "embeddings" / dataset,
        ARTIFACT_ROOT / "embeddings" / "reducers" / dataset / f"pca_{dimensions}",
        ReductionConfig(dimensions=dimensions, max_patches=max_patches),
    )
    typer.echo(f"fitted reducer: {scaler}, {pca}")


@app.command("transform-trajectories")
def transform_trajectories_command(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    dimensions: Annotated[int, typer.Option(min=1)] = 64,
) -> None:
    """Apply the fitted training-only reducer to every available trajectory."""
    reducer_root = ARTIFACT_ROOT / "embeddings" / "reducers" / dataset / f"pca_{dimensions}"
    outputs = transform_trajectories(
        ARTIFACT_ROOT / "embeddings" / dataset,
        reducer_root / "standard_scaler.joblib",
        reducer_root / "pca.joblib",
    )
    typer.echo(f"transformed {len(outputs)} trajectories to {dimensions} dimensions")


@app.command("segment")
def segment(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    penalty_multiplier: Annotated[float, typer.Option(min=0.01)] = 4.0,
    device: Annotated[str, typer.Option(help="RBF kernel device: auto, cpu, or cuda")] = "auto",
) -> None:
    """Run label-free, blockwise RBF-PELT on PCA trajectories."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    outputs = segment_available_trajectories(
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "embeddings" / dataset,
        ARTIFACT_ROOT / "segmentation" / dataset,
        SegmentationConfig(penalty_multiplier=penalty_multiplier, rbf_device=device),
    )
    typer.echo(f"segmented {len(outputs)} recordings")


@app.command("evaluate-boundaries")
def evaluate_boundaries_command(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
) -> None:
    """Evaluate discovered boundaries against held-out annotation overlays."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    output = ARTIFACT_ROOT / "reports" / "segmentation" / dataset / "boundaries.json"
    report = evaluate_boundary_manifests(
        manifest_root / "recordings.parquet",
        manifest_root / "events.parquet",
        ARTIFACT_ROOT / "segmentation" / dataset,
        output,
    )
    typer.echo(json.dumps(report["subject_macro"], indent=2))


@app.command("build-episodes")
def build_episodes_command(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
) -> None:
    """Create discovered episode manifests and pooling representations."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    episodes = build_episodes(
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "embeddings" / dataset,
        ARTIFACT_ROOT / "segmentation" / dataset,
        ARTIFACT_ROOT / "episodes" / dataset,
    )
    typer.echo(f"built {len(episodes)} discovered episodes")


@app.command("build-index")
def build_index_command(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
) -> None:
    """Fit train-only pyramid PCA and build cosine IndexFlatIP."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    path = build_faiss_index(
        ARTIFACT_ROOT / "episodes" / dataset,
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "indexes" / dataset,
    )
    typer.echo(f"built FAISS index: {path}")


@app.command("query-episode")
def query_episode_command(
    episode_id: Annotated[str, typer.Argument()],
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    k: Annotated[int, typer.Option(min=1)] = 20,
    exclude_same_subject: Annotated[bool, typer.Option()] = True,
    rerank: Annotated[bool, typer.Option()] = True,
) -> None:
    """Retrieve similar discovered episodes with strict gallery filters."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    service = RetrievalService(
        ARTIFACT_ROOT / "episodes" / dataset,
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "indexes" / dataset,
        ARTIFACT_ROOT / "embeddings" / dataset,
    )
    results = service.query_episode(
        episode_id,
        k=k,
        rerank=rerank,
        filters=RetrievalFilters(exclude_same_subject=exclude_same_subject),
    )
    typer.echo(json.dumps([asdict(result) for result in results], indent=2))


@app.command("fit-clusters")
def fit_clusters_command(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    clustering_config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/clustering/hdbscan.yaml"
    ),
) -> None:
    """Fit HDBSCAN on training episodes and predict held-out assignments."""
    payload = _load_dataset_config(config, dataset)
    cluster_payload = OmegaConf.to_container(OmegaConf.load(clustering_config), resolve=True)
    if not isinstance(cluster_payload, dict):
        raise typer.BadParameter("clustering configuration must be a mapping")
    manifest_root = Path(str(payload["manifest_root"]))
    report = fit_clusters(
        ARTIFACT_ROOT / "episodes" / dataset,
        ARTIFACT_ROOT / "indexes" / dataset,
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "clustering" / dataset,
        events_path=manifest_root / "events.parquet",
        min_cluster_size=int(cluster_payload["min_cluster_size"]),
        min_samples=int(cluster_payload["min_samples"]),
        metric=str(cluster_payload["metric"]),
        cluster_selection_method=str(cluster_payload["cluster_selection_method"]),
    )
    build_umap_visualization(
        ARTIFACT_ROOT / "clustering" / dataset / "episodes.parquet",
        ARTIFACT_ROOT / "indexes" / dataset / "vectors_128.npy",
        ARTIFACT_ROOT / "clustering" / dataset,
        seed=int(cluster_payload["seed"]),
    )
    typer.echo(json.dumps(report, indent=2))


@app.command("build-transition-graph")
def build_transition_graph_command(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    laplace_alpha: Annotated[float, typer.Option(min=0.001)] = 1.0,
) -> None:
    """Build within-recording state transitions and held-out evaluation."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    report = build_transition_graph(
        ARTIFACT_ROOT / "clustering" / dataset / "episodes.parquet",
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "clustering" / dataset / "prototypes.json",
        ARTIFACT_ROOT / "transitions" / dataset,
        laplace_alpha=laplace_alpha,
    )
    typer.echo(json.dumps(report["heldout_evaluation"], indent=2))


@app.command("evaluate-retrieval")
def evaluate_retrieval_command(
    dataset: Annotated[str, typer.Option()] = "chbmit",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit.yaml"
    ),
    workers: Annotated[int, typer.Option(min=1)] = 4,
) -> None:
    """Write separate oracle and end-to-end retrieval reports."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    service = RetrievalService(
        ARTIFACT_ROOT / "episodes" / dataset,
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "indexes" / dataset,
        ARTIFACT_ROOT / "embeddings" / dataset,
    )
    oracle_to_discovered, end_to_end = evaluate_retrieval(
        service,
        manifest_root / "events.parquet",
        ARTIFACT_ROOT / "reports" / "retrieval" / dataset,
        workers=workers,
    )
    typer.echo(
        json.dumps(
            {
                "annotated_query_discovered_gallery": oracle_to_discovered,
                "end_to_end": end_to_end,
            },
            indent=2,
        )
    )


@app.command("evaluate-retrieval-gate")
def evaluate_retrieval_gate_command(
    dataset: Annotated[str, typer.Option()] = "chbmit_gate",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit_gate.yaml"
    ),
    workers: Annotated[int, typer.Option(min=1)] = 4,
) -> None:
    """Compare vector/reranked seizure retrieval with matched random baselines."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    service = RetrievalService(
        ARTIFACT_ROOT / "episodes" / dataset,
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "indexes" / dataset,
        ARTIFACT_ROOT / "embeddings" / dataset,
    )
    report = evaluate_retrieval_scale_gate(
        service,
        manifest_root / "recordings.parquet",
        manifest_root / "events.parquet",
        ARTIFACT_ROOT / "reports" / "retrieval" / dataset,
        workers=workers,
    )
    typer.echo(
        json.dumps(
            {
                "oracle_representation_gate": report["oracle_representation_gate"],
                "annotated_query_discovered_gallery_gate": report[
                    "annotated_query_discovered_gallery_gate"
                ],
                "scale_decision": report["scale_decision"],
            },
            indent=2,
        )
    )


@app.command("evaluate-episode-purity")
def evaluate_episode_purity_command(
    dataset: Annotated[str, typer.Option()] = "chbmit_gate",
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/data/chbmit_gate.yaml"
    ),
) -> None:
    """Audit seizure purity, boundary capture, and retrieval failure modes."""
    payload = _load_dataset_config(config, dataset)
    manifest_root = Path(str(payload["manifest_root"]))
    summary = evaluate_episode_purity(
        ARTIFACT_ROOT / "episodes" / dataset / "episodes.parquet",
        manifest_root / "events.parquet",
        ARTIFACT_ROOT / "segmentation" / dataset,
        ARTIFACT_ROOT / "reports" / "retrieval" / dataset / "retrieval_scale_gate.json",
        ARTIFACT_ROOT / "reports" / "episode_purity" / dataset,
    )
    typer.echo(json.dumps(summary, indent=2))


@app.command("serve")
def serve(
    mode: Annotated[str, typer.Option(help="ui or api")] = "ui",
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8501,
) -> None:
    """Serve the Streamlit UI or FastAPI application."""
    if mode == "api":
        import uvicorn

        uvicorn.run("neurostate.api:app", host=host, port=port)
    elif mode == "ui":
        import sys

        from streamlit.web import cli as streamlit_cli

        sys.argv = [
            "streamlit",
            "run",
            str(Path(__file__).parent / "ui" / "app.py"),
            "--server.address",
            host,
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ]
        streamlit_cli.main()
    else:
        raise typer.BadParameter("mode must be 'ui' or 'api'")


@app.command("evaluate")
def evaluate_command(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "configs/evaluation/scientific.yaml"
    ),
) -> None:
    """Evaluate every currently available scientific artifact without fabricated metrics."""
    output = ARTIFACT_ROOT / "reports" / "scientific"
    summary = evaluate_available_artifacts(Path.cwd(), ARTIFACT_ROOT, config, output)
    typer.echo(json.dumps(summary, indent=2))


@app.command("report")
def report_command() -> None:
    """Render the scientific summary as a standalone HTML report."""
    root = ARTIFACT_ROOT / "reports" / "scientific"
    output = write_scientific_report(root / "summary.json", root / "report.html")
    typer.echo(f"wrote {output}")


if __name__ == "__main__":
    app()
