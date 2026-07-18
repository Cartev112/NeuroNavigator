"""FastAPI contracts over the offline retrieval artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from neurostate.data.manifests import read_manifest
from neurostate.explainability import explain_interval
from neurostate.models.checkpoint import CHECKPOINT_FILENAME
from neurostate.models.lumamba_adapter import LuMambaAdapter
from neurostate.paths import ARTIFACT_ROOT
from neurostate.retrieval.service import RetrievalFilters, RetrievalService
from neurostate.schemas import RecordingRecord
from neurostate.ui.data import recording_timeline


class RangeQuery(BaseModel):
    recording_id: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    k: int = Field(default=20, ge=1, le=100)
    exclude_same_subject: bool = True
    cross_dataset_only: bool = False
    rerank: bool = True


def create_app(
    *,
    dataset: str = "chbmit",
    manifest_root: Path = ARTIFACT_ROOT / "manifests" / "chbmit",
) -> FastAPI:
    app = FastAPI(title="NeuroState Navigator", version="0.1.0")
    service: RetrievalService | None = None
    attention_adapter: LuMambaAdapter | None = None

    def get_service() -> RetrievalService:
        nonlocal service
        if service is None:
            service = RetrievalService(
                ARTIFACT_ROOT / "episodes" / dataset,
                manifest_root / "recordings.parquet",
                ARTIFACT_ROOT / "indexes" / dataset,
                ARTIFACT_ROOT / "embeddings" / dataset,
            )
        return service

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/records")
    def records() -> list[dict[str, object]]:
        return [
            item.model_dump(mode="json")
            for item in read_manifest(manifest_root / "recordings.parquet", RecordingRecord)
        ]

    @app.get("/records/{recording_id}")
    def recording(recording_id: str) -> dict[str, object]:
        item = get_service().recordings.get(recording_id)
        if item is None:
            raise HTTPException(status_code=404, detail="recording not found")
        return item.model_dump(mode="json")

    @app.get("/records/{recording_id}/timeline")
    def timeline(
        recording_id: str,
        start_seconds: Annotated[float, Query(ge=0)] = 0,
        end_seconds: Annotated[float, Query(gt=0)] = 60,
        max_points: Annotated[int, Query(ge=100, le=5000)] = 2000,
    ) -> dict[str, object]:
        try:
            return recording_timeline(
                recording_id,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                max_points=max_points,
                dataset=dataset,
            )
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/episodes/{episode_id}")
    def episode(episode_id: str) -> dict[str, object]:
        item = get_service().by_id.get(episode_id)
        if item is None:
            raise HTTPException(status_code=404, detail="episode not found")
        payload = item.model_dump(mode="json")
        payload["recording_browser_url"] = f"/records/{item.recording_id}"
        return payload

    @app.get("/episodes/{episode_id}/neighbors")
    def episode_neighbors(
        episode_id: str,
        k: Annotated[int, Query(ge=1, le=100)] = 20,
        exclude_same_subject: bool = True,
        rerank: bool = True,
    ) -> list[dict[str, object]]:
        try:
            results = get_service().query_episode(
                episode_id,
                k=k,
                rerank=rerank,
                filters=RetrievalFilters(exclude_same_subject=exclude_same_subject),
            )
        except (KeyError, ValueError) as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return [asdict(item) for item in results]

    @app.post("/query/range")
    def query_range(request: RangeQuery) -> list[dict[str, object]]:
        try:
            results = get_service().query_range(
                request.recording_id,
                request.start_seconds,
                request.end_seconds,
                k=request.k,
                rerank=request.rerank,
                filters=RetrievalFilters(
                    exclude_same_subject=request.exclude_same_subject,
                    cross_dataset_only=request.cross_dataset_only,
                ),
            )
        except (FileNotFoundError, KeyError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return [asdict(item) for item in results]

    @app.get("/clusters")
    def clusters() -> list[dict[str, object]]:
        path = ARTIFACT_ROOT / "clustering" / dataset / "prototypes.json"
        if not path.exists():
            return []
        return list(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/clusters/{cluster_id}")
    def cluster(cluster_id: int) -> dict[str, object]:
        matching = [item for item in clusters() if item["cluster_id"] == cluster_id]
        if not matching:
            raise HTTPException(status_code=404, detail="cluster not found")
        return matching[0]

    @app.get("/clusters/{cluster_id}/transitions")
    def cluster_transitions(cluster_id: int) -> list[dict[str, object]]:
        path = ARTIFACT_ROOT / "transitions" / dataset / "graph.json"
        if not path.exists():
            return []
        graph = json.loads(path.read_text(encoding="utf-8"))
        return [
            item
            for item in graph["edges"]
            if item["source_cluster_id"] == cluster_id
            or item["target_cluster_id"] == cluster_id
        ]

    @app.get("/episodes/{episode_id}/attention")
    def episode_attention(episode_id: str) -> dict[str, object]:
        nonlocal attention_adapter
        item = get_service().by_id.get(episode_id)
        if item is None:
            raise HTTPException(status_code=404, detail="episode not found")
        if attention_adapter is None:
            attention_adapter = LuMambaAdapter(
                Path("third_party/BioFoundation"),
                ARTIFACT_ROOT / "checkpoints" / "lumamba" / CHECKPOINT_FILENAME,
            )
        return explain_interval(
            attention_adapter,
            ARTIFACT_ROOT / "processed" / dataset / item.recording_id,
            item.start_seconds,
            item.end_seconds,
        )

    return app


app = create_app()
