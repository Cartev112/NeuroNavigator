"""Run Milestone 4 acceptance checks against the real MVP artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict
from time import perf_counter

from fastapi.testclient import TestClient

from neurostate.api import create_app
from neurostate.evaluation.retrieval import evaluate_retrieval
from neurostate.paths import ARTIFACT_ROOT
from neurostate.retrieval.service import RetrievalFilters, RetrievalService


def main() -> None:
    manifest_root = ARTIFACT_ROOT / "manifests" / "chbmit"
    service = RetrievalService(
        ARTIFACT_ROOT / "episodes" / "chbmit",
        manifest_root / "recordings.parquet",
        ARTIFACT_ROOT / "indexes" / "chbmit",
        ARTIFACT_ROOT / "embeddings" / "chbmit",
    )
    query = service.episodes[0]
    permissive = RetrievalFilters(exclude_same_subject=False)
    service.query_episode(query.episode_id, k=2, candidate_count=3, filters=permissive)
    started = perf_counter()
    vector_results = service.query_episode(
        query.episode_id, k=20, candidate_count=100, rerank=False, filters=permissive
    )
    candidate_seconds = perf_counter() - started
    started = perf_counter()
    reranked = service.query_episode(
        query.episode_id, k=20, candidate_count=100, rerank=True, filters=permissive
    )
    rerank_seconds = perf_counter() - started
    strict = service.query_episode(query.episode_id, k=20)
    assert len(vector_results) == 20
    assert len(reranked) == 20
    assert strict == []
    assert all(item.episode_id != query.episode_id for item in reranked)
    assert all(0.25 <= item.duration_seconds / query.duration_seconds <= 4.0 for item in reranked)
    assert candidate_seconds < 0.1
    assert rerank_seconds < 2.0

    client = TestClient(create_app(dataset="chbmit", manifest_root=manifest_root))
    response = client.get(
        f"/episodes/{query.episode_id}/neighbors",
        params={"k": 20, "exclude_same_subject": False, "rerank": True},
    )
    assert response.status_code == 200
    assert len(response.json()) == 20
    strict_response = client.get(f"/episodes/{query.episode_id}/neighbors", params={"k": 20})
    assert strict_response.status_code == 200
    assert strict_response.json() == []

    evaluation_root = ARTIFACT_ROOT / "reports" / "retrieval" / "chbmit"
    oracle, end_to_end = evaluate_retrieval(
        service, manifest_root / "events.parquet", evaluation_root
    )
    report = {
        "query_episode_id": query.episode_id,
        "episode_count": len(service.episodes),
        "subject_count": len({item.subject_id for item in service.episodes}),
        "candidate_generation_seconds": candidate_seconds,
        "rerank_100_seconds": rerank_seconds,
        "cli_result_count": len(reranked),
        "api_result_count": len(response.json()),
        "strict_same_subject_result_count": len(strict),
        "top_result": asdict(reranked[0]),
        "oracle_report_status": oracle["status"],
        "end_to_end_report_status": end_to_end["status"],
    }
    output = ARTIFACT_ROOT / "reports" / "milestone4_qa" / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
