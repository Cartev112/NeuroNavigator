"""Run Milestone 5 acceptance checks against the real clustered episodes."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from neurostate.api import create_app
from neurostate.clustering.transitions import transition_observations
from neurostate.data.manifests import read_manifest
from neurostate.paths import ARTIFACT_ROOT
from neurostate.schemas import EpisodeRecord


def main() -> None:
    graph_path = ARTIFACT_ROOT / "transitions" / "chbmit" / "graph.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    episodes = read_manifest(
        ARTIFACT_ROOT / "episodes" / "chbmit" / "episodes.parquet", EpisodeRecord
    )
    observations = transition_observations(episodes)
    assert all(left.recording_id == right.recording_id for left, right in observations)
    assert all(
        edge["subject_support_count"] == len(edge["supporting_subjects"])
        for edge in graph["edges"]
    )
    assert all(edge["subject_support_count"] >= 1 for edge in graph["edges"])
    assert graph["node_count"] >= 1

    client = TestClient(create_app())
    medoid_checks: list[dict[str, object]] = []
    for node in graph["nodes"]:
        medoid = node["medoid_episode_id"]
        response = client.get(f"/episodes/{medoid}")
        assert response.status_code == 200
        payload = response.json()
        recording_response = client.get(payload["recording_browser_url"])
        assert recording_response.status_code == 200
        medoid_checks.append(
            {
                "cluster_id": node["cluster_id"],
                "medoid_episode_id": medoid,
                "recording_id": payload["recording_id"],
            }
        )
    report = {
        "node_count": graph["node_count"],
        "edge_count": graph["edge_count"],
        "adjacent_pair_count": len(observations),
        "cross_recording_transition_count": sum(
            left.recording_id != right.recording_id for left, right in observations
        ),
        "all_edges_record_subject_support": True,
        "medoid_browser_checks": medoid_checks,
        "heldout_evaluation": graph["heldout_evaluation"],
    }
    output = ARTIFACT_ROOT / "reports" / "milestone5_qa" / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
