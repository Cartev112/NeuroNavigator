"""Exercise interactive-service contracts and bounded timeline performance."""

from __future__ import annotations

import json
from time import perf_counter

from fastapi.testclient import TestClient

from neurostate.api import create_app
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    client = TestClient(create_app())
    assert client.get("/health").json() == {"status": "ok"}
    records = client.get("/records")
    assert records.status_code == 200 and len(records.json()) >= 5
    recording_id = records.json()[0]["recording_id"]
    started = perf_counter()
    timeline = client.get(
        f"/records/{recording_id}/timeline",
        params={"start_seconds": 0, "end_seconds": 60, "max_points": 2000},
    )
    timeline_seconds = perf_counter() - started
    assert timeline.status_code == 200
    timeline_payload = timeline.json()
    assert len(timeline_payload["times_seconds"]) <= 2000
    assert timeline_seconds < 2.0
    clusters = client.get("/clusters")
    assert clusters.status_code == 200 and clusters.json()
    cluster_id = clusters.json()[0]["cluster_id"]
    assert client.get(f"/clusters/{cluster_id}").status_code == 200
    assert client.get(f"/clusters/{cluster_id}/transitions").status_code == 200

    episodes = json.loads(
        (ARTIFACT_ROOT / "clustering" / "chbmit" / "umap.json").read_text(encoding="utf-8")
    )
    episode_id = episodes[0]["episode_id"]
    assert client.get(f"/episodes/{episode_id}").status_code == 200
    neighbors = client.get(
        f"/episodes/{episode_id}/neighbors",
        params={"k": 20, "exclude_same_subject": False},
    )
    assert neighbors.status_code == 200 and len(neighbors.json()) == 20
    range_results = client.post(
        "/query/range",
        json={
            "recording_id": recording_id,
            "start_seconds": 0,
            "end_seconds": 5,
            "k": 20,
            "exclude_same_subject": False,
            "cross_dataset_only": False,
            "rerank": True,
        },
    )
    assert range_results.status_code == 200 and len(range_results.json()) == 20
    report = {
        "api_contracts_checked": [
            "/health",
            "/records",
            "/records/{recording_id}",
            "/records/{recording_id}/timeline",
            "/episodes/{episode_id}",
            "/episodes/{episode_id}/neighbors",
            "/query/range",
            "/clusters",
            "/clusters/{cluster_id}",
            "/clusters/{cluster_id}/transitions",
        ],
        "timeline_load_seconds": timeline_seconds,
        "timeline_points_per_channel": len(timeline_payload["times_seconds"]),
        "timeline_decimation": timeline_payload["decimation"],
        "top_20_episode_query_count": len(neighbors.json()),
        "top_20_range_query_count": len(range_results.json()),
        "umap_purpose": "visualization_only",
    }
    output = ARTIFACT_ROOT / "reports" / "milestone6_qa" / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
