"""Run the repeated-seed, multi-control oracle hierarchy."""

from __future__ import annotations

import argparse
import json

from neurostate.evaluation.oracle_controls import (
    evaluate_oracle_control_hierarchy,
)
from neurostate.paths import ARTIFACT_ROOT
from neurostate.retrieval.service import RetrievalService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="chbmit_gate")
    parser.add_argument("--controls-per-seizure", type=int, default=3)
    args = parser.parse_args()
    dataset = args.dataset
    service = RetrievalService(
        ARTIFACT_ROOT / "episodes" / dataset,
        ARTIFACT_ROOT / "manifests" / dataset / "recordings.parquet",
        ARTIFACT_ROOT / "indexes" / dataset,
        ARTIFACT_ROOT / "embeddings" / dataset,
    )
    report = evaluate_oracle_control_hierarchy(
        service,
        ARTIFACT_ROOT / "manifests" / dataset / "recordings.parquet",
        ARTIFACT_ROOT / "manifests" / dataset / "events.parquet",
        ARTIFACT_ROOT / "reports" / "oracle_controls" / dataset,
        controls_per_seizure=args.controls_per_seizure,
    )
    compact = {
        domain: value["control_selection_variance"]
        for domain, value in report["domains"].items()
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()

