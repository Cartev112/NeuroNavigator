"""Run the predeclared development-only unsupervised segmentation comparison."""

from __future__ import annotations

import argparse
import json

from neurostate.evaluation.segmentation_candidates import (
    CANDIDATES,
    evaluate_segmentation_candidates,
)
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="chbmit_gate")
    parser.add_argument(
        "--candidates",
        nargs="+",
        choices=tuple(CANDIDATES),
        default=list(CANDIDATES),
    )
    args = parser.parse_args()
    dataset = args.dataset
    report = evaluate_segmentation_candidates(
        ARTIFACT_ROOT / "manifests" / dataset / "recordings.parquet",
        ARTIFACT_ROOT / "manifests" / dataset / "events.parquet",
        ARTIFACT_ROOT / "embeddings" / dataset,
        ARTIFACT_ROOT / "segmentation" / dataset,
        ARTIFACT_ROOT / "segmentation_candidates" / dataset,
        ARTIFACT_ROOT / "reports" / "segmentation_candidates" / dataset,
        candidate_names=tuple(args.candidates),
    )
    print(json.dumps(report["candidates"], indent=2))


if __name__ == "__main__":
    main()

