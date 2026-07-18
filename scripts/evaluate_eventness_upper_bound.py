"""Run the seven-subject shallow eventness upper-bound diagnostic."""

from __future__ import annotations

import argparse
import json

from neurostate.evaluation.eventness_upper_bound import (
    evaluate_eventness_upper_bound,
)
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="chbmit_gate")
    parser.add_argument("--background-ratio", type=int, default=10)
    args = parser.parse_args()
    dataset = args.dataset
    report = evaluate_eventness_upper_bound(
        ARTIFACT_ROOT / "manifests" / dataset / "recordings.parquet",
        ARTIFACT_ROOT / "manifests" / dataset / "events.parquet",
        ARTIFACT_ROOT / "embeddings" / dataset,
        ARTIFACT_ROOT / "reports" / "eventness_upper_bound" / dataset,
        background_ratio=args.background_ratio,
    )
    print(json.dumps(report["variants"], indent=2))


if __name__ == "__main__":
    main()

