"""Run the fixed multiscale-window development diagnostic."""

from __future__ import annotations

import argparse
import json

from neurostate.evaluation.fixed_windows import evaluate_fixed_multiscale_windows
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="chbmit_gate")
    parser.add_argument("--random-trials", type=int, default=500)
    parser.add_argument("--pca-dimensions", type=int, default=128)
    args = parser.parse_args()
    dataset = args.dataset
    report = evaluate_fixed_multiscale_windows(
        ARTIFACT_ROOT / "manifests" / dataset / "recordings.parquet",
        ARTIFACT_ROOT / "manifests" / dataset / "events.parquet",
        ARTIFACT_ROOT / "embeddings" / dataset,
        ARTIFACT_ROOT / "reports" / "fixed_multiscale" / dataset,
        pca_dimensions=args.pca_dimensions,
        random_trials=args.random_trials,
    )
    print(json.dumps(report["summaries"], indent=2))


if __name__ == "__main__":
    main()

