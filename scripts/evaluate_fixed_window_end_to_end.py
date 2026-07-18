"""Run fixed-window queries against fixed-window galleries on development data."""

from __future__ import annotations

import argparse
import json

from neurostate.evaluation.fixed_windows import evaluate_fixed_multiscale_windows
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="chbmit_gate")
    parser.add_argument("--random-trials", type=int, default=500)
    args = parser.parse_args()
    dataset = args.dataset
    report = evaluate_fixed_multiscale_windows(
        ARTIFACT_ROOT / "manifests" / dataset / "recordings.parquet",
        ARTIFACT_ROOT / "manifests" / dataset / "events.parquet",
        ARTIFACT_ROOT / "embeddings" / dataset,
        ARTIFACT_ROOT / "reports" / "fixed_window_end_to_end" / dataset,
        durations_seconds=(10, 30),
        pca_dimensions=128,
        random_trials=args.random_trials,
        query_mode="best_overlap_fixed_window",
        rerank=True,
        candidate_count=100,
        alpha=0.5,
        gamma=1.0,
    )
    print(json.dumps(report["summaries"], indent=2))


if __name__ == "__main__":
    main()
