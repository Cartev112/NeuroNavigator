"""Run the once-only confirmatory multi-control oracle hierarchy."""

from __future__ import annotations

import json

from neurostate.evaluation.oracle_controls import (
    evaluate_oracle_control_hierarchy,
)
from neurostate.paths import ARTIFACT_ROOT
from neurostate.retrieval.service import RetrievalService


def main() -> None:
    output_root = ARTIFACT_ROOT / "reports" / "confirmatory_oracle"
    report_path = output_root / "oracle_control_hierarchy.json"
    if report_path.exists():
        raise FileExistsError(
            f"refusing to overwrite an existing confirmatory report: {report_path}"
        )
    service = RetrievalService(
        ARTIFACT_ROOT / "episodes" / "chbmit_gate",
        ARTIFACT_ROOT / "manifests" / "chbmit_gate" / "recordings.parquet",
        ARTIFACT_ROOT / "indexes" / "chbmit_gate",
        ARTIFACT_ROOT / "embeddings" / "chbmit_confirmatory",
    )
    report = evaluate_oracle_control_hierarchy(
        service,
        ARTIFACT_ROOT
        / "manifests"
        / "chbmit_confirmatory"
        / "recordings.parquet",
        ARTIFACT_ROOT / "manifests" / "chbmit_confirmatory" / "events.parquet",
        output_root,
    )
    primary = report["domains"]["same_recording_distant_interictal"]
    print(
        json.dumps(
            {
                "primary_domain_gate_passed": primary[
                    "passes_full_confirmatory_gate_all_seeds"
                ],
                "control_selection_variance": primary[
                    "control_selection_variance"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
