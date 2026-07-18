"""Run the once-only locked confirmatory fixed-window evaluation."""

from __future__ import annotations

import json

from neurostate.evaluation.confirmatory_fixed_windows import (
    evaluate_confirmatory_fixed_windows,
)
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    report = evaluate_confirmatory_fixed_windows(
        ARTIFACT_ROOT / "manifests" / "chbmit_gate" / "recordings.parquet",
        ARTIFACT_ROOT / "embeddings" / "chbmit_gate",
        ARTIFACT_ROOT
        / "manifests"
        / "chbmit_confirmatory"
        / "recordings.parquet",
        ARTIFACT_ROOT / "manifests" / "chbmit_confirmatory" / "events.parquet",
        ARTIFACT_ROOT / "embeddings" / "chbmit_confirmatory",
        ARTIFACT_ROOT / "reports" / "confirmatory_fixed_windows",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
