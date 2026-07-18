"""Run resumable confirmatory LuMamba extraction in the CUDA environment."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurostate.embeddings.extract import ExtractionConfig, extract_manifest
from neurostate.models.checkpoint import CHECKPOINT_FILENAME
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    outputs = extract_manifest(
        ARTIFACT_ROOT
        / "manifests"
        / "chbmit_confirmatory"
        / "recordings.parquet",
        ARTIFACT_ROOT / "processed" / "chbmit_confirmatory",
        ARTIFACT_ROOT / "embeddings" / "chbmit_confirmatory",
        Path("third_party/BioFoundation"),
        ARTIFACT_ROOT / "checkpoints" / "lumamba" / CHECKPOINT_FILENAME,
        ExtractionConfig(batch_size=args.batch_size),
        limit=args.limit,
        device="cuda",
    )
    print(f"extracted {len(outputs)} confirmatory trajectories with CUDA")


if __name__ == "__main__":
    main()
