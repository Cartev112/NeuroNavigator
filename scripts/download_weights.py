"""Download the unmodified, separately licensed LuMamba checkpoint."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from neurostate.models.checkpoint import (
    CHECKPOINT_FILENAME,
    CHECKPOINT_REPO,
    CHECKPOINT_REVISION,
    CHECKPOINT_SHA256S,
    verify_checkpoint,
)
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=ARTIFACT_ROOT / "checkpoints" / "lumamba"
    )
    parser.add_argument("--all", action="store_true", help="download all four ablation weights")
    args = parser.parse_args()
    filenames = list(CHECKPOINT_SHA256S) if args.all else [CHECKPOINT_FILENAME]
    for filename in filenames:
        target = args.output_dir / filename
        if target.exists():
            print(f"verified existing checkpoint: {target} ({verify_checkpoint(target)})")
            continue

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="neurostate-lumamba-") as temporary:
            downloaded = Path(
                hf_hub_download(
                    repo_id=CHECKPOINT_REPO,
                    filename=filename,
                    revision=CHECKPOINT_REVISION,
                    local_dir=temporary,
                )
            )
            digest = verify_checkpoint(downloaded)
            shutil.move(str(downloaded), target)
        print(f"downloaded and verified {target} ({digest})")


if __name__ == "__main__":
    main()
