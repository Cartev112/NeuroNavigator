"""Idempotent stage completion markers with input/config provenance."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neurostate.reproducibility import configuration_hash


@dataclass(frozen=True)
class CompletionMarker:
    stage: str
    configuration_hash: str
    input_hashes: dict[str, str]
    outputs: list[str]
    completed_at: str


def marker_path(output_dir: Path, stage: str) -> Path:
    return output_dir / f".{stage}.complete.json"


def check_or_refuse_reuse(
    output_dir: Path, stage: str, configuration: Any, input_hashes: dict[str, str]
) -> bool:
    path = marker_path(output_dir, stage)
    if not path.exists():
        return False
    marker = CompletionMarker(**json.loads(path.read_text(encoding="utf-8")))
    expected = configuration_hash(configuration)
    if marker.configuration_hash != expected or marker.input_hashes != input_hashes:
        raise RuntimeError(
            f"refusing to reuse {stage} artifacts with mismatched configuration/input hashes"
        )
    if not all(Path(output).exists() for output in marker.outputs):
        raise RuntimeError(f"{stage} completion marker exists but one or more outputs are missing")
    return True


def write_completion_marker(
    output_dir: Path,
    stage: str,
    configuration: Any,
    input_hashes: dict[str, str],
    outputs: list[Path],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = CompletionMarker(
        stage=stage,
        configuration_hash=configuration_hash(configuration),
        input_hashes=input_hashes,
        outputs=[str(output.resolve()) for output in outputs],
        completed_at=datetime.now(UTC).isoformat(),
    )
    destination = marker_path(output_dir, stage)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(asdict(marker), indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    return destination

