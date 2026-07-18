"""Validated Parquet manifest I/O."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

import pandas as pd
from pydantic import BaseModel

from neurostate.schemas import EventRecord, RecordingRecord

RecordT = TypeVar("RecordT", bound=BaseModel)


def write_manifest(records: Iterable[BaseModel], path: Path) -> None:
    rows = [record.model_dump(mode="json") for record in records]
    if not rows:
        raise ValueError("refusing to write an empty manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_parquet(temporary, engine="pyarrow", index=False)
    temporary.replace(path)


def read_manifest(path: Path, record_type: type[RecordT]) -> list[RecordT]:
    # Passing a Windows external-volume path directly lets Arrow select its
    # filesystem/memory-map route, which intermittently raises EINVAL on some
    # USB drives. A regular binary handle reads the identical Parquet bytes.
    with path.open("rb") as handle:
        frame = pd.read_parquet(handle, engine="pyarrow")
    frame = frame.astype(object).where(pd.notna(frame), None)  # type: ignore[call-overload]
    return [record_type.model_validate(row) for row in frame.to_dict(orient="records")]


def write_dataset_manifests(
    recordings: Iterable[RecordingRecord], events: Iterable[EventRecord], output_dir: Path
) -> None:
    write_manifest(recordings, output_dir / "recordings.parquet")
    write_manifest(events, output_dir / "events.parquet")
