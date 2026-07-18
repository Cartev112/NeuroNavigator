"""CHB-MIT summary annotation parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from neurostate.schemas import EventRecord

FILE_PATTERN = re.compile(r"^File Name:\s*(?P<name>\S+)\s*$", re.MULTILINE)
COUNT_PATTERN = re.compile(r"^Number of Seizures in File:\s*(?P<count>\d+)\s*$", re.MULTILINE)
START_PATTERN = re.compile(
    r"^Seizure(?:\s+\d+)? Start Time:\s*(?P<value>[\d.]+) seconds\s*$", re.MULTILINE
)
END_PATTERN = re.compile(
    r"^Seizure(?:\s+\d+)? End Time:\s*(?P<value>[\d.]+) seconds\s*$", re.MULTILINE
)


@dataclass(frozen=True)
class ParsedSeizure:
    recording_id: str
    start_seconds: float
    end_seconds: float


def parse_chbmit_summary(text: str) -> dict[str, list[ParsedSeizure]]:
    starts = list(FILE_PATTERN.finditer(text))
    parsed: dict[str, list[ParsedSeizure]] = {}
    for index, match in enumerate(starts):
        block_end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        block = text[match.start() : block_end]
        filename = match.group("name")
        recording_id = Path(filename).stem
        count_match = COUNT_PATTERN.search(block)
        if count_match is None:
            raise ValueError(f"missing seizure count for {filename}")
        expected_count = int(count_match.group("count"))
        event_starts = [float(item.group("value")) for item in START_PATTERN.finditer(block)]
        event_ends = [float(item.group("value")) for item in END_PATTERN.finditer(block)]
        if len(event_starts) != expected_count or len(event_ends) != expected_count:
            raise ValueError(
                f"annotation count mismatch for {filename}: declared {expected_count}, "
                f"found {len(event_starts)} starts and {len(event_ends)} ends"
            )
        events = [
            ParsedSeizure(recording_id, start, end)
            for start, end in zip(event_starts, event_ends, strict=True)
        ]
        if any(event.end_seconds <= event.start_seconds for event in events):
            raise ValueError(f"invalid seizure interval in {filename}")
        parsed[recording_id] = events
    if not parsed:
        raise ValueError("summary contains no file sections")
    return parsed


def parse_chbmit_summary_file(
    path: Path, *, subject_aliases: dict[str, str] | None = None
) -> list[EventRecord]:
    case_id = path.name.split("-summary", maxsplit=1)[0]
    subject_id = (subject_aliases or {}).get(case_id, case_id)
    parsed = parse_chbmit_summary(path.read_text(encoding="utf-8", errors="replace"))
    records: list[EventRecord] = []
    for recording_id, events in parsed.items():
        for index, event in enumerate(events, start=1):
            records.append(
                EventRecord(
                    event_id=f"{recording_id}:seizure:{index}",
                    recording_id=recording_id,
                    subject_id=subject_id,
                    event_type="seizure",
                    start_seconds=event.start_seconds,
                    end_seconds=event.end_seconds,
                    source_annotation=str(path),
                    confidence=1.0,
                )
            )
    return records
