"""Siena external-test acquisition, annotation parsing, and manifests."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import mne

from neurostate.data.download import _download, file_sha256, parse_sha256sums
from neurostate.data.manifests import write_dataset_manifests
from neurostate.data.montage import normalize_channel_name
from neurostate.schemas import EventRecord, RecordingRecord

SIENA_BASE_URL = "https://physionet.org/files/siena-scalp-eeg/1.0.0"
SIENA_MIRROR_URL = "https://physionet-open.s3.amazonaws.com/siena-scalp-eeg/1.0.0"
CHANNEL_PATTERN = re.compile(r"^Channel\s+\d+:\s*(?P<name>.+?)\s*$", re.MULTILINE)
SEIZURE_BLOCK_PATTERN = re.compile(r"^Seizure\s+n\s+\d+\s*$", re.MULTILINE | re.IGNORECASE)
FIELD_PATTERN = re.compile(
    r"^(?P<field>File name|Registration start time|Registration end time|"
    r"Seizure start time|Seizure end time):\s*(?P<value>.+?)\s*$",
    re.MULTILINE | re.IGNORECASE,
)


@dataclass(frozen=True)
class SienaAnnotation:
    recording_id: str
    registration_start_seconds: int
    start_seconds: float
    end_seconds: float


def _clock_seconds(value: str) -> int:
    pieces = [int(piece) for piece in value.strip().split(".")]
    if len(pieces) != 3 or pieces[0] > 23 or pieces[1] > 59 or pieces[2] > 59:
        raise ValueError(f"invalid Siena clock value: {value!r}")
    return pieces[0] * 3600 + pieces[1] * 60 + pieces[2]


def _relative_clock(value: str, origin: int) -> float:
    return float((_clock_seconds(value) - origin) % (24 * 3600))


def parse_siena_annotation(text: str) -> tuple[list[str], list[SienaAnnotation]]:
    channels = [
        normalize_channel_name(match.group("name"))
        for match in CHANNEL_PATTERN.finditer(text)
        if "EKG" not in match.group("name").upper()
        and match.group("name").strip() not in {"1", "2"}
    ]
    starts = list(SEIZURE_BLOCK_PATTERN.finditer(text))
    annotations: list[SienaAnnotation] = []
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        fields = {
            item.group("field").lower(): item.group("value").strip()
            for item in FIELD_PATTERN.finditer(text[match.start() : end])
        }
        required = {
            "file name",
            "registration start time",
            "seizure start time",
            "seizure end time",
        }
        if not required <= fields.keys():
            raise ValueError(f"incomplete Siena seizure block: {sorted(fields)}")
        origin = _clock_seconds(fields["registration start time"])
        annotations.append(
            SienaAnnotation(
                recording_id=Path(fields["file name"]).stem,
                registration_start_seconds=origin,
                start_seconds=_relative_clock(fields["seizure start time"], origin),
                end_seconds=_relative_clock(fields["seizure end time"], origin),
            )
        )
    if not channels or not annotations:
        raise ValueError("Siena annotation contains no channels or seizures")
    return channels, annotations


def download_siena(
    destination_root: Path, *, limit: int | None = None, metadata_only: bool = False
) -> list[Path]:
    destination_root.mkdir(parents=True, exist_ok=True)
    for name in ("RECORDS", "SHA256SUMS.txt", "subject_info.csv"):
        destination = destination_root / name
        if not destination.exists():
            _download(f"{SIENA_BASE_URL}/{name}", destination)
    records = [
        line.strip()
        for line in (destination_root / "RECORDS").read_text().splitlines()
        if line.strip()
    ]
    if limit is not None:
        records = records[:limit]
    subjects = sorted({PurePosixPath(item).parts[0] for item in records})
    relative_files = [f"{subject}/Seizures-list-{subject}.txt" for subject in subjects]
    if not metadata_only:
        relative_files = [*records, *relative_files]
    checksums = parse_sha256sums((destination_root / "SHA256SUMS.txt").read_text())
    outputs: list[Path] = []
    for relative in relative_files:
        expected = checksums.get(relative)
        if expected is None:
            raise ValueError(f"official Siena checksum is missing for {relative}")
        destination = destination_root.joinpath(*PurePosixPath(relative).parts)
        if not destination.exists() or file_sha256(destination) != expected:
            _download(f"{SIENA_MIRROR_URL}/{relative}", destination)
        if file_sha256(destination) != expected:
            raise ValueError(f"Siena checksum mismatch for {relative}")
        outputs.append(destination)
    return outputs


def build_siena_manifests(
    raw_root: Path, output_root: Path, processed_sfreq: float = 256.0
) -> tuple[list[RecordingRecord], list[EventRecord], list[dict[str, object]]]:
    edf_paths = sorted(raw_root.glob("PN*/*.edf"))
    annotation_paths = sorted(raw_root.glob("PN*/Seizures-list-PN*.txt"))
    if not edf_paths or not annotation_paths:
        raise FileNotFoundError(f"Siena EDFs/annotations are missing beneath {raw_root}")
    channels_by_subject: dict[str, list[str]] = {}
    annotations_by_recording: dict[str, list[tuple[Path, SienaAnnotation]]] = {}
    for path in annotation_paths:
        channels, annotations = parse_siena_annotation(
            path.read_text(encoding="utf-8", errors="replace")
        )
        channels_by_subject[path.parent.name] = channels
        for annotation in annotations:
            annotations_by_recording.setdefault(annotation.recording_id, []).append(
                (path, annotation)
            )
    recordings: list[RecordingRecord] = []
    events: list[EventRecord] = []
    issues: list[dict[str, object]] = []
    for edf_path in edf_paths:
        subject = edf_path.parent.name
        recording_id = edf_path.stem
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR", infer_types=True)
        available = {normalize_channel_name(name) for name in raw.ch_names}
        selected = [name for name in channels_by_subject[subject] if name in available]
        duration = float(raw.n_times / raw.info["sfreq"])
        for annotation_path, annotation in annotations_by_recording.get(recording_id, []):
            if (
                annotation.end_seconds <= annotation.start_seconds
                or annotation.end_seconds > duration
            ):
                issues.append(
                    {
                        "recording_id": recording_id,
                        "start_seconds": annotation.start_seconds,
                        "end_seconds": annotation.end_seconds,
                        "duration_seconds": duration,
                        "reason": "official annotation falls outside EDF duration",
                    }
                )
                continue
            events.append(
                EventRecord(
                    event_id=f"{recording_id}:seizure:{len(events) + 1}",
                    recording_id=recording_id,
                    subject_id=subject,
                    event_type="seizure",
                    start_seconds=annotation.start_seconds,
                    end_seconds=annotation.end_seconds,
                    source_annotation=str(annotation_path.resolve()),
                    confidence=1.0,
                )
            )
        recordings.append(
            RecordingRecord(
                dataset="siena",
                recording_id=recording_id,
                subject_id=subject,
                session_id=recording_id,
                edf_path=str(edf_path.resolve()),
                duration_seconds=duration,
                original_sfreq=float(raw.info["sfreq"]),
                processed_sfreq=processed_sfreq,
                channel_names=selected,
                channel_count=len(selected),
                montage_type="referential_10_20",
                annotation_path=str(
                    (raw_root / subject / f"Seizures-list-{subject}.txt").resolve()
                ),
                has_seizure=recording_id in annotations_by_recording,
                split="external_test",
                file_sha256=file_sha256(edf_path),
            )
        )
    write_dataset_manifests(recordings, events, output_root)
    (output_root / "annotation_issues.json").write_text(
        json.dumps(issues, indent=2), encoding="utf-8"
    )
    return recordings, events, issues
