"""CHB-MIT recording/event manifest construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import mne

from neurostate.data.annotations import parse_chbmit_summary_file
from neurostate.data.manifests import write_dataset_manifests
from neurostate.data.montage import normalize_channel_name
from neurostate.reproducibility import sha256_file
from neurostate.schemas import EventRecord, RecordingRecord


def _case_for_recording(recording_id: str) -> str:
    return recording_id.split("_", maxsplit=1)[0]


def _split_for_case(case_id: str, split_cases: Mapping[str, Sequence[str]]) -> str:
    matches = [name for name, cases in split_cases.items() if case_id in cases]
    if len(matches) != 1:
        raise ValueError(f"case {case_id} must occur in exactly one split, found {matches}")
    return matches[0]


def validate_subject_disjoint_splits(
    split_cases: Mapping[str, Sequence[str]], subject_aliases: Mapping[str, str]
) -> None:
    owner: dict[str, str] = {}
    for split, cases in split_cases.items():
        for case in cases:
            subject = subject_aliases.get(case, case)
            previous = owner.setdefault(subject, split)
            if previous != split:
                raise ValueError(f"underlying subject {subject} occurs in {previous} and {split}")


def build_chbmit_manifests(
    raw_root: Path,
    output_dir: Path,
    split_cases: Mapping[str, Sequence[str]],
    subject_aliases: Mapping[str, str] | None = None,
    processed_sfreq: float = 256.0,
    selected_recordings: set[str] | None = None,
) -> tuple[list[RecordingRecord], list[EventRecord]]:
    aliases = dict(subject_aliases or {})
    validate_subject_disjoint_splits(split_cases, aliases)
    summary_paths = sorted(raw_root.glob("chb*/chb*-summary.txt"))
    edf_paths = sorted(raw_root.glob("chb*/*.edf"))
    if selected_recordings is not None:
        selected_ids = {Path(item).stem for item in selected_recordings}
        edf_paths = [path for path in edf_paths if path.stem in selected_ids]
        missing = selected_ids - {path.stem for path in edf_paths}
        if missing:
            raise FileNotFoundError(f"selected CHB-MIT EDFs are missing: {sorted(missing)}")
    if not summary_paths or not edf_paths:
        raise FileNotFoundError(f"CHB-MIT summaries/EDFs not found beneath {raw_root}")

    events = [
        event
        for summary_path in summary_paths
        for event in parse_chbmit_summary_file(summary_path, subject_aliases=aliases)
    ]
    events_by_recording: dict[str, list[EventRecord]] = {}
    for event in events:
        events_by_recording.setdefault(event.recording_id, []).append(event)
    summary_by_case = {
        path.name.split("-summary", maxsplit=1)[0]: path for path in summary_paths
    }

    recordings: list[RecordingRecord] = []
    for edf_path in edf_paths:
        recording_id = edf_path.stem
        case_id = _case_for_recording(recording_id)
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR", infer_types=True)
        eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
        names: list[str] = []
        for index in eeg_picks:
            original = raw.ch_names[index]
            try:
                names.append(normalize_channel_name(original))
            except ValueError:
                names.append(original.strip().upper())
        recordings.append(
            RecordingRecord(
                dataset="chbmit",
                recording_id=recording_id,
                subject_id=aliases.get(case_id, case_id),
                session_id=recording_id.split("_", maxsplit=1)[-1],
                edf_path=str(edf_path.resolve()),
                duration_seconds=float(raw.n_times / raw.info["sfreq"]),
                original_sfreq=float(raw.info["sfreq"]),
                processed_sfreq=processed_sfreq,
                channel_names=names,
                channel_count=len(names),
                montage_type="native_bipolar",
                annotation_path=(
                    str(summary_by_case[case_id].resolve()) if case_id in summary_by_case else None
                ),
                has_seizure=recording_id in events_by_recording,
                split=_split_for_case(case_id, split_cases),
                file_sha256=sha256_file(edf_path),
            )
        )
    available_recordings = {recording.recording_id for recording in recordings}
    available_events = [event for event in events if event.recording_id in available_recordings]
    write_dataset_manifests(recordings, available_events, output_dir)
    return recordings, available_events
