"""Resumable, checksum-verified CHB-MIT downloads from PhysioNet."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import urllib.request
from pathlib import Path, PurePosixPath
from urllib.parse import quote

CHBMIT_BASE_URL = "https://physionet.org/files/chbmit/1.0.0"
CHBMIT_MIRROR_URL = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0"


def _download(url: str, destination: Path) -> None:
    url = quote(url, safe=":/?=&%")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is not None:
        subprocess.run(
            [
                curl,
                "--fail",
                "--location",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(temporary),
                url,
            ],
            check=True,
        )
        temporary.replace(destination)
        return
    request = urllib.request.Request(url, headers={"User-Agent": "NeuroState-Navigator/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    temporary.replace(destination)


def _read_remote_text(relative_path: str, destination: Path) -> str:
    if not destination.exists():
        _download(f"{CHBMIT_BASE_URL}/{relative_path}", destination)
    return destination.read_text(encoding="utf-8", errors="replace")


def parse_sha256sums(text: str) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        checksums[relative.lstrip("*./").replace("\\", "/")] = digest.lower()
    return checksums


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_chbmit(
    destination_root: Path,
    *,
    limit: int | None = None,
    cases: set[str] | None = None,
    recordings: set[str] | None = None,
) -> list[Path]:
    records_text = _read_remote_text("RECORDS", destination_root / "RECORDS")
    seizure_records = set(
        _read_remote_text(
            "RECORDS-WITH-SEIZURES", destination_root / "RECORDS-WITH-SEIZURES"
        ).splitlines()
    )
    checksum_text = _read_remote_text("SHA256SUMS.txt", destination_root / "SHA256SUMS.txt")
    checksums = parse_sha256sums(checksum_text)
    records = [line.strip() for line in records_text.splitlines() if line.strip()]
    if recordings:
        normalized = {
            item
            if item.endswith(".edf") and "/" in item
            else f"{item.split('_')[0]}/{item}.edf"
            for item in recordings
        }
        unknown = normalized - set(records)
        if unknown:
            raise ValueError(f"unknown CHB-MIT recordings requested: {sorted(unknown)}")
        records = [record for record in records if record in normalized]
    if cases:
        records = [record for record in records if PurePosixPath(record).parts[0] in cases]
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError("download selection contains no CHB-MIT records")

    downloaded: list[Path] = []
    case_ids = sorted({PurePosixPath(record).parts[0] for record in records})
    relative_files = [*records, *(f"{case}/{case}-summary.txt" for case in case_ids)]
    relative_files.extend(f"{record}.seizures" for record in records if record in seizure_records)
    for relative in relative_files:
        expected = checksums.get(relative)
        if expected is None:
            raise ValueError(f"official checksum is missing for {relative}")
        destination = destination_root.joinpath(*PurePosixPath(relative).parts)
        if not destination.exists() or file_sha256(destination) != expected:
            _download(f"{CHBMIT_MIRROR_URL}/{relative}", destination)
        actual = file_sha256(destination)
        if actual != expected:
            raise ValueError(f"download checksum mismatch for {relative}: {actual} != {expected}")
        downloaded.append(destination)
    return downloaded


def select_subject_gate_records(
    records_text: str, seizure_records_text: str, subjects: set[str]
) -> list[str]:
    """Select all seizure recordings plus one deterministic background per subject."""
    records = [line.strip() for line in records_text.splitlines() if line.strip()]
    seizure_records = {
        line.strip() for line in seizure_records_text.splitlines() if line.strip()
    }
    selected: list[str] = []
    for subject in sorted(subjects):
        subject_records = [
            record for record in records if PurePosixPath(record).parts[0] == subject
        ]
        if not subject_records:
            raise ValueError(f"CHB-MIT subject has no records: {subject}")
        subject_seizures = [record for record in subject_records if record in seizure_records]
        backgrounds = [record for record in subject_records if record not in seizure_records]
        if not subject_seizures or not backgrounds:
            raise ValueError(f"subject {subject} lacks seizure or background recordings")
        selected.extend([*subject_seizures, backgrounds[0]])
    return selected
