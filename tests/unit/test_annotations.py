from pathlib import Path

import pytest

from neurostate.data.annotations import parse_chbmit_summary, parse_chbmit_summary_file

SUMMARY = """\
Channels in EDF Files:
Channel 1: FP1-F7

File Name: chb01_01.edf
File Start Time: 11:42:54
File End Time: 12:42:54
Number of Seizures in File: 0

File Name: chb01_03.edf
File Start Time: 13:43:04
File End Time: 14:43:04
Number of Seizures in File: 2
Seizure 1 Start Time: 2996 seconds
Seizure 1 End Time: 3036 seconds
Seizure 2 Start Time: 3100 seconds
Seizure 2 End Time: 3130 seconds
"""


def test_parse_chbmit_summary_handles_zero_and_multiple_seizures() -> None:
    parsed = parse_chbmit_summary(SUMMARY)
    assert parsed["chb01_01"] == []
    assert [(event.start_seconds, event.end_seconds) for event in parsed["chb01_03"]] == [
        (2996.0, 3036.0),
        (3100.0, 3130.0),
    ]


def test_parse_summary_builds_stable_event_ids_and_subject_alias(tmp_path: Path) -> None:
    summary = tmp_path / "chb21-summary.txt"
    summary.write_text(SUMMARY.replace("chb01", "chb21"), encoding="utf-8")
    records = parse_chbmit_summary_file(summary, subject_aliases={"chb21": "chb01"})
    assert [record.event_id for record in records] == [
        "chb21_03:seizure:1",
        "chb21_03:seizure:2",
    ]
    assert {record.subject_id for record in records} == {"chb01"}


def test_parse_summary_rejects_declared_count_mismatch() -> None:
    malformed = SUMMARY.replace("Number of Seizures in File: 2", "Number of Seizures in File: 3")
    with pytest.raises(ValueError, match="annotation count mismatch"):
        parse_chbmit_summary(malformed)

