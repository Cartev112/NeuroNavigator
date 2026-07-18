import pytest

from neurostate.data.chbmit import validate_subject_disjoint_splits
from neurostate.data.download import select_subject_gate_records


def test_subject_aliases_cannot_cross_splits() -> None:
    splits = {"train": ["chb01"], "validation": ["chb21"], "test": ["chb02"]}
    with pytest.raises(ValueError, match="occurs in train and validation"):
        validate_subject_disjoint_splits(splits, {"chb21": "chb01"})


def test_alias_cases_can_share_one_split() -> None:
    splits = {"train": ["chb01", "chb21"], "validation": ["chb02"], "test": ["chb03"]}
    validate_subject_disjoint_splits(splits, {"chb21": "chb01"})


def test_gate_selects_every_seizure_and_one_background() -> None:
    records = "\n".join(
        [
            "chb01/chb01_01.edf",
            "chb01/chb01_02.edf",
            "chb01/chb01_03.edf",
            "chb02/chb02_01.edf",
            "chb02/chb02_02.edf",
        ]
    )
    seizures = "chb01/chb01_02.edf\nchb01/chb01_03.edf\nchb02/chb02_02.edf"
    assert select_subject_gate_records(records, seizures, {"chb01", "chb02"}) == [
        "chb01/chb01_02.edf",
        "chb01/chb01_03.edf",
        "chb01/chb01_01.edf",
        "chb02/chb02_02.edf",
        "chb02/chb02_01.edf",
    ]
