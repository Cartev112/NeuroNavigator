import numpy as np
import pytest

from neurostate.retrieval.soft_dtw import soft_dtw


def test_soft_dtw_is_symmetric_for_symmetric_point_cost() -> None:
    first = np.array([[0.0], [1.0], [2.0]])
    second = np.array([[0.0], [1.5]])
    assert soft_dtw(first, second) == pytest.approx(soft_dtw(second, first))


def test_soft_dtw_identical_sequence_is_closer_than_shifted_sequence() -> None:
    sequence = np.array([[0.0], [1.0], [2.0]])
    assert soft_dtw(sequence, sequence) < soft_dtw(sequence, sequence + 10)


def test_soft_dtw_rejects_nonpositive_gamma() -> None:
    with pytest.raises(ValueError, match="positive"):
        soft_dtw(np.ones((2, 1)), np.ones((2, 1)), gamma=0)

