from neurostate.evaluation.boundaries import match_boundaries


def test_boundary_matching_is_one_to_one_and_prefers_nearest() -> None:
    matches = match_boundaries([9.0, 10.2, 21.0], [10.0, 20.0], tolerance_seconds=2.0)
    assert matches == [(10.2, 10.0), (21.0, 20.0)]


def test_boundary_matching_respects_tolerance() -> None:
    assert match_boundaries([0.0], [5.0], tolerance_seconds=1.0) == []

