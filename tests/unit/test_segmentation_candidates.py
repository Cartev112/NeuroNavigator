from __future__ import annotations

from neurostate.evaluation.segmentation_candidates import CANDIDATES


def test_candidate_contract_is_bounded_and_excludes_retrieval_parameters() -> None:
    assert tuple(CANDIDATES) == (
        "rbf_position_baseline",
        "rbf_position_conservative",
        "l2_position",
        "l2_normalized_derivative",
    )
    assert CANDIDATES["rbf_position_baseline"].cost == "rbf"
    assert CANDIDATES["l2_normalized_derivative"].signal == (
        "normalized_latent_derivative"
    )
