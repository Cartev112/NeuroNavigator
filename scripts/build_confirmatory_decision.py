"""Consolidate immutable confirmatory outputs into one auditable decision record."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from neurostate.paths import ARTIFACT_ROOT

WORKSPACE = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    fixed_path = (
        ARTIFACT_ROOT
        / "reports"
        / "confirmatory_fixed_windows"
        / "confirmatory_fixed_window_report.json"
    )
    oracle_path = (
        ARTIFACT_ROOT
        / "reports"
        / "confirmatory_oracle"
        / "oracle_control_hierarchy.json"
    )
    parity_path = ARTIFACT_ROOT / "reports" / "cuda_parity" / "one_batch.json"
    lock_path = WORKSPACE / "configs" / "evaluation" / "chbmit_confirmatory_locked.yaml"
    output_root = ARTIFACT_ROOT / "reports" / "confirmatory_decision"
    output_path = output_root / "decision.json"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite decision record: {output_path}")

    fixed = _read_json(fixed_path)
    oracle = _read_json(oracle_path)
    parity = _read_json(parity_path)
    primary_fixed = next(
        item
        for item in fixed["summaries"]
        if item["window_seconds"] == fixed["primary_window_seconds"]
    )
    secondary_fixed = next(
        item
        for item in fixed["summaries"]
        if item["window_seconds"] == fixed["secondary_window_seconds"]
    )
    primary_oracle = oracle["domains"][oracle["primary_domain"]]
    fixed_passed = bool(fixed["primary_gate_passed"])
    oracle_passed = bool(primary_oracle["passes_full_confirmatory_gate_all_seeds"])
    parity_passed = bool(parity["retrieval_vector_parity_passed"])
    overall_passed = fixed_passed and oracle_passed and parity_passed

    exclusions = {
        item["query_id"]
        for seed in primary_oracle["seed_summaries"]
        for item in seed["excluded_queries"]
    }
    candidate_count = int(primary_oracle["seed_summaries"][0]["candidate_query_count"])
    scored_count = int(primary_oracle["seed_summaries"][0]["query_count"])
    report: dict[str, Any] = {
        "evaluation": "locked_confirmatory_decision",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "passed" if overall_passed else "failed",
        "configuration_was_not_retuned_after_results": True,
        "cohort": {
            "subjects": ["chb04", "chb06", "chb07", "chb11", "chb12", "chb13", "chb22"],
            "subject_count": fixed["confirmatory_subject_count"],
            "annotated_seizure_count": fixed["event_count"],
        },
        "cuda_execution_validation": {
            "gpu": parity["gpu"],
            "torch_version": parity["torch_version"],
            "cuda_version": parity["cuda_version"],
            "pooled_retrieval_vector_cosine_similarity": parity[
                "pooled_retrieval_vector_cosine_similarity"
            ],
            "threshold": parity["retrieval_vector_parity_threshold"],
            "passed": parity_passed,
            "repeat_bitwise_deterministic": parity[
                "cuda_repeat_bitwise_deterministic"
            ],
        },
        "fixed_window_primary_10_seconds": {
            "passed": fixed_passed,
            "vector_graded_ndcg_at_20": primary_fixed[
                "vector_event_macro_graded_ndcg_at_20"
            ],
            "random_graded_ndcg_at_20": primary_fixed[
                "random_event_macro_graded_ndcg_at_20"
            ],
            "subject_bootstrap_graded_lift": primary_fixed[
                "subject_bootstrap_vector_graded_lift"
            ],
            "subjects_positive": primary_fixed[
                "subjects_with_positive_vector_graded_lift"
            ],
            "subject_median_graded_lift": primary_fixed[
                "subject_median_vector_graded_lift"
            ],
            "subject_bootstrap_any_overlap_ap20_lift": primary_fixed[
                "subject_bootstrap_vector_ap20_lift"
            ],
            "soft_dtw_minus_vector": primary_fixed[
                "subject_bootstrap_soft_dtw_minus_vector"
            ],
        },
        "fixed_window_secondary_30_seconds_sensitivity_only": {
            "subject_bootstrap_graded_lift": secondary_fixed[
                "subject_bootstrap_vector_graded_lift"
            ],
            "subject_bootstrap_any_overlap_ap20_lift": secondary_fixed[
                "subject_bootstrap_vector_ap20_lift"
            ],
            "soft_dtw_minus_vector": secondary_fixed[
                "subject_bootstrap_soft_dtw_minus_vector"
            ],
            "does_not_replace_frozen_primary": True,
        },
        "oracle_primary_same_recording_distant_interictal": {
            "passed_all_seeds": oracle_passed,
            "control_selection_variance": primary_oracle[
                "control_selection_variance"
            ],
            "seed_summaries": [
                {
                    "seed": item["seed"],
                    "subject_bootstrap_ap20_lift": item[
                        "subject_bootstrap_vector_lift"
                    ],
                    "subjects_positive": item["subjects_positive"],
                    "subject_median_ap20_lift": item[
                        "subject_median_vector_lift"
                    ],
                }
                for item in primary_oracle["seed_summaries"]
            ],
        },
        "oracle_sensitivity_domains": {
            name: {
                "passed_all_seeds": domain["passes_full_confirmatory_gate_all_seeds"],
                "control_selection_variance": domain["control_selection_variance"],
            }
            for name, domain in oracle["domains"].items()
            if name != oracle["primary_domain"]
        },
        "oracle_query_eligibility": {
            "candidate_seizures_per_seed": candidate_count,
            "scored_seizures_per_seed": scored_count,
            "excluded_seizures_per_seed": candidate_count - scored_count,
            "excluded_event_ids": sorted(exclusions),
            "reason": (
                "no relevant cross-subject seizure within the frozen 0.25-to-4.0 "
                "duration-ratio gallery"
            ),
        },
        "decision": {
            "locked_confirmatory_gate_passed": overall_passed,
            "proceed_to_scale_beyond_seven_confirmatory_subjects": overall_passed,
            "retain_primary": "10_second_exact_inner_product_vector",
            "retain_30_second_result_as": "secondary_sensitivity",
            "soft_dtw_promoted": False,
            "pelt_reinstated": False,
        },
        "interpretation_boundary": (
            "This validates cross-subject seizure retrieval on the frozen seven-subject "
            "confirmatory cohort; it does not establish clinical performance, broad "
            "population generalization, or successful unsupervised boundary detection."
        ),
        "artifact_integrity": {
            str(path): {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in (lock_path, parity_path, fixed_path, oracle_path)
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "status": report["status"]}, indent=2))


if __name__ == "__main__":
    main()
