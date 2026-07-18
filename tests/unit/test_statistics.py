from __future__ import annotations

import numpy as np

from neurostate.evaluation.statistics import cluster_purity, subject_bootstrap_interval


def test_cluster_purity() -> None:
    labels = np.asarray([0, 0, 1, 1])
    targets = np.asarray([1, 1, 0, 1])
    assert cluster_purity(labels, targets) == 0.75


def test_bootstrap_resamples_subjects_deterministically() -> None:
    values = {"s1": 0.2, "s2": 0.8, "s3": 0.5}
    first = subject_bootstrap_interval(values, resamples=100, seed=42)
    second = subject_bootstrap_interval(values, resamples=100, seed=42)
    assert first == second
    assert first["subject_count"] == 3
