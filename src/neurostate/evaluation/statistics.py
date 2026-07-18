"""Subject-level statistical summaries and clustering metrics."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, v_measure_score


def cluster_purity(labels: NDArray[np.integer], targets: NDArray[np.integer]) -> float:
    if len(labels) != len(targets) or not len(labels):
        raise ValueError("cluster purity requires equal nonempty arrays")
    correct = 0
    for label in np.unique(labels):
        members = targets[labels == label]
        correct += int(np.bincount(members).max())
    return correct / len(labels)


def clustering_metrics(
    labels: NDArray[np.integer], targets: NDArray[np.integer]
) -> dict[str, float]:
    return {
        "adjusted_rand_index": float(adjusted_rand_score(targets, labels)),
        "normalized_mutual_information": float(normalized_mutual_info_score(targets, labels)),
        "purity": cluster_purity(labels, targets),
        "v_measure": float(v_measure_score(targets, labels)),
        "non_noise_fraction": float(np.mean(labels >= 0)),
    }


def subject_bootstrap_interval(
    values_by_subject: dict[str, float],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    statistic: Callable[[NDArray[np.float64]], float] = np.mean,
) -> dict[str, float | int]:
    """Bootstrap subjects, never windows or patches."""
    if not values_by_subject:
        raise ValueError("subject bootstrap requires at least one subject")
    values = np.asarray(list(values_by_subject.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = np.asarray(
        [statistic(rng.choice(values, size=len(values), replace=True)) for _ in range(resamples)]
    )
    tail = (1.0 - confidence) / 2
    return {
        "estimate": float(statistic(values)),
        "lower": float(np.quantile(estimates, tail)),
        "upper": float(np.quantile(estimates, 1 - tail)),
        "subject_count": len(values),
        "resamples": resamples,
    }
