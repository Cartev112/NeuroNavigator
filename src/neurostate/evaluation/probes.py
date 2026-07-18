"""Frozen linear probes for state, subject, and dataset leakage analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler


def frozen_linear_probe(
    vectors: NDArray[np.floating],
    targets: list[str],
    train_indices: NDArray[np.integer],
    test_indices: NDArray[np.integer],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit preprocessing and a linear classifier on train indices only."""
    encoder = LabelEncoder().fit([targets[int(index)] for index in train_indices])
    unseen = sorted(set(targets[int(index)] for index in test_indices) - set(encoder.classes_))
    if len(encoder.classes_) < 2 or unseen or not len(test_indices):
        return {
            "status": "insufficient_or_unseen_classes",
            "training_classes": encoder.classes_.tolist(),
            "unseen_test_classes": unseen,
        }
    scaler = StandardScaler().fit(vectors[train_indices])
    train_targets = encoder.transform([targets[int(index)] for index in train_indices])
    test_targets = encoder.transform([targets[int(index)] for index in test_indices])
    model = LogisticRegression(max_iter=2000, random_state=seed).fit(
        scaler.transform(vectors[train_indices]), train_targets
    )
    predicted = model.predict(scaler.transform(vectors[test_indices]))
    return {
        "status": "complete",
        "accuracy": float(accuracy_score(test_targets, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(test_targets, predicted)),
        "train_count": len(train_indices),
        "test_count": len(test_indices),
    }
