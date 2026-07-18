"""Numerically stable soft-DTW distance."""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray


@njit(cache=True, nogil=True)  # type: ignore[untyped-decorator,no-untyped-call]
def _soft_dtw_dynamic(cost: np.ndarray, gamma: float) -> float:
    rows, columns = cost.shape
    dynamic = np.full((rows + 1, columns + 1), np.inf)
    dynamic[0, 0] = 0.0
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            first = dynamic[row - 1, column]
            second = dynamic[row, column - 1]
            third = dynamic[row - 1, column - 1]
            minimum = min(first, second, third)
            soft_minimum = minimum - gamma * np.log(
                np.exp(-(first - minimum) / gamma)
                + np.exp(-(second - minimum) / gamma)
                + np.exp(-(third - minimum) / gamma)
            )
            dynamic[row, column] = cost[row - 1, column - 1] + soft_minimum
    return float(dynamic[-1, -1])


def soft_dtw(
    first: NDArray[np.floating], second: NDArray[np.floating], gamma: float = 1.0
) -> float:
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or not len(x) or not len(y):
        raise ValueError("soft-DTW inputs must be nonempty [time, shared_features]")
    cost = ((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=2)
    return float(_soft_dtw_dynamic(cost, gamma))
