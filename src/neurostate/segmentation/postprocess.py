"""Boundary separation and duration constraints."""

from __future__ import annotations

from itertools import pairwise
from typing import cast

import numpy as np
from numpy.typing import NDArray


def merge_close_boundaries(
    boundaries: list[int], score: NDArray[np.floating], minimum_separation: int
) -> list[int]:
    if not boundaries:
        return []
    retained: list[int] = []
    for boundary in sorted(set(boundaries)):
        if not retained or boundary - retained[-1] >= minimum_separation:
            retained.append(boundary)
        elif np.nan_to_num(score[boundary], nan=-np.inf) > np.nan_to_num(
            score[retained[-1]], nan=-np.inf
        ):
            retained[-1] = boundary
    return retained


def _centroid(values: NDArray[np.floating], start: int, end: int) -> NDArray[np.float64]:
    return cast(NDArray[np.float64], np.asarray(values[start:end], dtype=np.float64).mean(axis=0))


def enforce_episode_durations(
    boundaries: list[int],
    trajectory: NDArray[np.floating],
    change_score: NDArray[np.floating],
    *,
    minimum_duration: int,
    maximum_duration: int,
    protected_boundaries: set[int] | None = None,
) -> list[int]:
    total = len(trajectory)
    protected = protected_boundaries or set()
    points = [0, *sorted(boundary for boundary in boundaries if 0 < boundary < total), total]
    while len(points) > 2:
        short_index = next(
            (
                index
                for index, (start, end) in enumerate(pairwise(points))
                if end - start < minimum_duration
            ),
            None,
        )
        if short_index is None:
            break
        start, end = points[short_index], points[short_index + 1]
        removable: list[tuple[float, int]] = []
        current = _centroid(trajectory, start, end)
        if short_index > 0 and start not in protected:
            previous = _centroid(trajectory, points[short_index - 1], start)
            removable.append((float(np.linalg.norm(current - previous)), short_index))
        if short_index + 1 < len(points) - 1 and end not in protected:
            following = _centroid(trajectory, end, points[short_index + 2])
            removable.append((float(np.linalg.norm(current - following)), short_index + 1))
        if not removable:
            break
        _, remove_index = min(removable)
        points.pop(remove_index)

    while True:
        overlong = next(
            (
                (index, start, end)
                for index, (start, end) in enumerate(pairwise(points))
                if end - start > maximum_duration
            ),
            None,
        )
        if overlong is None:
            break
        index, start, end = overlong
        low = start + minimum_duration
        high = end - minimum_duration
        if low >= high:
            split = start + (end - start) // 2
        else:
            internal = np.nan_to_num(change_score[low:high], nan=-np.inf)
            split = low + int(np.argmax(internal))
        points.insert(index + 1, split)
    return points[1:-1]
