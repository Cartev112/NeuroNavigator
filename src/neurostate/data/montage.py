"""Bipolar channel canonicalization and standard-coordinate resolution."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import mne
import numpy as np
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)

LEGACY_TO_MODERN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
PREFIX_PATTERN = re.compile(r"^EEG\s*", re.IGNORECASE)
REFERENCE_SUFFIX_PATTERN = re.compile(r"-(?:REF|LE)$", re.IGNORECASE)
INDEX_SUFFIX_PATTERN = re.compile(r"-(?:0|1)$")
SEPARATOR_PATTERN = re.compile(r"\s*-\s*")
COMMON_REFERENCE_ENDPOINTS = {"CS2"}


class UnresolvedChannelError(ValueError):
    pass


@dataclass(frozen=True)
class ChannelResolution:
    original_name: str
    canonical_name: str
    coordinate: NDArray[np.float64] | None
    excluded_reason: str | None = None


def normalize_electrode_name(name: str) -> str:
    cleaned = PREFIX_PATTERN.sub("", name.strip().upper())
    cleaned = REFERENCE_SUFFIX_PATTERN.sub("", cleaned)
    cleaned = INDEX_SUFFIX_PATTERN.sub("", cleaned)
    cleaned = cleaned.strip(" ._")
    return LEGACY_TO_MODERN.get(cleaned, cleaned)


def normalize_channel_name(name: str) -> str:
    cleaned = PREFIX_PATTERN.sub("", name.strip().upper())
    cleaned = REFERENCE_SUFFIX_PATTERN.sub("", cleaned)
    cleaned = INDEX_SUFFIX_PATTERN.sub("", cleaned)
    parts = SEPARATOR_PATTERN.split(cleaned)
    if len(parts) == 1:
        return normalize_electrode_name(parts[0])
    if len(parts) != 2 or not all(parts):
        raise UnresolvedChannelError(f"cannot parse channel label {name!r}")
    # Preserve endpoint order and therefore bipolar polarity.
    return "-".join(normalize_electrode_name(part) for part in parts)


def standard_positions() -> dict[str, NDArray[np.float64]]:
    montage = mne.channels.make_standard_montage("standard_1005")
    return {
        name.upper(): np.asarray(position, dtype=np.float64)
        for name, position in montage.get_positions()["ch_pos"].items()
    }


def bipolar_coordinate(
    channel_name: str, positions: dict[str, NDArray[np.float64]] | None = None
) -> NDArray[np.float64]:
    canonical = normalize_channel_name(channel_name)
    endpoints = canonical.split("-")
    if len(endpoints) != 2:
        raise UnresolvedChannelError(f"expected bipolar channel, got {channel_name!r}")
    available = positions or standard_positions()
    reference_endpoints = [
        endpoint for endpoint in endpoints if endpoint in COMMON_REFERENCE_ENDPOINTS
    ]
    known_endpoints = [endpoint for endpoint in endpoints if endpoint in available]
    if len(reference_endpoints) == 1 and len(known_endpoints) == 1:
        # CHB-MIT occasionally switches from bipolar derivations to a common
        # CS2 reference. The spatial location of a referential channel is the
        # active electrode, not a midpoint with the non-scalp reference.
        return available[known_endpoints[0]].copy().astype(np.float64)
    missing = [endpoint for endpoint in endpoints if endpoint not in available]
    if missing:
        raise UnresolvedChannelError(
            f"unresolved electrode endpoint(s) {missing} in channel {channel_name!r}"
        )
    return ((available[endpoints[0]] + available[endpoints[1]]) / 2.0).astype(np.float64)


def resolve_channels(channel_names: list[str]) -> list[ChannelResolution]:
    positions = standard_positions()
    resolutions: list[ChannelResolution] = []
    for original in channel_names:
        try:
            canonical = normalize_channel_name(original)
            coordinate = (
                bipolar_coordinate(canonical, positions)
                if "-" in canonical
                else positions[canonical].copy()
            )
            resolutions.append(ChannelResolution(original, canonical, coordinate))
        except (KeyError, UnresolvedChannelError) as error:
            canonical = normalize_electrode_name(original)
            LOGGER.warning("excluding unresolved EEG channel %s: %s", original, error)
            resolutions.append(ChannelResolution(original, canonical, None, str(error)))
    return resolutions
