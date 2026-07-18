"""Executable released-checkpoint, layer, and robustness ablation batches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.nn.functional import cosine_similarity

from neurostate.evaluation.layers import layer_representations
from neurostate.evaluation.robustness import (
    additive_gaussian_noise,
    amplitude_scale,
    invert_derivation_polarity,
    permute_channels_consistently,
    random_channel_dropout,
    remove_named_regions,
)
from neurostate.models.checkpoint import CHECKPOINT_SHA256S
from neurostate.models.lumamba_adapter import LuMambaAdapter


def evaluate_released_checkpoints(
    upstream_root: Path,
    checkpoint_root: Path,
    signal: torch.Tensor,
    locations: torch.Tensor,
) -> dict[str, Any]:
    """Load every released objective and expose every planned layer representation."""
    report: dict[str, Any] = {}
    for filename in CHECKPOINT_SHA256S:
        adapter = LuMambaAdapter(upstream_root, checkpoint_root / filename)
        output = adapter.encode(signal, locations)
        layers = layer_representations(output)
        if adapter.checkpoint_result is None:
            raise RuntimeError("checkpoint result is unexpectedly unavailable")
        report[filename] = {
            "checkpoint_sha256": adapter.checkpoint_result.sha256,
            "finite": all(bool(torch.isfinite(value).all()) for value in layers.values()),
            "layers": {name: list(value.shape) for name, value in layers.items()},
        }
    return report


def _similarity(reference: torch.Tensor, value: torch.Tensor) -> float:
    return float(cosine_similarity(reference.flatten()[None], value.flatten()[None]).item())


def evaluate_channel_robustness(
    adapter: LuMambaAdapter,
    signal: torch.Tensor,
    locations: torch.Tensor,
    channel_names: list[str],
    *,
    seeds: tuple[int, ...] = (7, 23, 101, 2026),
) -> dict[str, Any]:
    """Run every required channel intervention against a frozen reference output."""
    if signal.shape[0] != 1 or locations.shape[0] != 1:
        raise ValueError("robustness evaluation expects one model window")
    reference = adapter.encode(signal, locations).final
    signal_array = signal[0].cpu().numpy()
    location_array = locations[0].cpu().numpy()
    report: dict[str, Any] = {"random_channel_dropout": {}}
    for fraction in (0.1, 0.25, 0.5):
        report["random_channel_dropout"][str(fraction)] = []
        for seed in seeds:
            intervened, mask = random_channel_dropout(signal_array, fraction, seed)
            value = adapter.encode(torch.from_numpy(intervened)[None], locations).final
            report["random_channel_dropout"][str(fraction)].append(
                {
                    "seed": seed,
                    "dropped_channels": int(mask.sum()),
                    "cosine": _similarity(reference, value),
                }
            )
    for region in ("temporal", "frontal"):
        intervened, removed = remove_named_regions(signal_array, channel_names, region)
        value = adapter.encode(torch.from_numpy(intervened)[None], locations).final
        report[f"remove_{region}"] = {
            "channels": removed,
            "cosine": _similarity(reference, value),
        }
    permuted_signal, permuted_locations, order = permute_channels_consistently(
        signal_array, location_array, seeds[0]
    )
    permuted = adapter.encode(
        torch.from_numpy(permuted_signal)[None], torch.from_numpy(permuted_locations)[None]
    ).final
    report["consistent_channel_permutation"] = {
        "order": order.tolist(),
        "exactly_equal": bool(torch.equal(reference, permuted)),
        "cosine": _similarity(reference, permuted),
    }
    noisy = additive_gaussian_noise(signal_array, 0.1, seeds[0])
    report["gaussian_noise_0.1sd"] = _similarity(
        reference, adapter.encode(torch.from_numpy(noisy)[None], locations).final
    )
    report["amplitude_scaling"] = {
        str(factor): _similarity(
            reference,
            adapter.encode(
                torch.from_numpy(amplitude_scale(signal_array, factor))[None], locations
            ).final,
        )
        for factor in (0.5, 2.0)
    }
    inverted = invert_derivation_polarity(signal_array, 0)
    report["single_derivation_polarity"] = {
        "channel": channel_names[0],
        "cosine": _similarity(
            reference, adapter.encode(torch.from_numpy(inverted)[None], locations).final
        ),
    }
    return report
