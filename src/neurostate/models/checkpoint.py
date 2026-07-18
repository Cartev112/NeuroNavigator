"""Licensed checkpoint acquisition and strict encoder loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from safetensors.torch import load_file
from torch import nn

from neurostate.reproducibility import sha256_file

CHECKPOINT_FILENAME = "LuMamba_LeJEPA_reconstruction_300slices.safetensors"
CHECKPOINT_REPO = "PulpBio/LuMamba"
CHECKPOINT_REVISION = "fd3da57e346d4930b8cec5629ebeb14512b0d809"
CHECKPOINT_SHA256 = "352451401ca7dd31dbdef853be2aff993fdb68d4e365fe116a9512ad0fd04c44"
CHECKPOINT_SHA256S = {
    "LuMamba_ReconstructionOnly.safetensors": (
        "f4db415bb7bfecb9625f25ad156372d3f1ceaf6a1fbbb97d0fe5bdab14cfd4d6"
    ),
    "LuMamba_LeJEPAOnly_128slices.safetensors": (
        "6256aaa8bbaa61f352304e0ae6bfc9e696956006aec9270e5a5e1286f48f3027"
    ),
    "LuMamba_LeJEPA_reconstruction_128slices.safetensors": (
        "72b97c9b9cb1ff67b8fafbdd183d5f4016285fd4cd97bdb467defd8d404b89fa"
    ),
    CHECKPOINT_FILENAME: CHECKPOINT_SHA256,
}


@dataclass(frozen=True)
class CheckpointLoadResult:
    path: Path
    sha256: str
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]


def verify_checkpoint(path: Path, expected_sha256: str | None = None) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"LuMamba checkpoint not found at {path}. Run scripts/download_weights.py first."
        )
    if expected_sha256 is None:
        expected_sha256 = CHECKPOINT_SHA256S.get(path.name)
        if expected_sha256 is None:
            raise ValueError(f"unregistered LuMamba checkpoint filename: {path.name}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"checkpoint SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def _strip_training_prefix(key: str) -> str:
    for prefix in ("model.model.", "module.model.", "model.", "module."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_encoder_checkpoint(model: nn.Module, path: Path) -> CheckpointLoadResult:
    digest = verify_checkpoint(path)
    raw = load_file(str(path), device="cpu")
    state = {_strip_training_prefix(key): value for key, value in raw.items()}

    # Reconstruction-only components are irrelevant to encode() and are allowed
    # to differ. Every encoder parameter must still load exactly.
    incompatible = model.load_state_dict(state, strict=False)
    allowed_missing_prefixes = ("decoder_head.", "channel_emb.")
    missing = tuple(
        key for key in incompatible.missing_keys if not key.startswith(allowed_missing_prefixes)
    )
    unexpected = tuple(
        key for key in incompatible.unexpected_keys if not key.startswith(allowed_missing_prefixes)
    )
    if missing or unexpected:
        raise RuntimeError(
            "checkpoint is incompatible with the pinned LuMamba encoder; "
            f"missing={missing}, unexpected={unexpected}"
        )
    return CheckpointLoadResult(path, digest, missing, unexpected)
