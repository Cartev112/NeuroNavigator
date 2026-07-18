"""Frozen LuMamba adapter exposing temporally resolved intermediate layers."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import torch
from einops import rearrange
from torch import Tensor, nn

from neurostate.models.checkpoint import CheckpointLoadResult, load_encoder_checkpoint
from neurostate.models.layer_capture import LatentBatch


def _import_upstream_lumamba(upstream_root: Path) -> type[nn.Module]:
    root = upstream_root.resolve()
    model_file = root / "models" / "LuMamba.py"
    if not model_file.is_file():
        raise FileNotFoundError(
            f"pinned BioFoundation source is missing at {root}; initialize the Git submodule"
        )

    try:
        importlib.import_module("mamba_ssm")
    except (ImportError, OSError):
        from neurostate.models.reference_mamba import Mamba

        fallback = types.ModuleType("mamba_ssm")
        fallback.Mamba = Mamba  # type: ignore[attr-defined]
        sys.modules["mamba_ssm"] = fallback

    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    module = importlib.import_module("models.LuMamba")
    return module.LuMamba  # type: ignore[no-any-return]


class LuMambaAdapter(nn.Module):
    """Read-only facade around the pinned official LuMamba architecture."""

    def __init__(
        self,
        upstream_root: Path,
        checkpoint_path: Path | None = None,
        *,
        capture_attention: bool = True,
    ) -> None:
        super().__init__()
        lumamba = _import_upstream_lumamba(upstream_root)
        self.model: Any = lumamba(
            patch_size=40,
            num_queries=6,
            embed_dim=64,
            num_heads=2,
            mlp_ratio=4.0,
            drop_path=0.0,
            exp=2,
            num_blocks=2,
            bidirectional=True,
            bidirectional_strategy="add",
            num_classes=0,
        )
        self.capture_attention = capture_attention
        self.checkpoint_result: CheckpointLoadResult | None = None
        if checkpoint_path is not None:
            self.checkpoint_result = load_encoder_checkpoint(self.model, checkpoint_path)
        self.freeze()

    def freeze(self) -> None:
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> LuMambaAdapter:
        # The public integration is intentionally frozen even if a parent module
        # enters training mode.
        super().train(False)
        self.model.eval()
        return self

    def encode(self, signal: Tensor, channel_locations: Tensor) -> LatentBatch:
        self._validate_inputs(signal, channel_locations)
        batch = signal.shape[0]
        with torch.inference_mode():
            tokens, _ = self.model.prepare_tokens(signal, channel_locations, mask=None)
            query_tokens, attention = self.model.cross_attn(tokens)
            sequence = rearrange(query_tokens, "(b s) q e -> b s (q e)", b=batch)
            pre_mamba = sequence
            block_outputs: list[Tensor] = []
            for block, norm in zip(self.model.mamba_blocks, self.model.norm_layers, strict=True):
                sequence = sequence + block(norm(sequence))
                block_outputs.append(sequence)

            query_view = rearrange(query_tokens, "(b s) q e -> b s q e", b=batch)
            attention_view = None
            if self.capture_attention:
                attention_view = rearrange(attention, "(b s) q c -> b s q c", b=batch)

        result = LatentBatch(
            final=sequence,
            pre_mamba=pre_mamba,
            block_outputs=block_outputs,
            query_tokens=query_view,
            attention=attention_view,
        )
        self._validate_outputs(result, batch, signal.shape[-1] // 40, signal.shape[1])
        return result

    def forward(self, signal: Tensor, channel_locations: Tensor) -> LatentBatch:
        return self.encode(signal, channel_locations)

    @staticmethod
    def _validate_inputs(signal: Tensor, channel_locations: Tensor) -> None:
        if signal.ndim != 3:
            raise ValueError(f"signal must have shape [B,C,T], got {tuple(signal.shape)}")
        if channel_locations.ndim != 3 or channel_locations.shape[-1] != 3:
            raise ValueError(
                "channel_locations must have shape [B,C,3], "
                f"got {tuple(channel_locations.shape)}"
            )
        if signal.shape[:2] != channel_locations.shape[:2]:
            raise ValueError("signal and channel_locations batch/channel dimensions differ")
        if signal.shape[-1] % 40:
            raise ValueError("signal length must be divisible by the 40-sample patch size")
        if not torch.is_floating_point(signal) or not torch.is_floating_point(channel_locations):
            raise TypeError("signal and channel_locations must be floating-point tensors")
        if not torch.isfinite(signal).all() or not torch.isfinite(channel_locations).all():
            raise ValueError("model inputs must be finite")

    @staticmethod
    def _validate_outputs(result: LatentBatch, batch: int, patches: int, channels: int) -> None:
        expected = (batch, patches, 384)
        if tuple(result.final.shape) != expected:
            raise RuntimeError(
                f"unexpected final latent shape: {tuple(result.final.shape)} != {expected}"
            )
        if len(result.block_outputs) != 2:
            raise RuntimeError("LuMamba-Tiny must expose exactly two block outputs")
        tensors: list[Tensor] = [result.final, *result.block_outputs]
        if result.pre_mamba is not None:
            tensors.append(result.pre_mamba)
        if result.query_tokens is not None:
            if tuple(result.query_tokens.shape) != (batch, patches, 6, 64):
                raise RuntimeError("unexpected query-token shape")
            tensors.append(result.query_tokens)
        if result.attention is not None:
            if tuple(result.attention.shape) != (batch, patches, 6, channels):
                raise RuntimeError("unexpected attention shape")
            tensors.append(result.attention)
        if not all(torch.isfinite(tensor).all() for tensor in tensors):
            raise RuntimeError("LuMamba produced nonfinite output")
