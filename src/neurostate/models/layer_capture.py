"""Typed containers for encoder layer capture."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class LatentBatch:
    final: Tensor
    pre_mamba: Tensor | None
    block_outputs: list[Tensor]
    query_tokens: Tensor | None
    attention: Tensor | None

