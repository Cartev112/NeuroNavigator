"""Named LuMamba layer-ablation representations."""

from __future__ import annotations

import torch
from torch import Tensor

from neurostate.models.layer_capture import LatentBatch


def layer_representations(batch: LatentBatch) -> dict[str, Tensor]:
    if batch.pre_mamba is None or batch.query_tokens is None or not batch.block_outputs:
        raise ValueError("layer ablation requires intermediate and query-token capture")
    block_one = batch.block_outputs[0]
    return {
        "pre_mamba": batch.pre_mamba,
        "block_1": block_one,
        "final": batch.final,
        "mean_block_1_final": torch.stack([block_one, batch.final]).mean(dim=0),
        "query_pooled": batch.query_tokens.mean(dim=2),
    }
