from __future__ import annotations

import torch

from neurostate.evaluation.layers import layer_representations
from neurostate.models.layer_capture import LatentBatch


def test_layer_ablation_contracts() -> None:
    final = torch.full((2, 32, 384), 3.0)
    block = torch.full((2, 32, 384), 1.0)
    batch = LatentBatch(
        final=final,
        pre_mamba=torch.zeros_like(final),
        block_outputs=[block, final],
        query_tokens=torch.ones((2, 32, 6, 64)),
        attention=None,
    )
    layers = layer_representations(batch)
    assert set(layers) == {
        "pre_mamba",
        "block_1",
        "final",
        "mean_block_1_final",
        "query_pooled",
    }
    assert layers["query_pooled"].shape == (2, 32, 64)
    assert torch.all(layers["mean_block_1_final"] == 2)
