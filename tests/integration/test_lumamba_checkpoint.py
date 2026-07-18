from pathlib import Path

import pytest
import torch

from neurostate.models.checkpoint import CHECKPOINT_FILENAME
from neurostate.models.lumamba_adapter import LuMambaAdapter
from neurostate.paths import ARTIFACT_ROOT
from neurostate.reproducibility import seed_everything

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ARTIFACT_ROOT / "checkpoints" / "lumamba" / CHECKPOINT_FILENAME
UPSTREAM = ROOT / "third_party" / "BioFoundation"

pytestmark = [
    pytest.mark.checkpoint,
    pytest.mark.skipif(not CHECKPOINT.is_file(), reason="licensed checkpoint not downloaded"),
]


@pytest.fixture(scope="module")
def adapter() -> LuMambaAdapter:
    seed_everything(42)
    return LuMambaAdapter(UPSTREAM, CHECKPOINT)


def test_checkpoint_loads_every_encoder_key(adapter: LuMambaAdapter) -> None:
    assert adapter.checkpoint_result is not None
    assert adapter.checkpoint_result.missing_keys == ()
    assert adapter.checkpoint_result.unexpected_keys == ()
    assert all(not parameter.requires_grad for parameter in adapter.parameters())


@pytest.mark.parametrize("batch_size", [1, 2])
def test_shape_finiteness_and_intermediate_contract(
    adapter: LuMambaAdapter, batch_size: int
) -> None:
    signal = torch.randn(batch_size, 8, 1280)
    locations = torch.randn(batch_size, 8, 3)
    output = adapter.encode(signal, locations)
    assert output.final.shape == (batch_size, 32, 384)
    assert output.pre_mamba is not None and output.pre_mamba.shape == output.final.shape
    assert [item.shape for item in output.block_outputs] == [output.final.shape] * 2
    assert output.query_tokens is not None
    assert output.query_tokens.shape == (batch_size, 32, 6, 64)
    assert output.attention is not None
    assert output.attention.shape == (batch_size, 32, 6, 8)
    assert torch.isfinite(output.final).all()


def test_eval_inference_is_bitwise_deterministic(adapter: LuMambaAdapter) -> None:
    signal = torch.randn(1, 8, 1280)
    locations = torch.randn(1, 8, 3)
    first = adapter.encode(signal, locations).final
    second = adapter.encode(signal, locations).final
    assert torch.equal(first, second)


def test_consistent_channel_permutation_is_invariant(adapter: LuMambaAdapter) -> None:
    signal = torch.randn(1, 8, 1280)
    locations = torch.randn(1, 8, 3)
    permutation = torch.tensor([5, 2, 7, 0, 3, 1, 6, 4])
    original = adapter.encode(signal, locations).final
    permuted = adapter.encode(signal[:, permutation], locations[:, permutation]).final
    # MultiheadAttention changes floating-point reduction order after a channel
    # permutation; the observed error is at single-precision roundoff scale.
    torch.testing.assert_close(original, permuted, rtol=1e-4, atol=1e-5)


def test_adapter_cannot_be_switched_to_training_mode(adapter: LuMambaAdapter) -> None:
    adapter.train(True)
    assert not adapter.training
    assert not adapter.model.training
