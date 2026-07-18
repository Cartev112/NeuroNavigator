import pytest
import torch

from neurostate.models.lumamba_adapter import LuMambaAdapter


@pytest.mark.parametrize(
    ("signal", "locations", "message"),
    [
        (torch.zeros(8, 1280), torch.zeros(1, 8, 3), "signal must have shape"),
        (torch.zeros(1, 8, 1280), torch.zeros(1, 8, 2), "channel_locations"),
        (torch.zeros(1, 8, 1279), torch.zeros(1, 8, 3), "divisible"),
        (torch.zeros(1, 7, 1280), torch.zeros(1, 8, 3), "dimensions differ"),
    ],
)
def test_input_contract(signal: torch.Tensor, locations: torch.Tensor, message: str) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        LuMambaAdapter._validate_inputs(signal, locations)


def test_input_contract_rejects_nonfinite_values() -> None:
    signal = torch.zeros(1, 8, 1280)
    signal[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        LuMambaAdapter._validate_inputs(signal, torch.zeros(1, 8, 3))

