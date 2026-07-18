"""Portable PyTorch reference for the Mamba v1 layer used by LuMamba.

This deliberately mirrors the parameter names and recurrence of
``mamba_ssm.Mamba``. It is only installed as a compatibility backend when the
official optimized package cannot be imported (notably native Windows).
"""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Mamba(nn.Module):
    """State-dict-compatible, inference-oriented Mamba v1 implementation."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
        **_: object,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=conv_bias,
        )
        self.activation = "silu"
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError(f"unsupported dt_init: {dt_init}")
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inverse_softplus = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inverse_softplus)

        a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states: Tensor, inference_params: object | None = None) -> Tensor:
        if inference_params is not None:
            raise NotImplementedError("reference Mamba does not support incremental inference")
        batch, length, _ = hidden_states.shape
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        x = x.transpose(1, 2)
        x = self.conv1d(x)[..., :length]
        x = F.silu(x).transpose(1, 2)

        projected = self.x_proj(x)
        dt_raw, b_coeff, c_coeff = torch.split(
            projected, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(F.linear(dt_raw, self.dt_proj.weight, self.dt_proj.bias))
        a = -torch.exp(self.A_log.float())
        state = torch.zeros(
            batch, self.d_inner, self.d_state, device=x.device, dtype=torch.float32
        )
        outputs: list[Tensor] = []
        for step in range(length):
            delta_t = delta[:, step].float()
            x_t = x[:, step].float()
            transition = torch.exp(delta_t.unsqueeze(-1) * a.unsqueeze(0))
            drive = delta_t.unsqueeze(-1) * b_coeff[:, step].float().unsqueeze(1)
            state = transition * state + drive * x_t.unsqueeze(-1)
            y_t = (state * c_coeff[:, step].float().unsqueeze(1)).sum(dim=-1)
            y_t = y_t + self.D.float().unsqueeze(0) * x_t
            y_t = y_t * F.silu(z[:, step].float())
            outputs.append(y_t.to(hidden_states.dtype))
        return cast(Tensor, self.out_proj(torch.stack(outputs, dim=1)))
