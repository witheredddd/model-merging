"""Action-conditioned subgraph predictor in Lorentz-64D tangent space."""
from __future__ import annotations

import torch
from torch import nn
from .geometry import lorentz_distance, lorentz_log_origin, smooth_exp


class _ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ActionConditionedSubgraphPredictor(nn.Module):
    """Predicts target effect subgraph z_hat_T from (z_C, z_S, action_meta) in L^{64}.

    action_meta: [B, 4] = [mean_gamma, max_gamma, log1p(|S|), d_L(z_C, z_S)]
    """

    def __init__(
        self,
        lorentz_dim: int = 64,
        hidden_dim: int = 512,
        curvature: float = 1.0,
        max_norm: float = 5.5,
        meta_dim: int = 4,
    ):
        super().__init__()
        self.lorentz_dim = int(lorentz_dim)
        self.hidden_dim = int(hidden_dim)
        self.curvature = float(curvature)
        self.max_norm = float(max_norm)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(lorentz_dim * 2 + meta_dim),
            nn.Linear(lorentz_dim * 2 + meta_dim, hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(_ResBlock(hidden_dim), _ResBlock(hidden_dim), _ResBlock(hidden_dim))
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, lorentz_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_c: torch.Tensor, z_s: torch.Tensor, action_meta: torch.Tensor) -> torch.Tensor:
        u_c = lorentz_log_origin(z_c, curvature=self.curvature)
        u_s = lorentz_log_origin(z_s, curvature=self.curvature)
        d_cs = lorentz_distance(z_c, z_s, curvature=self.curvature)[..., None]
        if action_meta.shape[-1] == 3:
            meta = torch.cat([action_meta.to(u_s.dtype), d_cs.to(u_s.dtype)], dim=-1)
        else:
            meta = action_meta.to(u_s.dtype)
        h = self.in_proj(torch.cat([u_c, u_s, meta], dim=-1))
        du = self.out_proj(self.out_norm(self.blocks(h)))
        return smooth_exp(u_s + du, curvature=self.curvature, max_norm=self.max_norm)
