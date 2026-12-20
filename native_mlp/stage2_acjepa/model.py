"""One-step action-conditioned JEPA, not a synthetic radial-basis regression.

Context and target states are real, frozen CLIP block outputs on a shared
weighted skeleton, before and after a legal primitive intervention.
All 197 tokens are retained; predictor internal width is 512.
Only the primitive's Lorentz coordinate is exposed to the predictor.
No task ID, absolute layer ID, learned query bank, prototypes or Fermi-Dirac gate.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

# Reuse only the numerical Lorentz operations, never the legacy predictor.
from ..stage2_jepa.model import (
    lorentz_exp_origin, lorentz_log_origin, lorentz_pairwise_distance,
)
from ..common.native_ops import quick_gelu_exact


def _init_tangent_linear(layer: nn.Linear) -> None:
    # Keep initial radii inside the numerical cap; this is an initialization,
    # not a prescribed radial semantics or a constraint on learned clusters.
    nn.init.xavier_uniform_(layer.weight, gain=0.2)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class PrimitiveActionEncoder(nn.Module):
    """Encode primitive behavior, not common image features or a layer label.

    A QuickGELU MLP atom is rank one in the output channel:
    phi_u(h) = a_u(h) * w_u. Its signed normalized activation pattern and
    normalized write direction, together with response energy, describe its
    sampled function. The read projection sees every token; reference-image
    pooling is data-dependent, without learnable query slots.
    """
    def __init__(self, d_model=768, num_tokens=197, hidden_dim=512,
                 lorentz_dim=64, heads=8, curvature=1.0, max_norm=5.5,
                 energy_mode="mult", amp_scale=1.0):
        super().__init__()
        if energy_mode not in ("none", "mult"):
            raise ValueError(f"Unsupported energy_mode={energy_mode!r}; expected 'none' or 'mult'")
        if not amp_scale > 0:
            raise ValueError("amp_scale must be positive")
        self.num_tokens = num_tokens
        self.curvature = curvature
        self.max_norm = max_norm
        self.energy_mode = energy_mode
        self.amp_scale = float(amp_scale)
        self.read_pattern = nn.Linear(num_tokens, hidden_dim, bias=False)
        self.write_direction = nn.Linear(d_model, hidden_dim, bias=False)
        self.ref_encoder = nn.TransformerEncoderLayer(
            hidden_dim, heads, hidden_dim * 2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.ref_score = nn.Linear(hidden_dim, 1)
        self.to_tangent = nn.Sequential(nn.LayerNorm(hidden_dim),
                                        nn.Linear(hidden_dim, lorentz_dim))
        _init_tangent_linear(self.to_tangent[-1])

    def forward(self, h_ref, r, b1, w):
        # h_ref [M,T,D], r,w [K,D], b1 [K]
        if h_ref.ndim != 3 or h_ref.shape[1] != self.num_tokens:
            raise ValueError("Reference states must retain all configured tokens")
        if r.ndim != 2 or w.shape != r.shape or b1.shape != (r.shape[0],):
            raise ValueError("Invalid RW atom shapes")
        a = quick_gelu_exact(torch.einsum("mtd,kd->kmt", h_ref, r) + b1[:, None, None])
        ar = a.square().mean(dim=(1, 2), keepdim=True).add(1e-12).sqrt()
        wr_rms = w.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt()
        rp = self.read_pattern(a / ar)                         # [K,M,512]
        wp = self.write_direction(w / wr_rms)                  # [K,512]
        # Pair signed read and write factors without any dense additive energy vector.
        ref = rp * wp[:, None, :]
        if self.energy_mode == "mult":
            amp = (ar.squeeze(-1) * wr_rms) / self.amp_scale   # [K,1]
            ref = ref * amp[:, :, None]
        ref = self.ref_encoder(ref)
        pooled = (torch.softmax(self.ref_score(ref), dim=1) * ref).sum(dim=1)
        return lorentz_exp_origin(self.to_tangent(pooled), c=self.curvature,
                                  max_norm=self.max_norm)


class ActionConditionedPredictor(nn.Module):
    """Actual observed tokens and one genuine action token per candidate.

    Lorentz attention over real source tokens provides a normalized geometric
    read. The action coordinate also enters as the action token (like AC-JEPA);
    there is no raw RW bypass. Full source/observation token inputs are preserved.
    The residual output is an implementation of next-state prediction.
    """
    def __init__(self, d_model=768, num_tokens=197, hidden_dim=512,
                 lorentz_dim=64, heads=8, blocks=2, curvature=1.0,
                 max_norm=5.5, temperature=1.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.num_tokens = num_tokens
        self.curvature = curvature
        self.max_norm = max_norm
        self.temperature = temperature
        self.source_proj = nn.Linear(d_model, hidden_dim)
        self.before_proj = nn.Linear(d_model, hidden_dim)
        self.source_norm = nn.LayerNorm(hidden_dim)
        self.before_norm = nn.LayerNorm(hidden_dim)
        self.position = nn.Parameter(torch.randn(1, num_tokens, hidden_dim) * .02)
        self.key_tangent = nn.Linear(hidden_dim, lorentz_dim)
        _init_tangent_linear(self.key_tangent)
        self.action_proj = nn.Linear(lorentz_dim + 2, hidden_dim)
        self.action_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                hidden_dim, heads, hidden_dim * 2, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(blocks)
        ])
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim),
                                    nn.Linear(hidden_dim, d_model))

    def forward(self, h_source, state_before, z_action, gamma, horizon):
        # One context; K real candidate actions. No synthetic query axis.
        # h_source, state_before [T,D]; z_action [K,65].
        if h_source.shape != state_before.shape or h_source.shape[0] != self.num_tokens:
            raise ValueError("Source and observed states must contain aligned full tokens")
        k = z_action.shape[0]
        s = self.source_norm(self.source_proj(h_source))
        b = self.before_norm(self.before_proj(state_before))
        source_keys = lorentz_exp_origin(self.key_tangent(s), c=self.curvature,
                                         max_norm=self.max_norm)
        # [K,T]; normalization is over genuine input tokens, not candidates.
        distances = lorentz_pairwise_distance(z_action, source_keys, c=self.curvature)
        attention = torch.softmax(-distances / self.temperature, dim=-1)
        context = attention @ s
        gamma = torch.as_tensor(gamma, dtype=z_action.dtype, device=z_action.device)
        horizon = torch.as_tensor(horizon, dtype=z_action.dtype, device=z_action.device)
        gamma = gamma.reshape(1).expand(k)
        horizon = horizon.reshape(1).expand(k)
        a = self.action_proj(torch.cat([
            lorentz_log_origin(z_action, c=self.curvature),
            gamma[:, None], horizon[:, None],
        ], dim=-1))
        a = self.action_norm(a + context)
        # The candidate is a real action token, not one of an arbitrary bank.
        # The same action conditions each patch; the transformer then models
        # dependencies among the action and the complete current token state.
        x = (s + b + self.position.squeeze(0)).unsqueeze(0) + a[:, None, :]
        x = torch.cat([a[:, None, :], x], dim=1)
        for block in self.blocks:
            x = block(x)
        delta = self.output(x[:, 1:, :]) * gamma.tanh()[:, None, None]
        return {"delta_normalized": delta, "token_attention": attention,
                "action_to_state_distance": distances}


class ActionJEPA(nn.Module):
    def __init__(self, d_model=768, num_tokens=197, hidden_dim=512,
                 lorentz_dim=64, heads=8, blocks=2, curvature=1.0,
                 max_norm=5.5, temperature=1.0, energy_mode="mult", amp_scale=1.0):
        super().__init__()
        self.encoder = PrimitiveActionEncoder(
            d_model, num_tokens, hidden_dim, lorentz_dim, heads, curvature, max_norm,
            energy_mode=energy_mode, amp_scale=amp_scale,
        )
        self.predictor = ActionConditionedPredictor(
            d_model, num_tokens, hidden_dim, lorentz_dim, heads, blocks,
            curvature, max_norm, temperature,
        )

    @staticmethod
    def next_state(state_before, delta_normalized, scale):
        return state_before.unsqueeze(0) + scale * delta_normalized
