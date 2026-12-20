"""Lorentz-64D Manifold, 197-Token Behavior Encoder & Strength-Conditioned Fermi-Dirac Predictor (`stage2_jepa/model.py`).

Implements the finalized Stage 2 equations with continuous shared strength `gamma` and `Gamma_S`:
1. Intrinsic Primitive Behavior Encoding (all 197 tokens, 512-d Attention, NO task IDs / prototypes):
       z_u = Exp_o( E_theta( { h, phi_u(h) }_{h in H_ref} ) ) in L^{64}
   `z_u` is a static hyperbolic coordinate of primitive u (independent of gamma or combination S).

2. Strength- & Context-Conditioned Hyperbolic Dynamics Prediction:
       {(s_r, v_r)}_{r=1}^R    = P_phi( H^0(x), Z_S, Gamma_S, gamma, b )
       D_hat_{S, u, gamma}^b(x) = sum_{r=1}^R sigmoid( (rho - d_L(s_r, z_u)) / tau ) * v_r
   - `Gamma_S` (strengths of already-selected primitives in S) conditions context tokens alongside `Z_S`.
   - `gamma` (candidate shared strength) conditions dynamic query-value generation AND multiplies a
     zero-anchored smooth gate `tanh(gamma)` so `D_hat(gamma = 0) == 0` while allowing nonlinear
     downstream saturation.
   - Candidate u enters STRICTLY via its Lorentz coordinate `z_u` in `d_L(s_r, z_u)`.
   - Enforces fixed positive temperature `tau >= min_tau_floor > 0` (registered non-trainable buffer)
     and strict upper bound `sum_{r=1}^R ||v_r||_2 <= max_total_value_norm`.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common.native_ops import quick_gelu_exact


# =============================================================================
# 1. Numerically Stable Lorentz-64D Hyperboloid Operations (L_c^d subset R^{d+1})
# =============================================================================

def lorentz_inner(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Minkowski inner product <u, v>_L = -u_0 * v_0 + <u_{1:}, v_{1:}>_2 along last axis."""
    return -u[..., 0] * v[..., 0] + (u[..., 1:] * v[..., 1:]).sum(dim=-1)


def lorentz_exp_origin(
    v_tan: torch.Tensor,
    c: float = 1.0,
    max_norm: float = 5.5,
) -> torch.Tensor:
    """Maps Euclidean tangent vector v in T_o L_c^d (~= R^d) onto L_c^d subset R^{d+1}."""
    sqrt_c = math.sqrt(c)
    norm = torch.sqrt((v_tan * v_tan).sum(dim=-1, keepdim=True) + 1e-14)
    cap_scale = torch.clamp(max_norm / norm, max=1.0)
    v_safe = v_tan * cap_scale
    nu = sqrt_c * (norm * cap_scale)

    sinh_over_nu = torch.where(
        nu > 1e-4,
        torch.sinh(nu) / nu.clamp_min(1e-4),
        1.0 + (nu * nu) / 6.0,
    )
    z_spatial = sinh_over_nu * v_safe
    z0 = torch.sqrt((1.0 / c) + (z_spatial * z_spatial).sum(dim=-1, keepdim=True))
    return torch.cat([z0, z_spatial], dim=-1)


def lorentz_log_origin(z: torch.Tensor, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Logarithmic map Log_o^c(z) from L_c^d subset R^{d+1} back to T_o L_c^d (~= R^d)."""
    sqrt_c = math.sqrt(c)
    z0 = z[..., :1]
    z_sp = z[..., 1:]
    alpha = torch.clamp(sqrt_c * z0, min=1.0 + eps)
    dist = torch.acosh(alpha) / sqrt_c
    sp_norm = torch.sqrt((z_sp * z_sp).sum(dim=-1, keepdim=True) + 1e-14)
    return dist * (z_sp / sp_norm)


def lorentz_origin_radius(z: torch.Tensor, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Geodesic distance d_L(o, z) from the hyperboloid origin o = (1/sqrt(c), 0, ..., 0)."""
    sqrt_c = math.sqrt(c)
    alpha = torch.clamp(sqrt_c * z[..., 0], min=1.0 + eps)
    return torch.acosh(alpha) / sqrt_c


def lorentz_pairwise_distance(
    queries: torch.Tensor,
    candidates: torch.Tensor,
    c: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Computes pairwise Lorentz geodesic distances d_L(s_r, z_u) -> [B, R, K] (or [R, K])."""
    squeeze_batch = False
    if queries.dim() == 2 and candidates.dim() == 2:
        queries = queries.unsqueeze(0)
        candidates = candidates.unsqueeze(0)
        squeeze_batch = True
    elif queries.dim() == 3 and candidates.dim() == 2:
        candidates = candidates.unsqueeze(0).expand(queries.shape[0], -1, -1)

    q0 = queries[..., :1]
    c0 = candidates[..., :1].transpose(1, 2)
    spatial_dot = torch.bmm(queries[..., 1:], candidates[..., 1:].transpose(1, 2))
    neg_minkowski = q0 * c0 - spatial_dot
    alpha = torch.clamp(c * neg_minkowski, min=1.0 + eps)
    dist = torch.acosh(alpha) / math.sqrt(c)
    return dist.squeeze(0) if squeeze_batch else dist


def lorentz_to_poincare(z: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Isometric projection from L_c^d subset R^{d+1} to unit Poincare ball B^d (for visualization only)."""
    sqrt_c = math.sqrt(c)
    denom = (1.0 + sqrt_c * z[..., :1]).clamp_min(1e-7)
    return (sqrt_c * z[..., 1:]) / denom


# =============================================================================
# 2. Formula 1: Primitive Behavior Encoder E_theta -> Static z_u in L^{64}
# =============================================================================

class PrimitiveBehaviorEncoder(nn.Module):
    """Lightweight 197-Token Attention Encoder mapping frozen RW primitive responses into L^{64}."""

    def __init__(
        self,
        d_model: int = 768,
        num_tokens: int = 197,
        num_layers: int = 12,
        hidden_dim: int = 512,
        lorentz_dim: int = 64,
        n_heads: int = 8,
        curvature: float = 1.0,
        max_tangent_norm: float = 5.5,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_tokens = int(num_tokens)
        self.hidden_dim = int(hidden_dim)
        self.lorentz_dim = int(lorentz_dim)
        self.curvature = float(curvature)
        self.max_tangent_norm = float(max_tangent_norm)

        self.proj_h = nn.Linear(d_model, hidden_dim, bias=True)
        self.proj_phi = nn.Linear(d_model, hidden_dim, bias=False)

        self.token_pos_emb = nn.Parameter(torch.randn(1, 1, num_tokens, hidden_dim) * 0.02)
        self.layer_emb = nn.Embedding(num_layers, hidden_dim)

        self.tok_norm = nn.LayerNorm(hidden_dim)
        self.token_pool_queries = nn.Parameter(torch.randn(1, 4, hidden_dim) * 0.02)
        self.token_cross_attn = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True)
        self.token_ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.ref_set_encoder = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ref_score = nn.Linear(hidden_dim, 1)
        self.to_tangent = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, lorentz_dim),
        )
        with torch.no_grad():
            self.to_tangent[-1].weight.mul_(0.25)
            self.to_tangent[-1].bias.mul_(0.25)

    def forward_single_layer_primitives(
        self,
        h_ref_layer: torch.Tensor,
        r_u: torch.Tensor,
        b1_u: torch.Tensor,
        w_u: torch.Tensor,
        layer_idx: int,
        chunk_prim: int = 32,
    ) -> torch.Tensor:
        n_prim = int(r_u.shape[0])
        n_ref = int(h_ref_layer.shape[0])
        dev = r_u.device

        h_ref_dev = h_ref_layer.to(device=dev, dtype=r_u.dtype)
        base_tok_512 = self.proj_h(h_ref_dev) + self.token_pos_emb.squeeze(0)
        l_emb = self.layer_emb(torch.tensor(layer_idx, device=dev, dtype=torch.long))

        z_chunks = []
        for s0 in range(0, n_prim, chunk_prim):
            s1 = min(n_prim, s0 + chunk_prim)
            b_sz = s1 - s0
            r_c, b1_c, w_c = r_u[s0:s1], b1_u[s0:s1], w_u[s0:s1]

            pre = torch.einsum("mtd,bd->bmt", h_ref_dev, r_c) + b1_c[:, None, None]
            act = quick_gelu_exact(pre)
            w_512 = self.proj_phi(w_c)

            tok_feat = (
                base_tok_512.unsqueeze(0)
                + act.unsqueeze(-1) * w_512[:, None, None, :]
                + l_emb.view(1, 1, 1, -1)
            )
            flat_tok = self.tok_norm(tok_feat.reshape(b_sz * n_ref, self.num_tokens, self.hidden_dim))

            q_pool = self.token_pool_queries.expand(b_sz * n_ref, -1, -1)
            attn_out, _ = self.token_cross_attn(q_pool, flat_tok, flat_tok, need_weights=False)
            img_repr = attn_out.mean(dim=1)
            img_repr = (img_repr + self.token_ffn(img_repr)).reshape(b_sz, n_ref, self.hidden_dim)

            set_out = self.ref_set_encoder(img_repr)
            w_ref = F.softmax(self.ref_score(set_out), dim=1)
            prim_512 = (w_ref * set_out).sum(dim=1)

            v_tan = self.to_tangent(prim_512)
            z_chunks.append(lorentz_exp_origin(v_tan, c=self.curvature, max_norm=self.max_tangent_norm))

        return torch.cat(z_chunks, dim=0)


# =============================================================================
# 3. Formula 2: Strength-Conditioned Predictor P_phi(H^0(x), Z_S, Gamma_S, gamma, b)
# =============================================================================

class HyperbolicDynamicsPredictor(nn.Module):
    """Generates R dynamic hyperbolic Query-Value pairs {(s_r, v_r)}_{r=1}^R conditioned on
    (H^0(x), Z_S, Gamma_S, gamma, b) and reads candidate u strictly via Lorentz Fermi-Dirac kernel:

        D_hat_{S, u, gamma}^b(x) = sum_{r=1}^R sigmoid( (rho - d_L(s_r, z_u)) / tau ) * v_r
    """

    def __init__(
        self,
        d_model: int = 768,
        num_tokens: int = 197,
        num_layers: int = 12,
        hidden_dim: int = 512,
        lorentz_dim: int = 64,
        num_queries: int = 64,
        n_heads: int = 8,
        curvature: float = 1.0,
        max_tangent_norm: float = 5.5,
        kernel_rho: float = 2.0,
        fixed_tau: float = 0.5,
        min_tau_floor: float = 0.05,
        max_total_value_norm: float = 16.0,
        d_proj: int = 512,
    ) -> None:
        super().__init__()
        if fixed_tau < min_tau_floor or min_tau_floor <= 0.0:
            raise ValueError(f"fixed_tau ({fixed_tau}) must be >= min_tau_floor ({min_tau_floor}) > 0")
        if max_total_value_norm <= 0.0:
            raise ValueError(f"max_total_value_norm must be > 0, got {max_total_value_norm}")

        self.hidden_dim = int(hidden_dim)
        self.lorentz_dim = int(lorentz_dim)
        self.num_queries = int(num_queries)
        self.curvature = float(curvature)
        self.max_tangent_norm = float(max_tangent_norm)
        self.kernel_rho = float(kernel_rho)
        self.min_tau_floor = float(min_tau_floor)
        self.max_total_value_norm = float(max_total_value_norm)

        # Non-trainable buffer guaranteeing fixed positive temperature tau >= min_tau_floor
        self.register_buffer("tau_buffer", torch.tensor(float(fixed_tau), dtype=torch.float32))

        # 1) Image tokens H^0(x) [B, 197, 768] -> [B, 197, 512]
        self.img_proj = nn.Linear(d_model, hidden_dim)
        self.img_pos_emb = nn.Parameter(torch.randn(1, num_tokens, hidden_dim) * 0.02)
        self.img_norm = nn.LayerNorm(hidden_dim)

        # 2) Selected context primitives (Z_S, Gamma_S): coordinates + continuous selected strengths!
        self.ctx_proj = nn.Linear(lorentz_dim, hidden_dim)
        self.ctx_gamma_proj = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )
        self.layer_emb = nn.Embedding(num_layers, hidden_dim)
        self.ctx_norm = nn.LayerNorm(hidden_dim)

        # 3) Candidate intervention strength `gamma` & target observation probe `b`
        self.cand_gamma_proj = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )
        self.final_probe_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.downstream_probe_proj = nn.Sequential(
            nn.Linear(lorentz_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cand_layer_emb = nn.Embedding(num_layers, hidden_dim)

        # 4) Dynamic query generator (R = 64 queries)
        self.query_seeds = nn.Parameter(torch.randn(1, num_queries, hidden_dim) * 0.02)
        self.attn_image = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True)
        self.norm_q1 = nn.LayerNorm(hidden_dim)
        self.attn_context = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True)
        self.norm_q2 = nn.LayerNorm(hidden_dim)
        self.query_self_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.to_query_tangent = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, lorentz_dim),
        )
        with torch.no_grad():
            self.to_query_tangent[-1].weight.mul_(0.25)
            self.to_query_tangent[-1].bias.mul_(0.25)
        self.to_value_final512 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, d_proj),
        )
        self.to_value_gate197 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_tokens),
        )
        with torch.no_grad():
            self.to_value_final512[-1].weight.mul_(0.0005)
            self.to_value_final512[-1].bias.mul_(0.0005)
            self.to_value_gate197[-1].weight.mul_(0.0005)
            self.to_value_gate197[-1].bias.mul_(0.0005)

    @property
    def effective_tau(self) -> torch.Tensor:
        return torch.clamp(self.tau_buffer, min=self.min_tau_floor)

    @staticmethod
    def _strength_features(gamma_tensor: torch.Tensor) -> torch.Tensor:
        """Encodes scalar strength gamma into [gamma, log1p(|gamma|)] for smooth linear + saturating response."""
        g = gamma_tensor.unsqueeze(-1)
        return torch.cat([g, torch.sign(g) * torch.log1p(g.abs())], dim=-1)

    def _bound_total_value_norm(self, v_raw: torch.Tensor) -> torch.Tensor:
        """Strictly enforces sum_{r=1}^R ||v_r||_2 <= max_total_value_norm for every sample."""
        per_r = torch.sqrt((v_raw * v_raw).sum(dim=-1) + 1e-12)         # [B, R]
        tot = per_r.sum(dim=-1, keepdim=True).unsqueeze(-1)             # [B, 1, 1]
        scale = torch.clamp(self.max_total_value_norm / tot.clamp_min(1e-12), max=1.0)
        return v_raw * scale

    def build_queries_and_values(
        self,
        h0_tokens: torch.Tensor,
        z_context_set: torch.Tensor,
        gamma_context_set: torch.Tensor,
        ctx_layer_ids: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
        cand_layer_ids: torch.Tensor,
        cand_gamma: torch.Tensor,
        probe_type: str = "final_embed",
        z_probe_prim: Optional[torch.Tensor] = None,
        probe_layer_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Constructs {(s_r, v_r)}_{r=1}^R from (H^0(x), Z_S, Gamma_S, gamma, b).

        Args:
            h0_tokens:         [B, 197, 768] image representation on consistent reference backbone
            z_context_set:     [B, N_ctx, 65] Lorentz coordinates Z_S of selected primitives in S
            gamma_context_set: [B, N_ctx] continuous strengths Gamma_S of selected primitives in S
            ctx_layer_ids:     [B, N_ctx] layer indices of selected primitives in S
            ctx_valid_mask:    [B, N_ctx] bool mask of valid active entries in S
            cand_layer_ids:    [B] target intervention layer index ell_u
            cand_gamma:        [B] candidate shared strength gamma
            probe_type:        "final_embed" (512-d) or "downstream_gate" (197-d)
        """
        bsz = int(h0_tokens.shape[0])
        img_kv = self.img_norm(self.img_proj(h0_tokens) + self.img_pos_emb)

        # Encode (Z_S, Gamma_S) jointly into context attention keys/values (if shared [1, N_ctx], project once!)
        v_ctx = lorentz_log_origin(z_context_set, c=self.curvature)  # [B_or_1, N_ctx, 64]
        g_ctx_emb = self.ctx_gamma_proj(self._strength_features(gamma_context_set.float()))  # [B_or_1, N_ctx, 512]
        ctx_kv = self.ctx_norm(self.ctx_proj(v_ctx) + g_ctx_emb + self.layer_emb(ctx_layer_ids))
        if int(ctx_kv.shape[0]) == 1 and bsz > 1:
            ctx_kv = ctx_kv.expand(bsz, -1, -1)
        if int(ctx_valid_mask.shape[0]) == 1 and bsz > 1:
            ctx_valid_mask = ctx_valid_mask.expand(bsz, -1)

        if probe_type == "final_embed":
            probe_cond = self.final_probe_token.expand(bsz, 1, -1)
        elif probe_type == "downstream_gate":
            if z_probe_prim is None or probe_layer_ids is None:
                raise ValueError("z_probe_prim and probe_layer_ids required for downstream_gate")
            v_prb = lorentz_log_origin(z_probe_prim, c=self.curvature)
            probe_cond = (self.downstream_probe_proj(v_prb) + self.layer_emb(probe_layer_ids)).unsqueeze(1)
        else:
            raise ValueError(f"Unknown probe_type: {probe_type}")

        g_cand_f = cand_gamma.float().reshape(bsz)
        gamma_cond = self.cand_gamma_proj(self._strength_features(g_cand_f)).unsqueeze(1)  # [B, 1, 512]
        action_layer_cond = self.cand_layer_emb(cand_layer_ids).unsqueeze(1)

        q = self.query_seeds.expand(bsz, -1, -1) + probe_cond + action_layer_cond + gamma_cond

        q_img, _ = self.attn_image(self.norm_q1(q), img_kv, img_kv, need_weights=False)
        q = q + q_img

        if ctx_kv.shape[1]:
            has_context = ctx_valid_mask.any(dim=1)
            safe_valid = ctx_valid_mask.clone()
            safe_valid[:, 0] |= ~has_context
            q_ctx, _ = self.attn_context(
                self.norm_q2(q), ctx_kv, ctx_kv, key_padding_mask=~safe_valid, need_weights=False
            )
            q = q + q_ctx * has_context[:, None, None]
        q = self.query_self_block(q)

        s_queries = lorentz_exp_origin(
            self.to_query_tangent(q), c=self.curvature, max_norm=self.max_tangent_norm
        )
        v_head = self.to_value_final512(q) if probe_type == "final_embed" else self.to_value_gate197(q)
        # Zero-preserving strength amplitude gate: strictly 0 when gamma == 0, smooth O(1) for gamma > 0,
        # followed by hard total-norm cap sum_{r=1}^R ||v_r||_2 <= max_total_value_norm!
        zero_gate = torch.tanh(g_cand_f).view(bsz, 1, 1)
        v_bounded = self._bound_total_value_norm(v_head * zero_gate)
        return s_queries, v_bounded

    def readout_fermi_dirac(
        self,
        s_queries: torch.Tensor,
        v_bounded: torch.Tensor,
        z_candidates: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Evaluates D_hat_{S, u, gamma}^b(x) = sum_{r=1}^R sigmoid((rho - d_L(s_r, z_u)) / tau) * v_r."""
        d_mat = lorentz_pairwise_distance(s_queries, z_candidates, c=self.curvature)  # [B, R, K]
        tau = self.effective_tau
        kernel_w = torch.sigmoid((self.kernel_rho - d_mat) / tau)                     # [B, R, K]
        pred_delta = torch.einsum("brk,brd->bkd", kernel_w, v_bounded)                # [B, K, D_out]
        return {
            "pred_delta": pred_delta,
            "geodesic_distances": d_mat,
            "kernel_weights": kernel_w,
        }

    def forward(
        self,
        h0_tokens: torch.Tensor,
        z_context_set: torch.Tensor,
        gamma_context_set: torch.Tensor,
        ctx_layer_ids: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
        cand_layer_ids: torch.Tensor,
        cand_gamma: torch.Tensor,
        z_candidates: torch.Tensor,
        probe_type: str = "final_embed",
        z_probe_prim: Optional[torch.Tensor] = None,
        probe_layer_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        s_queries, v_bounded = self.build_queries_and_values(
            h0_tokens=h0_tokens,
            z_context_set=z_context_set,
            gamma_context_set=gamma_context_set,
            ctx_layer_ids=ctx_layer_ids,
            ctx_valid_mask=ctx_valid_mask,
            cand_layer_ids=cand_layer_ids,
            cand_gamma=cand_gamma,
            probe_type=probe_type,
            z_probe_prim=z_probe_prim,
            probe_layer_ids=probe_layer_ids,
        )
        out = self.readout_fermi_dirac(s_queries, v_bounded, z_candidates)
        out["s_queries"] = s_queries
        out["v_bounded"] = v_bounded
        return out


class InterventionHyperbolicJEPA(nn.Module):
    """Unified Stage 2 wrapper bundling `PrimitiveBehaviorEncoder` and `HyperbolicDynamicsPredictor`."""

    def __init__(
        self,
        d_model: int = 768,
        num_tokens: int = 197,
        num_layers: int = 12,
        hidden_dim: int = 512,
        lorentz_dim: int = 64,
        num_queries: int = 64,
        n_heads: int = 8,
        curvature: float = 1.0,
        max_tangent_norm: float = 5.5,
        kernel_rho: float = 2.0,
        fixed_tau: float = 0.5,
        min_tau_floor: float = 0.05,
        max_total_value_norm: float = 16.0,
        d_proj: int = 512,
    ) -> None:
        super().__init__()
        self.encoder = PrimitiveBehaviorEncoder(
            d_model=d_model,
            num_tokens=num_tokens,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            lorentz_dim=lorentz_dim,
            n_heads=n_heads,
            curvature=curvature,
            max_tangent_norm=max_tangent_norm,
        )
        self.predictor = HyperbolicDynamicsPredictor(
            d_model=d_model,
            num_tokens=num_tokens,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            lorentz_dim=lorentz_dim,
            num_queries=num_queries,
            n_heads=n_heads,
            curvature=curvature,
            max_tangent_norm=max_tangent_norm,
            kernel_rho=kernel_rho,
            fixed_tau=fixed_tau,
            min_tau_floor=min_tau_floor,
            max_total_value_norm=max_total_value_norm,
            d_proj=d_proj,
        )
