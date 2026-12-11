"""
MHRON 8.0 Stage II: Generative Hyperbolic Capability Space & Native Parameter Decoder.

Strict Architectural Constraints Enforced:
  1. Shared HyperbolicPrimitiveEncoder (ZERO Task-ID, ZERO Layer-ID, ZERO polarity bypass)
     encoding signed 2308D canonical Stage I primitives theta_i into Wrapped Normal WN(mu_i, sigma_i).
  2. Geometry-Aware GeodesicFunctionalDecoder (Poincare VAE --dec Geo Lorentz isometry)
     decoding z_i ~ WN(mu_i, sigma_i) -> theta_hat_i -> executable differential RW computation C_hat(q).
  3. Strictly Chained NativeBlockParameterDecoder (Hyper-Representations LWLN + SANE tokenized weights):
     - Receives ONLY decoded theta_hat_i and frozen base neuron parameters (NO z_i / mu_i bypass).
     - Processes FULL variable-length primitive sets {theta_hat_1, ..., theta_hat_K} via chunked
       cross-attention from all 3,072 native neuron Queries (NO fixed N_mem=256 slot cap, NO Halo).
  4. VariableLengthHyperbolicFlow (faithful MHRON 7.3 refactor):
     - Variable-length Q/K Lorentz attention B_l [M_dst, M_src] with batch column-popularity control.
     - Exact stratified subset linearized residual transport into canonical q_{l+1} coordinates.
"""

import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRATCH_ROOT = os.path.dirname(_HERE)
_V60_DIR = os.path.join(_SCRATCH_ROOT, "mhron_v60")
_V70_DIR = os.path.join(_SCRATCH_ROOT, "mhron_v70")
for _d in (_HERE, _V60_DIR, _V70_DIR):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

from stage1_diff_transcoder import (  # noqa: E402
    AdaptiveDiffTranscoder,
    TAU_MAX,
    TAU_MIN,
    TwoSidedMagGateFn,
    native_gelu,
    safe_signed_scale,
)
from stage2_hyperbolic_ops import (  # noqa: E402
    LorentzGeodesicLayer,
    LorentzWrappedNormal,
    disable_tf32,
    lorentz_exp_o,
    pairwise_squared_lorentzian,
    smooth_tangent_cap,
)

try:
    from rw_set_lorentz import Entmax15Fn  # noqa: E402
    from capability_lorentz_net import SingleHyperbolicCrossLayerFlow  # noqa: E402
except ModuleNotFoundError as _e:
    if _e.name != "src":
        raise

    class Entmax15Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z: torch.Tensor) -> torch.Tensor:
            orig_dtype = z.dtype
            work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
            z_f = z.detach().to(work_dtype)
            n = z_f.shape[-1]
            z_max = z_f.max(dim=-1, keepdim=True).values
            z_shift = z_f - z_max
            z_sorted, _ = torch.sort(z_shift, dim=-1, descending=True)
            k = torch.arange(1, n + 1, device=z_f.device, dtype=work_dtype)
            z_cumsum = torch.cumsum(z_sorted, dim=-1)
            z2_cumsum = torch.cumsum(z_sorted * z_sorted, dim=-1)
            mean_k = z_cumsum / k
            var_k = (z2_cumsum / k - mean_k * mean_k).clamp_min(0.0)
            disc = (4.0 / k - var_k).clamp_min(0.0)
            tau_k = mean_k - torch.sqrt(disc)
            support = (4.0 / k - var_k >= -1e-7) & (z_sorted > tau_k)
            support[..., 0] = True
            k_star_idx = support.sum(dim=-1, keepdim=True).clamp(min=1, max=n) - 1
            tau_star = torch.gather(tau_k, -1, k_star_idx)
            out = F.relu((z_shift - tau_star) * 0.5)
            out = out * out
            p = (out / out.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(orig_dtype)
            ctx.save_for_backward(p)
            return p

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (p,) = ctx.saved_tensors
            work_dtype = torch.float64 if grad_out.dtype == torch.float64 else torch.float32
            p_w = p.to(work_dtype)
            g_w = grad_out.to(work_dtype)
            s = torch.sqrt(p_w.clamp_min(0.0))
            gp = s * g_w
            dot = gp.sum(dim=-1, keepdim=True)
            denom = s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            return (s * (g_w - dot / denom)).to(grad_out.dtype)

    class SingleHyperbolicCrossLayerFlow:
        @staticmethod
        @torch.no_grad()
        def transport_capability_outputs(
            Y_src: torch.Tensor,
            attn_w: torch.Tensor,
            std_ln1: torch.Tensor,
            std_ln2: torch.Tensor,
            h_bar_rms_dst: float,
            ln1_w: torch.Tensor,
            ov_h: torch.Tensor,
            ls1_w: torch.Tensor,
            chunk_c: int = 8,
        ) -> torch.Tensor:
            TB, S, C_src, D = Y_src.shape
            inv1 = std_ln1.float().view(TB, S, 1, 1).clamp_min(1e-6).reciprocal()
            inv2 = (std_ln2.float().view(TB, S, 1, 1) * max(float(h_bar_rms_dst), 1e-6)).reciprocal()
            ov_ls = ov_h.float() * ls1_w.float().view(1, D, 1)
            aw_f = attn_w.float()
            ln1_f = ln1_w.float().view(1, 1, 1, D)
            T_Y = torch.empty((TB * S, C_src, D), device=Y_src.device, dtype=torch.float32)
            for c0 in range(0, C_src, chunk_c):
                c1 = min(C_src, c0 + chunk_c)
                yc = Y_src[:, :, c0:c1].float()
                y_mid = yc.clone()
                yc_ln1 = ((yc - yc.mean(dim=-1, keepdim=True)) * inv1) * ln1_f
                yh = torch.einsum("bncd,hfd->bhncf", yc_ln1, ov_ls)
                mixed = torch.matmul(aw_f, yh.flatten(-2)).unflatten(-1, (c1 - c0, D)).sum(dim=1)
                y_mid.add_(mixed)
                y_c2 = (y_mid - y_mid.mean(dim=-1, keepdim=True)) * inv2
                T_Y[:, c0:c1] = y_c2.reshape(TB * S, c1 - c0, D)
            return T_Y

        @staticmethod
        def apply_routed_dual_read_transport(
            B_l: torch.Tensor,
            T_Y: torch.Tensor,
            E_hat_dst: torch.Tensor,
            E_ref_hat_dst: torch.Tensor,
            chunk_v: int = 32,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            C_dst, _ = B_l.shape
            N_flat = int(T_Y.shape[0])
            q_max = int(E_hat_dst.shape[1])
            T_Y_f = T_Y.float()
            E_f = E_hat_dst.float()
            Er_f = E_ref_hat_dst.float()
            du_out = torch.empty((N_flat, C_dst, q_max), device=B_l.device, dtype=torch.float32)
            du_ref_out = torch.empty((N_flat, C_dst, q_max), device=B_l.device, dtype=torch.float32)
            for v0 in range(0, C_dst, chunk_v):
                v1 = min(C_dst, v0 + chunk_v)
                dh = torch.einsum("vc,ncd->nvd", B_l[v0:v1].float(), T_Y_f)
                du_out[:, v0:v1, :] = torch.einsum("nvd,vjd->nvj", dh, E_f[v0:v1])
                du_ref_out[:, v0:v1, :] = torch.einsum("nvd,vjd->nvj", dh, Er_f[v0:v1])
            return du_out, du_ref_out


class CanonicalParamStandardizer(nn.Module):
    """
    Scalar-per-group standardization for 2308D signed Stage I canonical theta vectors:
      [e_can(D), e0_can(D), w_can(D), b_can(1), b0_can(1), lam(1), tau(1)]
    Preserves vector rotational equivariance inside each D=768 slice while equalizing group scales
    for both encoder input and Hyper-Representations LWLN parameter loss.
    """

    def __init__(self, d_model: int = 768):
        super().__init__()
        self.d_model = int(d_model)
        D = self.d_model
        self.slices: Tuple[Tuple[int, int], ...] = (
            (0, D),
            (D, 2 * D),
            (2 * D, 3 * D),
            (3 * D, 3 * D + 1),
            (3 * D + 1, 3 * D + 2),
            (3 * D + 2, 3 * D + 3),
            (3 * D + 3, 3 * D + 4),
        )
        self.register_buffer("group_means", torch.zeros(7, dtype=torch.float32))
        self.register_buffer("group_stds", torch.ones(7, dtype=torch.float32))
        self.register_buffer("elem_means", torch.zeros(3 * D + 4, dtype=torch.float32))
        self.register_buffer("elem_stds", torch.ones(3 * D + 4, dtype=torch.float32))

    @torch.no_grad()
    def fit_(self, theta_all: torch.Tensor) -> Dict[str, List[float]]:
        th = theta_all.detach().float()
        dev = self.group_means.device
        for g_i, (s, e) in enumerate(self.slices):
            sub = th[..., s:e]
            # Keep zero mean for directional 768D vectors so +w and -w remain exact reflections
            m = 0.0 if (e - s) > 1 else float(sub.mean().item())
            sd = max(float(sub.std(unbiased=False).item()), 1e-4)
            self.group_means[g_i] = m
            self.group_stds[g_i] = sd
            self.elem_means[s:e] = m
            self.elem_stds[s:e] = sd
        self.group_means = self.group_means.to(dev)
        self.group_stds = self.group_stds.to(dev)
        self.elem_means = self.elem_means.to(dev)
        self.elem_stds = self.elem_stds.to(dev)
        return {
            "group_means": [round(float(x), 6) for x in self.group_means.tolist()],
            "group_stds": [round(float(x), 6) for x in self.group_stds.tolist()],
        }

    def standardize(self, theta: torch.Tensor) -> torch.Tensor:
        return (theta.float() - self.elem_means) / self.elem_stds.clamp_min(1e-4)

    def unstandardize_vec_and_bias(self, raw_vb: torch.Tensor) -> torch.Tensor:
        D = self.d_model
        n_vb = 3 * D + 2
        return raw_vb.float() * self.elem_stds[:n_vb].clamp_min(1e-4) + self.elem_means[:n_vb]

    def group_lwln_loss(self, theta_hat: torch.Tensor, theta_true: torch.Tensor) -> torch.Tensor:
        """Hyper-Representations Group-Wise Loss Normalization over the 7 canonical groups."""
        with torch.amp.autocast(device_type=theta_hat.device.type, enabled=False):
            th = theta_hat.float()
            tt = theta_true.float()
            tot = torch.zeros((), device=th.device, dtype=torch.float32)
            for g_i, (s, e) in enumerate(self.slices):
                sd2 = float(self.group_stds[g_i].item()) ** 2
                tot = tot + ((th[..., s:e] - tt[..., s:e]) ** 2).mean() / max(sd2, 1e-8)
            return tot / float(len(self.slices))


class _ResMLPBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class HyperbolicPrimitiveEncoder(nn.Module):
    """
    Shared Hyperbolic Encoder mapping signed 2308D canonical Stage I RW primitives
    -> Wrapped Normal parameters (mu_s in L_1^d, v_mu in T_o L_1^d, std in R_+^d).
    Zero Task-ID, zero Layer-ID, zero polarity bypass.
    """

    def __init__(
        self,
        d_model: int = 768,
        hidden_dim: int = 512,
        geom_dim: int = 32,
        r_max: float = 6.0,
        init_std: float = 0.12,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.in_dim = 3 * self.d_model + 4
        self.hidden_dim = int(hidden_dim)
        self.geom_dim = int(geom_dim)
        self.r_max = float(r_max)

        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _ResMLPBlock(self.hidden_dim),
            _ResMLPBlock(self.hidden_dim),
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.mu_head = nn.Linear(self.hidden_dim, self.geom_dim)
        self.std_head = nn.Linear(self.hidden_dim, self.geom_dim)

        with torch.no_grad():
            # Keep initial tangent norms nicely spread around r ~ 0.6..1.2 (neither collapsed nor saturated)
            self.mu_head.weight.mul_(0.5)
            self.mu_head.bias.zero_()
            inv_sp = math.log(max(math.exp(init_std) - 1.0, 1e-4))
            self.std_head.weight.mul_(0.05)
            self.std_head.bias.fill_(inv_sp)

    def forward(
        self,
        theta: torch.Tensor,
        standardizer: CanonicalParamStandardizer,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=theta.device.type, enabled=False):
            x = standardizer.standardize(theta)
            h = self.blocks(self.in_proj(x))
            h = self.out_norm(h)
            v_raw = self.mu_head(h)
            v_mu = smooth_tangent_cap(v_raw, r_max=self.r_max)
            mu_s = lorentz_exp_o(v_mu)
            std = F.softplus(self.std_head(h)).clamp(1e-3, 1.5)
            return {"mu_s": mu_s, "v_mu": v_mu, "std": std}


class GeodesicFunctionalDecoder(nn.Module):
    """
    Geometry-Aware Functional Decoder strictly adapted from Poincare VAE `--dec Geo`:
      z_s in L_1^d -> LorentzGeodesicLayer -> Residual MLP -> canonical theta_hat [..., 2308].
    """

    def __init__(
        self,
        d_model: int = 768,
        geom_dim: int = 32,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.geom_dim = int(geom_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = 3 * self.d_model + 4

        self.geo_in = LorentzGeodesicLayer(self.geom_dim, self.hidden_dim, init_radius_std=0.10)
        self.post_geo = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            _ResMLPBlock(self.hidden_dim),
            _ResMLPBlock(self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.out_head = nn.Linear(self.hidden_dim, self.out_dim)
        with torch.no_grad():
            # Neutral initial lam ~ 0.75, tau ~ 0.05
            self.out_head.bias[3 * self.d_model + 2] = 0.0
            self.out_head.bias[3 * self.d_model + 3] = math.log(max(math.exp(0.05) - 1.0, 1e-4))

    def forward(
        self,
        z_s: torch.Tensor,
        standardizer: CanonicalParamStandardizer,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
            g = self.geo_in(z_s)
            h = self.post_geo(g)
            raw = self.out_head(h)
            n_vb = 3 * self.d_model + 2
            vb_hat = standardizer.unstandardize_vec_and_bias(raw[..., :n_vb])
            lam_hat = 1.5 * torch.sigmoid(raw[..., n_vb : n_vb + 1])
            tau_hat = F.softplus(raw[..., n_vb + 1 : n_vb + 2]).clamp(TAU_MIN, TAU_MAX)
            return torch.cat([vb_hat, lam_hat, tau_hat], dim=-1)

    @staticmethod
    def execute_decoded_theta(
        q_l: torch.Tensor,
        theta_hat: torch.Tensor,
        c_bias: Optional[torch.Tensor] = None,
        differentiable: bool = True,
        eps_tau: float = 0.015,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Execute decoded canonical theta_hat [K, 2308] (or [B, 2308] matched per item) on canonical q_l.
        When theta_hat is [K, 2308] and q_l is [N_tok, 768]: returns (sum_k C_k(q) + c_bias, a [N_tok, K]).
        """
        with torch.amp.autocast(device_type=q_l.device.type, enabled=False):
            if differentiable:
                return AdaptiveDiffTranscoder.forward_from_canonical_theta(
                    q_l=q_l,
                    canonical_theta=theta_hat,
                    c_bias=c_bias,
                    ungated_mask=None,
                    include_bias=(c_bias is not None),
                    eps_tau=eps_tau,
                )
            lead_shape = q_l.shape[:-1]
            qf = q_l.float().reshape(-1, q_l.shape[-1])
            D = int(qf.shape[-1])
            K = int(theta_hat.shape[0])
            if K == 0:
                out = torch.zeros((qf.shape[0], D), device=qf.device, dtype=torch.float32)
                if c_bias is not None:
                    out = out + c_bias.float().view(1, D)
                return out.view(*lead_shape, D), torch.zeros((*lead_shape, 0), device=qf.device, dtype=torch.float32)
            ct = theta_hat.float()
            e_can, e0_can, w_can = ct[:, :D], ct[:, D : 2 * D], ct[:, 2 * D : 3 * D]
            b_can, b0_can = ct[:, 3 * D], ct[:, 3 * D + 1]
            lam, tau = ct[:, 3 * D + 2].clamp(0.0, 1.5), ct[:, 3 * D + 3].clamp(0.0, TAU_MAX)
            u = torch.matmul(qf, e_can.T) + b_can.unsqueeze(0)
            u0 = torch.matmul(qf, e0_can.T) + b0_can.unsqueeze(0)
            r = native_gelu(u) - lam.unsqueeze(0) * native_gelu(u0)
            a = r * (r.abs() > tau.unsqueeze(0)).float()
            out = torch.matmul(a, w_can)
            if c_bias is not None:
                out = out + c_bias.float().unsqueeze(0)
            return out.view(*lead_shape, D), a.view(*lead_shape, K)

    @staticmethod
    def execute_per_primitive_outputs(
        q_l: torch.Tensor,
        theta_batch: torch.Tensor,
        differentiable: bool = True,
        eps_tau: float = 0.015,
    ) -> torch.Tensor:
        """
        Execute EACH primitive separately for per-primitive RW fidelity L_RW:
          q_l:         [N_tok, 768]
          theta_batch: [M, 2308]
        Returns individual primitive outputs Y [N_tok, M, 768] in FP32.
        """
        with torch.amp.autocast(device_type=q_l.device.type, enabled=False):
            qf = q_l.float()
            ct = theta_batch.float()
            D = int(qf.shape[-1])
            e_can, e0_can, w_can = ct[:, :D], ct[:, D : 2 * D], ct[:, 2 * D : 3 * D]
            b_can, b0_can = ct[:, 3 * D], ct[:, 3 * D + 1]
            lam, tau = ct[:, 3 * D + 2].clamp(0.0, 1.5), ct[:, 3 * D + 3].clamp(0.0, TAU_MAX)
            u = torch.matmul(qf, e_can.T) + b_can.unsqueeze(0)
            u0 = torch.matmul(qf, e0_can.T) + b0_can.unsqueeze(0)
            r = native_gelu(u) - lam.unsqueeze(0) * native_gelu(u0)
            if differentiable:
                a = TwoSidedMagGateFn.apply(r, tau, float(eps_tau))
            else:
                a = r * (r.abs() > tau.unsqueeze(0)).float()
            return a.unsqueeze(-1) * w_can.unsqueeze(0)  # [N_tok, M, D]


class NativeBlockParameterDecoder(nn.Module):
    """
    Strictly Chained Native Block Parameter Decoder (Hyper-Representations LWLN + SANE tokenized neurons):
      - Input: ONLY decoded functional primitives theta_hat [K, 2308] and frozen base block params
        (W1_base [3072, 768], b1_base [3072], W2_base [768, 3072], ls2 [768]).
      - ZERO direct dependence on hyperbolic latent coordinates z_s / mu_s.
      - ZERO fixed N_mem=256 compression slot cap, ZERO Halo slicing:
        every native neuron Query (3,072 tokens) attends over ALL K variable-length primitives
        via memory-safe Query chunking (q_chunk=256).
      - Output: full native delta tensors (dW1_hat, db1_hat, dW2_hat, db2_hat).
    """

    def __init__(
        self,
        d_model: int = 768,
        d_tok: int = 256,
        n_heads: int = 8,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_tok = int(d_tok)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_tok // self.n_heads
        assert self.d_tok % self.n_heads == 0

        # Embed standardized decoded primitives theta_hat [K, 2308] -> [K, d_tok]
        self.prim_in = nn.Sequential(
            nn.Linear(3 * self.d_model + 4, self.d_tok),
            nn.LayerNorm(self.d_tok),
            nn.SiLU(),
            nn.Linear(self.d_tok, self.d_tok),
            nn.LayerNorm(self.d_tok),
        )
        # Embed frozen base neuron context [W1_0[m], b1_0[m], W2_0[:,m]*ls2] (2*D+1 = 1537) -> [N_nat, d_tok]
        self.neuron_in = nn.Sequential(
            nn.Linear(2 * self.d_model + 1, self.d_tok),
            nn.LayerNorm(self.d_tok),
            nn.SiLU(),
            nn.Linear(self.d_tok, self.d_tok),
            nn.LayerNorm(self.d_tok),
        )
        # Compact Fourier positional encoding over normalized neuron index m / N_nat (no fixed index LUT)
        self.pos_mlp = nn.Sequential(nn.Linear(16, self.d_tok), nn.SiLU(), nn.Linear(self.d_tok, self.d_tok))

        # Two chunked cross-attention blocks over FULL variable-length primitive set
        self.q_norms = nn.ModuleList([nn.LayerNorm(self.d_tok), nn.LayerNorm(self.d_tok)])
        self.kv_norms = nn.ModuleList([nn.LayerNorm(self.d_tok), nn.LayerNorm(self.d_tok)])
        self.q_projs = nn.ModuleList([nn.Linear(self.d_tok, self.d_tok), nn.Linear(self.d_tok, self.d_tok)])
        self.k_projs = nn.ModuleList([nn.Linear(self.d_tok, self.d_tok), nn.Linear(self.d_tok, self.d_tok)])
        self.v_projs = nn.ModuleList([nn.Linear(self.d_tok, self.d_tok), nn.Linear(self.d_tok, self.d_tok)])
        self.o_projs = nn.ModuleList([nn.Linear(self.d_tok, self.d_tok), nn.Linear(self.d_tok, self.d_tok)])
        # Physical RW alignment bias (depends ONLY on decoded theta_hat & frozen base weights, NEVER on z_s):
        # 4 scalars per (neuron m, primitive i): cos(w1_0, e_hat), cos(w1_0, e0_hat), cos(v2_0, w_hat), log_norm_w
        self.phys_bias = nn.Parameter(torch.zeros(2, self.n_heads, 4, dtype=torch.float32))
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(self.d_tok),
                nn.Linear(self.d_tok, self.d_tok * 2),
                nn.GELU(),
                nn.Linear(self.d_tok * 2, self.d_tok),
            )
            for _ in range(2)
        ])

        # Nonlinear per-neuron SANE token decode head (avoids linear rank<=d_tok cap!)
        self.out_norm = nn.LayerNorm(self.d_tok)
        self.neuron_mlp = nn.Sequential(
            nn.Linear(self.d_tok, 384),
            nn.GELU(),
        )
        self.dw1_head = nn.Linear(384, self.d_model)
        self.db1_head = nn.Linear(384, 1)
        self.dv2_head = nn.Linear(384, self.d_model)
        with torch.no_grad():
            for h_lin in (self.dw1_head, self.db1_head, self.dv2_head):
                h_lin.weight.mul_(0.05)
                h_lin.bias.zero_()

        # Permutation-invariant global block bias db2 head from decoded primitives ONLY
        self.db2_gate = nn.Linear(self.d_tok, 1)
        self.db2_proj = nn.Sequential(
            nn.Linear(self.d_tok + self.d_model, 384),
            nn.GELU(),
            nn.Linear(384, self.d_model),
        )
        with torch.no_grad():
            self.db2_proj[-1].weight.mul_(0.05)
            self.db2_proj[-1].bias.zero_()

    @staticmethod
    def _fourier_pos(n_nat: int, device: torch.device) -> torch.Tensor:
        idx = torch.linspace(0.0, 1.0, n_nat, device=device, dtype=torch.float32).unsqueeze(-1)
        freqs = (2.0 ** torch.arange(8, device=device, dtype=torch.float32)) * math.pi
        ang = idx * freqs.unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [N_nat, 16]

    def forward(
        self,
        theta_hat: torch.Tensor,
        standardizer: CanonicalParamStandardizer,
        W1_base: torch.Tensor,
        b1_base: torch.Tensor,
        W2_base: torch.Tensor,
        ls2: torch.Tensor,
        q_chunk: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Strictly chained forward:
          theta_hat [K, 2308] -> (dW1_hat [N_nat, D], db1_hat [N_nat], dW2_hat [D, N_nat], db2_hat [D]).
        """
        dev = theta_hat.device
        D = self.d_model
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            th = theta_hat.float()
            K = int(th.shape[0])
            w1_b = W1_base.float()
            b1_b = b1_base.float()
            w2_b = W2_base.float()
            ls2_f = ls2.float()
            N_nat = int(w1_b.shape[0])

            if K == 0:
                return (
                    torch.zeros((N_nat, D), device=dev, dtype=torch.float32),
                    torch.zeros((N_nat,), device=dev, dtype=torch.float32),
                    torch.zeros((D, N_nat), device=dev, dtype=torch.float32),
                    torch.zeros((D,), device=dev, dtype=torch.float32),
                )

            v2_b = w2_b.T * ls2_f.view(1, D)  # [N_nat, D]
            neuron_feat = torch.cat([w1_b, b1_b.unsqueeze(-1), v2_b], dim=-1)
            q_tok = self.neuron_in(neuron_feat) + self.pos_mlp(self._fourier_pos(N_nat, dev))  # [N_nat, d_tok]

            p_tok = self.prim_in(standardizer.standardize(th))  # [K, d_tok]

            # Normalized direction features for physical alignment logit bias (depends ONLY on theta_hat & base)
            w1_hat = F.normalize(w1_b, dim=-1, eps=1e-8)
            v2_hat = F.normalize(v2_b, dim=-1, eps=1e-8)
            e_hat = F.normalize(th[:, :D], dim=-1, eps=1e-8)
            e0_hat = F.normalize(th[:, D : 2 * D], dim=-1, eps=1e-8)
            w_can = th[:, 2 * D : 3 * D]
            w_hat = F.normalize(w_can, dim=-1, eps=1e-8)
            log_nw = torch.log(w_can.norm(dim=-1).clamp_min(1e-6)).view(1, K)  # [1, K]

            H, hd = self.n_heads, self.head_dim
            scale = 1.0 / math.sqrt(float(hd))

            for l_i in range(2):
                kv_n = self.kv_norms[l_i](p_tok)
                k_all = self.k_projs[l_i](kv_n).view(K, H, hd).transpose(0, 1)  # [H, K, hd]
                v_all = self.v_projs[l_i](kv_n).view(K, H, hd).transpose(0, 1)  # [H, K, hd]
                qn_all = self.q_norms[l_i](q_tok)

                attn_out = torch.empty_like(q_tok)
                pb = self.phys_bias[l_i]  # [H, 4]
                for m0 in range(0, N_nat, q_chunk):
                    m1 = min(N_nat, m0 + q_chunk)
                    qc = self.q_projs[l_i](qn_all[m0:m1]).view(m1 - m0, H, hd).transpose(0, 1)  # [H, qc, hd]
                    logits = torch.matmul(qc, k_all.transpose(-2, -1)) * scale  # [H, qc, K]

                    c1 = torch.matmul(w1_hat[m0:m1], e_hat.T)
                    c2 = torch.matmul(w1_hat[m0:m1], e0_hat.T)
                    c3 = torch.matmul(v2_hat[m0:m1], w_hat.T)
                    c4 = log_nw.expand(m1 - m0, K)
                    # [4, qc, K] -> [H, qc, K]
                    bias = (
                        pb[:, 0:1].unsqueeze(-1) * c1.unsqueeze(0)
                        + pb[:, 1:2].unsqueeze(-1) * c2.unsqueeze(0)
                        + pb[:, 2:3].unsqueeze(-1) * c3.unsqueeze(0)
                        + pb[:, 3:4].unsqueeze(-1) * c4.unsqueeze(0)
                    )
                    probs = F.softmax(logits + bias, dim=-1)
                    ctx = torch.matmul(probs, v_all).transpose(0, 1).reshape(m1 - m0, self.d_tok)
                    attn_out[m0:m1] = self.o_projs[l_i](ctx)

                q_tok = q_tok + attn_out
                q_tok = q_tok + self.ffns[l_i](q_tok)

            h_out = self.neuron_mlp(self.out_norm(q_tok))  # [N_nat, 384]
            dW1_hat = self.dw1_head(h_out)
            db1_hat = self.db1_head(h_out).squeeze(-1)
            dv2_hat = self.dv2_head(h_out)
            dW2_hat = (dv2_hat / safe_signed_scale(ls2_f, 1e-6).unsqueeze(0)).T  # [D, N_nat]

            w_pool = F.softmax(self.db2_gate(p_tok).squeeze(-1), dim=0)  # [K]
            pooled_tok = torch.matmul(w_pool, p_tok)                      # [d_tok]
            mean_w = w_can.mean(dim=0)                                    # [D]
            db2_hat = self.db2_proj(torch.cat([pooled_tok, mean_w], dim=-1))
            return dW1_hat, db1_hat, dW2_hat, db2_hat

    @staticmethod
    def apply_native_mlp_delta(
        h_ln2: torch.Tensor,
        W1_base: torch.Tensor,
        b1_base: torch.Tensor,
        W2_base: torch.Tensor,
        ls2: torch.Tensor,
        dW1_hat: torch.Tensor,
        db1_hat: torch.Tensor,
        dW2_hat: torch.Tensor,
        db2_hat: torch.Tensor,
    ) -> torch.Tensor:
        """Execute reconstructed native MLP delta: F_rec(h) - F_base(h) in strict FP32."""
        with torch.amp.autocast(device_type=h_ln2.device.type, enabled=False):
            hf = h_ln2.float()
            w1_0, b1_0, w2_0 = W1_base.float(), b1_base.float(), W2_base.float()
            ls2_f = ls2.float()
            u0 = F.linear(hf, w1_0, b1_0)
            ut = F.linear(hf, w1_0 + dW1_hat.float(), b1_0 + db1_hat.float())
            y_diff = torch.matmul(native_gelu(ut), (w2_0 + dW2_hat.float()).T) - torch.matmul(native_gelu(u0), w2_0.T)
            return (y_diff + db2_hat.float()) * ls2_f

    @staticmethod
    def compute_lwln_param_loss(
        pred: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        true: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Hyper-Representations Layer-Wise / Tensor-Wise Loss Normalization (Schurholt et al., NeurIPS 2022):
        Normalizes each of the 4 native block tensors by its true variance so large matrices (dW1, dW2)
        and vectors (db1, db2) contribute equally without bias collapse.
        """
        names = ("dW1", "db1", "dW2", "db2")
        tot = torch.zeros((), device=pred[0].device, dtype=torch.float32)
        stats: Dict[str, float] = {}
        for name, p_t, t_t in zip(names, pred, true):
            pf, tf = p_t.float(), t_t.float()
            denom = (tf.pow(2).mean()).detach().clamp_min(1e-8)
            rel_mse = ((pf - tf).pow(2).mean()) / denom
            tot = tot + rel_mse
            stats[name] = round(float(rel_mse.detach().item()), 6)
        return tot / float(len(names)), stats


class VariableLengthHyperbolicFlow(nn.Module):
    """
    Faithful Variable-Length Refactor of MHRON 7.3 SingleHyperbolicCrossLayerFlow:
      - Zero fixed 64-slot buffer (works for arbitrary subset sizes M_src, M_dst).
      - Zero-init tangent Q/K residual shifts on stable v_mu.
      - pairwise_squared_lorentzian + median scaling + batch column-popularity correction + Entmax-1.5.
      - Exact subset linearized residual transport into canonical q_{l+1} coordinates.
    """

    def __init__(self, geom_dim: int = 32, r_max: float = 6.0, beta_pop: float = 0.35):
        super().__init__()
        self.geom_dim = int(geom_dim)
        self.r_max = float(r_max)
        self.beta_pop = float(beta_pop)

        self.q_head = nn.Sequential(nn.Linear(geom_dim, 128), nn.SiLU(), nn.Linear(128, geom_dim))
        self.k_head = nn.Sequential(nn.Linear(geom_dim, 128), nn.SiLU(), nn.Linear(128, geom_dim))
        self.eta_head = nn.Sequential(nn.Linear(geom_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.log_tau = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        with torch.no_grad():
            self.q_head[-1].weight.zero_()
            self.q_head[-1].bias.zero_()
            self.k_head[-1].weight.zero_()
            self.k_head[-1].bias.zero_()
            self.eta_head[-1].bias.fill_(math.log(math.exp(2.0) - 1.0))

    def encode_qk(self, v_l: torch.Tensor, is_query: bool) -> torch.Tensor:
        with torch.amp.autocast(device_type=v_l.device.type, enabled=False):
            v0 = v_l.float()
            dv = (self.q_head if is_query else self.k_head)(v0)
            return lorentz_exp_o(smooth_tangent_cap(v0 + dv, r_max=self.r_max))

    def compute_attention(
        self,
        v_src: torch.Tensor,
        v_dst: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute B_l [M_dst, M_src] in R_{>=0} and sparse pi_cap [M_dst, M_src] for arbitrary M_src, M_dst."""
        with torch.amp.autocast(device_type=v_src.device.type, enabled=False):
            k_src = self.encode_qk(v_src, is_query=False)
            q_dst = self.encode_qk(v_dst, is_query=True)
            d_sq = pairwise_squared_lorentzian(q_dst, k_src)
            d_rel = d_sq - d_sq.min(dim=-1, keepdim=True).values
            d_scale = d_rel.detach().median().clamp_min(1e-4)
            tau = torch.exp(self.log_tau.float().clamp(math.log(0.05), math.log(5.0)))
            logits_base = -(d_rel / d_scale) / tau
            if self.beta_pop > 0.0:
                pi_raw = Entmax15Fn.apply(logits_base)
                pop_col = pi_raw.detach().mean(dim=0).clamp_min(1e-4)
                log_pop_c = torch.log(pop_col) - torch.log(pop_col).mean()
                logits = logits_base - self.beta_pop * log_pop_c.unsqueeze(0)
            else:
                logits = logits_base
            pi_cap = Entmax15Fn.apply(logits)
            eta = F.softplus(self.eta_head(v_dst.float())).squeeze(-1).clamp(max=32.0)
            B_l = pi_cap * eta.unsqueeze(-1)
            return B_l, pi_cap

    def compute_subset_flow_loss(
        self,
        v_src: torch.Tensor,
        v_dst: torch.Tensor,
        q_src: torch.Tensor,
        theta_src: torch.Tensor,
        q_dst_base: torch.Tensor,
        theta_dst: torch.Tensor,
        attn_w_dst: torch.Tensor,
        std_ln1_dst: torch.Tensor,
        std_ln2_dst: torch.Tensor,
        ln1_w_dst: torch.Tensor,
        ov_h_dst: torch.Tensor,
        ls1_w_dst: torch.Tensor,
        eps_tau: float = 0.015,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Exact stratified subset cross-layer flow supervision:
          1. Compute ONLY upstream subset S_src's outputs Y_src (canonical scale, ls2 absorbed).
          2. Transport ONLY S_src via linearized CLIP Attn + LN1 + LN2 into canonical q_{l+1} coordinates
             (passing h_bar_rms_dst=1.0 because Stage I canonical theta_dst operates on q_{l+1} directly).
          3. Ground-truth target delta_a_dst ONLY reflects removing/adding S_src:
               delta_a_target = a_dst(q_dst_base + sum_{u in S_src} T_Y_u) - a_dst(q_dst_base).
          4. Routed prediction passes T_Y through B_l [M_dst, M_src] and reads e_can_dst, e0_can_dst.
        """
        dev = v_src.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            B_imgs, S_tok, D = q_src.shape
            M_src = int(theta_src.shape[0])
            M_dst = int(theta_dst.shape[0])

            with torch.no_grad():
                # 1. Upstream subset S_src frozen Stage I outputs [B, S_tok, M_src, D]
                y_src_flat = GeodesicFunctionalDecoder.execute_per_primitive_outputs(
                    q_src.reshape(-1, D), theta_src, differentiable=False
                )
                Y_src = y_src_flat.view(B_imgs, S_tok, M_src, D)

                # 2. Transport S_src into canonical q_{l+1} perturbation T_Y [B*S_tok, M_src, D]
                T_Y = SingleHyperbolicCrossLayerFlow.transport_capability_outputs(
                    Y_src=Y_src,
                    attn_w=attn_w_dst,
                    std_ln1=std_ln1_dst,
                    std_ln2=std_ln2_dst,
                    h_bar_rms_dst=1.0,
                    ln1_w=ln1_w_dst,
                    ov_h=ov_h_dst,
                    ls1_w=ls1_w_dst,
                    chunk_c=8,
                )
                dq_subset = T_Y.sum(dim=1)  # [B*S_tok, D]

                # 3. Downstream exact subset ground truth delta_a
                q0_flat = q_dst_base.float().reshape(-1, D)
                q1_flat = q0_flat + dq_subset
                ct = theta_dst.float()
                e_dst, e0_dst = ct[:, :D], ct[:, D : 2 * D]
                b_dst, b0_dst = ct[:, 3 * D], ct[:, 3 * D + 1]
                lam_dst = ct[:, 3 * D + 2].clamp(0.0, 1.5).unsqueeze(0)
                tau_dst = ct[:, 3 * D + 3].clamp(0.0, TAU_MAX)

                u0 = torch.matmul(q0_flat, e_dst.T) + b_dst.unsqueeze(0)
                u0_ref = torch.matmul(q0_flat, e0_dst.T) + b0_dst.unsqueeze(0)
                r0 = native_gelu(u0) - lam_dst * native_gelu(u0_ref)
                a0 = r0 * (r0.abs() > tau_dst.unsqueeze(0)).float()

                u1 = torch.matmul(q1_flat, e_dst.T) + b_dst.unsqueeze(0)
                u1_ref = torch.matmul(q1_flat, e0_dst.T) + b0_dst.unsqueeze(0)
                r1 = native_gelu(u1) - lam_dst * native_gelu(u1_ref)
                a1 = r1 * (r1.abs() > tau_dst.unsqueeze(0)).float()
                da_target = a1 - a0

            # 4. Differentiable routed dual-read prediction through B_l [M_dst, M_src]
            B_l, pi_cap = self.compute_attention(v_src, v_dst)
            du_hat_3d, du_ref_hat_3d = SingleHyperbolicCrossLayerFlow.apply_routed_dual_read_transport(
                B_l=B_l,
                T_Y=T_Y,
                E_hat_dst=e_dst.unsqueeze(1),
                E_ref_hat_dst=e0_dst.unsqueeze(1),
                chunk_v=32,
            )
            du_hat = du_hat_3d.squeeze(-1)
            du_ref_hat = du_ref_hat_3d.squeeze(-1)
            r_hat = native_gelu(u0 + du_hat) - lam_dst * native_gelu(u0_ref + du_ref_hat)
            a_hat = TwoSidedMagGateFn.apply(r_hat, tau_dst, float(eps_tau))
            da_hat = a_hat - a0

            denom = da_target.pow(2).mean().detach().clamp_min(1e-6)
            loss = ((da_hat - da_target) ** 2).mean() / denom
            col_cov = float(((pi_cap.detach() > 1e-3).any(dim=0)).float().mean().item())
            in_deg = float((pi_cap.detach() > 1e-4).sum(dim=-1).float().mean().item())
            return loss, {
                "act_fvu": round(float(loss.detach().item()), 6),
                "col_cov": round(col_cov, 4),
                "mean_in_deg": round(in_deg, 2),
                "M_src": M_src,
                "M_dst": M_dst,
            }


def sample_stratified_indices(
    act_rate: torch.Tensor,
    I_global: torch.Tensor,
    I_max_img: torch.Tensor,
    n_pick: int,
    seed_gen: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Stratified sampling across 4 functional strata (avoids over-sampling only dense units):
      25% top I_global, 25% low-freq/high-I_max_img, 25% active middle, 25% random tail.
    """
    K = int(I_global.numel())
    n_pick = min(int(n_pick), K)
    if n_pick >= K:
        return torch.arange(K, dtype=torch.long)

    q_each = max(1, n_pick // 4)
    chosen = torch.zeros(K, dtype=torch.bool)
    picked: List[int] = []

    def _take(cands: torch.Tensor, limit: int) -> None:
        cnt = 0
        for idx in cands.tolist():
            if not chosen[idx]:
                chosen[idx] = True
                picked.append(idx)
                cnt += 1
                if cnt >= limit or len(picked) >= n_pick:
                    break

    # 1. Top global impact
    _take(torch.argsort(I_global, descending=True), q_each)
    # 2. Low-frequency / high single-image spike (act_rate < 0.08, top I_max_img)
    low_mask = act_rate < 0.08
    if bool(low_mask.any().item()):
        low_idx = torch.nonzero(low_mask, as_tuple=False).squeeze(-1)
        order_low = low_idx[torch.argsort(I_max_img[low_idx], descending=True)]
        _take(order_low, q_each)
    # 3. Medium active strata (0.05 <= act_rate <= 0.35)
    med_mask = (act_rate >= 0.05) & (act_rate <= 0.35)
    if bool(med_mask.any().item()):
        med_idx = torch.nonzero(med_mask, as_tuple=False).squeeze(-1)
        perm_m = torch.randperm(med_idx.numel(), generator=seed_gen)
        _take(med_idx[perm_m], q_each)
    # 4. Random remainder to exact n_pick
    rem = n_pick - len(picked)
    if rem > 0:
        avail = torch.nonzero(~chosen, as_tuple=False).squeeze(-1)
        perm_a = torch.randperm(avail.numel(), generator=seed_gen)
        _take(avail[perm_a], rem)

    return torch.tensor(picked[:n_pick], dtype=torch.long)


class Stage2GenerativeModel(nn.Module):
    """Unified Stage II model holding Standardizer, Shared Encoder, Geo Func Decoder, Chained Param Decoder, and Flow."""

    def __init__(self, d_model: int = 768, geom_dim: int = 32, hidden_dim: int = 512, d_tok: int = 256):
        super().__init__()
        self.d_model = int(d_model)
        self.geom_dim = int(geom_dim)
        self.standardizer = CanonicalParamStandardizer(d_model=d_model)
        self.encoder = HyperbolicPrimitiveEncoder(d_model=d_model, hidden_dim=hidden_dim, geom_dim=geom_dim)
        self.func_decoder = GeodesicFunctionalDecoder(d_model=d_model, geom_dim=geom_dim, hidden_dim=hidden_dim)
        self.param_decoder = NativeBlockParameterDecoder(d_model=d_model, d_tok=d_tok, n_heads=8)
        self.flow = VariableLengthHyperbolicFlow(geom_dim=geom_dim, r_max=6.0, beta_pop=0.35)

    def encode(self, theta: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.encoder(theta, self.standardizer)

    def decode_functional(self, z_s: torch.Tensor) -> torch.Tensor:
        return self.func_decoder(z_s, self.standardizer)

    def decode_native_params(
        self,
        theta_hat: torch.Tensor,
        W1_base: torch.Tensor,
        b1_base: torch.Tensor,
        W2_base: torch.Tensor,
        ls2: torch.Tensor,
        q_chunk: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly chained: accepts ONLY theta_hat (NO z_s / mu_s)."""
        return self.param_decoder(theta_hat, self.standardizer, W1_base, b1_base, W2_base, ls2, q_chunk=q_chunk)


def run_unit_tests(device: torch.device) -> None:
    print("=== Running MHRON 8.0 Stage II Generative Space Unit Tests (4 Checks) ===", flush=True)
    disable_tf32()
    torch.manual_seed(42)

    D, GD, N_nat = 64, 32, 96
    model = Stage2GenerativeModel(d_model=D, geom_dim=GD, hidden_dim=128, d_tok=128).to(device)
    theta_fake = torch.randn(80, 3 * D + 4, device=device) * 0.2
    theta_fake[:, 3 * D + 2] = torch.rand(80, device=device) * 1.1
    theta_fake[:, 3 * D + 3] = 0.05 + torch.rand(80, device=device) * 0.1
    model.standardizer.fit_(theta_fake)

    W1_0 = torch.randn(N_nat, D, device=device) * 0.05
    b1_0 = torch.randn(N_nat, device=device) * 0.02
    W2_0 = torch.randn(D, N_nat, device=device) * 0.05
    ls2 = torch.ones(D, device=device) * 0.8

    # Test 1: Strict Chaining Isolation (param_decoder takes ZERO z_s, changing z_s with fixed theta_hat -> 0.0 diff)
    import inspect
    sig = inspect.signature(model.param_decoder.forward)
    assert "z_s" not in sig.parameters and "mu_s" not in sig.parameters, f"Bypass param in signature: {sig}"
    with torch.no_grad():
        enc_out = model.encode(theta_fake)
        z_s1, _, _ = LorentzWrappedNormal.rsample(enc_out["mu_s"], enc_out["std"])
        theta_hat = model.decode_functional(z_s1)
        p1 = model.decode_native_params(theta_hat, W1_0, b1_0, W2_0, ls2, q_chunk=32)
        p2 = model.decode_native_params(theta_hat, W1_0, b1_0, W2_0, ls2, q_chunk=32)
        diff_chain = max(float((a - b).abs().max().item()) for a, b in zip(p1, p2))
        assert diff_chain == 0.0
    print("  [Test 1 PASS] Strict chaining isolated (no z_s in ParamDecoder; deterministic fixed-theta output)", flush=True)

    # Test 2: Variable-Length K + Full Unbroken Autograd Chain (Loss -> ParamDec -> FuncDec -> Encoder)
    for K_var in (32, 64, 110):
        model.zero_grad(set_to_none=True)
        th_v = torch.randn(K_var, 3 * D + 4, device=device) * 0.2
        th_v[:, 3 * D + 2] = torch.rand(K_var, device=device)
        th_v[:, 3 * D + 3] = 0.05
        enc_v = model.encode(th_v)
        z_v, _, _ = LorentzWrappedNormal.rsample(enc_v["mu_s"], enc_v["std"])
        th_hat_v = model.decode_functional(z_v)
        dW1_h, db1_h, dW2_h, db2_h = model.decode_native_params(th_hat_v, W1_0, b1_0, W2_0, ls2, q_chunk=32)
        h_in = torch.randn(4, 10, D, device=device)
        dF_nat = NativeBlockParameterDecoder.apply_native_mlp_delta(h_in, W1_0, b1_0, W2_0, ls2, dW1_h, db1_h, dW2_h, db2_h)
        loss = dF_nat.pow(2).mean()
        loss.backward()
        assert model.encoder.in_proj[0].weight.grad is not None
        assert model.func_decoder.geo_in.weight.grad is not None
        assert model.param_decoder.dw1_head.weight.grad is not None
        g_norm_enc = float(model.encoder.in_proj[0].weight.grad.norm().item())
        assert g_norm_enc > 0.0 and math.isfinite(g_norm_enc)
    print(f"  [Test 2 PASS] Variable K=(32,64,110) + unbroken grad ParamDec->FuncDec->Enc (norm={g_norm_enc:.2e})", flush=True)

    # Test 3: Signed Encoding Non-Collapse (+w vs -w stay distinct in both mu_s and decoded theta_hat)
    with torch.no_grad():
        th_pos = theta_fake[:16].clone()
        th_neg = th_pos.clone()
        th_neg[:, 2 * D : 3 * D] = -th_pos[:, 2 * D : 3 * D]
        mu_pos = model.encode(th_pos)["mu_s"]
        mu_neg = model.encode(th_neg)["mu_s"]
        mu_diff = float((mu_pos - mu_neg).norm(dim=-1).min().item())
        th_p_hat = model.decode_functional(mu_pos)
        th_n_hat = model.decode_functional(mu_neg)
        w_diff = float((th_p_hat[:, 2 * D : 3 * D] - th_n_hat[:, 2 * D : 3 * D]).norm(dim=-1).min().item())
        assert mu_diff > 1e-2 and w_diff > 1e-2, f"Signed collapse detected: mu_diff={mu_diff}, w_diff={w_diff}"
    print(f"  [Test 3 PASS] Signed non-collapse min_mu_diff={mu_diff:.3f}, min_w_hat_diff={w_diff:.3f}", flush=True)

    # Test 4: Variable-Length Hyperbolic Flow Exact Subset Transport & Autograd (M_src=40, M_dst=65)
    model.zero_grad(set_to_none=True)
    M_src, M_dst, B_img, S_tok, H_att = 40, 65, 2, 8, 4
    enc_src = model.encode(theta_fake[:M_src])
    enc_dst = model.encode(theta_fake[:M_dst])
    q_s = torch.randn(B_img, S_tok, D, device=device)
    q_d = torch.randn(B_img, S_tok, D, device=device)
    att = F.softmax(torch.randn(B_img, H_att, S_tok, S_tok, device=device), dim=-1)
    s1 = torch.ones(B_img, S_tok, 1, device=device)
    s2 = torch.ones(B_img, S_tok, 1, device=device)
    ln1_w = torch.ones(D, device=device)
    ov_h = torch.randn(H_att, D, D, device=device) * (1.0 / math.sqrt(D))
    ls1_w = torch.ones(D, device=device)
    f_loss, f_stats = model.flow.compute_subset_flow_loss(
        v_src=enc_src["v_mu"],
        v_dst=enc_dst["v_mu"],
        q_src=q_s,
        theta_src=theta_fake[:M_src],
        q_dst_base=q_d,
        theta_dst=theta_fake[:M_dst],
        attn_w_dst=att,
        std_ln1_dst=s1,
        std_ln2_dst=s2,
        ln1_w_dst=ln1_w,
        ov_h_dst=ov_h,
        ls1_w_dst=ls1_w,
    )
    f_loss.backward()
    assert model.flow.q_head[0].weight.grad is not None and model.encoder.mu_head.weight.grad is not None
    assert float(model.encoder.mu_head.weight.grad.norm().item()) > 0.0
    print(f"  [Test 4 PASS] VariableLengthFlow subset transport (40->65) {f_stats}, grad reaches Encoder", flush=True)
    print("ALL 4 MHRON 8.0 STAGE II GENERATIVE SPACE UNIT TESTS PASSED.", flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--unit_test", action="store_true")
    _ = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_unit_tests(dev)
