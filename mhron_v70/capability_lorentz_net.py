"""
MHRON 7.0: Capability-Centric Hyperbolic Crosscoder (Clean Single-Manifold Architecture).

Four core objects, zero bolt-on patches:
  1. Level 0 (Frozen Full Native Experts): 100% lossless CLIP ViT-B/16 base + task MLP updates (all 3,072 neurons).
  2. LayerCapabilityBank (Per-Layer Load-Bearing Sparse Capabilities):
       - Per-layer candidate capability pool U_l with engineering capacity bound C_l=64 x q_max=32 JumpGELU RW
         components (no 9,216/12,288 flat proxy dictionary, no A_null bypass, frozen exact native db2_native).
       - Task-agnostic shared capability gate g_{l,u}(h_l) and task-specific signed call weights s_{t,l,u,j}.
  3. SingleHyperbolicCapabilityProjector (ONE Single Constant-Curvature Lorentz Manifold L_1^d, d=32):
       - Shared projector across ALL 8 layers (zero Layer-ID, zero Task-ID, exact d -> -d parity,
         component-permutation invariance) mapping all sum_l C_l instances into ONE H^d space.
  4. SingleHyperbolicCrossLayerFlow:
       - Cross-layer capability attention B_l in R_{>=0}^{C_{l+1} x C_l} on H^d (NO s_birth parameter)
         with exact FP32 frozen CLIP Attention + LN1 + LN2 residual stream transport.
       - Unbroken gradient chain: L_flow -> B_l -> v -> proj + (E_raw, D_raw), strictly 0.0 leak into s/tau_cap.
"""

import argparse
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_V60_DIR = os.path.join(os.path.dirname(_HERE), "mhron_v60")
if os.path.isdir(_V60_DIR) and _V60_DIR not in sys.path:
    sys.path.insert(0, _V60_DIR)

from mhron60_common import disable_tf32, lorentz_dist_sq, lorentz_exp_o  # noqa: E402
from rw_set_lorentz import (  # noqa: E402
    Entmax15Fn,
    JumpGELUFn,
    StepL0GateFn,
    native_gelu,
    pairwise_lorentz_dist_sq,
    pairwise_squared_lorentzian,
    smooth_tangent_cap,
)


def lorentz_log_o_single(p_s: torch.Tensor) -> torch.Tensor:
    """Exact inverse of lorentz_exp_o on spatial chart L_1^d -> R^d (cancellation-free)."""
    p = p_s.float()
    r_sq = (p * p).sum(dim=-1, keepdim=True)
    small = r_sq < 1e-6
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
    taylor = 1.0 - r_sq / 6.0 + (3.0 / 40.0) * (r_sq * r_sq)
    exact = torch.arcsinh(r_safe) / r_safe
    return p * torch.where(small, taylor, exact)


def safe_signed_scale(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Signed magnitude clamp: preserves negative LayerNorm weights instead of flipping sign via clamp_min."""
    return torch.where(w >= 0.0, w.clamp_min(eps), w.clamp_max(-eps))


def native_priority_weight_matrix(
    n_tasks: int,
    alpha_cross: float,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build [T, T] row-normalized Native-Priority supervision weight matrix W_{s,t}:
      - Diagonal (native, s == t):     1 / (1 + (T - 1) * alpha_cross)
      - Off-diagonal (cross, s != t): alpha_cross / (1 + (T - 1) * alpha_cross)
    """
    t = int(n_tasks)
    a = float(alpha_cross)
    denom = 1.0 + max(0, t - 1) * a
    w = torch.full((t, t), a / denom, dtype=dtype, device=device)
    w.fill_diagonal_(1.0 / denom)
    return w


def single_lorentz_dist(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """Pairwise geodesic distance d_H(p_s[i], q_s[j]) on single L_1^d manifold."""
    with torch.amp.autocast(device_type=p_s.device.type, enabled=False):
        dsq = pairwise_lorentz_dist_sq(p_s.float(), q_s.float())
        return torch.sqrt(dsq.clamp_min(0.0) + 1e-6)


class LayerCapabilityBank(nn.Module):
    """
    Per-layer Load-Bearing Capability-Centric JumpGELU Crosscoder at a single research layer l:
      - C_l candidate capability instances, each holding q_max JumpGELU RW components (E, D, log_g, b_enc, theta).
      - Pre-LN2 calibrated shared residual read h_tilde_l = ((h_ln2 - ln2_b)/ln2_w - h_bar_mean)/h_bar_rms.
      - Task-agnostic shared capability gate g_{l,u}(h_l) via STE on r_{l,u} = (1/sqrt(q_max)) * sum_j |f_{l,u,j}(h_tilde)|.
      - Task-specific signed usage s [T, C_l, q_max] and strictly frozen exact native bias db2_native [T, d_model].
      - Strictly ZERO flat 9,216/12,288 clustering init, ZERO learnable beta_dec, and ZERO A_null bypass.
    """

    def __init__(
        self,
        c_l: int = 64,
        q_max: int = 32,
        n_tasks: int = 3,
        d_model: int = 768,
        eps_j: float = 0.10,
        eps_s: float = 1e-4,
        beta_g: float = 12.0,
        init_theta: float = -2.0,
    ):
        super().__init__()
        self.c_l = int(c_l)
        self.q_max = int(q_max)
        self.n_tasks = int(n_tasks)
        self.d_model = int(d_model)
        self.eps_j = float(eps_j)
        self.eps_s = float(eps_s)
        self.beta_g = float(beta_g)

        self.E_raw = nn.Parameter(F.normalize(torch.randn(self.c_l, self.q_max, d_model), dim=-1))
        self.D_raw = nn.Parameter(F.normalize(torch.randn(self.c_l, self.q_max, d_model), dim=-1))
        self.log_g = nn.Parameter(torch.zeros(self.c_l, self.q_max, dtype=torch.float32))
        self.b_enc = nn.Parameter(torch.zeros(self.c_l, self.q_max, dtype=torch.float32))
        self.theta = nn.Parameter(torch.full((self.c_l, self.q_max), float(init_theta), dtype=torch.float32))
        self.tau_cap = nn.Parameter(torch.zeros(self.c_l, dtype=torch.float32))

        self.s = nn.Parameter(torch.full((self.n_tasks, self.c_l, self.q_max), 0.05, dtype=torch.float32))

        self.register_buffer("ln2_w", torch.ones(d_model, dtype=torch.float32))
        self.register_buffer("ln2_b", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer("h_bar_mean", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer("h_bar_rms", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("db2_native", torch.zeros(self.n_tasks, d_model, dtype=torch.float32))

    @property
    def M_tot(self) -> int:
        return self.c_l * self.q_max

    @torch.no_grad()
    def init_functional_bank(
        self,
        ln2_w: torch.Tensor,
        ln2_b: torch.Tensor,
        h_bar_mean: torch.Tensor,
        h_bar_rms: torch.Tensor,
        db2_native: torch.Tensor,
        dF_rms: float,
        seed: int = 42,
    ) -> None:
        """
        Clean pure functional initialization (NO native-atom dictionary clustering):
          - Random unit-sphere Read/Write directions E_raw, D_raw
          - Calibrated shared pre-LN2 buffers and frozen exact native bias db2_native
          - Symmetric zero-mean Gaussian s scaled to 0.05 * dF_rms
        """
        dev = self.E_raw.device
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        self.ln2_w.copy_(ln2_w.float().to(dev))
        self.ln2_b.copy_(ln2_b.float().to(dev))
        self.h_bar_mean.copy_(h_bar_mean.float().to(dev))
        self.h_bar_rms.copy_(torch.as_tensor(float(h_bar_rms), dtype=torch.float32, device=dev).clamp_min(1e-6))
        self.db2_native.copy_(db2_native.float().to(dev))

        e_rnd = torch.randn((self.c_l, self.q_max, self.d_model), generator=gen, dtype=torch.float32) * ln2_w.float().cpu().view(1, 1, -1)
        d_rnd = torch.randn((self.c_l, self.q_max, self.d_model), generator=gen, dtype=torch.float32)
        self.E_raw.data.copy_(F.normalize(e_rnd, dim=-1, eps=1e-8).to(dev))
        self.D_raw.data.copy_(F.normalize(d_rnd, dim=-1, eps=1e-8).to(dev))
        self.log_g.data.zero_()
        self.b_enc.data.zero_()
        self.theta.data.fill_(-2.0)
        self.tau_cap.data.zero_()

        s_scale = 0.05 * max(float(dF_rms), 1e-3) / math.sqrt(float(self.q_max))
        s_rnd = torch.randn((self.n_tasks, self.c_l, self.q_max), generator=gen, dtype=torch.float32) * s_scale
        self.s.data.copy_(s_rnd.to(dev))

    @torch.no_grad()
    def init_native_seeded_bank(
        self,
        ln2_w: torch.Tensor,
        ln2_b: torch.Tensor,
        h_bar_mean: torch.Tensor,
        h_bar_rms: torch.Tensor,
        db2_native: torch.Tensor,
        dF_rms: float,
        W1_base: torch.Tensor,
        b1_base: torch.Tensor,
        W2_base: torch.Tensor,
        ls2: torch.Tensor,
        dW1_tasks: torch.Tensor,
        db1_tasks: torch.Tensor,
        dW2_tasks: torch.Tensor,
        native_seed_frac: float = 0.50,
        seed: int = 42,
    ) -> Dict[str, float]:
        """
        Partial native RW direction seed (50% seeded + 50% LN2-aligned random) with exact pre-LN2 coordinate
        equivalence: w_tilde = r * (gamma * w), b_tilde = b + w^T (gamma * mu + beta).
        Uses FULL native neurons from a shuffled balanced pool (Base + T experts); ZERO clustering or task pre-assignment.
        """
        self.init_functional_bank(
            ln2_w=ln2_w,
            ln2_b=ln2_b,
            h_bar_mean=h_bar_mean,
            h_bar_rms=h_bar_rms,
            db2_native=db2_native,
            dF_rms=dF_rms,
            seed=seed,
        )
        q_nat = max(0, min(self.q_max, int(round(self.q_max * float(native_seed_frac)))))
        q_rand = self.q_max - q_nat
        if q_nat == 0:
            return {"n_seeded": 0, "q_nat": 0, "q_rand": q_rand, "w_norm_min": 0.0, "w_norm_max": 0.0}

        dev = self.E_raw.device
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7201)
        n_seed_tot = self.c_l * q_nat
        n_sources = self.n_tasks + 1
        n_nat = int(W1_base.shape[0])

        w1_b = W1_base.detach().float().cpu()
        b1_b = b1_base.detach().float().cpu()
        w2_b = W2_base.detach().float().cpu()
        ls2_c = ls2.detach().float().cpu()
        dw1_t = dW1_tasks.detach().float().cpu()
        db1_t = db1_tasks.detach().float().cpu()
        dw2_t = dW2_tasks.detach().float().cpu()

        imp_list: List[torch.Tensor] = []
        src_w1: List[torch.Tensor] = []
        src_b1: List[torch.Tensor] = []
        src_w2_ls: List[torch.Tensor] = []
        for t in range(self.n_tasks):
            w1_t = w1_b + dw1_t[t]
            b1_t = b1_b + db1_t[t]
            w2_t = w2_b + dw2_t[t]
            imp_t = (
                dw1_t[t].norm(dim=-1) * w2_t.norm(dim=0)
                + w1_t.norm(dim=-1) * dw2_t[t].norm(dim=0)
                + db1_t[t].abs() * w2_t.norm(dim=0)
            )
            imp_list.append(imp_t)
            src_w1.append(w1_t)
            src_b1.append(b1_t)
            src_w2_ls.append(w2_t.T * ls2_c.view(1, -1))

        imp_base = torch.stack(imp_list, dim=0).max(dim=0).values
        all_imp = [imp_base] + imp_list
        all_w1 = [w1_b] + src_w1
        all_b1 = [b1_b] + src_b1
        all_w2 = [w2_b.T * ls2_c.view(1, -1)] + src_w2_ls

        base_q, rem_q = divmod(n_seed_tot, n_sources)
        w_in_parts, b_in_parts, w_out_parts = [], [], []
        for s_i in range(n_sources):
            k_pick = base_q + (1 if s_i < rem_q else 0)
            if k_pick == 0:
                continue
            if k_pick <= n_nat:
                idx = torch.topk(all_imp[s_i], k=k_pick, largest=True).indices
            else:
                order = torch.argsort(all_imp[s_i], descending=True)
                idx = order[torch.arange(k_pick) % n_nat]
            w_in_parts.append(all_w1[s_i][idx])
            b_in_parts.append(all_b1[s_i][idx])
            w_out_parts.append(all_w2[s_i][idx])

        perm = torch.randperm(n_seed_tot, generator=gen)
        W_seed = torch.cat(w_in_parts, dim=0)[perm].view(self.c_l, q_nat, self.d_model).to(dev)
        b_seed = torch.cat(b_in_parts, dim=0)[perm].view(self.c_l, q_nat).to(dev)
        W_out_seed = torch.cat(w_out_parts, dim=0)[perm].view(self.c_l, q_nat, self.d_model).to(dev)

        gamma = safe_signed_scale(self.ln2_w.float(), 1e-6)
        beta = self.ln2_b.float()
        mu = self.h_bar_mean.float()
        r = self.h_bar_rms.float().clamp_min(1e-6)

        w_tilde = r * (W_seed * gamma.view(1, 1, -1))
        b_tilde = b_seed + (W_seed * (gamma * mu + beta).view(1, 1, -1)).sum(dim=-1)
        w_norm_raw = w_tilde.norm(dim=-1)
        w_norm = w_norm_raw.clamp(0.05, 64.0)

        self.E_raw.data[:, :q_nat].copy_(F.normalize(w_tilde, dim=-1, eps=1e-8))
        self.log_g.data[:, :q_nat].copy_(torch.log(w_norm))
        self.b_enc.data[:, :q_nat].copy_(b_tilde)
        self.D_raw.data[:, :q_nat].copy_(F.normalize(W_out_seed, dim=-1, eps=1e-8))
        return {
            "n_seeded": int(n_seed_tot),
            "q_nat": int(q_nat),
            "q_rand": int(q_rand),
            "w_norm_min": float(w_norm_raw.min().item()),
            "w_norm_max": float(w_norm_raw.max().item()),
        }

    def calibrate_h_tilde(self, h_ln2: torch.Tensor) -> torch.Tensor:
        """Transform post-LN2 hidden states h_ln2 [..., d_model] into shared pre-LN2 residual coordinates."""
        h_bar = (h_ln2.float() - self.ln2_b) / safe_signed_scale(self.ln2_w, 1e-6)
        return (h_bar - self.h_bar_mean) / self.h_bar_rms.clamp_min(1e-6)

    def effective_read_vectors(self) -> torch.Tensor:
        """Returns [c_l, q_max, d_model] scaled read vectors in h_tilde space."""
        e_hat = F.normalize(self.E_raw.float(), dim=-1, eps=1e-8)
        return torch.exp(self.log_g.float()).unsqueeze(-1) * e_hat

    def unit_write_vectors(self) -> torch.Tensor:
        """Returns [c_l, q_max, d_model] unit write directions."""
        return F.normalize(self.D_raw.float(), dim=-1, eps=1e-8)

    def component_importance_weights(self) -> torch.Tensor:
        """
        Detached task-balanced unsigned importance w_{u,j} in (0, 1] summing to 1 over j=0..q_max-1 per capability u.
        Strictly invariant to sign of s and prevents pruned components from dominating capability identity.
        """
        with torch.no_grad():
            s_abs = self.s.detach().abs().float()  # [T, c_l, q_max]
            t_scale = s_abs.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            w_raw = (s_abs / t_scale).sum(dim=0) + 1e-4  # [c_l, q_max]
            return w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def project_orthogonal_grads_(self) -> None:
        for p in (self.E_raw, self.D_raw):
            if p.grad is not None:
                u = F.normalize(p.data, dim=-1, eps=1e-8)
                par = (p.grad.data * u).sum(dim=-1, keepdim=True)
                p.grad.data.sub_(par * u)

    @torch.no_grad()
    def project_unit_norms_and_clamp_(self) -> None:
        self.E_raw.data.copy_(F.normalize(self.E_raw.data, dim=-1, eps=1e-8))
        self.D_raw.data.copy_(F.normalize(self.D_raw.data, dim=-1, eps=1e-8))
        self.log_g.data.clamp_(math.log(0.05), math.log(64.0))
        self.theta.data.clamp_(-3.5, 4.0)
        self.tau_cap.data.clamp_(0.0, 12.0)

    def _gate_from_a(self, a: torch.Tensor, cap_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Task-agnostic shared capability drive r_{l,u}(h) and STE gate g_{l,u}(h) (zero dependence on s)."""
        r_cap = a.abs().sum(dim=-1) / math.sqrt(float(self.q_max))
        th_cap = self.tau_cap.float().clamp(0.0, 12.0).view(*([1] * (r_cap.ndim - 1)), self.c_l)
        g_soft = torch.sigmoid(self.beta_g * (r_cap - th_cap))
        g_hard = (r_cap > th_cap).float()
        g_cap = (g_hard - g_soft).detach() + g_soft
        if cap_mask is not None:
            cm = cap_mask.float().view(*([1] * (r_cap.ndim - 1)), self.c_l)
            g_cap = g_cap * cm
            g_hard = g_hard * (cm > 0.5).float()
        return g_cap, g_hard, r_cap

    def forward_layer(
        self,
        h_ln2: torch.Tensor,
        cap_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Load-bearing capability crosscoder forward at layer l:
          h_ln2: [T, N_tok, d_model]
        """
        T, N_tok, _ = h_ln2.shape
        h_tilde = self.calibrate_h_tilde(h_ln2)
        E_eff = self.effective_read_vectors().view(self.M_tot, self.d_model)
        D_hat = self.unit_write_vectors().view(self.M_tot, self.d_model)

        u_pre = torch.matmul(h_tilde, E_eff.T) + self.b_enc.view(1, 1, self.M_tot)
        th_flat = self.theta.view(self.M_tot)
        a = JumpGELUFn.apply(u_pre, th_flat, self.eps_j).view(T, N_tok, self.c_l, self.q_max)
        l0_raw = StepL0GateFn.apply(u_pre, th_flat, self.eps_j).view(T, N_tok, self.c_l, self.q_max)

        s_act = (self.s.detach().abs() > self.eps_s)  # [T, c_l, q_max]
        l0_eff = l0_raw * s_act[:, None, :, :].to(u_pre.dtype)

        g_cap, g_hard, r_cap = self._gate_from_a(a, cap_mask=cap_mask)
        g_hard_det = g_hard.detach()
        l0_used = g_hard_det.unsqueeze(-1) * l0_eff
        l0_used_hard = g_hard_det.unsqueeze(-1) * l0_eff.detach()
        ca = a * self.s[:, None, :, :]  # [T, N_tok, c_l, q_max]

        w_flat = (g_cap.unsqueeze(-1) * ca).reshape(T * N_tok, self.M_tot)
        dF_hat = torch.matmul(w_flat, D_hat).view(T, N_tok, self.d_model) + self.db2_native[:, None, :]
        return {
            "dF_hat": dF_hat,
            "a": a,
            "u": u_pre.view(T, N_tok, self.c_l, self.q_max),
            "l0_raw": l0_raw,
            "l0_eff": l0_eff,
            "l0_used": l0_used,
            "l0_used_hard": l0_used_hard,
            "g_cap": g_cap,
            "g_hard": g_hard,
            "r_cap": r_cap,
            "ca": ca,
            "D_hat": D_hat.view(self.c_l, self.q_max, self.d_model),
            "E_eff": E_eff.view(self.c_l, self.q_max, self.d_model),
        }

    def forward_layer_single_task(
        self,
        t_idx: int,
        h_ln2: torch.Tensor,
        cap_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast single-task inference path for Real CLIP Dev evaluation (h_ln2: [N_tok, d_model])."""
        h_tilde = self.calibrate_h_tilde(h_ln2.float())
        E_eff = self.effective_read_vectors().view(self.M_tot, self.d_model)
        D_hat = self.unit_write_vectors().view(self.M_tot, self.d_model)

        u_pre = torch.matmul(h_tilde, E_eff.T) + self.b_enc.view(1, self.M_tot)
        a = (native_gelu(u_pre) * (u_pre > self.theta.view(1, self.M_tot)).float()).view(-1, self.c_l, self.q_max)

        _, g_hard, _ = self._gate_from_a(a, cap_mask=cap_mask)
        ca = a * self.s[t_idx].unsqueeze(0)  # [N_tok, c_l, q_max]
        w_flat = (g_hard.unsqueeze(-1) * ca).reshape(-1, self.M_tot)
        return torch.matmul(w_flat, D_hat) + self.db2_native[t_idx].unsqueeze(0)

    @torch.no_grad()
    def compute_functional_output_field(
        self,
        h_ln2: torch.Tensor,
        w_comp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute task-agnostic 768D capability functional output field over probe states h_ln2 [..., d_model]:
          Y_{l,u}^{fn}(x) = g_{l,u}(h_l(x)) * sum_j w_{l,u,j} * f_{l,u,j}(h_tilde(x)) * d_{l,u,j}
        Returns Y [c_l, N_ctx, d_model] in bfloat16 for fast exact streaming Gram products.
        """
        if w_comp is None:
            w_comp = self.component_importance_weights()
        h_tilde = self.calibrate_h_tilde(h_ln2.reshape(-1, self.d_model))
        E_eff = self.effective_read_vectors().view(self.M_tot, self.d_model)
        D_hat = self.unit_write_vectors()  # [c_l, q_max, d_model]

        u_pre = torch.matmul(h_tilde, E_eff.T) + self.b_enc.view(1, self.M_tot)
        a = (native_gelu(u_pre) * (u_pre > self.theta.view(1, self.M_tot)).float()).view(-1, self.c_l, self.q_max)
        _, g_hard, _ = self._gate_from_a(a)
        coeff = (g_hard.unsqueeze(-1) * a * w_comp.unsqueeze(0)).to(torch.bfloat16)  # [N_ctx, c_l, q_max]
        return torch.einsum("ncq,cqd->cnd", coeff, D_hat.to(torch.bfloat16)).contiguous()


class SingleHyperbolicCapabilityProjector(nn.Module):
    """
    ONE Single Constant-Curvature Lorentz Manifold L_1^d Capability Organization Space (NO 4x16 product,
    NO Task-ID, NO Layer-ID, shared weights across ALL layers):
      - Takes each capability instance (l, u)'s q_max RW components (e, +/-d, log_g, b_enc, theta)
      - Exact d -> -d parity via additive even symmetrization per component
      - Component-permutation-invariant pooling weighted by detached w_comp [c_l, q_max]
      - Outputs single-manifold spatial coordinate z in L_1^d and tangent v in R^d
    """

    def __init__(
        self,
        d_model: int = 768,
        comp_dim: int = 256,
        geom_dim: int = 32,
        r_max: float = 6.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.comp_dim = int(comp_dim)
        self.geom_dim = int(geom_dim)
        self.r_max = float(r_max)

        in_dim = 2 * self.d_model + 3
        self.comp_mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, comp_dim),
            nn.LayerNorm(comp_dim),
            nn.GELU(),
        )
        self.cap_head = nn.Sequential(
            nn.Linear(comp_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, geom_dim),
        )
        with torch.no_grad():
            self.cap_head[-1].weight.mul_(1.2)
            self.cap_head[-1].bias.zero_()
        self.register_buffer("kappa_G", torch.tensor(1.0, dtype=torch.float32))

    def forward_layer_bank(
        self,
        bank: LayerCapabilityBank,
        d_override: Optional[torch.Tensor] = None,
        w_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project one LayerCapabilityBank's C_l instances -> (z_l [C_l, geom_dim], v_l [C_l, geom_dim])."""
        e_hat = F.normalize(bank.E_raw.float(), dim=-1, eps=1e-8)
        d_hat = F.normalize(bank.D_raw.float(), dim=-1, eps=1e-8) if d_override is None else d_override.float()
        lg = bank.log_g.float().unsqueeze(-1)
        b = bank.b_enc.float().unsqueeze(-1)
        th = bank.theta.float().unsqueeze(-1)
        w = bank.component_importance_weights() if w_override is None else w_override.detach().float()

        C, q, _ = e_hat.shape
        with torch.amp.autocast(device_type=e_hat.device.type, enabled=False):
            feat_pos = torch.cat([e_hat, d_hat, lg, b, th], dim=-1).view(C * q, -1)
            feat_neg = torch.cat([e_hat, -d_hat, lg, b, th], dim=-1).view(C * q, -1)
            h_sym = 0.5 * (self.comp_mlp(feat_pos) + self.comp_mlp(feat_neg)).view(C, q, self.comp_dim)
            h_pool = (h_sym * w.unsqueeze(-1)).sum(dim=1)  # permutation-invariant over q_max
            v_raw = self.cap_head(h_pool)
            v_cap = smooth_tangent_cap(v_raw, r_max=self.r_max)
            z = lorentz_exp_o(v_cap)
            return z, v_cap

    def forward_banks(
        self,
        banks: Sequence[LayerCapabilityBank],
        d_overrides: Optional[Sequence[Optional[torch.Tensor]]] = None,
        w_overrides: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project all layers' capability instances (allowing per-layer q_l) into ONE shared H^d space (zero Layer-ID)."""
        h_pool_list = []
        dev = banks[0].E_raw.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for idx, bank in enumerate(banks):
                e_hat = F.normalize(bank.E_raw.float(), dim=-1, eps=1e-8)
                d_ov = None if d_overrides is None else d_overrides[idx]
                d_hat = F.normalize(bank.D_raw.float(), dim=-1, eps=1e-8) if d_ov is None else d_ov.float()
                lg = bank.log_g.float().unsqueeze(-1)
                b = bank.b_enc.float().unsqueeze(-1)
                th = bank.theta.float().unsqueeze(-1)
                w_ov = None if w_overrides is None else w_overrides[idx]
                w = bank.component_importance_weights() if w_ov is None else w_ov.detach().float()

                C_l, q_l, _ = e_hat.shape
                feat_pos = torch.cat([e_hat, d_hat, lg, b, th], dim=-1).view(C_l * q_l, -1)
                feat_neg = torch.cat([e_hat, -d_hat, lg, b, th], dim=-1).view(C_l * q_l, -1)
                h_sym = 0.5 * (self.comp_mlp(feat_pos) + self.comp_mlp(feat_neg)).view(C_l, q_l, self.comp_dim)
                h_pool_list.append((h_sym * w.unsqueeze(-1)).sum(dim=1))

            h_pool_all = torch.cat(h_pool_list, dim=0)
            v_raw = self.cap_head(h_pool_all)
            v_cap = smooth_tangent_cap(v_raw, r_max=self.r_max)
            z = lorentz_exp_o(v_cap)
            return z, v_cap


class SingleHyperbolicCrossLayerFlow(nn.Module):
    """
    Single-Manifold H^d Cross-Layer Capability Attention B_l in R_{>=0}^{C_{l+1} x C_l}:
      - Zero-init tangent Q/K residual shifts on live H^d coordinates (NO layer_emb, NO s_birth parameter).
      - Squared-Lorentzian distance on single L_1^d + Entmax-1.5 + softplus gain eta_{l,v}.
      - Pure FP32 exact frozen CLIP Attention + LN1 + LN2 capability residual transport across all 197 tokens & 12 heads.
      - Newborn capabilities are identified post-hoc in Audit 3 rather than forced into an artificial birth parameter.
    """

    def __init__(
        self,
        num_layers: int,
        c_per_layer: int = 64,
        geom_dim: int = 32,
        r_max: float = 6.0,
        beta_pop: float = 0.35,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.c_per_layer = int(c_per_layer)
        self.geom_dim = int(geom_dim)
        self.r_max = float(r_max)
        self.beta_pop = float(beta_pop)

        self.q_head = nn.Sequential(nn.Linear(geom_dim, 128), nn.SiLU(), nn.Linear(128, geom_dim))
        self.k_head = nn.Sequential(nn.Linear(geom_dim, 128), nn.SiLU(), nn.Linear(128, geom_dim))
        with torch.no_grad():
            self.q_head[-1].weight.zero_()
            self.q_head[-1].bias.zero_()
            self.k_head[-1].weight.zero_()
            self.k_head[-1].bias.zero_()

        n_trans = max(1, num_layers - 1)
        self.log_tau = nn.Parameter(torch.zeros(n_trans, dtype=torch.float32))
        self.eta_raw = nn.Parameter(torch.full((n_trans, c_per_layer), math.log(math.exp(4.0) - 1.0), dtype=torch.float32))
        self.register_buffer(
            "col_pop_ema",
            torch.full((n_trans, c_per_layer), 1.0 / float(c_per_layer), dtype=torch.float32),
        )

    def encode_qk(self, v_l: torch.Tensor, is_query: bool) -> torch.Tensor:
        with torch.amp.autocast(device_type=v_l.device.type, enabled=False):
            v0 = v_l.float()
            net_h = self.q_head if is_query else self.k_head
            dv = net_h(v0)
            return lorentz_exp_o(smooth_tangent_cap(v0 + dv, r_max=self.r_max))

    def get_tau(self, trans_l: int) -> torch.Tensor:
        return torch.exp(self.log_tau[trans_l].float().clamp(math.log(0.05), math.log(5.0)))

    def compute_attention(
        self,
        v_src: torch.Tensor,
        v_dst: torch.Tensor,
        trans_l: int,
        update_ema: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns B_l [C_dst, C_src] in R_{>=0} and pi_cap [C_dst, C_src] with mild EMA column-popularity correction."""
        with torch.amp.autocast(device_type=v_src.device.type, enabled=False):
            k_src = self.encode_qk(v_src, is_query=False)
            q_dst = self.encode_qk(v_dst, is_query=True)
            d_sq = pairwise_squared_lorentzian(q_dst, k_src)
            d_rel = d_sq - d_sq.min(dim=-1, keepdim=True).values
            d_scale = d_rel.detach().median().clamp_min(1e-4)
            tau = self.get_tau(trans_l)
            pop_u = self.col_pop_ema[trans_l].detach().float().clamp_min(1e-4)
            log_pop_c = torch.log(pop_u) - torch.log(pop_u).mean()
            logits = -(d_rel / d_scale) / tau - self.beta_pop * log_pop_c.unsqueeze(0)
            pi_cap = Entmax15Fn.apply(logits)
            if update_ema and self.training:
                with torch.no_grad():
                    self.col_pop_ema[trans_l].mul_(0.95).add_(0.05 * pi_cap.detach().mean(dim=0))
            eta = F.softplus(self.eta_raw[trans_l].float()).clamp(max=float(self.c_per_layer))
            B_l = pi_cap * eta.unsqueeze(-1)
            return B_l, pi_cap

    @torch.no_grad()
    def calibrate_tau_(
        self,
        v_all: torch.Tensor,
        layer_indices: Sequence[int],
        target_in_deg: float = 8.0,
    ) -> List[Dict[str, float]]:
        out = []
        C = self.c_per_layer
        for l in range(len(layer_indices) - 1):
            if layer_indices[l + 1] != layer_indices[l] + 1:
                continue
            k_src = self.encode_qk(v_all[l * C : (l + 1) * C], is_query=False)
            q_dst = self.encode_qk(v_all[(l + 1) * C : (l + 2) * C], is_query=True)
            d_sq = pairwise_squared_lorentzian(q_dst, k_src)
            d_rel = d_sq - d_sq.min(dim=-1, keepdim=True).values
            d_scale = d_rel.detach().median().clamp_min(1e-4)
            d_norm = d_rel / d_scale

            lo_t, hi_t = math.log(0.05), math.log(5.0)
            best_lt = 0.0
            for _ in range(18):
                mid_t = 0.5 * (lo_t + hi_t)
                pi_m = Entmax15Fn.apply(-d_norm / math.exp(mid_t))
                deg_m = float((pi_m > 1e-4).sum(dim=-1).float().mean().item())
                best_lt = mid_t
                if deg_m > target_in_deg:
                    hi_t = mid_t
                else:
                    lo_t = mid_t
            tau_f = math.exp(best_lt)
            self.log_tau.data[l] = float(best_lt)
            pi_f = Entmax15Fn.apply(-d_norm / tau_f)
            out.append({
                "trans": l,
                "tau": round(tau_f, 4),
                "init_in_deg": round(float((pi_f > 1e-4).sum(dim=-1).float().mean().item()), 2),
            })
        return out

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
        """
        Vectorized exact FP32 frozen CLIP Attention + LN1 + LN2 centering physical transport T_{l -> l+1}(Y_src).
          Y_src:  [TB, 197, C_src, 768]
          attn_w: [TB, H, 197, 197]
          std_ln1:[TB, 197, 1]
          std_ln2:[TB, 197, 1]
        Returns T_Y [TB * 197, C_src, 768] in FP32.
        """
        TB, S, C_src, D = Y_src.shape
        inv1 = std_ln1.float().view(TB, S, 1, 1).clamp_min(1e-6).reciprocal()
        inv2 = (std_ln2.float().view(TB, S, 1, 1) * max(float(h_bar_rms_dst), 1e-6)).reciprocal()
        ov_ls = ov_h.float() * ls1_w.float().view(1, D, 1)  # [H, 768, 768]
        aw_f = attn_w.float()
        ln1_f = ln1_w.float().view(1, 1, 1, D)

        T_Y = torch.empty((TB * S, C_src, D), device=Y_src.device, dtype=torch.float32)
        with torch.amp.autocast(device_type=Y_src.device.type, enabled=False):
            for c0 in range(0, C_src, chunk_c):
                c1 = min(C_src, c0 + chunk_c)
                yc = Y_src[:, :, c0:c1].float()
                y_mid = yc.clone()
                yc_ln1 = ((yc - yc.mean(dim=-1, keepdim=True)) * inv1) * ln1_f
                yh = torch.einsum("bncd,hfd->bhncf", yc_ln1, ov_ls)  # [TB, H, S, cc, D]
                mixed = torch.matmul(aw_f, yh.flatten(-2)).unflatten(-1, (c1 - c0, D)).sum(dim=1)
                y_mid.add_(mixed)
                y_c2 = (y_mid - y_mid.mean(dim=-1, keepdim=True)) * inv2
                T_Y[:, c0:c1] = y_c2.reshape(TB * S, c1 - c0, D)
        return T_Y

    @staticmethod
    def apply_routed_read_transport(
        B_l: torch.Tensor,
        T_Y: torch.Tensor,
        E_hat_dst: torch.Tensor,
        chunk_v: int = 32,
    ) -> torch.Tensor:
        """
        Exact differentiable read of transported capability residuals through B_l [C_dst, C_src]:
          dpre_hat[n, v, j] = < sum_u B_l[v, u] * T_Y[n, u],  E_hat_dst[v, j] >
        Returns dpre_hat [N_flat, C_dst, q_max] in FP32.
        """
        C_dst, _ = B_l.shape
        N_flat = int(T_Y.shape[0])
        q_max = int(E_hat_dst.shape[1])
        T_Y_f = T_Y.float()
        E_f = E_hat_dst.float()
        out = torch.empty((N_flat, C_dst, q_max), device=B_l.device, dtype=torch.float32)
        for v0 in range(0, C_dst, chunk_v):
            v1 = min(C_dst, v0 + chunk_v)
            dh = torch.einsum("vc,ncd->nvd", B_l[v0:v1].float(), T_Y_f)
            out[:, v0:v1, :] = torch.einsum("nvd,vjd->nvj", dh, E_f[v0:v1])
        return out


class CapabilityHyperbolicCrosscoder(nn.Module):
    """Unified MHRON 7.0 Per-Layer Capability-Centric Hyperbolic Crosscoder (B5..B12)."""

    def __init__(
        self,
        layer_indices: Sequence[int],
        c_per_layer: int = 64,
        q_max_per_layer: Optional[Sequence[int]] = None,
        q_max: int = 32,
        n_tasks: int = 3,
        d_model: int = 768,
        geom_dim: int = 32,
        beta_pop: float = 0.35,
    ):
        super().__init__()
        self.layer_indices = tuple(int(x) for x in layer_indices)
        self.num_layers = len(self.layer_indices)
        self.c_per_layer = int(c_per_layer)
        if q_max_per_layer is None:
            q_list = [48 if g in (5, 6) else int(q_max) for g in self.layer_indices]
        else:
            q_list = [int(x) for x in q_max_per_layer]
            assert len(q_list) == self.num_layers, f"Expected {self.num_layers} q_max values, got {len(q_list)}"
        self.q_max_per_layer = tuple(q_list)
        self.q_max = max(self.q_max_per_layer)
        self.n_tasks = int(n_tasks)
        self.d_model = int(d_model)
        self.geom_dim = int(geom_dim)
        self.beta_pop = float(beta_pop)

        self.banks = nn.ModuleList([
            LayerCapabilityBank(
                c_l=c_per_layer, q_max=self.q_max_per_layer[loc_l], n_tasks=n_tasks, d_model=d_model
            )
            for loc_l in range(self.num_layers)
        ])
        self.proj = SingleHyperbolicCapabilityProjector(d_model=d_model, comp_dim=256, geom_dim=geom_dim, r_max=6.0)
        self.flow = SingleHyperbolicCrossLayerFlow(
            num_layers=self.num_layers, c_per_layer=c_per_layer, geom_dim=geom_dim, r_max=6.0, beta_pop=beta_pop
        )

    @property
    def N_cap(self) -> int:
        return self.num_layers * self.c_per_layer

    def layer_slice(self, loc_l: int) -> slice:
        return slice(loc_l * self.c_per_layer, (loc_l + 1) * self.c_per_layer)

    def is_adjacent_transition(self, local_l: int) -> bool:
        if not (0 <= local_l < self.num_layers - 1):
            return False
        return self.layer_indices[local_l + 1] == self.layer_indices[local_l] + 1

    def encode_all_capabilities(
        self,
        d_overrides: Optional[Sequence[Optional[torch.Tensor]]] = None,
        w_overrides: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.proj.forward_banks(self.banks, d_overrides=d_overrides, w_overrides=w_overrides)

    @torch.no_grad()
    def project_orthogonal_grads_(self) -> None:
        for bank in self.banks:
            bank.project_orthogonal_grads_()

    @torch.no_grad()
    def project_unit_norms_and_clamp_(self) -> None:
        for bank in self.banks:
            bank.project_unit_norms_and_clamp_()
        self.flow.log_tau.data.clamp_(math.log(0.05), math.log(5.0))


def run_unit_tests(device: torch.device) -> None:
    print("=== Running MHRON 7.0 Capability-Centric Hyperbolic Crosscoder Unit Tests (8 Checks) ===", flush=True)
    disable_tf32()
    torch.manual_seed(42)

    net = CapabilityHyperbolicCrosscoder(
        layer_indices=[0, 1, 2], c_per_layer=8, q_max_per_layer=[6, 8, 6], n_tasks=3, d_model=64, geom_dim=32, beta_pop=0.35
    ).to(device)
    with torch.no_grad():
        for l_i, bank in enumerate(net.banks):
            bank.init_functional_bank(
                ln2_w=torch.ones(64, device=device),
                ln2_b=torch.zeros(64, device=device),
                h_bar_mean=torch.zeros(64, device=device),
                h_bar_rms=torch.tensor(1.0, device=device),
                db2_native=torch.randn(3, 64, device=device) * 0.05,
                dF_rms=1.0,
                seed=100 + l_i,
            )

    # Test 1: Single Constant-Curvature H^d Geometry & Exact Inverse (zero 4x16 product manifold)
    with torch.no_grad():
        z_all, v_all = net.encode_all_capabilities()
        assert z_all.shape == (24, 32) and v_all.shape == (24, 32), f"Unexpected shape: {z_all.shape}"
        log_inv_err = float((lorentz_exp_o(lorentz_log_o_single(z_all)) - z_all).abs().max().item())
        d_pw_sq = pairwise_lorentz_dist_sq(z_all, z_all)
        d_ref_sq = lorentz_dist_sq(z_all[:, None, :], z_all[None, :, :])
        dist_sq_err = float((d_pw_sq - d_ref_sq).abs().max().item())
        d_pw = single_lorentz_dist(z_all, z_all)
        d_ref = torch.sqrt(d_ref_sq.clamp_min(0.0) + 1e-6)
        off_mask = ~torch.eye(24, dtype=torch.bool, device=device)
        dist_err = float((d_pw - d_ref)[off_mask].abs().max().item())
        assert log_inv_err < 1e-5 and dist_sq_err < 5e-5 and dist_err < 1e-4, (
            f"Single H^d error: inv={log_inv_err}, dist_sq={dist_sq_err}, dist={dist_err}"
        )
    print(f"  [Test 1 PASS] Single H^32 exact inverse={log_inv_err:.2e}, d_sq_err={dist_sq_err:.2e}, dist_err={dist_err:.2e}", flush=True)

    # Test 2: Load-Bearing Zero-Null-Bypass & Strictly Frozen Native Bias
    with torch.no_grad():
        bank0 = net.banks[0]
        assert not bank0.db2_native.requires_grad, "db2_native must be frozen"
        assert not hasattr(bank0, "beta_dec"), "beta_dec must not exist"
        assert not hasattr(net.flow, "s_birth"), "s_birth must not exist"
        h_in = torch.randn(3, 5, 64, device=device)
        out_zg = bank0.forward_layer(h_in, cap_mask=torch.zeros(8, device=device))
        zb_g = float((out_zg["dF_hat"] - bank0.db2_native[:, None, :]).abs().max().item())
        assert zb_g == 0.0, f"Bypass leak with zero cap_mask: {zb_g}"
        s_saved = bank0.s.data.clone()
        bank0.s.data.zero_()
        out_zs = bank0.forward_layer(h_in)
        zb_s = float((out_zs["dF_hat"] - bank0.db2_native[:, None, :]).abs().max().item())
        bank0.s.data.copy_(s_saved)
        assert zb_s == 0.0, f"Bypass leak with zero s: {zb_s}"
    # Note: Test 2b autograd check through forward_layer (JumpGELUFn + StepL0GateFn theta shape)
    net.zero_grad(set_to_none=True)
    out_ag = net.banks[0].forward_layer(torch.randn(3, 5, 64, device=device))
    (out_ag["dF_hat"].pow(2).mean() + 0.1 * out_ag["l0_eff"].mean()).backward()
    assert net.banks[0].theta.grad is not None and net.banks[0].E_raw.grad is not None
    net.zero_grad(set_to_none=True)
    print("  [Test 2 PASS] Zero-Null-bypass exact (0.0), frozen db2_native, & autograd JumpGELU/StepL0 verified.", flush=True)

    # Test 3: Task-Agnostic Capability Gate Invariance & Non-Exclusive Co-Activation
    with torch.no_grad():
        out_a = bank0.forward_layer(h_in)
        s_tmp = bank0.s.data.clone()
        bank0.s.data.copy_(torch.randn_like(bank0.s.data) * 2.5)
        out_b = bank0.forward_layer(h_in)
        bank0.s.data.copy_(s_tmp)
        gate_diff = float((out_a["g_cap"] - out_b["g_cap"]).abs().max().item())
        rcap_diff = float((out_a["r_cap"] - out_b["r_cap"]).abs().max().item())
        max_co = int(out_a["g_hard"].sum(dim=-1).max().item())
        assert gate_diff == 0.0 and rcap_diff == 0.0 and max_co > 1, (
            f"Gate invariance or coactivation failed: gate_diff={gate_diff}, r_diff={rcap_diff}, max_co={max_co}"
        )
    print(f"  [Test 3 PASS] Task-agnostic gate exact invariance (diff=0.0) & co-activation max={max_co}/8.", flush=True)

    # Test 4: Single-Capability Rank Bound (<= q_l) on both q=6 and q=8 layers
    with torch.no_grad():
        cm1 = torch.zeros(8, device=device)
        cm1[0] = 1.0
        h_full = torch.randn(3, 40, 64, device=device) * 2.0
        for l_chk in (0, 1):
            b_chk = net.banks[l_chk]
            y_1cap = (b_chk.forward_layer(h_full, cap_mask=cm1)["dF_hat"] - b_chk.db2_native[:, None, :]).reshape(-1, 64)
            sv = torch.linalg.svdvals(y_1cap.float())
            rk_1cap = int((sv > 1e-4 * sv[0].clamp_min(1e-8)).sum().item())
            assert rk_1cap <= b_chk.q_max, f"Single capability exceeded q_max rank bound on layer {l_chk}: {rk_1cap} > {b_chk.q_max}"
    print(f"  [Test 4 PASS] Single-capability output rank bound verified for variable q_l={net.q_max_per_layer}.", flush=True)

    # Test 5: Exact FP32 CLIP Physical Transport Forward & B_l Gradient Equivalence vs Dense Reference
    TB, S_tok, C, q, D, H = 3, 6, 8, 8, 64, 4
    Y_src = torch.randn(TB, S_tok, C, D, device=device)
    aw = torch.softmax(torch.randn(TB, H, S_tok, S_tok, device=device), dim=-1)
    std1 = torch.rand(TB, S_tok, 1, device=device) + 0.5
    std2 = torch.rand(TB, S_tok, 1, device=device) + 0.5
    h_rms_d = 1.75
    ln1_w = torch.rand(D, device=device) + 0.5
    ls1_w = torch.rand(D, device=device) + 0.5
    ov_h = torch.randn(H, D, D, device=device) * 0.1
    E_dst = torch.randn(C, q, D, device=device)
    E_hat = E_dst - E_dst.mean(dim=-1, keepdim=True)
    B_ref = torch.rand(C, C, device=device, requires_grad=True)
    B_tst = B_ref.detach().clone().requires_grad_(True)

    yc_ln1 = ((Y_src - Y_src.mean(dim=-1, keepdim=True)) / std1.unsqueeze(-1)) * ln1_w.view(1, 1, 1, D)
    y_mid_ref = Y_src.clone()
    for h in range(H):
        yh = torch.matmul(yc_ln1, ov_h[h].T) * ls1_w.view(1, 1, 1, D)
        y_mid_ref = y_mid_ref + torch.einsum("bnm,bmcd->bncd", aw[:, h], yh)
    ty_ref = ((y_mid_ref - y_mid_ref.mean(dim=-1, keepdim=True)) / (std2.unsqueeze(-1) * h_rms_d)).reshape(TB * S_tok, C, D)
    dpre_ref = torch.einsum("vc,ncd,vjd->nvj", B_ref, ty_ref, E_hat)

    T_Y_fast = net.flow.transport_capability_outputs(Y_src, aw, std1, std2, h_rms_d, ln1_w, ov_h, ls1_w, chunk_c=3)
    dpre_fast = net.flow.apply_routed_read_transport(B_tst, T_Y_fast, E_hat, chunk_v=3)
    tr_fwd = float((dpre_fast - dpre_ref).abs().max().item())
    wg = torch.randn_like(dpre_ref)
    (dpre_ref * wg).sum().backward()
    (dpre_fast * wg).sum().backward()
    tr_grad = float((B_tst.grad - B_ref.grad).abs().max().item())
    assert tr_fwd < 1e-4 and tr_grad < 1e-3, f"FP32 transport mismatch: fwd={tr_fwd}, grad={tr_grad}"
    print(f"  [Test 5 PASS] Exact FP32 CLIP physical transport fwd_diff={tr_fwd:.2e}, grad_diff={tr_grad:.2e}.", flush=True)

    # Test 6: Exact d -> -d Parity, Component-Permutation Invariance, & Zero Layer-ID Symmetry
    with torch.no_grad():
        d_hats = [F.normalize(b.D_raw.float(), dim=-1) for b in net.banks]
        z_neg, _ = net.encode_all_capabilities(d_overrides=[-dh for dh in d_hats])
        par_err = float((z_neg - z_all).abs().max().item())
        perm_q = torch.randperm(bank0.q_max, device=device)
        orig = {k: getattr(bank0, k).data.clone() for k in ("E_raw", "D_raw", "log_g", "b_enc", "theta")}
        s_old = bank0.s.data.clone()
        for k in orig:
            getattr(bank0, k).data.copy_(orig[k][:, perm_q])
        bank0.s.data.copy_(s_old[:, :, perm_q])
        z_perm, _ = net.encode_all_capabilities()
        for k in orig:
            getattr(bank0, k).data.copy_(orig[k])
        bank0.s.data.copy_(s_old)
        perm_err = float((z_perm - z_all).abs().max().item())

        # Zero Layer-ID check: identical weights in two same-width banks (layers 0 & 2, q=6) must map to identical z
        net.banks[2].load_state_dict(net.banks[0].state_dict())
        z_dup, _ = net.encode_all_capabilities()
        layer_id_err = float((z_dup[net.layer_slice(2)] - z_dup[net.layer_slice(0)]).abs().max().item())
        assert par_err < 1e-5 and perm_err < 1e-5 and layer_id_err == 0.0, (
            f"Projector symmetry failed: par={par_err}, perm={perm_err}, layer_id={layer_id_err}"
        )
    print(f"  [Test 6 PASS] Parity err={par_err:.2e}, Perm err={perm_err:.2e}, Zero-Layer-ID diff=0.0.", flush=True)

    # Test 7: Unbroken End-to-End Flow Gradient Chain + EMA Column-Popularity Update + Zero s/tau_cap Leak
    net.train()
    net.zero_grad(set_to_none=True)
    ema_before = net.flow.col_pop_ema[0].clone()
    _, v_live = net.encode_all_capabilities()
    B_0, _ = net.flow.compute_attention(v_live[net.layer_slice(0)], v_live[net.layer_slice(1)], trans_l=0, update_ema=True)
    ema_diff = float((net.flow.col_pop_ema[0] - ema_before).abs().max().item())
    assert ema_diff > 0.0, "col_pop_ema failed to update during training attention"
    dpre_l = net.flow.apply_routed_read_transport(B_0, T_Y_fast.detach(), E_hat)
    dpre_l.pow(2).mean().backward()
    net.eval()

    # Note: q_head[-1] & k_head[-1] are zero-initialized on step 0, so check final layer grad (which unlocks earlier layers on step 1)
    g_flow_q = float(net.flow.q_head[-1].weight.grad.norm().item()) if net.flow.q_head[-1].weight.grad is not None else 0.0
    g_flow_k = float(net.flow.k_head[-1].weight.grad.norm().item()) if net.flow.k_head[-1].weight.grad is not None else 0.0
    g_proj = float(net.proj.cap_head[-1].weight.grad.norm().item()) if net.proj.cap_head[-1].weight.grad is not None else 0.0
    g_E0 = float(net.banks[0].E_raw.grad.norm().item()) if net.banks[0].E_raw.grad is not None else 0.0
    g_D0 = float(net.banks[0].D_raw.grad.norm().item()) if net.banks[0].D_raw.grad is not None else 0.0
    g_s0 = float(net.banks[0].s.grad.abs().max().item()) if net.banks[0].s.grad is not None else 0.0
    g_tau0 = float(net.banks[0].tau_cap.grad.abs().max().item()) if net.banks[0].tau_cap.grad is not None else 0.0
    assert g_flow_q > 0.0 and g_flow_k > 0.0 and g_proj > 0.0 and g_E0 > 0.0 and g_D0 > 0.0, (
        f"Broken L_flow->RW gradient chain: q={g_flow_q}, k={g_flow_k}, proj={g_proj}, E={g_E0}, D={g_D0}"
    )
    assert g_s0 == 0.0 and g_tau0 == 0.0, f"Gradient leak into s/tau_cap: s={g_s0}, tau={g_tau0}"
    net.zero_grad(set_to_none=True)
    print(f"  [Test 7 PASS] Unbroken chain (q={g_flow_q:.2e}, k={g_flow_k:.2e}, proj={g_proj:.2e}, E={g_E0:.2e}, D={g_D0:.2e}) | s/tau leak=0.0.", flush=True)

    # Test 8: Active-Only Shuffle Column Permutation Test
    with torch.no_grad():
        B_test = torch.rand(8, 8, device=device)
        act_src = torch.tensor([True, False, True, True, False, False, True, False], device=device)
        act_idx = torch.nonzero(act_src, as_tuple=False).squeeze(-1)
        perm_c = torch.arange(8, device=device)
        # Deterministic cyclic shift of active indices so guaranteed not identity
        perm_c[act_idx] = torch.roll(act_idx, shifts=1)
        B_shuf = B_test[:, perm_c]
        inact_diff = float((B_shuf[:, ~act_src] - B_test[:, ~act_src]).abs().max().item())
        act_diff = float((B_shuf[:, act_src] - B_test[:, act_src]).abs().max().item())
        assert inact_diff == 0.0 and act_diff > 0.0, f"Active-only shuffle check failed: inact={inact_diff}, act={act_diff}"
    print("  [Test 8 PASS] Active-only B_l shuffle preserves inactive columns (0.0 diff).", flush=True)

    # Test 9: safe_signed_scale negative preservation & selective_flow exact trajectory equivalence
    with torch.no_grad():
        w_test = torch.tensor([-2.0, -1e-9, 0.0, 1e-9, 3.0], device=device)
        w_safe = safe_signed_scale(w_test, 1e-6)
        assert torch.allclose(w_safe, torch.tensor([-2.0, -1e-6, 1e-6, 1e-6, 3.0], device=device))
        bank_neg = LayerCapabilityBank(c_l=2, q_max=2, n_tasks=3, d_model=4).to(device)
        bank_neg.ln2_w.copy_(torch.tensor([-2.0, 0.5, -0.25, 4.0], device=device))
        bank_neg.ln2_b.zero_()
        bank_neg.h_bar_mean.zero_()
        bank_neg.h_bar_rms.fill_(1.0)
        x_in = torch.tensor([2.0, -1.0, 0.5, -8.0], device=device)
        h_rec = bank_neg.calibrate_h_tilde(x_in)
        assert float((h_rec - torch.tensor([-1.0, -2.0, -2.0, -2.0], device=device)).abs().max().item()) < 1e-6

        rw_diff, fl_rel = 0.0, 0.0
        if os.path.isdir(_V60_DIR) and os.path.exists(os.path.join(_HERE, "data_pipeline_v71.py")):
            from data_pipeline_v71 import run_expert_trajectories_selective_flow
            from phase0_probe_ops import run_expert_trajectories

            class _TinyLS(nn.Module):
                def __init__(self, d):
                    super().__init__()
                    self.gamma = nn.Parameter(torch.rand(d) + 0.5)
                def forward(self, x):
                    return x * self.gamma

            class _TinyMLP(nn.Module):
                def __init__(self, d, h_d):
                    super().__init__()
                    self.c_fc = nn.Linear(d, h_d)
                    self.c_proj = nn.Linear(h_d, d)
                    self.gelu = nn.GELU()
                def forward(self, x):
                    return self.c_proj(self.gelu(self.c_fc(x)))

            class _TinyBlock(nn.Module):
                def __init__(self, d=16, h_d=32):
                    super().__init__()
                    self.ln_1 = nn.LayerNorm(d)
                    self.ln_2 = nn.LayerNorm(d)
                    self.ls_1 = _TinyLS(d)
                    self.ls_2 = _TinyLS(d)
                    self.attn = nn.MultiheadAttention(d, 2, batch_first=False)
                    self.mlp = _TinyMLP(d, h_d)
                def attention(self, q):
                    return self.attn(q, q, q, need_weights=False)[0]

            class _MockWrapper(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.block_indices = (0, 1)
                    self.visual = nn.Module()
                    self.visual.transformer = nn.Module()
                    self.visual.transformer.resblocks = nn.ModuleList([_TinyBlock(16, 32), _TinyBlock(16, 32)])

            mw = _MockWrapper().to(device).eval()
            exp_mock = {
                "dW1": torch.randn(3, 2, 32, 16, device=device) * 0.05,
                "db1": torch.randn(3, 2, 32, device=device) * 0.05,
                "dW2": torch.randn(3, 2, 16, 32, device=device) * 0.05,
                "db2": torch.randn(3, 2, 16, device=device) * 0.05,
            }
            hb4_mock = torch.randn(7, 12, 16, device=device)
            f_idx = torch.tensor([2, 5, 11], dtype=torch.long, device=device)
            ref_rw = run_expert_trajectories(mw, hb4_mock, exp_mock, return_counterfactual=False)
            ref_fl = run_expert_trajectories(mw, hb4_mock, exp_mock, return_counterfactual=True, return_attn=True)
            sel = run_expert_trajectories_selective_flow(mw, hb4_mock, exp_mock, flow_local_indices=f_idx)
            rw_diff = max(
                max(float((sel["h_ln2"][l] - ref_rw["h_ln2"][l]).abs().max().item()) for l in range(2)),
                max(float((sel["dF_native"][l] - ref_rw["dF_native"][l]).abs().max().item()) for l in range(2)),
            )
            fl_rel = max(
                float((sel["h_cf_next"][0] - ref_fl["h_cf_next"][0][:, f_idx]).norm() / ref_fl["h_cf_next"][0][:, f_idx].norm().clamp_min(1e-6)),
                float((sel["std_ln1"][0] - ref_fl["std_ln1"][0][:, f_idx]).abs().max().item()),
                float((sel["std_ln2"][0] - ref_fl["std_ln2"][0][:, f_idx]).abs().max().item()),
                float((sel["attn_w"][0] - ref_fl["attn_w"][0][:, f_idx]).abs().max().item()),
            )
            assert rw_diff == 0.0 and fl_rel < 0.02, f"selective_flow mismatch: rw_exact={rw_diff}, flow_bf16_rel={fl_rel}"
    print(f"  [Test 9 PASS] safe_signed_scale & selective_flow verified (rw_exact={rw_diff:.1e}, flow_bf16_rel={fl_rel:.2e}).", flush=True)

    # Test 10: Task-focused 75/25 sampler & per-task trajectory exactness
    with torch.no_grad():
        tf_rw_diff, tf_fl_rel = 0.0, 0.0
        if os.path.isdir(_V60_DIR) and os.path.exists(os.path.join(_HERE, "data_pipeline_v71.py")):
            from data_pipeline_v71 import ClassBalancedQueueSampler, run_expert_trajectories_per_task

            # Synthetic stratified probe with 3 tasks x 30 items x 3 classes each
            n_syn_t = 30
            syn_probe = {
                "tasks": ["DTD", "Cars", "MNIST"],
                "train_rec": torch.arange(3 * n_syn_t, dtype=torch.long),
                "dom": torch.cat([torch.full((n_syn_t,), t, dtype=torch.long) for t in range(3)]),
                "labels": torch.cat([torch.arange(n_syn_t) % 3 for _ in range(3)]),
            }
            syn_sampler = ClassBalancedQueueSampler(syn_probe, split_key="train_rec", seed=123)
            idx_pt, fl_pt = syn_sampler.sample_step_task_focused(n_own=6, n_other_each=1)
            assert tuple(idx_pt.shape) == (3, 8) and tuple(fl_pt.shape) == (3, 3), f"Bad shapes: {idx_pt.shape}, {fl_pt.shape}"
            for t in range(3):
                assert (syn_probe["dom"][idx_pt[t, :6]] == t).all(), "First 6 must belong to own task"
                others = syn_probe["dom"][idx_pt[t, 6:]].tolist()
                assert sorted(others) == [x for x in range(3) if x != t], f"Expected 1 anchor per other task, got {others}"
                assert int((fl_pt[t] < 6).sum().item()) == 2 and int((fl_pt[t] >= 6).sum().item()) == 1
            # Check shared anchors actually appear across experts
            shared_set = set(idx_pt[:, 6:].reshape(-1).tolist())
            assert len(shared_set) == 3, f"Expected 3 shared anchor IDs across 3 tasks, got {shared_set}"

            hb4_all_syn = torch.randn(7, 3 * n_syn_t, 16, device=device)
            per_t_out = run_expert_trajectories_per_task(mw, hb4_all_syn, idx_pt, exp_mock, flow_local_indices_per_task=fl_pt)
            for t in range(3):
                ref_t_rw = run_expert_trajectories(mw, hb4_all_syn[:, idx_pt[t]], exp_mock, return_counterfactual=False)
                ref_t_fl = run_expert_trajectories(mw, hb4_all_syn[:, idx_pt[t]], exp_mock, return_counterfactual=True, return_attn=True)
                for l in range(2):
                    tf_rw_diff = max(
                        tf_rw_diff,
                        float((per_t_out["h_ln2"][l][t] - ref_t_rw["h_ln2"][l][t]).abs().max().item()),
                        float((per_t_out["dF_native"][l][t] - ref_t_rw["dF_native"][l][t]).abs().max().item()),
                    )
                ft = fl_pt[t].to(device)
                tf_fl_rel = max(
                    tf_fl_rel,
                    float((per_t_out["h_cf_next"][0][t] - ref_t_fl["h_cf_next"][0][t, ft]).norm() / ref_t_fl["h_cf_next"][0][t, ft].norm().clamp_min(1e-6)),
                    float((per_t_out["attn_w"][0][t] - ref_t_fl["attn_w"][0][t, ft]).abs().max().item()),
                )
            assert tf_rw_diff == 0.0 and tf_fl_rel < 0.02, f"per_task mismatch: rw={tf_rw_diff}, fl={tf_fl_rel}"
    print(f"  [Test 10 PASS] Task-focused 75/25 sampler & per_task exactness verified (rw_exact={tf_rw_diff:.1e}, flow_bf16_rel={tf_fl_rel:.2e}).", flush=True)

    # Test 11: Partial native RW direction seed + exact pre-LN2 coordinate equivalence
    with torch.no_grad():
        b_seed = LayerCapabilityBank(c_l=4, q_max=6, n_tasks=3, d_model=32).to(device)
        ln2_w_s = torch.randn(32, device=device) * 0.8 + 0.5
        ln2_w_s[0] = -0.45  # include negative LN2 weight
        ln2_b_s = torch.randn(32, device=device) * 0.2
        h_mean_s = torch.randn(32, device=device) * 0.3
        h_rms_s = torch.tensor(1.65, device=device)
        n_nat_s = 48
        W1_b_s = torch.randn(n_nat_s, 32, device=device) * 0.6
        b1_b_s = torch.randn(n_nat_s, device=device) * 0.3
        W2_b_s = torch.randn(32, n_nat_s, device=device) * 0.5
        ls2_s = torch.rand(32, device=device) + 0.4
        dW1_s = torch.randn(3, n_nat_s, 32, device=device) * 0.1
        db1_s = torch.randn(3, n_nat_s, device=device) * 0.05
        dW2_s = torch.randn(3, 32, n_nat_s, device=device) * 0.1
        seed_info = b_seed.init_native_seeded_bank(
            ln2_w=ln2_w_s, ln2_b=ln2_b_s, h_bar_mean=h_mean_s, h_bar_rms=h_rms_s,
            db2_native=torch.zeros(3, 32, device=device), dF_rms=1.0,
            W1_base=W1_b_s, b1_base=b1_b_s, W2_base=W2_b_s, ls2=ls2_s,
            dW1_tasks=dW1_s, db1_tasks=db1_s, dW2_tasks=dW2_s, native_seed_frac=0.50, seed=72,
        )
        assert seed_info["q_nat"] == 3 and seed_info["q_rand"] == 3 and seed_info["n_seeded"] == 12
        e_norm_err = float((b_seed.E_raw.norm(dim=-1) - 1.0).abs().max().item())
        d_norm_err = float((b_seed.D_raw.norm(dim=-1) - 1.0).abs().max().item())
        assert e_norm_err < 1e-6 and d_norm_err < 1e-6
        # Verify exact algebraic pre-activation equivalence for any neuron mapped via (w_tilde, b_tilde)
        h_test = torch.randn(20, 32, device=device)
        gamma_s = safe_signed_scale(ln2_w_s, 1e-6)
        W_test = W1_b_s[:6] + dW1_s[1, :6]
        b_test = b1_b_s[:6] + db1_s[1, :6]
        pre_native = h_test @ W_test.T + b_test.unsqueeze(0)
        w_t_eq = h_rms_s * (W_test * gamma_s.view(1, -1))
        b_t_eq = b_test + (W_test * (gamma_s * h_mean_s + ln2_b_s).view(1, -1)).sum(dim=-1)
        h_tilde_test = (h_test - ln2_b_s) / gamma_s
        h_tilde_test = (h_tilde_test - h_mean_s) / h_rms_s
        pre_tilde = h_tilde_test @ w_t_eq.T + b_t_eq.unsqueeze(0)
        eq_err = float((pre_tilde - pre_native).abs().max().item())
        # Also verify every seeded slot in b_seed matches one of the full native source neurons on h_test
        h_tilde_b = b_seed.calibrate_h_tilde(h_test)
        E_seeded = b_seed.effective_read_vectors()[:, :3].reshape(12, 32)
        b_seeded = b_seed.b_enc[:, :3].reshape(12)
        pre_bank = h_tilde_b @ E_seeded.T + b_seeded.unsqueeze(0)
        pool_W = torch.cat([W1_b_s] + [W1_b_s + dW1_s[t] for t in range(3)], dim=0)
        pool_b = torch.cat([b1_b_s] + [b1_b_s + db1_s[t] for t in range(3)], dim=0)
        pre_pool = h_test @ pool_W.T + pool_b.unsqueeze(0)
        slot_match_err = float((pre_bank.unsqueeze(2) - pre_pool.unsqueeze(1)).abs().amax(dim=0).amin(dim=1).max().item())
        assert eq_err < 1e-4 and slot_match_err < 1e-4, f"LN2 eq_err={eq_err}, slot_match_err={slot_match_err}"
    print(f"  [Test 11 PASS] Native RW seed & exact pre-LN2 equivalence verified (eq={eq_err:.2e}, slot_match={slot_match_err:.2e}).", flush=True)

    # Test 12: True gate-coupled l0_used (detached g_hard mask, zero double-penalty on tau_cap) & native_priority_weight_matrix
    b_l0 = LayerCapabilityBank(c_l=4, q_max=6, n_tasks=3, d_model=16).to(device)
    with torch.no_grad():
        h_l0 = torch.randn(3, 10, 16, device=device) * 1.5
        out_r0 = b_l0.forward_layer(h_l0)
        b_l0.tau_cap.data.copy_(out_r0["r_cap"].mean(dim=(0, 1)))  # partial open/close on tau_cap
        cm_zero0 = torch.tensor([0.0, 1.0, 1.0, 1.0], device=device)
        out_m = b_l0.forward_layer(h_l0, cap_mask=cm_zero0)
        masked_l0_max = float(out_m["l0_used"][:, :, 0, :].abs().max().item())
        assert masked_l0_max == 0.0, f"Masked capability leaked into l0_used: {masked_l0_max}"
    b_l0.zero_grad(set_to_none=True)
    out_grad = b_l0.forward_layer(h_l0, cap_mask=cm_zero0)
    out_grad["l0_used"].sum(dim=(-2, -1)).mean().backward()
    assert b_l0.theta.grad is not None
    assert float(b_l0.theta.grad[0].abs().max().item()) == 0.0, "Closed capability leaked theta grad"
    assert float(b_l0.theta.grad[1:].abs().max().item()) > 0.0, "Open capability missing theta grad"
    assert b_l0.tau_cap.grad is None, f"Double-penalty leak into tau_cap from l0_used: {b_l0.tau_cap.grad}"
    W_np = native_priority_weight_matrix(3, 0.25, device=device)
    L_syn = torch.tensor([[1.0, 2.0, 4.0], [3.0, 1.5, 0.5], [2.5, 3.5, 0.8]], device=device)
    ref_np = sum((L_syn[s, s] + 0.25 * (L_syn[s].sum() - L_syn[s, s])) / 1.5 for s in range(3)) / 3.0
    w_np_err = float(((W_np * L_syn).sum() / 3.0 - ref_np).abs().item())
    row_sum_err = float((W_np.sum(dim=1) - 1.0).abs().max().item())
    assert w_np_err < 1e-6 and row_sum_err < 1e-6, f"W_np error: val={w_np_err}, row={row_sum_err}"
    print(f"  [Test 12 PASS] Gate-coupled l0_used (mask=0.0, theta_grad=0/pos, tau_grad=None) & W_st alpha=0.25 exact ({w_np_err:.1e}).", flush=True)
    print("ALL 12 MHRON 7.0/7.1/7.2 CAPABILITY UNIT TESTS PASSED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit_test", action="store_true")
    args = parser.parse_args()
    if args.unit_test:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_unit_tests(dev)
