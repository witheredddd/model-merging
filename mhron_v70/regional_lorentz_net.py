"""
MHRON 7.0 Core Network: Reconstruction-Grounded Hyperbolic Regional RW Network (3-level architecture).

Imports frozen geometry & Level-1 RW primitives from `mhron_v60` cleanly in read-only mode:
  - Level 1: LayerSharedRWDict (native-aligned JumpGELU, unit (e, d), signed c_{t,l,j})
             + MultiHeadLorentzProjector (4 heads x 16D = 64D Lorentz, even parity, layer-invariant z)
  - Level 2: HyperbolicRegionBank (open-set learnable hyperbolic centers mu_c + null slot,
             Entmax-1.5 soft attribution A_{l,j,c}, input-driven sparse region gates g_{t,l,c})
  - Level 3: RegionalCrossLayerFlow (C x C region-to-region hyperbolic attention B_l with birth slot,
             exact O(N*C) factored linear CLIP Attention + LN2 physical transport)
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

from mhron60_common import lorentz_exp_o, lorentz_radius  # noqa: E402


def lorentz_log_o(p_s: torch.Tensor) -> torch.Tensor:
    """Exact inverse of mhron60_common.lorentz_exp_o (spatial chart p_s = sinh(||v||)/||v|| * v): [..., D] -> [..., D]."""
    ps_f = p_s.float()
    norm_ps = torch.sqrt((ps_f * ps_f).sum(dim=-1, keepdim=True))
    r = torch.asinh(norm_ps)
    return torch.where(norm_ps > 1e-6, (r / norm_ps.clamp_min(1e-6)) * ps_f, ps_f)
from rw_set_lorentz import (  # noqa: E402
    Entmax15Fn,
    LayerSharedRWDict,
    MultiHeadLorentzProjector,
    StructuredLinearTransportFn,
    batched_multihead_lorentz_dist,
    pairwise_multihead_lorentz_dist_sq,
    pairwise_multihead_squared_lorentzian,
    smooth_tangent_cap,
)


class FactoredRegionalTransportFn(torch.autograd.Function):
    """
    Exact factored CLIP Attention + Residual + LN2 linear transport for regional attention:
        A_tilde = M_eff @ A_src.T,  where M_eff = A_dst @ B_l in R^{K_dst x C_src}
    Avoids storing any [K_dst, K_src] tensor in the autograd graph while remaining bit-level
    equivalent to StructuredLinearTransportFn(A_dst @ B_l @ A_src.T, ...).
    Returns exact gradients (grad_M_eff, grad_A_src) and None for detached payload bases.
    """

    @staticmethod
    def forward(
        ctx,
        M_eff: torch.Tensor,
        A_src: torch.Tensor,
        s_src: torch.Tensor,
        s_ln1_3d: torch.Tensor,
        attn_w: torch.Tensor,
        std_ln2_inv: torch.Tensor,
        e_hat_dst: torch.Tensor,
        d_src: torch.Tensor,
        d_attn_h: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            A_f = torch.matmul(M_eff.float(), A_src.float().T)
            s_bf = s_src.to(torch.bfloat16)
            s_ln1_bf = s_ln1_3d.to(torch.bfloat16)
            aw_bf = attn_w.to(torch.bfloat16)
            inv2_f = std_ln2_inv.float()
            e_bf = e_hat_dst.to(torch.bfloat16)
            d_bf = d_src.to(torch.bfloat16)
            da_bf = d_attn_h.to(torch.bfloat16)

            N_flat, K_src = s_bf.shape
            n_heads = aw_bf.shape[1]

            G0 = torch.matmul(e_bf, d_bf.T).float()
            Y = torch.matmul(s_bf, (A_f * G0).to(torch.bfloat16).T).float()
            del G0

            for h in range(n_heads):
                S_h = torch.bmm(aw_bf[:, h], s_ln1_bf).reshape(N_flat, K_src)
                G_h = torch.matmul(e_bf, da_bf[h].T).float()
                Y.add_(torch.matmul(S_h, (A_f * G_h).to(torch.bfloat16).T).float())
                del S_h, G_h

            Y = Y * inv2_f
            del A_f

        ctx.save_for_backward(
            M_eff, A_src, s_src, s_ln1_3d, attn_w, std_ln2_inv, e_hat_dst, d_src, d_attn_h
        )
        ctx.n_heads = n_heads
        return Y

    @staticmethod
    def backward(ctx, grad_Y: torch.Tensor):
        (
            M_eff,
            A_src,
            s_src,
            s_ln1_3d,
            attn_w,
            std_ln2_inv,
            e_hat_dst,
            d_src,
            d_attn_h,
        ) = ctx.saved_tensors

        with torch.no_grad():
            gY_bf = (grad_Y.float() * std_ln2_inv.float()).to(torch.bfloat16)
            s_bf = s_src.to(torch.bfloat16)
            s_ln1_bf = s_ln1_3d.to(torch.bfloat16)
            aw_bf = attn_w.to(torch.bfloat16)
            e_bf = e_hat_dst.to(torch.bfloat16)
            d_bf = d_src.to(torch.bfloat16)
            da_bf = d_attn_h.to(torch.bfloat16)
            N_flat, K_src = s_bf.shape

            G0 = torch.matmul(e_bf, d_bf.T).float()
            grad_A = torch.matmul(gY_bf.T, s_bf).float() * G0
            del G0

            for h in range(ctx.n_heads):
                S_h = torch.bmm(aw_bf[:, h], s_ln1_bf).reshape(N_flat, K_src)
                G_h = torch.matmul(e_bf, da_bf[h].T).float()
                grad_A.add_(torch.matmul(gY_bf.T, S_h).float() * G_h)
                del S_h, G_h

            grad_M_eff = torch.matmul(grad_A, A_src.float())
            grad_A_src = torch.matmul(grad_A.T, M_eff.float())
            del grad_A

        return grad_M_eff, grad_A_src, None, None, None, None, None, None, None


class HyperbolicRegionBank(nn.Module):
    """
    Open-set Hyperbolic Local Capability Regions in (L_1^{head_dim})^{n_heads}:
      - Capacity pool C_pool (upper bound, NOT a fixed prior; unused slots empty naturally)
      - Learnable region centers mu_c, per-layer routing scale tau_reg & null threshold s_null_reg
      - Input-driven STE sparse region call gates g_{t,l,c}(h)
    """

    def __init__(
        self,
        C_pool: int = 256,
        n_heads: int = 4,
        head_dim: int = 16,
        max_layers: int = 8,
        r_max: float = 5.0,
        beta_g: float = 20.0,
        rho_min: float = 0.25,
        rho_max: float = 0.96,
    ):
        super().__init__()
        self.C_pool = int(C_pool)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.max_layers = int(max_layers)
        self.r_max = float(r_max)
        self.beta_g = float(beta_g)
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)

        self.mu_tan = nn.Parameter(
            torch.randn(self.C_pool, self.n_heads, self.head_dim, dtype=torch.float32) * 0.25
        )
        self.log_tau_reg = nn.Parameter(torch.tensor(math.log(0.08), dtype=torch.float32))
        self.rho_raw = nn.Parameter(torch.zeros(self.C_pool, dtype=torch.float32))
        self.theta_reg = nn.Parameter(torch.zeros(self.C_pool, dtype=torch.float32))

        self.register_buffer("r_floor", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("rho_init_buf", torch.tensor(0.78, dtype=torch.float32))
        self.register_buffer("rho_min_buf", torch.tensor(float(rho_min), dtype=torch.float32))
        self.register_buffer("rho_max_buf", torch.tensor(float(rho_max), dtype=torch.float32))

    @staticmethod
    def _apply_radial_floor(v: torch.Tensor, r_floor: float) -> torch.Tensor:
        if r_floor <= 0.0:
            return v
        v_sq = (v * v).sum(dim=-1, keepdim=True)
        small = v_sq < 1e-12
        vn = torch.sqrt(torch.where(small, torch.ones_like(v_sq), v_sq))
        u0 = torch.zeros_like(v)
        u0[..., 0] = 1.0
        u_safe = torch.where(small, u0, v / vn)
        return u_safe * torch.maximum(vn, torch.full_like(vn, r_floor))

    def get_centers(self) -> torch.Tensor:
        v = smooth_tangent_cap(self.mu_tan.float(), r_max=self.r_max)
        v = self._apply_radial_floor(v, float(self.r_floor.item()))
        return lorentz_exp_o(v)  # [C_pool, H, head_dim]

    @torch.no_grad()
    def project_centers_(self) -> None:
        v = smooth_tangent_cap(self.mu_tan.data.float(), r_max=self.r_max)
        v = self._apply_radial_floor(v, float(self.r_floor.item()))
        self.mu_tan.data.copy_(v)

    @torch.no_grad()
    def ema_track_centers_(
        self,
        z_layers: Sequence[torch.Tensor],
        ema_alpha: float = 0.10,
        n_per_layer: int = 512,
        allow_birth: bool = True,
        null_birth_thresh: float = 0.25,
        max_birth_per_step: int = 32,
    ) -> None:
        """
        1) Active routed regions (A_sub.sum(0) > 0.5) smoothly track their members' polar tangent centroid.
        2) Open-set birth (only when allow_birth=True and A_null > null_birth_thresh):
           empty slots (A_sub.sum(0) < 1e-2) birth onto farthest-point uncovered features (Anull_sub > 0.5).
        3) When A_null <= null_birth_thresh, unused slots remain empty (true open-set).
        """
        device = self.mu_tan.device
        z_parts = []
        for zl in z_layers:
            K_l = int(zl.shape[0])
            if K_l > n_per_layer:
                idx = torch.randperm(K_l, device=device)[:n_per_layer]
                z_parts.append(zl[idx].detach().float())
            else:
                z_parts.append(zl.detach().float())
        z_sub = torch.cat(z_parts, dim=0)
        v_sub = smooth_tangent_cap(lorentz_log_o(z_sub), r_max=self.r_max)

        z_head_med = float(torch.quantile(v_sub.norm(dim=-1), 0.50).item())
        rf_tgt = max(0.35, min(2.5, 0.65 * z_head_med))
        self.r_floor.mul_(1.0 - ema_alpha).add_(rf_tgt * ema_alpha)

        mu_now = self.get_centers()
        A_sub, Anull_sub = self.route_features(z_sub, 0, mu=mu_now)
        denom = A_sub.sum(dim=0)

        # (1) Active-only polar tangent EMA (zero W_nn collapse distortion)
        upd_mask = denom > 0.5
        if upd_mask.any():
            v_norms = v_sub.norm(dim=-1, keepdim=True)
            num_dir = torch.einsum("nc,nhd->chd", A_sub, v_sub)[upd_mask]
            num_r = torch.einsum("nc,nhd->chd", A_sub, v_norms)[upd_mask]
            mean_r = num_r / denom[upd_mask].view(-1, 1, 1)
            target_tan = mean_r * F.normalize(num_dir, dim=-1, eps=1e-8)
            self.mu_tan.data[upd_mask].mul_(1.0 - ema_alpha).add_(target_tan, alpha=ema_alpha)

        # (2) Open-set birth into empty slots ONLY if null fraction exceeds threshold
        if allow_birth and float(Anull_sub.mean().item()) > null_birth_thresh:
            empty_idx = torch.nonzero(denom < 1e-2, as_tuple=False).squeeze(-1)
            uncov_idx = torch.nonzero(Anull_sub > 0.5, as_tuple=False).squeeze(-1)
            n_birth = min(int(empty_idx.numel()), int(uncov_idx.numel()), int(max_birth_per_step))
            if n_birth > 0:
                z_unc = z_sub[uncov_idx]
                v_unc = v_sub[uncov_idx]
                sel = [int(torch.argmax(Anull_sub[uncov_idx]).item())]
                min_d = pairwise_multihead_squared_lorentzian(z_unc, z_unc[sel[0] : sel[0] + 1]).squeeze(-1)
                for _ in range(1, n_birth):
                    nxt = int(torch.argmax(min_d).item())
                    sel.append(nxt)
                    d_n = pairwise_multihead_squared_lorentzian(z_unc, z_unc[nxt : nxt + 1]).squeeze(-1)
                    min_d = torch.minimum(min_d, d_n)
                chosen_slots = empty_idx[:n_birth]
                self.mu_tan.data[chosen_slots].copy_(v_unc[torch.tensor(sel, dtype=torch.long, device=device)])
                rho_ref = float(self.rho_raw.data[upd_mask].median().item()) if upd_mask.any() else float(self.rho_raw.data.median().item())
                self.rho_raw.data[chosen_slots].fill_(rho_ref)
        self.project_centers_()

    def get_radii(self) -> torch.Tensor:
        rmin, rmax = self.rho_min_buf.float(), self.rho_max_buf.float()
        return rmin + (rmax - rmin) * torch.sigmoid(self.rho_raw.float().clamp(-4.0, 4.0))

    def get_tau(self, glob_l: int = 0) -> torch.Tensor:
        return torch.exp(self.log_tau_reg.float().clamp(math.log(0.03), math.log(0.30)))

    def route_features(
        self,
        z_l: torch.Tensor,
        glob_l: int,
        kappa_G: float = 1.0,
        mu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Scale-invariant local hyperbolic ball open-set partition of unity:
          d_rn = d_H / sg(median_{c'}(d_H))
          logits_reg = (rho^2 - d_rn^2) / tau_reg  vs  logits_null = 0.0
          A_l: [K, C_pool] >= 0,  A_null_l: [K] >= 0,  sum_c A_l[:, c] + A_null_l == 1.
        """
        with torch.amp.autocast(device_type=z_l.device.type, enabled=False):
            mu_use = self.get_centers() if mu is None else mu.float()
            d_H = torch.sqrt(pairwise_multihead_lorentz_dist_sq(z_l.float(), mu_use).clamp_min(0.0) + 1e-6)
            d_scale = d_H.median(dim=-1, keepdim=True).values.detach().clamp_min(1e-4)
            d_rn = d_H / d_scale
            rho = self.get_radii().unsqueeze(0)
            tau = self.get_tau(glob_l)
            logits_reg = (rho * rho - d_rn * d_rn) / tau
            logits_null = torch.zeros((z_l.shape[0], 1), device=z_l.device, dtype=torch.float32)
            pi = Entmax15Fn.apply(torch.cat([logits_reg, logits_null], dim=-1))
            return pi[:, :-1], pi[:, -1]

    def compute_region_gates(
        self,
        s_abs: torch.Tensor,
        A_l: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Scale-invariant input-driven sparse region gates g_{t,l,c}(h) via STE:
          mass_c = sum_k A_{l,k,c}.detach().clamp_min(1.0)
          r_reg = (|s| @ A_l) / mass_c  ([..., C_pool])
          g_reg = (r_reg > theta_reg).float() - sigmoid(beta_g*(r_reg - theta_reg)).detach() + sigmoid(...)
        """
        mass_c = A_l.float().sum(dim=0).detach().clamp_min(1.0)
        r_reg = torch.matmul(s_abs.float(), A_l.float()) / mass_c
        th = self.theta_reg.float().clamp(0.0, 0.50)
        g_soft = torch.sigmoid(self.beta_g * (r_reg - th))
        g_hard = (r_reg > th).float()
        g_reg = (g_hard - g_soft).detach() + g_soft
        return g_reg, g_hard, r_reg

    @torch.no_grad()
    def seed_regions_from_z_(
        self,
        z_layers: Sequence[torch.Tensor],
        layer_indices: Sequence[int],
        kappa_G: float = 1.0,
        seed: int = 42,
        target_null: float = 0.08,
        target_deg: float = 3.0,
    ) -> Dict[str, float]:
        """
        Initialize mu_tan via deterministic multi-head hyperbolic farthest-point seeding across
        all active layers, enforce anti-origin-swallow r_floor, set tight local radii rho,
        and bisection-calibrate the unified log_tau_reg across all layers.
        """
        device = self.mu_tan.device
        gen = torch.Generator(device="cpu").manual_seed(seed + 707)

        pool_parts = []
        per_l = max(128, 4096 // max(1, len(z_layers)))
        for zl in z_layers:
            perm = torch.randperm(int(zl.shape[0]), generator=gen)[:per_l].to(device)
            pool_parts.append(zl[perm].detach().float())
        z_pool = torch.cat(pool_parts, dim=0)
        N_p = int(z_pool.shape[0])

        sel_idx = [int(torch.randint(0, N_p, (1,), generator=gen).item())]
        min_d = pairwise_multihead_squared_lorentzian(z_pool, z_pool[sel_idx[-1] : sel_idx[-1] + 1]).squeeze(-1)
        for _ in range(1, self.C_pool):
            nxt = int(torch.argmax(min_d).item())
            sel_idx.append(nxt)
            d_new = pairwise_multihead_squared_lorentzian(z_pool, z_pool[nxt : nxt + 1]).squeeze(-1)
            min_d = torch.minimum(min_d, d_new)

        z_seeds = z_pool[torch.tensor(sel_idx, dtype=torch.long, device=device)]
        tan_seeds = smooth_tangent_cap(lorentz_log_o(z_seeds), r_max=self.r_max)
        seed_head_norms = tan_seeds.norm(dim=-1)
        r_floor_val = float(torch.quantile(seed_head_norms, 0.50).mul(0.75).clamp(0.35, 2.0).item())
        self.r_floor.fill_(r_floor_val)
        self.mu_tan.data.copy_(tan_seeds)
        self.project_centers_()
        mu_now = self.get_centers()

        # Calibrate scale-invariant initial local ball radius rho from q90 nearest-center normalized distance
        min_ds = []
        margins_prep = []
        for zl in z_layers:
            n_sub = min(1024, int(zl.shape[0]))
            d_H = torch.sqrt(pairwise_multihead_lorentz_dist_sq(zl[:n_sub].float(), mu_now).clamp_min(0.0) + 1e-6)
            d_rn = d_H / d_H.median(dim=-1, keepdim=True).values.clamp_min(1e-4)
            min_ds.append(d_rn.min(dim=-1).values)
            margins_prep.append(d_rn)
        all_min_d = torch.cat(min_ds, dim=0)
        rho_init = float(torch.quantile(all_min_d, 0.90).clamp(0.45, 0.91).item())
        rmin_val, rmax_val = 0.25, 0.96
        self.rho_init_buf.fill_(rho_init)
        self.rho_min_buf.fill_(rmin_val)
        self.rho_max_buf.fill_(rmax_val)
        p_sig = (rho_init - rmin_val) / max(rmax_val - rmin_val, 1e-6)
        p_sig = min(max(p_sig, 0.02), 0.98)
        self.rho_raw.data.fill_(math.log(p_sig / (1.0 - p_sig)))
        rho_now = self.get_radii().unsqueeze(0)

        margin = torch.cat([rho_now * rho_now - d_rn * d_rn for d_rn in margins_prep], dim=0)
        zeros_null = torch.zeros((int(margin.shape[0]), 1), device=device, dtype=torch.float32)

        lo_t, hi_t = math.log(0.03), math.log(0.30)
        best_lt = math.log(0.08)
        for _ in range(16):
            mid_t = 0.5 * (lo_t + hi_t)
            tau_m = math.exp(mid_t)
            pi_m = Entmax15Fn.apply(torch.cat([margin / tau_m, zeros_null], dim=-1))
            deg_m = float((pi_m[:, :-1] > 1e-4).sum(dim=-1).float().mean().item())
            null_m = float(pi_m[:, -1].mean().item())
            best_lt = mid_t
            if deg_m > target_deg or (null_m < target_null * 0.5 and deg_m > 1.5):
                hi_t = mid_t
            else:
                lo_t = mid_t
        tau_f = math.exp(best_lt)
        pi_f = Entmax15Fn.apply(torch.cat([margin / tau_f, zeros_null], dim=-1))
        self.log_tau_reg.data.fill_(float(best_lt))

        return {
            "init_rho": round(rho_init, 4),
            "rho_max_cap": round(rmax_val, 4),
            "r_floor": round(r_floor_val, 4),
            "init_tau": round(tau_f, 4),
            "init_null_mean": round(float(pi_f[:, -1].mean().item()), 4),
            "init_reg_deg_mean": round(float((pi_f[:, :-1] > 1e-4).sum(dim=-1).float().mean().item()), 2),
        }


class RegionalCrossLayerFlow(nn.Module):
    """
    Region-to-Region Cross-Layer Hyperbolic Attention B_l in R^{C_pool x C_pool}:
      - Layer-conditioned zero-initialized residual Q/K tangent shifts on region centers mu
      - Multi-head squared-Lorentzian distance + Entmax-1.5 + per-region birth null slot s_birth
      - Softplus outgoing/incoming gain eta_raw
    """

    def __init__(
        self,
        num_layers: int,
        C_pool: int = 256,
        n_heads: int = 4,
        head_dim: int = 16,
        max_layers: int = 8,
        r_max: float = 5.0,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.C_pool = int(C_pool)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.r_max = float(r_max)

        self.layer_emb = nn.Embedding(max_layers, 32)
        d_tan = n_heads * head_dim
        self.q_head = nn.Sequential(nn.Linear(d_tan + 32, 128), nn.SiLU(), nn.Linear(128, d_tan))
        self.k_head = nn.Sequential(nn.Linear(d_tan + 32, 128), nn.SiLU(), nn.Linear(128, d_tan))
        with torch.no_grad():
            self.q_head[-1].weight.zero_()
            self.q_head[-1].bias.zero_()
            self.k_head[-1].weight.zero_()
            self.k_head[-1].bias.zero_()

        n_trans = max(1, num_layers - 1)
        self.log_tau = nn.Parameter(torch.zeros(n_trans, dtype=torch.float32))
        self.head_logits = nn.Parameter(torch.zeros(n_trans, n_heads, dtype=torch.float32))
        self.s_birth = nn.Parameter(torch.full((n_trans, C_pool), -0.5, dtype=torch.float32))
        self.eta_raw = nn.Parameter(torch.full((n_trans, C_pool), math.log(math.e - 1.0), dtype=torch.float32))

    def encode_region_qk(self, mu_tan: torch.Tensor, glob_l: int, is_query: bool) -> torch.Tensor:
        with torch.amp.autocast(device_type=mu_tan.device.type, enabled=False):
            v0 = smooth_tangent_cap(mu_tan.float(), r_max=self.r_max)
            v_flat = v0.reshape(self.C_pool, self.n_heads * self.head_dim)
            le = self.layer_emb(torch.tensor(glob_l, dtype=torch.long, device=mu_tan.device)).unsqueeze(0).expand(self.C_pool, -1)
            net_h = self.q_head if is_query else self.k_head
            dv = net_h(torch.cat([v_flat, le], dim=-1)).view(self.C_pool, self.n_heads, self.head_dim)
            return lorentz_exp_o(smooth_tangent_cap(v0 + dv, r_max=self.r_max))

    def get_tau(self, trans_l: int) -> torch.Tensor:
        return torch.exp(self.log_tau[trans_l].float().clamp(math.log(0.05), math.log(5.0)))

    def compute_attention(
        self,
        mu_tan: torch.Tensor,
        trans_l: int,
        glob_src: int,
        glob_dst: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute region attention B_l [C_dst, C_src], pi_birth [C_dst], pi_reg [C_dst, C_src]."""
        with torch.amp.autocast(device_type=mu_tan.device.type, enabled=False):
            k_src = self.encode_region_qk(mu_tan, glob_src, is_query=False)
            q_dst = self.encode_region_qk(mu_tan, glob_dst, is_query=True)
            hw = torch.softmax(self.head_logits[trans_l].float(), dim=-1)
            d_sq = pairwise_multihead_squared_lorentzian(q_dst, k_src, head_weights=hw)
            d_rel = d_sq - d_sq.min(dim=-1, keepdim=True).values
            tau = self.get_tau(trans_l)
            sb = self.s_birth[trans_l].float().clamp(-6.0, 4.0).unsqueeze(-1)
            pi = Entmax15Fn.apply(torch.cat([-d_rel / tau, sb], dim=-1))
            pi_reg = pi[:, :-1]
            pi_birth = pi[:, -1]
            eta = F.softplus(self.eta_raw[trans_l].float()).clamp(max=2.0)
            B_l = pi_reg * eta.unsqueeze(-1)
            return B_l, pi_birth, pi_reg

    @torch.no_grad()
    def calibrate_tau_and_birth_(
        self,
        mu_tan: torch.Tensor,
        layer_indices: Sequence[int],
        target_in_deg: float = 4.0,
        target_birth: float = 0.05,
    ) -> List[Dict[str, float]]:
        out = []
        for l in range(len(layer_indices) - 1):
            if layer_indices[l + 1] != layer_indices[l] + 1:
                continue
            k_src = self.encode_region_qk(mu_tan, layer_indices[l], is_query=False)
            q_dst = self.encode_region_qk(mu_tan, layer_indices[l + 1], is_query=True)
            hw = torch.softmax(self.head_logits[l].float(), dim=-1)
            d_sq = pairwise_multihead_squared_lorentzian(q_dst, k_src, head_weights=hw)
            d_rel = d_sq - d_sq.min(dim=-1, keepdim=True).values

            lo_t, hi_t = math.log(0.05), math.log(5.0)
            best_lt = 0.0
            for _ in range(14):
                mid_t = 0.5 * (lo_t + hi_t)
                pi_m = Entmax15Fn.apply(torch.cat([-d_rel / math.exp(mid_t), torch.full((self.C_pool, 1), -4.0, device=d_rel.device)], dim=-1))
                deg_m = float((pi_m[:, :-1] > 1e-4).sum(dim=-1).float().mean().item())
                best_lt = mid_t
                if deg_m > target_in_deg:
                    hi_t = mid_t
                else:
                    lo_t = mid_t
            tau_f = math.exp(best_lt)

            lo_s, hi_s = -6.0, 2.0
            best_sb = -0.5
            for _ in range(14):
                mid_s = 0.5 * (lo_s + hi_s)
                pi_s = Entmax15Fn.apply(torch.cat([-d_rel / tau_f, torch.full((self.C_pool, 1), mid_s, device=d_rel.device)], dim=-1))
                b_m = float(pi_s[:, -1].mean().item())
                best_sb = mid_s
                if b_m > target_birth:
                    hi_s = mid_s
                else:
                    lo_s = mid_s

            self.log_tau.data[l] = float(best_lt)
            self.s_birth.data[l].fill_(float(best_sb))
            pi_f = Entmax15Fn.apply(torch.cat([-d_rel / tau_f, torch.full((self.C_pool, 1), best_sb, device=d_rel.device)], dim=-1))
            out.append({
                "trans": l,
                "tau": round(tau_f, 4),
                "s_birth": round(best_sb, 4),
                "init_reg_in_deg": round(float((pi_f[:, :-1] > 1e-4).sum(dim=-1).float().mean().item()), 2),
                "init_pi_birth": round(float(pi_f[:, -1].mean().item()), 4),
            })
        return out


class RegionalHyperbolicRWNetwork(nn.Module):
    """
    MHRON 7.0 Complete End-to-End 3-Level Regional Network:
      - dicts:    Level 1 sparse RW features
      - proj:     Shared 4x16D Lorentz feature projector
      - regions:  Level 2 open-set hyperbolic local capability regions
      - flow:     Level 3 region-to-region cross-layer hyperbolic attention
    """

    def __init__(
        self,
        layer_indices: Sequence[int],
        K: int = 9216,
        C_pool: int = 256,
        n_tasks: int = 3,
        d_model: int = 768,
        n_heads: int = 4,
        head_dim: int = 16,
    ):
        super().__init__()
        self.layer_indices = tuple(int(x) for x in layer_indices)
        self.K = int(K)
        self.C_pool = int(C_pool)
        self.n_tasks = int(n_tasks)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)

        self.dicts = nn.ModuleList([LayerSharedRWDict(K=K, n_tasks=n_tasks, d_model=d_model) for _ in self.layer_indices])
        self.proj = MultiHeadLorentzProjector(
            d_model=d_model, layer_emb_dim=64, hidden_dim=512, n_heads=n_heads, head_dim=head_dim, max_layers=8, r_max=6.0
        )
        self.regions = HyperbolicRegionBank(
            C_pool=C_pool, n_heads=n_heads, head_dim=head_dim, max_layers=8, r_max=5.0, beta_g=20.0
        )
        self.flow = RegionalCrossLayerFlow(
            num_layers=len(self.layer_indices), C_pool=C_pool, n_heads=n_heads, head_dim=head_dim, max_layers=8, r_max=5.0
        )

    def is_adjacent_transition(self, local_l: int) -> bool:
        if not (0 <= local_l < len(self.layer_indices) - 1):
            return False
        return self.layer_indices[local_l + 1] == self.layer_indices[local_l] + 1

    def encode_features(
        self,
        local_l: int,
        atom_idx: Optional[torch.Tensor] = None,
        d_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        glob_l = self.layer_indices[local_l]
        return self.proj.encode_atoms(self.dicts[local_l], glob_l, atom_idx=atom_idx, d_override=d_override)

    encode_layer = encode_features

    def route_layer(
        self,
        local_l: int,
        mu: Optional[torch.Tensor] = None,
        atom_idx: Optional[torch.Tensor] = None,
        d_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns z_l [N, 4, 16], A_l [N, C_pool], A_null_l [N]."""
        glob_l = self.layer_indices[local_l]
        z_l, _, _ = self.encode_features(local_l, atom_idx=atom_idx, d_override=d_override)
        A_l, A_null_l = self.regions.route_features(
            z_l, glob_l, kappa_G=float(self.proj.kappa_G.item()), mu=mu
        )
        return z_l, A_l, A_null_l

    def forward_layer_regional(
        self,
        local_l: int,
        h_ln2: torch.Tensor,
        use_regions: bool = True,
        mu: Optional[torch.Tensor] = None,
        A_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Algebraically exact regional RW reconstruction forward:
          - If use_regions=False: standard Level-1 RW forward
          - If use_regions=True: routes features to regions, applies input-driven sparse region gates g_reg,
            and computes exact factored sum_c g_{t,l,c} Y_{t,l,c} + Y_{t,l,null} + beta_dec.
        """
        dl = self.dicts[local_l]
        out = dl(h_ln2)
        if not use_regions:
            return out

        if A_pair is None:
            _, A_l, A_null_l = self.route_layer(local_l, mu=mu)
        else:
            A_l, A_null_l = A_pair

        s = out["a"] * dl.c[:, None, :]  # [T, N_tok, K]
        g_reg, g_hard, r_reg = self.regions.compute_region_gates(s.abs(), A_l)
        m_feat = torch.matmul(g_reg, A_l.T) + A_null_l.detach().view(1, 1, -1)
        dF_hat = torch.matmul(m_feat * s, out["d"]) + dl.beta_dec[:, None, :]
        out["dF_hat"] = dF_hat
        out["A_l"] = A_l
        out["A_null_l"] = A_null_l
        out["g_reg"] = g_reg
        out["g_hard"] = g_hard
        out["r_reg"] = r_reg
        return out


@torch.no_grad()
def run_unit_tests(device: torch.device) -> None:
    print("=== Running MHRON 7.0 Regional Architecture Unit Tests ===", flush=True)
    torch.manual_seed(42)

    net = RegionalHyperbolicRWNetwork(layer_indices=[0, 1, 2], K=64, C_pool=16, n_tasks=3).to(device)
    with torch.no_grad():
        for dl in net.dicts:
            dl.e_raw.data.copy_(F.normalize(torch.randn_like(dl.e_raw), dim=-1))
            dl.d_raw.data.copy_(F.normalize(torch.randn_like(dl.d_raw), dim=-1))
            dl.c.data.copy_(torch.randn_like(dl.c) * 0.2)
            dl.theta.data.fill_(-0.5)
        net.regions.theta_reg.data.fill_(0.05)

    # 1. Exact Partition of Unity
    mu = net.regions.get_centers()
    z0, A0, Anull0 = net.route_layer(0, mu=mu)
    pou_err = float((A0.sum(dim=-1) + Anull0 - 1.0).abs().max().item())
    assert pou_err < 1e-6, f"Partition of unity failed: {pou_err}"

    # 2. Exact Regional Algebraic Factorization Parity
    h_test = torch.randn(3, 12, 768, device=device)
    out_fast = net.forward_layer_regional(0, h_test, use_regions=True, mu=mu, A_pair=(A0, Anull0))
    s = out_fast["a"] * net.dicts[0].c[:, None, :]
    d = out_fast["d"]
    g_reg = out_fast["g_reg"]
    dF_naive = net.dicts[0].beta_dec[:, None, :].expand_as(out_fast["dF_hat"]).clone()
    for c_i in range(net.C_pool):
        Y_c = torch.matmul(s * A0[:, c_i].view(1, 1, -1), d)
        dF_naive = dF_naive + g_reg[:, :, c_i : c_i + 1] * Y_c
    Y_null = torch.matmul(s * Anull0.view(1, 1, -1), d)
    dF_naive = dF_naive + Y_null
    alg_diff = float((out_fast["dF_hat"] - dF_naive).abs().max().item())
    assert alg_diff < 1e-5, f"Algebraic factorization mismatch: {alg_diff}"

    # 3. Anti-bypass zero checks for FactoredRegionalTransportFn
    K, C, N_flat, nh = 64, 16, 15, 4
    A_src = torch.softmax(torch.randn(K, C, device=device), dim=-1)
    A_dst = torch.softmax(torch.randn(K, C, device=device), dim=-1)
    B_l = torch.softmax(torch.randn(C, C, device=device), dim=-1)
    s_src = torch.randn(N_flat, K, device=device)
    s_ln1 = torch.randn(3, 5, K, device=device)
    aw = torch.softmax(torch.randn(3, nh, 5, 5, device=device), dim=-1)
    inv2 = torch.rand(N_flat, 1, device=device) + 0.5
    e_hat = torch.randn(K, 768, device=device) * 0.2
    d_src = torch.randn(K, 768, device=device) * 0.2
    da_h = torch.randn(nh, K, 768, device=device) * 0.1

    y_zero_b = FactoredRegionalTransportFn.apply(
        A_dst @ (B_l * 0.0), A_src, s_src, s_ln1, aw, inv2, e_hat, d_src, da_h
    )
    y_zero_s = FactoredRegionalTransportFn.apply(
        A_dst @ B_l, A_src * 0.0, s_src, s_ln1, aw, inv2, e_hat, d_src, da_h
    )
    assert float(y_zero_b.abs().max().item()) == 0.0
    assert float(y_zero_s.abs().max().item()) == 0.0

    # 4. Exact Dense vs Factored Transport Parity & Backward Gradient Match
    with torch.enable_grad():
        B_p = B_l.clone().detach().requires_grad_(True)
        Ad_p = A_dst.clone().detach().requires_grad_(True)
        As_p = A_src.clone().detach().requires_grad_(True)

        B_ref = B_l.clone().detach().requires_grad_(True)
        Ad_ref = A_dst.clone().detach().requires_grad_(True)
        As_ref = A_src.clone().detach().requires_grad_(True)

        y_fac = FactoredRegionalTransportFn.apply(
            Ad_p @ B_p, As_p, s_src, s_ln1, aw, inv2, e_hat, d_src, da_h
        )
        y_den = StructuredLinearTransportFn.apply(
            Ad_ref @ B_ref @ As_ref.T, s_src, s_ln1, aw, inv2, e_hat, d_src, da_h
        )
        tr_fwd_diff = float((y_fac - y_den).abs().max().item())
        assert tr_fwd_diff < 1e-4, f"Transport fwd mismatch: {tr_fwd_diff}"

        w_g = torch.randn_like(y_fac)
        (y_fac * w_g).sum().backward()
        (y_den * w_g).sum().backward()

        gB_err = float((B_p.grad - B_ref.grad).norm() / B_ref.grad.norm().clamp_min(1e-8))
        gAd_err = float((Ad_p.grad - Ad_ref.grad).norm() / Ad_ref.grad.norm().clamp_min(1e-8))
        gAs_err = float((As_p.grad - As_ref.grad).norm() / As_ref.grad.norm().clamp_min(1e-8))
        assert max(gB_err, gAd_err, gAs_err) < 1e-3, f"Grad mismatch: {(gB_err, gAd_err, gAs_err)}"

    # 5. Feature Even Parity (d -> -d) and Layer-Invariance
    d_flip = -F.normalize(net.dicts[0].d_raw.detach(), dim=-1, eps=1e-8)
    z0_flip, A0_flip, _ = net.route_layer(0, mu=mu, d_override=d_flip)
    par_z = float((z0 - z0_flip).abs().max().item())
    par_a = float((A0 - A0_flip).abs().max().item())
    assert par_z < 1e-6 and par_a < 1e-6, f"Parity violated: z={par_z}, A={par_a}"
    z_l2, _, _ = net.proj.encode_atoms(net.dicts[0], 2)
    inv_z = float((z0 - z_l2).abs().max().item())
    assert inv_z == 0.0, f"Layer invariance violated: {inv_z}"

    # 6 & 8. K-means++ region seeding + flow calibration + lorentz_log_o exact inverse + zero NaN
    log_inv_err = float((lorentz_exp_o(lorentz_log_o(z0)) - z0).abs().max().item())
    assert log_inv_err < 1e-5, f"lorentz_log_o inverse error: {log_inv_err}"
    net.proj.kappa_G.fill_(0.5)
    seed_stats = net.regions.seed_regions_from_z_(
        [z0, net.encode_features(1)[0], net.encode_features(2)[0]], [0, 1, 2],
        kappa_G=float(net.proj.kappa_G.item()),
    )
    flow_stats = net.flow.calibrate_tau_and_birth_(net.regions.mu_tan, [0, 1, 2])
    assert 0.0 <= seed_stats["init_null_mean"] <= 0.30, f"Bad init_null: {seed_stats}"
    assert len(flow_stats) == 2

    # 7. End-to-End Gradient Isolation (c and beta_dec must have ZERO grad from L_flow / L_fp)
    with torch.enable_grad():
        net.zero_grad(set_to_none=True)
        mu_live = net.regions.get_centers()
        z_s, A_s, _ = net.route_layer(0, mu=mu_live)
        z_d, A_d, _ = net.route_layer(1, mu=mu_live)
        B01, pb01, _ = net.flow.compute_attention(net.regions.mu_tan, 0, 0, 1)
        out_f = FactoredRegionalTransportFn.apply(
            A_d @ B01, A_s, s_src, s_ln1, aw, inv2, e_hat, d_src, da_h
        )
        d_geod = batched_multihead_lorentz_dist(z_s[:16].unsqueeze(1), mu_live[:16].unsqueeze(0)).mean()
        loss_geom = out_f.pow(2).mean() + d_geod
        loss_geom.backward()

        c_leak = max(float(dl.c.grad.abs().max().item()) if dl.c.grad is not None else 0.0 for dl in net.dicts)
        b_leak = max(float(dl.beta_dec.grad.abs().max().item()) if dl.beta_dec.grad is not None else 0.0 for dl in net.dicts)
        assert c_leak == 0.0 and b_leak == 0.0, f"Leak into c/beta: {c_leak}, {b_leak}"
        assert net.regions.mu_tan.grad is not None and float(net.regions.mu_tan.grad.norm()) > 0.0
        assert net.flow.s_birth.grad is not None and torch.isfinite(net.flow.s_birth.grad).all()
        assert net.dicts[0].e_raw.grad is not None and float(net.dicts[0].e_raw.grad.norm()) > 0.0

    # 9. Anti-Collapse Local Ball Test: out-of-ball features route to A_null (> 0.9), NOT 1 winner region
    net_ac = RegionalHyperbolicRWNetwork(layer_indices=[0], K=16, C_pool=16, n_tasks=3).to(device)
    with torch.no_grad():
        net_ac.regions.mu_tan.data = 1.5 + 0.02 * torch.randn_like(net_ac.regions.mu_tan.data)
        net_ac.regions.rho_raw.data.zero_()
        net_ac.regions.log_tau_reg.data.fill_(math.log(0.05))
    z_far = lorentz_exp_o(torch.full((8, 4, 16), -1.5, device=device))  # opposite orthant -> d_rn ~= 1.00 > rho_max=0.92
    A_far, Anull_far = net_ac.regions.route_features(z_far, 0, kappa_G=1.0)
    min_null_far = float(Anull_far.min().item())
    assert min_null_far > 0.90, f"Out-of-ball collapse into region! min_null_far={min_null_far}, max_A={float(A_far.max())}"

    # 10. Anti-Origin-Swallow + A_null Gradient Block + Scale-Invariant Gate Check
    rf_val = float(net.regions.r_floor.item())
    assert rf_val > 0.0, f"Expected r_floor > 0 after seeding, got {rf_val}"
    mu0_saved = net.regions.mu_tan.data[0].clone()
    net.regions.mu_tan.data[0].zero_()
    c0_norm = float(lorentz_log_o(net.regions.get_centers()[0:1]).norm(dim=-1).min().item())
    assert c0_norm >= rf_val - 1e-4, f"Origin floor violated: {c0_norm} < {rf_val}"
    net.regions.mu_tan.data[0].copy_(mu0_saved)

    with torch.enable_grad():
        net.zero_grad(set_to_none=True)
        h_tiny = torch.randn(3, 4, 768, device=device)
        # Check exact forward unity when theta_reg is low (0.0) and zero grad through A_null_l
        th_saved = net.regions.theta_reg.data.clone()
        net.regions.theta_reg.data.zero_()
        A_full = torch.full((net.K, net.C_pool), 0.5 / float(net.C_pool), device=device, requires_grad=True)
        An_full = torch.full((net.K,), 0.5, device=device, requires_grad=True)
        out_blk = net.forward_layer_regional(0, h_tiny, use_regions=True, A_pair=(A_full, An_full))
        out_raw = net.forward_layer_regional(0, h_tiny, use_regions=False)
        unity_diff = float((out_blk["dF_hat"] - out_raw["dF_hat"]).abs().max().item())
        assert unity_diff < 1e-4, f"Unity partition mismatch: {unity_diff}"
        out_blk["dF_hat"].pow(2).sum().backward()
        assert An_full.grad is None or float(An_full.grad.abs().max().item()) == 0.0, "A_null gradient leak in backward!"
        assert A_full.grad is not None and float(A_full.grad.abs().max().item()) > 0.0
        net.regions.theta_reg.data.copy_(th_saved)
        net.zero_grad(set_to_none=True)

    v0_t = lorentz_log_o(z0)
    shift = torch.zeros_like(v0_t)
    shift[..., 0] = 2.0
    z_exp = lorentz_exp_o(smooth_tangent_cap(v0_t + shift, r_max=net.regions.r_max))
    null_before = float(net.regions.route_features(z_exp, 0)[1].mean().item())
    for _ in range(6):
        net.regions.ema_track_centers_([z_exp], ema_alpha=0.35, n_per_layer=64, allow_birth=True, max_birth_per_step=8)
    A_exp, Anull_exp = net.regions.route_features(z_exp, 0)
    null_after = float(Anull_exp.mean().item())
    assert null_after < 0.40 and null_after < null_before - 0.15, (
        f"Polar EMA failed to track shifted z: null_before={null_before:.4f} -> null_after={null_after:.4f}"
    )
    assert int((A_exp.sum(dim=0) > 1e-3).sum().item()) >= 4, "Polar EMA collapsed active regions!"

    print(
        f"ALL 10 MHRON 7.0 REGIONAL UNIT TESTS PASSED "
        f"(pou={pou_err:.1e}, alg={alg_diff:.1e}, tr_fwd={tr_fwd_diff:.1e}, "
        f"tr_grads=({gB_err:.1e},{gAd_err:.1e},{gAs_err:.1e}), parity={par_z:.1e}, "
        f"seed_rho={seed_stats['init_rho']}, r_floor={seed_stats['r_floor']}, seed_null={seed_stats['init_null_mean']}, "
        f"seed_deg={seed_stats['init_reg_deg_mean']}, anti_collapse_null={min_null_far:.3f}, leak=0.0).",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit_test", action="store_true")
    args = parser.parse_args()
    if args.unit_test:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_unit_tests(dev)
