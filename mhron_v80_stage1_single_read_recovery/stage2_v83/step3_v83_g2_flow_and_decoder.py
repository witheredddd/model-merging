"""MHRON V8.3 Step 3:
Shared Hyperbolic/Euclidean Identity Space (G2) + Restored 7.3 Cross-Layer Flow
+ Deterministic Non-Negative Factor Decoder (`D_{psi, l}: z -> alpha_hat in R_{>=0}^{M_l}`).

Compares cleanly across identical training data and split budgets (ZERO latent Gaussian noise!):
  - `Lorentz-64D` (kappa = -1)
  - `Lorentz-32D` (7.3 native hyperbolic dimension)
  - `Euclidean-64D` (flat geometry control)

Follows exact 3-Phase Training Protocol (preserving Phase-2 Frozen-Encoder checkpoint too):
  - Phase 1 (200 ep): Train `Encoder + CrossLayerFlow` on 10 real multi-view anchor views (`L_G2 + L_view + L_Flow`).
  - Phase 2 (220 ep): FREEZE `Encoder + Flow`; train `NonNegativeFactorDecoder` on 10 anchor views + `synth_train`.
  - Phase 3 (200 ep): Unfreeze `Encoder + Flow + Decoder`; joint fine-tune with ZERO Gaussian noise under
                      `L_func + lam_v L_view + lam_g L_G2 + lam_f L_Flow`, early-stopped on `val_b_fp`, then frozen.
"""
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_MHRON_V60 = _REPO_ROOT.parent / "mhron_v60"
if str(_MHRON_V60) not in sys.path:
    sys.path.insert(0, str(_MHRON_V60))

import stage1_single_read_support as sup
from phase0_probe_ops import extract_frozen_block_linear_params, run_expert_trajectories
from stage2_b5_b12 import ARTIFACTS_DIR as B512_ARTIFACTS_DIR
from stage2_b5_b12 import BLOCKS_8, REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.g2_space_lorentz_vs_euclid import (
    TAU_H,
    build_intra_and_inter_slates_b5_b12,
    compute_split_fingerprints_and_affinities_b5_b12,
    evaluate_space_split_b5_b12,
)
from stage2_b5_b12.p4_region_jacobian_native_audit import gram_fvu, log_origin_smooth
from stage2_final.g1_factor_discovery import Entmax15Fn
from stage2_pre_ec.provenance_v82 import check_disk_budget, compute_transitive_stage_provenance
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import (
    ResBlock,
    euclidean_dist_sq,
    euclidean_dist_sq_matrix,
    exp_origin,
    lorentz_dist_sq,
    lorentz_dist_sq_matrix,
)
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)
from stage2_v83 import ARTIFACTS_DIR, B512_CACHE_DIR, REPORTS_DIR, V83_CACHE_DIR
from stage2_v83.step2_v83_direct_upper_bound import NonNegativeBlockHeads

EMERGENCY_NORM_MAX = 14.0
Q_FLOW_PRIM = 12


class JumpReLUSTEFn(torch.autograd.Function):
    """Exact Stage-I JumpReLU(u; tau) = u * I[u > tau] with bandwidth STE at jump boundary."""

    @staticmethod
    def forward(ctx, u: torch.Tensor, tau: torch.Tensor, eps_j: float = 0.10) -> torch.Tensor:
        uf = u.float()
        tf = tau.float()
        mask = (uf > tf).float()
        ctx.save_for_backward(uf, tf, mask)
        ctx.eps_j = float(eps_j)
        return uf * mask

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        uf, tf, mask = ctx.saved_tensors
        eps_j = ctx.eps_j
        gf = grad_out.float()
        rect = ((uf - tf).abs() < (0.5 * eps_j)).float() / eps_j
        grad_u = gf * (mask + tf * rect)
        return grad_u, None, None


class V83FactorEncoder(nn.Module):
    """Task/Layer-blind Factor Identity Encoder -> H^d (kappa=-1) or R^d."""

    def __init__(
        self,
        geometry: str = "lorentz",
        lat_dim: int = 64,
        op_mode: str = "signed",
        even_dim: int = 5155,
        n_phi: int = 128,
        d_model: int = 768,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        assert op_mode in ("signed", "even")
        self.geometry = geometry
        self.lat_dim = int(lat_dim)
        self.op_mode = op_mode
        self.register_buffer("even_mean", torch.zeros(even_dim))
        self.register_buffer("even_std", torch.ones(even_dim))
        self.op_scale = math.sqrt(float(n_phi * d_model))

        self.even_tower = nn.Sequential(
            nn.Linear(even_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            ResBlock(512),
            nn.Linear(512, 256),
        )
        self.op_col = nn.Linear(d_model, 128, bias=False)
        self.op_row = nn.Linear(n_phi, 32, bias=False)
        self.op_mlp = nn.Sequential(
            nn.Linear(32 * 128, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            ResBlock(512),
            nn.Linear(512, 256),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.SiLU(),
            ResBlock(256),
            nn.Linear(256, self.lat_dim),
        )
        nn.init.normal_(self.fusion[-1].weight, std=0.02)
        nn.init.zeros_(self.fusion[-1].bias)

    def set_even_stats(self, x_even: torch.Tensor) -> None:
        self.even_mean.copy_(x_even.mean(dim=0).to(self.even_mean.device))
        self.even_std.copy_(x_even.std(dim=0).clamp_min(1e-4).to(self.even_std.device))

    def _op_branch(self, s_hat: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.op_col(s_hat * self.op_scale))
        h = F.silu(self.op_row(h.transpose(1, 2)))
        return self.op_mlp(h.flatten(1))

    def forward_tangent(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        x_norm = (x_even - self.even_mean) / self.even_std
        h_e = self.even_tower(x_norm)
        if self.op_mode == "signed":
            h_op = self._op_branch(s_hat)
        else:
            h_op = 0.5 * (self._op_branch(s_hat) + self._op_branch(-s_hat))
        v_raw = self.fusion(torch.cat((h_e, h_op), dim=1))
        norm = v_raw.norm(dim=-1, keepdim=True)
        return torch.where(norm > EMERGENCY_NORM_MAX, v_raw * (EMERGENCY_NORM_MAX / norm.clamp_min(1e-12)), v_raw)

    def encode(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        v = self.forward_tangent(x_even, s_hat)
        return exp_origin(v) if self.geometry == "lorentz" else v

    def manifold_to_tangent(self, z: torch.Tensor) -> torch.Tensor:
        return log_origin_smooth(z) if self.geometry == "lorentz" else z

    def dist_sq(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(z1, z2) if self.geometry == "lorentz" else euclidean_dist_sq(z1, z2)

    def dist_sq_matrix(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq_matrix(z1, z2) if self.geometry == "lorentz" else euclidean_dist_sq_matrix(z1, z2)

    def norms_from_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.manifold_to_tangent(z).norm(dim=-1)


class V83CrossLayerFlow(nn.Module):
    """
    Port of MHRON 7.3 `SingleHyperbolicCrossLayerFlow` onto V8's variable-size frozen G1 factor blocks:
      - Zero-init tangent Q/K residual heads on v = Log_o(z) (zero Layer-ID / Task-ID)
      - Squared Lorentzian (or Euclidean control) pairwise distance + EMA column-popularity correction + Entmax-1.5
      - Learnable softplus gain eta_{l, row} -> non-negative routing matrix B_l in R_{>=0}^{N_{l+1} x N_l}.
    """

    def __init__(
        self,
        geometry: str,
        lat_dim: int,
        n_factors_by_block: Dict[int, int],
        beta_pop: float = 0.35,
        r_max: float = 6.0,
    ):
        super().__init__()
        self.geometry = geometry
        self.lat_dim = int(lat_dim)
        self.beta_pop = float(beta_pop)
        self.r_max = float(r_max)
        self.n_trans = len(BLOCKS_8) - 1  # 7 adjacent transitions B5->B6 .. B11->B12

        self.q_head = nn.Sequential(nn.Linear(self.lat_dim, 128), nn.SiLU(), nn.Linear(128, self.lat_dim))
        self.k_head = nn.Sequential(nn.Linear(self.lat_dim, 128), nn.SiLU(), nn.Linear(128, self.lat_dim))
        nn.init.zeros_(self.q_head[-1].weight)
        nn.init.zeros_(self.q_head[-1].bias)
        nn.init.zeros_(self.k_head[-1].weight)
        nn.init.zeros_(self.k_head[-1].bias)

        self.log_tau = nn.Parameter(torch.zeros(self.n_trans, dtype=torch.float32))
        self.eta_heads = nn.ParameterList([
            nn.Parameter(torch.full((n_factors_by_block[BLOCKS_8[l + 1]],), math.log(math.exp(2.0) - 1.0), dtype=torch.float32))
            for l in range(self.n_trans)
        ])
        for l in range(self.n_trans):
            n_src = n_factors_by_block[BLOCKS_8[l]]
            self.register_buffer(f"col_ema_{l}", torch.full((n_src,), 1.0 / float(n_src), dtype=torch.float32))

    def _cap_v(self, v: torch.Tensor) -> torch.Tensor:
        norm = v.norm(dim=-1, keepdim=True)
        return torch.where(norm > self.r_max, v * (self.r_max / norm.clamp_min(1e-12)), v)

    def encode_qk(self, v_l: torch.Tensor, is_query: bool) -> torch.Tensor:
        v0 = v_l.float()
        dv = self.q_head(v0) if is_query else self.k_head(v0)
        vc = self._cap_v(v0 + dv)
        return exp_origin(vc) if self.geometry == "lorentz" else vc

    def get_tau(self, trans_l: int) -> torch.Tensor:
        return torch.exp(self.log_tau[trans_l].float().clamp(math.log(0.05), math.log(5.0)))

    def _pair_dist_sq(self, q_dst: torch.Tensor, k_src: torch.Tensor) -> torch.Tensor:
        if self.geometry == "lorentz":
            # 7.3 squared-Lorentzian metric: -2 * (<q, k>_L + 1)
            q_sp = q_dst[:, 1:]
            k_sp = k_src[:, 1:]
            ip = -(q_dst[:, :1] * k_src[:, :1].T) + (q_sp @ k_sp.T)
            return (-2.0 * (ip + 1.0)).clamp_min(0.0)
        return euclidean_dist_sq_matrix(q_dst, k_src)

    def compute_attention(
        self,
        v_src: torch.Tensor,
        v_dst: torch.Tensor,
        trans_l: int,
        update_ema: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_src = self.encode_qk(v_src, is_query=False)
        q_dst = self.encode_qk(v_dst, is_query=True)
        d_sq = self._pair_dist_sq(q_dst, k_src)
        d_rel = d_sq - d_sq.min(dim=-1, keepdim=True).values
        d_scale = d_rel.detach().median().clamp_min(1e-4)
        tau = self.get_tau(trans_l)
        col_ema = getattr(self, f"col_ema_{trans_l}")
        pop_u = col_ema.detach().float().clamp_min(1e-4)
        log_pop_c = torch.log(pop_u) - torch.log(pop_u).mean()
        logits = -(d_rel / d_scale) / tau - self.beta_pop * log_pop_c.unsqueeze(0)
        pi_cap = Entmax15Fn.apply(logits)
        if update_ema and self.training:
            with torch.no_grad():
                col_ema.mul_(0.95).add_(0.05 * pi_cap.detach().mean(dim=0))
        eta = F.softplus(self.eta_heads[trans_l].float()).clamp(max=16.0)
        b_mat = pi_cap * eta.unsqueeze(-1)
        return b_mat, pi_cap

    @torch.no_grad()
    def calibrate_tau_(self, v_by_blk: Dict[int, torch.Tensor], target_in_deg: float = 8.0) -> None:
        for l in range(self.n_trans):
            k_src = self.encode_qk(v_by_blk[BLOCKS_8[l]], is_query=False)
            q_dst = self.encode_qk(v_by_blk[BLOCKS_8[l + 1]], is_query=True)
            d_sq = self._pair_dist_sq(q_dst, k_src)
            d_rel = d_sq - d_sq.min(dim=-1, keepdim=True).values
            d_norm = d_rel / d_rel.detach().median().clamp_min(1e-4)
            lo_t, hi_t, best_lt = math.log(0.05), math.log(5.0), 0.0
            for _ in range(18):
                mid_t = 0.5 * (lo_t + hi_t)
                pi_m = Entmax15Fn.apply(-d_norm / math.exp(mid_t))
                deg_m = float((pi_m > 1e-4).sum(dim=-1).float().mean().item())
                best_lt = mid_t
                if deg_m > target_in_deg:
                    hi_t = mid_t
                else:
                    lo_t = mid_t
            self.log_tau.data[l] = float(best_lt)


class V83NonNegativeFactorDecoder(nn.Module):
    """Deterministic Latent-to-NonNegative-MicroBasis Decoder: z -> u -> alpha_hat in R_{>=0}^{M_l}."""

    def __init__(self, geometry: str, lat_dim: int, m_l_by_block: Dict[int, int], hidden_dim: int = 512):
        super().__init__()
        self.geometry = geometry
        self.lat_dim = int(lat_dim)
        self.trunk = nn.Sequential(
            nn.Linear(self.lat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            ResBlock(hidden_dim),
            ResBlock(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.dec_heads = NonNegativeBlockHeads(hidden_dim, m_l_by_block)

    def forward_block(self, z: torch.Tensor, block: int) -> torch.Tensor:
        u = log_origin_smooth(z) if self.geometry == "lorentz" else z
        h = self.trunk(u)
        return self.dec_heads(h, block)


@torch.no_grad()
def transport_y_to_hln2(
    y_src: torch.Tensor,
    attn_w: torch.Tensor,
    std_ln1: torch.Tensor,
    std_ln2: torch.Tensor,
    ln1_w: torch.Tensor,
    ov_h: torch.Tensor,
    ls1_w: torch.Tensor,
    ln2_w: torch.Tensor,
    chunk_c: int = 8,
) -> torch.Tensor:
    """
    Frozen-CLIP linearized residual transport T_{l -> l+1}(Y_src) in exact V8 Stage-I physical h_ln2 units:
      Y_src:  [B, 197, C_src, 768]
      Returns delta_h_ln2 [B * 197, C_src, 768] in FP32.
    """
    b_cur, s_len, c_src, d_model = y_src.shape
    inv1 = std_ln1.float().view(b_cur, s_len, 1, 1).clamp_min(1e-6).reciprocal()
    inv2 = std_ln2.float().view(b_cur, s_len, 1, 1).clamp_min(1e-6).reciprocal()
    ov_ls = ov_h.float() * ls1_w.float().view(1, d_model, 1)
    aw_f = attn_w.float()
    ln1_f = ln1_w.float().view(1, 1, 1, d_model)
    ln2_f = ln2_w.float().view(1, 1, 1, d_model)

    t_y = torch.empty((b_cur * s_len, c_src, d_model), device=y_src.device, dtype=torch.float32)
    for c0 in range(0, c_src, chunk_c):
        c1 = min(c_src, c0 + chunk_c)
        yc = y_src[:, :, c0:c1].float()
        y_mid = yc.clone()
        yc_ln1 = ((yc - yc.mean(dim=-1, keepdim=True)) * inv1) * ln1_f
        yh = torch.einsum("bncd,hfd->bhncf", yc_ln1, ov_ls)
        mixed = torch.matmul(aw_f, yh.flatten(-2)).unflatten(-1, (c1 - c0, d_model)).sum(dim=1)
        y_mid.add_(mixed)
        y_ln2 = ((y_mid - y_mid.mean(dim=-1, keepdim=True)) * inv2) * ln2_f
        t_y[:, c0:c1] = y_ln2.reshape(b_cur * s_len, c1 - c0, d_model)
    return t_y


@torch.no_grad()
def build_flow_transport_cache_for_split(
    split_name: str,
    n_imgs_per_task: int,
    seed: int,
    wrapper,
    experts: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    catalog: List[dict],
    micro: dict,
) -> dict:
    """
    Precompute frozen-CLIP linearized transport `T_Y` (sliced to informative 42 tokens) and exact
    physical JumpReLU downstream activation/pre-activation jumps across all 7 transitions x 3 tasks.
    """
    t0 = time.time()
    meta = probes["splits"][split_name]
    tok_sub_42 = probes["tok_sub_indices"]
    tok_42_orig = probes["tok_84_orig_indices"][tok_sub_42]
    trans_params = extract_frozen_block_linear_params(wrapper)

    rng = torch.Generator(device="cpu").manual_seed(seed)
    sel_pos_l = []
    for t in range(3):
        t_pos = torch.where(meta["task_ids"] == t)[0]
        sel_pos_l.append(t_pos[torch.randperm(len(t_pos), generator=rng)[:n_imgs_per_task]])
    sel_pos = torch.cat(sel_pos_l, dim=0)
    b_imgs = int(len(sel_pos))
    n_tok_42 = b_imgs * int(len(tok_42_orig))

    hb4_b = probe["hb4"][:, meta["global_indices"][sel_pos]].to(DEVICE)
    traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)

    tok_keep_idx = []
    for im in range(b_imgs):
        tok_keep_idx.append(im * 197 + tok_42_orig.long())
    tok_keep_flat = torch.cat(tok_keep_idx, dim=0).to(DEVICE)

    trans_data: Dict[Tuple[int, int], dict] = {}
    for l_idx in range(len(BLOCKS_8) - 1):
        src_b, dst_b = BLOCKS_8[l_idx], BLOCKS_8[l_idx + 1]
        tp = trans_params[l_idx]
        for t_idx in range(3):
            src_factors = [it for it in catalog if it["block"] == src_b and it["task_idx"] == t_idx]
            dst_factors = [it for it in catalog if it["block"] == dst_b and it["task_idx"] == t_idx]
            src_local_pos = torch.tensor([micro["fid_to_blk_pos"][it["fid"]][1] for it in src_factors], dtype=torch.long)
            dst_local_pos = torch.tensor([micro["fid_to_blk_pos"][it["fid"]][1] for it in dst_factors], dtype=torch.long)

            h_src_full = traj["h_ln2"][l_idx][t_idx].reshape(-1, 768).float()  # [B*197, 768]
            h_dst_full = traj["h_ln2"][l_idx + 1][t_idx].reshape(-1, 768).float()
            h_cf_full = traj["h_cf_next"][l_idx][t_idx].reshape(-1, 768).float()

            th_src = phys["thetas"][(src_b, t_idx)].to(DEVICE)
            th_dst = phys["thetas"][(dst_b, t_idx)].to(DEVICE)
            a_src_full = activate_phys(h_src_full, th_src)

            c_src = len(src_factors)
            y_src = torch.empty((b_imgs, 197, c_src, 768), device=DEVICE, dtype=torch.float32)
            for u_i, uf in enumerate(src_factors):
                pids = uf["prim_ids"].to(DEVICE)
                pw = uf["prim_weights"].to(DEVICE) * float(uf["gamma"])
                yu = (a_src_full[:, pids] * pw[None, :]) @ th_src[pids, 770:]
                y_src[:, :, u_i, :] = yu.view(b_imgs, 197, 768)

            t_y_full = transport_y_to_hln2(
                y_src, traj["attn_w"][l_idx][t_idx], traj["std_ln1"][l_idx][t_idx], traj["std_ln2"][l_idx][t_idx],
                tp["ln1_w"], tp["ov_h"], tp["ls1_w"], tp["ln2_w"],
            )
            t_y_42 = t_y_full[tok_keep_flat].half().cpu()  # [n_tok_42, c_src, 768]

            # Build top-Q_FLOW_PRIM downstream read primitives per downstream factor weighted by output energy
            h_dst_42 = h_dst_full[tok_keep_flat]
            h_cf_42 = h_cf_full[tok_keep_flat]
            dh_42 = h_dst_42 - h_cf_42
            a_real_full_42 = activate_phys(h_dst_42, th_dst)
            a_cf_full_42 = activate_phys(h_cf_42, th_dst)

            c_dst = len(dst_factors)
            r_dst = torch.zeros((c_dst, Q_FLOW_PRIM, 768), dtype=torch.float32)
            tau_dst = torch.zeros((c_dst, Q_FLOW_PRIM), dtype=torch.float32)
            scale_dst = torch.zeros((c_dst, Q_FLOW_PRIM), dtype=torch.float32)
            pre_cf_t = torch.zeros((n_tok_42, c_dst, Q_FLOW_PRIM), dtype=torch.float32)
            dpre_true_t = torch.zeros((n_tok_42, c_dst, Q_FLOW_PRIM), dtype=torch.float32)
            da_true_t = torch.zeros((n_tok_42, c_dst, Q_FLOW_PRIM), dtype=torch.float32)
            mask_active_t = torch.zeros((n_tok_42, c_dst, Q_FLOW_PRIM), dtype=torch.float32)

            for v_i, vf in enumerate(dst_factors):
                pids = vf["prim_ids"].to(DEVICE)
                pw = vf["prim_weights"].to(DEVICE) * float(vf["gamma"])
                w_norm = th_dst[pids, 770:].norm(dim=1)
                e_prim = (a_real_full_42[:, pids].norm(dim=0) * pw.abs() * w_norm)
                k_keep = min(Q_FLOW_PRIM, len(pids))
                top_loc = torch.topk(e_prim, k_keep).indices
                p_sel = pids[top_loc]
                sc_sel = pw[top_loc].abs() * w_norm[top_loc]

                r_sel = th_dst[p_sel, :768]
                b_sel = th_dst[p_sel, 768]
                t_sel = th_dst[p_sel, 769]

                r_dst[v_i, :k_keep] = r_sel.cpu()
                tau_dst[v_i, :k_keep] = t_sel.cpu()
                scale_dst[v_i, :k_keep] = sc_sel.cpu()

                pre_cf_v = F.linear(h_cf_42, r_sel, b_sel)
                pre_real_v = F.linear(h_dst_42, r_sel, b_sel)
                dp_v = dh_42 @ r_sel.T
                da_v = a_real_full_42[:, p_sel] - a_cf_full_42[:, p_sel]
                m_v = ((pre_real_v > t_sel) | (pre_cf_v > t_sel)).float()

                pre_cf_t[:, v_i, :k_keep] = pre_cf_v.cpu()
                dpre_true_t[:, v_i, :k_keep] = dp_v.cpu()
                da_true_t[:, v_i, :k_keep] = da_v.cpu()
                mask_active_t[:, v_i, :k_keep] = m_v.cpu()

            trans_data[(l_idx, t_idx)] = {
                "src_local_pos": src_local_pos,
                "dst_local_pos": dst_local_pos,
                "T_Y": t_y_42,
                "r_dst": r_dst,
                "tau_dst": tau_dst,
                "scale_dst": scale_dst,
                "pre_cf": pre_cf_t.half(),
                "dpre_true": dpre_true_t.half(),
                "da_true": da_true_t.half(),
                "m_u": mask_active_t.bool(),
            }
            del a_src_full, y_src, t_y_full

    print(f"[V8.3 Step 3] Built flow transport cache ({split_name}, {b_imgs} imgs -> {n_tok_42} toks) in {time.time()-t0:.1f}s", flush=True)
    return {"trans_data": trans_data, "n_tok": n_tok_42}


def compute_flow_loss_from_b(
    b_mat_full: torch.Tensor,
    td: dict,
    perm_src_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """Compute differentiable (or counterfactual-shuffled) Flow loss = 0.5*L_pre + 0.5*L_act."""
    b_sub = b_mat_full[td["dst_local_pos"].to(DEVICE)][:, td["src_local_pos"].to(DEVICE)]
    if perm_src_override is not None:
        b_sub = b_sub[:, perm_src_override]

    t_y = td["T_Y"].to(DEVICE).float()
    r_dst = td["r_dst"].to(DEVICE)          # [C_dst, Q, 768]
    tau_dst = td["tau_dst"].to(DEVICE)      # [C_dst, Q]
    sc = td["scale_dst"].to(DEVICE)         # [C_dst, Q]
    pre_cf = td["pre_cf"].to(DEVICE).float()
    dpre_true = td["dpre_true"].to(DEVICE).float()
    da_true = td["da_true"].to(DEVICE).float()
    m_u = td["m_u"].to(DEVICE).float()

    # dh: [N_tok, C_dst, 768] -> dpre_hat: [N_tok, C_dst, Q]
    dh = torch.einsum("vc,ncd->nvd", b_sub, t_y)
    dpre_hat = torch.einsum("nvd,vqd->nvq", dh, r_dst)
    u_hat = pre_cf + dpre_hat
    a_hat = JumpReLUSTEFn.apply(u_hat, tau_dst.unsqueeze(0), 0.10)
    da_hat = a_hat - (pre_cf * (pre_cf > tau_dst.unsqueeze(0)).float())

    w_q = sc.unsqueeze(0)
    l_pre_num = ((dpre_hat - dpre_true) * w_q * m_u).square().sum()
    l_pre_den = (dpre_true * w_q * m_u).square().sum().clamp_min(1e-6)
    l_act_num = ((da_hat - da_true) * w_q).square().sum()
    l_act_den = (da_true * w_q).square().sum().clamp_min(1e-6)
    l_fl = 0.5 * (l_pre_num / l_pre_den) + 0.5 * (l_act_num / l_act_den)
    return l_fl, float((l_act_num / l_act_den).detach())


@torch.no_grad()
def evaluate_flow_val_fvu(
    encoder: V83FactorEncoder,
    flow: V83CrossLayerFlow,
    x_in: torch.Tensor,
    s_in: torch.Tensor,
    fids_by_b: Dict[int, torch.Tensor],
    flow_val_cache: dict,
) -> float:
    z = encoder.encode(x_in, s_in)
    v = encoder.manifold_to_tangent(z)
    acts = []
    for l_idx in range(len(BLOCKS_8) - 1):
        v_src = v[fids_by_b[BLOCKS_8[l_idx]]]
        v_dst = v[fids_by_b[BLOCKS_8[l_idx + 1]]]
        b_full, _ = flow.compute_attention(v_src, v_dst, l_idx, update_ema=False)
        for t_idx in range(3):
            _, fvu_a = compute_flow_loss_from_b(b_full, flow_val_cache["trans_data"][(l_idx, t_idx)])
            acts.append(fvu_a)
    return float(np.mean(acts))


def train_variant(
    variant_name: str,
    geometry: str,
    lat_dim: int,
    op_mode: str,
    fp_ab: dict,
    ds_pack: dict,
    mb_pack: dict,
    comp_pack: dict,
    sl_pack: dict,
    flow_tr_cache: dict,
    flow_va_cache: dict,
    catalog: List[dict],
    layers_np: np.ndarray,
    tasks_np: np.ndarray,
    seed: int = 2026,
) -> dict:
    torch.manual_seed(seed)
    t0 = time.time()
    micro = mb_pack["micro"]
    grams_gpu = {k: v.to(DEVICE) for k, v in mb_pack["grams"].items()}
    eps0_rms = float(mb_pack["eps0_rms"])
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    n_f_by_blk = {b: len(micro["fids_by_block"][b]) for b in BLOCKS_8}

    encoder = V83FactorEncoder(geometry=geometry, lat_dim=lat_dim, op_mode=op_mode).to(DEVICE)
    flow = V83CrossLayerFlow(geometry=geometry, lat_dim=lat_dim, n_factors_by_block=n_f_by_blk).to(DEVICE)
    decoder = V83NonNegativeFactorDecoder(geometry=geometry, lat_dim=lat_dim, m_l_by_block=m_l_by_blk).to(DEVICE)

    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    xB, sB = fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE)
    encoder.set_even_stats(torch.cat((xA, xB), dim=0))

    real_subviews = ds_pack["real_subviews"]
    sub_keys_a = [k for k in real_subviews.keys() if k.startswith("A_sub")]
    sub_keys_b = [k for k in real_subviews.keys() if k.startswith("B_sub")]
    synth_tr = ds_pack["synth_train"]
    synth_ho = ds_pack["synth_holdout"]

    xVal, sVal = fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)
    xVal64, sVal64 = real_subviews["val_64"]["x_even"].to(DEVICE), real_subviews["val_64"]["s_hat"].to(DEVICE)
    xHoVal, sHoVal = synth_ho["x_even_val"].to(DEVICE), synth_ho["s_hat_val"].to(DEVICE)
    xSynA, sSynA = synth_tr["x_even_A"].to(DEVICE), synth_tr["s_hat_A"].to(DEVICE)
    xSynB, sSynB = synth_tr["x_even_B"].to(DEVICE), synth_tr["s_hat_B"].to(DEVICE)

    fids_gpu = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    alpha_true_gpu = {b: micro["alpha_true_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    syn_tr_a_gpu = {b: synth_tr["alphas_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    syn_ho_a_gpu = {b: synth_ho["alphas_by_block"][b].to(DEVICE) for b in BLOCKS_8}

    n_f = len(catalog)
    ar_f = torch.arange(n_f, device=DEVICE)[:, None]
    gpu_sl = {
        k: {
            "ic": sd["intra_cand"].to(DEVICE),
            "ip": sd["intra_p"].to(DEVICE),
            "rc_anc": sd["inter_anc"].to(DEVICE),
            "rc_c": sd["inter_cand"].to(DEVICE),
            "rc_p": sd["inter_p"].to(DEVICE),
            "rc_w": sd["inter_w"].to(DEVICE),
        }
        for k, sd in (("A", sl_pack["sl_a"]), ("B", sl_pack["sl_b"]))
    }

    def g2_loss(z_all: torch.Tensor, vkey: str) -> torch.Tensor:
        sd = gpu_sl[vkey]
        d_in = encoder.dist_sq(z_all[ar_f], z_all[sd["ic"]])
        l_in = (sd["ip"] * (sd["ip"].clamp_min(1e-12).log() - F.log_softmax(-d_in / TAU_H, dim=1))).sum(dim=1).mean()
        d_ir = encoder.dist_sq(z_all[sd["rc_anc"][:, None]], z_all[sd["rc_c"]])
        rk = (sd["rc_p"] * (sd["rc_p"].clamp_min(1e-12).log() - F.log_softmax(-d_ir / TAU_H, dim=1))).sum(dim=1)
        l_ir = (rk * sd["rc_w"]).sum() / sd["rc_w"].sum().clamp_min(1e-12)
        return l_in + 0.25 * l_ir

    def full_flow_loss(v_all: torch.Tensor) -> torch.Tensor:
        tot = v_all.new_zeros(())
        for l_idx in range(len(BLOCKS_8) - 1):
            v_src = v_all[fids_gpu[BLOCKS_8[l_idx]]]
            v_dst = v_all[fids_gpu[BLOCKS_8[l_idx + 1]]]
            b_mat, _ = flow.compute_attention(v_src, v_dst, l_idx, update_ema=True)
            for t_idx in range(3):
                lf, _ = compute_flow_loss_from_b(b_mat, flow_tr_cache["trans_data"][(l_idx, t_idx)])
                tot = tot + lf / float(7 * 3)
        return tot

    # ================================================================
    # PHASE 1: Train Encoder + 7.3 Cross-Layer Flow on 10 real views
    # ================================================================
    p1_epochs = 200
    opt1 = torch.optim.AdamW(
        [{"params": encoder.parameters(), "lr": 1.0e-3}, {"params": flow.parameters(), "lr": 1.5e-3}],
        weight_decay=1e-4,
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=p1_epochs, eta_min=5e-5)
    best_p1_sc = float("inf")
    best_p1_enc, best_p1_flow, best_p1_ep = None, None, -1

    for ep in range(1, p1_epochs + 1):
        encoder.train()
        flow.train()
        opt1.zero_grad(set_to_none=True)

        if ep == 40:
            with torch.no_grad():
                v_cal = encoder.manifold_to_tangent(encoder.encode(xA, sA))
                flow.calibrate_tau_({b: v_cal[fids_gpu[b]] for b in BLOCKS_8}, target_in_deg=8.0)

        ska = sub_keys_a[(ep - 1) % len(sub_keys_a)]
        skb = sub_keys_b[(ep - 1) % len(sub_keys_b)]
        xSa, sSa = (xA, sA) if ep % 3 == 1 else (real_subviews[ska]["x_even"].to(DEVICE), real_subviews[ska]["s_hat"].to(DEVICE))
        xSb, sSb = (xB, sB) if ep % 3 == 2 else (real_subviews[skb]["x_even"].to(DEVICE), real_subviews[skb]["s_hat"].to(DEVICE))

        zA, zB = encoder.encode(xSa, sSa), encoder.encode(xSb, sSb)
        l_g2 = 0.5 * (g2_loss(zA, "A") + g2_loss(zB, "B"))
        l_view = encoder.dist_sq(zA, zB).mean()
        v_flow = encoder.manifold_to_tangent(zA if ep % 2 == 1 else zB)
        l_fl = full_flow_loss(v_flow)
        (l_g2 + 0.15 * l_view + 0.50 * l_fl).backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(flow.parameters()), 2.0)
        opt1.step()
        sched1.step()

        if ep % 20 == 0 or ep == p1_epochs:
            encoder.eval()
            flow.eval()
            with torch.no_grad():
                ev_g2 = evaluate_space_split_b5_b12(encoder, comp_pack["comp_a"], comp_pack["comp_val"], sl_pack["sl_val"], catalog, layers_np, tasks_np, n_perm=0)
                fl_val = evaluate_flow_val_fvu(encoder, flow, xVal, sVal, fids_gpu, flow_va_cache)
                sc1 = ev_g2["total_slate_kl"] + 1.5 * fl_val
                if sc1 < best_p1_sc:
                    best_p1_sc = sc1
                    best_p1_enc = copy.deepcopy(encoder.state_dict())
                    best_p1_flow = copy.deepcopy(flow.state_dict())
                    best_p1_ep = ep

    encoder.load_state_dict(best_p1_enc)
    flow.load_state_dict(best_p1_flow)
    print(f"  [{variant_name:13s}] Phase1 G2+Flow best ep={best_p1_ep} | val_sc={best_p1_sc:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # ================================================================
    # PHASE 2: Freeze Encoder + Flow; Train Factor Decoder Alone
    # ================================================================
    encoder.eval().requires_grad_(False)
    flow.eval().requires_grad_(False)
    with torch.no_grad():
        z_anchor_views = [(encoder.encode(xA, sA), "train_fp_a"), (encoder.encode(xB, sB), "train_fp_b")]
        for k in sub_keys_a:
            z_anchor_views.append((encoder.encode(real_subviews[k]["x_even"].to(DEVICE), real_subviews[k]["s_hat"].to(DEVICE)), "train_fp_a"))
        for k in sub_keys_b:
            z_anchor_views.append((encoder.encode(real_subviews[k]["x_even"].to(DEVICE), real_subviews[k]["s_hat"].to(DEVICE)), "train_fp_b"))
        z_syn_A = encoder.encode(xSynA, sSynA)
        z_syn_B = encoder.encode(xSynB, sSynB)
        z_val_f = encoder.encode(xVal, sVal)
        z_val_64 = encoder.encode(xVal64, sVal64)
        z_ho_val = encoder.encode(xHoVal, sHoVal)

    n_syn_b = len(synth_tr["alphas_by_block"][5])
    n_ho_b = len(synth_ho["alphas_by_block"][5])
    p2_epochs = 220
    opt2 = torch.optim.AdamW(decoder.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=p2_epochs, eta_min=5e-5)

    best_p2_fvu = float("inf")
    best_p2_dec, best_p2_ep = None, -1

    for ep in range(1, p2_epochs + 1):
        decoder.train()
        opt2.zero_grad(set_to_none=True)
        z_r, g_r = z_anchor_views[(ep - 1) % len(z_anchor_views)]
        z_sb, g_sb = z_anchor_views[(ep + 4) % len(z_anchor_views)]
        z_sy, g_sy = (z_syn_A, "train_fp_a") if ep % 2 == 1 else (z_syn_B, "train_fp_b")

        loss2 = xA.new_zeros(())
        for b_idx, b in enumerate(BLOCKS_8):
            fids = fids_gpu[b]
            a_t = alpha_true_gpu[b]
            s0, s1 = b_idx * n_syn_b, (b_idx + 1) * n_syn_b
            l1 = gram_fvu(decoder.forward_block(z_r[fids], b), a_t, grams_gpu[(g_r, b)], eps0_rms).mean()
            l2 = gram_fvu(decoder.forward_block(z_sb[fids], b), a_t, grams_gpu[(g_sb, b)], eps0_rms).mean()
            l3 = gram_fvu(decoder.forward_block(z_sy[s0:s1], b), syn_tr_a_gpu[b], grams_gpu[(g_sy, b)], eps0_rms).mean()
            loss2 = loss2 + (l1 + l2 + 1.0 * l3) / float(len(BLOCKS_8))
        loss2.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.0)
        opt2.step()
        sched2.step()

        if ep % 20 == 0 or ep == p2_epochs:
            decoder.eval()
            with torch.no_grad():
                fv_r, fv_64, fv_sy = [], [], []
                for b_idx, b in enumerate(BLOCKS_8):
                    fids = fids_gpu[b]
                    mV = grams_gpu[("val_b_fp", b)]
                    fv_r.append(float(gram_fvu(decoder.forward_block(z_val_f[fids], b), alpha_true_gpu[b], mV, eps0_rms).mean()))
                    fv_64.append(float(gram_fvu(decoder.forward_block(z_val_64[fids], b), alpha_true_gpu[b], mV, eps0_rms).mean()))
                    s0, s1 = b_idx * n_ho_b, (b_idx + 1) * n_ho_b
                    fv_sy.append(float(gram_fvu(decoder.forward_block(z_ho_val[s0:s1], b), syn_ho_a_gpu[b], mV, eps0_rms).mean()))
                sc2 = 0.4 * float(np.mean(fv_r)) + 0.3 * float(np.mean(fv_64)) + 0.3 * float(np.mean(fv_sy))
                if sc2 < best_p2_fvu:
                    best_p2_fvu = sc2
                    best_p2_dec = copy.deepcopy(decoder.state_dict())
                    best_p2_ep = ep

    decoder.load_state_dict(best_p2_dec)
    print(f"  [{variant_name:13s}] Phase2 FrozenEnc Dec best ep={best_p2_ep} | val_fvu={best_p2_fvu:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # ================================================================
    # PHASE 3: Joint Fine-Tuning of Encoder + Flow + Decoder (ZERO Gaussian noise!)
    # ================================================================
    encoder.requires_grad_(True)
    flow.requires_grad_(True)
    decoder.requires_grad_(True)
    p3_epochs = 200
    opt3 = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": 1.5e-4},
            {"params": flow.parameters(), "lr": 4.0e-4},
            {"params": decoder.parameters(), "lr": 6.0e-4},
        ],
        weight_decay=1e-4,
    )
    sched3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=p3_epochs, eta_min=3e-5)

    best_p3_sc = float("inf")
    best_p3_enc = copy.deepcopy(encoder.state_dict())
    best_p3_flow = copy.deepcopy(flow.state_dict())
    best_p3_dec = copy.deepcopy(decoder.state_dict())
    best_p3_ep = 0

    for ep in range(1, p3_epochs + 1):
        encoder.train()
        flow.train()
        decoder.train()
        opt3.zero_grad(set_to_none=True)

        ska = sub_keys_a[(ep - 1) % len(sub_keys_a)]
        skb = sub_keys_b[(ep - 1) % len(sub_keys_b)]
        xSa, sSa = (xA, sA) if ep % 3 == 1 else (real_subviews[ska]["x_even"].to(DEVICE), real_subviews[ska]["s_hat"].to(DEVICE))
        xSb, sSb = (xB, sB) if ep % 3 == 2 else (real_subviews[skb]["x_even"].to(DEVICE), real_subviews[skb]["s_hat"].to(DEVICE))

        zA = encoder.encode(xSa, sSa)
        zB = encoder.encode(xSb, sSb)
        zSynA = encoder.encode(xSynA, sSynA)
        zSynB = encoder.encode(xSynB, sSynB)

        l_view = encoder.dist_sq(zA, zB).mean() + 0.5 * encoder.dist_sq(zSynA, zSynB).mean()
        l_g2 = 0.5 * (g2_loss(zA, "A") + g2_loss(zB, "B"))
        l_fl = full_flow_loss(encoder.manifold_to_tangent(zA if ep % 2 == 1 else zB))

        l_func = xA.new_zeros(())
        for b_idx, b in enumerate(BLOCKS_8):
            fids = fids_gpu[b]
            a_t = alpha_true_gpu[b]
            s0, s1 = b_idx * n_syn_b, (b_idx + 1) * n_syn_b
            la = gram_fvu(decoder.forward_block(zA[fids], b), a_t, grams_gpu[("train_fp_a", b)], eps0_rms).mean()
            lb = gram_fvu(decoder.forward_block(zB[fids], b), a_t, grams_gpu[("train_fp_b", b)], eps0_rms).mean()
            ls_a = gram_fvu(decoder.forward_block(zSynA[s0:s1], b), syn_tr_a_gpu[b], grams_gpu[("train_fp_a", b)], eps0_rms).mean()
            ls_b = gram_fvu(decoder.forward_block(zSynB[s0:s1], b), syn_tr_a_gpu[b], grams_gpu[("train_fp_b", b)], eps0_rms).mean()
            l_func = l_func + (0.5 * (la + lb) + 0.5 * (ls_a + ls_b)) / float(len(BLOCKS_8))

        loss3 = l_func + 0.15 * l_view + 0.60 * l_g2 + 0.40 * l_fl
        loss3.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(flow.parameters()) + list(decoder.parameters()), 2.0
        )
        opt3.step()
        sched3.step()

        if ep % 20 == 0 or ep == p3_epochs:
            encoder.eval()
            flow.eval()
            decoder.eval()
            with torch.no_grad():
                ev_g2 = evaluate_space_split_b5_b12(encoder, comp_pack["comp_a"], comp_pack["comp_val"], sl_pack["sl_val"], catalog, layers_np, tasks_np, n_perm=0)
                fl_val = evaluate_flow_val_fvu(encoder, flow, xVal, sVal, fids_gpu, flow_va_cache)
                zv, zv64, zho = encoder.encode(xVal, sVal), encoder.encode(xVal64, sVal64), encoder.encode(xHoVal, sHoVal)
                fv_r, fv_64, fv_sy = [], [], []
                for b_idx, b in enumerate(BLOCKS_8):
                    fids = fids_gpu[b]
                    mV = grams_gpu[("val_b_fp", b)]
                    fv_r.append(float(gram_fvu(decoder.forward_block(zv[fids], b), alpha_true_gpu[b], mV, eps0_rms).mean()))
                    fv_64.append(float(gram_fvu(decoder.forward_block(zv64[fids], b), alpha_true_gpu[b], mV, eps0_rms).mean()))
                    s0, s1 = b_idx * n_ho_b, (b_idx + 1) * n_ho_b
                    fv_sy.append(float(gram_fvu(decoder.forward_block(zho[s0:s1], b), syn_ho_a_gpu[b], mV, eps0_rms).mean()))
                dec_sc = 0.4 * float(np.mean(fv_r)) + 0.3 * float(np.mean(fv_64)) + 0.3 * float(np.mean(fv_sy))
                sc3 = dec_sc + 0.25 * ev_g2["total_slate_kl"] + 0.40 * fl_val
                if sc3 < best_p3_sc:
                    best_p3_sc = sc3
                    best_p3_enc = copy.deepcopy(encoder.state_dict())
                    best_p3_flow = copy.deepcopy(flow.state_dict())
                    best_p3_dec = copy.deepcopy(decoder.state_dict())
                    best_p3_ep = ep

    print(
        f"  [{variant_name:13s}] Phase3 Joint best ep={best_p3_ep} | val_sc={best_p3_sc:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "variant_name": variant_name,
        "geometry": geometry,
        "lat_dim": lat_dim,
        "op_mode": op_mode,
        "phase1_best_ep": best_p1_ep,
        "phase1_val_score": round(best_p1_sc, 5),
        "phase2_best_ep": best_p2_ep,
        "phase2_val_dec_fvu": round(best_p2_fvu, 5),
        "phase3_best_ep": best_p3_ep,
        "phase3_val_score": round(best_p3_sc, 5),
        "phase2_frozen": {
            "encoder": {k: v.cpu() for k, v in best_p1_enc.items()},
            "flow": {k: v.cpu() for k, v in best_p1_flow.items()},
            "decoder": {k: v.cpu() for k, v in best_p2_dec.items()},
        },
        "phase3_joint": {
            "encoder": {k: v.cpu() for k, v in best_p3_enc.items()},
            "flow": {k: v.cpu() for k, v in best_p3_flow.items()},
            "decoder": {k: v.cpu() for k, v in best_p3_dec.items()},
        },
        "runtime_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def stage_flow_cache_gpu(fc: dict) -> dict:
    """Move flow transport cache tensors onto GPU once to avoid repeated PCIe transfers across epochs."""
    staged = {}
    for k, td in fc["trans_data"].items():
        staged[k] = {
            "src_local_pos": td["src_local_pos"].to(DEVICE),
            "dst_local_pos": td["dst_local_pos"].to(DEVICE),
            "T_Y": td["T_Y"].half().to(DEVICE),
            "r_dst": td["r_dst"].float().to(DEVICE),
            "tau_dst": td["tau_dst"].float().to(DEVICE),
            "scale_dst": td["scale_dst"].float().to(DEVICE),
            "pre_cf": td["pre_cf"].half().to(DEVICE),
            "dpre_true": td["dpre_true"].half().to(DEVICE),
            "da_true": td["da_true"].half().to(DEVICE),
            "m_u": td["m_u"].bool().to(DEVICE),
        }
    return {"trans_data": staged, "n_tok": fc["n_tok"]}


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    check_disk_budget("/root/autodl-tmp")
    check_disk_budget("/tmp")

    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step1_rep = json.loads((REPORTS_DIR / "step1_v83_microbasis_dataset_report.json").read_text())
    step2_rep = json.loads((REPORTS_DIR / "step2_v83_direct_upper_bound_report.json").read_text())
    op_mode = str(step2_rep["winning_op_mode_on_val_b_fp"])
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    phys = torch.load(B512_CACHE_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(B512_CACHE_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    g2_ckpt = torch.load(B512_ARTIFACTS_DIR / "g2_space_models_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    ds_pack = torch.load(V83_CACHE_DIR / "v83_paired_dataset.pt", map_location="cpu", weights_only=False)

    catalog = mb_pack["catalog"]
    eps0_rms = float(mb_pack["eps0_rms"])
    eps0_s = float(mb_pack["eps0_s"])
    bases = g2_ckpt["bases"]
    w_inter = g2_ckpt["w_inter"]
    layers_np = np.array([it["layer"] for it in catalog], dtype=np.int64)
    tasks_np = np.array([it["task_idx"] for it in catalog], dtype=np.int64)

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    # Precompute/load Flow linearized transport caches (train_fp_a & val_b_fp ONLY; audit3_int built in Step 4)
    flow_cache_path = V83_CACHE_DIR / "v83_flow_transport_train_val.pt"
    if flow_cache_path.exists():
        fl_pack = torch.load(flow_cache_path, map_location="cpu", weights_only=False)
        flow_tr_cache, flow_va_cache = fl_pack["train"], fl_pack["val"]
    else:
        flow_tr_cache = build_flow_transport_cache_for_split(
            "train_fp_a", 12, 3030, wrapper, experts, probe, probes, phys, catalog, mb_pack["micro"]
        )
        flow_va_cache = build_flow_transport_cache_for_split(
            "val_b_fp", 8, 3031, wrapper, experts, probe, probes, phys, catalog, mb_pack["micro"]
        )
        atomic_save({"train": flow_tr_cache, "val": flow_va_cache}, flow_cache_path)
    flow_tr_cache = stage_flow_cache_gpu(flow_tr_cache)
    flow_va_cache = stage_flow_cache_gpu(flow_va_cache)

    comp_a = compute_split_fingerprints_and_affinities_b5_b12("train_fp_a", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_b = compute_split_fingerprints_and_affinities_b5_b12("train_fp_b", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_val = compute_split_fingerprints_and_affinities_b5_b12("val_b_fp", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    sl_a = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_a, layers_np, w_inter, seed=2026, use_pure_ref_positives=False)
    sl_b = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_b, layers_np, w_inter, seed=2027, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=False)
    sl_val = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_val, layers_np, w_inter, seed=2028, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=True)

    comp_pack = {"comp_a": comp_a, "comp_b": comp_b, "comp_val": comp_val}
    sl_pack = {"sl_a": sl_a, "sl_b": sl_b, "sl_val": sl_val}

    print(f"\n[V8.3 Step 3] Training 3 Geometry/Dim Variants (op_mode={op_mode}, ZERO Gaussian noise)...", flush=True)
    variants = {}
    for vname, geom, dim in (("lorentz_64d", "lorentz", 64), ("lorentz_32d", "lorentz", 32), ("euclidean_64d", "euclidean", 64)):
        variants[vname] = train_variant(
            vname, geom, dim, op_mode, fp_ab, ds_pack, mb_pack, comp_pack, sl_pack,
            flow_tr_cache, flow_va_cache, catalog, layers_np, tasks_np, seed=2026,
        )

    atomic_save({"op_mode": op_mode, "variants": variants}, ARTIFACTS_DIR / "v83_models.pt")

    summary_rows = {
        k: {sk: v[sk] for sk in ("geometry", "lat_dim", "op_mode", "phase1_best_ep", "phase1_val_score", "phase2_best_ep", "phase2_val_dec_fvu", "phase3_best_ep", "phase3_val_score", "runtime_sec")}
        for k, v in variants.items()
    }
    prov = compute_transitive_stage_provenance(
        "Step3_V83_G2_Flow_And_Factor_Decoder",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "step2_upstream_H_unified": step2_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"op_mode": op_mode, "variants": ["lorentz_64d", "lorentz_32d", "euclidean_64d"], "latent_gaussian_noise": "REMOVED"},
    )
    atomic_json({"op_mode": op_mode, "variants_val_summary": summary_rows, "provenance": prov, "runtime_sec": round(time.time() - t0, 2)}, REPORTS_DIR / "step3_v83_training_summary.json")
    print(f"[V8.3 Step 3] COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
