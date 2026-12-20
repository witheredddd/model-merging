"""P0 + P1 Code Audit Fixes & Controlled Diagnostic Suite for stage2_vmf_distill (B10).

Separates every failure mode identified in the e95a7ce audit:
  P0.1  Exact circular 1D Wasserstein-1 (SSW) vs legacy buggy median-shift counterexamples
  P0.2  Native RW distillation collapse autopsy + 5-rung sanity ladder (1->1, 2->2, 4->4, 2->1 dup, 4->2)
  P0.3  Data fidelity audit: BF16 vs FP32 cache, ||Delta||_F vs pos_norm>0.05, Public-Insert vs Native-Ablation
  P1.A  Free trainable z_k in S^63 (no Encoder) comparing Old-6Mode-U0Approx vs Native1-256D vs Native1-768D
  P1.B  32-primitive Encoder + Native1-768D-RealB deterministic learning test
  P1.C  Full 768/128 split: Deterministic center z=mu_k vs FP32-kappa stochastic vMF + true-function corr baseline
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
from torch.nn import functional as F

from ..common.model_io import get_vision_encoder_layers, load_frozen_base_bundle, load_hf_task_splits
from ..common.native_ops import atomic_write_json, configure_precision, quick_gelu_exact
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .models import FunctionalPredictor, _MAB, _SAB
from .probe_cache import (
    PROBE_LAYER_IDX,
    TARGET_LAYER_IDX,
    _capture_b10_hb,
    _stratified_quantile_pick,
    compute_group_functional_delta,
)
from .vmf import (
    run_circular_w1_counterexample_tests,
    ssw_distance_matrix,
    ssw_preproject,
    vmf_kl_divergence,
    vmf_rsample,
    vmf_sample,
)


# ---------------------------------------------------------------------------
# Clean FP32 Native-Form Models for P1 Isolation
# ---------------------------------------------------------------------------

class Native1Predictor(nn.Module):
    """Exact 1-mode native RW predictor G(H_q, B_q, z) -> Delta_hat [N, 197, 768] using REAL PyTorch LayerNorm.

    Zero token bypass, zero cross-token attention, zero separate amplitude fudge head.
    """

    def __init__(
        self,
        ln11_weight: torch.Tensor,
        ln11_bias: torch.Tensor,
        ln11_eps: float = 1e-5,
        d_model: int = 768,
        sphere_dim: int = 64,
        hidden_dim: int = 512,
        write_basis_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln11_eps = float(ln11_eps)
        self.write_basis_dim = None if write_basis_dim is None else int(write_basis_dim)
        self.register_buffer('ln11_weight', ln11_weight.detach().float().clone())
        self.register_buffer('ln11_bias', ln11_bias.detach().float().clone())

        self.z_trunk = nn.Sequential(
            nn.Linear(sphere_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.r_head = nn.Linear(hidden_dim, d_model)
        self.b_head = nn.Linear(hidden_dim, 1)
        if self.write_basis_dim is None:
            self.w_head = nn.Linear(hidden_dim, d_model)
            self.w_basis = None
        else:
            self.w_head = nn.Linear(hidden_dim, self.write_basis_dim)
            self.w_basis = nn.Linear(self.write_basis_dim, d_model, bias=False)

        # Gentle initialization near realistic B10 RW magnitudes (~0.02-0.05 per coord)
        nn.init.normal_(self.r_head.weight, std=0.02)
        nn.init.zeros_(self.r_head.bias)
        nn.init.constant_(self.b_head.bias, -0.5)
        nn.init.normal_(self.w_head.weight, std=0.02)
        nn.init.zeros_(self.w_head.bias)

    def forward(self, h_q: torch.Tensor, b_q: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        zf = self.z_trunk(z.float())
        r_hat = self.r_head(zf)  # [N, 768]
        b_hat = self.b_head(zf).squeeze(-1)  # [N]
        w_low = self.w_head(zf)
        w_hat = w_low if self.w_basis is None else self.w_basis(w_low)  # [N, 768]

        pre = torch.einsum('ntd,nd->nt', h_q.float(), r_hat) + b_hat.unsqueeze(1)
        act = quick_gelu_exact(pre)
        f_hat = act.unsqueeze(-1) * w_hat.unsqueeze(1)  # [N, 197, 768]
        b_f = b_q.float()
        u0 = F.layer_norm(b_f, (self.d_model,), self.ln11_weight, self.ln11_bias, self.ln11_eps)
        u1 = F.layer_norm(b_f + f_hat, (self.d_model,), self.ln11_weight, self.ln11_bias, self.ln11_eps)
        return u1 - u0


class CleanDeltaEncoder(nn.Module):
    """Pre-LN scale-aware encoder E(H, B, Delta) -> e [N, 512] in FP32.

    Recovers exact pre-LN normalized perturbation scale d_pre = (Delta / gamma_LN) * sigma_B
    directly from known B, preserving true 768D write orientation & read-trigger tokens.
    """

    def __init__(
        self,
        ln11_weight: torch.Tensor,
        ln11_eps: float = 1e-5,
        d_model: int = 768,
        attn_dim: int = 128,
        num_heads: int = 4,
        num_queries: int = 4,
        embed_dim: int = 512,
    ) -> None:
        super().__init__()
        self.ln11_eps = float(ln11_eps)
        self.register_buffer('ln11_weight', ln11_weight.detach().float().clamp_min(1e-6).clone())
        self.ph = nn.Sequential(nn.Linear(d_model, attn_dim), nn.LayerNorm(attn_dim))
        self.pd = nn.Linear(d_model, attn_dim, bias=False)  # No per-token LN so token norms stay faithful
        self.pw_full = nn.Linear(d_model, 256, bias=False)
        self.pr_full = nn.Linear(d_model, 256, bias=False)
        self.pmeta = nn.Linear(3, attn_dim)
        self.tok_fuse = nn.Sequential(
            nn.Linear(attn_dim * 4, attn_dim * 2),
            nn.GELU(),
            nn.Linear(attn_dim * 2, attn_dim),
        )
        self.queries = nn.Parameter(torch.randn(1, num_queries, attn_dim) * 0.2)
        self.cross = _MAB(attn_dim, num_heads=num_heads, dropout=0.0, skip_q=False)
        self.q_sab = _SAB(attn_dim, num_heads=num_heads, dropout=0.0)
        self.e_head = nn.Sequential(
            nn.Linear(num_queries * attn_dim + 256 + 256 + 1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, h_in: torch.Tensor, b_in: torch.Tensor, delta_in: torch.Tensor) -> torch.Tensor:
        N, T, D = delta_in.shape
        hf = h_in.float()
        bf = b_in.float()
        df = delta_in.float()

        # Recover exact pre-LN scale factor sigma_B from real B
        sigma_b = torch.sqrt(bf.var(dim=-1, unbiased=False, keepdim=True) + self.ln11_eps)  # [N, T, 1]
        d_pre = (df / self.ln11_weight) * sigma_b  # proportional to f_k(H) - mean(f_k(H))
        d_norm = df.flatten(1).norm(p=2, dim=1, keepdim=True).clamp_min(1e-6)  # [N, 1]
        log_s = torch.log(d_norm.squeeze(1))  # [N]
        rho = df.norm(p=2, dim=-1, keepdim=True) / d_norm.unsqueeze(-1)  # [N, T, 1], sum rho^2 = 1
        d_scaled = (d_pre / (d_pre.flatten(1).norm(p=2, dim=1, keepdim=True).unsqueeze(-1) + 1e-6)) * math.sqrt(float(T * D))

        # Full-resolution energy-weighted write & trigger summaries (preserves sign & 768D orientation!)
        w_dom = F.softmax(4.0 * torch.log(rho.squeeze(-1) + 1e-4), dim=-1).unsqueeze(-1)  # [N, T, 1]
        # Top-token sign orientation: check sign of dot with dominant token vector
        w_raw = (w_dom * d_scaled).sum(dim=1)  # [N, 768]
        # Token trigger contrast: (active tokens) - (mean token)
        h_cent = hf - hf.mean(dim=1, keepdim=True)
        r_raw = (w_dom * h_cent).sum(dim=1)  # [N, 768]

        fh = self.ph(h_cent)
        fd = self.pd(d_scaled)
        is_cls = torch.zeros((N, T, 1), device=hf.device, dtype=torch.float32)
        is_cls[:, 0, 0] = 1.0
        meta = torch.cat([rho * math.sqrt(float(T)), torch.log1p(float(T) * rho.square()), is_cls], dim=-1)
        fm = self.pmeta(meta)
        tok = self.tok_fuse(torch.cat([fh * fd, fh, fd, fm], dim=-1))

        eb = (2.5 * torch.log(rho.squeeze(-1) * math.sqrt(float(T)) + 1e-3))[:, None, None, :]
        q = self.queries.expand(N, -1, -1)
        q = self.cross(q, tok, attn_bias=eb)
        q = self.q_sab(q)

        flat = torch.cat([
            q.reshape(N, -1),
            self.pw_full(w_raw),
            self.pr_full(r_raw),
            log_s.unsqueeze(-1),
        ], dim=-1)
        return self.e_head(flat)


class FP32SetEncoder(nn.Module):
    """Pure-FP32 Set Transformer mapping {e_{k,i}} -> (mu in S^63, kappa > 0) with NO BF16 quantization."""

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        num_heads: int = 4,
        sphere_dim: int = 64,
        kappa_min: float = 5.0,
        kappa_max: float = 4000.0,
    ) -> None:
        super().__init__()
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)
        self.in_proj = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.sab = _SAB(hidden_dim, num_heads=num_heads, dropout=0.0)
        self.mu_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, 256),
            nn.GELU(),
            nn.Linear(256, sphere_dim, bias=False),
        )
        self.mu_bn = nn.BatchNorm1d(sphere_dim, affine=False, momentum=0.05)
        self.kappa_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # Initialize kappa ~ 250 (A_64(250) ~ 0.88: crisp yet genuinely stochastic)
        nn.init.constant_(self.kappa_head[-1].bias, 245.0)

    def forward(self, e_set: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = int(e_set.shape[0])
        h = self.in_proj(e_set.float())
        h = self.sab(h)
        h_mean = h.mean(dim=1)
        h_std = h.std(dim=1, unbiased=False)
        h_cat = torch.cat([h_mean, h_std], dim=-1)
        raw_mu = self.mu_mlp(h_cat)
        if (not self.training) or (B > 1):
            raw_mu = self.mu_bn(raw_mu)
        mu = F.normalize(raw_mu, p=2, dim=-1, eps=1e-8)
        kappa = (F.softplus(self.kappa_head(h_cat).squeeze(-1)) + self.kappa_min).clamp(self.kappa_min, self.kappa_max)
        return mu, kappa


def _rel_pred_loss(d_hat: torch.Tensor, d_true: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """V1 audit Section 7 Step 2 loss: ||D_hat - D||_F^2 / (||D||_F^2 + eps)."""
    dh = d_hat.float().flatten(1)
    dt = d_true.float().flatten(1)
    num = (dh - dt).square().sum(dim=1)
    den = dt.square().sum(dim=1).clamp_min(1e-6)
    rel = num / den
    cos = F.cosine_similarity(dh, dt, dim=-1, eps=1e-8)
    return rel.mean(), rel.detach(), cos.detach()


def _delta_batch_fp32(
    H_src: torch.Tensor,
    B_src: torch.Tensor,
    r_all: torch.Tensor,
    b1_all: torch.Tensor,
    w_all: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
    img_idx: torch.Tensor,
    atom_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    H32 = H_src.index_select(0, img_idx).float()
    B32 = B_src.index_select(0, img_idx).float()
    rk = r_all.index_select(0, atom_idx)
    bk = b1_all.index_select(0, atom_idx)
    wk = w_all.index_select(0, atom_idx)
    ak = quick_gelu_exact(torch.einsum('btd,bd->bt', H32, rk) + bk.unsqueeze(1))
    eff = ak.unsqueeze(-1) * wk.unsqueeze(1)
    u0 = F.layer_norm(B32, (768,), ln_w, ln_b, ln_eps)
    u1 = F.layer_norm(B32 + eff, (768,), ln_w, ln_b, ln_eps)
    D = u1 - u0
    s = D.flatten(1).norm(p=2, dim=1)
    return H32, B32, D, s


# ---------------------------------------------------------------------------
# P0.2 Instrumented Distillation Telemetry & 5-Rung Sanity Ladder
# ---------------------------------------------------------------------------

def _distill_with_telemetry(
    H_fit: torch.Tensor, B_fit: torch.Tensor,
    H_te: torch.Tensor, B_te: torch.Tensor,
    r_tea: torch.Tensor, b_tea: torch.Tensor, w_tea: torch.Tensor,
    r_init: torch.Tensor, b_init: torch.Tensor, w_init: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, ln_eps: float,
    *,
    active_thr: float = 0.05,
    steps: int = 250,
    lr: float = 1e-3,
    batch_size: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, object]:
    dev = H_fit.device
    torch.manual_seed(seed)
    with torch.no_grad():
        D_tea_fit, _, _ = compute_group_functional_delta(H_fit, B_fit, r_tea, b_tea, w_tea, ln_w, ln_b, ln_eps)
        D_tea_te, _, _ = compute_group_functional_delta(H_te, B_te, r_tea, b_tea, w_tea, ln_w, ln_b, ln_eps)
        e_tea_fit = D_tea_fit.flatten(1).square().sum(dim=1).mean().clamp_min(1e-8)
        tea_sq_te = D_tea_te.flatten(1).square().sum(dim=1)
        a_te_pos = F.relu(quick_gelu_exact(F.linear(H_te, r_tea, b_tea))).norm(dim=1)
        act_m = (a_te_pos > active_thr).any(dim=1)
        sil_m = ~act_m

    r_s = nn.Parameter(r_init.clone())
    b_s = nn.Parameter(b_init.clone())
    w_s = nn.Parameter(w_init.clone())

    def _eval_snap():
        with torch.no_grad():
            Ds, _, _ = compute_group_functional_delta(H_te, B_te, r_s, b_s, w_s, ln_w, ln_b, ln_eps)
            err_sq = (Ds - D_tea_te).flatten(1).square().sum(dim=1)
            stu_sq = Ds.flatten(1).square().sum(dim=1)
            rel_all = float(err_sq.sum() / tea_sq_te.sum().clamp_min(1e-8))
            rel_act = float(err_sq[act_m].sum() / tea_sq_te[act_m].sum().clamp_min(1e-8)) if bool(act_m.any()) else rel_all
            cos_act = float(F.cosine_similarity(Ds[act_m].flatten(1), D_tea_te[act_m].flatten(1), dim=-1, eps=1e-8).mean()) if bool(act_m.any()) else 0.0
            e_ratio = float(stu_sq.sum() / tea_sq_te.sum().clamp_min(1e-8))
            gate_pos = float((F.linear(H_te, r_s, b_s) > 0).float().mean())
            misfire = (
                float(stu_sq[sil_m].mean() / tea_sq_te[act_m].mean().clamp_min(1e-8))
                if (bool(sil_m.any()) and bool(act_m.any()))
                else None
            )
            return {
                'rel_err_all': rel_all, 'rel_err_active': rel_act, 'cos_active': cos_act,
                'energy_ratio': e_ratio, 'gate_pos_frac': gate_pos, 'silent_misfire_ratio': misfire,
            }

    snap_init = _eval_snap()
    snap_step1 = snap_init
    if steps > 0:
        opt = torch.optim.Adam([r_s, b_s, w_s], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
        for st in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            if batch_size is None or batch_size >= H_fit.shape[0]:
                idx = slice(None)
            else:
                idx = torch.randint(0, H_fit.shape[0], (batch_size,), device=dev)
            D_stu, _, _ = compute_group_functional_delta(H_fit[idx], B_fit[idx], r_s, b_s, w_s, ln_w, ln_b, ln_eps)
            loss = (D_stu - D_tea_fit[idx]).flatten(1).square().sum(dim=1).mean() / e_tea_fit
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r_s, b_s, w_s], 2.0)
            opt.step()
            sched.step()
            if st == 1:
                snap_step1 = _eval_snap()

    snap_final = _eval_snap()
    with torch.no_grad():
        r_drift = float((r_s - r_init).norm() / r_init.norm().clamp_min(1e-8))
        w_drift = float((w_s - w_init).norm() / w_init.norm().clamp_min(1e-8))

    return {
        'test_active_count': int(act_m.sum().item()),
        'test_silent_count': int(sil_m.sum().item()),
        'init': snap_init,
        'step1': snap_step1,
        'final': snap_final,
        'r_rel_drift': r_drift,
        'w_rel_drift': w_drift,
    }


def _agg_distill(runs: List[Dict[str, object]]) -> Dict[str, object]:
    misfires = [r['final']['silent_misfire_ratio'] for r in runs if r['final']['silent_misfire_ratio'] is not None]
    return {
        'n_groups': len(runs),
        'init_rel_err': round(float(np.mean([r['init']['rel_err_active'] for r in runs])), 6),
        'step1_rel_err': round(float(np.mean([r['step1']['rel_err_active'] for r in runs])), 6),
        'final_rel_err': round(float(np.mean([r['final']['rel_err_active'] for r in runs])), 6),
        'init_cos': round(float(np.mean([r['init']['cos_active'] for r in runs])), 5),
        'step1_cos': round(float(np.mean([r['step1']['cos_active'] for r in runs])), 5),
        'final_cos': round(float(np.mean([r['final']['cos_active'] for r in runs])), 5),
        'init_energy_ratio': round(float(np.mean([r['init']['energy_ratio'] for r in runs])), 5),
        'step1_energy_ratio': round(float(np.mean([r['step1']['energy_ratio'] for r in runs])), 5),
        'final_energy_ratio': round(float(np.mean([r['final']['energy_ratio'] for r in runs])), 5),
        'init_gate_pos_frac': round(float(np.mean([r['init']['gate_pos_frac'] for r in runs])), 4),
        'step1_gate_pos_frac': round(float(np.mean([r['step1']['gate_pos_frac'] for r in runs])), 4),
        'final_gate_pos_frac': round(float(np.mean([r['final']['gate_pos_frac'] for r in runs])), 4),
        'r_rel_drift': round(float(np.mean([r['r_rel_drift'] for r in runs])), 4),
        'w_rel_drift': round(float(np.mean([r['w_rel_drift'] for r in runs])), 4),
        'n_groups_with_silent_imgs': len(misfires),
        'final_silent_misfire_mean': round(float(np.mean(misfires)), 5) if misfires else None,
    }


def _run_p0_2_distillation_sanity(
    H_fit: torch.Tensor, B_fit: torch.Tensor,
    H_te: torch.Tensor, B_te: torch.Tensor,
    r_all: torch.Tensor, b1_all: torch.Tensor, w_all: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, ln_eps: float,
    sel_ids: np.ndarray,
    seed: int = 42,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed + 77)
    dev = r_all.device

    def _get_rw(ids: Sequence[int]):
        t = torch.tensor(list(ids), dtype=torch.long, device=dev)
        return r_all.index_select(0, t), b1_all.index_select(0, t), w_all.index_select(0, t)

    def _top_k_init(r_t, b_t, w_t, k: int, scale: float = 1.0):
        with torch.no_grad():
            es = []
            for i in range(r_t.shape[0]):
                di, _, _ = compute_group_functional_delta(H_fit[:32], B_fit[:32], r_t[i:i+1], b_t[i:i+1], w_t[i:i+1], ln_w, ln_b, ln_eps)
                es.append(float(di.square().sum()))
            idx = np.argsort(es)[::-1][:k].copy()
        return r_t[idx], b_t[idx], w_t[idx] * scale

    # Autopsy: old lr=1.5e-2 (mini-batch 32, scale_init=sqrt(2)) vs fixed lr=1e-3 (full batch, scale_init=1.0)
    autopsy_old, autopsy_fix = [], []
    for gi in range(6):
        g_ids = rng.choice(sel_ids, size=4, replace=False).tolist()
        rt, bt, wt = _get_rw(g_ids)
        ri_old, bi_old, wi_old = _top_k_init(rt, bt, wt, 2, scale=math.sqrt(2.0))
        ri_fix, bi_fix, wi_fix = _top_k_init(rt, bt, wt, 2, scale=1.0)
        autopsy_old.append(_distill_with_telemetry(H_fit, B_fit, H_te, B_te, rt, bt, wt, ri_old, bi_old, wi_old, ln_w, ln_b, ln_eps, steps=200, lr=1.5e-2, batch_size=32, seed=seed + gi))
        autopsy_fix.append(_distill_with_telemetry(H_fit, B_fit, H_te, B_te, rt, bt, wt, ri_fix, bi_fix, wi_fix, ln_w, ln_b, ln_eps, steps=300, lr=1e-3, batch_size=None, seed=seed + gi))

    # 5-Rung Sanity Ladder (12 groups each, full-batch lr=1e-3)
    ladder: Dict[str, object] = {}
    for k_id in (1, 2, 4):
        runs_exact = []
        for gi in range(12):
            g_ids = rng.choice(sel_ids, size=k_id, replace=False).tolist()
            rt, bt, wt = _get_rw(g_ids)
            runs_exact.append(_distill_with_telemetry(H_fit, B_fit, H_te, B_te, rt, bt, wt, rt, bt, wt, ln_w, ln_b, ln_eps, steps=50, lr=1e-3, batch_size=None, seed=seed + gi))
        ladder[f'identity_{k_id}_to_{k_id}'] = _agg_distill(runs_exact)

    # 1 -> 1 noisy init recovery (+20% perturbation)
    runs_1rec = []
    for gi in range(12):
        g_ids = rng.choice(sel_ids, size=1, replace=False).tolist()
        rt, bt, wt = _get_rw(g_ids)
        torch.manual_seed(seed + 500 + gi)
        rn = rt + 0.20 * rt.norm() * F.normalize(torch.randn_like(rt), dim=-1)
        wn = wt + 0.20 * wt.norm() * F.normalize(torch.randn_like(wt), dim=-1)
        runs_1rec.append(_distill_with_telemetry(H_fit, B_fit, H_te, B_te, rt, bt, wt, rn, bt, wn, ln_w, ln_b, ln_eps, steps=250, lr=1e-3, batch_size=None, seed=seed + gi))
    ladder['recovery_1_to_1_noisy20pct'] = _agg_distill(runs_1rec)

    # 2 -> 1 duplicate identical primitive (exact merge w_init=2*w AND optimization recovery w_init=1*w)
    runs_dup_exact, runs_dup_opt = [], []
    for gi in range(12):
        aid = int(rng.choice(sel_ids))
        rt, bt, wt = _get_rw([aid, aid])
        runs_dup_exact.append(_distill_with_telemetry(H_fit, B_fit, H_te, B_te, rt, bt, wt, rt[:1], bt[:1], 2.0 * wt[:1], ln_w, ln_b, ln_eps, steps=50, lr=1e-3, batch_size=None, seed=seed + gi))
        runs_dup_opt.append(_distill_with_telemetry(H_fit, B_fit, H_te, B_te, rt, bt, wt, rt[:1], bt[:1], 1.0 * wt[:1], ln_w, ln_b, ln_eps, steps=250, lr=1e-3, batch_size=None, seed=seed + gi))
    ladder['duplicate_2_to_1_exact_merge'] = _agg_distill(runs_dup_exact)
    ladder['duplicate_2_to_1_opt_recovery'] = _agg_distill(runs_dup_opt)

    # 4 -> 2 real primitives: Signed Raw-RW neighbors (NO .abs()!) vs Random 4-groups
    sel_t = torch.from_numpy(sel_ids).to(dev)
    rn_sel = F.normalize(r_all.index_select(0, sel_t), dim=-1)
    wn_sel = F.normalize(w_all.index_select(0, sel_t), dim=-1)
    rw_signed_sim = (0.5 * ((rn_sel @ rn_sel.T) + (wn_sel @ wn_sel.T))).cpu().numpy()
    np.fill_diagonal(rw_signed_sim, -1e9)
    runs_signed_rw, runs_rand = [], []
    seed_list = rng.choice(len(sel_ids), size=12, replace=False)
    for gi, sp in enumerate(seed_list):
        top3 = np.argsort(rw_signed_sim[sp])[::-1][:3].tolist()
        g_rw = [int(sel_ids[sp])] + [int(sel_ids[j]) for j in top3]
        g_rd = rng.choice(sel_ids, size=4, replace=False).tolist()
        for arr, g_ids in ((runs_signed_rw, g_rw), (runs_rand, g_rd)):
            rt, bt, wt = _get_rw(g_ids)
            ri, bi, wi = _top_k_init(rt, bt, wt, 2, scale=1.0)
            arr.append(_distill_with_telemetry(H_fit, B_fit, H_te, B_te, rt, bt, wt, ri, bi, wi, ln_w, ln_b, ln_eps, steps=300, lr=1e-3, batch_size=None, seed=seed + gi))
    ladder['real_4_to_2_signed_raw_rw'] = _agg_distill(runs_signed_rw)
    ladder['real_4_to_2_random'] = _agg_distill(runs_rand)

    return {
        'autopsy_old_lr15e3_mb32': _agg_distill(autopsy_old),
        'autopsy_fixed_lr1e3_fullbatch': _agg_distill(autopsy_fix),
        'sanity_ladder': ladder,
    }


# ---------------------------------------------------------------------------
# P0.3 Data & Public-Insertion vs Native-Ablation Consistency Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def _capture_hb_fp32(vision_model: nn.Module, pixels_cpu: torch.Tensor, device: torch.device, batch_size: int = 64):
    elayers = get_vision_encoder_layers(vision_model)
    Hs, Bs = [], []
    for ch in pixels_cpu.split(batch_size):
        buf: Dict[str, torch.Tensor] = {}
        h1 = elayers[TARGET_LAYER_IDX].layer_norm2.register_forward_hook(lambda _m, _i, o: buf.__setitem__('H', o.detach().float().cpu()))
        h2 = elayers[TARGET_LAYER_IDX].register_forward_hook(lambda _m, _i, o: buf.__setitem__('B', (o[0] if isinstance(o, tuple) else o).detach().float().cpu()))
        try:
            vision_model(pixel_values=ch.to(device=device, dtype=torch.float32))
        finally:
            h1.remove(); h2.remove()
        Hs.append(buf['H']); Bs.append(buf['B'])
    return torch.cat(Hs, dim=0).contiguous(), torch.cat(Bs, dim=0).contiguous()


@torch.no_grad()
def _audit_pub_vs_native_expert(
    H_pub: torch.Tensor, B_pub: torch.Tensor,
    H_nat: torch.Tensor, B_nat: torch.Tensor,
    r_all: torch.Tensor, b1_all: torch.Tensor, w_all: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, ln_eps: float,
    atom_ids: np.ndarray,
    device: torch.device,
) -> Dict[str, object]:
    """Compare Public-Insertion Delta vs Native-Expert-Ablation Delta on identical images."""
    n_img = int(H_pub.shape[0])
    n_at = int(len(atom_ids))
    Hp = H_pub.to(device); Bp = B_pub.to(device)
    Hn = H_nat.to(device); Bn = B_nat.to(device)
    u0_p = F.layer_norm(Bp, (768,), ln_w, ln_b, ln_eps)
    u0_n = F.layer_norm(Bn, (768,), ln_w, ln_b, ln_eps)

    cos_all, s_p_all, s_n_all, w_cos_all = [], [], [], []
    # Also sample 32 atoms x 16 images for pairwise inter-primitive similarity correlation
    n_pw_at = min(32, n_at)
    n_pw_im = min(16, n_img)
    pw_pub_vecs, pw_nat_vecs = [], []

    for idx_a, aid in enumerate(atom_ids):
        ai = int(aid)
        rk = r_all[ai:ai+1]; bk = b1_all[ai:ai+1]; wk = w_all[ai:ai+1]
        ap = quick_gelu_exact(F.linear(Hp, rk, bk))  # [I, 197, 1]
        an = quick_gelu_exact(F.linear(Hn, rk, bk))
        # Public insertion: LN(B_pub + f_k(H_pub)) - LN(B_pub)
        dp = F.layer_norm(Bp + ap * wk.unsqueeze(1), (768,), ln_w, ln_b, ln_eps) - u0_p
        # Native ablation: LN(B_nat) - LN(B_nat - f_k(H_nat))
        dn = u0_n - F.layer_norm(Bn - an * wk.unsqueeze(1), (768,), ln_w, ln_b, ln_eps)
        sp = dp.flatten(1).norm(p=2, dim=1)
        sn = dn.flatten(1).norm(p=2, dim=1)
        cf = F.cosine_similarity(dp.flatten(1), dn.flatten(1), dim=-1, eps=1e-8)
        cos_all.append(cf.cpu()); s_p_all.append(sp.cpu()); s_n_all.append(sn.cpu())
        if idx_a < n_pw_at:
            pw_pub_vecs.append(F.normalize(dp[:n_pw_im].reshape(-1), dim=0, eps=1e-8))
            pw_nat_vecs.append(F.normalize(dn[:n_pw_im].reshape(-1), dim=0, eps=1e-8))

    cf_np = torch.cat(cos_all).numpy()
    sp_np = torch.cat(s_p_all).numpy()
    sn_np = torch.cat(s_n_all).numpy()
    act_m = sn_np >= 0.25
    q75 = float(np.quantile(sn_np, 0.75))
    strong_m = sn_np >= q75
    log_sr = float(pearsonr(np.log(sp_np + 1e-6), np.log(sn_np + 1e-6))[0])
    log_ssp = float(spearmanr(np.log(sp_np + 1e-6), np.log(sn_np + 1e-6))[0])

    Vp = torch.stack(pw_pub_vecs, dim=0); Vn = torch.stack(pw_nat_vecs, dim=0)
    Cp = (Vp @ Vp.T).cpu().numpy(); Cn = (Vn @ Vn.T).cpu().numpy()
    iu = np.triu_indices(n_pw_at, k=1)
    pw_pr = float(pearsonr(Cp[iu], Cn[iu])[0])
    pw_sr = float(spearmanr(Cp[iu], Cn[iu])[0])
    return {
        'n_atoms': n_at, 'n_images': n_img, 'n_pairs': int(len(cf_np)),
        'cos_F_mean_all': round(float(cf_np.mean()), 4),
        'cos_F_median_all': round(float(np.median(cf_np)), 4),
        'cos_F_mean_native_s_ge_025': round(float(cf_np[act_m].mean()), 4) if act_m.any() else None,
        'cos_F_mean_native_top25pct': round(float(cf_np[strong_m].mean()), 4),
        'native_s_ge_025_frac': round(float(act_m.mean()), 4),
        's_pub_median': round(float(np.median(sp_np)), 4),
        's_nat_median': round(float(np.median(sn_np)), 4),
        'log_s_pearson_r': round(log_sr, 4),
        'log_s_spearman_rho': round(log_ssp, 4),
        'pairwise_inter_atom_sim_pearson_r': round(pw_pr, 4),
        'pairwise_inter_atom_sim_spearman_rho': round(pw_sr, 4),
    }


@torch.no_grad()
def _compute_effect_norm_matrix(
    H_gpu: torch.Tensor, B_gpu: torch.Tensor,
    r_sel: torch.Tensor, b1_sel: torch.Tensor, w_sel: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, ln_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 [N_img, N_sel] matrices of ||Delta_k(x)||_F and ||ReLU(a_k(x))||_2."""
    n_img = int(H_gpu.shape[0])
    n_at = int(r_sel.shape[0])
    s_mat = torch.empty((n_img, n_at), dtype=torch.float32)
    pos_mat = torch.empty((n_img, n_at), dtype=torch.float32)
    chunk_i = 16
    for i0 in range(0, n_img, chunk_i):
        i1 = min(n_img, i0 + chunk_i)
        Hi = H_gpu[i0:i1].float()  # [ci, 197, 768]
        Bi = B_gpu[i0:i1].float()
        u0 = F.layer_norm(Bi, (768,), ln_w, ln_b, ln_eps)
        pre_all = F.linear(Hi, r_sel, b1_sel)  # [ci, 197, n_at]
        act_all = quick_gelu_exact(pre_all)
        pos_mat[i0:i1] = F.relu(act_all).norm(dim=1).cpu()
        # Exact LN11 delta norm per atom in atom chunks of 64
        for a0 in range(0, n_at, 64):
            a1 = min(n_at, a0 + 64)
            # act_sub: [ci, 197, ca], w_sub: [ca, 768] -> broadcast safely per single atom loop in GPU
            for ai in range(a0, a1):
                eff = act_all[:, :, ai:ai+1] * w_sel[ai][None, None, :]
                du = F.layer_norm(Bi + eff, (768,), ln_w, ln_b, ln_eps) - u0
                s_mat[i0:i1, ai] = du.flatten(1).norm(p=2, dim=1).cpu()
    return s_mat, pos_mat


# ---------------------------------------------------------------------------
# P1 Controlled Isolation Experiments
# ---------------------------------------------------------------------------

def _eval_predictor_on_free_z(
    pred: nn.Module, z_all: torch.Tensor, is_old_u0: bool,
    H_te: torch.Tensor, B_te: torch.Tensor,
    r_all: torch.Tensor, b1_all: torch.Tensor, w_all: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, ln_eps: float,
    aids: np.ndarray, test_pools: List[np.ndarray],
    seed: int = 999,
) -> Dict[str, object]:
    pred.eval()
    dev = H_te.device
    rng = np.random.default_rng(seed)
    rels, coss, tok_c, tok_cr, ls_t, ls_p = [], [], [], [], [], []
    with torch.no_grad():
        for local_i, aid in enumerate(aids):
            imgs = test_pools[local_i][:8]
            m = len(imgs)
            idx_i = torch.from_numpy(imgs).to(dev)
            idx_a = torch.full((m,), int(aid), device=dev, dtype=torch.long)
            Hq, Bq, Dt, st = _delta_batch_fp32(H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps, idx_i, idx_a)
            zk = z_all[local_i:local_i+1].expand(m, -1)
            zr = F.normalize(torch.randn_like(zk), dim=-1)
            if is_old_u0:
                u0q = F.layer_norm(Bq, (768,), ln_w, ln_b, ln_eps)
                vh, lsh = pred(Hq, u0q, zk)
                vr, _ = pred(Hq, u0q, zr)
                sh = torch.exp(lsh.float())
                Dh = vh.float() * sh[:, None, None]
                Dr = vr.float()
            else:
                Dh = pred(Hq, Bq, zk)
                Dr = pred(Hq, Bq, zr)
                sh = Dh.flatten(1).norm(p=2, dim=1).clamp_min(1e-6)
            _, rel_v, cos_v = _rel_pred_loss(Dh, Dt)
            rels.append(rel_v.cpu()); coss.append(cos_v.cpu())
            tok_c.append(F.cosine_similarity(Dh.norm(dim=-1), Dt.norm(dim=-1), dim=-1, eps=1e-8).cpu())
            tok_cr.append(F.cosine_similarity(Dr.norm(dim=-1), Dt.norm(dim=-1), dim=-1, eps=1e-8).cpu())
            ls_t.append(torch.log(st.clamp_min(1e-6)).cpu())
            ls_p.append(torch.log(sh.clamp_min(1e-6)).cpu())
    yt = torch.cat(ls_t).numpy(); yp = torch.cat(ls_p).numpy()
    pr = float(pearsonr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-6 else 0.0
    return {
        'rel_err_test': round(float(torch.cat(rels).mean()), 4),
        'cos_F_test': round(float(torch.cat(coss).mean()), 4),
        'tok_norm_cos_true_z': round(float(torch.cat(tok_c).mean()), 4),
        'tok_norm_cos_rand_z': round(float(torch.cat(tok_cr).mean()), 4),
        'log_s_pearson_r': round(pr, 4),
    }


def _run_p1a_free_z(
    H_1024: torch.Tensor, B_1024: torch.Tensor,
    H_te: torch.Tensor, B_te: torch.Tensor,
    r_all: torch.Tensor, b1_all: torch.Tensor, w_all: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, ln_eps: float,
    sel_ids: np.ndarray, tr_pools: List[np.ndarray], te_pools: List[np.ndarray],
    positions: np.ndarray,
    *,
    variant: str,
    steps: int,
    seed: int = 42,
) -> Dict[str, object]:
    dev = H_1024.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 11)
    n_at = len(positions)
    aids = sel_ids[positions]
    p_tr = [tr_pools[int(p)] for p in positions]
    p_te = [te_pools[int(p)] for p in positions]

    z_raw = nn.Parameter(torch.randn(n_at, 64, device=dev))
    is_old = (variant == 'old_6mode_u0approx')
    if is_old:
        pred: nn.Module = FunctionalPredictor(ln_w, ln_b, ln11_eps=ln_eps, d_model=768, sphere_dim=64, attn_dim=128, num_heads=4, num_modes=6).to(dev)
    elif variant == 'native1_256dbasis_realb':
        pred = Native1Predictor(ln_w, ln_b, ln11_eps=ln_eps, d_model=768, sphere_dim=64, hidden_dim=512, write_basis_dim=256).to(dev)
    else:
        pred = Native1Predictor(ln_w, ln_b, ln11_eps=ln_eps, d_model=768, sphere_dim=64, hidden_dim=512, write_basis_dim=None).to(dev)

    opt = torch.optim.AdamW([z_raw, *pred.parameters()], lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    bsz = 64
    last_cos = last_rel = 0.0
    t0 = time.time()
    for st in range(1, steps + 1):
        pred.train()
        opt.zero_grad(set_to_none=True)
        loc_pick = rng.integers(0, n_at, size=bsz)
        img_pick = np.array([int(p_tr[i][int(rng.integers(0, len(p_tr[i])))]) for i in loc_pick], dtype=np.int64)
        aid_pick = aids[loc_pick]
        Hq, Bq, Dt, s_gt = _delta_batch_fp32(
            H_1024, B_1024, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
            torch.from_numpy(img_pick).to(dev), torch.from_numpy(aid_pick).to(dev),
        )
        zk = F.normalize(z_raw[torch.from_numpy(loc_pick).to(dev)], dim=-1, eps=1e-8)
        if is_old:
            u0q = F.layer_norm(Bq, (768,), ln_w, ln_b, ln_eps)
            vh, lsh = pred(Hq, u0q, zk)
            cf = F.cosine_similarity(vh.float().flatten(1), Dt.flatten(1), dim=-1, eps=1e-8)
            la = F.huber_loss(lsh.float(), torch.log(s_gt.clamp_min(1e-6)), delta=1.0)
            loss = (1.0 - cf).mean() + 0.15 * la
            last_cos = float(cf.detach().mean())
            Dh = vh.detach() * torch.exp(lsh.detach())[:, None, None]
            last_rel = float(((Dh - Dt).flatten(1).square().sum(1) / Dt.flatten(1).square().sum(1).clamp_min(1e-6)).mean())
        else:
            Dh = pred(Hq, Bq, zk)
            loss, rel_v, cos_v = _rel_pred_loss(Dh, Dt)
            last_rel = float(rel_v.mean())
            last_cos = float(cos_v.mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_([z_raw, *pred.parameters()], 2.0)
        opt.step()
        sched.step()

    res_te = _eval_predictor_on_free_z(
        pred, F.normalize(z_raw.detach(), dim=-1, eps=1e-8), is_old,
        H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps, aids, p_te, seed=seed + 99,
    )
    return {
        'variant': variant, 'n_atoms': n_at, 'steps': steps,
        'elapsed_sec': round(time.time() - t0, 1),
        'train_rel_err_last': round(last_rel, 4),
        'train_cos_F_last': round(last_cos, 4),
        **res_te,
    }


def _sample_eff_episodes(
    pool_list: List[np.ndarray], sel_ids: np.ndarray, positions: np.ndarray,
    n_ep: int, n_ctx: int, n_qry: int, rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pick = rng.choice(positions, size=min(n_ep, len(positions)), replace=False)
    B = len(pick)
    ctx_np = np.empty((B, n_ctx), dtype=np.int64)
    qry_np = np.empty((B, n_qry), dtype=np.int64)
    aids = sel_ids[pick]
    for i, pos in enumerate(pick):
        perm = rng.permutation(pool_list[int(pos)])
        ctx_np[i] = perm[:n_ctx]
        qry_np[i] = perm[n_ctx:n_ctx + n_qry]
    return ctx_np, qry_np, aids


def _train_and_eval_encoder_arm(
    H_1024: torch.Tensor, B_1024: torch.Tensor,
    H_te: torch.Tensor, B_te: torch.Tensor,
    r_all: torch.Tensor, b1_all: torch.Tensor, w_all: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, ln_eps: float,
    sel_ids: np.ndarray,
    tr_pools: List[np.ndarray], te_pools: List[np.ndarray],
    train_pos: np.ndarray, unseen_pos: np.ndarray,
    s_test_mat: torch.Tensor,
    *,
    arm_name: str,
    stochastic_vmf: bool,
    steps: int,
    episodes_per_step: int = 16,
    lr: float = 8e-4,
    beta_max: float = 0.005,
    seed: int = 42,
) -> Dict[str, object]:
    """Train CleanDeltaEncoder + FP32SetEncoder + Native1Predictor (768D, real B LN) and run full P1 eval."""
    dev = H_1024.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 17)
    enc = CleanDeltaEncoder(ln_w, ln11_eps=ln_eps).to(dev)
    senc = FP32SetEncoder().to(dev)
    pred = Native1Predictor(ln_w, ln_b, ln11_eps=ln_eps, write_basis_dim=None).to(dev)
    params = list(enc.parameters()) + list(senc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    n_ctx, n_qry = 8, 4
    hist = []
    t0 = time.time()
    for st in range(1, steps + 1):
        enc.train(); senc.train(); pred.train()
        ctx_np, qry_np, aid_np = _sample_eff_episodes(tr_pools, sel_ids, train_pos, episodes_per_step, n_ctx, n_qry, rng)
        B = len(aid_np)
        hc, bc, dc, _ = _delta_batch_fp32(
            H_1024, B_1024, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
            torch.from_numpy(ctx_np.reshape(-1)).to(dev), torch.from_numpy(np.repeat(aid_np, n_ctx)).to(dev),
        )
        hq, bq, dq, _ = _delta_batch_fp32(
            H_1024, B_1024, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
            torch.from_numpy(qry_np.reshape(-1)).to(dev), torch.from_numpy(np.repeat(aid_np, n_qry)).to(dev),
        )
        opt.zero_grad(set_to_none=True)
        # Pure FP32 for SetEncoder (mu, kappa_head), vMF KL, rsample, and Native1Predictor
        ec = enc(hc, bc, dc).reshape(B, n_ctx, -1)
        mu_c, k_c = senc(ec)

        if stochastic_vmf:
            eq = enc(hq, bq, dq).reshape(B, n_qry, -1)
            mu_cq, k_cq = senc(torch.cat([ec, eq], dim=1))
            kl = vmf_kl_divergence(mu_cq, k_cq, mu_c, k_c).mean()
            z_mc = vmf_rsample(mu_cq, k_cq, n_samples=2)
            loss_pred = torch.zeros((), device=dev)
            cos_acc = rel_acc = 0.0
            for m in range(2):
                zm = z_mc[:, m, :].unsqueeze(1).expand(B, n_qry, -1).reshape(B * n_qry, -1)
                dh = pred(hq, bq, zm)
                lp, rv, cv = _rel_pred_loss(dh, dq)
                loss_pred = loss_pred + 0.5 * lp
                rel_acc += 0.5 * float(rv.mean()); cos_acc += 0.5 * float(cv.mean())
            beta_t = beta_max * min(1.0, float(st) / 800.0)
            loss = loss_pred + beta_t * kl
            kl_val = float(kl.detach())
        else:
            zm = mu_c.unsqueeze(1).expand(B, n_qry, -1).reshape(B * n_qry, -1)
            dh = pred(hq, bq, zm)
            loss, rv, cv = _rel_pred_loss(dh, dq)
            rel_acc = float(rv.mean()); cos_acc = float(cv.mean())
            kl_val = 0.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
        opt.step(); sched.step()
        if st == 1 or st % max(steps // 4, 1) == 0 or st == steps:
            hist.append({
                'step': st, 'elapsed_sec': round(time.time() - t0, 1),
                'rel_err': round(rel_acc, 4), 'cos_F': round(cos_acc, 4),
                'kl': round(kl_val, 4), 'k_c_mean': round(float(k_c.detach().mean()), 2),
                'k_c_std': round(float(k_c.detach().std()), 2),
            })
            print(f'  [{arm_name}] step {st:4d}/{steps} ({time.time()-t0:4.1f}s) | rel={rel_acc:.4f} cos={cos_acc:.4f} kl={kl_val:.3f} k_c={k_c.mean().item():.1f}±{k_c.std().item():.1f}', flush=True)

    # Full eval on official Test-512 images
    enc.eval(); senc.eval(); pred.eval()

    @torch.no_grad()
    def _eval_split(pos_eval: np.ndarray, tag: str) -> Dict[str, object]:
        r8, c8, c1, tc8, tcr, crand, ls_t, ls_p = [], [], [], [], [], [], [], []
        mu1_list, mu2_list, k1_list, k2_list = [], [], [], []
        for s0 in range(0, len(pos_eval), 8):
            sub_p = pos_eval[s0:s0+8]
            b = len(sub_p)
            c1_np = np.stack([te_pools[int(p)][:8] for p in sub_p], axis=0)
            c2_np = np.stack([te_pools[int(p)][8:16] for p in sub_p], axis=0)
            q_np = c2_np[:, :4]
            aids_b = sel_ids[sub_p]
            h1, b1, d1, _ = _delta_batch_fp32(H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
                                              torch.from_numpy(c1_np.reshape(-1)).to(dev), torch.from_numpy(np.repeat(aids_b, 8)).to(dev))
            h2, b2, d2, _ = _delta_batch_fp32(H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
                                              torch.from_numpy(c2_np.reshape(-1)).to(dev), torch.from_numpy(np.repeat(aids_b, 8)).to(dev))
            hq, bq, dq, sq = _delta_batch_fp32(H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
                                               torch.from_numpy(q_np.reshape(-1)).to(dev), torch.from_numpy(np.repeat(aids_b, 4)).to(dev))
            e1 = enc(h1, b1, d1).reshape(b, 8, -1)
            e2 = enc(h2, b2, d2).reshape(b, 8, -1)
            mu1, k1 = senc(e1); mu2, k2 = senc(e2); mu_one, _ = senc(e1[:, :1, :])
            mu1_list.append(mu1); mu2_list.append(mu2); k1_list.append(k1); k2_list.append(k2)

            zr = F.normalize(torch.randn_like(mu1), dim=-1)
            dh8 = pred(hq, bq, mu1.unsqueeze(1).expand(b, 4, -1).reshape(b * 4, -1))
            dh1 = pred(hq, bq, mu_one.unsqueeze(1).expand(b, 4, -1).reshape(b * 4, -1))
            dhr = pred(hq, bq, zr.unsqueeze(1).expand(b, 4, -1).reshape(b * 4, -1))
            _, rv8, cv8 = _rel_pred_loss(dh8, dq)
            _, _, cv1 = _rel_pred_loss(dh1, dq)
            _, _, cvr = _rel_pred_loss(dhr, dq)
            r8.append(rv8.cpu()); c8.append(cv8.cpu()); c1.append(cv1.cpu()); crand.append(cvr.cpu())
            tc8.append(F.cosine_similarity(dh8.norm(dim=-1), dq.norm(dim=-1), dim=-1, eps=1e-8).cpu())
            tcr.append(F.cosine_similarity(dhr.norm(dim=-1), dq.norm(dim=-1), dim=-1, eps=1e-8).cpu())
            ls_t.append(torch.log(sq.clamp_min(1e-6)).cpu())
            ls_p.append(torch.log(dh8.flatten(1).norm(p=2, dim=1).clamp_min(1e-6)).cpu())

        mu1_a = torch.cat(mu1_list); mu2_a = torch.cat(mu2_list)
        k1_a = torch.cat(k1_list); k2_a = torch.cat(k2_list)
        cos12 = float((mu1_a * mu2_a).sum(-1).mean())
        N = len(pos_eval)

        # Same-image swap test (up to 128 pairs on Test-512)
        swap_acc_list = []
        sw_rng = np.random.default_rng(seed + 303)
        sub_pos_arr = np.array(pos_eval, dtype=np.int64)
        s_sub = s_test_mat[:, sub_pos_arr].numpy()  # [512, N]
        imgs_ok = np.nonzero((s_sub >= 0.25).sum(axis=1) >= 2)[0]
        sw_rng.shuffle(imgs_ok)
        n_sw = 0
        for img_q in imgs_ok:
            locs = np.nonzero(s_sub[img_q] >= 0.25)[0]
            sw_rng.shuffle(locs)
            if len(locs) < 2:
                continue
            l1, l2 = int(locs[0]), int(locs[1])
            p1, p2 = int(sub_pos_arr[l1]), int(sub_pos_arr[l2])
            iq_t = torch.tensor([int(img_q)], device=dev, dtype=torch.long)
            hq1, bq1, dq1, _ = _delta_batch_fp32(H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps, iq_t, torch.tensor([int(sel_ids[p1])], device=dev))
            _, _, dq2, _ = _delta_batch_fp32(H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps, iq_t, torch.tensor([int(sel_ids[p2])], device=dev))
            vh1 = pred(hq1, bq1, mu1_a[l1:l1+1]); vh2 = pred(hq1, bq1, mu1_a[l2:l2+1])
            c11 = float(F.cosine_similarity(vh1.flatten(1), dq1.flatten(1), dim=-1, eps=1e-8))
            c21 = float(F.cosine_similarity(vh2.flatten(1), dq1.flatten(1), dim=-1, eps=1e-8))
            c22 = float(F.cosine_similarity(vh2.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8))
            c12 = float(F.cosine_similarity(vh1.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8))
            swap_acc_list.append(1.0 if (c11 + c22) > (c21 + c12) else 0.0)
            n_sw += 1
            if n_sw >= 128:
                break

        # Exact corrected circular SSW cross-context stability (on up to 128 primitives for speed)
        n_ssw = min(N, 128)
        s1_c = vmf_sample(mu1_a[:n_ssw], k1_a[:n_ssw], n_samples=64, seed=seed + 1)
        s2_c = vmf_sample(mu2_a[:n_ssw], k2_a[:n_ssw], n_samples=64, seed=seed + 2)
        th1_c = ssw_preproject(s1_c, n_projections=96, seed=seed + 3)
        th2_c = ssw_preproject(s2_c, n_projections=96, seed=seed + 3)
        D_ssw = ssw_distance_matrix(th1_c, th2_c, row_chunk=4, col_chunk=16)
        w_ssw = float(D_ssw.diag().mean())
        off_m = ~torch.eye(n_ssw, dtype=torch.bool, device=dev)
        r_ssw = float(D_ssw[off_m].mean()) if n_ssw > 1 else w_ssw
        ar = torch.arange(n_ssw, device=dev)
        ssw_t1 = float((D_ssw.argmin(dim=1) == ar).float().mean())
        ssw_t5 = float((torch.topk(D_ssw, k=min(5, n_ssw), dim=1, largest=False).indices == ar.unsqueeze(1)).any(dim=1).float().mean())

        # True functional modification similarity vs spherical / exact-SSW distance correlation (P2 baseline!)
        n_fn = min(N, 48)
        fn_d_cos, fn_d_ssw, fn_true_cos = [], [], []
        if n_fn >= 6:
            # Build shared Test-512 image functional signature vectors per primitive on 16 common strong images
            img_idx_fn = torch.arange(0, 512, 32, device=dev)  # 16 balanced test images (8 Cars + 8 MNIST)
            D_sig = []
            for li in range(n_fn):
                aid = int(sel_ids[sub_pos_arr[li]])
                _, _, dv, _ = _delta_batch_fp32(H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
                                                img_idx_fn, torch.full((len(img_idx_fn),), aid, device=dev, dtype=torch.long))
                D_sig.append(F.normalize(dv.reshape(-1), dim=0, eps=1e-8))
            Vsig = torch.stack(D_sig, dim=0)
            C_true = (Vsig @ Vsig.T).cpu().numpy()
            C_mu = (mu1_a[:n_fn] @ mu1_a[:n_fn].T).cpu().numpy()
            D_ssw_fn = D_ssw[:n_fn, :n_fn].cpu().numpy()
            iu = np.triu_indices(n_fn, k=1)
            fn_true_cos = C_true[iu]
            fn_d_cos = 1.0 - C_mu[iu]
            fn_d_ssw = D_ssw_fn[iu]
            geo_cos_pr = float(pearsonr(fn_d_cos, fn_true_cos)[0])
            geo_cos_sr = float(spearmanr(fn_d_cos, fn_true_cos)[0])
            geo_ssw_sr = float(spearmanr(fn_d_ssw, fn_true_cos)[0])
        else:
            geo_cos_pr = geo_cos_sr = geo_ssw_sr = 0.0

        yt = torch.cat(ls_t).numpy(); yp = torch.cat(ls_p).numpy()
        k1n, k2n = k1_a.cpu().numpy(), k2_a.cpu().numpy()
        k_pr = float(pearsonr(k1n, k2n)[0]) if len(k1n) >= 3 and np.std(k1n) > 1e-4 and np.std(k2n) > 1e-4 else 0.0
        return {
            'tag': tag, 'n_primitives': N,
            'rel_err_ctx8': round(float(torch.cat(r8).mean()), 4),
            'cos_F_ctx8': round(float(torch.cat(c8).mean()), 4),
            'cos_F_ctx1': round(float(torch.cat(c1).mean()), 4),
            'cos_F_rand_z': round(float(torch.cat(crand).mean()), 4),
            'tok_norm_cos_ctx8': round(float(torch.cat(tc8).mean()), 4),
            'tok_norm_cos_rand_z': round(float(torch.cat(tcr).mean()), 4),
            'log_s_pearson_r': round(float(pearsonr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-6 else 0.0, 4),
            'swap_2way_acc': round(float(np.mean(swap_acc_list)), 4) if swap_acc_list else None,
            'swap_n_pairs': len(swap_acc_list),
            'cross_ctx_cos_mean': round(cos12, 4),
            'kappa_range': [round(float(k1n.min()), 2), round(float(k1n.max()), 2)],
            'kappa_mean_std': [round(float(k1n.mean()), 2), round(float(k1n.std()), 2)],
            'kappa_pearson_r': round(k_pr, 4),
            'exact_ssw_within_over_random': round(w_ssw / max(r_ssw, 1e-8), 4),
            'exact_ssw_self_ret_top1': round(ssw_t1, 4),
            'exact_ssw_self_ret_top5': round(ssw_t5, 4),
            'dist_vs_true_func_cos_pearson_r': round(geo_cos_pr, 4),
            'dist_vs_true_func_cos_spearman_rho': round(geo_cos_sr, 4),
            'exact_ssw_vs_true_func_cos_spearman_rho': round(geo_ssw_sr, 4),
        }

    eval_out = {'seen': _eval_split(train_pos[:128], 'seen_128')}
    if len(unseen_pos) > 0:
        eval_out['unseen'] = _eval_split(unseen_pos, 'unseen_128')
    return {
        'arm': arm_name, 'stochastic_vmf': stochastic_vmf,
        'steps': steps, 'elapsed_sec': round(time.time() - t0, 1),
        'history': hist, 'eval_test512': eval_out,
    }


def _save_p0_p1_plot(report: Dict[str, object], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=140)
        fig.suptitle('P0 + P1 Audit Diagnostics: Circular W1, Distillation Ladder & Predictor/Encoder Isolation (B10)', fontsize=12)

        # Panel 1: P0.2 Distillation Sanity Ladder (final relative error)
        ax = axes[0, 0]
        p02 = report['p0_2_distillation_sanity']
        lad = p02['sanity_ladder']
        keys = [
            ('Old 4->2\n(lr=1.5e-2)', p02['autopsy_old_lr15e3_mb32']['final_rel_err']),
            ('Id 1->1', lad['identity_1_to_1']['final_rel_err']),
            ('Id 4->4', lad['identity_4_to_4']['final_rel_err']),
            ('Dup 2->1\n(opt)', lad['duplicate_2_to_1_opt_recovery']['final_rel_err']),
            ('4->2\nSigned RW', lad['real_4_to_2_signed_raw_rw']['final_rel_err']),
            ('4->2\nRandom', lad['real_4_to_2_random']['final_rel_err']),
        ]
        ax.bar([k[0] for k in keys], [k[1] for k in keys], color=['tab:red', 'tab:green', 'tab:green', 'tab:cyan', 'tab:blue', 'gray'], alpha=0.85)
        for i, (_, val) in enumerate(keys):
            ax.text(i, val + 0.02, f'{val:.3f}', ha='center', va='bottom', fontsize=7)
        ax.set_ylabel('Test Rel Error ||Ds-Dt||^2 / ||Dt||^2 (lower=better)')
        ax.set_title('P0.2: Native RW Distillation Sanity Ladder')
        ax.grid(True, axis='y', alpha=0.3)

        # Panel 2: P1.A Free-z Predictor Capacity Comparison (Test cos_F)
        ax = axes[0, 1]
        p1a = report['p1a_free_z']
        labels = [f"{r['variant']}\n(N={r['n_atoms']})" for r in p1a]
        cos_vals = [r['cos_F_test'] for r in p1a]
        tk_true = [r['tok_norm_cos_true_z'] for r in p1a]
        tk_rand = [r['tok_norm_cos_rand_z'] for r in p1a]
        x = np.arange(len(labels)); w = 0.28
        ax.bar(x - w, cos_vals, w, label='cos_F (Test)', color='tab:blue', alpha=0.9)
        ax.bar(x, tk_true, w, label='TokNorm cos (true z)', color='tab:green', alpha=0.85)
        ax.bar(x + w, tk_rand, w, label='TokNorm cos (rand z)', color='tab:red', alpha=0.7)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylim(-0.05, 1.05)
        ax.set_title('P1.A: Free Spherical Coordinates z_k (No Encoder)')
        ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=7)

        # Panel 3: P1.B (32-atom) & P1.C (768/128) Det Center vs vMF Stochastic
        ax = axes[1, 0]
        p1b = report['p1b_32atom_det_encoder']['eval_test512']['seen']
        p1c_det_u = report['p1c_full_split']['det_center']['eval_test512']['unseen']
        p1c_vmf_u = report['p1c_full_split']['vmf_stochastic_fp32']['eval_test512']['unseen']
        p1c_det_s = report['p1c_full_split']['det_center']['eval_test512']['seen']
        cats = ['P1.B 32-at\n(Det)', 'P1.C Seen\n(Det)', 'P1.C Unseen\n(Det)', 'P1.C Unseen\n(vMF FP32)']
        c8 = [p1b['cos_F_ctx8'], p1c_det_s['cos_F_ctx8'], p1c_det_u['cos_F_ctx8'], p1c_vmf_u['cos_F_ctx8']]
        c1 = [p1b['cos_F_ctx1'], p1c_det_s['cos_F_ctx1'], p1c_det_u['cos_F_ctx1'], p1c_vmf_u['cos_F_ctx1']]
        cr = [p1b['cos_F_rand_z'], p1c_det_s['cos_F_rand_z'], p1c_det_u['cos_F_rand_z'], p1c_vmf_u['cos_F_rand_z']]
        x = np.arange(len(cats)); w = 0.25
        ax.bar(x - w, c8, w, label='cos_F (Ctx=8)', color='tab:blue')
        ax.bar(x, c1, w, label='cos_F (Ctx=1)', color='tab:orange')
        ax.bar(x + w, cr, w, label='cos_F (Rand z)', color='gray')
        for i in range(len(cats)):
            ax.text(x[i] - w, max(c8[i], 0) + 0.01, f'{c8[i]:.2f}', ha='center', fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8)
        ax.set_title('P1.B / P1.C: Det Center vs FP32 vMF (Test-512)')
        ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=7)

        # Panel 4: P0.3 Public Insertion vs Native Expert Ablation Consistency
        ax = axes[1, 1]
        p03 = report['p0_3_data_and_env_audit']['public_vs_native_ablation']
        cats = ['Cars\nAll', 'Cars\ns>=0.25', 'Cars\nTop25%', 'MNIST\nAll', 'MNIST\ns>=0.25', 'MNIST\nTop25%']
        vals = [
            p03['cars']['cos_F_mean_all'], p03['cars']['cos_F_mean_native_s_ge_025'] or 0.0, p03['cars']['cos_F_mean_native_top25pct'],
            p03['mnist']['cos_F_mean_all'], p03['mnist']['cos_F_mean_native_s_ge_025'] or 0.0, p03['mnist']['cos_F_mean_native_top25pct'],
        ]
        cols = ['tab:blue'] * 3 + ['tab:green'] * 3
        ax.bar(cats, vals, color=cols, alpha=0.85)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.015, f'{v:.2f}', ha='center', fontsize=7)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel('cos_F(Delta_pub, Delta_native)')
        ax.set_title('P0.3: Public Insertion vs Native Expert Ablation')
        ax.grid(True, axis='y', alpha=0.3)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[p0_p1 plot] warning: {exc}', flush=True)


def run_p0_p1_diagnostics(
    work_dir: str = '/root/autodl-tmp/native_mlp/outputs/native_mlp',
    seed: int = 42,
) -> Dict[str, object]:
    t_all = time.time()
    configure_precision(disable_tf32=False, seed=seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = native_mlp_default_config(work_dir=work_dir)
    bundle = load_frozen_base_bundle(cfg, ['cars', 'mnist'], device=device)
    bundle.base_vision.requires_grad_(False).eval()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(cfg.resolve_stage1_dictionary_ckpt(), map_location=device)
    dictionary.requires_grad_(False).eval()
    rng = np.random.default_rng(seed)

    # ---- P0.1: Exact Circular W1 Counterexamples ----
    print('[P0.1] Running Circular W1 counterexample regression tests...', flush=True)
    p01 = run_circular_w1_counterexample_tests()
    print(f'[P0.1] PASS: {json.dumps(p01)}', flush=True)

    # ---- Load images & build FP32 (H, B) caches for P0.3 + P1 ----
    cars_tr, cars_te, _ = load_hf_task_splits('cars', cfg, bundle.image_processor)
    mnist_tr, mnist_te, _ = load_hf_task_splits('mnist', cfg, bundle.image_processor)
    px_c_tr = torch.stack([cars_tr[int(i)][0] for i in rng.choice(len(cars_tr), 512, replace=False)], dim=0)
    px_m_tr = torch.stack([mnist_tr[int(i)][0] for i in rng.choice(len(mnist_tr), 512, replace=False)], dim=0)
    px_probe = torch.cat([px_c_tr, px_m_tr], dim=0)
    px_test = torch.stack(
        [cars_te[int(i)][0] for i in rng.choice(len(cars_te), 256, replace=False)]
        + [mnist_te[int(i)][0] for i in rng.choice(len(mnist_te), 256, replace=False)],
        dim=0,
    )

    # Exact FP32 public cache (1024 probe + 512 test: ~900 MB total on GPU? Wait: 1024*197*768*4 = 620 MB each!)
    # Store H_1024/B_1024 in FP32 on GPU (total 1.86 GB for 1024+512 H & B — effortless on 32 GB vGPU!)
    H_1024_fp32_cpu, B_1024_fp32_cpu = _capture_hb_fp32(bundle.base_vision, px_probe, device, batch_size=64)
    H_test_fp32_cpu, B_test_fp32_cpu = _capture_hb_fp32(bundle.base_vision, px_test, device, batch_size=64)
    H_1024_bf16_cpu, B_1024_bf16_cpu = H_1024_fp32_cpu.to(torch.bfloat16), B_1024_fp32_cpu.to(torch.bfloat16)

    L9 = dictionary.layers[TARGET_LAYER_IDX]
    ln11 = get_vision_encoder_layers(bundle.base_vision)[PROBE_LAYER_IDX].layer_norm1
    ln_w = ln11.weight.detach().float().to(device).contiguous()
    ln_b = ln11.bias.detach().float().to(device).contiguous()
    ln_eps = float(ln11.eps)
    r_all = L9.r.detach().float().to(device).contiguous()
    b1_all = L9.b1.detach().float().to(device).contiguous()
    w_all = L9.w.detach().float().to(device).contiguous()
    mask_cars = L9.mask_matrix[L9.task_id('cars')].detach().bool().cpu()
    mask_mnist = L9.mask_matrix[L9.task_id('mnist')].detach().bool().cpu()

    H_1024 = H_1024_fp32_cpu.to(device)
    B_1024 = B_1024_fp32_cpu.to(device)
    H_te = H_test_fp32_cpu.to(device)
    B_te = B_test_fp32_cpu.to(device)

    # Select balanced 1024 primitives (128 shared + 448 cars-private + 448 mnist-private)
    sh_all = np.nonzero((mask_cars & mask_mnist).numpy())[0]
    cp_all = np.nonzero((mask_cars & ~mask_mnist).numpy())[0]
    mp_all = np.nonzero((~mask_cars & mask_mnist).numpy())[0]
    sel_sh = rng.choice(sh_all, 128, replace=False)
    sel_cp = rng.choice(cp_all, 448, replace=False)
    sel_mp = rng.choice(mp_all, 448, replace=False)
    sel_ids = np.concatenate([sel_sh, sel_cp, sel_mp]).astype(np.int64)
    sel_t = torch.from_numpy(sel_ids).to(device)
    r_sel, b1_sel, w_sel = r_all.index_select(0, sel_t), b1_all.index_select(0, sel_t), w_all.index_select(0, sel_t)

    # ---- P0.3: BF16 vs FP32, ||Delta||_F vs pos_norm>0.05, Public vs Native Ablation ----
    print('[P0.3] Running BF16 vs FP32 cache audit...', flush=True)
    idx_sub_i = np.concatenate([np.arange(0, 32), np.arange(512, 544)])
    idx_sub_a = sel_ids[:128]
    ii_t = torch.from_numpy(np.repeat(idx_sub_i, len(idx_sub_a))).to(device)
    ia_t = torch.from_numpy(np.tile(idx_sub_a, len(idx_sub_i))).to(device)
    _, _, D_fp32, s_fp32 = _delta_batch_fp32(H_1024, B_1024, r_all, b1_all, w_all, ln_w, ln_b, ln_eps, ii_t[:4096], ia_t[:4096])
    _, _, D_bf16, _ = _delta_batch_fp32(H_1024_bf16_cpu.to(device), B_1024_bf16_cpu.to(device), r_all, b1_all, w_all, ln_w, ln_b, ln_eps, ii_t[:4096], ia_t[:4096])
    rel_bf = ((D_bf16 - D_fp32).flatten(1).norm(dim=1) / s_fp32.clamp_min(1e-8)).cpu().numpy()
    cos_bf = F.cosine_similarity(D_bf16.flatten(1), D_fp32.flatten(1), dim=-1, eps=1e-8).cpu().numpy()
    q25_s = float(np.quantile(s_fp32.cpu().numpy(), 0.25))
    wk_m = s_fp32.cpu().numpy() <= q25_s
    bf16_audit = {
        'n_pairs': int(len(rel_bf)),
        'rel_l2_err_mean': round(float(rel_bf.mean()), 6),
        'rel_l2_err_p95': round(float(np.quantile(rel_bf, 0.95)), 6),
        'rel_l2_err_weak25_mean': round(float(rel_bf[wk_m].mean()), 6),
        'cos_F_min': round(float(cos_bf.min()), 6),
        'cos_F_mean': round(float(cos_bf.mean()), 6),
    }
    del H_1024_bf16_cpu, B_1024_bf16_cpu, D_fp32, D_bf16

    print('[P0.3] Computing exact FP32 ||Delta_k(x)||_F vs pos_norm>0.05 across 1024+512 imgs...', flush=True)
    s_1024, pos_1024 = _compute_effect_norm_matrix(H_1024, B_1024, r_sel, b1_sel, w_sel, ln_w, ln_b, ln_eps)
    s_test, pos_test = _compute_effect_norm_matrix(H_te, B_te, r_sel, b1_sel, w_sel, ln_w, ln_b, ln_eps)
    sil_m = (pos_1024 <= 0.05).numpy()
    act_m = ~sil_m
    s_np = s_1024.numpy()
    eff_audit = {
        'silent_by_pos005_frac': round(float(sil_m.mean()), 4),
        'silent_delta_norm_median': round(float(np.median(s_np[sil_m])), 4) if sil_m.any() else None,
        'silent_delta_norm_p90': round(float(np.quantile(s_np[sil_m], 0.90)), 4) if sil_m.any() else None,
        'silent_delta_ge_025_frac': round(float((s_np[sil_m] >= 0.25).mean()), 4) if sil_m.any() else 0.0,
        'active_delta_norm_median': round(float(np.median(s_np[act_m])), 4) if act_m.any() else None,
        'active_delta_norm_p10': round(float(np.quantile(s_np[act_m], 0.10)), 4) if act_m.any() else None,
        'active_micro_delta_lt_015_frac': round(float((s_np[act_m] < 0.15).mean()), 4) if act_m.any() else 0.0,
    }

    print('[P0.3] Auditing Public Insertion vs Native Expert Ablation (256 Cars + 256 MNIST)...', flush=True)
    with dictionary.bind_to_vision_model(bundle.base_vision, 'cars') as vm_c:
        Hc_nat, Bc_nat = _capture_hb_fp32(vm_c, px_c_tr[:256], device, batch_size=64)
    with dictionary.bind_to_vision_model(bundle.base_vision, 'mnist') as vm_m:
        Hm_nat, Bm_nat = _capture_hb_fp32(vm_m, px_m_tr[:256], device, batch_size=64)
    cars_aids_256 = rng.choice(np.nonzero(mask_cars.numpy())[0], 256, replace=False)
    mnist_aids_256 = rng.choice(np.nonzero(mask_mnist.numpy())[0], 256, replace=False)
    pub_vs_nat = {
        'cars': _audit_pub_vs_native_expert(H_1024_fp32_cpu[:256], B_1024_fp32_cpu[:256], Hc_nat, Bc_nat, r_all, b1_all, w_all, ln_w, ln_b, ln_eps, cars_aids_256, device),
        'mnist': _audit_pub_vs_native_expert(H_1024_fp32_cpu[512:768], B_1024_fp32_cpu[512:768], Hm_nat, Bm_nat, r_all, b1_all, w_all, ln_w, ln_b, ln_eps, mnist_aids_256, device),
    }
    del Hc_nat, Bc_nat, Hm_nat, Bm_nat, H_1024_fp32_cpu, B_1024_fp32_cpu, H_test_fp32_cpu, B_test_fp32_cpu
    print(f'[P0.3] BF16 mean_rel={bf16_audit["rel_l2_err_mean"]} | Pub-vs-Nat Cars={pub_vs_nat["cars"]["cos_F_mean_native_s_ge_025"]} MNIST={pub_vs_nat["mnist"]["cos_F_mean_native_s_ge_025"]}', flush=True)

    # ---- P0.2: Distillation Autopsy & 5-Rung Sanity Ladder ----
    print('[P0.2] Running distillation autopsy & 5-rung sanity ladder...', flush=True)
    fit_idx = np.concatenate([np.arange(0, 64), np.arange(512, 576)])
    fit_t = torch.from_numpy(fit_idx).to(device)
    p02 = _run_p0_2_distillation_sanity(
        H_1024.index_select(0, fit_t), B_1024.index_select(0, fit_t),
        H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps, sel_ids, seed=seed,
    )
    print(
        f'[P0.2] Old 4->2={p02["autopsy_old_lr15e3_mb32"]["final_rel_err"]} (step1={p02["autopsy_old_lr15e3_mb32"]["step1_rel_err"]}) | '
        f'Id 1->1={p02["sanity_ladder"]["identity_1_to_1"]["final_rel_err"]} | '
        f'Id 4->4={p02["sanity_ladder"]["identity_4_to_4"]["final_rel_err"]} | '
        f'Dup 2->1 opt={p02["sanity_ladder"]["duplicate_2_to_1_opt_recovery"]["final_rel_err"]} | '
        f'4->2 SignedRW={p02["sanity_ladder"]["real_4_to_2_signed_raw_rw"]["final_rel_err"]} vs Rand={p02["sanity_ladder"]["real_4_to_2_random"]["final_rel_err"]}',
        flush=True,
    )

    # ---- Build Effect-Filtered Active Pools (strict 3-way split: 704 train / 320 val / 512 test imgs, 768/128/128 atoms) ----
    train_img_ids = np.concatenate([np.arange(0, 352), np.arange(512, 864)])
    test_img_ids = np.arange(0, 512)
    tr_pools, te_pools = [], []
    for ai in range(len(sel_ids)):
        s_tr = s_1024[train_img_ids, ai].numpy()
        thr_tr = max(0.20, float(np.quantile(s_tr, 0.50)))
        cand_tr = train_img_ids[s_tr >= thr_tr]
        if len(cand_tr) < 32:
            cand_tr = train_img_ids[np.argsort(s_tr)[-32:]]
        tr_pools.append(_stratified_quantile_pick(cand_tr, s_1024[cand_tr, ai].numpy(), min(64, len(cand_tr)), rng))

        s_te = s_test[:, ai].numpy()
        thr_te = max(0.20, float(np.quantile(s_te, 0.50)))
        cand_te = test_img_ids[s_te >= thr_te]
        if len(cand_te) < 16:
            cand_te = test_img_ids[np.argsort(s_te)[-16:]]
        te_pools.append(_stratified_quantile_pick(cand_te, s_test[cand_te, ai].numpy(), min(32, len(cand_te)), rng))

    # Balanced 3-way primitive split (768 train / 128 val / 128 unseen)
    p_sh = rng.permutation(128)
    p_cp = rng.permutation(448) + 128
    p_mp = rng.permutation(448) + 576
    val_pos = np.sort(np.concatenate([p_sh[:16], p_cp[:56], p_mp[:56]]))
    unseen_pos = np.sort(np.concatenate([p_sh[16:32], p_cp[56:112], p_mp[56:112]]))
    used = set(val_pos.tolist()) | set(unseen_pos.tolist())
    train_pos = np.array([i for i in range(1024) if i not in used], dtype=np.int64)

    # ---- P1.A: Free Spherical Coordinates z_k (No Encoder) ----
    print('[P1.A] Running Free-z Predictor capacity isolation...', flush=True)
    p1a = []
    pos32 = train_pos[:32]
    pos256 = train_pos[:256]
    for pos_sub, var, sts in [
        (pos32, 'old_6mode_u0approx', 1200),
        (pos32, 'native1_256dbasis_realb', 1200),
        (pos32, 'native1_768d_realb', 1200),
        (pos256, 'native1_256dbasis_realb', 2000),
        (pos256, 'native1_768d_realb', 2000),
    ]:
        res = _run_p1a_free_z(
            H_1024, B_1024, H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
            sel_ids, tr_pools, te_pools, pos_sub, variant=var, steps=sts, seed=seed,
        )
        p1a.append(res)
        print(f'  [P1.A] {var:24s} N={len(pos_sub):3d} | test_rel={res["rel_err_test"]:.4f} cos_F={res["cos_F_test"]:.4f} tok={res["tok_norm_cos_true_z"]:.4f}(rand={res["tok_norm_cos_rand_z"]:.4f}) log_s_r={res["log_s_pearson_r"]:.4f}', flush=True)

    # ---- P1.B: 32-Primitive Encoder + Native1-768D-RealB (Deterministic z = mu_k) ----
    print('[P1.B] Running 32-primitive Encoder + Native1-768D-RealB overfit test...', flush=True)
    p1b = _train_and_eval_encoder_arm(
        H_1024, B_1024, H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
        sel_ids, tr_pools, te_pools, pos32, np.array([], dtype=np.int64), s_test,
        arm_name='p1b_32atom_det', stochastic_vmf=False, steps=1200, episodes_per_step=16, lr=8e-4, seed=seed,
    )

    # ---- P1.C: Full 768/128 Split — Deterministic Center vs FP32-kappa vMF Stochastic ----
    print('[P1.C] Running matched 768/128 Det-Center vs FP32-vMF-Stochastic arms...', flush=True)
    p1c_det = _train_and_eval_encoder_arm(
        H_1024, B_1024, H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
        sel_ids, tr_pools, te_pools, train_pos, unseen_pos, s_test,
        arm_name='p1c_det_center', stochastic_vmf=False, steps=2400, episodes_per_step=16, lr=8e-4, seed=seed,
    )
    p1c_vmf = _train_and_eval_encoder_arm(
        H_1024, B_1024, H_te, B_te, r_all, b1_all, w_all, ln_w, ln_b, ln_eps,
        sel_ids, tr_pools, te_pools, train_pos, unseen_pos, s_test,
        arm_name='p1c_vmf_fp32', stochastic_vmf=True, steps=2400, episodes_per_step=16, lr=8e-4, beta_max=0.005, seed=seed,
    )

    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == 'cuda' else 0.0
    report = {
        'stage': 'stage2_vmf_b10_p0_p1_diagnostics',
        'total_elapsed_sec': round(time.time() - t_all, 1),
        'peak_vram_mb': round(peak_mb, 1),
        'p0_1_circular_w1_counterexamples': p01,
        'p0_2_distillation_sanity': p02,
        'p0_3_data_and_env_audit': {
            'bf16_vs_fp32_cache': bf16_audit,
            'effect_norm_vs_pos005': eff_audit,
            'public_vs_native_ablation': pub_vs_nat,
        },
        'p1a_free_z': p1a,
        'p1b_32atom_det_encoder': p1b,
        'p1c_full_split': {
            'det_center': p1c_det,
            'vmf_stochastic_fp32': p1c_vmf,
        },
        'ec_status': 'not_run',
    }
    report_path = cfg.reports_path / 'stage2_vmf_b10_p0_p1_diagnostics.json'
    plot_path = cfg.reports_path / 'stage2_vmf_b10_p0_p1_diagnostics.png'
    atomic_write_json(report_path, report)
    _save_p0_p1_plot(report, plot_path)
    return {
        'report': str(report_path),
        'diagnostics_png': str(plot_path),
        'total_elapsed_sec': report['total_elapsed_sec'],
        'peak_vram_mb': report['peak_vram_mb'],
    }
