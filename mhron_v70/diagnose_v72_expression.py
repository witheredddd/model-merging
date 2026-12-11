"""
MHRON 7.2 Phase-1 Forensic Audit (Strictly Read-Only, Precision-Matched, Statistically Centered).

Zero retraining and zero architecture/loss modifications against frozen MHRON 7.2 (ec7739b).
Evaluates independent val_b_fp (588 imgs x 197 tok), init_calib (588 imgs), and Real CLIP Dev:
  1. Strict FP32-matched and BF16-matched layer-by-layer CarsVal (814 imgs) + 3-task Dev (6,189 imgs)
     attribution, true super-additive cross-layer interaction, margin shifts, B10/B11 Patch-only vs
     CLS-only replacement, and B12 classifier-sensitivity verification.
  2. All-64 within-capability AND 64x64 cross-capability Read/Write redundancy + nearest-neighbor
     cross-capability component cosine + gate selectivity + gate/JumpGELU counterfactuals.
  3. Strictly centered Target/Prediction/Residual covariance spectra (erank, k90/95/99), residual
     projection across 5 orthogonal Target eigen-bands (1-32, 33-64, 65-160, 161-348, 349-768),
     centered (DTD, Cars) residual overlap, exact 6-term R/W/C quadratic decomposition, and Pre-LN2
     conditioning.
  4. Complete 50% Native Seed (:q_nat) vs 50% Random (q_nat:) L0_used, fire rate, leave-half-out FVU,
     and E_raw / D_raw Step-0 -> Step-1500 angular drift.
  5. Phase 2 GO/NO-GO Seed Audit: Param-Norm vs data-driven functional I_read / I_full (calibrated on
     init_calib, evaluated on held-out val_b_fp).
"""

import argparse
import collections
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_V60_DIR = os.path.join(os.path.dirname(_HERE), "mhron_v60")
if os.path.isdir(_V60_DIR) and _V60_DIR not in sys.path:
    sys.path.insert(0, _V60_DIR)

from mhron60_common import (  # noqa: E402
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    build_full_dev_hb4,
    disable_tf32,
    get_git_commit,
    load_clip_and_heads,
    load_val_datasets,
    sha256_file,
)
from phase0_probe_ops import load_phase0_experts, run_expert_trajectories  # noqa: E402
from rw_set_lorentz import native_gelu  # noqa: E402
from capability_lorentz_net import LayerCapabilityBank  # noqa: E402
from data_pipeline_v71 import build_or_load_probe_b4_v71  # noqa: E402
from audit_mhron70_capability import _cars_per_class_stats, load_capability_ckpt  # noqa: E402
from train_mhron70_capability import _compute_pre_ln2_stats_and_native_bias  # noqa: E402


def _spectral_stats_from_cov(mat: torch.Tensor) -> dict:
    """Compute Shannon effective rank and k90/k95/k99 from a symmetric PSD [D, D] matrix."""
    sym = 0.5 * (mat.double() + mat.double().T)
    evals = torch.linalg.eigvalsh(sym).clamp_min(0.0).flip(0)
    tot = float(evals.sum().item())
    if tot <= 1e-18:
        return {"erank": 0.0, "k90": 0, "k95": 0, "k99": 0, "top1_frac": 0.0, "top10_frac": 0.0, "evals": evals}
    p = evals / tot
    nz = p[p > 1e-15]
    erank = float(torch.exp(-(nz * nz.log()).sum()).item())
    cum = torch.cumsum(p, dim=0)
    k90 = int((cum < 0.90).sum().item()) + 1
    k95 = int((cum < 0.95).sum().item()) + 1
    k99 = int((cum < 0.99).sum().item()) + 1
    return {
        "erank": round(erank, 2),
        "k90": min(k90, int(evals.numel())),
        "k95": min(k95, int(evals.numel())),
        "k99": min(k99, int(evals.numel())),
        "top1_frac": round(float(p[0].item()), 4),
        "top10_frac": round(float(p[:10].sum().item()), 4),
        "evals": evals,
    }


def _vector_erank(weights: torch.Tensor) -> float:
    w = weights.double().clamp_min(0.0)
    s = float(w.sum().item())
    if s <= 1e-18:
        return 0.0
    p = w / s
    p = p[p > 1e-15]
    return float(torch.exp(-(p * p.log()).sum()).item())


def _k90_count(weights: torch.Tensor) -> int:
    w = torch.sort(weights.double().clamp_min(0.0), descending=True).values
    s = float(w.sum().item())
    if s <= 1e-18:
        return 0
    cum = torch.cumsum(w / s, dim=0)
    return min(int((cum < 0.90).sum().item()) + 1, int(w.numel()))


def _pairwise_abs_cos_stats(vecs: torch.Tensor) -> dict:
    m = int(vecs.shape[0])
    if m < 2:
        return {"median": 0.0, "p90": 0.0, "max": 0.0, "frac_gt_05": 0.0, "frac_gt_07": 0.0}
    vn = F.normalize(vecs.float(), dim=-1, eps=1e-8)
    sim = (vn @ vn.T).abs()
    iu = torch.triu_indices(m, m, offset=1, device=vecs.device)
    vals = sim[iu[0], iu[1]].cpu().numpy()
    return {
        "median": round(float(np.median(vals)), 4),
        "p90": round(float(np.percentile(vals, 90)), 4),
        "max": round(float(np.max(vals)), 4),
        "frac_gt_05": round(float((vals > 0.5).mean()), 4),
        "frac_gt_07": round(float((vals > 0.7).mean()), 4),
    }


def _quantiles_dict(vals: Sequence[float]) -> dict:
    arr = np.asarray(list(vals), dtype=np.float64)
    if arr.size == 0:
        return {"min": 0.0, "p10": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
    }


def _cross_cap_redundancy(W_comp: torch.Tensor, rel_comp_e: torch.Tensor) -> dict:
    """
    Compute exact 64x64 off-diagonal subspace Gram cosines <W_u^T W_u, W_v^T W_v>_F / (||.|| ||.||)
    and cross-capability nearest-neighbor component |cos| across all active components.
    W_comp: [C, q_l, 768] (either weighted sqrt(e) * D_hat or sqrt(e) * E_hat).
    """
    C, q_l, D = W_comp.shape
    M = C * q_l
    Wf = W_comp.reshape(M, D).float()
    B = Wf @ Wf.T  # [C*q_l, C*q_l]
    B_blk = B.view(C, q_l, C, q_l)
    # ||W_u W_v^T||_F^2 == <W_u^T W_u, W_v^T W_v>_F
    gram_dot = (B_blk * B_blk).sum(dim=(1, 3))  # [C, C]
    norms = torch.sqrt(gram_dot.diag().clamp_min(1e-18))
    sub_cos = (gram_dot / (norms[:, None] * norms[None, :]).clamp_min(1e-18)).clamp(0.0, 1.0)
    iu = torch.triu_indices(C, C, offset=1, device=W_comp.device)
    sub_vals = sub_cos[iu[0], iu[1]].cpu().numpy()

    # Cross-capability nearest-neighbor unit vector |cos|
    U = F.normalize(Wf, dim=-1, eps=1e-8)
    sim = (U @ U.T).abs()
    same_cap = torch.block_diag(*[torch.ones(q_l, q_l, dtype=torch.bool, device=W_comp.device) for _ in range(C)])
    sim.masked_fill_(same_cap, 0.0)
    act_mask = (rel_comp_e.reshape(-1) >= 1e-3)
    nn_vals = sim[act_mask].max(dim=1).values.cpu().numpy() if act_mask.any() else np.zeros(1, dtype=np.float32)

    return {
        "subspace_cos_med": round(float(np.median(sub_vals)), 4),
        "subspace_cos_p90": round(float(np.percentile(sub_vals, 90)), 4),
        "subspace_cos_max": round(float(np.max(sub_vals)), 4),
        "subspace_frac_gt_05": round(float((sub_vals > 0.5).mean()), 4),
        "nn_comp_cos_med": round(float(np.median(nn_vals)), 4),
        "nn_comp_cos_p90": round(float(np.percentile(nn_vals, 90)), 4),
        "nn_comp_frac_gt_07": round(float((nn_vals > 0.7).mean()), 4),
    }


@torch.no_grad()
def _forward_bank_variants(
    bank: LayerCapabilityBank,
    h_ln2: torch.Tensor,
    q_nat: int,
) -> Dict[str, torch.Tensor]:
    T, N_tok, _ = h_ln2.shape
    h_tilde = bank.calibrate_h_tilde(h_ln2)
    E_eff = bank.effective_read_vectors().view(bank.M_tot, bank.d_model)
    D_hat = bank.unit_write_vectors().view(bank.M_tot, bank.d_model)
    u_pre = torch.matmul(h_tilde, E_eff.T) + bank.b_enc.view(1, 1, bank.M_tot)

    th_flat = bank.theta.view(1, 1, bank.M_tot)
    a_jump = (native_gelu(u_pre) * (u_pre > th_flat).float()).view(T, N_tok, bank.c_l, bank.q_max)
    a_gelu = native_gelu(u_pre).view(T, N_tok, bank.c_l, bank.q_max)

    _, g_hard, _ = bank._gate_from_a(a_jump)
    s_exp = bank.s[:, None, :, :]
    db2 = bank.db2_native[:, None, :]

    def _dec(w_4d: torch.Tensor) -> torch.Tensor:
        return torch.matmul(w_4d.reshape(T * N_tok, bank.M_tot), D_hat).view(T, N_tok, bank.d_model)

    w_full = g_hard.unsqueeze(-1) * (a_jump * s_exp)
    dF_full = _dec(w_full) + db2
    dF_gate_open = _dec(a_jump * s_exp) + db2
    dF_no_jump = _dec(g_hard.unsqueeze(-1) * (a_gelu * s_exp)) + db2
    dF_both_open = _dec(a_gelu * s_exp) + db2

    w_nat = w_full.clone()
    w_nat[:, :, :, q_nat:] = 0.0
    w_rnd = w_full.clone()
    w_rnd[:, :, :, :q_nat] = 0.0
    y_nat = _dec(w_nat)
    y_rnd = _dec(w_rnd)

    s_act = (bank.s.detach().abs() > bank.eps_s)[:, None, :, :].float()
    used_4d = g_hard.unsqueeze(-1) * (a_jump > 0.0).float() * s_act

    return {
        "h_tilde": h_tilde,
        "g_hard": g_hard,
        "w_full": w_full,
        "used_4d": used_4d,
        "dF_full": dF_full,
        "dF_gate_open": dF_gate_open,
        "dF_no_jump": dF_no_jump,
        "dF_both_open": dF_both_open,
        "y_nat": y_nat,
        "y_rnd": y_rnd,
        "dF_nat_only": y_nat + db2,
        "dF_rnd_only": y_rnd + db2,
    }


@torch.no_grad()
def run_val_b_forensics(
    net,
    wrapper: FrozenCLIPMLPWrapper,
    base_mlp: Dict[str, torch.Tensor],
    probe: dict,
    experts: Dict[str, object],
    device: torch.device,
    eval_bs: int = 24,
) -> dict:
    """Single FP32 pass over independent val_b_fp (588 imgs x 197 tok) for centered spectra, R/W/C & all-64 redundancy."""
    T = len(TASKS_3)
    L_sel = net.num_layers
    C = net.c_per_layer
    val_idx = probe["val_b_fp"]
    dom_all = probe["dom"]
    hb4_all = probe["hb4"]
    n_imgs = int(val_idx.numel())
    n_tok_tot = n_imgs * 197
    in_dom_tok_cnt = [int((dom_all[val_idx] == t).sum().item()) * 197 for t in range(T)]

    comp_e_tlcq = [torch.zeros(T, C, net.banks[l].q_max, device=device, dtype=torch.float64) for l in range(L_sel)]
    comp_fire_lcq = [torch.zeros(C, net.banks[l].q_max, device=device, dtype=torch.float64) for l in range(L_sel)]
    gate_fire_tlc = torch.zeros(T, L_sel, C, device=device, dtype=torch.float64)
    gate_fire_pooled_lc = torch.zeros(L_sel, C, device=device, dtype=torch.float64)

    var_names = ("full", "gate_open", "no_jump", "both_open", "nat_only", "rnd_only")
    num_in = {k: torch.zeros(T, L_sel, device=device, dtype=torch.float64) for k in var_names}
    den_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)

    nat_e_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    rnd_e_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    dot_nr_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_used_nat_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_used_rnd_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)

    # Strictly centered covariance accumulators (sums + second moments)
    sum_tgt = torch.zeros(T, L_sel, 768, device=device, dtype=torch.float64)
    sum_pred = torch.zeros(T, L_sel, 768, device=device, dtype=torch.float64)
    sum_res = torch.zeros(T, L_sel, 768, device=device, dtype=torch.float64)
    M_tgt = torch.zeros(T, L_sel, 768, 768, device=device, dtype=torch.float64)
    M_pred = torch.zeros(T, L_sel, 768, 768, device=device, dtype=torch.float64)
    M_res = torch.zeros(T, L_sel, 768, 768, device=device, dtype=torch.float64)

    # Exact 6-term R/W/C quadratic decomposition: [r2, w2, c2, 2rw, 2rc, 2wc, tot2]
    rw6_e = torch.zeros(T, L_sel, 7, device=device, dtype=torch.float64)
    nat_neuron_e = torch.zeros(T, L_sel, 3072, device=device, dtype=torch.float64)
    nat_w2_stats = []
    for loc_l, glob_l in enumerate(net.layer_indices):
        ls2 = base_mlp["ls2"][glob_l].double()
        w2_0 = base_mlp["W2"][glob_l].double() * ls2.view(-1, 1)
        n0 = (w2_0 * w2_0).sum(dim=0)
        nt_list, c0t_list = [], []
        for t in range(T):
            w2_t = (base_mlp["W2"][glob_l] + experts["dW2"][t, glob_l]).double() * ls2.view(-1, 1)
            nt_list.append((w2_t * w2_t).sum(dim=0))
            c0t_list.append((w2_t * w2_0).sum(dim=0))
        nat_w2_stats.append((n0, torch.stack(nt_list, dim=0), torch.stack(c0t_list, dim=0)))

    sum_h_ln2 = torch.zeros(L_sel, 768, device=device, dtype=torch.float64)
    sum_h_tilde = torch.zeros(L_sel, 768, device=device, dtype=torch.float64)
    M_h_ln2 = torch.zeros(L_sel, 768, 768, device=device, dtype=torch.float64)
    M_h_tilde = torch.zeros(L_sel, 768, 768, device=device, dtype=torch.float64)

    cls_num_stl = torch.zeros(T, T, L_sel, device=device, dtype=torch.float64)
    cls_den_stl = torch.zeros(T, T, L_sel, device=device, dtype=torch.float64)
    pat_num_stl = torch.zeros(T, T, L_sel, device=device, dtype=torch.float64)
    pat_den_stl = torch.zeros(T, T, L_sel, device=device, dtype=torch.float64)

    for s0 in range(0, n_imgs, eval_bs):
        s1 = min(n_imgs, s0 + eval_bs)
        b_sub = s1 - s0
        n_tok = b_sub * 197
        sub_idx = val_idx[s0:s1]
        dom_b = dom_all[sub_idx].to(device)
        hb4_b = hb4_all[:, sub_idx].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)

        for loc_l, glob_l in enumerate(net.layer_indices):
            bank = net.banks[loc_l]
            q_nat = bank.q_max // 2
            h_l = traj["h_ln2"][glob_l].reshape(T, n_tok, 768).float()
            dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768).float()
            out = _forward_bank_variants(bank, h_l, q_nat=q_nat)

            wf = out["w_full"].double()
            comp_e_tlcq[loc_l] += (wf * wf).sum(dim=1)
            comp_fire_lcq[loc_l] += out["used_4d"].sum(dim=(0, 1)).double()
            gate_fire_pooled_lc[loc_l] += out["g_hard"].sum(dim=(0, 1)).double()

            h_tilde_flat = out["h_tilde"].reshape(T * n_tok, 768).double()
            h_ln2_flat = h_l.reshape(T * n_tok, 768).double()
            sum_h_ln2[loc_l] += h_ln2_flat.sum(dim=0)
            sum_h_tilde[loc_l] += h_tilde_flat.sum(dim=0)
            M_h_ln2[loc_l].add_(h_ln2_flat.T @ h_ln2_flat)
            M_h_tilde[loc_l].add_(h_tilde_flat.T @ h_tilde_flat)

            dF_4d = dF_l.view(T, b_sub, 197, 768)
            h_4d = h_l.view(T, b_sub, 197, 768)
            full_4d = out["dF_full"].view(T, b_sub, 197, 768)
            err_full_4d = dF_4d - full_4d
            g_3d = out["g_hard"].view(T, b_sub, 197, C)
            u_5d = out["used_4d"].view(T, b_sub, 197, C, bank.q_max)
            yn_4d = out["y_nat"].view(T, b_sub, 197, 768)
            yr_4d = out["y_rnd"].view(T, b_sub, 197, 768)

            n0_vec, nt_mat, c0t_mat = nat_w2_stats[loc_l]
            w1_0 = base_mlp["W1"][glob_l].float()
            b1_0 = base_mlp["b1"][glob_l].float()
            w2_0 = base_mlp["W2"][glob_l].float()
            ls2_f = base_mlp["ls2"][glob_l].float()

            for t in range(T):
                mt = (dom_b == t)
                if not mt.any():
                    continue
                ec_cls = err_full_4d[:, mt, 0, :]
                dc_cls = dF_4d[:, mt, 0, :]
                ec_pat = err_full_4d[:, mt, 1:, :]
                dc_pat = dF_4d[:, mt, 1:, :]
                cls_num_stl[:, t, loc_l] += (ec_cls * ec_cls).sum(dim=(1, 2)).double()
                cls_den_stl[:, t, loc_l] += (dc_cls * dc_cls).sum(dim=(1, 2)).double()
                pat_num_stl[:, t, loc_l] += (ec_pat * ec_pat).sum(dim=(1, 2, 3)).double()
                pat_den_stl[:, t, loc_l] += (dc_pat * dc_pat).sum(dim=(1, 2, 3)).double()

                dt_in = dF_4d[t, mt].reshape(-1, 768)
                ft_in = full_4d[t, mt].reshape(-1, 768)
                rt_in = dt_in - ft_in
                den_in[t, loc_l] += (dt_in * dt_in).sum().double()
                for vn in var_names:
                    pt_in = out[f"dF_{vn}"].view(T, b_sub, 197, 768)[t, mt].reshape(-1, 768)
                    et_in = dt_in - pt_in
                    num_in[vn][t, loc_l] += (et_in * et_in).sum().double()

                gate_fire_tlc[t, loc_l] += g_3d[t, mt].sum(dim=(0, 1)).double()
                yn_t = yn_4d[t, mt].reshape(-1, 768).double()
                yr_t = yr_4d[t, mt].reshape(-1, 768).double()
                nat_e_in[t, loc_l] += (yn_t * yn_t).sum()
                rnd_e_in[t, loc_l] += (yr_t * yr_t).sum()
                dot_nr_in[t, loc_l] += (yn_t * yr_t).sum()
                l0_used_nat_in[t, loc_l] += u_5d[t, mt, :, :, :q_nat].sum().double()
                l0_used_rnd_in[t, loc_l] += u_5d[t, mt, :, :, q_nat:].sum().double()

                dt_d, ft_d, rt_d = dt_in.double(), ft_in.double(), rt_in.double()
                sum_tgt[t, loc_l] += dt_d.sum(dim=0)
                sum_pred[t, loc_l] += ft_d.sum(dim=0)
                sum_res[t, loc_l] += rt_d.sum(dim=0)
                M_tgt[t, loc_l].add_(dt_d.T @ dt_d)
                M_pred[t, loc_l].add_(ft_d.T @ ft_d)
                M_res[t, loc_l].add_(rt_d.T @ rt_d)

                ht_in = h_4d[t, mt].reshape(-1, 768)
                u0 = F.linear(ht_in, w1_0, b1_0)
                ut = F.linear(ht_in, w1_0 + experts["dW1"][t, glob_l].float(), b1_0 + experts["db1"][t, glob_l].float())
                act0 = native_gelu(u0)
                actt = native_gelu(ut)
                dact = actt - act0
                a0_d, at_d = act0.double(), actt.double()
                nat_neuron_e[t, loc_l] += (
                    (at_d * at_d).sum(dim=0) * nt_mat[t]
                    + (a0_d * a0_d).sum(dim=0) * n0_vec
                    - 2.0 * (at_d * a0_d).sum(dim=0) * c0t_mat[t]
                )
                dw2_t = experts["dW2"][t, glob_l].float()
                yr_d = (F.linear(dact, w2_0) * ls2_f).double()
                yw_d = (F.linear(act0, dw2_t) * ls2_f).double()
                yc_d = (F.linear(dact, dw2_t) * ls2_f).double()
                yt_d = yr_d + yw_d + yc_d
                rw6_e[t, loc_l, 0] += (yr_d * yr_d).sum()
                rw6_e[t, loc_l, 1] += (yw_d * yw_d).sum()
                rw6_e[t, loc_l, 2] += (yc_d * yc_d).sum()
                rw6_e[t, loc_l, 3] += 2.0 * (yr_d * yw_d).sum()
                rw6_e[t, loc_l, 4] += 2.0 * (yr_d * yc_d).sum()
                rw6_e[t, loc_l, 5] += 2.0 * (yw_d * yc_d).sum()
                rw6_e[t, loc_l, 6] += (yt_d * yt_d).sum()

        del hb4_b, traj

    # Exact Step-0 bank reconstruction to measure Native vs Random angular drift
    stats_pre = _compute_pre_ln2_stats_and_native_bias(
        wrapper, base_mlp, probe, experts, net.layer_indices, device, use_v71_calib=True
    )
    drift_by_layer = []
    for loc_l, glob_l in enumerate(net.layer_indices):
        bank_now = net.banks[loc_l]
        q_nat = bank_now.q_max // 2
        b0 = LayerCapabilityBank(c_l=C, q_max=bank_now.q_max, n_tasks=T, d_model=768).to(device)
        b0.init_native_seeded_bank(
            ln2_w=stats_pre["ln2_w"][loc_l],
            ln2_b=stats_pre["ln2_b"][loc_l],
            h_bar_mean=stats_pre["h_bar_means"][loc_l],
            h_bar_rms=stats_pre["h_bar_rms"][loc_l],
            db2_native=stats_pre["db2_native"][loc_l],
            dF_rms=float(stats_pre["dF_vec_rms"][loc_l].item()),
            W1_base=base_mlp["W1"][glob_l],
            b1_base=base_mlp["b1"][glob_l],
            W2_base=base_mlp["W2"][glob_l],
            ls2=base_mlp["ls2"][glob_l],
            dW1_tasks=experts["dW1"][:, glob_l],
            db1_tasks=experts["db1"][:, glob_l],
            dW2_tasks=experts["dW2"][:, glob_l],
            native_seed_frac=0.50,
            seed=42 + 1000 * loc_l,
        )
        e0 = F.normalize(b0.E_raw.float(), dim=-1)
        ef = F.normalize(bank_now.E_raw.float(), dim=-1)
        d0 = F.normalize(b0.D_raw.float(), dim=-1)
        df = F.normalize(bank_now.D_raw.float(), dim=-1)

        def _deg_stats(v0: torch.Tensor, vf: torch.Tensor) -> dict:
            dot = (v0 * vf).sum(dim=-1).clamp(-1.0, 1.0)
            ang = torch.rad2deg(torch.acos(dot)).reshape(-1).cpu().numpy()
            ang_abs = torch.rad2deg(torch.acos(dot.abs())).reshape(-1).cpu().numpy()
            return {
                "signed_med_deg": round(float(np.median(ang)), 2),
                "signed_mean_deg": round(float(np.mean(ang)), 2),
                "unsigned_med_deg": round(float(np.median(ang_abs)), 2),
            }

        drift_by_layer.append({
            "block": f"B{wrapper.block_indices[glob_l]+1}",
            "E_native": _deg_stats(e0[:, :q_nat], ef[:, :q_nat]),
            "E_random": _deg_stats(e0[:, q_nat:], ef[:, q_nat:]),
            "D_native": _deg_stats(d0[:, :q_nat], df[:, :q_nat]),
            "D_random": _deg_stats(d0[:, q_nat:], df[:, q_nat:]),
        })
        del b0

    diag1_layers, diag2_layers, diag3_layers, diag4_layers = [], [], [], []
    cls_3x3_stl = (cls_num_stl / cls_den_stl.clamp_min(1e-12)).cpu()
    pat_3x3_stl = (pat_num_stl / pat_den_stl.clamp_min(1e-12)).cpu()

    for loc_l, glob_l in enumerate(net.layer_indices):
        blk_name = f"B{wrapper.block_indices[glob_l]+1}"
        bank = net.banks[loc_l]
        q_l = bank.q_max
        q_nat = q_l // 2
        E_hat = F.normalize(bank.E_raw.float(), dim=-1)
        D_hat = F.normalize(bank.D_raw.float(), dim=-1)

        e_tlcq = comp_e_tlcq[loc_l] / float(n_tok_tot)
        e_ucq = e_tlcq.sum(dim=0)
        e_u = e_ucq.sum(dim=-1)
        fire_ucq = comp_fire_lcq[loc_l] / float(T * n_tok_tot)
        rel_comp_e = e_ucq / e_u.clamp_min(1e-12).unsqueeze(-1)

        # ALL 64 capabilities within-cap redundancy
        q_eff_list, q90_list, w_erank_list, r_over_q_list = [], [], [], []
        rw_r_cos_med, rw_d_cos_med, rw_d_cos_gt05, rw_d_cos_gt07 = [], [], [], []
        for u in range(C):
            eu = e_ucq[u]
            qe = _vector_erank(eu)
            q9 = _k90_count(eu)
            q_eff_list.append(qe)
            q90_list.append(q9)
            Wu = torch.sqrt(eu.clamp_min(0.0)).float().unsqueeze(-1) * D_hat[u]
            we = _vector_erank(torch.linalg.svdvals(Wu) ** 2)
            w_erank_list.append(we)
            r_over_q_list.append(we / max(qe, 1e-6))
            cr = _pairwise_abs_cos_stats(E_hat[u])
            cd = _pairwise_abs_cos_stats(D_hat[u])
            rw_r_cos_med.append(cr["median"])
            rw_d_cos_med.append(cd["median"])
            rw_d_cos_gt05.append(cd["frac_gt_05"])
            rw_d_cos_gt07.append(cd["frac_gt_07"])

        W_all_comp = torch.sqrt(e_ucq.clamp_min(0.0)).float().unsqueeze(-1) * D_hat
        E_all_comp = torch.sqrt(e_ucq.clamp_min(0.0)).float().unsqueeze(-1) * E_hat
        cross_write = _cross_cap_redundancy(W_all_comp, rel_comp_e)
        cross_read = _cross_cap_redundancy(E_all_comp, rel_comp_e)
        W_layer = W_all_comp.reshape(-1, 768)
        E_layer = E_all_comp.reshape(-1, 768)
        layer_d_erank = _spectral_stats_from_cov(W_layer.T @ W_layer)["erank"]
        layer_e_erank = _spectral_stats_from_cov(E_layer.T @ E_layer)["erank"]

        s_param_act = (bank.s.detach().abs() > bank.eps_s).any(dim=0)
        dead_comp_frac = float(((rel_comp_e < 1e-3) | (fire_ucq < 0.01)).float().mean().item())
        negligible_e_frac = float((rel_comp_e < 1e-3).float().mean().item())

        p_pooled_u = (gate_fire_pooled_lc[loc_l] / float(T * n_tok_tot)).cpu().numpy()
        p_task_tu = np.stack([(gate_fire_tlc[t, loc_l] / float(in_dom_tok_cnt[t])).cpu().numpy() for t in range(T)], axis=0)

        cf_in = {
            vn: {TASKS_3[t]: round(float((num_in[vn][t, loc_l] / den_in[t, loc_l]).item()), 6) for t in range(T)}
            for vn in ("full", "gate_open", "no_jump", "both_open")
        }

        diag1_layers.append({
            "block": blk_name,
            "q_max": q_l,
            "q_eff_energy_mean": round(float(np.mean(q_eff_list)), 2),
            "q_eff_energy_util_frac": round(float(np.mean(q_eff_list)) / q_l, 4),
            "q90_mean": round(float(np.mean(q90_list)), 2),
            "q90_util_frac": round(float(np.mean(q90_list)) / q_l, 4),
            "within_cap_write_erank_mean_all64": round(float(np.mean(w_erank_list)), 2),
            "within_cap_erank_over_qeff_all64": round(float(np.mean(r_over_q_list)), 4),
            "within_cap_read_abs_cos_med_all64": round(float(np.median(rw_r_cos_med)), 4),
            "within_cap_write_abs_cos_med_all64": round(float(np.median(rw_d_cos_med)), 4),
            "within_cap_write_frac_gt_05_all64": round(float(np.mean(rw_d_cos_gt05)), 4),
            "within_cap_write_frac_gt_07_all64": round(float(np.mean(rw_d_cos_gt07)), 4),
            "cross_cap_write_redundancy": cross_write,
            "cross_cap_read_redundancy": cross_read,
            "layer_read_erank_768": layer_e_erank,
            "layer_write_erank_768": layer_d_erank,
            "param_active_comp_frac": round(float(s_param_act.float().mean().item()), 4),
            "negligible_energy_comp_frac": round(negligible_e_frac, 4),
            "dead_or_rare_comp_frac": round(dead_comp_frac, 4),
            "theta_quantiles": _quantiles_dict(bank.theta.detach().reshape(-1).cpu().tolist()),
            "gate_fire_rate_quantiles": _quantiles_dict(p_pooled_u),
            "gate_always_on_frac_gt095": round(float((p_pooled_u > 0.95).mean()), 4),
            "gate_selective_frac_005_095": round(float(((p_pooled_u >= 0.05) & (p_pooled_u <= 0.95)).mean()), 4),
            "gate_rare_frac_lt005": round(float((p_pooled_u < 0.05).mean()), 4),
            "gate_cross_task_std_mean": round(float(np.std(p_task_tu, axis=0).mean()), 4),
            "counterfactual_in_domain_fvu": cf_in,
        })

        # Diag 2: Native (:q_nat) vs Random (q_nat:)
        s_abs = bank.s.detach().abs()
        th_d = bank.theta.detach()
        nat_e_tot = float(e_ucq[:, :q_nat].sum().item())
        rnd_e_tot = float(e_ucq[:, q_nat:].sum().item())
        in_dom_l2 = {}
        for t in range(T):
            f_full = float((num_in["full"][t, loc_l] / den_in[t, loc_l]).item())
            f_nat = float((num_in["nat_only"][t, loc_l] / den_in[t, loc_l]).item())
            f_rnd = float((num_in["rnd_only"][t, loc_l] / den_in[t, loc_l]).item())
            en = float(nat_e_in[t, loc_l].item())
            er = float(rnd_e_in[t, loc_l].item())
            cos_nr = float(dot_nr_in[t, loc_l].item() / math.sqrt(max(en * er, 1e-18)))
            in_tok_t = float(in_dom_tok_cnt[t])
            in_dom_l2[TASKS_3[t]] = {
                "fvu_full": round(f_full, 5),
                "fvu_native_only": round(f_nat, 5),
                "fvu_random_only": round(f_rnd, 5),
                "marginal_gain_native": round(f_rnd - f_full, 5),
                "marginal_gain_random": round(f_nat - f_full, 5),
                "energy_share_nat": round(en / max(en + er, 1e-18), 4),
                "energy_share_rnd": round(er / max(en + er, 1e-18), 4),
                "cos_nat_rnd": round(cos_nr, 4),
                "l0_used_nat": round(float(l0_used_nat_in[t, loc_l].item() / in_tok_t), 1),
                "l0_used_rnd": round(float(l0_used_rnd_in[t, loc_l].item() / in_tok_t), 1),
            }
        diag2_layers.append({
            "block": blk_name,
            "q_nat": q_nat,
            "pooled_energy_share_nat": round(nat_e_tot / max(nat_e_tot + rnd_e_tot, 1e-18), 4),
            "pooled_energy_share_rnd": round(rnd_e_tot / max(nat_e_tot + rnd_e_tot, 1e-18), 4),
            "mean_fire_rate_nat": round(float(fire_ucq[:, :q_nat].mean().item()), 4),
            "mean_fire_rate_rnd": round(float(fire_ucq[:, q_nat:].mean().item()), 4),
            "mean_abs_s_nat": round(float(s_abs[:, :, :q_nat].mean().item()), 5),
            "mean_abs_s_rnd": round(float(s_abs[:, :, q_nat:].mean().item()), 5),
            "mean_theta_nat": round(float(th_d[:, :q_nat].mean().item()), 3),
            "mean_theta_rnd": round(float(th_d[:, q_nat:].mean().item()), 3),
            "in_domain": in_dom_l2,
            "angular_drift": drift_by_layer[loc_l],
        })

        # Diag 3: STRICTLY CENTERED Target / Pred / Residual spectra + 5 Eigen-Bands + Exact 6-Term R/W/C
        cov_tgt_t: List[torch.Tensor] = []
        cov_res_t: List[torch.Tensor] = []
        task_spectra = {}
        bands = [(0, 32, "band_1_32"), (32, 64, "band_33_64"), (64, 160, "band_65_160"), (160, 348, "band_161_348"), (348, 768, "band_349_768")]
        for t in range(T):
            nt_c = float(in_dom_tok_cnt[t])
            mu_t = sum_tgt[t, loc_l] / nt_c
            mu_p = sum_pred[t, loc_l] / nt_c
            mu_r = sum_res[t, loc_l] / nt_c
            Ct = (M_tgt[t, loc_l] / nt_c) - torch.outer(mu_t, mu_t)
            Cp = (M_pred[t, loc_l] / nt_c) - torch.outer(mu_p, mu_p)
            Cr = (M_res[t, loc_l] / nt_c) - torch.outer(mu_r, mu_r)
            cov_tgt_t.append(Ct)
            cov_res_t.append(Cr)

            st_tgt = _spectral_stats_from_cov(Ct)
            st_prd = _spectral_stats_from_cov(Cp)
            st_res = _spectral_stats_from_cov(Cr)
            st_res_unc = _spectral_stats_from_cov(M_res[t, loc_l] / nt_c)

            tot_res_sq = float((M_res[t, loc_l].trace() / nt_c).clamp_min(1e-18).item())
            mean_shift_frac = float((mu_r * mu_r).sum().item() / tot_res_sq)

            _, u_asc = torch.linalg.eigh(0.5 * (Ct + Ct.T))
            u_desc = u_asc.flip(1)  # descending target singular directions
            cr_tr = float(Cr.trace().clamp_min(1e-18).item())
            band_proj = {}
            for b0_i, b1_i, bname in bands:
                ub = u_desc[:, b0_i:b1_i]
                band_proj[bname] = round(float((ub.T @ Cr @ ub).trace().item() / cr_tr), 4)
            band_sum = sum(band_proj.values())
            assert 0.995 <= band_sum <= 1.005, f"Band sum mismatch on {blk_name} {TASKS_3[t]}: {band_sum}"

            q_vec = rw6_e[t, loc_l]
            tot6 = float(q_vec[6].clamp_min(1e-18).item())
            ne_vec = nat_neuron_e[t, loc_l]
            task_spectra[TASKS_3[t]] = {
                "target_centered": {k: st_tgt[k] for k in ("erank", "k90", "k95", "k99", "top1_frac", "top10_frac")},
                "pred_centered": {k: st_prd[k] for k in ("erank", "k90", "k95", "k99", "top1_frac", "top10_frac")},
                "residual_centered": {k: st_res[k] for k in ("erank", "k90", "k95", "k99", "top1_frac", "top10_frac")},
                "residual_uncentered_erank": st_res_unc["erank"],
                "residual_mean_shift_frac": round(mean_shift_frac, 4),
                "res_centered_band_proj": band_proj,
                "native_mlp_N_eff_3072": round(_vector_erank(ne_vec), 1),
                "native_mlp_N90_3072": _k90_count(ne_vec),
                "rw_6term_exact": {
                    "r2": round(float(q_vec[0].item() / tot6), 4),
                    "w2": round(float(q_vec[1].item() / tot6), 4),
                    "c2": round(float(q_vec[2].item() / tot6), 4),
                    "2rw": round(float(q_vec[3].item() / tot6), 4),
                    "2rc": round(float(q_vec[4].item() / tot6), 4),
                    "2wc": round(float(q_vec[5].item() / tot6), 4),
                },
            }

        n_h = float(T * n_tok_tot)
        mu_ln2 = sum_h_ln2[loc_l] / n_h
        cov_ln2 = M_h_ln2[loc_l] / n_h - torch.outer(mu_ln2, mu_ln2)
        var_ln2 = cov_ln2.diag().clamp_min(1e-12)
        mu_til = sum_h_tilde[loc_l] / n_h
        cov_til = M_h_tilde[loc_l] / n_h - torch.outer(mu_til, mu_til)
        var_til = cov_til.diag().clamp_min(1e-12)
        lw_abs = bank.ln2_w.detach().abs().double()
        diag3_layers.append({
            "block": blk_name,
            "by_task": task_spectra,
            "ln2_conditioning": {
                "ln2_w_max_over_min": round(float((lw_abs.max() / lw_abs.min().clamp_min(1e-8)).item()), 2),
                "ln2_w_min": round(float(lw_abs.min().item()), 6),
                "h_ln2_ch_var_max_over_med": round(float((var_ln2.max() / var_ln2.median().clamp_min(1e-12)).item()), 2),
                "h_ln2_ch_var_max_over_min": round(float((var_ln2.max() / var_ln2.min().clamp_min(1e-12)).item()), 2),
                "h_tilde_ch_var_max_over_med": round(float((var_til.max() / var_til.median().clamp_min(1e-12)).item()), 2),
                "h_tilde_ch_var_max_over_min": round(float((var_til.max() / var_til.min().clamp_min(1e-12)).item()), 2),
                "h_ln2_cov_erank": _spectral_stats_from_cov(cov_ln2)["erank"],
                "h_tilde_cov_erank": _spectral_stats_from_cov(cov_til)["erank"],
            },
        })

        def _pair_overlap(mat_a: torch.Tensor, mat_b: torch.Tensor, k_sub: int = 32) -> dict:
            ca, cb = mat_a.double(), mat_b.double()
            cos_cov = float((ca * cb).sum().item() / max(float(ca.norm().item() * cb.norm().item()), 1e-18))
            _, ua = torch.linalg.eigh(0.5 * (ca + ca.T))
            _, ub = torch.linalg.eigh(0.5 * (cb + cb.T))
            ov = float((ua[:, -k_sub:].T @ ub[:, -k_sub:]).pow(2).sum().item() / float(k_sub))
            return {"cov_cos": round(cos_cov, 4), "top32_subspace_overlap": round(ov, 4)}

        res_c_ov, res_u_ov, tgt_c_ov = {}, {}, {}
        for ta, tb in ((0, 1), (0, 2), (1, 2)):
            pkey = f"{TASKS_3[ta]}_vs_{TASKS_3[tb]}"
            res_c_ov[pkey] = _pair_overlap(cov_res_t[ta], cov_res_t[tb], 32)
            res_u_ov[pkey] = _pair_overlap(M_res[ta, loc_l], M_res[tb, loc_l], 32)
            tgt_c_ov[pkey] = _pair_overlap(cov_tgt_t[ta], cov_tgt_t[tb], 32)

        diag4_layers.append({
            "block": blk_name,
            "residual_centered_overlap": res_c_ov,
            "residual_uncentered_overlap": res_u_ov,
            "target_centered_overlap": tgt_c_ov,
            "in_domain_cls_vs_patch_fvu": {
                TASKS_3[t]: {
                    "cls_fvu": round(float(cls_3x3_stl[t, t, loc_l].item()), 5),
                    "patch_fvu": round(float(pat_3x3_stl[t, t, loc_l].item()), 5),
                }
                for t in range(T)
            },
            "cars_expert_on_dtd_cls_vs_patch": {
                "cls_fvu": round(float(cls_3x3_stl[1, 0, loc_l].item()), 5),
                "patch_fvu": round(float(pat_3x3_stl[1, 0, loc_l].item()), 5),
            },
        })

    return {
        "eval_split": "val_b_fp",
        "n_images": n_imgs,
        "diag1_utilization_and_gating": diag1_layers,
        "diag2_native_vs_random": diag2_layers,
        "diag3_rank_and_ln2": diag3_layers,
        "diag4_task_overlap_and_tokens": diag4_layers,
    }


@torch.no_grad()
def run_seed_coverage_audit(
    net,
    wrapper: FrozenCLIPMLPWrapper,
    base_mlp: Dict[str, torch.Tensor],
    probe: dict,
    experts: Dict[str, object],
    device: torch.device,
    eval_bs: int = 24,
) -> dict:
    """
    Phase 2 GO/NO-GO Audit (Zero Retraining):
      Calibrate neuron rankings on init_calib (588 imgs) under Param-Norm, functional I_read, and I_full;
      evaluate exact energy coverage and top-k_pick recall on strictly held-out val_b_fp (588 imgs).
    """
    T = len(TASKS_3)
    L_sel = net.num_layers
    C = net.c_per_layer
    hb4_all = probe["hb4"]
    dom_all = probe["dom"]

    # Precompute W2 norm stats for exact vectorized I_read & I_full per layer/task/neuron
    w2_info = []
    for loc_l, glob_l in enumerate(net.layer_indices):
        ls2 = base_mlp["ls2"][glob_l].double()
        w2_0 = base_mlp["W2"][glob_l].double() * ls2.view(-1, 1)
        n0 = (w2_0 * w2_0).sum(dim=0)
        nt_list, c0t_list = [], []
        for t in range(T):
            w2_t = (base_mlp["W2"][glob_l] + experts["dW2"][t, glob_l]).double() * ls2.view(-1, 1)
            nt_list.append((w2_t * w2_t).sum(dim=0))
            c0t_list.append((w2_t * w2_0).sum(dim=0))
        w2_info.append((n0, torch.stack(nt_list, dim=0), torch.stack(c0t_list, dim=0)))

    def _accumulate_neuron_energies(split_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        iread = torch.zeros(T, L_sel, 3072, device=device, dtype=torch.float64)
        ifull = torch.zeros(T, L_sel, 3072, device=device, dtype=torch.float64)
        n_s = int(split_idx.numel())
        for s0 in range(0, n_s, eval_bs):
            s1 = min(n_s, s0 + eval_bs)
            b_sub = s1 - s0
            sub_idx = split_idx[s0:s1]
            dom_b = dom_all[sub_idx].to(device)
            traj = run_expert_trajectories(wrapper, hb4_all[:, sub_idx].to(device), experts, return_counterfactual=False)
            for loc_l, glob_l in enumerate(net.layer_indices):
                h_4d = traj["h_ln2"][glob_l].view(T, b_sub, 197, 768).float()
                w1_0, b1_0 = base_mlp["W1"][glob_l].float(), base_mlp["b1"][glob_l].float()
                n0_vec, nt_mat, c0t_mat = w2_info[loc_l]
                for t in range(T):
                    mt = (dom_b == t)
                    if not mt.any():
                        continue
                    ht = h_4d[t, mt].reshape(-1, 768)
                    act0 = native_gelu(F.linear(ht, w1_0, b1_0)).double()
                    actt = native_gelu(F.linear(ht, w1_0 + experts["dW1"][t, glob_l].float(), b1_0 + experts["db1"][t, glob_l].float())).double()
                    dact = actt - act0
                    iread[t, loc_l] += (dact * dact).sum(dim=0) * n0_vec
                    ifull[t, loc_l] += (
                        (actt * actt).sum(dim=0) * nt_mat[t]
                        + (act0 * act0).sum(dim=0) * n0_vec
                        - 2.0 * (actt * act0).sum(dim=0) * c0t_mat[t]
                    )
            del traj
        return iread, ifull

    iread_cal, ifull_cal = _accumulate_neuron_energies(probe["init_calib"])
    iread_val, ifull_val = _accumulate_neuron_energies(probe["val_b_fp"])

    rows = []
    for loc_l, glob_l in enumerate(net.layer_indices):
        blk_name = f"B{wrapper.block_indices[glob_l]+1}"
        q_nat = net.banks[loc_l].q_max // 2
        n_seed_tot = C * q_nat
        base_q, rem_q = divmod(n_seed_tot, T + 1)
        k_base = base_q + (1 if 0 < rem_q else 0)
        k_tasks = [base_q + (1 if (t + 1) < rem_q else 0) for t in range(T)]

        w1_b = base_mlp["W1"][glob_l].float()
        w2_b = base_mlp["W2"][glob_l].float()
        imp_param_list = []
        for t in range(T):
            dw1_t = experts["dW1"][t, glob_l].float()
            db1_t = experts["db1"][t, glob_l].float()
            dw2_t = experts["dW2"][t, glob_l].float()
            w1_t = w1_b + dw1_t
            w2_t = w2_b + dw2_t
            imp_t = (
                dw1_t.norm(dim=-1) * w2_t.norm(dim=0)
                + w1_t.norm(dim=-1) * dw2_t.norm(dim=0)
                + db1_t.abs() * w2_t.norm(dim=0)
            )
            imp_param_list.append(imp_t)

        by_task = {}
        union_param, union_iread, union_ifull = set(), set(), set()
        # Include Base pick indices too for union functional coverage
        imp_base_param = torch.stack(imp_param_list, dim=0).max(dim=0).values
        imp_base_iread = iread_cal[:, loc_l].max(dim=0).values
        imp_base_ifull = ifull_cal[:, loc_l].max(dim=0).values
        union_param.update(torch.topk(imp_base_param, k=k_base).indices.tolist())
        union_iread.update(torch.topk(imp_base_iread, k=k_base).indices.tolist())
        union_ifull.update(torch.topk(imp_base_ifull, k=k_base).indices.tolist())

        for t in range(T):
            kt = k_tasks[t]
            idx_p = torch.topk(imp_param_list[t], k=kt).indices
            idx_r = torch.topk(iread_cal[t, loc_l], k=kt).indices
            idx_f = torch.topk(ifull_cal[t, loc_l], k=kt).indices
            sp, sr, sf = set(idx_p.tolist()), set(idx_r.tolist()), set(idx_f.tolist())
            union_param.update(sp)
            union_iread.update(sr)
            union_ifull.update(sf)

            ir_v = iread_val[t, loc_l]
            if_v = ifull_val[t, loc_l]
            ir_tot = float(ir_v.sum().clamp_min(1e-18).item())
            if_tot = float(if_v.sum().clamp_min(1e-18).item())
            by_task[TASKS_3[t]] = {
                "k_pick": kt,
                "recall_param_vs_iread": round(len(sp & sr) / float(kt), 4),
                "recall_param_vs_ifull": round(len(sp & sf) / float(kt), 4),
                "iread_cov_param_norm": round(float(ir_v[idx_p].sum().item() / ir_tot), 4),
                "iread_cov_iread_seed": round(float(ir_v[idx_r].sum().item() / ir_tot), 4),
                "iread_cov_ifull_seed": round(float(ir_v[idx_f].sum().item() / ir_tot), 4),
                "ifull_cov_param_norm": round(float(if_v[idx_p].sum().item() / if_tot), 4),
                "ifull_cov_iread_seed": round(float(if_v[idx_r].sum().item() / if_tot), 4),
                "ifull_cov_ifull_seed": round(float(if_v[idx_f].sum().item() / if_tot), 4),
            }

        # Union coverage on Cars val_b_fp
        ir_cars = iread_val[TASKS_3.index("Cars"), loc_l]
        if_cars = ifull_val[TASKS_3.index("Cars"), loc_l]
        rows.append({
            "block": blk_name,
            "k_pick_per_source": {"Base": k_base, **{TASKS_3[t]: k_tasks[t] for t in range(T)}},
            "by_task": by_task,
            "cars_union_coverage": {
                "n_unique_param": len(union_param),
                "n_unique_iread": len(union_iread),
                "n_unique_ifull": len(union_ifull),
                "iread_cov_param_union": round(float(ir_cars[sorted(union_param)].sum().item() / float(ir_cars.sum().clamp_min(1e-18).item())), 4),
                "iread_cov_iread_union": round(float(ir_cars[sorted(union_iread)].sum().item() / float(ir_cars.sum().clamp_min(1e-18).item())), 4),
                "ifull_cov_param_union": round(float(if_cars[sorted(union_param)].sum().item() / float(if_cars.sum().clamp_min(1e-18).item())), 4),
                "ifull_cov_ifull_union": round(float(if_cars[sorted(union_ifull)].sum().item() / float(if_cars.sum().clamp_min(1e-18).item())), 4),
            },
        })
    return {"calib_split": "init_calib", "eval_split": "val_b_fp", "per_layer": rows}


@torch.no_grad()
def run_precision_matched_dev_forensics(
    net,
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    experts: Dict[str, object],
    val_preprocess,
    device: torch.device,
    bs: int = 64,
) -> dict:
    """
    Strictly precision-matched (FP32-matched AND BF16-matched) CarsVal (814 imgs) + 3-Task (6,189 imgs)
    attribution, margin forensics, B10/B11 Patch-only vs CLS-only replacement, & B12 classifier alignment.
    """
    dev_pack = build_full_dev_hb4(wrapper, heads, val_preprocess, device)
    cars_idx = TASKS_3.index("Cars")
    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    glob_to_loc = {glob_l: loc_l for loc_l, glob_l in enumerate(net.layer_indices)}

    def _eval_task_config(
        t_idx: int,
        active_glob_layers: Sequence[int],
        precision: str = "fp32",
        gate_open: bool = False,
        no_jump: bool = False,
        token_mode: str = "all",
    ) -> dict:
        """
        precision='fp32': entire B5..B12 forward (LN1, Attn, LN2, base MLP, delta, ln_post, proj) in FP32.
        precision='bf16': entire B5..B12 forward in BF16 with identical base MLP `blk.ls_2(mlp(h_l))`,
                          adding FP32 delta (dF_native or dF_hat) identically at every layer.
        """
        assert precision in ("fp32", "bf16")
        assert token_mode in ("all", "patch_only", "cls_only")
        active_set = set(int(x) for x in active_glob_layers)
        s0, s1 = dev_pack["slices"][t_idx]
        hb4_t = dev_pack["hb4_all"][:, s0:s1]
        lbl_t = dev_pack["lbl_list"][t_idx]
        head_t = dev_pack["heads"][t_idx]
        N = int(lbl_t.numel())

        lg_chunks, feat_chunks, pre_ln_b12_list, r_b12_list = [], [], [], []
        corr = 0
        for p0 in range(0, N, bs):
            p1 = min(N, p0 + bs)
            x_in = hb4_t[:, p0:p1].to(device)
            if precision == "fp32":
                x = x_in.float()
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    for l, blk_idx in enumerate(blocks):
                        blk = v.transformer.resblocks[blk_idx]
                        mlp = blk.mlp
                        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                        h_l = blk.ln_2(x)
                        u0 = F.linear(h_l, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                        y_base = blk.ls_2(F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float()))

                        ut = F.linear(h_l, mlp.c_fc.weight.float() + dW1[t_idx, l], mlp.c_fc.bias.float() + db1[t_idx, l])
                        yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[t_idx, l], mlp.c_proj.bias.float() + db2[t_idx, l])
                        dF_nat = blk.ls_2(yt) - y_base

                        if l in active_set and l in glob_to_loc:
                            bank = net.banks[glob_to_loc[l]]
                            B_now = h_l.shape[1]
                            ht = h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                            h_tilde = bank.calibrate_h_tilde(ht)
                            E_eff = bank.effective_read_vectors().view(bank.M_tot, 768)
                            D_hat = bank.unit_write_vectors().view(bank.M_tot, 768)
                            u_pre = torch.matmul(h_tilde, E_eff.T) + bank.b_enc.view(1, bank.M_tot)
                            a_j = (native_gelu(u_pre) * (u_pre > bank.theta.view(1, bank.M_tot)).float()).view(-1, bank.c_l, bank.q_max)
                            a_use = native_gelu(u_pre).view(-1, bank.c_l, bank.q_max) if no_jump else a_j
                            if gate_open:
                                w_flat = (a_use * bank.s[t_idx].unsqueeze(0)).reshape(-1, bank.M_tot)
                            else:
                                _, g_hard, _ = bank._gate_from_a(a_j)
                                w_flat = (g_hard.unsqueeze(-1) * (a_use * bank.s[t_idx].unsqueeze(0))).reshape(-1, bank.M_tot)
                            dF_hat = (torch.matmul(w_flat, D_hat) + bank.db2_native[t_idx].unsqueeze(0)).view(B_now, 197, 768).permute(1, 0, 2)
                            if token_mode == "patch_only":
                                dF_use = dF_nat.clone()
                                dF_use[1:] = dF_hat[1:]
                            elif token_mode == "cls_only":
                                dF_use = dF_nat.clone()
                                dF_use[:1] = dF_hat[:1]
                            else:
                                dF_use = dF_hat
                            if l == 7 and t_idx == cars_idx and len(active_set) == 0:
                                r_b12_list.append((dF_nat - dF_hat).permute(1, 0, 2)[:, 0].cpu())
                        else:
                            dF_use = dF_nat
                            if l == 7 and t_idx == cars_idx and 7 in glob_to_loc and len(active_set) == 0:
                                bank = net.banks[glob_to_loc[7]]
                                B_now = h_l.shape[1]
                                dF_hat = bank.forward_layer_single_task(
                                    t_idx, h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                                ).view(B_now, 197, 768).permute(1, 0, 2)
                                r_b12_list.append((dF_nat - dF_hat).permute(1, 0, 2)[:, 0].cpu())
                        x = x + y_base + dF_use
                    xf = x.permute(1, 0, 2)
                    xp = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                    if t_idx == cars_idx and r_b12_list:
                        pre_ln_b12_list.append(xp.cpu())
                    xf = v.ln_post(xp)
                    if v.proj is not None:
                        xf = xf @ v.proj
            else:
                x = x_in.to(dtype=torch.bfloat16)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                    for l, blk_idx in enumerate(blocks):
                        blk = v.transformer.resblocks[blk_idx]
                        mlp = blk.mlp
                        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                        h_l = blk.ln_2(x)
                        y_base = blk.ls_2(mlp(h_l))
                        with torch.amp.autocast(device_type=device.type, enabled=False):
                            if l in active_set and l in glob_to_loc:
                                bank = net.banks[glob_to_loc[l]]
                                B_now = h_l.shape[1]
                                dF_delta = bank.forward_layer_single_task(
                                    t_idx, h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                                ).view(B_now, 197, 768).permute(1, 0, 2)
                            else:
                                h32 = h_l.float()
                                u0 = F.linear(h32, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                                ut = F.linear(h32, mlp.c_fc.weight.float() + dW1[t_idx, l], mlp.c_fc.bias.float() + db1[t_idx, l])
                                y0 = F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())
                                yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[t_idx, l], mlp.c_proj.bias.float() + db2[t_idx, l])
                                dF_delta = blk.ls_2(yt - y0).float()
                            x = (x.float() + y_base.float() + dF_delta).to(torch.bfloat16)
                    xf = x.permute(1, 0, 2)
                    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                    xf = v.ln_post(xf)
                    if v.proj is not None:
                        xf = xf @ v.proj
            lg = head_t(xf.float())
            lg_chunks.append(lg.cpu())
            feat_chunks.append(xf.float().cpu())
            corr += int((lg.argmax(dim=-1) == lbl_t[p0:p1]).sum().item())

        logits = torch.cat(lg_chunks, dim=0)
        feats = torch.cat(feat_chunks, dim=0)
        # Margin: true_logit - max_{c != true} logit
        lbl_cpu = lbl_t.cpu()
        true_l = logits.gather(1, lbl_cpu.unsqueeze(1)).squeeze(1)
        mask_other = F.one_hot(lbl_cpu, num_classes=logits.shape[1]).bool()
        max_other = logits.masked_fill(mask_other, -1e9).max(dim=1).values
        margin = true_l - max_other

        out = {
            "acc_pp": 100.0 * corr / float(N),
            "logits": logits,
            "feats": feats,
            "margin": margin,
            "margin_stats": {
                "mean": round(float(margin.mean().item()), 4),
                "median": round(float(margin.median().item()), 4),
                "p10": round(float(np.percentile(margin.numpy(), 10)), 4),
                "frac_neg": round(float((margin < 0.0).float().mean().item()), 4),
            },
        }
        if pre_ln_b12_list and r_b12_list:
            out["pre_ln_b12"] = torch.cat(pre_ln_b12_list, dim=0)
            out["r_b12_cls"] = torch.cat(r_b12_list, dim=0)
        return out

    # 1. Three-Task Strict FP32-Matched check (6,189 imgs)
    three_task_fp32 = {}
    for t_idx, tname in enumerate(TASKS_3):
        r_nat = _eval_task_config(t_idx, [], precision="fp32")
        r_all = _eval_task_config(t_idx, [0, 1, 2, 3, 4, 5, 6, 7], precision="fp32")
        three_task_fp32[tname] = {
            "native_fp32_acc": round(r_nat["acc_pp"], 3),
            "all8_fp32_acc": round(r_all["acc_pp"], 3),
            "delta_pp": round(r_all["acc_pp"] - r_nat["acc_pp"], 3),
            "margin_native": r_nat["margin_stats"],
            "margin_all8": r_all["margin_stats"],
        }
    nat_macro = sum(three_task_fp32[t]["native_fp32_acc"] for t in TASKS_3) / 3.0
    all_macro = sum(three_task_fp32[t]["all8_fp32_acc"] for t in TASKS_3) / 3.0
    three_task_fp32["macro"] = {
        "native_fp32_acc": round(nat_macro, 3),
        "all8_fp32_acc": round(all_macro, 3),
        "delta_pp": round(all_macro - nat_macro, 4),
    }

    # 2. CarsVal (814 imgs) Strict FP32-Matched AND BF16-Matched Attribution
    lbl_cars = dev_pack["lbl_list"][cars_idx].cpu()
    fp32_configs = [
        ("Native", [], False, False, "all"),
        ("B5_only", [0], False, False, "all"),
        ("B6_only", [1], False, False, "all"),
        ("B7_only", [2], False, False, "all"),
        ("B8_only", [3], False, False, "all"),
        ("B9_only", [4], False, False, "all"),
        ("B10_only", [5], False, False, "all"),
        ("B11_only", [6], False, False, "all"),
        ("B12_only", [7], False, False, "all"),
        ("B5_B8_B12_only", [0, 1, 2, 3, 7], False, False, "all"),
        ("B9_B11_only", [4, 5, 6], False, False, "all"),
        ("B10_B11_only", [5, 6], False, False, "all"),
        ("B10_B11_patch_only", [5, 6], False, False, "patch_only"),
        ("B10_B11_cls_only", [5, 6], False, False, "cls_only"),
        ("All_8", [0, 1, 2, 3, 4, 5, 6, 7], False, False, "all"),
        ("All_8_gate_open", [0, 1, 2, 3, 4, 5, 6, 7], True, False, "all"),
        ("All_8_no_jump", [0, 1, 2, 3, 4, 5, 6, 7], False, True, "all"),
        ("All_8_both_open", [0, 1, 2, 3, 4, 5, 6, 7], True, True, "all"),
    ]
    fp32_rows, fp32_packs = [], {}
    for name, l_sel, g_op, nj, tmode in fp32_configs:
        res = _eval_task_config(cars_idx, l_sel, precision="fp32", gate_open=g_op, no_jump=nj, token_mode=tmode)
        st = _cars_per_class_stats(res["logits"], lbl_cars)
        fp32_rows.append({
            "config": name,
            "acc_pp": round(res["acc_pp"], 3),
            "mean_class_acc_pp": st["mean_class_acc_pp"],
            "std_class_acc_pp": st["std_class_acc_pp"],
            "frac_ge_80": st["frac_classes_ge_80"],
            "margin": res["margin_stats"],
        })
        fp32_packs[name] = res

    bf16_names = ["Native", "B9_only", "B10_only", "B11_only", "B12_only", "B5_B8_B12_only", "B9_B11_only", "B10_B11_only", "All_8"]
    bf16_rows, bf16_map = [], {}
    cfg_dict = {c[0]: c[1] for c in fp32_configs}
    for name in bf16_names:
        res = _eval_task_config(cars_idx, cfg_dict[name], precision="bf16")
        bf16_rows.append({"config": name, "acc_pp": round(res["acc_pp"], 3), "margin": res["margin_stats"]})
        bf16_map[name] = res["acc_pp"]

    fp32_map = {r["config"]: fp32_packs[r["config"]]["acc_pp"] for r in fp32_rows}
    inter_fp32 = (fp32_map["Native"] - fp32_map["All_8"]) - (
        (fp32_map["Native"] - fp32_map["B9_B11_only"]) + (fp32_map["Native"] - fp32_map["B5_B8_B12_only"])
    )
    inter_bf16 = (bf16_map["Native"] - bf16_map["All_8"]) - (
        (bf16_map["Native"] - bf16_map["B9_B11_only"]) + (bf16_map["Native"] - bf16_map["B5_B8_B12_only"])
    )

    # 3. CLS final representation drift under B10_B11_patch_only vs cls_only
    f_nat = fp32_packs["Native"]["feats"]
    f_pat = fp32_packs["B10_B11_patch_only"]["feats"]
    f_cls = fp32_packs["B10_B11_cls_only"]["feats"]
    patch_vs_cls_leak = {
        "B10_B11_patch_only_acc_pp": round(fp32_map["B10_B11_patch_only"], 3),
        "B10_B11_cls_only_acc_pp": round(fp32_map["B10_B11_cls_only"], 3),
        "B10_B11_both_acc_pp": round(fp32_map["B10_B11_only"], 3),
        "final_cls_feat_rel_l2_patch_only": round(float((f_nat - f_pat).norm(dim=-1).mean() / f_nat.norm(dim=-1).mean()), 4),
        "final_cls_feat_rel_l2_cls_only": round(float((f_nat - f_cls).norm(dim=-1).mean() / f_nat.norm(dim=-1).mean()), 4),
        "final_cls_feat_cos_patch_only": round(float(F.cosine_similarity(f_nat, f_pat, dim=-1).mean().item()), 4),
        "final_cls_feat_cos_cls_only": round(float(F.cosine_similarity(f_nat, f_cls, dim=-1).mean().item()), 4),
    }

    # 4. B12 residual classifier-sensitivity check (exact margin perturbation vs norm-matched random residual)
    x_pre = fp32_packs["Native"]["pre_ln_b12"].to(device)
    r_b12 = fp32_packs["Native"]["r_b12_cls"].to(device)
    head_cars = dev_pack["heads"][cars_idx]
    lbl_gpu = lbl_cars.to(device)

    def _margin_from_pre_ln(x_p: torch.Tensor) -> torch.Tensor:
        xf = v.ln_post(x_p)
        if v.proj is not None:
            xf = xf @ v.proj
        lg = head_cars(xf.float())
        tl = lg.gather(1, lbl_gpu.unsqueeze(1)).squeeze(1)
        mo = lg.masked_fill(F.one_hot(lbl_gpu, num_classes=lg.shape[1]).bool(), -1e9).max(dim=1).values
        return tl - mo

    m_nat_b12 = _margin_from_pre_ln(x_pre)
    m_sub_b12 = _margin_from_pre_ln(x_pre - r_b12)
    dm_real = (m_nat_b12 - m_sub_b12).abs()
    rng_g = torch.Generator(device="cpu").manual_seed(73)
    r_norms = r_b12.norm(dim=-1, keepdim=True)
    dm_rand_acc = torch.zeros_like(dm_real)
    for _ in range(16):
        rr = F.normalize(torch.randn(r_b12.shape, generator=rng_g), dim=-1).to(device) * r_norms
        dm_rand_acc += (m_nat_b12 - _margin_from_pre_ln(x_pre - rr)).abs() / 16.0
    b12_cls_align = {
        "mean_abs_margin_shift_real_r_b12": round(float(dm_real.mean().item()), 4),
        "mean_abs_margin_shift_norm_matched_random": round(float(dm_rand_acc.mean().item()), 4),
        "classifier_sensitivity_ratio_real_over_rand": round(float(dm_real.mean().item() / max(float(dm_rand_acc.mean().item()), 1e-8)), 3),
        "b12_only_mean_margin_drop": round(float((fp32_packs["Native"]["margin"] - fp32_packs["B12_only"]["margin"]).mean().item()), 4),
    }

    # 5. Image-level correlation between margin drop (Native - All_8) and B10/B11 FVU
    hb4_cars = dev_pack["hb4_all"][:, dev_pack["slices"][cars_idx][0] : dev_pack["slices"][cars_idx][1]]
    fvu_b10_b11 = torch.zeros(int(lbl_cars.numel()), 2, dtype=torch.float64)
    for p0 in range(0, int(lbl_cars.numel()), 32):
        p1 = min(int(lbl_cars.numel()), p0 + 32)
        x = hb4_cars[:, p0:p1].to(device, dtype=torch.float32)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            for l, blk_idx in enumerate(blocks):
                blk = v.transformer.resblocks[blk_idx]
                mlp = blk.mlp
                x_mid = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x_mid)
                u0 = F.linear(h_l, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                y0 = F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())
                ut = F.linear(h_l, mlp.c_fc.weight.float() + dW1[cars_idx, l], mlp.c_fc.bias.float() + db1[cars_idx, l])
                yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[cars_idx, l], mlp.c_proj.bias.float() + db2[cars_idx, l])
                dF_nat = blk.ls_2(yt - y0).permute(1, 0, 2)
                if l in (5, 6) and l in glob_to_loc:
                    B_now = h_l.shape[1]
                    dF_hat = net.banks[glob_to_loc[l]].forward_layer_single_task(
                        cars_idx, h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                    ).view(B_now, 197, 768)
                    err = dF_nat - dF_hat
                    fvu_b10_b11[p0:p1, l - 5] = ((err * err).sum(dim=(1, 2)) / (dF_nat * dF_nat).sum(dim=(1, 2)).clamp_min(1e-8)).cpu().double()
                x = x_mid + blk.ls_2(yt)

    dm_all8 = (fp32_packs["Native"]["margin"] - fp32_packs["All_8"]["margin"]).numpy()
    mean_b10_11 = fvu_b10_b11.mean(dim=1).numpy()
    pearson_r = float(np.corrcoef(dm_all8, mean_b10_11)[0, 1])

    preds_n = fp32_packs["Native"]["logits"].argmax(dim=-1).numpy()
    preds_a = fp32_packs["All_8"]["logits"].argmax(dim=-1).numpy()
    lbl_np = lbl_cars.numpy()

    return {
        "three_task_fp32_matched": three_task_fp32,
        "cars_fp32_matched_attribution": fp32_rows,
        "cars_bf16_matched_attribution": bf16_rows,
        "super_additive_interaction_pp": {
            "fp32_matched": round(inter_fp32, 4),
            "bf16_matched": round(inter_bf16, 4),
        },
        "b10_b11_patch_to_cls_leak": patch_vs_cls_leak,
        "b12_classifier_alignment": b12_cls_align,
        "margin_drop_vs_b10_11_fvu_pearson_r": round(pearson_r, 4),
        "n_broken_fp32_matched": int(((preds_n == lbl_np) & (preds_a != lbl_np)).sum()),
        "n_recovered_fp32_matched": int(((preds_n != lbl_np) & (preds_a == lbl_np)).sum()),
    }


def make_forensics_figure(out_png: str, vb: dict, sc: dict, pm: dict) -> None:
    plt.rcParams.update({"font.size": 9.1, "axes.titlesize": 10.2, "axes.titleweight": "bold", "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 12.0), dpi=300)
    fig.subplots_adjust(hspace=0.40, wspace=0.30, top=0.90, bottom=0.08, left=0.11, right=0.97)

    d1 = vb["diag1_utilization_and_gating"]
    d2 = vb["diag2_native_vs_random"]
    d3 = vb["diag3_rank_and_ln2"]
    blocks = [r["block"] for r in d1]
    xl = np.arange(len(blocks))

    # Panel A: Strictly Precision-Matched FP32 vs BF16 CarsVal Attribution
    ax1 = axes[0, 0]
    bf_map = {r["config"]: r["acc_pp"] for r in pm["cars_bf16_matched_attribution"]}
    fp_sel = [r for r in pm["cars_fp32_matched_attribution"] if r["config"] in (
        "Native", "B5_only", "B8_only", "B9_only", "B10_only", "B11_only", "B12_only",
        "B5_B8_B12_only", "B9_B11_only", "B10_B11_only", "B10_B11_patch_only", "B10_B11_cls_only", "All_8", "All_8_gate_open"
    )]
    ya = np.arange(len(fp_sel))
    h = 0.36
    fp_vals = [r["acc_pp"] for r in fp_sel]
    bf_vals = [bf_map.get(r["config"], np.nan) for r in fp_sel]
    ax1.barh(ya - h / 2, fp_vals, height=h, color="#2b83ba", label="Strict FP32-Matched")
    ax1.barh(ya + h / 2, [0.0 if np.isnan(v) else v for v in bf_vals], height=h, color="#fdae61",
             alpha=0.9, label="Strict BF16-Matched")
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r["config"] for r in fp_sel], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlim(79.5, 90.2)
    ax1.set_xlabel("CarsVal (814 imgs) Real CLIP Accuracy (%)")
    for i, v in enumerate(fp_vals):
        ax1.text(v + 0.12, i - h / 2, f"{v:.2f}%", va="center", fontsize=7.0)
    inter = pm["super_additive_interaction_pp"]
    plk = pm["b10_b11_patch_to_cls_leak"]
    ax1.set_title(
        f"A. Strict Precision-Matched CarsVal Attribution & Patch->CLS Leak\n"
        f"Inter FP32={inter['fp32_matched']:+.2f}pp / BF16={inter['bf16_matched']:+.2f}pp | "
        f"PatchOnly={plk['B10_B11_patch_only_acc_pp']:.2f}% vs CLSOnly={plk['B10_B11_cls_only_acc_pp']:.2f}%"
    )
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)
    ax1.grid(axis="x", ls="--", alpha=0.35)

    # Panel B: Centered Residual Energy across 5 Orthogonal Target Eigen-Bands (Cars In-Dom)
    ax2 = axes[0, 1]
    band_keys = ["band_1_32", "band_33_64", "band_65_160", "band_161_348", "band_349_768"]
    band_lbls = ["Top 1-32", "33-64", "65-160", "161-348", "Tail 349-768"]
    band_cols = ["#4575b4", "#74add1", "#fee090", "#f46d43", "#a50026"]
    bottom = np.zeros(len(blocks))
    for bk, bl, bc in zip(band_keys, band_lbls, band_cols):
        vals = np.array([100.0 * r["by_task"]["Cars"]["res_centered_band_proj"][bk] for r in d3])
        ax2.bar(xl, vals, bottom=bottom, width=0.58, color=bc, label=bl)
        bottom += vals
    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"{r['block']}\n(er={r['by_task']['Cars']['target_centered']['erank']:.0f})" for r in d3], fontsize=8.0)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Centered Residual Energy Share (%)")
    b10_c, b11_c = d3[5]["by_task"]["Cars"], d3[6]["by_task"]["Cars"]
    ax2.set_title(
        f"B. Centered Residual Spectrum across Target Eigen-Bands (Cars)\n"
        f"B10/B11 65-348 Share={100*(b10_c['res_centered_band_proj']['band_65_160']+b10_c['res_centered_band_proj']['band_161_348']):.1f}% / "
        f"{100*(b11_c['res_centered_band_proj']['band_65_160']+b11_c['res_centered_band_proj']['band_161_348']):.1f}%"
    )
    ax2.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.95, fontsize=7.6)
    ax2.grid(axis="y", ls="--", alpha=0.35)

    # Panel C: Phase 2 Readiness — Param-Norm vs Data-Driven I_read / I_full Coverage on val_b_fp (Cars)
    ax3 = axes[1, 0]
    sc_rows = sc["per_layer"]
    ir_p = [100.0 * r["by_task"]["Cars"]["iread_cov_param_norm"] for r in sc_rows]
    ir_r = [100.0 * r["by_task"]["Cars"]["iread_cov_iread_seed"] for r in sc_rows]
    if_p = [100.0 * r["by_task"]["Cars"]["ifull_cov_param_norm"] for r in sc_rows]
    if_f = [100.0 * r["by_task"]["Cars"]["ifull_cov_ifull_seed"] for r in sc_rows]
    ax3.plot(xl, ir_r, marker="o", lw=2.3, color="#1b9e77", label="I_read Cov (Functional I_read Seed)")
    ax3.plot(xl, ir_p, marker="s", lw=2.1, ls="--", color="#d95f02", label="I_read Cov (Current Param-Norm Seed)")
    ax3.plot(xl, if_f, marker="^", lw=2.0, color="#2b83ba", label="I_full Cov (Functional I_full Seed)")
    ax3.plot(xl, if_p, marker="d", lw=1.8, ls=":", color="#7570b3", label="I_full Cov (Current Param-Norm Seed)")
    ax3.set_xticks(xl)
    ax3.set_xticklabels([f"{r['block']}\n(k={r['by_task']['Cars']['k_pick']})" for r in sc_rows], fontsize=8.0)
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("val_b_fp Functional Energy Captured (%)")
    ax3.set_title(
        f"C. Phase 2 Readiness: Param-Norm vs Functional Seed Coverage (Cars)\n"
        f"B10 I_read Cov: {ir_p[5]:.1f}% -> {ir_r[5]:.1f}% | B11 I_read Cov: {ir_p[6]:.1f}% -> {ir_r[6]:.1f}%"
    )
    ax3.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.8)
    ax3.grid(True, ls="--", alpha=0.35)

    # Panel D: All-64 Within/Cross-Cap Redundancy & Native/Random Leave-Half-Out
    ax4 = axes[1, 1]
    ax4.plot(xl, [100 * r["within_cap_erank_over_qeff_all64"] for r in d1], marker="o", lw=2.1, color="#1b9e77", label="Within-Cap Write erank/q_eff (All 64)")
    ax4.plot(xl, [100 * r["cross_cap_write_redundancy"]["subspace_cos_med"] for r in d1], marker="s", lw=2.0, color="#d95f02", label="Cross-Cap Write Subspace |cos| med")
    ax4.plot(xl, [100 * r["cross_cap_write_redundancy"]["nn_comp_cos_med"] for r in d1], marker="^", lw=2.0, color="#7570b3", label="Cross-Cap NN Write |cos| med")
    ax4.plot(xl, [100 * r["in_domain"]["Cars"]["fvu_native_only"] for r in d2], marker="d", lw=1.8, ls="--", color="#2b83ba", label="Native-Only FVU (%)")
    ax4.plot(xl, [100 * r["in_domain"]["Cars"]["fvu_random_only"] for r in d2], marker="v", lw=1.8, ls="--", color="#e7298a", label="Random-Only FVU (%)")
    ax4.set_xticks(xl)
    ax4.set_xticklabels(blocks)
    ax4.set_ylim(0, 118)
    ax4.set_ylabel("Percentage (%)")
    ax4.set_title(
        f"D. All-64 Within/Cross-Cap Redundancy & Native vs Random FVU\n"
        f"B10/B11 Cross-Cap NN |cos| med={d1[5]['cross_cap_write_redundancy']['nn_comp_cos_med']:.3f}/{d1[6]['cross_cap_write_redundancy']['nn_comp_cos_med']:.3f} | "
        f"L0_u Nat/Rnd B11={d2[6]['in_domain']['Cars']['l0_used_nat']:.0f}/{d2[6]['in_domain']['Cars']['l0_used_rnd']:.0f}"
    )
    ax4.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=7.2)
    ax4.grid(True, ls="--", alpha=0.35)

    fig.suptitle("MHRON 7.2 Phase-1 Forensic Audit (Strict FP32/BF16 Matched, Centered Spectra, All-64 Redundancy, Functional Seed Cov)", fontsize=12.2, fontweight="bold", y=0.97)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf32_state = disable_tf32()

    net, _ = load_capability_ckpt(args.ckpt, device)
    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    experts = load_phase0_experts(device=device)
    base_mlp = wrapper.get_base_mlp_params(device=device)
    probe = build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, device=device, seed=args.seed)

    print("[Phase 1.1] Running val_b_fp (588 imgs x 197 tok) centered spectra, all-64 redundancy & R/W/C...", flush=True)
    vb = run_val_b_forensics(net, wrapper, base_mlp, probe, experts, device, eval_bs=24)

    print("[Phase 1.2] Running Phase 2 seed coverage audit (Param-Norm vs I_read / I_full on init_calib -> val_b_fp)...", flush=True)
    sc = run_seed_coverage_audit(net, wrapper, base_mlp, probe, experts, device, eval_bs=24)

    print("[Phase 1.3] Running strictly precision-matched FP32 & BF16 Dev attribution, margin & Patch->CLS leak...", flush=True)
    pm = run_precision_matched_dev_forensics(net, wrapper, heads, experts, enc.val_preprocess, device, bs=64)

    out_png = os.path.join(args.out_dir, "mhron72_b9_b11_forensics.png")
    make_forensics_figure(out_png, vb, sc, pm)

    payload = {
        "ckpt": args.ckpt,
        "ckpt_sha256": sha256_file(args.ckpt),
        "git_commit": get_git_commit(),
        "tf32_state": tf32_state,
        "val_b_forensics": vb,
        "seed_coverage_audit": sc,
        "precision_matched_dev_forensics": pm,
        "out_png": out_png,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(args.out_dir, "diagnose_v72_expression.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[DONE] Saved {out_json} & {out_png} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
