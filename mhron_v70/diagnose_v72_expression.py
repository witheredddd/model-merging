"""
MHRON 7.2 B9-B11 Expression & Cars 196-Class Forensics Diagnostic (Strictly Read-Only).

Freezes capability_crosscoder.pt (ec7739b) with ZERO retraining or loss/architecture edits
and answers five core diagnostic questions over independent val_b_fp (588 imgs, 197 tokens)
and CarsVal (814 imgs, 192 classes):
  1. RW component utilization, within-capability write redundancy, and gate selectivity
     (+ zero-retraining gate_open / no_jump_cutoff / both_open counterfactuals).
  2. 50% Native seed (:q_nat) vs 50% Random (q_nat:) additive energy, leave-half-out FVU,
     and exact Step-0 -> Step-1500 angular drift.
  3. Target vs Residual effective rank (erank, k90/95/99), Native Phase 0 MLP complexity
     (N_nat_eff, Read-shift vs Write-shift vs Cross-term), and Pre-LN2 inverse-scaling conditioning.
  4. Task-stratified residual subspace overlap (DTD vs Cars vs MNIST) & CLS vs Patch FVU.
  5. CarsVal 814-img layer-by-layer Real CLIP Dev attribution & 196-class failure forensics.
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
from capability_lorentz_net import LayerCapabilityBank, safe_signed_scale  # noqa: E402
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
    """Shannon effective rank of a 1D non-negative vector."""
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
    """Pairwise |cos| summary over [M, D] vectors."""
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


@torch.no_grad()
def _forward_bank_variants(
    bank: LayerCapabilityBank,
    h_ln2: torch.Tensor,
    q_nat: int,
) -> Dict[str, torch.Tensor]:
    """Single shared forward over [T, N_tok, 768] returning full, native/random halves, and gate/theta counterfactuals."""
    T, N_tok, _ = h_ln2.shape
    h_tilde = bank.calibrate_h_tilde(h_ln2)
    E_eff = bank.effective_read_vectors().view(bank.M_tot, bank.d_model)
    D_hat = bank.unit_write_vectors().view(bank.M_tot, bank.d_model)
    u_pre = torch.matmul(h_tilde, E_eff.T) + bank.b_enc.view(1, 1, bank.M_tot)

    th_flat = bank.theta.view(1, 1, bank.M_tot)
    a_jump = (native_gelu(u_pre) * (u_pre > th_flat).float()).view(T, N_tok, bank.c_l, bank.q_max)
    a_gelu = native_gelu(u_pre).view(T, N_tok, bank.c_l, bank.q_max)

    _, g_hard, _ = bank._gate_from_a(a_jump)
    s_exp = bank.s[:, None, :, :]  # [T, 1, C_l, q_max]

    ca_jump = a_jump * s_exp
    ca_gelu = a_gelu * s_exp
    db2 = bank.db2_native[:, None, :]

    def _dec(w_4d: torch.Tensor) -> torch.Tensor:
        return torch.matmul(w_4d.reshape(T * N_tok, bank.M_tot), D_hat).view(T, N_tok, bank.d_model)

    w_full = g_hard.unsqueeze(-1) * ca_jump
    dF_full = _dec(w_full) + db2
    dF_gate_open = _dec(ca_jump) + db2
    dF_no_jump = _dec(g_hard.unsqueeze(-1) * ca_gelu) + db2
    dF_both_open = _dec(ca_gelu) + db2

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
        "a_jump": a_jump,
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
    """Diagnostics 1-4 in a single clean FP32 pass over strictly independent val_b_fp (588 imgs x 197 tok)."""
    T = len(TASKS_3)
    L_sel = net.num_layers
    C = net.c_per_layer
    val_idx = probe["val_b_fp"]
    dom_all = probe["dom"]
    hb4_all = probe["hb4"]
    n_imgs = int(val_idx.numel())
    n_tok_tot = n_imgs * 197
    in_dom_tok_cnt = [int((dom_all[val_idx] == t).sum().item()) * 197 for t in range(T)]

    # Diag 1 accumulators
    comp_e_tlcq = [torch.zeros(T, C, net.banks[l].q_max, device=device, dtype=torch.float64) for l in range(L_sel)]
    comp_in_e_lcq = [torch.zeros(C, net.banks[l].q_max, device=device, dtype=torch.float64) for l in range(L_sel)]
    comp_fire_lcq = [torch.zeros(C, net.banks[l].q_max, device=device, dtype=torch.float64) for l in range(L_sel)]
    gate_fire_tlc = torch.zeros(T, L_sel, C, device=device, dtype=torch.float64)
    gate_fire_pooled_lc = torch.zeros(L_sel, C, device=device, dtype=torch.float64)

    var_names = ("full", "gate_open", "no_jump", "both_open", "nat_only", "rnd_only")
    num_in = {k: torch.zeros(T, L_sel, device=device, dtype=torch.float64) for k in var_names}
    num_pool = {k: torch.zeros(T, L_sel, device=device, dtype=torch.float64) for k in var_names}
    den_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    den_pool = torch.zeros(T, L_sel, device=device, dtype=torch.float64)

    # Diag 2 accumulators
    nat_e_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    rnd_e_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    dot_nr_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_used_nat_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_used_rnd_in = torch.zeros(T, L_sel, device=device, dtype=torch.float64)

    # Diag 3 accumulators (in-domain covariances + native neuron/RW decomposition + pre-LN2 conditioning)
    M_tgt = torch.zeros(T, L_sel, 768, 768, device=device, dtype=torch.float64)
    M_pred = torch.zeros(T, L_sel, 768, 768, device=device, dtype=torch.float64)
    M_res = torch.zeros(T, L_sel, 768, 768, device=device, dtype=torch.float64)

    nat_neuron_e = torch.zeros(T, L_sel, 3072, device=device, dtype=torch.float64)
    rw_decomp_e = torch.zeros(T, L_sel, 4, device=device, dtype=torch.float64)  # read, write, cross, total_mlp_nofb2

    # Pre-extract per-neuron output norms for fast native complexity decomposition
    nat_w2_stats = []
    for loc_l, glob_l in enumerate(net.layer_indices):
        ls2 = base_mlp["ls2"][glob_l].double()
        w2_0 = base_mlp["W2"][glob_l].double() * ls2.view(-1, 1)  # [768, 3072]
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

    # Diag 4 accumulators (CLS vs Patch FVU)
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

            # Diag 1: component energies & gate firing
            wf = out["w_full"].double()
            comp_e_tlcq[loc_l] += (wf * wf).sum(dim=1)
            comp_fire_lcq[loc_l] += out["used_4d"].sum(dim=(0, 1)).double()
            gate_fire_pooled_lc[loc_l] += out["g_hard"].sum(dim=(0, 1)).double()

            den_pool[:, loc_l] += (dF_l * dF_l).sum(dim=(1, 2)).double()
            for vn in var_names:
                err_p = dF_l - out[f"dF_{vn}"]
                num_pool[vn][:, loc_l] += (err_p * err_p).sum(dim=(1, 2)).double()

            h_tilde_flat = out["h_tilde"].reshape(T * n_tok, 768).double()
            h_ln2_flat = h_l.reshape(T * n_tok, 768).double()
            sum_h_ln2[loc_l] += h_ln2_flat.sum(dim=0)
            sum_h_tilde[loc_l] += h_tilde_flat.sum(dim=0)
            M_h_ln2[loc_l].add_(h_ln2_flat.T @ h_ln2_flat)
            M_h_tilde[loc_l].add_(h_tilde_flat.T @ h_tilde_flat)

            # Per-task image slicing for In-Domain & 3x3 CLS/Patch split
            dF_4d = dF_l.view(T, b_sub, 197, 768)
            h_4d = h_l.view(T, b_sub, 197, 768)
            full_4d = out["dF_full"].view(T, b_sub, 197, 768)
            err_full_4d = dF_4d - full_4d
            wf_5d = out["w_full"].view(T, b_sub, 197, C, bank.q_max)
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
                # 3x3 CLS vs Patch across all experts s on input task t
                ec_cls = err_full_4d[:, mt, 0, :]
                dc_cls = dF_4d[:, mt, 0, :]
                ec_pat = err_full_4d[:, mt, 1:, :]
                dc_pat = dF_4d[:, mt, 1:, :]
                cls_num_stl[:, t, loc_l] += (ec_cls * ec_cls).sum(dim=(1, 2)).double()
                cls_den_stl[:, t, loc_l] += (dc_cls * dc_cls).sum(dim=(1, 2)).double()
                pat_num_stl[:, t, loc_l] += (ec_pat * ec_pat).sum(dim=(1, 2, 3)).double()
                pat_den_stl[:, t, loc_l] += (dc_pat * dc_pat).sum(dim=(1, 2, 3)).double()

                # In-domain expert t on input t
                dt_in = dF_4d[t, mt].reshape(-1, 768)
                ft_in = full_4d[t, mt].reshape(-1, 768)
                rt_in = dt_in - ft_in
                den_in[t, loc_l] += (dt_in * dt_in).sum().double()
                for vn in var_names:
                    pt_in = out[f"dF_{vn}"].view(T, b_sub, 197, 768)[t, mt].reshape(-1, 768)
                    et_in = dt_in - pt_in
                    num_in[vn][t, loc_l] += (et_in * et_in).sum().double()

                wf_t = wf_5d[t, mt].double()
                comp_in_e_lcq[loc_l] += (wf_t * wf_t).sum(dim=(0, 1))
                gate_fire_tlc[t, loc_l] += g_3d[t, mt].sum(dim=(0, 1)).double()

                yn_t = yn_4d[t, mt].reshape(-1, 768).double()
                yr_t = yr_4d[t, mt].reshape(-1, 768).double()
                nat_e_in[t, loc_l] += (yn_t * yn_t).sum()
                rnd_e_in[t, loc_l] += (yr_t * yr_t).sum()
                dot_nr_in[t, loc_l] += (yn_t * yr_t).sum()
                l0_used_nat_in[t, loc_l] += u_5d[t, mt, :, :, :q_nat].sum().double()
                l0_used_rnd_in[t, loc_l] += u_5d[t, mt, :, :, q_nat:].sum().double()

                dt_d = dt_in.double()
                ft_d = ft_in.double()
                rt_d = rt_in.double()
                M_tgt[t, loc_l].add_(dt_d.T @ dt_d)
                M_pred[t, loc_l].add_(ft_d.T @ ft_d)
                M_res[t, loc_l].add_(rt_d.T @ rt_d)

                # Native MLP complexity & Read/Write/Cross-term decomposition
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
                y_r = F.linear(dact, w2_0) * ls2_f
                y_w = F.linear(act0, dw2_t) * ls2_f
                y_c = F.linear(dact, dw2_t) * ls2_f
                y_tot = y_r + y_w + y_c
                rw_decomp_e[t, loc_l, 0] += (y_r * y_r).sum().double()
                rw_decomp_e[t, loc_l, 1] += (y_w * y_w).sum().double()
                rw_decomp_e[t, loc_l, 2] += (y_c * y_c).sum().double()
                rw_decomp_e[t, loc_l, 3] += (y_tot * y_tot).sum().double()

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

    # Assemble structured results per layer
    diag1_layers, diag2_layers, diag3_layers, diag4_layers = [], [], [], []
    cls_3x3_stl = (cls_num_stl / cls_den_stl.clamp_min(1e-12)).cpu()
    pat_3x3_stl = (pat_num_stl / pat_den_stl.clamp_min(1e-12)).cpu()

    for loc_l, glob_l in enumerate(net.layer_indices):
        blk_name = f"B{wrapper.block_indices[glob_l]+1}"
        bank = net.banks[loc_l]
        q_l = bank.q_max
        q_nat = q_l // 2
        E_hat = F.normalize(bank.E_raw.float(), dim=-1)  # [C, q_l, 768]
        D_hat = F.normalize(bank.D_raw.float(), dim=-1)  # [C, q_l, 768]

        e_tlcq = comp_e_tlcq[loc_l] / float(n_tok_tot)
        e_ucq = e_tlcq.sum(dim=0)  # [C, q_l]
        e_u = e_ucq.sum(dim=-1)    # [C]
        fire_ucq = comp_fire_lcq[loc_l] / float(T * n_tok_tot)

        q_eff_list, q90_list, w_erank_list, r_over_q_list = [], [], [], []
        rw_r_cos_med, rw_d_cos_med, rw_d_cos_gt05, rw_d_cos_gt07 = [], [], [], []
        for u in range(C):
            eu = e_ucq[u]
            qe = _vector_erank(eu)
            q9 = _k90_count(eu)
            q_eff_list.append(qe)
            q90_list.append(q9)
            Wu = torch.sqrt(eu.clamp_min(0.0)).float().unsqueeze(-1) * D_hat[u]
            w_sv_sq = torch.linalg.svdvals(Wu) ** 2
            we = _vector_erank(w_sv_sq)
            w_erank_list.append(we)
            r_over_q_list.append(we / max(qe, 1e-6))
            if u < 32:
                cr = _pairwise_abs_cos_stats(E_hat[u])
                cd = _pairwise_abs_cos_stats(D_hat[u])
                rw_r_cos_med.append(cr["median"])
                rw_d_cos_med.append(cd["median"])
                rw_d_cos_gt05.append(cd["frac_gt_05"])
                rw_d_cos_gt07.append(cd["frac_gt_07"])

        s_param_act = (bank.s.detach().abs() > bank.eps_s).any(dim=0)  # [C, q_l]
        rel_comp_e = e_ucq / e_u.clamp_min(1e-12).unsqueeze(-1)
        dead_comp_frac = float(((rel_comp_e < 1e-3) | (fire_ucq < 0.01)).float().mean().item())
        negligible_e_frac = float((rel_comp_e < 1e-3).float().mean().item())

        # Layer-wide E and D effective rank weighted by sqrt(comp_energy)
        W_layer = torch.sqrt(e_ucq.clamp_min(0.0)).float().reshape(-1, 1) * D_hat.reshape(-1, 768)
        E_layer = torch.sqrt(e_ucq.clamp_min(0.0)).float().reshape(-1, 1) * E_hat.reshape(-1, 768)
        layer_d_erank = _spectral_stats_from_cov(W_layer.T @ W_layer)["erank"]
        layer_e_erank = _spectral_stats_from_cov(E_layer.T @ E_layer)["erank"]

        # Gate firing selectivity
        p_pooled_u = (gate_fire_pooled_lc[loc_l] / float(T * n_tok_tot)).cpu().numpy()
        p_task_tu = np.stack([
            (gate_fire_tlc[t, loc_l] / float(in_dom_tok_cnt[t])).cpu().numpy() for t in range(T)
        ], axis=0)  # [3, C]
        cross_task_std = np.std(p_task_tu, axis=0)

        cf_in = {
            vn: {TASKS_3[t]: round(float((num_in[vn][t, loc_l] / den_in[t, loc_l]).item()), 6) for t in range(T)}
            for vn in ("full", "gate_open", "no_jump", "both_open")
        }
        cf_pool = {
            vn: {TASKS_3[t]: round(float((num_pool[vn][t, loc_l] / den_pool[t, loc_l]).item()), 6) for t in range(T)}
            for vn in ("full", "gate_open", "no_jump", "both_open")
        }

        diag1_layers.append({
            "block": blk_name,
            "q_max": q_l,
            "q_eff_energy_mean": round(float(np.mean(q_eff_list)), 2),
            "q_eff_energy_util_frac": round(float(np.mean(q_eff_list)) / q_l, 4),
            "q90_mean": round(float(np.mean(q90_list)), 2),
            "q90_util_frac": round(float(np.mean(q90_list)) / q_l, 4),
            "within_cap_write_erank_mean": round(float(np.mean(w_erank_list)), 2),
            "within_cap_erank_over_qeff": round(float(np.mean(r_over_q_list)), 4),
            "within_cap_read_abs_cos_med": round(float(np.median(rw_r_cos_med)), 4),
            "within_cap_write_abs_cos_med": round(float(np.median(rw_d_cos_med)), 4),
            "within_cap_write_frac_gt_05": round(float(np.mean(rw_d_cos_gt05)), 4),
            "within_cap_write_frac_gt_07": round(float(np.mean(rw_d_cos_gt07)), 4),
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
            "gate_cross_task_std_mean": round(float(cross_task_std.mean()), 4),
            "counterfactual_in_domain_fvu": cf_in,
            "counterfactual_pooled_fvu": cf_pool,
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
            "mean_abs_s_nat": round(float(s_abs[:, :, :q_nat].mean().item()), 5),
            "mean_abs_s_rnd": round(float(s_abs[:, :, q_nat:].mean().item()), 5),
            "mean_theta_nat": round(float(th_d[:, :q_nat].mean().item()), 3),
            "mean_theta_rnd": round(float(th_d[:, q_nat:].mean().item()), 3),
            "in_domain": in_dom_l2,
            "angular_drift": drift_by_layer[loc_l],
        })

        # Diag 3: Target vs Residual effective rank + Native MLP complexity + Pre-LN2 conditioning
        task_spectra = {}
        for t in range(T):
            st_tgt = _spectral_stats_from_cov(M_tgt[t, loc_l])
            st_prd = _spectral_stats_from_cov(M_pred[t, loc_l])
            st_res = _spectral_stats_from_cov(M_res[t, loc_l])

            # Fraction of residual energy lying in top-32 / top-64 singular directions of Target dF_native
            _, u_tgt = torch.linalg.eigh(0.5 * (M_tgt[t, loc_l] + M_tgt[t, loc_l].T))
            u_top32 = u_tgt[:, -32:]
            u_top64 = u_tgt[:, -64:]
            res_tr = float(M_res[t, loc_l].trace().clamp_min(1e-12).item())
            frac_in_top32 = float((u_top32.T @ M_res[t, loc_l] @ u_top32).trace().item() / res_tr)
            frac_in_top64 = float((u_top64.T @ M_res[t, loc_l] @ u_top64).trace().item() / res_tr)

            ne_vec = nat_neuron_e[t, loc_l]
            de_tot = float(rw_decomp_e[t, loc_l, 3].clamp_min(1e-18).item())
            task_spectra[TASKS_3[t]] = {
                "target": {k: st_tgt[k] for k in ("erank", "k90", "k95", "k99", "top1_frac", "top10_frac")},
                "pred": {k: st_prd[k] for k in ("erank", "k90", "k95", "k99", "top1_frac", "top10_frac")},
                "residual": {k: st_res[k] for k in ("erank", "k90", "k95", "k99", "top1_frac", "top10_frac")},
                "res_energy_in_target_top32": round(frac_in_top32, 4),
                "res_energy_in_target_top64": round(frac_in_top64, 4),
                "native_mlp_N_eff_3072": round(_vector_erank(ne_vec), 1),
                "native_mlp_N90_3072": _k90_count(ne_vec),
                "native_read_only_frac": round(float(rw_decomp_e[t, loc_l, 0].item() / de_tot), 4),
                "native_write_only_frac": round(float(rw_decomp_e[t, loc_l, 1].item() / de_tot), 4),
                "native_cross_term_frac": round(float(rw_decomp_e[t, loc_l, 2].item() / de_tot), 4),
            }

        n_h = float(T * n_tok_tot)
        mu_ln2 = sum_h_ln2[loc_l] / n_h
        cov_ln2 = M_h_ln2[loc_l] / n_h - torch.outer(mu_ln2, mu_ln2)
        var_ln2 = cov_ln2.diag().clamp_min(1e-12)
        mu_til = sum_h_tilde[loc_l] / n_h
        cov_til = M_h_tilde[loc_l] / n_h - torch.outer(mu_til, mu_til)
        var_til = cov_til.diag().clamp_min(1e-12)

        sp_h_ln2 = _spectral_stats_from_cov(cov_ln2)
        sp_h_til = _spectral_stats_from_cov(cov_til)
        lw_abs = bank.ln2_w.detach().abs().double()
        diag3_layers.append({
            "block": blk_name,
            "by_task": task_spectra,
            "ln2_conditioning": {
                "ln2_w_max_over_min": round(float((lw_abs.max() / lw_abs.min().clamp_min(1e-8)).item()), 2),
                "ln2_w_min": round(float(lw_abs.min().item()), 6),
                "ln2_w_max": round(float(lw_abs.max().item()), 4),
                "h_ln2_ch_var_max_over_med": round(float((var_ln2.max() / var_ln2.median().clamp_min(1e-12)).item()), 2),
                "h_ln2_ch_var_max_over_min": round(float((var_ln2.max() / var_ln2.min().clamp_min(1e-12)).item()), 2),
                "h_tilde_ch_var_max_over_med": round(float((var_til.max() / var_til.median().clamp_min(1e-12)).item()), 2),
                "h_tilde_ch_var_max_over_min": round(float((var_til.max() / var_til.min().clamp_min(1e-12)).item()), 2),
                "h_ln2_cov_erank": sp_h_ln2["erank"],
                "h_tilde_cov_erank": sp_h_til["erank"],
            },
        })

        # Diag 4: Residual covariance overlap & top-32 subspace overlap + CLS vs Patch FVU
        def _pair_overlap(mat_a: torch.Tensor, mat_b: torch.Tensor, k_sub: int = 32) -> dict:
            ca = mat_a.double()
            cb = mat_b.double()
            cos_cov = float((ca * cb).sum().item() / max(float(ca.norm().item() * cb.norm().item()), 1e-18))
            _, ua = torch.linalg.eigh(0.5 * (ca + ca.T))
            _, ub = torch.linalg.eigh(0.5 * (cb + cb.T))
            ov = float((ua[:, -k_sub:].T @ ub[:, -k_sub:]).pow(2).sum().item() / float(k_sub))
            return {"cov_cos": round(cos_cov, 4), "top32_subspace_overlap": round(ov, 4)}

        res_ov, tgt_ov = {}, {}
        for ta, tb in ((0, 1), (0, 2), (1, 2)):
            pkey = f"{TASKS_3[ta]}_vs_{TASKS_3[tb]}"
            res_ov[pkey] = _pair_overlap(M_res[ta, loc_l], M_res[tb, loc_l], 32)
            tgt_ov[pkey] = _pair_overlap(M_tgt[ta, loc_l], M_tgt[tb, loc_l], 32)

        diag4_layers.append({
            "block": blk_name,
            "residual_task_overlap": res_ov,
            "target_task_overlap": tgt_ov,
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
def run_cars_196_forensics(
    net,
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    experts: Dict[str, object],
    val_preprocess,
    device: torch.device,
    bs: int = 64,
) -> dict:
    """Diagnostic 5: CarsVal 814-img layer-by-layer Real CLIP attribution & damaged class forensics."""
    dev_pack = build_full_dev_hb4(wrapper, heads, val_preprocess, device)
    cars_idx = TASKS_3.index("Cars")
    s0, s1 = dev_pack["slices"][cars_idx]
    hb4_cars = dev_pack["hb4_all"][:, s0:s1]
    lbl_cars = dev_pack["lbl_list"][cars_idx]
    head_cars = dev_pack["heads"][cars_idx]
    n_cars = int(lbl_cars.numel())

    # Retrieve Cars class names from dataset metadata
    val_ds = load_val_datasets(val_preprocess, ["Cars"], batch_size=256, num_workers=2)
    cars_obj = val_ds["Cars"]
    raw_names = getattr(cars_obj, "classnames", None)
    if raw_names is None and hasattr(cars_obj, "test_dataset"):
        ds_cur = cars_obj.test_dataset
        while raw_names is None and ds_cur is not None:
            raw_names = getattr(ds_cur, "classes", None) or getattr(ds_cur, "classnames", None)
            ds_cur = getattr(ds_cur, "dataset", None)
    classnames = [str(x) for x in raw_names] if raw_names is not None else [f"class_{i}" for i in range(196)]

    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    glob_to_loc = {glob_l: loc_l for loc_l, glob_l in enumerate(net.layer_indices)}

    def _eval_cars_config(active_glob_layers: Sequence[int], gate_open: bool = False, no_jump: bool = False) -> Tuple[float, torch.Tensor]:
        active_set = set(int(x) for x in active_glob_layers)
        lg_chunks = []
        corr = 0
        for p0 in range(0, n_cars, bs):
            p1 = min(n_cars, p0 + bs)
            x = hb4_cars[:, p0:p1].to(device, dtype=torch.bfloat16)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                for l, blk_idx in enumerate(blocks):
                    blk = v.transformer.resblocks[blk_idx]
                    mlp = blk.mlp
                    x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    h_l = blk.ln_2(x)
                    if l in active_set and l in glob_to_loc:
                        loc_l = glob_to_loc[l]
                        bank = net.banks[loc_l]
                        y_base = blk.ls_2(mlp(h_l))
                        B_now = h_l.shape[1]
                        ht = h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                        with torch.amp.autocast(device_type=device.type, enabled=False):
                            h_tilde = bank.calibrate_h_tilde(ht.float())
                            E_eff = bank.effective_read_vectors().view(bank.M_tot, 768)
                            D_hat = bank.unit_write_vectors().view(bank.M_tot, 768)
                            u_pre = torch.matmul(h_tilde, E_eff.T) + bank.b_enc.view(1, bank.M_tot)
                            a_j = (native_gelu(u_pre) * (u_pre > bank.theta.view(1, bank.M_tot)).float()).view(-1, bank.c_l, bank.q_max)
                            a_use = native_gelu(u_pre).view(-1, bank.c_l, bank.q_max) if no_jump else a_j
                            if gate_open:
                                w_flat = (a_use * bank.s[cars_idx].unsqueeze(0)).reshape(-1, bank.M_tot)
                            else:
                                _, g_hard, _ = bank._gate_from_a(a_j)
                                w_flat = (g_hard.unsqueeze(-1) * (a_use * bank.s[cars_idx].unsqueeze(0))).reshape(-1, bank.M_tot)
                            dF_hat = (torch.matmul(w_flat, D_hat) + bank.db2_native[cars_idx].unsqueeze(0)).view(B_now, 197, 768).permute(1, 0, 2)
                            x = (x.float() + y_base.float() + dF_hat).to(torch.bfloat16)
                    else:
                        with torch.amp.autocast(device_type=device.type, enabled=False):
                            h32 = h_l.float()
                            ut = F.linear(h32, mlp.c_fc.weight.float() + dW1[cars_idx, l], mlp.c_fc.bias.float() + db1[cars_idx, l])
                            yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[cars_idx, l], mlp.c_proj.bias.float() + db2[cars_idx, l])
                            x = (x.float() + blk.ls_2(yt).float()).to(torch.bfloat16)
                xf = x.permute(1, 0, 2)
                xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                xf = v.ln_post(xf)
                if v.proj is not None:
                    xf = xf @ v.proj
            lg = head_cars(xf.float())
            lg_chunks.append(lg.cpu())
            corr += int((lg.argmax(dim=-1) == lbl_cars[p0:p1]).sum().item())
        return 100.0 * corr / float(n_cars), torch.cat(lg_chunks, dim=0)

    configs = [
        ("Native", [], False, False),
        ("B5_only", [0], False, False),
        ("B6_only", [1], False, False),
        ("B7_only", [2], False, False),
        ("B8_only", [3], False, False),
        ("B9_only", [4], False, False),
        ("B10_only", [5], False, False),
        ("B11_only", [6], False, False),
        ("B12_only", [7], False, False),
        ("B5_B8_B12_only", [0, 1, 2, 3, 7], False, False),
        ("B9_B11_only", [4, 5, 6], False, False),
        ("B10_B11_only", [5, 6], False, False),
        ("All_8", [0, 1, 2, 3, 4, 5, 6, 7], False, False),
        ("All_8_gate_open", [0, 1, 2, 3, 4, 5, 6, 7], True, False),
        ("All_8_no_jump", [0, 1, 2, 3, 4, 5, 6, 7], False, True),
        ("All_8_both_open", [0, 1, 2, 3, 4, 5, 6, 7], True, True),
    ]

    acc_results = []
    logits_map = {}
    for name, layers_sel, g_op, nj in configs:
        acc, lg = _eval_cars_config(layers_sel, gate_open=g_op, no_jump=nj)
        st = _cars_per_class_stats(lg, lbl_cars)
        acc_results.append({
            "config": name,
            "acc_pp": round(acc, 3),
            "mean_class_acc_pp": st["mean_class_acc_pp"],
            "std_class_acc_pp": st["std_class_acc_pp"],
            "p10_class_acc_pp": st["p10_class_acc_pp"],
            "frac_ge_80": st["frac_classes_ge_80"],
            "n_zero_acc": st["n_classes_zero_acc"],
        })
        logits_map[name] = lg

    # Per-class forensics & B9-B11 FVU grouped by damaged vs intact classes directly on CarsVal
    preds_nat = logits_map["Native"].argmax(dim=-1).numpy()
    preds_all8 = logits_map["All_8"].argmax(dim=-1).numpy()
    lbl_np = lbl_cars.cpu().numpy()
    cls_ids = sorted(int(c) for c in np.unique(lbl_np))

    # Measure native Cars B9-B11 FVU per CarsVal image
    per_img_fvu_b9_11 = {l: torch.zeros(n_cars, dtype=torch.float64) for l in (4, 5, 6)}
    for p0 in range(0, n_cars, 32):
        p1 = min(n_cars, p0 + 32)
        hb_sub = hb4_cars[:, p0:p1].to(device)
        x = hb_sub.to(dtype=torch.bfloat16)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
            for l, blk_idx in enumerate(blocks):
                blk = v.transformer.resblocks[blk_idx]
                mlp = blk.mlp
                x_mid = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x_mid)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    h32 = h_l.float()
                    u0 = F.linear(h32, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                    ut = F.linear(h32, mlp.c_fc.weight.float() + dW1[cars_idx, l], mlp.c_fc.bias.float() + db1[cars_idx, l])
                    y0 = F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())
                    yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[cars_idx, l], mlp.c_proj.bias.float() + db2[cars_idx, l])
                    dF_nat = blk.ls_2(yt - y0).permute(1, 0, 2).float()
                    if l in (4, 5, 6):
                        loc_l = glob_to_loc[l]
                        B_now = h_l.shape[1]
                        dF_hat = net.banks[loc_l].forward_layer_single_task(
                            cars_idx, h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                        ).view(B_now, 197, 768)
                        err = dF_nat - dF_hat
                        per_img_fvu_b9_11[l][p0:p1] = ((err * err).sum(dim=(1, 2)) / (dF_nat * dF_nat).sum(dim=(1, 2)).clamp_min(1e-8)).cpu().double()
                    x = (x_mid.float() + blk.ls_2(yt).float()).to(dtype=torch.bfloat16)

    damaged_rows, intact_fvu, damaged_fvu = [], {l: [] for l in (4, 5, 6)}, {l: [] for l in (4, 5, 6)}
    for c in cls_ids:
        m = (lbl_np == c)
        acc_n = 100.0 * float((preds_nat[m] == c).mean())
        acc_a = 100.0 * float((preds_all8[m] == c).mean())
        cname = classnames[c] if c < len(classnames) else f"class_{c}"
        fb = {f"B{l+5}_fvu": round(float(per_img_fvu_b9_11[l][m].mean().item()), 4) for l in (4, 5, 6)}
        if acc_n - acc_a > 1e-6:
            damaged_rows.append({
                "class_id": c,
                "class_name": cname,
                "n_imgs": int(m.sum()),
                "native_acc": round(acc_n, 1),
                "all8_acc": round(acc_a, 1),
                "drop_pp": round(acc_n - acc_a, 1),
                **fb,
            })
            for l in (4, 5, 6):
                damaged_fvu[l].append(float(per_img_fvu_b9_11[l][m].mean().item()))
        elif acc_n >= 99.9 and acc_a >= 99.9:
            for l in (4, 5, 6):
                intact_fvu[l].append(float(per_img_fvu_b9_11[l][m].mean().item()))

    damaged_rows.sort(key=lambda r: (-r["drop_pp"], -r["n_imgs"]))
    # Top misclassified confusion pairs among images correct under Native and wrong under All_8
    broken_mask = (preds_nat == lbl_np) & (preds_all8 != lbl_np)
    conf_cnt = collections.Counter()
    for idx_i in np.nonzero(broken_mask)[0].tolist():
        gt = int(lbl_np[idx_i])
        pr = int(preds_all8[idx_i])
        conf_cnt[(classnames[gt] if gt < len(classnames) else str(gt), classnames[pr] if pr < len(classnames) else str(pr))] += 1

    return {
        "n_images": n_cars,
        "n_classes": len(cls_ids),
        "layer_attribution": acc_results,
        "n_broken_images_nat_ok_to_wrong": int(broken_mask.sum()),
        "n_recovered_images_nat_wrong_to_ok": int(((preds_nat != lbl_np) & (preds_all8 == lbl_np)).sum()),
        "n_damaged_classes": len(damaged_rows),
        "damaged_vs_intact_carsval_fvu": {
            f"B{l+5}": {
                "damaged_classes_mean_fvu": round(float(np.mean(damaged_fvu[l])), 4) if damaged_fvu[l] else None,
                "intact_100pct_classes_mean_fvu": round(float(np.mean(intact_fvu[l])), 4) if intact_fvu[l] else None,
            }
            for l in (4, 5, 6)
        },
        "top20_damaged_classes": damaged_rows[:20],
        "top15_broken_confusions": [{"true": k[0], "pred": k[1], "count": v} for k, v in conf_cnt.most_common(15)],
    }


def make_forensics_figure(out_png: str, vb: dict, dc: dict) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.4, "axes.titleweight": "bold", "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.8), dpi=300)
    fig.subplots_adjust(hspace=0.38, wspace=0.30, top=0.90, bottom=0.08, left=0.07, right=0.96)

    d1 = vb["diag1_utilization_and_gating"]
    d2 = vb["diag2_native_vs_random"]
    d3 = vb["diag3_rank_and_ln2"]
    d4 = vb["diag4_task_overlap_and_tokens"]
    blocks = [r["block"] for r in d1]
    xl = np.arange(len(blocks))

    # Panel A: Component Utilization & Write Redundancy + B9-B11 Counterfactuals
    ax1 = axes[0, 0]
    ax1.plot(xl, [100 * r["q_eff_energy_util_frac"] for r in d1], marker="o", lw=2.2, color="#1b9e77", label="q_eff_energy / q_max (%)")
    ax1.plot(xl, [100 * r["q90_util_frac"] for r in d1], marker="s", lw=2.0, color="#7570b3", label="q90 / q_max (%)")
    ax1.plot(xl, [100 * r["within_cap_erank_over_qeff"] for r in d1], marker="^", lw=2.0, color="#d95f02", label="Write erank / q_eff (%)")
    ax1.plot(xl, [100 * r["gate_always_on_frac_gt095"] for r in d1], marker="d", lw=1.8, ls="--", color="#e7298a", label="Gate always-on >0.95 (%)")
    ax1.set_xticks(xl)
    ax1.set_xticklabels([f"{r['block']}\n(q={r['q_max']})" for r in d1], fontsize=8.4)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Percentage (%)")
    b10 = d1[5]
    b11 = d1[6]
    ax1.set_title(
        f"A. RW Utilization, Redundancy & Gate Selectivity\n"
        f"B10: q_eff/q={b10['q_eff_energy_util_frac']:.2f}, erank/q_eff={b10['within_cap_erank_over_qeff']:.2f} | "
        f"B11: q_eff/q={b11['q_eff_energy_util_frac']:.2f}, erank/q_eff={b11['within_cap_erank_over_qeff']:.2f}"
    )
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.0)
    ax1.grid(True, ls="--", alpha=0.35)

    # Panel B: 50% Native Seed vs 50% Random Leave-Half-Out Cars In-Domain FVU
    ax2 = axes[0, 1]
    cars_full = [r["in_domain"]["Cars"]["fvu_full"] for r in d2]
    cars_nat_only = [r["in_domain"]["Cars"]["fvu_native_only"] for r in d2]
    cars_rnd_only = [r["in_domain"]["Cars"]["fvu_random_only"] for r in d2]
    ax2.plot(xl, cars_full, marker="o", lw=2.4, color="#2b83ba", label="Full (Native + Random)")
    ax2.plot(xl, cars_nat_only, marker="s", lw=2.0, color="#1b9e77", label="Native Half Only (zero Random)")
    ax2.plot(xl, cars_rnd_only, marker="^", lw=2.0, color="#d95f02", label="Random Half Only (zero Native)")
    ax2.set_xticks(xl)
    ax2.set_xticklabels(blocks)
    ax2.set_ylabel("Cars In-Domain Held-Out FVU (val_b_fp)")
    b10_d2, b11_d2 = d2[5], d2[6]
    ax2.set_title(
        f"B. 50% Native Seed vs 50% Random Contribution (Cars In-Dom)\n"
        f"B10 Share Nat/Rnd={b10_d2['in_domain']['Cars']['energy_share_nat']:.2f}/{b10_d2['in_domain']['Cars']['energy_share_rnd']:.2f} | "
        f"B11={b11_d2['in_domain']['Cars']['energy_share_nat']:.2f}/{b11_d2['in_domain']['Cars']['energy_share_rnd']:.2f} | "
        f"Drift E_nat={b11_d2['angular_drift']['E_native']['signed_med_deg']:.1f}deg"
    )
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.2)
    ax2.grid(True, ls="--", alpha=0.35)

    # Panel C: Why B10/B11? Spectral Rank vs Pre-LN2 Conditioning vs CLS/Patch FVU
    ax3 = axes[1, 0]
    res_er = [r["by_task"]["Cars"]["residual"]["erank"] for r in d3]
    tgt_er = [r["by_task"]["Cars"]["target"]["erank"] for r in d3]
    cls_f = [r["in_domain_cls_vs_patch_fvu"]["Cars"]["cls_fvu"] for r in d4]
    pat_f = [r["in_domain_cls_vs_patch_fvu"]["Cars"]["patch_fvu"] for r in d4]
    ax3.plot(xl, tgt_er, marker="o", lw=2.0, color="#4d4d4d", label="Target dF_Cars erank (/768)")
    ax3.plot(xl, res_er, marker="s", lw=2.2, color="#7570b3", label="Residual erank (/768)")
    ax3.set_xticks(xl)
    ax3.set_xticklabels(blocks)
    ax3.set_ylabel("Effective Rank (/768)")
    ax3_r = ax3.twinx()
    ax3_r.plot(xl, cls_f, marker="^", lw=2.0, ls="--", color="#e7298a", label="Cars CLS Token FVU")
    ax3_r.plot(xl, pat_f, marker="d", lw=2.0, ls="--", color="#d95f02", label="Cars Spatial Patch FVU")
    ax3_r.set_ylabel("CLS vs Spatial Patch FVU", color="#d95f02")
    ax3.set_title(
        f"C. Residual Rank, Pre-LN2 Cond & Token Split across B5-B12\n"
        f"B10/B11 Cars Residual erank={res_er[5]:.0f}/{res_er[6]:.0f} | "
        f"ln2_w cond={d3[5]['ln2_conditioning']['ln2_w_max_over_min']:.1f}/{d3[6]['ln2_conditioning']['ln2_w_max_over_min']:.1f}"
    )
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)
    ax3.grid(True, ls="--", alpha=0.35)

    # Panel D: CarsVal 814-Img Real CLIP Layer-by-Layer Attribution
    ax4 = axes[1, 1]
    att = dc["layer_attribution"]
    names = [r["config"] for r in att]
    vals = [r["acc_pp"] for r in att]
    colors = [
        "#4d4d4d" if n == "Native"
        else ("#d95f02" if n in ("B10_only", "B11_only", "B10_B11_only", "B9_B11_only")
              else ("#2b83ba" if n == "All_8" else ("#1b9e77" if "open" in n or "no_jump" in n else "#999999")))
        for n in names
    ]
    yb = np.arange(len(names))
    ax4.barh(yb, vals, color=colors, height=0.72)
    ax4.set_yticks(yb)
    ax4.set_yticklabels(names, fontsize=8.0)
    ax4.invert_yaxis()
    ax4.set_xlim(min(vals) - 2.0, 90.0)
    ax4.set_xlabel("CarsVal (814 imgs) Real CLIP Accuracy (%)")
    for y_i, v_i in enumerate(vals):
        ax4.text(v_i + 0.15, y_i, f"{v_i:.2f}%", va="center", fontsize=7.5)
    ax4.set_title(
        f"D. CarsVal Layer-by-Layer Attribution & Gate/Jump Counterfactuals\n"
        f"Broken={dc['n_broken_images_nat_ok_to_wrong']} imgs across {dc['n_damaged_classes']} classes | Recovered={dc['n_recovered_images_nat_wrong_to_ok']}"
    )
    ax4.grid(axis="x", ls="--", alpha=0.35)

    fig.suptitle("MHRON 7.2 B9-B11 Expression & Cars 196-Class Forensics (Frozen Checkpoint, val_b_fp & CarsVal)", fontsize=12.8, fontweight="bold", y=0.97)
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

    print("[Diag 1-4] Running val_b_fp (588 imgs x 197 tok) forensics...", flush=True)
    vb = run_val_b_forensics(net, wrapper, base_mlp, probe, experts, device, eval_bs=24)
    for r1, r2, r3 in zip(vb["diag1_utilization_and_gating"], vb["diag2_native_vs_random"], vb["diag3_rank_and_ln2"]):
        if r1["block"] in ("B5", "B9", "B10", "B11", "B12"):
            print(
                f"  [{r1['block']}] q={r1['q_max']} q_eff/q={r1['q_eff_energy_util_frac']:.3f} q90/q={r1['q90_util_frac']:.3f} "
                f"w_erank/q_eff={r1['within_cap_erank_over_qeff']:.3f} d_cos>0.5={r1['within_cap_write_frac_gt_05']:.3f} "
                f"gate_always_on={r1['gate_always_on_frac_gt095']:.3f} | "
                f"CarsCF(full/g_op/noJ/both)=({r1['counterfactual_in_domain_fvu']['full']['Cars']:.4f},"
                f"{r1['counterfactual_in_domain_fvu']['gate_open']['Cars']:.4f},"
                f"{r1['counterfactual_in_domain_fvu']['no_jump']['Cars']:.4f},"
                f"{r1['counterfactual_in_domain_fvu']['both_open']['Cars']:.4f}) | "
                f"Nat/Rnd_gain(Cars)=({r2['in_domain']['Cars']['marginal_gain_native']:+.4f},{r2['in_domain']['Cars']['marginal_gain_random']:+.4f}) | "
                f"res_erank={r3['by_task']['Cars']['residual']['erank']}",
                flush=True,
            )

    print("[Diag 5] Running CarsVal 814-img layer attribution & 196-class forensics...", flush=True)
    dc = run_cars_196_forensics(net, wrapper, heads, experts, enc.val_preprocess, device, bs=64)
    print(f"  Cars layer attribution: {[(r['config'], r['acc_pp']) for r in dc['layer_attribution']]}", flush=True)
    print(f"  Cars damaged vs intact FVU: {dc['damaged_vs_intact_carsval_fvu']}", flush=True)

    out_png = os.path.join(args.out_dir, "mhron72_b9_b11_forensics.png")
    make_forensics_figure(out_png, vb, dc)

    payload = {
        "ckpt": args.ckpt,
        "ckpt_sha256": sha256_file(args.ckpt),
        "git_commit": get_git_commit(),
        "tf32_state": tf32_state,
        "val_b_forensics": vb,
        "cars_196_forensics": dc,
        "out_png": out_png,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(args.out_dir, "diagnose_v72_expression.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[DONE] Saved {out_json} & {out_png} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
