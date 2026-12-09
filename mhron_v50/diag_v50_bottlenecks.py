import argparse
import json
import math
import os
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from diag_oracle_and_read import load_phase0_bundle, project_chunked
from hyperbolic_router import GlobalHyperbolicRouter, ParitySeparatedEncoder
from lorentz_ops_v3 import euc_radius, lorentz_radius
from mhron40_data import TASKS_3, disable_tf32
from rw_crosscoder import MultiComponentRWCrosscoder, TARGET_BLOCKS


def quantiles_dict(x: torch.Tensor) -> Dict[str, float]:
    xf = x.detach().float().reshape(-1)
    if xf.numel() == 0:
        return {"n": 0, "min": 0.0, "p05": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    qs = torch.quantile(xf, torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=xf.device))
    return {
        "n": int(xf.numel()),
        "min": float(xf.min().item()),
        "p05": float(qs[0].item()),
        "p25": float(qs[1].item()),
        "p50": float(qs[2].item()),
        "p75": float(qs[3].item()),
        "p95": float(qs[4].item()),
        "max": float(xf.max().item()),
        "mean": float(xf.mean().item()),
        "std": float(xf.std(unbiased=False).item()),
    }


@torch.no_grad()
def gram_spectrum_stats(X: torch.Tensor, center: bool = False) -> Dict[str, float]:
    """Compute exact Gram X^T X eigvalsh spectrum & effective ranks on FP32 features [N, D]."""
    Xf = X.detach().float()
    n_rows, d_dim = Xf.shape
    norms = Xf.norm(dim=-1)
    near_zero_frac = float((norms < 1e-6).float().mean().item())
    if center:
        Xf = Xf - Xf.mean(dim=0, keepdim=True)
    G = Xf.t() @ Xf
    lam = torch.linalg.eigvalsh(G).clamp_min(0.0).sort(descending=True).values
    tot = lam.sum().clamp_min(1e-12)
    p = lam / tot
    pr = float(((tot * tot) / (lam * lam).sum().clamp_min(1e-24)).item())
    ent_rank = float(torch.exp(-(p * p.clamp_min(1e-20).log()).sum()).item())
    cum = torch.cumsum(p, dim=0)

    def _r_thresh(th: float) -> int:
        idx = torch.where(cum >= th)[0]
        return int(idx[0].item()) + 1 if idx.numel() > 0 else d_dim

    return {
        "n_rows": int(n_rows),
        "dim": int(d_dim),
        "near_zero_frac": near_zero_frac,
        "PR_eff_rank": pr,
        "expH_eff_rank": ent_rank,
        "r_90": _r_thresh(0.90),
        "r_95": _r_thresh(0.95),
        "r_99": _r_thresh(0.99),
        "top1_share": float(p[0].item()) if d_dim >= 1 else 0.0,
        "top3_share": float(p[: min(3, d_dim)].sum().item()),
        "top10_share": float(p[: min(10, d_dim)].sum().item()),
    }


@torch.no_grad()
def audit_phase0_fingerprints(bundle: dict) -> Dict[str, dict]:
    act_mask = bundle["act_mask"]
    ti, pi = torch.where(act_mask)
    A_act = bundle["A_fp"][ti, pi, :128].float()
    B_act = bundle["B_fp_bf16"][ti, pi].float()
    return {
        "A_fp_128_uncentered": gram_spectrum_stats(A_act, center=False),
        "A_fp_128_centered": gram_spectrum_stats(A_act, center=True),
        "B_loc_4096_uncentered": gram_spectrum_stats(B_act[:, :4096], center=False),
        "B_down_2048_uncentered": gram_spectrum_stats(B_act[:, 4096:], center=False),
        "B_full_6144_uncentered": gram_spectrum_stats(B_act, center=False),
    }


@torch.no_grad()
def compute_C_S_and_Rgeo(
    router: GlobalHyperbolicRouter,
    cc: MultiComponentRWCrosscoder,
    z_pts: torch.Tensor,
    p_pts: torch.Tensor,
    eta_flat: torch.Tensor,
    a_reg: torch.Tensor,
    u_centers: torch.Tensor,
) -> Dict[str, object]:
    """
    Compute full signed C, modulation-zeroed C_base, unsigned S_abs (using |c_{i,u,j}|),
    and exact geometric bypass ratio R_geo + within-region cancellation metrics.
    """
    T, P, _ = z_pts.shape
    L = cc.L
    device = z_pts.device
    act_idx = torch.where(router.active_region_mask)[0]
    K_act = int(act_idx.numel())
    u_cent_act = u_centers[act_idx]
    M0_act = cc.M0[act_idx]
    W_g_act = cc.W_g[act_idx]
    cm_act = cc.comp_mask[act_idx].float()  # [K_act, q_max]

    C_full = torch.zeros((T, L, cc.K_max, cc.q_max), dtype=torch.float32, device=device)
    C_base = torch.zeros_like(C_full)
    S_abs = torch.zeros_like(C_full)

    num_mod_tot = 0.0
    den_base_tot = 0.0
    cross_tot = 0.0
    full_tot = 0.0
    rgeo_by_layer: List[float] = []
    cancel_by_layer: List[float] = []
    sum_signed_layer: List[float] = []
    sum_abs_layer: List[float] = []

    for l in range(L):
        s0, s1 = l * 3072, (l + 1) * 3072
        zl = z_pts[:, s0:s1]
        pl = p_pts[:, s0:s1]
        el = eta_flat[:, s0:s1]
        al = a_reg[:, s0:s1, act_idx]  # [T, 3072, K_act]

        w_ae = al * el.unsqueeze(-1)  # [T, 3072, K_act]
        P_agg = torch.einsum("tmu,tmj->tuj", w_ae, pl)
        C_b_act = torch.einsum("uqj,tuj->tuq", M0_act, P_agg) * cm_act.unsqueeze(0)

        # Compute per-neuron c_{i,u} over non-zero eta_l neurons
        nz_t, nz_m = torch.where(el > 0)
        mod_sq_l = 0.0
        base_sq_l = 0.0
        cross_l = 0.0
        full_sq_l = 0.0
        C_l_act = C_b_act.clone()
        S_l_act = torch.zeros((T, K_act, cc.q_max), dtype=torch.float32, device=device)

        if nz_t.numel() > 0:
            z_nz = zl[nz_t, nz_m]  # [N_nz, D]
            p_nz = pl[nz_t, nz_m]  # [N_nz, q_max]
            a_nz = al[nz_t, nz_m]  # [N_nz, K_act]
            e_nz = el[nz_t, nz_m]  # [N_nz]
            w_nz = w_ae[nz_t, nz_m]  # [N_nz, K_act]
            N_nz = z_nz.shape[0]

            c_base_nz = torch.einsum("uqj,nj->nuq", M0_act, p_nz) * cm_act.unsqueeze(0)
            if cc.geometry not in ("none", "random_partition"):
                z_exp = z_nz.unsqueeze(1).expand(N_nz, K_act, cc.geom_dim).reshape(-1, cc.geom_dim)
                u_exp = u_cent_act.unsqueeze(0).expand(N_nz, K_act, cc.geom_dim).reshape(-1, cc.geom_dim)
                v_iu = router.logmap_to_o(u_exp, z_exp).view(N_nz, K_act, cc.geom_dim)
                g_v = 0.5 * torch.tanh(torch.einsum("uqg,nug->nuq", W_g_act, v_iu))
                c_mod_nz = (g_v * p_nz.unsqueeze(1)) * cm_act.unsqueeze(0)
            else:
                c_mod_nz = torch.zeros_like(c_base_nz)

            c_full_nz = c_base_nz + c_mod_nz
            ae2 = a_nz * (e_nz * e_nz).unsqueeze(-1)  # [N_nz, K_act]
            base_sq_l = float((ae2 * (c_base_nz * c_base_nz).sum(dim=-1)).sum().item())
            mod_sq_l = float((ae2 * (c_mod_nz * c_mod_nz).sum(dim=-1)).sum().item())
            cross_l = float(2.0 * (ae2 * (c_base_nz * c_mod_nz).sum(dim=-1)).sum().item())
            full_sq_l = float((ae2 * (c_full_nz * c_full_nz).sum(dim=-1)).sum().item())

            C_mod_act = torch.zeros((T, K_act, cc.q_max), dtype=torch.float32, device=device)
            C_mod_act.index_add_(0, nz_t, w_nz.unsqueeze(-1) * c_mod_nz)
            C_l_act = C_b_act + C_mod_act

            S_l_act.index_add_(0, nz_t, w_nz.unsqueeze(-1) * c_full_nz.abs())

        num_mod_tot += mod_sq_l
        den_base_tot += base_sq_l
        cross_tot += cross_l
        full_tot += full_sq_l
        rgeo_by_layer.append(mod_sq_l / max(base_sq_l, 1e-12))

        C_full[:, l, act_idx] = C_l_act
        C_base[:, l, act_idx] = C_b_act
        S_abs[:, l, act_idx] = S_l_act

        c_sum_l = float(C_l_act.abs().sum().item())
        s_sum_l = float(S_l_act.sum().item())
        sum_signed_layer.append(c_sum_l)
        sum_abs_layer.append(s_sum_l)
        cancel_by_layer.append(1.0 - c_sum_l / max(s_sum_l, 1e-12))

    # Active M0 vs W_g matrix norms
    M0_frob = [float(M0_act[k][cm_act[k] > 0.5].norm().item()) for k in range(K_act)]
    Wg_frob = [float(W_g_act[k][cm_act[k] > 0.5].norm().item()) for k in range(K_act)]
    M0_spec = [float(torch.linalg.matrix_norm(M0_act[k][cm_act[k] > 0.5], ord=2).item()) for k in range(K_act) if cm_act[k].sum() > 0]
    Wg_spec = [float(torch.linalg.matrix_norm(W_g_act[k][cm_act[k] > 0.5], ord=2).item()) for k in range(K_act) if cm_act[k].sum() > 0]

    return {
        "C_full": C_full,
        "C_base": C_base,
        "S_abs": S_abs,
        "R_geo_overall": num_mod_tot / max(den_base_tot, 1e-12),
        "R_geo_by_layer": rgeo_by_layer,
        "mod_energy_total": num_mod_tot,
        "base_energy_total": den_base_tot,
        "cross_energy_total": cross_tot,
        "full_energy_total": full_tot,
        "R_geo_note": "Branch squared-norm ratio mod_energy/base_energy only; excludes cross term and region routing.",
        "M0_frob_mean": sum(M0_frob) / max(1, len(M0_frob)),
        "M0_frob_max": max(M0_frob) if M0_frob else 0.0,
        "M0_spec_mean": sum(M0_spec) / max(1, len(M0_spec)),
        "Wg_frob_mean": sum(Wg_frob) / max(1, len(Wg_frob)),
        "Wg_frob_max": max(Wg_frob) if Wg_frob else 0.0,
        "Wg_spec_mean": sum(Wg_spec) / max(1, len(Wg_spec)),
        "cancellation_overall": 1.0 - sum(sum_signed_layer) / max(sum(sum_abs_layer), 1e-12),
        "cancellation_by_layer": cancel_by_layer,
    }


@torch.no_grad()
def encode_with_custom_saliency(
    cc: MultiComponentRWCrosscoder,
    layer_idx: int,
    h_l: torch.Tensor,
    C_sal_l: torch.Tensor,
    active_region_mask: torch.Tensor,
    theta_custom: Optional[torch.Tensor],
    k_frac: float = 0.20,
    k_max_cap: int = 256,
    use_sparsity: bool = True,
) -> Dict[str, torch.Tensor]:
    """Encode layer inputs using custom saliency tensor C_sal_l (e.g. unsigned S_abs) for BatchTopK / fixed threshold."""
    act_idx, E_act, D_act, b_act = cc.get_unit_bases(active_region_mask)
    K_act = int(act_idx.numel())
    cm_act = cc.comp_mask[act_idx]
    h_read = cc.apply_read_calib(layer_idx, h_l)
    B, K_tok, _ = h_read.shape
    E_flat = E_act.permute(1, 0, 2).reshape(768, K_act * cc.q_max)
    pre = (h_read.reshape(B * K_tok, 768) @ E_flat).view(B, K_tok, K_act, cc.q_max) + b_act.view(1, 1, K_act, cc.q_max)
    f_raw = F.relu(pre) * cm_act.view(1, 1, K_act, cc.q_max).float()

    D_eff_act = cc.apply_write_calib(layer_idx, D_act)
    d_col_norm = torch.sqrt((D_eff_act * D_eff_act).sum(dim=1).clamp_min(1e-12))

    C_act = C_sal_l[:, act_idx]
    C_t_scale = C_act.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    C_bal = (C_act.abs() / C_t_scale).sum(dim=0)
    s_agg = C_bal.view(1, 1, K_act, cc.q_max) * f_raw.abs() * d_col_norm.view(1, 1, K_act, cc.q_max)

    N_tok = B * K_tok
    M_act = int(cm_act.sum().item())
    if (not use_sparsity) or M_act == 0:
        f_sp = f_raw
    else:
        th_act = theta_custom[layer_idx, act_idx].view(1, 1, K_act, cc.q_max)
        mask_th = (s_agg > th_act) & (s_agg > 0.0) & cm_act.view(1, 1, K_act, cc.q_max)
        f_sp = f_raw * mask_th.float()
        if M_act > k_max_cap:
            s_tok = (s_agg * mask_th.float()).view(N_tok, K_act * cc.q_max)[:, cm_act.view(-1)]
            _, topk_tok_idx = torch.topk(s_tok, k=k_max_cap, dim=-1)
            cap_act = torch.zeros_like(s_tok, dtype=torch.bool)
            cap_act.scatter_(1, topk_tok_idx, s_tok.gather(1, topk_tok_idx) > 0.0)
            cap_full = torch.zeros((N_tok, K_act * cc.q_max), dtype=torch.bool, device=s_agg.device)
            cap_full[:, cm_act.view(-1)] = cap_act
            f_sp = f_sp * cap_full.view_as(f_sp).float()

    l0_mean = (f_sp > 0).float().sum(dim=(-2, -1)).mean()
    return {"f_sp": f_sp, "s_agg": s_agg, "l0_mean": l0_mean, "D_eff_act": D_eff_act}


@torch.no_grad()
def calibrate_custom_thresholds(
    cc: MultiComponentRWCrosscoder,
    h_layers: Sequence[torch.Tensor],
    C_sal: torch.Tensor,
    active_region_mask: torch.Tensor,
    k_frac: float = 0.20,
    k_max_cap: int = 256,
) -> torch.Tensor:
    theta_out = torch.zeros_like(cc.theta_cal)
    act_idx, E_act, D_act, b_act = cc.get_unit_bases(active_region_mask)
    K_act = int(act_idx.numel())
    cm_act = cc.comp_mask[act_idx]
    M_act = int(cm_act.sum().item())
    if M_act == 0:
        return theta_out
    E_flat = E_act.permute(1, 0, 2).reshape(768, K_act * cc.q_max)
    for l in range(cc.L):
        h_read = cc.apply_read_calib(l, h_layers[l])
        B, K_tok, _ = h_read.shape
        N_tok = B * K_tok
        pre = (h_read.reshape(N_tok, 768) @ E_flat).view(B, K_tok, K_act, cc.q_max) + b_act.view(1, 1, K_act, cc.q_max)
        f_raw = F.relu(pre) * cm_act.view(1, 1, K_act, cc.q_max).float()
        D_eff_act = cc.apply_write_calib(l, D_act)
        d_col_norm = torch.sqrt((D_eff_act * D_eff_act).sum(dim=1).clamp_min(1e-12))
        C_act = C_sal[:, l, act_idx]
        C_t_scale = C_act.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        C_bal = (C_act.abs() / C_t_scale).sum(dim=0)
        s_agg = C_bal.view(1, 1, K_act, cc.q_max) * f_raw.abs() * d_col_norm.view(1, 1, K_act, cc.q_max)
        k_per_tok = min(k_max_cap, max(1, int(round(k_frac * M_act))))
        k_tot = min(N_tok * M_act, N_tok * k_per_tok)
        flat_1d = s_agg.view(N_tok, K_act * cc.q_max)[:, cm_act.view(-1)].reshape(-1)
        if k_tot >= flat_1d.numel():
            th_val = 1e-12
        else:
            sorted_vals, _ = torch.sort(flat_1d, descending=True)
            th_val = max(1e-12, 0.5 * (float(sorted_vals[k_tot - 1].item()) + float(sorted_vals[k_tot].item())))
        theta_out[l].fill_(th_val)
    return theta_out


@torch.no_grad()
def eval_layer_and_local_with_C(
    bundle: dict,
    h_val: Sequence[torch.Tensor],
    z_ev: torch.Tensor,
    p_ev: torch.Tensor,
    as_ev: dict,
    router: GlobalHyperbolicRouter,
    cc: MultiComponentRWCrosscoder,
    C_pred: torch.Tensor,
    C_sal: torch.Tensor,
    theta_custom: Optional[torch.Tensor],
    k_frac: float,
    k_max_cap: int,
    use_sparsity: bool,
    compute_local: bool = True,
    fixed_f_sp_list: Optional[List[torch.Tensor]] = None,
    fixed_D_eff_list: Optional[List[torch.Tensor]] = None,
) -> Dict[str, object]:
    T, L = cc.T, cc.L
    W1_0, b1_0, w0_eff, dw_eff = bundle["W1_0"], bundle["b1_0"], bundle["w0_eff"], bundle["dw_eff"]
    act_dW1, act_db1, gelu_fns = bundle["act_dW1"], bundle["act_db1"], bundle["gelu_fns"]
    act_mask, eta_flat = bundle["act_mask"], bundle["eta_flat"]

    ms_mid, vs_mid, ms_b12, vs_b12 = 0.0, 0.0, 0.0, 0.0
    per_l_fvu, per_l_l0 = [], []
    eloc_mid, eloc_b12 = [], []
    preds_all: List[torch.Tensor] = []
    f_sp_all: List[torch.Tensor] = []
    d_eff_all: List[torch.Tensor] = []

    for l in range(L):
        hl = h_val[l]
        if fixed_f_sp_list is not None and fixed_D_eff_list is not None:
            f_sp_l = fixed_f_sp_list[l]
            d_eff_l = fixed_D_eff_list[l]
            l0_l = float((f_sp_l > 0).float().sum(dim=(-2, -1)).mean().item())
        else:
            if theta_custom is None:
                out_f = cc.encode_layer_f(
                    l, hl, C_sal[:, l], router.active_region_mask,
                    k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity, eval_mode=True,
                )
            else:
                out_f = encode_with_custom_saliency(
                    cc, l, hl, C_sal[:, l], router.active_region_mask, theta_custom,
                    k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity,
                )
            f_sp_l = out_f["f_sp"]
            d_eff_l = out_f["D_eff_act"]
            l0_l = float(out_f["l0_mean"].item())
        f_sp_all.append(f_sp_l)
        d_eff_all.append(d_eff_l)

        pred = cc.forward_layer_pred(l, f_sp_l, C_pred[:, l], router.active_region_mask, d_eff_l)
        preds_all.append(pred)
        a0 = gelu_fns[l](F.linear(hl, W1_0[l], b1_0[l]))
        ml, vl = 0.0, 0.0
        for t in range(T):
            at = gelu_fns[l](F.linear(hl, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
            tgt = (at - a0) @ w0_eff[l] + at @ dw_eff[t, l]
            ml += float(((pred[t] - tgt) ** 2).sum().item())
            vl += float((tgt ** 2).sum().item())
        per_l_fvu.append(ml / max(vl, 1e-12))
        per_l_l0.append(l0_l)
        if l < 7:
            ms_mid += ml; vs_mid += vl
        else:
            ms_b12 += ml; vs_b12 += vl

        if compute_local:
            torch.manual_seed(12345 + l)
            s0, s1 = l * 3072, (l + 1) * 3072
            el = float(cc.compute_local_loss_gram(
                l, hl, f_sp_l, d_eff_l, z_ev[:, s0:s1], p_ev[:, s0:s1],
                eta_flat[:, s0:s1], act_mask[:, s0:s1], as_ev["a_hard_reg"][:, s0:s1],
                as_ev["scores_u"][:, s0:s1], as_ev["u_centers"], router, W1_0[l], b1_0[l],
                act_dW1[:, l], act_db1[:, l], w0_eff[l], dw_eff[:, l], gelu_fns[l],
                n_samp_per_task=64, k_cand=8, mode="hard", unconstrained_global=False,
            ).item())
            if l < 7:
                eloc_mid.append(el)
            else:
                eloc_b12.append(el)

    return {
        "fvu_b5_b11": ms_mid / max(vs_mid, 1e-12),
        "fvu_b12": ms_b12 / max(vs_b12, 1e-12),
        "per_layer_fvu": per_l_fvu,
        "per_layer_l0": per_l_l0,
        "l0_b5_b11": sum(per_l_l0[:7]) / 7.0,
        "l0_b12": per_l_l0[7],
        "e_local_b5_b11": sum(eloc_mid) / max(1, len(eloc_mid)) if eloc_mid else 0.0,
        "e_local_b12": eloc_b12[0] if eloc_b12 else 0.0,
        "preds": preds_all,
        "f_sp_list": f_sp_all,
        "D_eff_list": d_eff_all,
    }


@torch.no_grad()
def compute_true_region_fvu(
    bundle: dict,
    h_val: Sequence[torch.Tensor],
    as_ev: dict,
    router: GlobalHyperbolicRouter,
    cc: MultiComponentRWCrosscoder,
    C_ev: torch.Tensor,
    k_frac: float,
    k_max_cap: int,
    use_sparsity: bool,
) -> Dict[str, object]:
    """
    Compute TRUE Region-Level Functional FVU on held-out h_val:
      F_true_{t,l,u}(h) = sum_{i in (t,l)} a_{i,u} * F_{t,l,i}(h)
      F_pred_{t,l,u}(h) = D_{eff,u} (C_{t,l,u} * f_{u,l}(h))
    """
    T, L = cc.T, cc.L
    W1_0, b1_0, w0_eff, dw_eff = bundle["W1_0"], bundle["b1_0"], bundle["w0_eff"], bundle["dw_eff"]
    act_dW1, act_db1, gelu_fns = bundle["act_dW1"], bundle["act_db1"], bundle["gelu_fns"]
    act_idx = torch.where(router.active_region_mask)[0]
    K_act = int(act_idx.numel())

    ms_mid, vs_mid, ms_b12, vs_b12 = 0.0, 0.0, 0.0, 0.0
    per_inst_fvu_mid: List[float] = []
    per_inst_fvu_b12: List[float] = []

    for l in range(L):
        hl = h_val[l]
        N_tok = int(hl.shape[0] * hl.shape[1])
        h_flat = hl.reshape(N_tok, 768)
        out_f = cc.encode_layer_f(
            l, hl, C_ev[:, l], router.active_region_mask,
            k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity, eval_mode=True,
        )
        f_flat = out_f["f_sp"].reshape(N_tok, K_act, cc.q_max)  # [N_tok, K_act, q_max]
        a0 = gelu_fns[l](F.linear(h_flat, W1_0[l], b1_0[l]))  # [N_tok, 3072]
        s0, s1 = l * 3072, (l + 1) * 3072

        for t in range(T):
            at = gelu_fns[l](F.linear(h_flat, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
            da = at - a0
            for pos_u, u_id in enumerate(act_idx.tolist()):
                a_tu = as_ev["a_reg"][t, s0:s1, u_id]  # [3072]
                if float(a_tu.sum().item()) <= 1e-6:
                    continue
                F_true = (da * a_tu.unsqueeze(0)) @ w0_eff[l] + (at * a_tu.unsqueeze(0)) @ dw_eff[t, l]
                cm_u = cc.comp_mask[u_id].float()
                c_tu = C_ev[t, l, u_id] * cm_u
                D_u = out_f["D_eff_act"][pos_u]
                F_pred = (f_flat[:, pos_u, :] * c_tu.unsqueeze(0)) @ D_u.t()
                err = float(((F_pred - F_true) ** 2).sum().item())
                var = float((F_true ** 2).sum().item())
                if var > 1e-10:
                    if l < 7:
                        ms_mid += err; vs_mid += var
                        per_inst_fvu_mid.append(err / var)
                    else:
                        ms_b12 += err; vs_b12 += var
                        per_inst_fvu_b12.append(err / var)

    return {
        "region_fvu_b5_b11_weighted": ms_mid / max(vs_mid, 1e-12),
        "region_fvu_b12_weighted": ms_b12 / max(vs_b12, 1e-12),
        "region_fvu_b5_b11_inst_stats": quantiles_dict(torch.tensor(per_inst_fvu_mid)) if per_inst_fvu_mid else {},
        "region_fvu_b12_inst_stats": quantiles_dict(torch.tensor(per_inst_fvu_b12)) if per_inst_fvu_b12 else {},
    }


@torch.no_grad()
def inspect_checkpoint(ckpt_path: str, bundle: dict, device: torch.device) -> Dict[str, object]:
    print(f"Inspecting checkpoint: {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cargs = ckpt["args"]
    geom = cargs["geometry"]
    T, L = len(TASKS_3), len(TARGET_BLOCKS)

    enc = ParitySeparatedEncoder(
        dim_A=128,
        dim_B=6144,
        dim_B_comp=256,
        pol_dim=cargs.get("q_max", 32),
        geom_dim=16,
        geometry=geom,
        free_geometry=cargs.get("free_geometry", False),
    ).to(device)
    router = GlobalHyperbolicRouter(
        K_max=cargs.get("K_max", 128),
        K_init=cargs.get("K_init", 32),
        geom_dim=16,
        geometry=geom,
        tau=cargs.get("tau", 0.08),
        rho_max=cargs.get("rho_max", 1.10),
        freeze_rho=True,
        free_geometry=cargs.get("free_geometry", False),
    ).to(device)
    cc = MultiComponentRWCrosscoder(
        num_tasks=T,
        num_layers=L,
        K_max=cargs.get("K_max", 128),
        K_init=cargs.get("K_init", 32),
        q_max=cargs.get("q_max", 32),
        q_init=cargs.get("q_init", 16),
        geom_dim=16,
        pol_dim=cargs.get("q_max", 32),
        geometry=geom,
        read_mode=cargs.get("read_mode", "C_inv_ln2_ortho"),
        write_mode=cargs.get("write_mode", "ortho"),
        ln2_weight=bundle["ln2_w"],
        ln2_bias=bundle["ln2_b"],
    ).to(device)

    enc.load_state_dict(ckpt["enc_state_dict"])
    if geom == "random_partition":
        router.rand_a_hard = ckpt["router_state_dict"]["rand_a_hard"].to(device)
        router.rand_null = ckpt["router_state_dict"]["rand_null"].to(device)
    router.load_state_dict(ckpt["router_state_dict"])
    cc.load_state_dict(ckpt["crosscoder_state_dict"])
    enc.eval(); router.eval(); cc.eval()

    act_mask = bundle["act_mask"]
    eta_flat = bundle["eta_flat"]
    train_dom = bundle["train_idx_by_dom"]
    val_idx = bundle["val_all_idx"]
    tr_cal_idx = torch.cat([td[:128] for td in train_dom])
    H0_mid, H0_last = bundle["H0_mid"], bundle["H0_last"]
    h_tr_cal = [H0_mid[l][tr_cal_idx].float().to(device) for l in range(L - 1)] + [H0_last[tr_cal_idx].float().to(device)]
    h_val = [H0_mid[l][val_idx].float().to(device) for l in range(L - 1)] + [H0_last[val_idx].float().to(device)]

    k_frac = float(cargs.get("k_frac", 0.20))
    k_max_cap = int(cargs.get("k_max_cap", 256))
    use_sp = not bool(cargs.get("no_sparsity", False))

    z_ev, p_ev, hs_ev = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
    as_ev = router.route(z_ev, hs_ev, act_mask, mode="hard", unconstrained_global=False)

    # 1. Odd compression spectrum + polarity & coordinate effective ranks
    ti, pi = torch.where(act_mask)
    b_comp_chunks: List[torch.Tensor] = []
    B_act_all = bundle["B_fp_bf16"][ti, pi]
    for s0 in range(0, B_act_all.shape[0], 4096):
        b_comp_chunks.append(enc.odd_comp(B_act_all[s0 : s0 + 4096].float()))
    b_comp_act = torch.cat(b_comp_chunks, dim=0)

    tan_act = router.log_o(z_ev)[ti, pi]
    p_act = p_ev[ti, pi]
    spec_out = {
        "odd_comp_256_uncentered": gram_spectrum_stats(b_comp_act, center=False),
        "p_code_32_uncentered": gram_spectrum_stats(p_act, center=False),
        "tangent_16_uncentered": gram_spectrum_stats(tan_act, center=False),
        "tangent_16_centered": gram_spectrum_stats(tan_act, center=True),
    }

    # 2. True eta^2 vs RMS eta null fractions
    a_null = as_ev["a_hard_null"]
    eta_act = eta_flat[act_mask]
    null_act = a_null[act_mask]
    eta2_act = eta_act * eta_act
    per_l_null_e2: List[float] = []
    per_l_null_rms: List[float] = []
    for l in range(L):
        s0, s1 = l * 3072, (l + 1) * 3072
        ml = act_mask[:, s0:s1]
        nl = a_null[:, s0:s1][ml]
        el = eta_flat[:, s0:s1][ml]
        e2l = el * el
        per_l_null_rms.append(float((nl * el).sum().item() / el.sum().clamp_min(1e-12).item()))
        per_l_null_e2.append(float((nl * e2l).sum().item() / e2l.sum().clamp_min(1e-12).item()))

    null_stats = {
        "a_null_mean": float(null_act.mean().item()),
        "a_null_rms_frac_eta": float((null_act * eta_act).sum().item() / eta_act.sum().clamp_min(1e-12).item()),
        "a_null_true_energy_frac_eta2": float((null_act * eta2_act).sum().item() / eta2_act.sum().clamp_min(1e-12).item()),
        "per_layer_null_rms_eta": per_l_null_rms,
        "per_layer_null_true_energy_eta2": per_l_null_e2,
    }

    # 3. Radial shell & dispersion stats (meaningful for lorentz / euclidean)
    geom_stats: Dict[str, object] = {}
    if geom in ("lorentz", "euclidean"):
        rad_fn = lorentz_radius if geom == "lorentz" else euc_radius
        act_u = router.active_region_mask
        r_u = as_ev["r_u"][act_u]
        rho_u = as_ev["rho_u"][act_u]
        margin_u = r_u - rho_u - router.r_safe
        r_z_all = rad_fn(z_ev)
        r_z_by_layer = {f"B{l+5}": quantiles_dict(r_z_all[:, l * 3072 : (l + 1) * 3072][act_mask[:, l * 3072 : (l + 1) * 3072]]) for l in range(L)}
        r_z_by_task = {TASKS_3[t]: quantiles_dict(r_z_all[t][act_mask[t]]) for t in range(T)}

        # Within-region geodesic distance & radial std
        max_a, max_u = as_ev["a_reg"].max(dim=-1)
        assigned = act_mask & (max_a > 1e-5)
        ta, pa = torch.where(assigned)
        ua = max_u[ta, pa]
        d_mem = torch.sqrt(router.dist_sq(z_ev[ta, pa], as_ev["u_centers"][ua]).clamp_min(0.0))
        w_mem = (eta_flat[ta, pa] ** 2).clamp_min(1e-12)
        d_mem_wmean = float((d_mem * w_mem).sum().item() / w_mem.sum().item())

        within_ball_r_stds: List[float] = []
        within_ball_counts: List[int] = []
        for u in torch.where(act_u)[0].tolist():
            mu = act_mask & (as_ev["a_reg"][..., u] > 1e-5)
            cnt = int(mu.sum().item())
            if cnt >= 5:
                within_ball_r_stds.append(float(r_z_all[mu].std(unbiased=False).item()))
                within_ball_counts.append(cnt)

        geom_stats = {
            "r_safe": float(router.r_safe),
            "rho_max": float(router.rho_max),
            "free_geometry": bool(getattr(router, "free_geometry", False)),
            "active_ball_r_u": quantiles_dict(r_u),
            "active_ball_rho_u": quantiles_dict(rho_u),
            "active_ball_safety_margin": quantiles_dict(margin_u),
            "active_neuron_r_z_all": quantiles_dict(r_z_all[act_mask]),
            "active_neuron_r_z_by_layer": r_z_by_layer,
            "active_neuron_r_z_by_task": r_z_by_task,
            "within_region_dist_energy_wmean": d_mem_wmean,
            "within_region_dist_quantiles": quantiles_dict(d_mem),
            "within_ball_neuron_count_quantiles": quantiles_dict(torch.tensor(within_ball_counts, dtype=torch.float32)) if within_ball_counts else {},
            "within_ball_r_z_std_mean": sum(within_ball_r_stds) / max(1, len(within_ball_r_stds)),
        }

    # 4. Compute C_full, C_base (Wg=0), S_abs, and R_geo + cancellation
    cs_stats = compute_C_S_and_Rgeo(router, cc, z_ev, p_ev, eta_flat, as_ev["a_reg"], as_ev["u_centers"])
    C_full = cs_stats["C_full"]
    C_base = cs_stats["C_base"]
    S_abs = cs_stats["S_abs"]

    # Recalibrate cc.theta_cal for full model under checkpoint's training sparsity policy
    cc.calibrate_fixed_thresholds(
        h_tr_cal, C_full, router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sp
    )

    # Full eval (layer FVU, L0, local gram MSE, region-level FVU)
    eval_full = eval_layer_and_local_with_C(
        bundle, h_val, z_ev, p_ev, as_ev, router, cc,
        C_pred=C_full, C_sal=C_full, theta_custom=None,
        k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sp, compute_local=True,
    )
    region_eval = compute_true_region_fvu(
        bundle, h_val, as_ev, router, cc, C_full, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sp
    )

    # 5. Fixed-routing ablation: ACTUALLY zero cc.W_g.data inside try/finally while keeping routing frozen
    fixed_routing_ablation: Dict[str, object] = {}
    if geom in ("lorentz", "euclidean"):
        w_g_bak = cc.W_g.data.clone()
        try:
            cc.W_g.data.zero_()
            eval_base_frozen_mask = eval_layer_and_local_with_C(
                bundle, h_val, z_ev, p_ev, as_ev, router, cc,
                C_pred=C_base, C_sal=C_base, theta_custom=cc.theta_cal,
                k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sp, compute_local=True,
                fixed_f_sp_list=eval_full["f_sp_list"], fixed_D_eff_list=eval_full["D_eff_list"],
            )
            eval_base_fixed_th = eval_layer_and_local_with_C(
                bundle, h_val, z_ev, p_ev, as_ev, router, cc,
                C_pred=C_base, C_sal=C_base, theta_custom=cc.theta_cal,
                k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sp, compute_local=True,
            )
            th_base_recal = (
                calibrate_custom_thresholds(cc, h_tr_cal, C_base, router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap)
                if use_sp else torch.zeros_like(cc.theta_cal)
            )
            eval_base_recal = eval_layer_and_local_with_C(
                bundle, h_val, z_ev, p_ev, as_ev, router, cc,
                C_pred=C_base, C_sal=C_base, theta_custom=th_base_recal,
                k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sp, compute_local=True,
            )
        finally:
            cc.W_g.data.copy_(w_g_bak)

        # Relative layer output shift ||F_base - F_full|| / ||F_full||
        num_mid, den_mid, num_b12, den_b12 = 0.0, 0.0, 0.0, 0.0
        for l in range(L):
            pf = eval_full["preds"][l]
            pb = eval_base_fixed_th["preds"][l]
            d2 = float(((pb - pf) ** 2).sum().item())
            f2 = float((pf ** 2).sum().item())
            if l < 7:
                num_mid += d2; den_mid += f2
            else:
                num_b12 += d2; den_b12 += f2

        fixed_routing_ablation = {
            "wg_actually_zeroed": True,
            "rel_shift_b5_b11_fixed_th": math.sqrt(num_mid / max(den_mid, 1e-12)),
            "rel_shift_b12_fixed_th": math.sqrt(num_b12 / max(den_b12, 1e-12)),
            "full_fvu_b5_b11": eval_full["fvu_b5_b11"],
            "full_fvu_b12": eval_full["fvu_b12"],
            "full_elocal_b5_b11": eval_full["e_local_b5_b11"],
            "full_elocal_b12": eval_full["e_local_b12"],
            "no_geom_mod_frozen_mask_fvu_b5_b11": eval_base_frozen_mask["fvu_b5_b11"],
            "no_geom_mod_frozen_mask_fvu_b12": eval_base_frozen_mask["fvu_b12"],
            "no_geom_mod_frozen_mask_elocal_b5_b11": eval_base_frozen_mask["e_local_b5_b11"],
            "no_geom_mod_frozen_mask_elocal_b12": eval_base_frozen_mask["e_local_b12"],
            "no_geom_mod_fixed_th_fvu_b5_b11": eval_base_fixed_th["fvu_b5_b11"],
            "no_geom_mod_fixed_th_fvu_b12": eval_base_fixed_th["fvu_b12"],
            "no_geom_mod_fixed_th_elocal_b5_b11": eval_base_fixed_th["e_local_b5_b11"],
            "no_geom_mod_fixed_th_elocal_b12": eval_base_fixed_th["e_local_b12"],
            "no_geom_mod_recal_fvu_b5_b11": eval_base_recal["fvu_b5_b11"],
            "no_geom_mod_recal_fvu_b12": eval_base_recal["fvu_b12"],
            "no_geom_mod_recal_elocal_b5_b11": eval_base_recal["e_local_b5_b11"],
            "no_geom_mod_recal_elocal_b12": eval_base_recal["e_local_b12"],
        }

    # 6. Sparsity & B12 L0 probe: signed BatchTopK vs unsigned |c| S_abs BatchTopK vs dense (use_sparsity=False)
    th_unsigned = calibrate_custom_thresholds(
        cc, h_tr_cal, S_abs, router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap
    )
    eval_unsigned = eval_layer_and_local_with_C(
        bundle, h_val, z_ev, p_ev, as_ev, router, cc,
        C_pred=C_full, C_sal=S_abs, theta_custom=th_unsigned,
        k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=True, compute_local=False,
    )
    eval_dense = eval_layer_and_local_with_C(
        bundle, h_val, z_ev, p_ev, as_ev, router, cc,
        C_pred=C_full, C_sal=C_full, theta_custom=None,
        k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=False, compute_local=False,
    )

    return {
        "ckpt_path": ckpt_path,
        "tag": cargs.get("tag", os.path.basename(ckpt_path)),
        "geometry": geom,
        "K_max": int(router.K_max),
        "K_act": int(router.active_region_mask.sum().item()),
        "q_max": int(cc.q_max),
        "M_act": int(cc.comp_mask.sum().item()),
        "trained_use_sparsity": use_sp,
        "free_geometry": bool(cargs.get("free_geometry", False)),
        "null_fractions": null_stats,
        "spectra": spec_out,
        "geometry_radii_and_dispersion": geom_stats,
        "bypass_and_cancellation": {
            "R_geo_overall": cs_stats["R_geo_overall"],
            "R_geo_by_layer": cs_stats["R_geo_by_layer"],
            "mod_energy_total": cs_stats["mod_energy_total"],
            "base_energy_total": cs_stats["base_energy_total"],
            "cross_energy_total": cs_stats["cross_energy_total"],
            "full_energy_total": cs_stats["full_energy_total"],
            "R_geo_note": cs_stats["R_geo_note"],
            "M0_frob_mean": cs_stats["M0_frob_mean"],
            "M0_frob_max": cs_stats["M0_frob_max"],
            "M0_spec_mean": cs_stats["M0_spec_mean"],
            "Wg_frob_mean": cs_stats["Wg_frob_mean"],
            "Wg_frob_max": cs_stats["Wg_frob_max"],
            "Wg_spec_mean": cs_stats["Wg_spec_mean"],
            "cancellation_overall": cs_stats["cancellation_overall"],
            "cancellation_by_layer": cs_stats["cancellation_by_layer"],
        },
        "fixed_routing_ablation": fixed_routing_ablation,
        "region_level_eval": region_eval,
        "sparsity_and_b12_probe": {
            "default": {
                "fvu_b5_b11": eval_full["fvu_b5_b11"],
                "fvu_b12": eval_full["fvu_b12"],
                "l0_b5_b11": eval_full["l0_b5_b11"],
                "l0_b12": eval_full["l0_b12"],
                "e_local_b5_b11": eval_full["e_local_b5_b11"],
                "e_local_b12": eval_full["e_local_b12"],
            },
            "unsigned_saliency_topk": {
                "fvu_b5_b11": eval_unsigned["fvu_b5_b11"],
                "fvu_b12": eval_unsigned["fvu_b12"],
                "l0_b5_b11": eval_unsigned["l0_b5_b11"],
                "l0_b12": eval_unsigned["l0_b12"],
            },
            "dense_no_topk": {
                "fvu_b5_b11": eval_dense["fvu_b5_b11"],
                "fvu_b12": eval_dense["fvu_b12"],
                "l0_b5_b11": eval_dense["l0_b5_b11"],
                "l0_b12": eval_dense["l0_b12"],
            },
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[
            "/root/autodl-tmp/mhron_v50/results/lor_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/euc_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/nogeom_cc_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/rand_part_checkpoint.pt",
        ],
    )
    parser.add_argument("--out", type=str, default="/root/autodl-tmp/mhron_v50/results/v50_forensic_74307cd.json")
    parser.add_argument("--skip_fp_audit", action="store_true")
    args = parser.parse_args()

    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_phase0_bundle(device=device)

    out_report: Dict[str, object] = {}
    if not args.skip_fp_audit:
        print("Running Phase 0 fingerprint spectral audit...", flush=True)
        out_report["phase0_fingerprint_spectra"] = audit_phase0_fingerprints(bundle)

    ckpt_results: Dict[str, object] = {}
    for cp in args.ckpts:
        res = inspect_checkpoint(cp, bundle, device)
        ckpt_results[res["tag"]] = res

    out_report["checkpoints"] = ckpt_results
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_report, f, indent=2)
    print(f"SAVED FORENSIC REPORT -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
