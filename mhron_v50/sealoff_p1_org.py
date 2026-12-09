import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from diag_v50_org_and_conflict import (
    build_native_layer_samples,
    fast_auroc,
    fast_spearman,
    feat_eigs_stats,
    gram_eigs_stats,
    load_ckpt_and_route,
    subcluster_separability,
)
from diag_oracle_and_read import load_phase0_bundle
from mhron40_data import TASKS_3, disable_tf32
from rw_crosscoder import TARGET_BLOCKS


def exact_auprc(scores: torch.Tensor, pos_mask: torch.Tensor) -> Optional[float]:
    """
    Exact distinct-threshold Average Precision (matches sklearn average_precision_score)
    without tie-order bias when discrete or zero-heavy similarity scores are evaluated.
    """
    n_pos = int(pos_mask.sum().item())
    n_tot = int(pos_mask.numel())
    if n_pos < 3 or n_tot < 10 or n_pos == n_tot:
        return None
    s = scores.float().reshape(-1)
    y = pos_mask.reshape(-1).bool()
    order = torch.argsort(s, descending=True)
    s_sorted = s[order]
    y_sorted = y[order].float()

    tp = torch.cumsum(y_sorted, dim=0)
    distinct_mask = torch.ones_like(s_sorted, dtype=torch.bool)
    distinct_mask[:-1] = s_sorted[:-1] != s_sorted[1:]
    idx_d = torch.where(distinct_mask)[0]

    tp_d = tp[idx_d]
    prec_d = tp_d / (idx_d.float() + 1.0)
    rec_d = tp_d / float(n_pos)
    rec_prev = torch.cat([torch.zeros(1, device=s.device), rec_d[:-1]], dim=0)
    ap = ((rec_d - rec_prev) * prec_d).sum()
    return float(ap.item())


def weighted_eigs_stats(X: torch.Tensor, w: torch.Tensor, center: bool = True) -> Dict[str, float]:
    """Weighted effective rank stats on centered covariance Sigma_w [D, D]."""
    Xf = X.float()
    wf = w.float().clamp_min(0.0)
    w_sum = wf.sum().clamp_min(1e-12)
    wn = wf / w_sum
    if center:
        mu = (wn.unsqueeze(-1) * Xf).sum(dim=0, keepdim=True)
        Xf = Xf - mu
    Xw = Xf * torch.sqrt(wn).unsqueeze(-1)
    G = (Xw.t() @ Xw) if Xw.shape[1] <= Xw.shape[0] else (Xw @ Xw.t())
    return gram_eigs_stats(G)


def partial_spearman_from_tensors(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, max_n: int = 200000) -> Dict[str, float]:
    """
    Exact partial Spearman correlation:
      - r(x, z | y): unique association between x (e.g., d_z) and z (d_F) controlling for y (d_p)
      - r(y, z | x): unique association between y (d_p) and z (d_F) controlling for x (d_z)
    """
    xf = x.reshape(-1).float()
    yf = y.reshape(-1).float()
    zf = z.reshape(-1).float()
    n = int(xf.numel())
    if n < 10:
        return {"r_xz": 0.0, "r_yz": 0.0, "r_xy": 0.0, "partial_xz_given_y": 0.0, "partial_yz_given_x": 0.0}
    if n > max_n:
        idx = torch.linspace(0, n - 1, max_n, device=xf.device).long()
        xf, yf, zf = xf[idx], yf[idx], zf[idx]

    def _ranks(v: torch.Tensor) -> torch.Tensor:
        r = torch.argsort(torch.argsort(v)).float()
        r = r - r.mean()
        return r / r.norm().clamp_min(1e-12)

    rx, ry, rz = _ranks(xf), _ranks(yf), _ranks(zf)
    r_xz = float((rx * rz).sum().clamp(-0.99999, 0.99999).item())
    r_yz = float((ry * rz).sum().clamp(-0.99999, 0.99999).item())
    r_xy = float((rx * ry).sum().clamp(-0.99999, 0.99999).item())

    p_xz = (r_xz - r_xy * r_yz) / math.sqrt(max(1e-12, (1.0 - r_xy * r_xy) * (1.0 - r_yz * r_yz)))
    p_yz = (r_yz - r_xy * r_xz) / math.sqrt(max(1e-12, (1.0 - r_xy * r_xy) * (1.0 - r_xz * r_xz)))
    return {
        "r_xz": r_xz,
        "r_yz": r_yz,
        "r_xy": r_xy,
        "partial_xz_given_y": float(p_xz),
        "partial_yz_given_x": float(p_yz),
    }


@torch.no_grad()
def per_query_retrieval_vectors(
    d_mat: torch.Tensor,
    abs_rho: torch.Tensor,
    valid_mask: torch.Tensor,
    ks: Sequence[int] = (5, 10, 20),
    compute_query_spearman: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    For each query row i, compute exact Recall@K, NDCG@K, and per-query Spearman
    exclusively over partner columns j where valid_mask[i, j] is True.
    Returns 1D tensor [M] per metric (NaN where row has < max(ks) valid partners).
    """
    M = d_mat.shape[0]
    device = d_mat.device
    k_max = max(ks)

    s_true = torch.where(valid_mask, abs_rho.float(), torch.full_like(abs_rho, -1e9))
    d_pred = torch.where(valid_mask, d_mat.float(), torch.full_like(d_mat, 1e9))

    true_top_max = torch.topk(s_true, k=k_max, dim=-1).indices
    pred_top_max = torch.topk(d_pred, k=k_max, dim=-1, largest=False).indices

    out: Dict[str, torch.Tensor] = {}
    for k in ks:
        tk = true_top_max[:, :k]
        pk = pred_top_max[:, :k]
        hits = (pk.unsqueeze(-1) == tk.unsqueeze(1)).any(dim=-1).float().mean(dim=-1)
        out[f"recall@{k}"] = hits

        discounts = 1.0 / torch.log2(torch.arange(2, k + 2, device=device, dtype=torch.float32))
        dcg = (torch.gather(abs_rho.float(), 1, pk) * discounts.unsqueeze(0)).sum(dim=-1)
        idcg = (torch.gather(abs_rho.float(), 1, tk) * discounts.unsqueeze(0)).sum(dim=-1).clamp_min(1e-12)
        out[f"ndcg@{k}"] = dcg / idcg

    if compute_query_spearman:
        d_f = torch.sqrt((2.0 * (1.0 - abs_rho.float())).clamp_min(0.0))
        counts = valid_mask.sum(dim=-1)
        n_c = int(counts[0].item())
        if n_c >= 10 and bool((counts == n_c).all().item()):
            # Vectorized GPU exact Spearman when all rows share identical valid partner count
            dv = d_mat.float()[valid_mask].view(M, n_c)
            fv = d_f[valid_mask].view(M, n_c)
            rx = torch.argsort(torch.argsort(dv, dim=-1), dim=-1).float()
            ry = torch.argsort(torch.argsort(fv, dim=-1), dim=-1).float()
            rx = rx - rx.mean(dim=-1, keepdim=True)
            ry = ry - ry.mean(dim=-1, keepdim=True)
            denom = torch.sqrt((rx * rx).sum(dim=-1) * (ry * ry).sum(dim=-1)).clamp_min(1e-12)
            out["query_spearman"] = (rx * ry).sum(dim=-1) / denom
        else:
            sp_vec = torch.zeros(M, dtype=torch.float32, device=device)
            for i in range(M):
                vm = valid_mask[i]
                if int(vm.sum().item()) >= 10:
                    sp_vec[i] = fast_spearman(d_mat[i, vm], d_f[i, vm], max_n=2000)
            out["query_spearman"] = sp_vec

    return out


def bootstrap_ci_1d(vals: torch.Tensor, B: int = 1000, seed: int = 2026) -> Dict[str, float]:
    """Paired/single 1D vector bootstrap CI95 & two-sided p-value vs 0."""
    vf = vals.reshape(-1).float().cpu()
    n = int(vf.numel())
    if n < 3:
        m = float(vf.mean().item()) if n > 0 else 0.0
        return {"mean": m, "ci95_low": m, "ci95_high": m, "p_two_sided_vs_0": 1.0}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, n, (B, n), generator=gen)
    boot_means = vf[idx].mean(dim=-1)
    obs = float(vf.mean().item())
    ci_l = float(torch.quantile(boot_means, 0.025).item())
    ci_h = float(torch.quantile(boot_means, 0.975).item())
    p_pos = float((boot_means <= 0.0).float().mean().item())
    p_neg = float((boot_means >= 0.0).float().mean().item())
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"mean": obs, "ci95_low": ci_l, "ci95_high": ci_h, "p_two_sided_vs_0": p_two}


@torch.no_grad()
def natural_community_analysis(abs_rho_sub: torch.Tensor, k_nn: int = 10) -> Dict[str, object]:
    """
    Build mutual k-NN affinity graph weighted by |rho_ij| WITHOUT forcing k=2 or k=4.
    Finds:
      - natural Laplacian eigengap k* in [2, min(12, N//4)]
      - deterministic greedy modularity-optimal partition (labels_mod, k_mod, Q_mod)
    """
    N = int(abs_rho_sub.shape[0])
    device = abs_rho_sub.device
    A = abs_rho_sub.float().clone().clamp_min(0.0)
    A.fill_diagonal_(0.0)
    k_use = min(k_nn, max(2, N // 4))

    # Mutual kNN mask (with fallback union edge for any zero-degree node)
    topk_idx = torch.topk(A, k=k_use, dim=-1).indices
    knn_mask = torch.zeros((N, N), dtype=torch.bool, device=device)
    knn_mask.scatter_(1, topk_idx, True)
    W = A * (knn_mask & knn_mask.t()).float()
    iso = W.sum(dim=-1) <= 1e-8
    if bool(iso.any().item()):
        W_union = A * (knn_mask | knn_mask.t()).float()
        W = torch.where(iso.unsqueeze(1) | iso.unsqueeze(0), W_union, W)

    # Normalized Laplacian L_sym = I - D^-1/2 W D^-1/2
    deg = W.sum(dim=-1).clamp_min(1e-8)
    d_inv_sqrt = deg.rsqrt()
    S_norm = W * d_inv_sqrt.unsqueeze(1) * d_inv_sqrt.unsqueeze(0)
    L_sym = torch.eye(N, device=device) - S_norm
    evals = torch.linalg.eigvalsh(L_sym).clamp_min(0.0).sort().values
    n_comp = int((evals < 1e-4).sum().item())
    k_max_cand = min(12, max(3, N // 5))
    gaps = evals[2 : k_max_cand + 1] - evals[1:k_max_cand]
    if gaps.numel() > 0:
        k_eigengap = int(torch.argmax(gaps).item()) + 2
        max_eigengap = float(gaps.max().item())
    else:
        k_eigengap = 2
        max_eigengap = 0.0

    # Fast deterministic Louvain Phase-1 greedy node-move modularity optimization on sparse adjacency list
    two_m = float(W.sum().item())
    if two_m <= 1e-8:
        labels_mod = torch.zeros(N, dtype=torch.long, device=device)
        return {
            "k_eigengap": k_eigengap,
            "max_eigengap": max_eigengap,
            "n_connected_components": n_comp,
            "k_mod": 1,
            "k_mod_ge3": 1 if N >= 3 else 0,
            "Q_mod": 0.0,
            "labels_mod": labels_mod,
        }

    W_cpu = W.cpu().tolist()
    nbrs = [[(j, w) for j, w in enumerate(W_cpu[i]) if w > 0.0] for i in range(N)]
    k_vec = [sum(w for _, w in nbrs[i]) for i in range(N)]
    comm = list(range(N))
    sigma_tot = list(k_vec)

    for _ in range(20):
        moved = 0
        for i in range(N):
            c_old = comm[i]
            k_i = k_vec[i]
            sigma_tot[c_old] -= k_i
            k_in_c: Dict[int, float] = {c_old: 0.0}
            for j, w_ij in nbrs[i]:
                cj = comm[j]
                k_in_c[cj] = k_in_c.get(cj, 0.0) + w_ij

            best_c = c_old
            best_score = k_in_c[c_old] - (k_i * sigma_tot[c_old]) / two_m
            for c_cand in sorted(k_in_c.keys()):
                sc = k_in_c[c_cand] - (k_i * sigma_tot[c_cand]) / two_m
                if sc > best_score + 1e-12:
                    best_score = sc
                    best_c = c_cand
            comm[i] = best_c
            sigma_tot[best_c] += k_i
            if best_c != c_old:
                moved += 1
        if moved == 0:
            break

    # Exact Newman-Girvan modularity Q
    e_in = 0.0
    for i in range(N):
        ci = comm[i]
        for j, w_ij in nbrs[i]:
            if comm[j] == ci:
                e_in += w_ij
    cur_Q = (e_in - sum(s * s for s in sigma_tot) / two_m) / two_m
    labels_cur = comm

    # Filter tiny singleton communities (<3 nodes) for separability check while reporting raw k_mod
    uniq = sorted(set(labels_cur))
    remap = {old: new for new, old in enumerate(uniq)}
    labels_mod = torch.tensor([remap[x] for x in labels_cur], dtype=torch.long, device=device)
    counts = torch.bincount(labels_mod)
    k_mod_raw = len(uniq)
    k_mod_nontrivial = int((counts >= 3).sum().item())
    return {
        "k_eigengap": k_eigengap,
        "max_eigengap": max_eigengap,
        "n_connected_components": n_comp,
        "k_mod": k_mod_raw,
        "k_mod_ge3": k_mod_nontrivial,
        "Q_mod": cur_Q,
        "labels_mod": labels_mod,
    }


@torch.no_grad()
def evaluate_model_p1(model: dict, bundle: dict, layer_samples: List[dict], device: torch.device) -> dict:
    """Run complete Pillar 1A, 1B, and 1C diagnostics for one checkpoint."""
    router = model["router"]
    z_ev = model["z_ev"]       # [T, P, D]
    p_ev = model["p_ev"]       # [T, P, pol_dim]
    as_ev = model["as_ev"]
    geom = model["geometry"]
    a_hard = as_ev["a_hard_reg"].float()    # [T, P, K_max]
    a_null = as_ev["a_hard_null"].float()   # [T, P]
    act_mask = bundle["act_mask"]           # [T, P]
    eta_flat = bundle["eta_flat"].float()   # [T, P]
    T, P, K_max = a_hard.shape
    L = len(TARGET_BLOCKS)

    u_centers_all, r_u_all, rho_u_all = router.get_balls()
    act_u_list = torch.where(router.active_region_mask)[0].tolist()

    # For non-geometric models ('none', 'random_partition'), define weighted mean centers in z space for reference only
    if geom in ("none", "random_partition"):
        tan_all = router.log_o(z_ev)
        w_all = a_hard * eta_flat.unsqueeze(-1)
        denom_u = w_all.sum(dim=(0, 1)).clamp_min(1e-8)
        ref_centers = torch.einsum("tpu,tpd->ud", w_all, tan_all) / denom_u.unsqueeze(-1)
    else:
        ref_centers = u_centers_all

    # Sanity unit check: ||logmap_to_o(z_u, z_i)||_2 == d_geom(z_u, z_i)
    if geom in ("lorentz", "euclidean") and len(act_u_list) > 0:
        u0 = act_u_list[0]
        zc_chk = ref_centers[u0].unsqueeze(0).expand(256, -1)
        zi_chk = z_ev[0, :256]
        v_chk = router.logmap_to_o(zc_chk, zi_chk)
        v_norm = torch.sqrt((v_chk * v_chk).sum(dim=-1).clamp_min(0.0))
        d_chk = torch.sqrt(router.dist_sq(zc_chk, zi_chk).clamp_min(0.0))
        max_logmap_err = float((v_norm - d_chk).abs().max().item())
        assert max_logmap_err < 1e-4, f"logmap norm mismatch for {model['tag']}: {max_logmap_err}"
    else:
        max_logmap_err = 0.0

    # =========================================================================
    # PILLAR 1B (Global Multi-Membership, Task Composition & Local Tangent PR)
    # =========================================================================
    a_act_only = a_hard[act_mask][:, act_u_list]  # [N_act, K_act]
    null_act = a_null[act_mask]
    n_reg_per_neuron = (a_act_only > 1e-3).sum(dim=-1).float()
    a_norm_sum = a_act_only.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p_mem = a_act_only / a_norm_sum
    eff_reg_cnt = torch.where(
        a_act_only.sum(dim=-1) > 1e-3,
        torch.exp(-(p_mem * p_mem.clamp_min(1e-12).log()).sum(dim=-1)),
        torch.zeros(a_act_only.shape[0], device=device),
    )
    multimem_summary = {
        "n_active_neurons_total": int(act_mask.sum().item()),
        "K_active": len(act_u_list),
        "null_frac_mean": float(null_act.mean().item()),
        "frac_ge2_regions": float((n_reg_per_neuron >= 2).float().mean().item()),
        "mean_active_regions_per_neuron": float(n_reg_per_neuron.mean().item()),
        "median_active_regions_per_neuron": float(torch.median(n_reg_per_neuron).item()),
        "p90_active_regions_per_neuron": float(torch.quantile(n_reg_per_neuron, 0.90).item()),
        "mean_effective_region_count_expH": float(eff_reg_cnt.mean().item()),
        "max_logmap_norm_vs_dist_err": max_logmap_err,
    }

    # Global per-region multi-membership local tangent PR + argmax comparison + task/layer composition
    a_layer_u = a_hard.view(T, L, 3072, K_max)
    eta_layer = eta_flat.view(T, L, 3072)
    act_layer = act_mask.view(T, L, 3072)
    u_argmax_global = torch.where(a_null > 0.5, torch.full_like(act_mask, -1, dtype=torch.long), torch.argmax(a_hard, dim=-1))

    region_local_pr_full, region_local_exph_full, region_local_r95_full = [], [], []
    region_local_pr_argmax = []
    region_global_origin_pr = []
    n_3task_05, n_2task_05, n_1task_05 = 0, 0, 0
    n_3task_15, n_2task_15, n_1task_15 = 0, 0, 0
    pair_shared_05 = {"DTD+Cars": 0, "DTD+MNIST": 0, "Cars+MNIST": 0}
    pair_shared_15 = {"DTD+Cars": 0, "DTD+MNIST": 0, "Cars+MNIST": 0}
    layer_spans = []

    for u in act_u_list:
        w_u = a_hard[:, :, u] * act_mask.float()  # [T, P]
        ti_u, pi_u = torch.where(w_u > 1e-3)
        n_m = int(ti_u.numel())
        if n_m >= 20:
            zi_u = z_ev[ti_u, pi_u]
            wi_u = w_u[ti_u, pi_u]
            zc_u = ref_centers[u].unsqueeze(0).expand_as(zi_u)
            if geom in ("lorentz", "euclidean"):
                v_u = router.logmap_to_o(zc_u, zi_u)
            else:
                v_u = router.log_o(zi_u) - zc_u
            st_u = weighted_eigs_stats(v_u, wi_u, center=True)
            region_local_pr_full.append(st_u["PR"])
            region_local_exph_full.append(st_u["expH"])
            region_local_r95_full.append(st_u["r_95"])
            st_orig = weighted_eigs_stats(router.log_o(zi_u), wi_u, center=True)
            region_global_origin_pr.append(st_orig["PR"])

            # argmax comparison on same region
            mask_arg = (u_argmax_global == u) & act_mask
            if int(mask_arg.sum().item()) >= 20:
                ta_i, pa_i = torch.where(mask_arg)
                zi_a = z_ev[ta_i, pa_i]
                zc_a = ref_centers[u].unsqueeze(0).expand_as(zi_a)
                v_a = router.logmap_to_o(zc_a, zi_a) if geom in ("lorentz", "euclidean") else (router.log_o(zi_a) - zc_a)
                region_local_pr_argmax.append(feat_eigs_stats(v_a, center=True)["PR"])

        # Task & layer composition (energy-weighted)
        e_tl = (a_layer_u[:, :, :, u] * eta_layer * act_layer.float()).sum(dim=2)  # [T, L]
        e_t = e_tl.sum(dim=1)
        tot_e = float(e_t.sum().item())
        if tot_e > 1e-8:
            sh = (e_t / tot_e).tolist()
            p05 = [idx for idx, s in enumerate(sh) if s >= 0.05]
            p15 = [idx for idx, s in enumerate(sh) if s >= 0.15]
            if len(p05) == 3:
                n_3task_05 += 1
            elif len(p05) == 2:
                n_2task_05 += 1
                key = f"{TASKS_3[p05[0]]}+{TASKS_3[p05[1]]}"
                pair_shared_05[key] = pair_shared_05.get(key, 0) + 1
            elif len(p05) == 1:
                n_1task_05 += 1
            if len(p15) == 3:
                n_3task_15 += 1
            elif len(p15) == 2:
                n_2task_15 += 1
                key = f"{TASKS_3[p15[0]]}+{TASKS_3[p15[1]]}"
                pair_shared_15[key] = pair_shared_15.get(key, 0) + 1
            elif len(p15) == 1:
                n_1task_15 += 1
            l_sh = e_tl.sum(dim=0) / tot_e
            layer_spans.append(int((l_sh >= 0.02).sum().item()))

    # Also compute per-(l, u) local tangent PR across full 3*3072 neurons in layer l
    per_lu_local_pr = []
    for l in range(L):
        s0, s1 = l * 3072, (l + 1) * 3072
        for u in act_u_list:
            w_lu = a_hard[:, s0:s1, u] * act_mask[:, s0:s1].float()
            ti_lu, pi_lu = torch.where(w_lu > 1e-3)
            if int(ti_lu.numel()) >= 20:
                zi_lu = z_ev[ti_lu, s0 + pi_lu]
                zc_lu = ref_centers[u].unsqueeze(0).expand_as(zi_lu)
                v_lu = router.logmap_to_o(zc_lu, zi_lu) if geom in ("lorentz", "euclidean") else (router.log_o(zi_lu) - zc_lu)
                per_lu_local_pr.append(weighted_eigs_stats(v_lu, w_lu[ti_lu, pi_lu], center=True)["PR"])

    # =========================================================================
    # PILLAR 1A + 1C + 1B (Sampled 9,600 neurons with Exact Rank-2 Native Gram)
    # =========================================================================
    method_names = ["z_geom", "p_inv", "zp_eq", "zp_w25", "zp_w75", "reg_comem_cos", "B_raw_inv", "A_raw", "random"]
    per_layer_1a = []
    per_layer_1c = []
    # Store per-query [1200] vectors per layer for paired bootstrap across B5..B11 (l=0..6) and B12 (l=7)
    q_vecs_b5_11: Dict[str, Dict[str, List[torch.Tensor]]] = {m: {k: [] for k in ("recall@10", "ndcg@10", "query_spearman")} for m in method_names}
    q_vecs_b12: Dict[str, Dict[str, List[torch.Tensor]]] = {m: {k: [] for k in ("recall@10", "ndcg@10", "query_spearman")} for m in method_names}

    # Accumulators for Pillar 1B intra-region curves and natural modularity groups
    within_reg_curves: List[dict] = []
    nat_comm_rows: List[dict] = []
    mix_rates: List[float] = []
    pol_rows: List[dict] = []
    within_reg_partial_z, within_reg_partial_p = [], []

    for ls in layer_samples:
        l = ls["layer"]
        t_l = ls["t"]
        idx_l = ls["idx"]
        p_g = ls["p_global"]
        rho = ls["rho"]
        abs_rho = rho.abs()
        d_F = ls["d_F"]
        M = int(t_l.numel())

        z_s = z_ev[t_l, p_g]
        p_s = p_ev[t_l, p_g]
        tan_s = router.log_o(z_s)
        a_s = a_hard[t_l, p_g]  # [M, K_max]

        if geom in ("lorentz", "euclidean"):
            d_z = torch.sqrt(router.dist_sq(z_s.unsqueeze(1), z_s.unsqueeze(0)).clamp_min(0.0))
        else:
            d_z = torch.sqrt(((tan_s.unsqueeze(1) - tan_s.unsqueeze(0)) ** 2).sum(dim=-1).clamp_min(0.0))

        p_n = p_s / p_s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        cos_p = (p_n @ p_n.t()).clamp(-1.0, 1.0)
        d_p_inv = torch.sqrt((2.0 * (1.0 - cos_p.abs())).clamp_min(0.0))

        # Full multi-membership cosine & unnormalized dot product
        a_norm = a_s / a_s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        nz_a = a_s.norm(dim=-1) > 1e-6
        cos_reg = (a_norm @ a_norm.t()) * (nz_a.unsqueeze(1) & nz_a.unsqueeze(0)).float()
        cos_reg = cos_reg.clamp(0.0, 1.0)
        d_reg_cos = 1.0 - cos_reg
        dot_reg = a_s @ a_s.t()

        xt_mask = t_l.unsqueeze(1) != t_l.unsqueeze(0)
        xt_diffslot_mask = xt_mask & (idx_l.unsqueeze(1) != idx_l.unsqueeze(0))

        med_z = float(d_z[xt_mask].median().clamp_min(1e-6).item())
        med_p = float(d_p_inv[xt_mask].median().clamp_min(1e-6).item())
        d_zn = d_z / med_z
        d_pn = d_p_inv / med_p
        d_zp_eq = 0.5 * d_zn + 0.5 * d_pn
        d_zp_25 = 0.25 * d_zn + 0.75 * d_pn
        d_zp_75 = 0.75 * d_zn + 0.25 * d_pn

        gen_r = torch.Generator(device="cpu").manual_seed(999 + l)
        d_rand = torch.rand((M, M), generator=gen_r).to(device)
        d_rand = 0.5 * (d_rand + d_rand.t())

        d_mats = {
            "z_geom": d_z,
            "p_inv": d_p_inv,
            "zp_eq": d_zp_eq,
            "zp_w25": d_zp_25,
            "zp_w75": d_zp_75,
            "reg_comem_cos": d_reg_cos,
            "B_raw_inv": ls["d_B_inv"],
            "A_raw": ls["d_A"],
            "random": d_rand,
        }

        triu_i, triu_j = torch.triu_indices(M, M, offset=1, device=device)
        xt_u = t_l[triu_i] != t_l[triu_j]
        xt_ds_u = xt_u & (idx_l[triu_i] != idx_l[triu_j])
        ar_xt = abs_rho[triu_i, triu_j][xt_u]
        df_xt = d_F[triu_i, triu_j][xt_u]
        ar_xt_ds = abs_rho[triu_i, triu_j][xt_ds_u]
        df_xt_ds = d_F[triu_i, triu_j][xt_ds_u]

        q99_val = float(torch.quantile(ar_xt, 0.99).item())
        thresholds_xt = {
            "ge030": (ar_xt >= 0.30, ar_xt_ds >= 0.30),
            "q99": (ar_xt >= q99_val, ar_xt_ds >= q99_val),
            "ge050": (ar_xt >= 0.50, ar_xt_ds >= 0.50),
        }

        layer_1a_res: Dict[str, object] = {
            "n_pos_xt": {k: int(v[0].sum().item()) for k, v in thresholds_xt.items()},
            "q99_xt_threshold": q99_val,
            "methods_xt": {},
            "methods_xt_diffslot": {},
            "task_pair_breakdown": {},
        }

        for mname, dm in d_mats.items():
            # Cross-task retrieval vectors
            rv_xt = per_query_retrieval_vectors(dm, abs_rho, xt_mask, ks=(5, 10, 20), compute_query_spearman=True)
            rv_ds = per_query_retrieval_vectors(dm, abs_rho, xt_diffslot_mask, ks=(5, 10, 20), compute_query_spearman=False)
            target_store = q_vecs_b5_11 if l < 7 else q_vecs_b12
            for mk in ("recall@10", "ndcg@10", "query_spearman"):
                target_store[mname][mk].append(rv_xt[mk])

            dm_xt = dm[triu_i, triu_j][xt_u]
            dm_ds = dm[triu_i, triu_j][xt_ds_u]
            sim_xt = -dm_xt
            sim_ds = -dm_ds

            auprc_xt, auroc_xt = {}, {}
            auprc_ds, auroc_ds = {}, {}
            for th_k, (pos_xt, pos_ds) in thresholds_xt.items():
                auprc_xt[th_k] = exact_auprc(sim_xt, pos_xt)
                auroc_xt[th_k] = fast_auroc(sim_xt, pos_xt, ~pos_xt)
                auprc_ds[th_k] = exact_auprc(sim_ds, pos_ds)
                auroc_ds[th_k] = fast_auroc(sim_ds, pos_ds, ~pos_ds)

            layer_1a_res["methods_xt"][mname] = {
                "recall@5": float(rv_xt["recall@5"].mean().item()),
                "recall@10": float(rv_xt["recall@10"].mean().item()),
                "recall@20": float(rv_xt["recall@20"].mean().item()),
                "ndcg@10": float(rv_xt["ndcg@10"].mean().item()),
                "ndcg@20": float(rv_xt["ndcg@20"].mean().item()),
                "global_spearman": fast_spearman(dm_xt, df_xt, max_n=200000),
                "query_spearman": float(rv_xt["query_spearman"].mean().item()),
                "auprc": auprc_xt,
                "auroc": auroc_xt,
            }
            layer_1a_res["methods_xt_diffslot"][mname] = {
                "recall@5": float(rv_ds["recall@5"].mean().item()),
                "recall@10": float(rv_ds["recall@10"].mean().item()),
                "recall@20": float(rv_ds["recall@20"].mean().item()),
                "ndcg@10": float(rv_ds["ndcg@10"].mean().item()),
                "ndcg@20": float(rv_ds["ndcg@20"].mean().item()),
                "global_spearman": fast_spearman(dm_ds, df_xt_ds, max_n=200000),
                "auprc": auprc_ds,
                "auroc": auroc_ds,
            }

        # Task-pair breakdown (DTD-Cars, DTD-MNIST, Cars-MNIST)
        for ta, tb in ((0, 1), (0, 2), (1, 2)):
            pair_name = f"{TASKS_3[ta]}-{TASKS_3[tb]}"
            # Query-level bidirectional retrieval for pair (ta, tb)
            pair_mask = ((t_l == ta).unsqueeze(1) & (t_l == tb).unsqueeze(0)) | ((t_l == tb).unsqueeze(1) & (t_l == ta).unsqueeze(0))
            in_pair_rows = (t_l == ta) | (t_l == tb)
            pair_sub_res = {}
            for mname in ("z_geom", "p_inv", "zp_eq", "reg_comem_cos", "B_raw_inv"):
                dm = d_mats[mname]
                # only compute on rows in ta|tb
                sub_idx = torch.where(in_pair_rows)[0]
                rv_p = per_query_retrieval_vectors(
                    dm[sub_idx][:, sub_idx], abs_rho[sub_idx][:, sub_idx],
                    pair_mask[sub_idx][:, sub_idx], ks=(10,), compute_query_spearman=False
                )
                pm_u = ((t_l[triu_i] == ta) & (t_l[triu_j] == tb)) | ((t_l[triu_i] == tb) & (t_l[triu_j] == ta))
                ar_p = abs_rho[triu_i, triu_j][pm_u]
                q99_p = float(torch.quantile(ar_p, 0.99).item())
                pair_sub_res[mname] = {
                    "recall@10": float(rv_p["recall@10"].mean().item()),
                    "ndcg@10": float(rv_p["ndcg@10"].mean().item()),
                    "auprc_q99": exact_auprc(-dm[triu_i, triu_j][pm_u], ar_p >= q99_p),
                    "spearman": fast_spearman(dm[triu_i, triu_j][pm_u], d_F[triu_i, triu_j][pm_u], max_n=120000),
                }
            # Weighted co-membership enrichment using dot(a_i, a_j)
            pm_u = ((t_l[triu_i] == ta) & (t_l[triu_j] == tb)) | ((t_l[triu_i] == tb) & (t_l[triu_j] == ta))
            w_co = dot_reg[triu_i, triu_j][pm_u]
            ar_p = abs_rho[triu_i, triu_j][pm_u]
            co_pos = w_co > 1e-6
            disj = w_co <= 1e-8
            s_co = float(((w_co * ar_p).sum() / w_co.sum().clamp_min(1e-12)).item()) if bool(co_pos.any().item()) else 0.0
            s_disj = float(ar_p[disj].mean().item()) if bool(disj.any().item()) else 0.0
            pair_sub_res["weighted_comem_enrichment"] = {
                "S_co": s_co,
                "S_disj": s_disj,
                "ratio": s_co / max(s_disj, 1e-8),
                "co_frac": float(co_pos.float().mean().item()),
            }
            layer_1a_res["task_pair_breakdown"][pair_name] = pair_sub_res

        per_layer_1a.append(layer_1a_res)

        # Pillar 1C global partial Spearman (cross-task pairs)
        per_layer_1c.append(
            partial_spearman_from_tensors(d_z[triu_i, triu_j][xt_u], d_p_inv[triu_i, triu_j][xt_u], df_xt, max_n=200000)
        )

        # Pillar 1B: Within-(l, u) full multi-membership local tangent space (|M_{l,u}| >= 20)
        for u in act_u_list:
            mu = torch.where(a_s[:, u] > 1e-3)[0]
            n_u = int(mu.numel())
            if n_u < 20:
                continue
            zi_lu = z_s[mu]
            zc_lu = ref_centers[u].unsqueeze(0).expand_as(zi_lu)
            v_lu = router.logmap_to_o(zc_lu, zi_lu) if geom in ("lorentz", "euclidean") else (router.log_o(zi_lu) - zc_lu)
            d_v = torch.sqrt(((v_lu.unsqueeze(1) - v_lu.unsqueeze(0)) ** 2).sum(dim=-1).clamp_min(0.0))
            d_z_sub = d_z[mu][:, mu]
            d_p_sub = d_p_inv[mu][:, mu]
            ar_sub = abs_rho[mu][:, mu]
            rho_sub = rho[mu][:, mu]
            df_sub = d_F[mu][:, mu]
            t_sub = t_l[mu]

            med_vs = float(d_v.median().clamp_min(1e-6).item())
            med_ps = float(d_p_sub.median().clamp_min(1e-6).item())
            d_vp = 0.5 * (d_v / med_vs) + 0.5 * (d_p_sub / med_ps)

            valid_sub = ~torch.eye(n_u, dtype=torch.bool, device=device)
            ks_sub = [k for k in (3, 5, 10) if k < n_u - 1]
            if 20 < n_u - 1:
                ks_sub.append(20)
            ti_s, tj_s = torch.triu_indices(n_u, n_u, offset=1, device=device)

            curve_row = {"layer": f"B{l+5}", "u": int(u), "n_u": n_u, "curves": {}}
            for mname, d_sub in (("v_local", d_v), ("z_geom", d_z_sub), ("p_inv", d_p_sub), ("v_plus_p", d_vp)):
                rv_s = per_query_retrieval_vectors(d_sub, ar_sub, valid_sub, ks=tuple(ks_sub), compute_query_spearman=False)
                m_res = {"spearman": fast_spearman(d_sub[ti_s, tj_s], df_sub[ti_s, tj_s], max_n=100000)}
                for k in ks_sub:
                    m_res[f"recall@{k}"] = float(rv_s[f"recall@{k}"].mean().item())
                    m_res[f"ndcg@{k}"] = float(rv_s[f"ndcg@{k}"].mean().item())
                curve_row["curves"][mname] = m_res
            within_reg_curves.append(curve_row)

            # Within-region partial Spearman
            ps_sub = partial_spearman_from_tensors(d_v[ti_s, tj_s], d_p_sub[ti_s, tj_s], df_sub[ti_s, tj_s], max_n=100000)
            within_reg_partial_z.append(ps_sub["partial_xz_given_y"])
            within_reg_partial_p.append(ps_sub["partial_yz_given_x"])

            # Cross-task local mixing rate inside multi-task region (at least 2 tasks with >= 5 neurons)
            t_cnts = [(t_sub == tt).sum().item() for tt in range(T)]
            n_tasks_ge5 = sum(1 for c in t_cnts if c >= 5)
            if n_tasks_ge5 >= 2 and n_u >= 25:
                k_mix = min(10, n_u - 1)
                dv_w = d_v.clone()
                dv_w.fill_diagonal_(1e9)
                nn_idx = torch.topk(dv_w, k=k_mix, dim=-1, largest=False).indices
                obs_xt_frac = float((t_sub[nn_idx] != t_sub.unsqueeze(1)).float().mean().item())
                sum_sq = sum(c * c for c in t_cnts)
                exp_xt_frac = float((n_u * n_u - sum_sq) / max(1, n_u * (n_u - 1)))
                if exp_xt_frac > 0.05:
                    mix_rates.append(obs_xt_frac / exp_xt_frac)

            # Intra-region polarity structure
            ar_u_s = ar_sub[ti_s, tj_s]
            rho_u_s = rho_sub[ti_s, tj_s]
            sim_m = ar_u_s >= 0.30
            if int(sim_m.sum().item()) < 10 and ar_u_s.numel() >= 40:
                sim_m = ar_u_s >= torch.quantile(ar_u_s, 0.95)
            if int(sim_m.sum().item()) >= 10:
                opp = sim_m & (rho_u_s < 0)
                same = sim_m & (rho_u_s > 0)
                xt_s = t_sub[ti_s] != t_sub[tj_s]
                opp_frac = float(opp.sum().item()) / float(sim_m.sum().item())
                opp_xt_frac = float((opp & xt_s).sum().item()) / float(max(1, int((sim_m & xt_s).sum().item()))) if bool((sim_m & xt_s).any().item()) else None
                dv_u_s = d_v[ti_s, tj_s]
                v_ratio = (float(dv_u_s[opp].mean().item()) / max(1e-8, float(dv_u_s[same].mean().item()))) if (bool(opp.any().item()) and bool(same.any().item())) else None
                pol_auc = fast_auroc(cos_p[mu][:, mu][ti_s, tj_s], same, opp)
                pol_rows.append({
                    "opp_sign_frac": opp_frac,
                    "opp_sign_xtask_frac": opp_xt_frac,
                    "v_opp_over_same_dist_ratio": v_ratio,
                    "within_region_polarity_auroc": pol_auc,
                })

            # Natural modularity & eigengap sub-groups (|M_{l,u}| >= 30)
            if n_u >= 30:
                nat = natural_community_analysis(ar_sub, k_nn=10)
                lbl_mod = nat["labels_mod"]
                k_m = int(nat["k_mod"])
                sep_v = subcluster_separability(d_v, lbl_mod, k_sub=k_m) if k_m >= 2 else {"knn1_loo_acc": 1.0, "silhouette": 0.0}
                sep_p = subcluster_separability(d_p_sub, lbl_mod, k_sub=k_m) if k_m >= 2 else {"knn1_loo_acc": 1.0, "silhouette": 0.0}
                sep_vp = subcluster_separability(d_vp, lbl_mod, k_sub=k_m) if k_m >= 2 else {"knn1_loo_acc": 1.0, "silhouette": 0.0}
                sep_f = subcluster_separability(df_sub, lbl_mod, k_sub=k_m) if k_m >= 2 else {"knn1_loo_acc": 1.0, "silhouette": 0.0}
                nat_comm_rows.append({
                    "layer": f"B{l+5}", "u": int(u), "n_u": n_u,
                    "native_G_PR": gram_eigs_stats(ls["G"][mu][:, mu])["PR"],
                    "native_rho_PR": gram_eigs_stats(rho_sub)["PR"],
                    "k_eigengap": nat["k_eigengap"],
                    "max_eigengap": nat["max_eigengap"],
                    "k_mod": nat["k_mod"],
                    "k_mod_ge3": nat["k_mod_ge3"],
                    "Q_mod": nat["Q_mod"],
                    "v_acc": sep_v["knn1_loo_acc"], "v_sil": sep_v["silhouette"],
                    "p_acc": sep_p["knn1_loo_acc"], "p_sil": sep_p["silhouette"],
                    "vp_acc": sep_vp["knn1_loo_acc"], "vp_sil": sep_vp["silhouette"],
                    "oracle_df_acc": sep_f["knn1_loo_acc"],
                })

    # Aggregate 1A & 1C for B5-B11 and B12
    def _agg_1a(indices: Sequence[int]) -> dict:
        out: Dict[str, object] = {"methods_xt": {}, "methods_xt_diffslot": {}, "task_pair_breakdown": {}}
        for sec in ("methods_xt", "methods_xt_diffslot"):
            for mname in method_names:
                dlist = [per_layer_1a[i][sec][mname] for i in indices]
                agg_m = {}
                for k, v in dlist[0].items():
                    if isinstance(v, dict):
                        agg_m[k] = {
                            sk: (sum(x[k][sk] for x in dlist if x[k][sk] is not None) / max(1, sum(1 for x in dlist if x[k][sk] is not None)))
                            if any(x[k][sk] is not None for x in dlist) else None
                            for sk in v.keys()
                        }
                    else:
                        agg_m[k] = float(sum(x[k] for x in dlist) / len(dlist))
                out[sec][mname] = agg_m
        for pair_name in ("DTD-Cars", "DTD-MNIST", "Cars-MNIST"):
            p_res = {}
            for mname in ("z_geom", "p_inv", "zp_eq", "reg_comem_cos", "B_raw_inv"):
                dlist = [per_layer_1a[i]["task_pair_breakdown"][pair_name][mname] for i in indices]
                p_res[mname] = {
                    k: (float(sum(x[k] for x in dlist if x[k] is not None) / max(1, sum(1 for x in dlist if x[k] is not None))))
                    if any(x[k] is not None for x in dlist) else None
                    for k in dlist[0].keys()
                }
            elist = [per_layer_1a[i]["task_pair_breakdown"][pair_name]["weighted_comem_enrichment"] for i in indices]
            p_res["weighted_comem_enrichment"] = {k: float(sum(x[k] for x in elist) / len(elist)) for k in elist[0].keys()}
            out["task_pair_breakdown"][pair_name] = p_res
        return out

    def _agg_dict_list(dlist: List[dict]) -> dict:
        if not dlist:
            return {}
        res = {}
        for k in dlist[0].keys():
            if isinstance(dlist[0][k], str):
                continue
            vals = [d[k] for d in dlist if d[k] is not None]
            res[k] = float(sum(vals) / len(vals)) if vals else None
        return res

    # Aggregate 1B within-region curves & community summary
    within_curves_agg: Dict[str, dict] = {}
    if within_reg_curves:
        for mname in ("v_local", "z_geom", "p_inv", "v_plus_p"):
            agg_k = {}
            for stat_k in ("spearman", "recall@3", "ndcg@3", "recall@5", "ndcg@5", "recall@10", "ndcg@10", "recall@20", "ndcg@20"):
                vals = [r["curves"][mname][stat_k] for r in within_reg_curves if stat_k in r["curves"][mname]]
                if vals:
                    agg_k[stat_k] = float(sum(vals) / len(vals))
            within_curves_agg[mname] = agg_k

    # Paired bootstrap CIs for single methods + (z+p) vs p/z inside this model (store raw query tensors transiently)
    boot_single = {"B5_B11": {}, "B12": {}}
    boot_synergy = {"B5_B11": {}, "B12": {}}
    for split_lbl, q_store in (("B5_B11", q_vecs_b5_11), ("B12", q_vecs_b12)):
        for mname in ("z_geom", "p_inv", "zp_eq", "reg_comem_cos", "B_raw_inv"):
            boot_single[split_lbl][mname] = {
                mk: bootstrap_ci_1d(torch.cat(q_store[mname][mk]), B=1000, seed=2026)
                for mk in ("recall@10", "ndcg@10", "query_spearman")
            }
        for mk in ("recall@10", "ndcg@10", "query_spearman"):
            zp_v = torch.cat(q_store["zp_eq"][mk])
            p_v = torch.cat(q_store["p_inv"][mk])
            z_v = torch.cat(q_store["z_geom"][mk])
            boot_synergy[split_lbl][f"zp_minus_p_{mk}"] = bootstrap_ci_1d(zp_v - p_v, B=1000, seed=2026)
            boot_synergy[split_lbl][f"zp_minus_z_{mk}"] = bootstrap_ci_1d(zp_v - z_v, B=1000, seed=2026)

    # Layer-level bootstrap CIs across B5..B11 (l=0..6) for z_geom, p_inv, zp_eq
    layer_boot_b5_11 = {}
    for mname in ("z_geom", "p_inv", "zp_eq", "reg_comem_cos"):
        r10_l = torch.tensor([per_layer_1a[l]["methods_xt"][mname]["recall@10"] for l in range(7)])
        n10_l = torch.tensor([per_layer_1a[l]["methods_xt"][mname]["ndcg@10"] for l in range(7)])
        sp_l = torch.tensor([per_layer_1a[l]["methods_xt"][mname]["global_spearman"] for l in range(7)])
        layer_boot_b5_11[mname] = {
            "recall@10": bootstrap_ci_1d(r10_l, B=1000, seed=2026),
            "ndcg@10": bootstrap_ci_1d(n10_l, B=1000, seed=2026),
            "global_spearman": bootstrap_ci_1d(sp_l, B=1000, seed=2026),
            "per_layer_recall10": [per_layer_1a[l]["methods_xt"][mname]["recall@10"] for l in range(8)],
        }

    return {
        "is_geometric_model": geom in ("lorentz", "euclidean"),
        "geometry": geom,
        "pillar_1A_cross_task_retrieval": {
            "B5_B11": _agg_1a(range(7)),
            "B12": _agg_1a([7]),
            "neuron_bootstrap_ci": boot_single,
            "layer_bootstrap_b5_11": layer_boot_b5_11,
        },
        "pillar_1B_local_tangent_and_multimem": {
            "multi_membership_profile": multimem_summary,
            "region_task_layer_composition": {
                "K_active": len(act_u_list),
                "at_5pct_threshold": {"n_3task": n_3task_05, "n_2task": n_2task_05, "n_1task": n_1task_05, "pair_2task": pair_shared_05},
                "at_15pct_threshold": {"n_3task": n_3task_15, "n_2task": n_2task_15, "n_1task": n_1task_15, "pair_2task": pair_shared_15},
                "mean_layer_span_ge2pct": float(sum(layer_spans) / max(1, len(layer_spans))),
            },
            "local_tangent_rank_summary": {
                "n_regions_ge20_global": len(region_local_pr_full),
                "full_a_global_u_local_PR_mean": float(sum(region_local_pr_full) / max(1, len(region_local_pr_full))),
                "full_a_global_u_local_PR_median": float(torch.median(torch.tensor(region_local_pr_full)).item()) if region_local_pr_full else 0.0,
                "full_a_global_u_local_expH_mean": float(sum(region_local_exph_full) / max(1, len(region_local_exph_full))),
                "full_a_global_u_local_r95_mean": float(sum(region_local_r95_full) / max(1, len(region_local_r95_full))),
                "global_origin_log_o_PR_mean_in_region": float(sum(region_global_origin_pr) / max(1, len(region_global_origin_pr))),
                "argmax_comparison_u_local_PR_mean": float(sum(region_local_pr_argmax) / max(1, len(region_local_pr_argmax))),
                "per_lu_full_a_local_PR_mean": float(sum(per_lu_local_pr) / max(1, len(per_lu_local_pr))),
            },
            "within_region_fidelity_curves": {
                "n_lu_regions_ge20": len(within_reg_curves),
                "summary": within_curves_agg,
            },
            "natural_subgroups_no_forced_k": {
                "n_lu_regions_ge30": len(nat_comm_rows),
                "summary": _agg_dict_list(nat_comm_rows),
                "top5_largest_regions": sorted(nat_comm_rows, key=lambda r: r["n_u"], reverse=True)[:5],
            },
            "intra_region_cross_task_mixing": {
                "n_multitask_lu_regions": len(mix_rates),
                "mean_mixing_ratio_vs_random": float(sum(mix_rates) / max(1, len(mix_rates))),
            },
            "intra_region_polarity_structure": {
                "n_regions_with_sim_pairs": len(pol_rows),
                "summary": _agg_dict_list(pol_rows),
            },
        },
        "pillar_1C_identity_vs_state_independence": {
            "global_B5_B11_partial_spearman": _agg_dict_list(per_layer_1c[:7]),
            "global_B12_partial_spearman": per_layer_1c[7],
            "within_region_partial_spearman": {
                "n_lu_regions_ge20": len(within_reg_partial_z),
                "mean_partial_v_local_given_p": float(sum(within_reg_partial_z) / max(1, len(within_reg_partial_z))),
                "mean_partial_p_given_v_local": float(sum(within_reg_partial_p) / max(1, len(within_reg_partial_p))),
            },
            "synergy_bootstrap_zp_vs_single": boot_synergy,
        },
    }, {"q_vecs_b5_11": q_vecs_b5_11, "q_vecs_b12": q_vecs_b12}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[
            "/root/autodl-tmp/mhron_v50/results/lor_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results_diag_unshackled/lor_16d_unshackled_64x32_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/euc_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/nogeom_cc_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/rand_part_checkpoint.pt",
        ],
    )
    parser.add_argument("--out", type=str, default="/root/autodl-tmp/mhron_v50/results/v50_sealoff_p1_org.json")
    args = parser.parse_args()

    t0 = time.time()
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_phase0_bundle(device=device)

    L = len(TARGET_BLOCKS)
    val_idx = bundle["val_all_idx"]
    h_val = [bundle["H0_mid"][l][val_idx].float().to(device) for l in range(L - 1)] + [bundle["H0_last"][val_idx].float().to(device)]
    print("Building exact rank-2 native functional Gram matrices on 9,600 sampled neurons...", flush=True)
    layer_samples = build_native_layer_samples(bundle, h_val)

    models_out = {}
    q_stores = {}
    for cp in args.ckpts:
        tm = time.time()
        model = load_ckpt_and_route(cp, bundle, device)
        tag = model["tag"]
        print(f"Evaluating Pillar 1 on [{tag}]...", flush=True)
        res, qs = evaluate_model_p1(model, bundle, layer_samples, device)
        models_out[tag] = res
        q_stores[tag] = qs
        p1a = res["pillar_1A_cross_task_retrieval"]["B5_B11"]["methods_xt"]
        p1b = res["pillar_1B_local_tangent_and_multimem"]["local_tangent_rank_summary"]
        print(
            f"  Done [{tag}] in {time.time()-tm:.1f}s | z R@10={p1a['z_geom']['recall@10']:.4f} "
            f"p R@10={p1a['p_inv']['recall@10']:.4f} z+p R@10={p1a['zp_eq']['recall@10']:.4f} "
            f"| local_PR={p1b['full_a_global_u_local_PR_mean']:.2f} (argmax={p1b['argmax_comparison_u_local_PR_mean']:.2f})",
            flush=True,
        )

    # Cross-model paired bootstrap differences (shared query neurons per layer)
    model_pairs = [
        ("lor_16d", "euc_16d"),
        ("lor_16d", "rand_part"),
        ("lor_16d", "nogeom_cc"),
        ("lor_16d_unshackled_64x32", "euc_16d"),
        ("lor_16d_unshackled_64x32", "rand_part"),
    ]
    pairwise_boot = {"B5_B11": {}, "B12": {}}
    for m_a, m_b in model_pairs:
        if m_a not in q_stores or m_b not in q_stores:
            continue
        pname = f"{m_a}__vs__{m_b}"
        for split_lbl, skey in (("B5_B11", "q_vecs_b5_11"), ("B12", "q_vecs_b12")):
            pair_d = {}
            for rep in ("z_geom", "p_inv", "zp_eq", "reg_comem_cos"):
                for mk in ("recall@10", "ndcg@10", "query_spearman"):
                    va = torch.cat(q_stores[m_a][skey][rep][mk])
                    vb = torch.cat(q_stores[m_b][skey][rep][mk])
                    pair_d[f"{rep}_{mk}"] = bootstrap_ci_1d(va - vb, B=1000, seed=2026)
            pairwise_boot[split_lbl][pname] = pair_d

    out_payload = {
        "models": models_out,
        "cross_model_paired_bootstrap": pairwise_boot,
        "elapsed_sec": time.time() - t0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"SAVED PILLAR 1 -> {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
