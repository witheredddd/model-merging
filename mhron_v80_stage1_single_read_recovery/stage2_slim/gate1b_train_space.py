"""Gate 1B: Train & validate deterministic Lorentz-64D vs Euclidean-64D + full-rank 32-slot D_func on bidirectional A<->B views."""
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_slim import ARTIFACTS_DIR, REPORTS_DIR
from stage2_slim.models import CapabilitySpaceModel
from stage2_v80.data_splits import BLOCKS, DEVICE, TASKS, WIDTH, atomic_json, atomic_save
from stage2_v80.stage1_freeze import load_frozen_block_theta


def activate_phys(q: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    pre = F.linear(q, theta[:, :768], theta[:, 768])
    return pre * (pre > theta[:, 769])


@torch.no_grad()
def fit_anchor_basis(probes: dict) -> dict:
    """Fit frozen input standardization + top-31 PCA anchor directions on View A across B5, B6, B7."""
    tok_sub = probes["tok_sub_indices"]
    h_all = torch.cat([probes["splits"]["train_fp_a"]["h"][b][:, tok_sub, :].reshape(-1, 768) for b in BLOCKS], dim=0).float()
    mu = h_all.mean(dim=0)
    sd = h_all.std(dim=0).clamp_min(1e-5)
    h_norm = (h_all - mu) / sd
    h_norm_c = h_norm - h_norm.mean(dim=0, keepdim=True)
    cov = (h_norm_c.T @ h_norm_c) / float(len(h_norm_c))
    _, eigvecs = torch.linalg.eigh(cov.to(DEVICE))
    p_pca = eigvecs[:, -31:].flip(dims=[1]).cpu()
    return {"mu_h": mu, "sd_h": sd, "p_pca": p_pca}


@torch.no_grad()
def compute_phi(h: torch.Tensor, anchor_cfg: dict) -> torch.Tensor:
    """Phi(h) = [1.0, SiLU(P_pca^T * ((h - mu_h)/sd_h))] in R^{N x 32}."""
    mu = anchor_cfg["mu_h"].to(h.device)
    sd = anchor_cfg["sd_h"].to(h.device)
    p = anchor_cfg["p_pca"].to(h.device)
    h_tilde = (h - mu) / sd
    proj = F.silu(h_tilde @ p)
    ones = torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype)
    return torch.cat((ones, proj), dim=1)


@torch.no_grad()
def precompute_group_operators_and_targets(groups_lib: dict, probes: dict, anchor_cfg: dict) -> dict:
    """
    Precompute sample-order-invariant functional operators (S_hat, log_e) on View A and View B,
    exact unsigned similarity matrices U^(A), U^(B), and validation U^(val_b_fp).
    """
    cache_path = ARTIFACTS_DIR / "precomp_1b.pt"
    if cache_path.exists():
        print("[Gate 1B] Loading cached precomp_1b.pt...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    groups = groups_lib["groups"]
    m_tot = len(groups)
    tok_sub = probes["tok_sub_indices"]

    thetas: Dict[Tuple[int, int], torch.Tensor] = {}
    biases: Dict[Tuple[int, int], torch.Tensor] = {}
    mod_to_gids: Dict[Tuple[int, int], List[int]] = {(b, t): [] for b in BLOCKS for t in range(3)}
    for b in BLOCKS:
        th_b, ob_b, _, _ = load_frozen_block_theta(b, device=DEVICE)
        for t in range(3):
            sl = slice(t * WIDTH, (t + 1) * WIDTH)
            thetas[(b, t)] = th_b[sl]
            biases[(b, t)] = ob_b[t]
    for g in groups:
        mod_to_gids[(g["block"], g["task_idx"])].append(g["gid"])

    def compute_view_ops(sname: str) -> Tuple[torch.Tensor, torch.Tensor]:
        s_raw = torch.zeros((m_tot, 32, 768), dtype=torch.float32)
        rms_e = torch.zeros(m_tot, dtype=torch.float32)
        for b in BLOCKS:
            q_b = probes["splits"][sname]["h"][b][:, tok_sub, :].reshape(-1, 768).to(DEVICE)
            n_tok = float(len(q_b))
            phi = compute_phi(q_b, anchor_cfg)
            phi_mean = phi.mean(dim=0)
            for t in range(3):
                th = thetas[(b, t)]
                ob = biases[(b, t)]
                w_mat = th[:, 770:]
                a_all = activate_phys(q_b, th)
                for gid in mod_to_gids[(b, t)]:
                    g = groups[gid]
                    if g["is_bias"]:
                        s_g = phi_mean[:, None] * ob[None, :]
                        rms = float(ob.norm())
                    else:
                        loc = g["local_ids"].to(DEVICE)
                        a_g = a_all[:, loc]
                        w_g = w_mat[loc]
                        s_g = (phi.T @ a_g) @ w_g / n_tok
                        gram_a = a_g.T @ a_g
                        gram_w = w_g @ w_g.T
                        sq_sum = (gram_a * gram_w).sum().clamp_min(0.0)
                        rms = float((sq_sum / n_tok).sqrt())
                    s_raw[gid] = s_g.cpu()
                    rms_e[gid] = rms
        return s_raw, rms_e

    print("[Gate 1B] Computing View A, View B, and val_b_fp group operators...", flush=True)
    s_raw_A, rms_A = compute_view_ops("train_fp_a")
    s_raw_B, rms_B = compute_view_ops("train_fp_b")
    s_raw_V, rms_V = compute_view_ops("val_b_fp")

    eps0_rms = float(1e-3 * rms_A.median().clamp_min(1e-6))
    s_frob_med = float(s_raw_A.flatten(1).norm(dim=1).median().clamp_min(1e-6))
    eps0_s = 1e-3 * s_frob_med

    def norm_op(s_raw: torch.Tensor, rms: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        nrm = s_raw.flatten(1).norm(dim=1)[:, None, None] + eps0_s
        return s_raw / nrm, (rms + 1e-8).log()

    s_hat_A, log_e_A = norm_op(s_raw_A, rms_A)
    s_hat_B, log_e_B = norm_op(s_raw_B, rms_B)
    s_hat_V, log_e_V = norm_op(s_raw_V, rms_V)

    def compute_exact_similarity_matrix(sname: str) -> torch.Tensor:
        n_tok_tot = len(probes["splits"][sname]["h"][5]) * len(tok_sub)
        q_by_b = {b: probes["splits"][sname]["h"][b][:, tok_sub, :].reshape(-1, 768) for b in BLOCKS}
        gram = torch.zeros((m_tot, m_tot), device=DEVICE, dtype=torch.float32)
        chunk = 128
        for p0 in range(0, n_tok_tot, chunk):
            p1 = min(n_tok_tot, p0 + chunk)
            tc = p1 - p0
            y_chunk = torch.empty((m_tot, tc * 768), device=DEVICE, dtype=torch.float32)
            for b in BLOCKS:
                qc = q_by_b[b][p0:p1].to(DEVICE)
                for t in range(3):
                    th = thetas[(b, t)]
                    ob = biases[(b, t)]
                    a_c = activate_phys(qc, th)
                    w_mat = th[:, 770:]
                    for gid in mod_to_gids[(b, t)]:
                        g = groups[gid]
                        if g["is_bias"]:
                            y_g = ob[None, :].expand(tc, -1)
                        else:
                            loc = g["local_ids"].to(DEVICE)
                            y_g = a_c[:, loc] @ w_mat[loc]
                        y_chunk[gid] = y_g.reshape(-1)
            gram.addmm_(y_chunk, y_chunk.T)
        norms = gram.diagonal().clamp_min(0.0).sqrt()
        denom = (norms[:, None] * norms[None, :]) + (eps0_rms ** 2 * float(n_tok_tot))
        u_mat = (gram.abs() / denom).clamp(0.0, 1.0)
        u_mat.fill_diagonal_(1.0)
        return u_mat.cpu()

    print("[Gate 1B] Computing exact cross-module unsigned similarity matrices U^(A), U^(B), U^(val)...", flush=True)
    u_A = compute_exact_similarity_matrix("train_fp_a")
    u_B = compute_exact_similarity_matrix("train_fp_b")
    u_V = compute_exact_similarity_matrix("val_b_fp")

    out = {
        "m_tot": m_tot,
        "mod_to_gids": mod_to_gids,
        "s_hat_A": s_hat_A,
        "log_e_A": log_e_A,
        "rms_A": rms_A,
        "s_hat_B": s_hat_B,
        "log_e_B": log_e_B,
        "rms_B": rms_B,
        "s_hat_V": s_hat_V,
        "log_e_V": log_e_V,
        "rms_V": rms_V,
        "u_A": u_A,
        "u_B": u_B,
        "u_V": u_V,
        "eps0_rms": eps0_rms,
        "eps0_s": eps0_s,
        "thetas": {k: v.cpu() for k, v in thetas.items()},
        "biases": {k: v.cpu() for k, v in biases.items()},
    }
    atomic_save(out, cache_path)
    print(f"[Gate 1B] Precomputed & cached in {time.time() - t0:.1f}s", flush=True)
    return out


@torch.no_grad()
def build_relational_slates(u_mat: torch.Tensor, seed: int = 2026) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build balanced 64-candidate slate per anchor group (16 top positives + 16 medium ranks 17..96 + 32 negatives)
    and normalized row-wise target distribution p_rel, preventing uniform-background collapse.
    """
    m = u_mat.shape[0]
    u_work = u_mat.clone()
    u_work.fill_diagonal_(-1.0)
    cand_idx = torch.empty((m, 64), dtype=torch.long)
    p_rel = torch.empty((m, 64), dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    med_offsets = 16 + torch.linspace(0, 79, 16).long()

    for row in range(m):
        u_r = u_work[row]
        order = torch.argsort(u_r, descending=True)
        pos16 = order[:16]
        med16 = order[med_offsets]
        neg_pool = torch.where((u_r >= 0.0) & (u_r < 0.002))[0]
        if len(neg_pool) >= 32:
            pick = torch.randperm(len(neg_pool), generator=gen)[:32]
            neg32 = neg_pool[pick]
        else:
            fallback = order[m // 2 : -1]
            pick = torch.randperm(len(fallback), generator=gen)[:32]
            neg32 = fallback[pick]
        c_row = torch.cat((pos16, med16, neg32), dim=0)
        cand_idx[row] = c_row
        u_sl = u_r[c_row].clamp_min(0.0)
        u_sl_norm = u_sl / u_sl[0].clamp_min(1e-4)
        p_rel[row] = F.softmax(u_sl_norm / 0.12, dim=0)

    return cand_idx, p_rel


@torch.no_grad()
def verify_model_invariances(
    model: CapabilitySpaceModel,
    groups_lib: dict,
    precomp: dict,
    probes: dict,
    anchor_cfg: dict,
) -> dict:
    """Verify exact sign invariance & T_c positive-scale invariance."""
    model.eval()
    groups = groups_lib["groups"]
    sA = precomp["s_hat_A"][:64].to(DEVICE)
    eA = precomp["log_e_A"][:64].to(DEVICE)
    z_pos, sp_pos, _ = model.encode_latent(sA, eA)
    z_neg, sp_neg, _ = model.encode_latent(-sA, eA)

    sign_z_drift = float(model.dist_sq(z_pos, z_neg).clamp_min(0.0).sqrt().max())
    sign_pol_err = float((sp_pos + sp_neg).abs().max())

    q_probe = probes["splits"]["val_b_fp"]["h"][5][:8, :32, :].reshape(-1, 768).to(DEVICE)
    c_pos = model.eval_decoded(model.decode_slots(z_pos, sp_pos), q_probe)
    c_neg = model.eval_decoded(model.decode_slots(z_neg, sp_neg), q_probe)
    sign_func_err = float((c_pos + c_neg).norm() / c_pos.norm().clamp_min(1e-12))

    tok_sub = probes["tok_sub_indices"]
    qA = probes["splits"]["train_fp_a"]["h"][5][:, tok_sub, :].reshape(-1, 768).to(DEVICE)
    phi = compute_phi(qA, anchor_cfg)
    th_orig = precomp["thetas"][(5, 0)].to(DEVICE)
    nonbias = [g for g in groups if not g["is_bias"] and g["block"] == 5 and g["task_idx"] == 0][:16]
    max_tc_op_err, max_tc_z_drift = 0.0, 0.0
    for c_scale in (0.2, 5.0):
        th_scaled = th_orig.clone()
        th_scaled[:, :770] *= c_scale
        th_scaled[:, 770:] /= c_scale
        a_orig = activate_phys(qA, th_orig)
        a_scal = activate_phys(qA, th_scaled)
        s_o_list, s_s_list, e_list = [], [], []
        for g in nonbias:
            loc = g["local_ids"].to(DEVICE)
            s_o = (phi.T @ a_orig[:, loc]) @ th_orig[loc, 770:] / float(len(qA))
            s_s = (phi.T @ a_scal[:, loc]) @ th_scaled[loc, 770:] / float(len(qA))
            s_o_n = s_o / (s_o.norm() + precomp["eps0_s"])
            s_s_n = s_s / (s_s.norm() + precomp["eps0_s"])
            max_tc_op_err = max(max_tc_op_err, float((s_o_n - s_s_n).norm()))
            s_o_list.append(s_o_n)
            s_s_list.append(s_s_n)
            e_list.append(precomp["log_e_A"][g["gid"]])
        e_t = torch.stack(e_list).to(DEVICE)
        z_o, _, _ = model.encode_latent(torch.stack(s_o_list), e_t)
        z_s, _, _ = model.encode_latent(torch.stack(s_s_list), e_t)
        max_tc_z_drift = max(max_tc_z_drift, float(model.dist_sq(z_o, z_s).clamp_min(0.0).sqrt().max()))

    return {
        "max_sign_flip_z_drift": sign_z_drift,
        "max_sign_flip_pol_err": sign_pol_err,
        "rel_sign_flip_func_err": sign_func_err,
        "max_Tc_operator_diff": max_tc_op_err,
        "max_Tc_z_drift": max_tc_z_drift,
    }


@torch.no_grad()
def evaluate_space_on_val(
    model: CapabilitySpaceModel,
    groups_lib: dict,
    precomp: dict,
    probes: dict,
    slate_V: Tuple[torch.Tensor, torch.Tensor],
) -> dict:
    """Fast vectorized held-out val_b_fp evaluation (exact hard JumpReLU)."""
    model.eval()
    groups = groups_lib["groups"]
    m_tot = precomp["m_tot"]
    s_A = precomp["s_hat_A"].to(DEVICE)
    e_A = precomp["log_e_A"].to(DEVICE)
    s_B = precomp["s_hat_B"].to(DEVICE)
    e_B = precomp["log_e_B"].to(DEVICE)

    z_A, sp_A, t_A = model.encode_latent(s_A, e_A)
    z_B, _, _ = model.encode_latent(s_B, e_B)

    drift_d = model.dist_sq(z_A, z_B).clamp_min(0.0).sqrt()
    d_mat = model.dist_sq_matrix(z_A, z_A).clamp_min(0.0)
    mask_off = ~torch.eye(m_tot, device=DEVICE, dtype=torch.bool)
    off_d = d_mat[mask_off].sqrt()
    collapse_rate = float((off_d < 1e-2).float().mean())

    # Nearest-neighbor Recall@16 & Spearman rho on held-out U^(val)
    u_V = precomp["u_V"].to(DEVICE)
    true_top16 = u_V.masked_fill(~mask_off, -1.0).topk(16, dim=1).indices
    pred_top16 = (-d_mat).masked_fill(~mask_off, -torch.inf).topk(16, dim=1).indices
    matches = (pred_top16[:, :, None] == true_top16[:, None, :]).any(dim=2).float().sum(dim=1) / 16.0
    recall_at_16 = float(matches.mean())

    gen_eval = torch.Generator(device="cpu").manual_seed(777)
    r_idx = torch.randint(0, m_tot, (60000,), generator=gen_eval).to(DEVICE)
    c_idx = torch.randint(0, m_tot, (60000,), generator=gen_eval).to(DEVICE)
    keep = r_idx != c_idx
    r_idx, c_idx = r_idx[keep], c_idx[keep]
    sp_rho, _ = stats.spearmanr(u_V[r_idx, c_idx].cpu().numpy(), (-d_mat[r_idx, c_idx]).cpu().numpy())

    # Held-out slate KL
    cand_V, p_rel_V = slate_V[0].to(DEVICE), slate_V[1].to(DEVICE)
    d_sq_sl = d_mat[torch.arange(m_tot, device=DEVICE)[:, None], cand_V]
    log_q_sl = F.log_softmax(-d_sq_sl / 1.0, dim=1)
    val_rel_kl = float((p_rel_V * (p_rel_V.clamp_min(1e-12).log() - log_q_sl)).sum(dim=1).mean())

    # Vectorized val_b_fp functional reconstruction evaluation
    tok_sub = probes["tok_sub_indices"]
    eps0_sq = precomp["eps0_rms"] ** 2
    module_metrics: Dict[str, dict] = {}
    all_grp_e: List[float] = []
    all_blk_fvu: List[float] = []
    sq_num_all, sq_den_all = 0.0, 0.0

    for b in BLOCKS:
        qV = probes["splits"]["val_b_fp"]["h"][b][:, tok_sub, :].reshape(-1, 768).to(DEVICE)
        n_tok = float(len(qV))
        module_metrics[str(b)] = {}
        for t in range(3):
            task = TASKS[t]
            th = precomp["thetas"][(b, t)].to(DEVICE)
            ob = precomp["biases"][(b, t)].to(DEVICE)
            w_mat = th[:, 770:]
            aV = activate_phys(qV, th)
            gids = precomp["mod_to_gids"][(b, t)]
            g_t = torch.tensor(gids, device=DEVICE, dtype=torch.long)

            pred_sum = torch.zeros((len(qV), 768), device=DEVICE, dtype=torch.float32)
            true_sum = torch.zeros((len(qV), 768), device=DEVICE, dtype=torch.float32)
            err_sq_vec = torch.zeros(len(gids), device=DEVICE, dtype=torch.float64)
            tgt_sq_vec = torch.zeros(len(gids), device=DEVICE, dtype=torch.float64)

            for g0 in range(0, len(gids), 64):
                g1 = min(len(gids), g0 + 64)
                chunk_g = g_t[g0:g1]
                slots_c = model.decode_slots(z_A[chunk_g], sp_A[chunk_g])
                for p0 in range(0, len(qV), 2048):
                    p1 = min(len(qV), p0 + 2048)
                    qc = qV[p0:p1]
                    ac = aV[p0:p1]
                    y_pred_c = model.eval_decoded(slots_c, qc)  # [k_g, tc, 768]
                    y_true_c = torch.empty_like(y_pred_c)
                    for pos, gid in enumerate(chunk_g.tolist()):
                        g = groups[gid]
                        if g["is_bias"]:
                            y_true_c[pos] = ob[None, :].expand(p1 - p0, -1)
                        else:
                            loc = g["local_ids"].to(DEVICE)
                            y_true_c[pos] = ac[:, loc] @ w_mat[loc]
                    pred_sum[p0:p1] += y_pred_c.sum(dim=0)
                    true_sum[p0:p1] += y_true_c.sum(dim=0)
                    err_sq_vec[g0:g1] += (y_pred_c - y_true_c).square().sum(dim=(1, 2), dtype=torch.float64)
                    tgt_sq_vec[g0:g1] += y_true_c.square().sum(dim=(1, 2), dtype=torch.float64)

            sq_num_all += float(err_sq_vec.sum())
            sq_den_all += float(tgt_sq_vec.sum())
            e_vec = (err_sq_vec / (tgt_sq_vec + eps0_sq * n_tok).clamp_min(1e-12)).cpu().tolist()
            all_grp_e.extend(e_vec)
            blk_fvu = float((pred_sum - true_sum).square().sum(dtype=torch.float64) / true_sum.square().sum(dtype=torch.float64).clamp_min(1e-12))
            all_blk_fvu.append(blk_fvu)
            module_metrics[str(b)][task] = {
                "n_groups": len(gids),
                "group_e_median": round(float(np.median(e_vec)), 6),
                "group_e_mean": round(float(np.mean(e_vec)), 6),
                "block_sum_fvu": round(blk_fvu, 6),
            }

    radii = t_A.norm(dim=1)
    sel_score = float(np.mean(all_blk_fvu)) + 0.25 * float(sq_num_all / max(sq_den_all, 1e-12)) + 0.05 * val_rel_kl
    return {
        "selection_score": sel_score,
        "val_block_sum_fvu_mean": float(np.mean(all_blk_fvu)),
        "val_block_sum_fvu_max": float(np.max(all_blk_fvu)),
        "val_energy_weighted_group_e": float(sq_num_all / max(sq_den_all, 1e-12)),
        "val_group_e_median": float(np.median(all_grp_e)),
        "val_group_e_p90": float(np.percentile(all_grp_e, 90)),
        "val_group_e_mean": float(np.mean(all_grp_e)),
        "val_rel_kl": val_rel_kl,
        "val_recall_at_16": recall_at_16,
        "val_spearman_rho": float(sp_rho),
        "cross_view_drift_median": float(drift_d.median()),
        "cross_view_drift_p90": float(torch.quantile(drift_d, 0.9)),
        "random_pair_dist_median": float(off_d.median()),
        "drift_to_random_ratio": float(drift_d.median() / off_d.median().clamp_min(1e-6)),
        "collapse_rate": collapse_rate,
        "radius_p10": float(torch.quantile(radii, 0.1)),
        "radius_median": float(radii.median()),
        "radius_p90": float(torch.quantile(radii, 0.9)),
        "modules": module_metrics,
    }


def train_one_geometry(
    geometry: str,
    groups_lib: dict,
    precomp: dict,
    probes: dict,
    anchor_cfg: dict,
    slates: dict,
    epochs: int = 300,
) -> dict:
    """Two-phase soft-to-hard bidirectional A<->B training for Lorentz-64D or Euclidean-64D."""
    print(f"\n[Gate 1B] Training {geometry.upper()}-64D + Full-Rank 32-Slot D_func ({epochs} epochs)...", flush=True)
    torch.manual_seed(2026)
    model = CapabilitySpaceModel(geometry=geometry).to(DEVICE)

    s_A = precomp["s_hat_A"].to(DEVICE)
    e_A = precomp["log_e_A"].to(DEVICE)
    s_B = precomp["s_hat_B"].to(DEVICE)
    e_B = precomp["log_e_B"].to(DEVICE)
    model.set_energy_stats(e_A.mean(), e_A.std())

    inv_init = verify_model_invariances(model, groups_lib, precomp, probes, anchor_cfg)
    print(f"  Init invariances ({geometry}):", json.dumps(inv_init), flush=True)

    groups = groups_lib["groups"]
    cand_A, p_rel_A = slates["A"][0].to(DEVICE), slates["A"][1].to(DEVICE)
    cand_B, p_rel_B = slates["B"][0].to(DEVICE), slates["B"][1].to(DEVICE)

    tok_sub = probes["tok_sub_indices"]
    q_A = {b: probes["splits"]["train_fp_a"]["h"][b][:, tok_sub, :].reshape(-1, 768).to(DEVICE) for b in BLOCKS}
    q_B = {b: probes["splits"]["train_fp_b"]["h"][b][:, tok_sub, :].reshape(-1, 768).to(DEVICE) for b in BLOCKS}

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    total_steps = epochs * 9
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=3e-5)

    mod_keys = [(b, t) for b in BLOCKS for t in range(3)]
    eps0_rms = precomp["eps0_rms"]
    n_tok_view = len(q_A[5])
    rng = torch.Generator(device=DEVICE).manual_seed(2026)

    best_score = float("inf")
    best_state = None
    best_eval = None
    best_epoch = -1
    step_idx = 0
    t_start = time.time()
    warmup_epochs = 80

    for epoch in range(1, epochs + 1):
        model.train()
        perm_mods = [mod_keys[i] for i in torch.randperm(len(mod_keys)).tolist()]
        soft_gate = epoch <= warmup_epochs
        if soft_gate:
            bw = 0.50 * ((0.10 / 0.50) ** ((epoch - 1) / max(warmup_epochs - 1, 1)))
        else:
            bw = 0.10 * ((0.02 / 0.10) ** ((epoch - warmup_epochs - 1) / max(epochs - warmup_epochs - 1, 1)))

        for b, t in perm_mods:
            step_idx += 1
            if step_idx % 2 == 1:
                s_in, e_in, cand_tgt, p_rel_tgt = s_A, e_A, cand_A, p_rel_A
                q_sup = q_B[b]
            else:
                s_in, e_in, cand_tgt, p_rel_tgt = s_B, e_B, cand_B, p_rel_B
                q_sup = q_A[b]

            tok_pick = torch.randint(0, n_tok_view, (512,), generator=rng, device=DEVICE)
            h_sup = q_sup[tok_pick]

            th = precomp["thetas"][(b, t)].to(DEVICE)
            ob = precomp["biases"][(b, t)].to(DEVICE)
            w_mat = th[:, 770:]
            with torch.no_grad():
                a_sup = activate_phys(h_sup, th)
                gids = precomp["mod_to_gids"][(b, t)]
                y_true = torch.empty((len(gids), len(h_sup), 768), device=DEVICE, dtype=torch.float32)
                for idx_pos, gid in enumerate(gids):
                    g = groups[gid]
                    if g["is_bias"]:
                        y_true[idx_pos] = ob[None, :].expand(len(h_sup), -1)
                    else:
                        loc = g["local_ids"].to(DEVICE)
                        y_true[idx_pos] = a_sup[:, loc] @ w_mat[loc]

            optimizer.zero_grad(set_to_none=True)
            z_all, sp_all, _ = model.encode_latent(s_in, e_in)

            # 1) Balanced-slate non-collapsing L_rel (fixed scale tau_0 = 1.0)
            d_sq_slate = model.dist_sq(z_all[:, None, :], z_all[cand_tgt])
            log_q_rel = F.log_softmax(-d_sq_slate / 1.0, dim=1)
            l_rel = (p_rel_tgt * (p_rel_tgt.clamp_min(1e-12).log() - log_q_rel)).sum(dim=1).mean()

            # 2) Reconstruction loss L_func
            g_idx_t = torch.tensor(gids, device=DEVICE, dtype=torch.long)
            slots = model.decode_slots(z_all[g_idx_t], sp_all[g_idx_t])
            y_pred = model.eval_decoded(slots, h_sup, bandwidth=bw, soft_gate=soft_gate)

            diff_sq = (y_pred - y_true).square().sum(dim=(1, 2))
            tgt_sq = y_true.square().sum(dim=(1, 2))
            e_group = (diff_sq / (tgt_sq + (eps0_rms ** 2) * float(len(h_sup)))).mean()

            pred_blk = y_pred.sum(dim=0)
            true_blk = y_true.sum(dim=0)
            blk_sq = true_blk.square().sum().clamp_min(1e-8)
            e_weighted = diff_sq.sum() / blk_sq
            l_blk_sum = (pred_blk - true_blk).square().sum() / (blk_sq + (eps0_rms ** 2) * float(len(h_sup)))
            l_func = 0.5 * e_group + e_weighted + l_blk_sum

            loss = l_func + 0.15 * l_rel
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

        if epoch % 20 == 0 or epoch == epochs:
            ev = evaluate_space_on_val(model, groups_lib, precomp, probes, slates["V"])
            phase_tag = "soft" if soft_gate else "hard"
            print(
                f"  [{geometry} {phase_tag}] ep={epoch:03d} sel={ev['selection_score']:.4f} "
                f"blk_fvu={ev['val_block_sum_fvu_mean']:.4f} ew_e={ev['val_energy_weighted_group_e']:.4f} "
                f"grp_med={ev['val_group_e_median']:.4f} rec16={ev['val_recall_at_16']:.3f} "
                f"rho={ev['val_spearman_rho']:.3f} drift_r={ev['drift_to_random_ratio']:.3f} col={ev['collapse_rate']:.4f}",
                flush=True,
            )
            if epoch > warmup_epochs and ev["selection_score"] < best_score:
                best_score = ev["selection_score"]
                best_state = copy.deepcopy(model.state_dict())
                best_eval = ev
                best_epoch = epoch

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
        best_eval = evaluate_space_on_val(model, groups_lib, precomp, probes, slates["V"])
        best_epoch = epochs

    model.load_state_dict(best_state)
    inv_final = verify_model_invariances(model, groups_lib, precomp, probes, anchor_cfg)
    print(f"  [{geometry}] Best epoch={best_epoch} done in {time.time() - t_start:.1f}s", flush=True)
    return {
        "geometry": geometry,
        "best_epoch": best_epoch,
        "state_dict": best_state,
        "invariances_init": inv_init,
        "invariances_final": inv_final,
        "val_metrics": best_eval,
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)

    groups_lib = torch.load(ARTIFACTS_DIR / "groups_library.pt", map_location="cpu", weights_only=False)
    probes = torch.load(ARTIFACTS_DIR / "probes_base_B567.pt", map_location="cpu", weights_only=False)

    anchor_cfg = fit_anchor_basis(probes)
    precomp = precompute_group_operators_and_targets(groups_lib, probes, anchor_cfg)
    slates = {
        "A": build_relational_slates(precomp["u_A"], seed=2026),
        "B": build_relational_slates(precomp["u_B"], seed=2027),
        "V": build_relational_slates(precomp["u_V"], seed=2028),
    }

    res_lor = train_one_geometry("lorentz", groups_lib, precomp, probes, anchor_cfg, slates, epochs=300)
    res_euc = train_one_geometry("euclidean", groups_lib, precomp, probes, anchor_cfg, slates, epochs=300)

    payload = {
        "anchor_cfg": anchor_cfg,
        "eps0_rms": precomp["eps0_rms"],
        "eps0_s": precomp["eps0_s"],
        "s_hat_A": precomp["s_hat_A"],
        "log_e_A": precomp["log_e_A"],
        "s_hat_B": precomp["s_hat_B"],
        "log_e_B": precomp["log_e_B"],
        "u_A": precomp["u_A"],
        "u_B": precomp["u_B"],
        "u_V": precomp["u_V"],
        "lorentz": {k: v for k, v in res_lor.items() if k != "val_metrics"},
        "euclidean": {k: v for k, v in res_euc.items() if k != "val_metrics"},
    }
    atomic_save(payload, ARTIFACTS_DIR / "space_models.pt")

    report = {
        "lorentz_64d": {
            "best_epoch": res_lor["best_epoch"],
            "invariances": res_lor["invariances_final"],
            "val_metrics": res_lor["val_metrics"],
        },
        "euclidean_64d": {
            "best_epoch": res_euc["best_epoch"],
            "invariances": res_euc["invariances_final"],
            "val_metrics": res_euc["val_metrics"],
        },
        "comparison": {
            "val_block_sum_fvu_diff_lor_minus_euc": round(
                res_lor["val_metrics"]["val_block_sum_fvu_mean"] - res_euc["val_metrics"]["val_block_sum_fvu_mean"], 6
            ),
            "val_recall_at_16_diff_lor_minus_euc": round(
                res_lor["val_metrics"]["val_recall_at_16"] - res_euc["val_metrics"]["val_recall_at_16"], 6
            ),
            "val_spearman_diff_lor_minus_euc": round(
                res_lor["val_metrics"]["val_spearman_rho"] - res_euc["val_metrics"]["val_spearman_rho"], 6
            ),
        },
    }
    atomic_json(report, REPORTS_DIR / "gate1b_space_report.json")
    print("[Gate 1B] COMPLETE. Report:", REPORTS_DIR / "gate1b_space_report.json", flush=True)


if __name__ == "__main__":
    main()
