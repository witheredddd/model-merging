"""MHRON V8.2 Pre-EC Step 1:
G1 Dictionary Capacity Audit (K=64 + {32,64,96,128} saturation sweep),
Intra-Factor Crowding Analysis, and Overlap-Preserving Shared Micro-Basis Construction.
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import BLOCKS_8, REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.g1_factors_b5_b12 import compute_oos_many_to_many_coverage
from stage2_b5_b12.g2_space_lorentz_vs_euclid import build_active_factor_catalog_b5_b12
from stage2_final.g1_factor_discovery import (
    collect_own_expert_eval,
    evaluate_module_fvu,
    fit_module_factors,
    prepare_module_view_data,
)
from stage2_pre_ec import (
    ARTIFACTS_DIR,
    CACHE_TMP_DIR,
    PRE_EC_CACHE_DIR,
    REPORTS_DIR,
)
from stage2_pre_ec.provenance_v82 import (
    assert_upstream_provenance,
    build_supervision_and_split_ledger,
    check_disk_budget,
    compute_transitive_stage_provenance,
    verify_four_way_split_isolation,
)
from stage2_slim.gate1b_train_space import activate_phys
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)


@torch.no_grad()
def eval_unique_slots(h_flat: torch.Tensor, slots: Tuple[torch.Tensor, ...], chunk: int = 8192) -> torch.Tensor:
    """Execute stacked JumpReLU slots (r, b, tau, w, [bias_const])."""
    if len(slots) == 5:
        r, b, tau, w, b_const = slots
        b_dev = b_const.float().to(h_flat.device)
    else:
        r, b, tau, w = slots
        b_dev = None
    if len(r) == 0:
        if b_dev is None:
            return torch.zeros_like(h_flat)
        return b_dev.unsqueeze(0).expand(len(h_flat), -1).clone()
    out = torch.empty_like(h_flat)
    for p0 in range(0, len(h_flat), chunk):
        p1 = min(len(h_flat), p0 + chunk)
        hc = h_flat[p0:p1]
        pre = F.linear(hc, r, b)
        act = pre * (pre > tau)
        res = act @ w
        if b_dev is not None:
            res = res + b_dev
        out[p0:p1] = res
    return out


@torch.no_grad()
def collapse_alpha_to_unique_rw_slots(
    alpha: torch.Tensor,
    basis_blk: dict,
    bias_const: torch.Tensor = None,
    device: torch.device = DEVICE,
) -> Tuple[torch.Tensor, ...]:
    """
    Collapse micro-basis coefficients `alpha` [M_l] via exact overlap-preserving routing matrix
    `R_l` [P_l, M_l] onto unique deduplicated Stage-I RW primitives `(r, b, tau, w)`!
    Any primitive shared across overlapping factors aggregates cleanly onto one physical entry.
    """
    alpha_d = alpha.float().to(device)
    r_mat = basis_blk["R_mat"].to(device)  # [P_l, M_l]
    c_prim = r_mat @ alpha_d             # [P_l]
    keep = c_prim.abs() > 1e-6
    b_zero = (
        bias_const.float().to(device)
        if bias_const is not None
        else torch.zeros(768, device=device, dtype=torch.float32)
    )
    if not keep.any():
        em = torch.empty((0, 768), device=device, dtype=torch.float32)
        ev = torch.empty((0,), device=device, dtype=torch.float32)
        return em, ev, ev, em, b_zero
    keep_cpu = keep.cpu()
    r = basis_blk["prim_r"][keep_cpu].to(device)
    b = basis_blk["prim_b"][keep_cpu].to(device)
    tau = basis_blk["prim_tau"][keep_cpu].to(device)
    w = basis_blk["prim_w"][keep_cpu].to(device) * c_prim[keep][:, None]
    return r, b, tau, w, b_zero


@torch.no_grad()
def build_overlap_preserving_micro_basis(
    catalog: List[dict],
    probes: dict,
    phys: dict,
    sub_per_factor: int = 3,
    seed: int = 2026,
) -> dict:
    """
    Construct task-blind micro-basis packets {B_{l,k}}_{k=1}^{M_l} with explicit overlap-preserving
    primitive routing R_l [P_l, M_l] onto deduplicated unique Stage-I primitives P_l.
    """
    t0 = time.time()
    tok_sub_42 = probes["tok_sub_indices"]
    rng = np.random.default_rng(seed)

    basis_by_block: Dict[int, dict] = {}
    alpha_true_by_block: Dict[int, torch.Tensor] = {}
    fids_by_block: Dict[int, List[int]] = {}
    fid_to_blk_pos: Dict[int, Tuple[int, int]] = {}
    overlap_stats: Dict[str, dict] = {}

    for b in BLOCKS_8:
        h_a = probes["splits"]["train_fp_a"]["h"][b][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE)
        mu_h = h_a.mean(dim=0)
        sd_h = h_a.std(dim=0).clamp_min(1e-5)
        h_t = (h_a - mu_h) / sd_h

        fids_b = [it["fid"] for it in catalog if it["block"] == b]
        fids_by_block[b] = fids_b
        for pos, fid in enumerate(fids_b):
            fid_to_blk_pos[fid] = (b, pos)

        a_cache = {t: activate_phys(h_a, phys["thetas"][(b, t)].to(DEVICE)) for t in range(3)}

        # Deduplicate unique (task_idx, prim_id) across all active factors in block b
        prim_key_to_row: Dict[Tuple[int, int], int] = {}
        prim_membership_cnt: Dict[Tuple[int, int], int] = {}
        raw_packets = []

        for pos, fid in enumerate(fids_b):
            it = catalog[fid]
            t_idx = int(it["task_idx"])
            pids = it["prim_ids"].to(DEVICE)
            pw = it["prim_weights"].to(DEVICE) * float(it["gamma"])
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            a_sub = a_cache[t_idx][:, pids]
            w_sub = th[pids, 770:]

            for pid_val in pids.tolist():
                key = (t_idx, int(pid_val))
                if key not in prim_key_to_row:
                    prim_key_to_row[key] = len(prim_key_to_row)
                    prim_membership_cnt[key] = 0
                prim_membership_cnt[key] += 1

            n_p = len(pids)
            k_sub = min(sub_per_factor, n_p)
            if k_sub == 1:
                chunks = [torch.arange(n_p, device=DEVICE)]
            else:
                e_p = (a_sub.norm(dim=0) * w_sub.norm(dim=1)).clamp_min(1e-9)
                mu_in = F.normalize((a_sub.T @ h_t) / a_sub.sum(dim=0).clamp_min(1e-12)[:, None], dim=1)
                w_m = mu_in * e_p.sqrt()[:, None]
                _, _, vh = torch.linalg.svd(w_m - w_m.mean(dim=0, keepdim=True), full_matrices=False)
                proj = mu_in @ vh[0]
                order = torch.argsort(proj)
                chunks = torch.tensor_split(order, k_sub)

            for ch in chunks:
                if len(ch) == 0:
                    continue
                raw_packets.append({
                    "owner_pos": pos,
                    "owner_fid": int(fid),
                    "task_idx": t_idx,
                    "prim_ids": pids[ch].cpu(),
                    "prim_weights": pw[ch].cpu(),
                })

        m_l = len(raw_packets)
        p_l = len(prim_key_to_row)
        perm = rng.permutation(m_l)
        packets = [raw_packets[int(idx)] for idx in perm]

        alpha_true = torch.zeros((len(fids_b), m_l), dtype=torch.float32)
        r_mat = torch.zeros((p_l, m_l), dtype=torch.float32)
        for col_k, pkt in enumerate(packets):
            alpha_true[pkt["owner_pos"], col_k] = 1.0
            t_idx = pkt["task_idx"]
            for pid_v, wt_v in zip(pkt["prim_ids"].tolist(), pkt["prim_weights"].tolist()):
                row_p = prim_key_to_row[(t_idx, int(pid_v))]
                r_mat[row_p, col_k] = float(wt_v)

        prim_keys_sorted = sorted(prim_key_to_row.items(), key=lambda kv: kv[1])
        prim_r = torch.empty((p_l, 768), dtype=torch.float32)
        prim_b = torch.empty((p_l,), dtype=torch.float32)
        prim_tau = torch.empty((p_l,), dtype=torch.float32)
        prim_w = torch.empty((p_l, 768), dtype=torch.float32)
        for (t_idx, pid_v), row_p in prim_keys_sorted:
            th_row = phys["thetas"][(b, t_idx)][pid_v]
            prim_r[row_p] = th_row[:768]
            prim_b[row_p] = th_row[768]
            prim_tau[row_p] = th_row[769]
            prim_w[row_p] = th_row[770:]

        # Keep expanded packet lookup solely for O(1) Gram matrix assembly (mathematically identical to R_mat!)
        exp_r_l, exp_b_l, exp_t_l, exp_w_l, exp_own_l = [], [], [], [], []
        for col_k, pkt in enumerate(packets):
            th_k = phys["thetas"][(b, pkt["task_idx"])][pkt["prim_ids"]]
            exp_r_l.append(th_k[:, :768])
            exp_b_l.append(th_k[:, 768])
            exp_t_l.append(th_k[:, 769])
            exp_w_l.append(th_k[:, 770:] * pkt["prim_weights"][:, None])
            exp_own_l.append(torch.full((len(pkt["prim_ids"]),), col_k, dtype=torch.long))

        shared_cnt = sum(1 for v in prim_membership_cnt.values() if v >= 2)
        tot_assignments = sum(prim_membership_cnt.values())
        basis_by_block[b] = {
            "m_l": m_l,
            "p_l_unique": p_l,
            "packets": packets,
            "R_mat": r_mat,
            "prim_r": prim_r,
            "prim_b": prim_b,
            "prim_tau": prim_tau,
            "prim_w": prim_w,
            # Legacy compatibility views for fast packet Gram matrix assembly:
            "r": torch.cat(exp_r_l, dim=0),
            "b": torch.cat(exp_b_l, dim=0),
            "tau": torch.cat(exp_t_l, dim=0),
            "w": torch.cat(exp_w_l, dim=0),
            "pkt_owner": torch.cat(exp_own_l, dim=0),
        }
        alpha_true_by_block[b] = alpha_true
        overlap_stats[f"B{b}"] = {
            "M_l_packets": m_l,
            "P_l_unique_primitives": p_l,
            "total_factor_prim_entries": tot_assignments,
            "shared_primitives_ge2_factors": shared_cnt,
            "shared_primitive_frac": round(shared_cnt / max(p_l, 1), 4),
            "mean_factors_per_unique_prim": round(tot_assignments / max(p_l, 1), 4),
        }
        del a_cache
        torch.cuda.empty_cache()

    print(f"[Step 1] Built overlap-preserving micro-basis across B5..B12 in {time.time() - t0:.1f}s", flush=True)
    return {
        "basis_by_block": basis_by_block,
        "alpha_true_by_block": alpha_true_by_block,
        "fids_by_block": fids_by_block,
        "fid_to_blk_pos": fid_to_blk_pos,
        "overlap_stats": overlap_stats,
    }


@torch.no_grad()
def verify_overlap_exactness_and_compute_grams(
    micro: dict,
    catalog: List[dict],
    probes: dict,
    phys: dict,
) -> Tuple[dict, dict]:
    """
    1) Compute exact full-token Gram matrices M_l across all 5 splits:
       ('train_fp_a', 'train_fp_b', 'val_b_fp', 'audit3_sel', 'audit3_int').
    2) Verify on blind audit3_int that collapsing alpha via R_mat onto unique deduplicated primitives
       recovers BOTH individual overlapping factors AND full factor sums within < 1e-5 relative Frobenius error.
    """
    t0 = time.time()
    tok_sub_42 = probes["tok_sub_indices"]
    splits = ("train_fp_a", "train_fp_b", "val_b_fp", "audit3_sel", "audit3_int")
    grams: Dict[Tuple[str, int], torch.Tensor] = {}

    for sname in splits:
        meta = probes["splits"][sname]
        for b in BLOCKS_8:
            bas = micro["basis_by_block"][b]
            m_l = bas["m_l"]
            h_3d = meta["h"][b][:, tok_sub_42, :].float()
            n_img, n_sub, _ = h_3d.shape
            n_tok = n_img * n_sub

            # Exact computation via R_mat [P_l, M_l] and unique primitive activations a_unique [N, P_l]
            # Wait: packet output sum_k alpha_k B_k(h) = sum_p (R alpha)_p a_p(h) w_p; thus
            # M_l = R_mat^T @ M_unique @ R_mat! Wait: (a_p * w_p) Gram is identical whether packetized or routed!
            # Computing M_unique [P_l, P_l] first is ALSO faster and directly proves R_mat^T M_unique R_mat equivalence!
            r_u = bas["prim_r"].to(DEVICE)
            b_u = bas["prim_b"].to(DEVICE)
            tau_u = bas["prim_tau"].to(DEVICE)
            w_u = bas["prim_w"].to(DEVICE)
            ww_u = (w_u @ w_u.T).double()

            m_uniq = torch.zeros((bas["p_l_unique"], bas["p_l_unique"]), device=DEVICE, dtype=torch.float64)
            for i0 in range(0, n_img, 48):
                i1 = min(n_img, i0 + 48)
                hf = h_3d[i0:i1].reshape(-1, 768).to(DEVICE)
                pre = F.linear(hf, r_u, b_u)
                au = (pre * (pre > tau_u)).double()
                m_uniq.addmm_(au.T, au)
            m_uniq.mul_(ww_u)
            m_uniq.div_(float(n_tok))
            r_d = bas["R_mat"].to(DEVICE).double()
            gram_b = (r_d.T @ m_uniq @ r_d).float().cpu()
            gram_b = 0.5 * (gram_b + gram_b.T)
            grams[(sname, b)] = gram_b
            del m_uniq, ww_u

    # Exactness audit on audit3_int: collapse_alpha_to_unique_rw_slots vs direct factor sum
    aud_meta = probes["splits"]["audit3_int"]
    single_factor_max_rel = 0.0
    task_sum_max_rel = 0.0
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        alpha_t = micro["alpha_true_by_block"][b]
        h_aud = aud_meta["h"][b][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE)

        # Check all single factors in block b (using subset of 512 tokens for instant exact check, or full 8064)
        for pos, fid in enumerate(fids_b):
            it = catalog[fid]
            th = phys["thetas"][(b, it["task_idx"])].to(DEVICE)
            pids = it["prim_ids"].to(DEVICE)
            pw = it["prim_weights"].to(DEVICE) * it["gamma"]
            direct_y = (activate_phys(h_aud[:1024], th)[:, pids] * pw[None, :]) @ th[pids, 770:]
            sl = collapse_alpha_to_unique_rw_slots(alpha_t[pos], bas)
            uniq_y = eval_unique_slots(h_aud[:1024], sl)
            rel = float((direct_y - uniq_y).norm() / direct_y.norm().clamp_min(1e-12))
            single_factor_max_rel = max(single_factor_max_rel, rel)

        # Check full per-task overlapping sums (sum of active factors in task t)
        for t_idx in range(3):
            t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx]
            alpha_sum = alpha_t[t_pos].sum(dim=0)
            sl_sum = collapse_alpha_to_unique_rw_slots(alpha_sum, bas)
            y_uniq_sum = eval_unique_slots(h_aud, sl_sum)

            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            af = activate_phys(h_aud, th)
            y_dir_sum = torch.zeros_like(h_aud)
            for p in t_pos:
                it = catalog[fids_b[p]]
                pids = it["prim_ids"].to(DEVICE)
                pw = it["prim_weights"].to(DEVICE) * it["gamma"]
                y_dir_sum.add_((af[:, pids] * pw[None, :]) @ th[pids, 770:])
            rel_t = float((y_dir_sum - y_uniq_sum).norm() / y_dir_sum.norm().clamp_min(1e-12))
            task_sum_max_rel = max(task_sum_max_rel, rel_t)

    exactness = {
        "single_factor_max_rel_err": float(single_factor_max_rel),
        "task_overlapping_sum_max_rel_err": float(task_sum_max_rel),
        "exact_overlap_preserved": bool(single_factor_max_rel < 1e-5 and task_sum_max_rel < 1e-5),
    }
    print(
        f"[Step 1] Micro-basis Gram + exactness done in {time.time() - t0:.1f}s | "
        f"single_err={single_factor_max_rel:.2e}, sum_err={task_sum_max_rel:.2e}",
        flush=True,
    )
    return {"grams": grams}, exactness


@torch.no_grad()
def run_module_crowding_audit(
    wrapper,
    experts: dict,
    probe: dict,
    probes: dict,
    g1_ckpt: dict,
    phys: dict,
    eps0_rms: float,
) -> dict:
    """Audit all 24 frozen K=64 modules for capacity saturation, crowding, and RW/true residual."""
    per_mod = {}
    crowded_fracs, r_eff_writes, own_fvu_rws, own_fvu_trues = [], [], [], []

    for b in BLOCKS_8:
        for t_idx, tname in enumerate(TASKS):
            fa = g1_ckpt["factors_A"][(b, t_idx)]
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            ob = phys["biases"][(b, t_idx)].to(DEVICE)
            w_full = th[:, 770:]

            h_own, tgt_own = collect_own_expert_eval(wrapper, experts, probe, probes, "audit3_int", b, t_idx)
            h_own = h_own.to(DEVICE)
            tgt_own = tgt_own.to(DEVICE)
            ev_own = evaluate_module_fvu(fa, h_own, th, ob, eps0_rms, y_true_override=tgt_own)
            a_own = activate_phys(h_own, th)  # [N_own, 8192]

            pi = fa["pi"].to(DEVICE)
            act_idx = fa["act_idx"].to(DEVICE)
            p_bar = fa["p_bar"].to(DEVICE)
            n_active_1e4 = int((p_bar >= 1e-4).sum())
            n_core_1e3 = int((p_bar >= 1e-3).sum())
            p_pos = p_bar[p_bar > 1e-12]
            p_n = p_pos / p_pos.sum()
            n_eff = float(torch.exp(-(p_n * p_n.log()).sum()))

            mod_r_eff, mod_coact, mod_crowded = [], [], 0
            active_ms = torch.where(p_bar >= 1e-4)[0].tolist()
            for m in active_ms:
                pi_col = pi[:, m]
                keep = pi_col > 1e-5
                if int(keep.sum()) <= 1:
                    mod_r_eff.append(1.0)
                    mod_coact.append(1.0)
                    continue
                pids = act_idx[keep]
                pw = pi_col[keep]
                a_sub = a_own[:, pids] * pw[None, :]  # [N_own, k]
                e_p = (a_sub.norm(dim=0) * w_full[pids].norm(dim=1)).clamp_min(1e-12)
                w_scaled = w_full[pids] * a_sub.norm(dim=0)[:, None]
                g_out = (w_scaled.T @ w_scaled).double()
                tr1 = float(torch.trace(g_out).clamp_min(0.0))
                tr2 = float((g_out @ g_out).trace().clamp_min(1e-18))
                r_eff_w = (tr1 * tr1) / tr2
                mod_r_eff.append(r_eff_w)

                # Co-activation off-diagonal weighted coherence among constituent primitives
                an = F.normalize(a_sub.T, dim=1)
                ca = (an @ an.T).abs()
                wt_pair = e_p[:, None] * e_p[None, :]
                wt_pair.fill_diagonal_(0.0)
                coact = float((ca * wt_pair).sum() / wt_pair.sum().clamp_min(1e-12)) if float(wt_pair.sum()) > 1e-12 else 1.0
                mod_coact.append(coact)
                if r_eff_w > 3.0 and coact < 0.20:
                    mod_crowded += 1

            cfrac = mod_crowded / max(len(active_ms), 1)
            crowded_fracs.append(cfrac)
            r_eff_writes.append(float(np.mean(mod_r_eff)))
            own_fvu_rws.append(ev_own["fvu_vs_stage1_rw"])
            own_fvu_trues.append(ev_own["fvu_vs_true_expert"])
            per_mod[f"B{b}_{tname}"] = {
                "n_active_1e4": n_active_1e4,
                "n_core_1e3": n_core_1e3,
                "active_slot_ratio_of_64": round(n_active_1e4 / 64.0, 4),
                "n_eff": round(n_eff, 2),
                "own_fvu_vs_rw": round(ev_own["fvu_vs_stage1_rw"], 6),
                "own_fvu_vs_true_expert": round(ev_own["fvu_vs_true_expert"], 6),
                "mean_factor_write_r_eff": round(float(np.mean(mod_r_eff)), 3),
                "mean_factor_prim_coact": round(float(np.mean(mod_coact)), 4),
                "crowded_multimodal_factor_count": mod_crowded,
                "crowded_multimodal_factor_frac": round(cfrac, 4),
            }

    return {
        "dictionary_capacity_interpretation_note": "K=64 is an upper dictionary slot cap per (block, task), NOT an assertion that each module has exactly 64 true capabilities.",
        "summary": {
            "n_modules": 24,
            "own_fvu_vs_rw_mean": round(float(np.mean(own_fvu_rws)), 6),
            "own_fvu_vs_rw_max": round(float(np.max(own_fvu_rws)), 6),
            "own_fvu_vs_true_expert_mean": round(float(np.mean(own_fvu_trues)), 6),
            "mean_write_r_eff_across_modules": round(float(np.mean(r_eff_writes)), 3),
            "mean_crowded_factor_frac": round(float(np.mean(crowded_fracs)), 4),
            "max_crowded_factor_frac": round(float(np.max(crowded_fracs)), 4),
        },
        "per_module": per_mod,
    }


def run_k_saturation_sweep(
    probes: dict,
    phys: dict,
    eps0_rms: float,
) -> dict:
    """Sweep dictionary slot capacity K in {32, 64, 96, 128} across 15 representative modules."""
    tok_sub = probes["tok_sub_indices"]
    rep_blocks = (5, 8, 10, 11, 12)
    ks = (32, 64, 96, 128)
    sweep_summary = {}
    per_k_agg = {k: {"aud_base_fvu": [], "n_eff": [], "active_1e4": [], "m2m_obs": [], "m2m_null": [], "m2m_excess": []} for k in ks}

    for b in rep_blocks:
        q_aud_3d = probes["splits"]["audit3_int"]["h"][b][:, tok_sub, :].float()
        q_val_3d = probes["splits"]["val_b_fp"]["h"][b][:, tok_sub, :].float()
        q_aud_b = q_aud_3d.reshape(-1, 768)
        for t_idx, tname in enumerate(TASKS):
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            ob = phys["biases"][(b, t_idx)].to(DEVICE)
            va = prepare_module_view_data(probes, phys, "train_fp_a", b, t_idx)
            vb = prepare_module_view_data(probes, phys, "train_fp_b", b, t_idx)
            rows_k = {}
            for k_val in ks:
                fa = fit_module_factors(va, k_val, 0.05, eps0_rms, steps=350, seed=1000 + b * 10 + t_idx)
                fb = fit_module_factors(vb, k_val, 0.05, eps0_rms, steps=350, seed=2000 + b * 10 + t_idx)
                ev_a = evaluate_module_fvu(fa, q_aud_b, th, ob, eps0_rms)
                m2m = compute_oos_many_to_many_coverage(
                    fa, fb, q_val_3d, q_aud_3d, th, eps0_rms,
                    n_perm_rows=100, n_img_boot_perms=0, perm_seed=2026 + b * 10 + t_idx,
                )
                pb = fa["p_bar"]
                pn = pb[pb > 1e-12]
                pn = pn / pn.sum()
                neff = float(torch.exp(-(pn * pn.log()).sum()))
                n_act = int((pb >= 1e-4).sum())
                exc = m2m["s_m2m_oos_obs"] - m2m["s_m2m_oos_null_mean"]
                rows_k[f"K={k_val}"] = {
                    "n_active_1e4": n_act,
                    "n_eff": round(neff, 2),
                    "audit_base_fvu_vs_rw": round(ev_a["fvu_vs_stage1_rw"], 6),
                    "s_m2m_oos_obs": round(m2m["s_m2m_oos_obs"], 4),
                    "s_m2m_oos_null": round(m2m["s_m2m_oos_null_mean"], 4),
                    "s_m2m_oos_excess": round(exc, 4),
                    "perm_p": round(m2m["perm_p_one_sided"], 4),
                }
                per_k_agg[k_val]["aud_base_fvu"].append(ev_a["fvu_vs_stage1_rw"])
                per_k_agg[k_val]["n_eff"].append(neff)
                per_k_agg[k_val]["active_1e4"].append(n_act)
                per_k_agg[k_val]["m2m_obs"].append(m2m["s_m2m_oos_obs"])
                per_k_agg[k_val]["m2m_null"].append(m2m["s_m2m_oos_null_mean"])
                per_k_agg[k_val]["m2m_excess"].append(exc)
            sweep_summary[f"B{b}_{tname}"] = rows_k
        print(f"  [Step 1 K-Sweep B{b:02d}] done.", flush=True)

    agg_out = {
        f"K={k}": {
            "n_modules": 15,
            "mean_active_1e4": round(float(np.mean(d["active_1e4"])), 2),
            "mean_n_eff": round(float(np.mean(d["n_eff"])), 2),
            "mean_aud_fvu_vs_rw": round(float(np.mean(d["aud_base_fvu"])), 6),
            "mean_s_m2m_oos_obs": round(float(np.mean(d["m2m_obs"])), 4),
            "mean_s_m2m_oos_null": round(float(np.mean(d["m2m_null"])), 4),
            "mean_s_m2m_oos_excess": round(float(np.mean(d["m2m_excess"])), 4),
        }
        for k, d in per_k_agg.items()
    }
    return {"per_k_macro_15mods": agg_out, "per_module": sweep_summary}


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    check_disk_budget("/root/autodl-tmp")
    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    g1_rep = json.loads((B512_REPORTS_DIR / "g1_factor_discovery_b5_b12_report.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)
    assert_upstream_provenance(g1_rep, manifest["manifest_sha256"], v71_sha, "G1_B5_B12")

    phys = torch.load(CACHE_TMP_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(CACHE_TMP_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    g1_ckpt = torch.load(_REPO_ROOT / "stage2_b5_b12" / "artifacts" / "g1_factors_b5_b12.pt", map_location="cpu", weights_only=False)
    assert phys["manifest_sha256"] == manifest["manifest_sha256"]

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    isolation = verify_four_way_split_isolation(probe, probes)
    print(f"[Step 1] 4-way split isolation verified: {isolation['all_7_raw_split_pairs_disjoint']} pairs disjoint.", flush=True)

    catalog = build_active_factor_catalog_b5_b12(g1_ckpt)
    eps0_rms = float(g1_ckpt["eps0_rms"])

    crowding_audit = run_module_crowding_audit(wrapper, experts, probe, probes, g1_ckpt, phys, eps0_rms)
    print(
        f"[Step 1] 24-mod crowding audit: rw_fvu_mean={crowding_audit['summary']['own_fvu_vs_rw_mean']:.6f} "
        f"write_r_eff={crowding_audit['summary']['mean_write_r_eff_across_modules']:.2f} "
        f"crowded_frac={crowding_audit['summary']['mean_crowded_factor_frac']:.3f}",
        flush=True,
    )

    k_sweep = run_k_saturation_sweep(probes, phys, eps0_rms)
    print(f"[Step 1] K-sweep 15-mod macro: {json.dumps(k_sweep['per_k_macro_15mods'])}", flush=True)

    micro = build_overlap_preserving_micro_basis(catalog, probes, phys, sub_per_factor=3, seed=2026)
    gram_pack, exactness = verify_overlap_exactness_and_compute_grams(micro, catalog, probes, phys)

    PRE_EC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    atomic_save(
        {
            "catalog": catalog,
            "eps0_rms": eps0_rms,
            "micro": micro,
            "gram_pack": gram_pack,
            "exactness": exactness,
            "manifest_sha256": manifest["manifest_sha256"],
            "v71_probe_sha256": v71_sha,
        },
        PRE_EC_CACHE_DIR / "micro_basis_and_grams_v82.pt",
    )

    prov = compute_transitive_stage_provenance(
        "Step1_G1_Capacity_And_Overlap_MicroBasis_V82",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha},
        weight_hashes={
            "stage1_manifest_sha256": manifest["manifest_sha256"],
            "g1_upstream_H_unified": g1_rep["provenance"]["H_unified"],
        },
        config_obj={"k_sweep": [32, 64, 96, 128], "sub_per_factor": 3, "seed": 2026},
    )

    report = {
        "blocks_covered": list(BLOCKS_8),
        "n_active_factors_frozen_k64": len(catalog),
        "data_split_isolation": isolation,
        "supervision_and_split_ledger": build_supervision_and_split_ledger(),
        "frozen_k64_24module_audit": crowding_audit,
        "capacity_saturation_sweep_15mods": k_sweep,
        "overlap_preserving_micro_basis": {
            "per_block_overlap_stats": micro["overlap_stats"],
            "exact_execution_verification": exactness,
        },
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(report, REPORTS_DIR / "step1_g1_capacity_and_microbasis_report.json")
    print(f"[Step 1] COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
