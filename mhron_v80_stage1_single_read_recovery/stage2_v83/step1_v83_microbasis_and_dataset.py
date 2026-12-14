"""MHRON V8.3 Step 1:
1) Audit frozen G1 gamma signs/magnitudes and build exact sign/scale-decoupled non-negative micro-basis
   R_l^(0) with overlap-preserving collapsing threshold 1e-12 (verifying <1e-5 error on ALL 1,348 single
   factors AND all 24 per-task overlapping sums across all 8,064 blind audit3_int tokens).
2) Compute exact full-token Gram matrices M_l across (train_fp_a, train_fp_b, val_b_fp, audit3_int).
3) Build leak-free multi-view real anchor fingerprints (2 full views + 8 stratified 64-img/task subviews
   in train_fp_a/b, plus val_b_fp 64-img subview) AND paired executable Dirichlet synthetic capability
   datasets (`synth_train`: 2,048 mixtures x 2 views; `synth_holdout`: 768 unseen mixtures on val_b_fp & audit3_int).
Zero test_dataset accesses (`test_dataset_loads == 0`).
"""
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import (
    ARTIFACTS_DIR as B512_ARTIFACTS_DIR,
    BLOCKS_8,
    REPORTS_DIR as B512_REPORTS_DIR,
)
from stage2_b5_b12.g2_space_lorentz_vs_euclid import build_active_factor_catalog_b5_b12
from stage2_pre_ec.provenance_v82 import (
    assert_upstream_provenance,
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
from stage2_v83 import B512_CACHE_DIR, REPORTS_DIR, V83_CACHE_DIR


@torch.no_grad()
def eval_unique_slots(h_flat: torch.Tensor, slots: Tuple[torch.Tensor, ...], chunk: int = 8192) -> torch.Tensor:
    """Execute stacked JumpReLU RW slots (r, b, tau, w, [bias_const])."""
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
    prune_eps: float = 1e-12,
) -> Tuple[torch.Tensor, ...]:
    """
    Exact overlap-preserving collapse of micro-basis vector `alpha` [M_l] via routing matrix
    `R_mat` [P_l, M_l] onto deduplicated unique Stage-I RW primitives `(r, b, tau, w)`.
    Tightened prune threshold `1e-12` fixes V8.2's `1e-6` single-factor truncation error.
    """
    alpha_d = alpha.float().to(device)
    r_mat = basis_blk["R_mat"].to(device)
    c_prim = r_mat @ alpha_d
    keep = c_prim.abs() > float(prune_eps)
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
def build_exact_v83_microbasis(
    catalog: List[dict],
    probes: dict,
    phys: dict,
    sub_per_factor: int = 3,
    seed: int = 2026,
) -> dict:
    """
    Construct sign/scale-aligned non-negative micro-basis:
      - Factor i split into k_sub in {1, 2, 3} disjoint primitive packets.
      - Packet columns carry signed primitive weights k_sub * sign(gamma_i) * pi_{p, i} in R_mat.
      - Target alpha_true[i, packet] = |gamma_i| / k_sub >= 0 so sum(alpha_true[i]) = |gamma_i|
        and (R_mat @ alpha_true[i])_p = gamma_i * pi_{p, i} algebraically exact!
    """
    t0 = time.time()
    tok_sub_42 = probes["tok_sub_indices"]
    rng = np.random.default_rng(seed)

    basis_by_block: Dict[int, dict] = {}
    alpha_true_by_block: Dict[int, torch.Tensor] = {}
    fids_by_block: Dict[int, List[int]] = {}
    fid_to_blk_pos: Dict[int, Tuple[int, int]] = {}
    overlap_stats: Dict[str, dict] = {}

    gammas_all = np.array([float(it["gamma"]) for it in catalog], dtype=np.float64)
    gamma_stats = {
        "n_factors": int(len(catalog)),
        "min": round(float(gammas_all.min()), 5),
        "median": round(float(np.median(gammas_all)), 5),
        "max": round(float(gammas_all.max()), 5),
        "n_negative": int((gammas_all < 0.0).sum()),
    }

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
        prim_key_to_row: Dict[Tuple[int, int], int] = {}
        prim_membership_cnt: Dict[Tuple[int, int], int] = {}
        raw_packets = []

        for pos, fid in enumerate(fids_b):
            it = catalog[fid]
            t_idx = int(it["task_idx"])
            pids = it["prim_ids"].to(DEVICE)
            pi_w = it["prim_weights"].to(DEVICE)
            g_val = float(it["gamma"])
            sgn = 1.0 if g_val >= 0.0 else -1.0
            mag = abs(g_val)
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
                order = torch.argsort(mu_in @ vh[0])
                chunks = torch.tensor_split(order, k_sub)

            nonempty = [ch for ch in chunks if len(ch) > 0]
            k_eff = len(nonempty)
            for ch in nonempty:
                raw_packets.append({
                    "owner_pos": pos,
                    "owner_fid": int(fid),
                    "task_idx": t_idx,
                    "alpha_val": mag / float(k_eff),
                    "prim_ids": pids[ch].cpu(),
                    "prim_weights_signed": (pi_w[ch] * (float(k_eff) * sgn)).cpu(),
                })

        m_l = len(raw_packets)
        p_l = len(prim_key_to_row)
        perm = rng.permutation(m_l)
        packets = [raw_packets[int(idx)] for idx in perm]

        alpha_true = torch.zeros((len(fids_b), m_l), dtype=torch.float32)
        r_mat = torch.zeros((p_l, m_l), dtype=torch.float32)
        for col_k, pkt in enumerate(packets):
            alpha_true[pkt["owner_pos"], col_k] = float(pkt["alpha_val"])
            t_idx = pkt["task_idx"]
            for pid_v, wt_v in zip(pkt["prim_ids"].tolist(), pkt["prim_weights_signed"].tolist()):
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

        shared_cnt = sum(1 for v in prim_membership_cnt.values() if v >= 2)
        basis_by_block[b] = {
            "m_l": m_l,
            "p_l_unique": p_l,
            "packets": packets,
            "R_mat": r_mat,
            "prim_r": prim_r,
            "prim_b": prim_b,
            "prim_tau": prim_tau,
            "prim_w": prim_w,
        }
        alpha_true_by_block[b] = alpha_true
        overlap_stats[f"B{b}"] = {
            "M_l_packets": m_l,
            "P_l_unique_primitives": p_l,
            "shared_primitives_ge2_factors": shared_cnt,
            "shared_primitive_frac": round(shared_cnt / max(p_l, 1), 4),
        }
        del a_cache
        torch.cuda.empty_cache()

    print(f"[V8.3 Step 1] Built exact micro-basis B5..B12 in {time.time() - t0:.1f}s (neg_gamma={gamma_stats['n_negative']})", flush=True)
    return {
        "basis_by_block": basis_by_block,
        "alpha_true_by_block": alpha_true_by_block,
        "fids_by_block": fids_by_block,
        "fid_to_blk_pos": fid_to_blk_pos,
        "gamma_stats": gamma_stats,
        "overlap_stats": overlap_stats,
    }


@torch.no_grad()
def verify_exactness_and_compute_grams(micro: dict, catalog: List[dict], probes: dict, phys: dict) -> Tuple[dict, dict]:
    """Compute exact full-token Gram matrices M_l and verify <1e-5 error on ALL 1,348 factors & 24 task sums."""
    t0 = time.time()
    tok_sub_42 = probes["tok_sub_indices"]
    splits = ("train_fp_a", "train_fp_b", "val_b_fp", "audit3_int")
    grams: Dict[Tuple[str, int], torch.Tensor] = {}

    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        m_l = int(bas["m_l"])
        packets = bas["packets"]
        by_t_pkts: Dict[int, List[Tuple[int, torch.Tensor, torch.Tensor]]] = {0: [], 1: [], 2: []}
        for col_k, pkt in enumerate(packets):
            t_idx = int(pkt["task_idx"])
            pids = pkt["prim_ids"].to(DEVICE)
            th_t = phys["thetas"][(b, t_idx)].to(DEVICE)
            w_eff = th_t[pids, 770:] * pkt["prim_weights_signed"].to(DEVICE)[:, None]
            by_t_pkts[t_idx].append((col_k, pids, w_eff))

        for sname in splits:
            meta = probes["splits"][sname]
            h_3d = meta["h"][b][:, tok_sub_42, :].float()
            n_img, n_sub, _ = h_3d.shape
            n_tok = n_img * n_sub

            gram_acc = torch.zeros((m_l, m_l), device=DEVICE, dtype=torch.float64)
            for i0 in range(0, n_img, 24):
                i1 = min(n_img, i0 + 24)
                hf = h_3d[i0:i1].reshape(-1, 768).to(DEVICE)
                y_pkt = torch.empty((m_l, len(hf) * 768), device=DEVICE, dtype=torch.float32)
                for t_idx in range(3):
                    pkts_t = by_t_pkts[t_idx]
                    if not pkts_t:
                        continue
                    af_t = activate_phys(hf, phys["thetas"][(b, t_idx)].to(DEVICE))
                    for col_k, pids, w_eff in pkts_t:
                        y_pkt[col_k] = (af_t[:, pids] @ w_eff).reshape(-1)
                    del af_t
                gram_acc.add_((y_pkt @ y_pkt.T).double())
                del y_pkt, hf

            gram_b = (gram_acc / float(n_tok)).float().cpu()
            gram_b = 0.5 * (gram_b + gram_b.T)
            grams[(sname, b)] = gram_b
            del gram_acc

        del by_t_pkts
        torch.cuda.empty_cache()

    # Full 8,064-token exactness check across ALL 1,348 individual factors + 24 task sums
    aud_meta = probes["splits"]["audit3_int"]
    single_max_rel = 0.0
    single_worst_info = {}
    wide_gemm_max_rel = 0.0
    wide_gemm_worst_info = {}
    task_sum_max_rel = 0.0
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        alpha_t = micro["alpha_true_by_block"][b]
        h_aud = aud_meta["h"][b][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE)

        af_by_t = {t: activate_phys(h_aud, phys["thetas"][(b, t)].to(DEVICE)) for t in range(3)}
        for pos, fid in enumerate(fids_b):
            it = catalog[fid]
            t_idx = it["task_idx"]
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            pids = it["prim_ids"].to(DEVICE)
            pw = it["prim_weights"].to(DEVICE) * float(it["gamma"])
            sl_direct = (th[pids, :768], th[pids, 768], th[pids, 769], th[pids, 770:] * pw[:, None])
            direct_y_matched = eval_unique_slots(h_aud, sl_direct)
            sl = collapse_alpha_to_unique_rw_slots(alpha_t[pos], bas, prune_eps=1e-12)
            uniq_y = eval_unique_slots(h_aud, sl)
            rel = float((direct_y_matched - uniq_y).norm() / direct_y_matched.norm().clamp_min(1e-12))
            if rel > single_max_rel:
                single_max_rel = rel
                single_worst_info = {"fid": fid, "block": b, "task": it["task"], "rel_err": rel}

            direct_y_wide = (af_by_t[t_idx][:, pids] * pw[None, :]) @ th[pids, 770:]
            rel_w = float((direct_y_wide - uniq_y).norm() / direct_y_wide.norm().clamp_min(1e-12))
            if rel_w > wide_gemm_max_rel:
                wide_gemm_max_rel = rel_w
                wide_gemm_worst_info = {"fid": fid, "block": b, "task": it["task"], "rel_err": rel_w}

        for t_idx in range(3):
            t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx]
            sl_sum = collapse_alpha_to_unique_rw_slots(alpha_t[t_pos].sum(dim=0), bas, prune_eps=1e-12)
            y_uniq_sum = eval_unique_slots(h_aud, sl_sum)
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            y_dir_sum = torch.zeros_like(h_aud)
            for p in t_pos:
                it = catalog[fids_b[p]]
                pids = it["prim_ids"].to(DEVICE)
                pw = it["prim_weights"].to(DEVICE) * float(it["gamma"])
                y_dir_sum.add_((af_by_t[t_idx][:, pids] * pw[None, :]) @ th[pids, 770:])
            rel_t = float((y_dir_sum - y_uniq_sum).norm() / y_dir_sum.norm().clamp_min(1e-12))
            task_sum_max_rel = max(task_sum_max_rel, rel_t)
        del af_by_t

    exactness = {
        "n_single_factors_checked_8064tok": len(catalog),
        "single_factor_max_rel_err": float(single_max_rel),
        "single_factor_worst": single_worst_info,
        "single_factor_wide_vs_skinny_gemm_max_rel_err": float(wide_gemm_max_rel),
        "single_factor_wide_vs_skinny_worst": wide_gemm_worst_info,
        "task_overlapping_sum_max_rel_err": float(task_sum_max_rel),
        "exact_overlap_preserved": bool(single_max_rel < 1e-5 and task_sum_max_rel < 1e-5),
    }
    assert exactness["exact_overlap_preserved"], f"Micro-basis exactness gate FAILED: {exactness}"
    print(
        f"[V8.3 Step 1] Grams + EXACTNESS PASSED in {time.time() - t0:.1f}s | "
        f"single_max={single_max_rel:.2e} (wide_gemm={wide_gemm_max_rel:.2e}), sum_max={task_sum_max_rel:.2e}",
        flush=True,
    )
    return grams, exactness


def _pick_stratified_sub_positions(split_meta: dict, seed: int = None, per_task: int = 64) -> torch.Tensor:
    tids = split_meta["task_ids"]
    if seed is None:
        return torch.arange(len(tids), dtype=torch.long)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    picks = []
    for t in range(3):
        t_pos = torch.where(tids == t)[0]
        perm = torch.randperm(len(t_pos), generator=rng)[: min(per_task, len(t_pos))]
        picks.append(t_pos[perm])
    return torch.cat(picks, dim=0)


@torch.no_grad()
def _fingerprint_from_y(
    y_mat: torch.Tensor,
    h_tilde: torch.Tensor,
    hb4_tilde: torch.Tensor,
    phi: torch.Tensor,
    u_out: torch.Tensor,
    tri_r: torch.Tensor,
    tri_c: torch.Tensor,
    n_img: int,
    n_sub: int,
    eps0_s: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (x_even [5155], signed s_hat [128, 768]) from exact RW output matrix y_mat [N_tok, 768]."""
    n_tok = n_img * n_sub
    e_n = y_mat.norm(dim=1)
    e_sum = e_n.sum().clamp_min(1e-12)
    m_in_1 = (e_n[:, None] * h_tilde).sum(dim=0) / e_sum
    diff_h = h_tilde - m_in_1[None, :]
    m_in_2 = (e_n[:, None] * (diff_h * diff_h)).sum(dim=0) / e_sum
    m_ctx = (e_n[:, None] * hb4_tilde).sum(dim=0) / e_sum

    g_mat = y_mat.T @ y_mat
    g_hat = g_mat / g_mat.norm().clamp_min(1e-12)
    g_proj = u_out.T @ g_hat @ u_out
    g_write = torch.cat((g_proj[tri_r, tri_c], g_hat.diagonal()), dim=0)

    rms_val = float(e_n.square().mean().sqrt())
    fire_rate = float((e_n > 1e-12).float().mean())
    cls_rms = float(e_n.view(n_img, n_sub)[:, 0].square().mean().sqrt())
    eta = torch.tensor([math.log(rms_val + 1e-8), fire_rate, cls_rms / (rms_val + 1e-6)], device=DEVICE)

    x_ev = torch.cat((m_in_1, m_in_2, m_ctx, g_write, eta), dim=0).cpu()
    s_raw = (phi.T @ y_mat) / float(n_tok)
    s_hat = (s_raw / (s_raw.norm() + eps0_s)).cpu()
    return x_ev, s_hat


@torch.no_grad()
def compute_real_subview_fingerprints(
    sname: str,
    sel_pos: torch.Tensor,
    catalog: List[dict],
    probes: dict,
    probe: dict,
    phys: dict,
    bases: dict,
    eps0_s: float,
) -> dict:
    n_f = len(catalog)
    tok_sub_42 = probes["tok_sub_indices"]
    tok_42_orig = probes["tok_84_orig_indices"][tok_sub_42]
    meta = probes["splits"][sname]
    n_img = len(sel_pos)
    n_sub = int(len(tok_sub_42))
    n_tok = n_img * n_sub

    mu_in, sd_in, p_in = bases["mu_in"].to(DEVICE), bases["sd_in"].to(DEVICE), bases["P_in"].to(DEVICE)
    mu_b4, sd_b4, p_ctx = bases["mu_b4"].to(DEVICE), bases["sd_b4"].to(DEVICE), bases["P_ctx"].to(DEVICE)
    u_out = bases["U_out"].to(DEVICE)
    tri_r, tri_c = torch.triu_indices(64, 64, offset=0, device=DEVICE)

    g_sel = meta["global_indices"][sel_pos]
    hb4_flat = probe["hb4"][tok_42_orig][:, g_sel].permute(1, 0, 2).reshape(n_tok, 768).float().to(DEVICE)
    hb4_tilde = (hb4_flat - mu_b4) / sd_b4
    phi_ctx = F.silu(hb4_tilde @ p_ctx)

    x_even = torch.empty((n_f, 5155), dtype=torch.float32)
    s_hat = torch.empty((n_f, 128, 768), dtype=torch.float32)

    mod_to_fids: Dict[Tuple[int, int], List[int]] = {(b, t): [] for b in BLOCKS_8 for t in range(3)}
    for item in catalog:
        mod_to_fids[(item["block"], item["task_idx"])].append(item["fid"])

    for b in BLOCKS_8:
        h_l = meta["h"][b][sel_pos][:, tok_sub_42, :].reshape(n_tok, 768).float().to(DEVICE)
        h_tilde = (h_l - mu_in) / sd_in
        phi = torch.cat((F.silu(h_tilde @ p_in), phi_ctx), dim=1)
        for t_idx in range(3):
            fids = mod_to_fids[(b, t_idx)]
            if not fids:
                continue
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            a_full = activate_phys(h_l, th)
            w_full = th[:, 770:]
            for fid in fids:
                item = catalog[fid]
                pids = item["prim_ids"].to(DEVICE)
                pw = item["prim_weights"].to(DEVICE) * float(item["gamma"])
                y_c = (a_full[:, pids] * pw[None, :]) @ w_full[pids]
                xe, sh = _fingerprint_from_y(y_c, h_tilde, hb4_tilde, phi, u_out, tri_r, tri_c, n_img, n_sub, eps0_s)
                x_even[fid] = xe
                s_hat[fid] = sh
    return {"x_even": x_even, "s_hat": s_hat}


def _sample_dirichlet_tuples(
    fids_b: List[int],
    catalog: List[dict],
    n_samples: int,
    seed: int,
    forbidden_tuples: Set[Tuple[int, ...]] = (),
) -> List[dict]:
    rng = np.random.default_rng(seed)
    by_task = {t: [f for f in fids_b if catalog[f]["task_idx"] == t] for t in range(3)}
    fids_sorted = sorted(fids_b, key=lambda f: catalog[f]["p_bar"], reverse=True)
    by_task_top = {t: sorted(by_task[t], key=lambda f: catalog[f]["p_bar"], reverse=True) for t in range(3)}

    seen: Set[Tuple[int, ...]] = set(forbidden_tuples)
    specs: List[dict] = []
    attempts = 0
    while len(specs) < n_samples and attempts < n_samples * 40:
        attempts += 1
        is_cross = (len(specs) % 2 == 1)
        k = int(rng.choice([2, 3], p=[0.6, 0.4]))
        if not is_cross:
            t_pick = int(rng.integers(0, 3))
            pool = by_task_top[t_pick]
            if len(pool) < k:
                continue
            chosen = tuple(sorted(int(x) for x in rng.choice(pool, size=k, replace=False)))
        else:
            t_pair = rng.choice([0, 1, 2], size=k, replace=(k > 3))
            if len(set(t_pair.tolist())) < 2:
                t_pair[0] = (int(t_pair[1]) + 1) % 3
            chosen_l = []
            ok = True
            for tv in t_pair.tolist():
                cand = [f for f in by_task_top[tv] if f not in chosen_l]
                if not cand:
                    ok = False
                    break
                chosen_l.append(int(rng.choice(cand)))
            if not ok:
                continue
            chosen = tuple(sorted(chosen_l))
        if chosen in seen:
            continue
        seen.add(chosen)
        w_raw = rng.dirichlet(np.full(k, 0.5, dtype=np.float64))
        w_raw = np.clip(w_raw, 0.08, 1.0)
        w_norm = (w_raw / w_raw.sum()).tolist()
        specs.append({
            "fids": chosen,
            "weights": [float(v) for v in w_norm],
            "is_cross_task": bool(len({catalog[f]["task_idx"] for f in chosen}) >= 2),
        })
    assert len(specs) == n_samples, f"Could only sample {len(specs)}/{n_samples} synthetic tuples!"
    return specs


@torch.no_grad()
def compute_paired_synthetic_dataset(
    catalog: List[dict],
    micro: dict,
    probes: dict,
    probe: dict,
    phys: dict,
    bases: dict,
    eps0_s: float,
    n_train_per_blk: int = 256,
    n_hold_per_blk: int = 96,
) -> dict:
    """
    Construct executable Dirichlet mixtures of same-block real G1 factors:
      - `synth_train`: 256/blk = 2,048 mixtures, fingerprinted on stratified 64-img/task subsets of train_fp_a & train_fp_b
      - `synth_holdout`: 96/blk = 768 disjoint-tuple mixtures, fingerprinted on val_b_fp (64/task) & blind audit3_int (64/task)
    """
    t0 = time.time()
    tok_sub_42 = probes["tok_sub_indices"]
    tok_42_orig = probes["tok_84_orig_indices"][tok_sub_42]
    mu_in, sd_in, p_in = bases["mu_in"].to(DEVICE), bases["sd_in"].to(DEVICE), bases["P_in"].to(DEVICE)
    mu_b4, sd_b4, p_ctx = bases["mu_b4"].to(DEVICE), bases["sd_b4"].to(DEVICE), bases["P_ctx"].to(DEVICE)
    u_out = bases["U_out"].to(DEVICE)
    tri_r, tri_c = torch.triu_indices(64, 64, offset=0, device=DEVICE)

    view_sel = {
        "train_a": _pick_stratified_sub_positions(probes["splits"]["train_fp_a"], seed=101, per_task=64),
        "train_b": _pick_stratified_sub_positions(probes["splits"]["train_fp_b"], seed=201, per_task=64),
        "val_64": _pick_stratified_sub_positions(probes["splits"]["val_b_fp"], seed=301, per_task=64),
        "aud_64": _pick_stratified_sub_positions(probes["splits"]["audit3_int"], seed=None, per_task=64),
    }

    split_key_map = {"train_a": "train_fp_a", "train_b": "train_fp_b", "val_64": "val_b_fp", "aud_64": "audit3_int"}
    hb4_tilde_v, phi_ctx_v = {}, {}
    for vname, sname in split_key_map.items():
        meta = probes["splits"][sname]
        sel = view_sel[vname]
        n_tok = len(sel) * len(tok_sub_42)
        g_sel = meta["global_indices"][sel]
        hb4_flat = probe["hb4"][tok_42_orig][:, g_sel].permute(1, 0, 2).reshape(n_tok, 768).float().to(DEVICE)
        ht = (hb4_flat - mu_b4) / sd_b4
        hb4_tilde_v[vname] = ht
        phi_ctx_v[vname] = F.silu(ht @ p_ctx)

    train_specs_by_b, hold_specs_by_b = {}, {}
    train_alphas_by_b, hold_alphas_by_b = {}, {}
    for b in BLOCKS_8:
        fids_b = micro["fids_by_block"][b]
        alpha_t = micro["alpha_true_by_block"][b]
        tr_sp = _sample_dirichlet_tuples(fids_b, catalog, n_train_per_blk, seed=2026 + b)
        forbidden = {sp["fids"] for sp in tr_sp}
        ho_sp = _sample_dirichlet_tuples(fids_b, catalog, n_hold_per_blk, seed=9026 + b, forbidden_tuples=forbidden)
        assert forbidden.isdisjoint({sp["fids"] for sp in ho_sp})
        train_specs_by_b[b] = tr_sp
        hold_specs_by_b[b] = ho_sp

        # Exact target vectors in non-negative micro-basis
        _, _ = len(tr_sp), len(ho_sp)
        m_l = micro["basis_by_block"][b]["m_l"]
        a_tr = torch.zeros((n_train_per_blk, m_l), dtype=torch.float32)
        for i_s, sp in enumerate(tr_sp):
            for f_id, w_v in zip(sp["fids"], sp["weights"]):
                _, pos = micro["fid_to_blk_pos"][f_id]
                a_tr[i_s] += float(w_v) * alpha_t[pos]
        a_ho = torch.zeros((n_hold_per_blk, m_l), dtype=torch.float32)
        for i_s, sp in enumerate(ho_sp):
            for f_id, w_v in zip(sp["fids"], sp["weights"]):
                _, pos = micro["fid_to_blk_pos"][f_id]
                a_ho[i_s] += float(w_v) * alpha_t[pos]
        train_alphas_by_b[b] = a_tr
        hold_alphas_by_b[b] = a_ho

    # Allocate compact tensors per split
    n_tr_tot = len(BLOCKS_8) * n_train_per_blk
    n_ho_tot = len(BLOCKS_8) * n_hold_per_blk
    synth_tr = {
        "x_even_A": torch.empty((n_tr_tot, 5155), dtype=torch.float32),
        "s_hat_A": torch.empty((n_tr_tot, 128, 768), dtype=torch.float32),
        "x_even_B": torch.empty((n_tr_tot, 5155), dtype=torch.float32),
        "s_hat_B": torch.empty((n_tr_tot, 128, 768), dtype=torch.float32),
        "blocks": [],
        "is_cross_task": [],
        "alphas_by_block": train_alphas_by_b,
        "specs_by_block": train_specs_by_b,
    }
    synth_ho = {
        "x_even_val": torch.empty((n_ho_tot, 5155), dtype=torch.float32),
        "s_hat_val": torch.empty((n_ho_tot, 128, 768), dtype=torch.float32),
        "x_even_aud": torch.empty((n_ho_tot, 5155), dtype=torch.float32),
        "s_hat_aud": torch.empty((n_ho_tot, 128, 768), dtype=torch.float32),
        "blocks": [],
        "is_cross_task": [],
        "alphas_by_block": hold_alphas_by_b,
        "specs_by_block": hold_specs_by_b,
    }
    for b in BLOCKS_8:
        for sp in train_specs_by_b[b]:
            synth_tr["blocks"].append(b)
            synth_tr["is_cross_task"].append(sp["is_cross_task"])
        for sp in hold_specs_by_b[b]:
            synth_ho["blocks"].append(b)
            synth_ho["is_cross_task"].append(sp["is_cross_task"])

    # Compute exact RW mixture fingerprints per block & split
    for b_idx, b in enumerate(BLOCKS_8):
        fids_b = micro["fids_by_block"][b]
        for vname, sname in split_key_map.items():
            meta = probes["splits"][sname]
            sel = view_sel[vname]
            n_img = len(sel)
            n_sub = int(len(tok_sub_42))
            n_tok = n_img * n_sub
            h_l = meta["h"][b][sel][:, tok_sub_42, :].reshape(n_tok, 768).float().to(DEVICE)
            h_tilde = (h_l - mu_in) / sd_in
            phi = torch.cat((F.silu(h_tilde @ p_in), phi_ctx_v[vname]), dim=1)

            # Precompute real factor outputs Y_pos [len(fids_b), n_tok, 768] in GPU FP32 (~1.3 GB)
            af_t = {t: activate_phys(h_l, phys["thetas"][(b, t)].to(DEVICE)) for t in range(3)}
            y_bank = torch.empty((len(fids_b), n_tok, 768), device=DEVICE, dtype=torch.float32)
            for pos, fid in enumerate(fids_b):
                it = catalog[fid]
                th = phys["thetas"][(b, it["task_idx"])].to(DEVICE)
                pids = it["prim_ids"].to(DEVICE)
                pw = it["prim_weights"].to(DEVICE) * float(it["gamma"])
                y_bank[pos] = (af_t[it["task_idx"]][:, pids] * pw[None, :]) @ th[pids, 770:]
            del af_t

            if vname in ("train_a", "train_b"):
                specs = train_specs_by_b[b]
                out_d = synth_tr
                k_x = "x_even_A" if vname == "train_a" else "x_even_B"
                k_s = "s_hat_A" if vname == "train_a" else "s_hat_B"
                off = b_idx * n_train_per_blk
            else:
                specs = hold_specs_by_b[b]
                out_d = synth_ho
                k_x = "x_even_val" if vname == "val_64" else "x_even_aud"
                k_s = "s_hat_val" if vname == "val_64" else "s_hat_aud"
                off = b_idx * n_hold_per_blk

            for i_s, sp in enumerate(specs):
                y_mix = torch.zeros((n_tok, 768), device=DEVICE, dtype=torch.float32)
                for f_id, w_v in zip(sp["fids"], sp["weights"]):
                    _, pos = micro["fid_to_blk_pos"][f_id]
                    y_mix.add_(y_bank[pos], alpha=float(w_v))
                xe, sh = _fingerprint_from_y(y_mix, h_tilde, hb4_tilde_v[vname], phi, u_out, tri_r, tri_c, n_img, n_sub, eps0_s)
                out_d[k_x][off + i_s] = xe
                out_d[k_s][off + i_s] = sh
            del y_bank
            torch.cuda.empty_cache()

    print(
        f"[V8.3 Step 1] Built paired Dirichlet synthetic datasets (train={n_tr_tot}x2, holdout={n_ho_tot}x2) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return {"synth_train": synth_tr, "synth_holdout": synth_ho}


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    check_disk_budget("/root/autodl-tmp")
    free_tmp = check_disk_budget("/tmp")
    print(f"[V8.3 Step 1] Free disk on /tmp = {free_tmp:.2f} GiB", flush=True)

    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    g1_rep = json.loads((B512_REPORTS_DIR / "g1_factor_discovery_b5_b12_report.json").read_text())
    g1_ckpt = torch.load(B512_ARTIFACTS_DIR / "g1_factors_b5_b12.pt", map_location="cpu", weights_only=False)
    g2_ckpt = torch.load(B512_ARTIFACTS_DIR / "g2_space_models_b5_b12.pt", map_location="cpu", weights_only=False)

    phys = torch.load(B512_CACHE_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    v71_sha = sup.sha256_file(V71_CACHE_PATH)
    assert_upstream_provenance(g1_rep, manifest["manifest_sha256"], v71_sha, "g1_factor_discovery_b5_b12_report")

    isolation = verify_four_way_split_isolation(probe, probes)
    print(f"[V8.3 Step 1] Split isolation verified: {isolation['all_7_raw_split_pairs_disjoint']} pairs disjoint; test_loads={isolation['test_dataset_loads']}", flush=True)

    catalog = build_active_factor_catalog_b5_b12(g1_ckpt)
    eps0_rms = float(g1_ckpt["eps0_rms"])
    eps0_s = float(g2_ckpt["eps0_s"])
    bases = g2_ckpt["bases"]

    # 1) Exact sign/scale-aligned micro-basis & full-token Gram matrices
    mb_cache = V83_CACHE_DIR / "v83_micro_and_grams.pt"
    if mb_cache.exists():
        mb_pack = torch.load(mb_cache, map_location="cpu", weights_only=False)
        micro, grams, exactness = mb_pack["micro"], mb_pack["grams"], mb_pack["exactness"]
    else:
        micro = build_exact_v83_microbasis(catalog, probes, phys, sub_per_factor=3, seed=2026)
        grams, exactness = verify_exactness_and_compute_grams(micro, catalog, probes, phys)
        atomic_save(
            {"catalog": catalog, "micro": micro, "grams": grams, "exactness": exactness, "eps0_rms": eps0_rms, "eps0_s": eps0_s},
            mb_cache,
        )

    # 2) Multi-view real subviews + paired Dirichlet synthetic dataset
    ds_cache = V83_CACHE_DIR / "v83_paired_dataset.pt"
    if ds_cache.exists():
        ds_pack = torch.load(ds_cache, map_location="cpu", weights_only=False)
        real_subviews = ds_pack["real_subviews"]
        synth_pack = {"synth_train": ds_pack["synth_train"], "synth_holdout": ds_pack["synth_holdout"]}
    else:
        real_subviews = {}
        for v_i, sd_a in enumerate((101, 102, 103, 104)):
            real_subviews[f"A_sub{v_i}"] = compute_real_subview_fingerprints(
                "train_fp_a", _pick_stratified_sub_positions(probes["splits"]["train_fp_a"], seed=sd_a, per_task=64),
                catalog, probes, probe, phys, bases, eps0_s,
            )
            print(f"  [Real Subview A_sub{v_i}] computed.", flush=True)
        for v_i, sd_b in enumerate((201, 202, 203, 204)):
            real_subviews[f"B_sub{v_i}"] = compute_real_subview_fingerprints(
                "train_fp_b", _pick_stratified_sub_positions(probes["splits"]["train_fp_b"], seed=sd_b, per_task=64),
                catalog, probes, probe, phys, bases, eps0_s,
            )
            print(f"  [Real Subview B_sub{v_i}] computed.", flush=True)
        real_subviews["val_64"] = compute_real_subview_fingerprints(
            "val_b_fp", _pick_stratified_sub_positions(probes["splits"]["val_b_fp"], seed=301, per_task=64),
            catalog, probes, probe, phys, bases, eps0_s,
        )
        synth_pack = compute_paired_synthetic_dataset(catalog, micro, probes, probe, phys, bases, eps0_s)
        atomic_save({"real_subviews": real_subviews, **synth_pack}, ds_cache)

    prov = compute_transitive_stage_provenance(
        "Step1_V83_Exact_MicroBasis_And_Paired_Dataset",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"], "g1_upstream_H_unified": g1_rep["provenance"]["H_unified"]},
        config_obj={"sub_per_factor": 3, "prune_eps": 1e-12, "n_real_subviews": 9, "n_synth_train": 2048, "n_synth_holdout": 768},
    )

    rep = {
        "blocks_covered": list(BLOCKS_8),
        "n_active_factors": len(catalog),
        "data_split_isolation": isolation,
        "gamma_stats_across_1348_factors": micro["gamma_stats"],
        "micro_basis_overlap_stats": micro["overlap_stats"],
        "exact_execution_verification": exactness,
        "paired_dataset_summary": {
            "real_anchor_train_views": ["train_fp_a(128/t)", "train_fp_b(128/t)", "A_sub0..3(64/t)", "B_sub0..3(64/t)"],
            "real_val_views": ["val_b_fp(128/t)", "val_64(64/t)"],
            "real_blind_audit_view": "audit3_int(64/t)",
            "synth_train_total": len(synth_pack["synth_train"]["blocks"]),
            "synth_holdout_total": len(synth_pack["synth_holdout"]["blocks"]),
            "synth_holdout_cross_task_count": int(sum(synth_pack["synth_holdout"]["is_cross_task"])),
            "synth_holdout_intra_task_count": int(len(synth_pack["synth_holdout"]["is_cross_task"]) - sum(synth_pack["synth_holdout"]["is_cross_task"])),
        },
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(rep, REPORTS_DIR / "step1_v83_microbasis_dataset_report.json")
    print(f"[V8.3 Step 1] COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
