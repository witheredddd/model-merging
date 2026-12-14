"""Experiment B: Strictly Intra-Task Hyperbolic Capability Hierarchy Diagnosis, Emergence & Blind Causal Verification.

Strictly freezes ALL historical codebases (`stage2_v80`, `stage2_slim`, `stage2_final`, `stage2_b5_b12`,
`stage2_pre_ec`, `stage2_v83`, `stage2_v83_diag`, `stage2_v84`, `stage3_b5_sparse_recovery`).
Strictly intra-task (`MNIST`, `Cars`, `DTD` analyzed independently, zero cross-task edges).
Zero Layer-ID, zero Task-ID, zero Depth-ID, and ZERO artificial `r_child > r_parent` forcing on symmetric models.
Zero `test_dataset` loads (`test_dataset_loads == 0`).
"""
import copy
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import stats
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
from stage2_b5_b12 import ARTIFACTS_DIR as B512_ARTIFACTS_DIR, REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.p4_region_jacobian_native_audit import gram_fvu, log_origin_smooth
from stage2_exp_b_hierarchy import ARTIFACTS_DIR, REPORTS_DIR
from stage2_pre_ec.provenance_v82 import (
    check_disk_budget,
    compute_transitive_stage_provenance,
    verify_four_way_split_isolation,
)
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import euclidean_dist_sq, euclidean_dist_sq_matrix, exp_origin, lorentz_dist_sq, lorentz_dist_sq_matrix
from stage2_v80.data_splits import DEVICE, TASKS, V71_CACHE_PATH, atomic_json, atomic_save, load_experts, load_v71_probe
from stage2_v83 import ARTIFACTS_DIR as V83_ARTIFACTS_DIR, B512_CACHE_DIR, BLOCKS_8, V83_CACHE_DIR
from stage2_v83.step1_v83_microbasis_and_dataset import collapse_alpha_to_unique_rw_slots
from stage2_v83.step2_v83_direct_upper_bound import evaluate_physical_rw_fvu
from stage2_v83.step3_v83_g2_flow_and_decoder import V83FactorEncoder, transport_y_to_hln2
from stage2_v83.step4_v83_blind_audit_and_73_families import evaluate_full_clip_rw_tasks
from stage2_v84 import V84_ARTIFACTS_DIR
from stage2_v84.step1_v84_region_decoder_train import EXPECTED_V83_H_UNIFIED, V84RegionDecoder, realize_alpha


def _spearman_val(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    r, _ = stats.spearmanr(x, y)
    return float(r) if np.isfinite(r) else 0.0


def _fast_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    neg_s = np.sort(neg)
    lo = np.searchsorted(neg_s, pos, side="left")
    hi = np.searchsorted(neg_s, pos, side="right")
    return float((0.5 * (lo + hi)).sum() / (float(len(pos)) * float(len(neg))))


def _lorentz_pairwise_dist(z: torch.Tensor) -> torch.Tensor:
    d_sq = lorentz_dist_sq_matrix(z, z).clamp_min(1e-8)
    d = d_sq.sqrt()
    eye = torch.eye(z.shape[0], device=z.device, dtype=torch.bool)
    return d.masked_fill(eye, 0.0)


def _euclid_pairwise_dist(z: torch.Tensor) -> torch.Tensor:
    d_sq = euclidean_dist_sq_matrix(z, z).clamp_min(1e-8)
    d = d_sq.sqrt()
    eye = torch.eye(z.shape[0], device=z.device, dtype=torch.bool)
    return d.masked_fill(eye, 0.0)


def _model_dist_matrix(z: torch.Tensor, geometry: str) -> torch.Tensor:
    return _lorentz_pairwise_dist(z) if geometry == "lorentz" else _euclid_pairwise_dist(z)


# ---------------------------------------------------------------------------
# Section 1: Own-Task Trajectory Factor Trigger, Write-Gram & Transport Extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_intra_task_split_features(
    split_name: str,
    wrapper: sup.FrozenCLIPMLPWrapper,
    experts: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    catalog: List[dict],
    trans_params: Optional[List[dict]] = None,
    with_transport: bool = False,
) -> Dict[int, dict]:
    """Compute exact full-197-token own-trajectory factor energy, active indicators & Write Grams."""
    t0 = time.time()
    meta = probes["splits"][split_name]
    gidx_all = meta["global_indices"]
    tids_all = meta["task_ids"]
    lbls_all = meta["labels"]

    by_tb: Dict[Tuple[int, int], List[dict]] = {}
    for it in catalog:
        by_tb.setdefault((it["task_idx"], it["block"]), []).append(it)

    out_by_t: Dict[int, dict] = {}
    for t_idx in range(3):
        sel_t = torch.where(tids_all == t_idx)[0]
        g_t = gidx_all[sel_t]
        lbl_t = lbls_all[sel_t]
        n_img = int(g_t.numel())
        n_tok = n_img * 197

        fids_t = sorted([it["fid"] for it in catalog if it["task_idx"] == t_idx])
        fid_to_pos_t = {fid: p for p, fid in enumerate(fids_t)}
        n_f_t = len(fids_t)

        # Accumulate full-token energy norms and normalized Write Grams per factor
        img_energy = torch.zeros((n_f_t, n_img), dtype=torch.float32)
        tok_energy = torch.zeros((n_f_t, n_tok), dtype=torch.float32)
        write_gram_vecs: Dict[int, torch.Tensor] = {}  # block -> [n_fb, D*D] or reduced SVD? Let's keep exact 768x768 flat in FP16!
        # Wait: exact G_u = Y_u^T Y_u is 768x768; across all blocks per task we compute intra-block gram cosine directly!
        gram_cos_by_blk: Dict[int, np.ndarray] = {}
        # Physical cross-layer sensitivity matrix [n_f_t, n_f_t] initialized to 0 (computed on train_fp_a when with_transport=True)
        cross_sens = np.zeros((n_f_t, n_f_t), dtype=np.float32) if with_transport else None

        # Collect trajectories per chunk
        h_by_b: Dict[int, List[torch.Tensor]] = {b: [] for b in BLOCKS_8}
        h_cf_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8) - 1)}
        attn_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8) - 1)}
        std1_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8) - 1)}
        std2_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8) - 1)}

        for p0 in range(0, n_img, 32):
            p1 = min(n_img, p0 + 32)
            hb4_b = probe["hb4"][:, g_t[p0:p1]].to(DEVICE)
            tr = run_expert_trajectories(
                wrapper, hb4_b, experts,
                return_counterfactual=with_transport,
                return_attn=with_transport,
            )
            for l_idx, b in enumerate(BLOCKS_8):
                h_by_b[b].append(tr["h_ln2"][l_idx][t_idx].cpu())
                if with_transport and l_idx < len(BLOCKS_8) - 1:
                    h_cf_by_l[l_idx].append(tr["h_cf_next"][l_idx][t_idx].cpu())
                    attn_by_l[l_idx].append(tr["attn_w"][l_idx][t_idx].cpu())
                    std1_by_l[l_idx].append(tr["std_ln1"][l_idx][t_idx].cpu())
                    std2_by_l[l_idx].append(tr["std_ln2"][l_idx][t_idx].cpu())
            del hb4_b, tr

        h_full_b = {b: torch.cat(h_by_b[b], dim=0) for b in BLOCKS_8}  # [n_img, 197, 768] CPU
        del h_by_b

        for b in BLOCKS_8:
            items_tb = by_tb.get((t_idx, b), [])
            if not items_tb:
                continue
            hb = h_full_b[b].reshape(-1, 768).to(DEVICE).float()
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            af = activate_phys(hb, th)
            g_flat_list = []
            for it in items_tb:
                pos = fid_to_pos_t[it["fid"]]
                pids = it["prim_ids"].to(DEVICE)
                pw = it["prim_weights"].to(DEVICE) * float(it["gamma"])
                y_f = (af[:, pids] * pw[None, :]) @ th[pids, 770:]  # [n_tok, 768]
                en = y_f.norm(dim=1)
                tok_energy[pos] = en.cpu()
                img_energy[pos] = en.view(n_img, 197).mean(dim=1).cpu()
                g_u = (y_f.T @ y_f).reshape(-1)
                g_flat_list.append(g_u / g_u.norm().clamp_min(1e-12))
            g_mat = torch.stack(g_flat_list, dim=0)
            gram_cos_by_blk[b] = (g_mat @ g_mat.T).clamp(0.0, 1.0).cpu().numpy()
            del hb, af, g_mat, g_flat_list

        # Active threshold: e_f(h) > 0.15 * rms_pos(e_f), plus breadth f = P(I_f == 1)
        act_mask = torch.zeros((n_f_t, n_tok), dtype=torch.bool)
        breadth = np.zeros(n_f_t, dtype=np.float32)
        for p in range(n_f_t):
            e = tok_energy[p]
            nz = e > 1e-6
            if int(nz.sum().item()) > 0:
                rms_p = float(e[nz].square().mean().sqrt().item())
                m_p = e > (0.15 * rms_p)
                act_mask[p] = m_p
                breadth[p] = float(m_p.float().mean().item())

        # Cross-layer physical transport sensitivity (for l_u < l_v <= l_u + 2) on train_fp_a (mini-batched for <=4 GiB VRAM)
        if with_transport and trans_params is not None:
            v_vis = wrapper.visual
            blocks = wrapper.block_indices
            dW1, db1 = experts["dW1"], experts["db1"]
            dW2, db2 = experts["dW2"], experts["db2"]

            cf_full = {l: torch.cat(h_cf_by_l[l], dim=0) for l in range(len(BLOCKS_8) - 1)}
            aw_full = {l: torch.cat(attn_by_l[l], dim=0) for l in range(len(BLOCKS_8) - 1)}
            s1_full = {l: torch.cat(std1_by_l[l], dim=0) for l in range(len(BLOCKS_8) - 1)}
            s2_full = {l: torch.cat(std2_by_l[l], dim=0) for l in range(len(BLOCKS_8) - 1)}
            del h_cf_by_l, attn_by_l, std1_by_l, std2_by_l

            dst_cache = {}
            den_vec = np.zeros(n_f_t, dtype=np.float64)
            for dst_l in range(1, len(BLOCKS_8)):
                dst_b = BLOCKS_8[dst_l]
                dst_items = by_tb.get((t_idx, dst_b), [])
                if not dst_items:
                    continue
                th_d = phys["thetas"][(dst_b, t_idx)].to(DEVICE)
                dh_all = (h_full_b[dst_b].reshape(-1, 768) - cf_full[dst_l - 1].reshape(-1, 768)).float()
                kept_vf = []
                for vf in dst_items:
                    v_pos = fid_to_pos_t[vf["fid"]]
                    if breadth[v_pos] < 0.005:
                        continue
                    pids_v = vf["prim_ids"].to(DEVICE)
                    pw_v = (vf["prim_weights"].to(DEVICE) * float(vf["gamma"])).abs() * th_d[pids_v, 770:].norm(dim=1)
                    if len(pids_v) > 24:
                        top24 = torch.topk(pw_v, 24).indices
                        pids_v = pids_v[top24]
                        pw_v = pw_v[top24]
                    r_v = th_d[pids_v, :768]
                    m_v_cpu = act_mask[v_pos].float()
                    den_v = 0.0
                    for t0_d in range(0, n_tok, 4096):
                        t1_d = min(n_tok, t0_d + 4096)
                        dpre_c = F.linear(dh_all[t0_d:t1_d].to(DEVICE), r_v) * pw_v[None, :] * m_v_cpu[t0_d:t1_d].to(DEVICE)[:, None]
                        den_v += float(dpre_c.square().sum().item())
                    den_vec[v_pos] = max(den_v, 1e-8)
                    kept_vf.append((v_pos, r_v, pw_v))
                dst_cache[dst_l] = kept_vf
                del th_d, dh_all

            num_mat_gpu = torch.zeros((n_f_t, n_f_t), device=DEVICE, dtype=torch.float64)

            def _accum_transport_num(src_items: List[dict], t_y_chunk: torch.Tensor, dst_l: int, tok0: int, tok1: int) -> None:
                kept_vf = dst_cache.get(dst_l, [])
                if not kept_vf:
                    return
                c_s = len(src_items)
                u_pos_all = torch.tensor([fid_to_pos_t[uf["fid"]] for uf in src_items], device=DEVICE, dtype=torch.long)
                for v_pos, r_v, pw_v in kept_vf:
                    m_v = act_mask[v_pos, tok0:tok1].to(DEVICE).float()[:, None]
                    for u0 in range(0, c_s, 8):
                        u1 = min(c_s, u0 + 8)
                        ty_sub = t_y_chunk[:, u0:u1, :]
                        dpre_u = torch.einsum("ncd,qd->ncq", ty_sub, r_v) * pw_v[None, None, :] * m_v.unsqueeze(1)
                        nsum_vec = dpre_u.square().sum(dim=(0, 2)).double()
                        num_mat_gpu[u_pos_all[u0:u1], v_pos] += nsum_vec

            img_bs = 16
            for l_u in range(len(BLOCKS_8) - 1):
                src_b = BLOCKS_8[l_u]
                src_items = by_tb.get((t_idx, src_b), [])
                if not src_items:
                    continue
                tp1 = trans_params[l_u]
                th_u = phys["thetas"][(src_b, t_idx)].to(DEVICE)

                has_2hop = (l_u + 2 < len(BLOCKS_8)) and bool(dst_cache.get(l_u + 2))
                if has_2hop:
                    blk_mid = v_vis.transformer.resblocks[blocks[l_u + 1]]
                    mlp_mid = blk_mid.mlp
                    w1_m = (mlp_mid.c_fc.weight.float() + dW1[t_idx, l_u + 1].to(DEVICE).float())
                    b1_m = (mlp_mid.c_fc.bias.float() + db1[t_idx, l_u + 1].to(DEVICE).float())
                    w2_m = (mlp_mid.c_proj.weight.float() + dW2[t_idx, l_u + 1].to(DEVICE).float())
                    ls2_m = blk_mid.ls_2.gamma.detach().float().to(DEVICE) if hasattr(blk_mid.ls_2, "gamma") else 1.0
                    tp2 = trans_params[l_u + 1]

                for p0 in range(0, n_img, img_bs):
                    p1 = min(n_img, p0 + img_bs)
                    b_cur = p1 - p0
                    tok0, tok1 = p0 * 197, p1 * 197
                    h_u_c = h_full_b[src_b][p0:p1].reshape(-1, 768).to(DEVICE).float()
                    af_u = activate_phys(h_u_c, th_u)
                    y_src = torch.empty((b_cur, 197, len(src_items), 768), device=DEVICE, dtype=torch.float32)
                    for ui, uf in enumerate(src_items):
                        pids = uf["prim_ids"].to(DEVICE)
                        pw = uf["prim_weights"].to(DEVICE) * float(uf["gamma"])
                        y_src[:, :, ui, :] = ((af_u[:, pids] * pw[None, :]) @ th_u[pids, 770:]).view(b_cur, 197, 768)
                    del af_u, h_u_c
                    t_y_1 = transport_y_to_hln2(
                        y_src,
                        aw_full[l_u][p0:p1].to(DEVICE),
                        s1_full[l_u][p0:p1].to(DEVICE),
                        s2_full[l_u][p0:p1].to(DEVICE),
                        tp1["ln1_w"], tp1["ov_h"], tp1["ls1_w"], tp1["ln2_w"], chunk_c=4,
                    )
                    _accum_transport_num(src_items, t_y_1, l_u + 1, tok0, tok1)

                    if has_2hop:
                        h_mid_c = h_full_b[BLOCKS_8[l_u + 1]][p0:p1].reshape(-1, 768).to(DEVICE).float()
                        u_mid = F.linear(h_mid_c, w1_m, b1_m)
                        sig_m = torch.sigmoid(1.702 * u_mid)
                        g_prime = sig_m * (1.0 + 1.702 * u_mid * (1.0 - sig_m))
                        y_src2 = t_y_1.view(b_cur, 197, len(src_items), 768).clone()
                        for u0 in range(0, len(src_items), 8):
                            u1 = min(len(src_items), u0 + 8)
                            ty_c = t_y_1[:, u0:u1, :]
                            dh_fc = torch.einsum("ncd,md->ncm", ty_c, w1_m) * g_prime.unsqueeze(1)
                            dy_mlp = torch.einsum("ncm,dm->ncd", dh_fc, w2_m) * ls2_m
                            y_src2[:, :, u0:u1, :] = y_src2[:, :, u0:u1, :] + dy_mlp.view(b_cur, 197, u1 - u0, 768)
                        t_y_2 = transport_y_to_hln2(
                            y_src2,
                            aw_full[l_u + 1][p0:p1].to(DEVICE),
                            s1_full[l_u + 1][p0:p1].to(DEVICE),
                            s2_full[l_u + 1][p0:p1].to(DEVICE),
                            tp2["ln1_w"], tp2["ov_h"], tp2["ls1_w"], tp2["ln2_w"], chunk_c=4,
                        )
                        _accum_transport_num(src_items, t_y_2, l_u + 2, tok0, tok1)
                        del h_mid_c, u_mid, sig_m, g_prime, y_src2, t_y_2
                    del y_src, t_y_1
                    torch.cuda.empty_cache()

            num_mat = num_mat_gpu.cpu().numpy()
            nz_den = den_vec > 0.0
            cross_sens[:, nz_den] = np.sqrt(np.maximum(num_mat[:, nz_den] / den_vec[None, nz_den], 0.0)).astype(np.float32)
            del cf_full, aw_full, s1_full, s2_full, dst_cache, num_mat_gpu

        del h_full_b
        torch.cuda.empty_cache()

        out_by_t[t_idx] = {
            "fids": fids_t,
            "fid_to_pos": fid_to_pos_t,
            "act_mask": act_mask,        # [n_f_t, n_tok] bool on CPU
            "breadth": breadth,          # [n_f_t] float32 numpy
            "img_energy": img_energy,    # [n_f_t, n_img]
            "labels": lbl_t.cpu(),       # [n_img]
            "gram_cos_by_blk": gram_cos_by_blk,
            "cross_sens": cross_sens,
        }

    print(f"[ExpB Features] {split_name} (with_transport={with_transport}) built in {time.time()-t0:.1f}s", flush=True)
    return out_by_t


# ---------------------------------------------------------------------------
# Dual-View Hierarchy Discovery, Hasse Transitive Reduction & V8.4 Diagnosis
# ---------------------------------------------------------------------------

def _containment_stats_for_task(feat: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact P(u | v) matrix [N_f_t, N_f_t] and Lift(u | v) = P(u|v)/f_u."""
    m = feat["act_mask"].to(DEVICE).float()  # [N_f_t, n_tok]
    n_tok = float(m.shape[1])
    cnt = m.sum(dim=1).clamp_min(1.0)        # [N_f_t]
    inter = m @ m.T                          # [N_f_t, N_f_t], (u, v) = |I_u & I_v|
    contain = (inter / cnt.unsqueeze(0)).cpu().numpy()  # P(u=1 | v=1) at entry [u, v]
    f = (cnt / n_tok).cpu().numpy()
    lift = contain / np.maximum(f[:, None], 1e-6)
    return contain, lift


def _compute_gromov_delta(dist_mat: np.ndarray, n_samples: int = 5000, seed: int = 2026) -> dict:
    """Empirical 4-point Gromov delta_hyperbolicity normalized by graph diameter."""
    n = int(dist_mat.shape[0])
    if n < 4:
        return {"delta_mean": 0.0, "delta_p90": 0.0, "diam": 0.0, "delta_rel_mean": 0.0, "delta_rel_p90": 0.0}
    diam = float(dist_mat.max())
    if diam < 1e-8:
        return {"delta_mean": 0.0, "delta_p90": 0.0, "diam": 0.0, "delta_rel_mean": 0.0, "delta_rel_p90": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_samples, 4))
    deltas = np.empty(n_samples, dtype=np.float64)
    for k in range(n_samples):
        a, b, c, d = idx[k]
        s = sorted([
            dist_mat[a, b] + dist_mat[c, d],
            dist_mat[a, c] + dist_mat[b, d],
            dist_mat[a, d] + dist_mat[b, c],
        ])
        deltas[k] = 0.5 * (s[2] - s[1])
    dm = float(deltas.mean())
    dp90 = float(np.quantile(deltas, 0.90))
    return {
        "delta_mean": round(dm, 4),
        "delta_p90": round(dp90, 4),
        "diam": round(diam, 4),
        "delta_rel_mean": round(2.0 * dm / diam, 4),
        "delta_rel_p90": round(2.0 * dp90 / diam, 4),
    }


def discover_dual_view_intra_task_hierarchies(
    feat_A: Dict[int, dict],
    feat_B: Dict[int, dict],
    feat_val: Dict[int, dict],
    catalog: List[dict],
    fp_ab: dict,
    comp_a_v83: dict,
) -> dict:
    """Discover dual-view verified intra-task Parent -> Child hierarchies & diagnose V8.4 flattening."""
    hier_by_t = {}
    v84_diag_by_t = {}

    # Also compute exact V8.4 symmetric intra-layer cosine matrix and TAU_A=0.08 slate weights for diagnosis
    s_tot_v84 = ((comp_a_v83["s_resp"] + comp_a_v83["s_act"] + comp_a_v83["s_write"]) / 3.0).numpy()

    for t_idx, task in enumerate(TASKS):
        fA, fB, fV = feat_A[t_idx], feat_B[t_idx], feat_val[t_idx]
        fids = fA["fids"]
        n_ft = len(fids)
        layers_t = np.array([catalog[f]["layer"] for f in fids], dtype=np.int64)
        blocks_t = np.array([catalog[f]["block"] for f in fids], dtype=np.int64)

        contA, liftA = _containment_stats_for_task(fA)
        contB, liftB = _containment_stats_for_task(fB)
        bA, bB = fA["breadth"], fB["breadth"]
        live_t = (bA >= 0.005) & (bA <= 0.85) & (bB >= 0.005) & (bB <= 0.85)

        # Map within-block positions for intra-layer write-Gram cosine check
        pos_in_blk = {}
        blk_cnt = {}
        for p, fid in enumerate(fids):
            bk = catalog[fid]["block"]
            pos_in_blk[p] = blk_cnt.get(bk, 0)
            blk_cnt[bk] = pos_in_blk[p] + 1

        # Evaluate raw verified Parent -> Child edges (u -> v)
        def _collect_edges(c_min: float, ratio_min: float, asym_min: float, lift_min: float, sens_min: float, gram_min: float) -> List[dict]:
            edges = []
            for u in range(n_ft):
                if not live_t[u]:
                    continue
                lu, bu = int(layers_t[u]), int(blocks_t[u])
                for v in range(n_ft):
                    if u == v or not live_t[v]:
                        continue
                    lv, bv = int(layers_t[v]), int(blocks_t[v])
                    if not (lu <= lv <= lu + 2):
                        continue
                    # Strict breadth hierarchy so edges are GUARANTEED acyclic (f_u >= ratio_min * f_v)
                    rA = float(bA[u] / max(bA[v], 1e-8))
                    rB = float(bB[u] / max(bB[v], 1e-8))
                    if min(rA, rB) < ratio_min:
                        continue
                    cuA, cvA = float(contA[u, v]), float(contA[v, u])
                    cuB, cvB = float(contB[u, v]), float(contB[v, u])
                    if min(cuA, cuB) < c_min:
                        continue
                    if min(cuA - cvA, cuB - cvB) < asym_min:
                        continue
                    lA, lB = float(liftA[u, v]), float(liftB[u, v])
                    if min(lA, lB) < lift_min:
                        continue

                    if lu == lv:
                        iu, iv = pos_in_blk[u], pos_in_blk[v]
                        gc_A = float(fA["gram_cos_by_blk"][bu][iu, iv])
                        gc_B = float(fB["gram_cos_by_blk"][bu][iu, iv])
                        coup = min(gc_A, gc_B)
                        if coup < gram_min:
                            continue
                    else:
                        coup = float(fA["cross_sens"][u, v])
                        if coup < sens_min:
                            continue

                    c_min_v = min(cuA, cuB)
                    r_geom = math.sqrt(rA * rB)
                    spec_score = c_min_v * ((1.0 / max(r_geom, 1.0)) ** 0.35) * (1.0 + coup)
                    edges.append({
                        "u_pos": u, "v_pos": v,
                        "u_fid": fids[u], "v_fid": fids[v],
                        "lu": lu, "lv": lv,
                        "contain_A": cuA, "contain_B": cuB,
                        "asym_A": cuA - cvA, "asym_B": cuB - cvB,
                        "lift_min": min(lA, lB),
                        "breadth_ratio_min": min(rA, rB),
                        "coupling": coup,
                        "spec_score": spec_score,
                    })
            return edges

        raw_strict = _collect_edges(0.72, 1.25, 0.12, 1.25, 0.05, 0.08)
        threshold_tier = "strict_0.72_1.25"
        crit_used = {
            "c_min": 0.72, "ratio_min": 1.25, "asym_min": 0.12, "lift_min": 1.25,
            "sens_min": 0.05, "gram_min": 0.08, "breadth_band": [0.005, 0.85], "max_layer_hop": 2,
            "spec_score_formula": "min(P_A(u|v),P_B(u|v)) * (1/sqrt(rA*rB))**0.35 * (1 + coupling)",
        }
        raw_edges = raw_strict
        if len(raw_edges) < 35:
            raw_edges = _collect_edges(0.65, 1.20, 0.10, 1.20, 0.03, 0.05)
            threshold_tier = "calibrated_0.65_1.20"
            crit_used.update({"c_min": 0.65, "ratio_min": 1.20, "asym_min": 0.10, "lift_min": 1.20, "sens_min": 0.03, "gram_min": 0.05})

        # Hasse transitive reduction: assign most specific immediate parent P*(v)
        cands_by_v: Dict[int, List[dict]] = {}
        for e in raw_edges:
            cands_by_v.setdefault(e["v_pos"], []).append(e)

        parent_of: Dict[int, int] = {}
        edge_of: Dict[int, dict] = {}
        children_of: Dict[int, List[int]] = {i: [] for i in range(n_ft)}
        for v_p, elist in cands_by_v.items():
            best_e = max(elist, key=lambda x: x["spec_score"])
            u_p = best_e["u_pos"]
            parent_of[v_p] = u_p
            edge_of[v_p] = best_e
            children_of[u_p].append(v_p)

        # Compute tree component IDs, depths, and shortest-path distance matrix
        hier_nodes = sorted(set(parent_of.keys()) | set(parent_of.values()))
        roots = [u for u in hier_nodes if u not in parent_of]
        depth = {}
        comp_id = {}
        for r_idx, root in enumerate(roots):
            q = deque([(root, 0)])
            while q:
                cur, d_c = q.popleft()
                depth[cur] = d_c
                comp_id[cur] = r_idx
                for ch in children_of[cur]:
                    q.append((ch, d_c + 1))

        # Exact shortest-path tree distance within each connected component + functional dissimilarity baseline
        dist_tree = np.full((n_ft, n_ft), np.inf, dtype=np.float64)
        for root_idx, root in enumerate(roots):
            members = [i for i, cid in comp_id.items() if cid == root_idx]
            for src_m in members:
                d_loc = {src_m: 0.0}
                dq = deque([src_m])
                while dq:
                    cur = dq.popleft()
                    nbrs = list(children_of[cur])
                    if cur in parent_of:
                        nbrs.append(parent_of[cur])
                    for nb in nbrs:
                        if nb not in d_loc:
                            d_loc[nb] = d_loc[cur] + 1.0
                            dq.append(nb)
                for dst_m, dv in d_loc.items():
                    dist_tree[src_m, dst_m] = dv

        # Build symmetric continuous hierarchy target distance D_hier[i, j]
        # Intra-tree edge scale = 0.65; cross-tree / non-tree nodes at 2.8 + 1.4*(1 - s_func)
        fids_arr = np.array(fids, dtype=np.int64)
        s_t = s_tot_v84[np.ix_(fids_arr, fids_arr)]
        d_func_t = np.clip(1.0 - s_t, 0.0, 2.0)
        d_hier = 2.8 + 1.4 * d_func_t
        in_same_tree = np.isfinite(dist_tree)
        d_hier[in_same_tree] = 0.65 * dist_tree[in_same_tree]
        np.fill_diagonal(d_hier, 0.0)

        # Compute empirical Gromov delta on tree edges (largest connected tree OR all hierarchy nodes)
        largest_comp = max(
            range(len(roots)),
            key=lambda r_i: sum(1 for v in comp_id.values() if v == r_i),
        ) if roots else -1
        l_mem = np.array([i for i, cid in comp_id.items() if cid == largest_comp], dtype=np.int64)
        gromov_largest = _compute_gromov_delta(dist_tree[np.ix_(l_mem, l_mem)]) if len(l_mem) >= 4 else {}
        gromov_raw_func = _compute_gromov_delta(d_func_t[np.ix_(hier_nodes, hier_nodes)]) if len(hier_nodes) >= 4 else {}
        gromov_all_hier = _compute_gromov_delta(d_hier[np.ix_(hier_nodes, hier_nodes)]) if len(hier_nodes) >= 4 else {}

        # Root-Cause Diagnosis: How V8.4's symmetric cosine + TAU_A=0.08 Slate-KL treated these exact (P, C) pairs
        v84_cos_pc = []
        v84_rank_in_layer = []
        v84_prob_tau08 = []
        v84_in_top12 = []
        v84_all3_rank_in_layer = []
        v84_all3_prob_tau08 = []
        v84_all3_in_top12 = []
        for v_p, u_p in parent_of.items():
            fv, fu = fids[v_p], fids[u_p]
            cos_pc = float(s_tot_v84[fv, fu])
            v84_cos_pc.append(cos_pc)
            if layers_t[v_p] == layers_t[u_p]:
                same_l = [p for p in range(n_ft) if layers_t[p] == layers_t[v_p] and p != v_p]
                if same_l:
                    sims = np.array([float(s_tot_v84[fv, fids[p]]) for p in same_l])
                    rk = int((sims > cos_pc).sum()) + 1
                    exps = np.exp((sims - sims.max()) / 0.08)
                    probs = exps / exps.sum()
                    u_loc = same_l.index(u_p)
                    v84_rank_in_layer.append(rk)
                    v84_prob_tau08.append(float(probs[u_loc]))
                    v84_in_top12.append(float(rk <= 12))
                all_same_l = [fid_o for fid_o, it in enumerate(catalog) if it["layer"] == int(layers_t[v_p]) and fid_o != fv]
                if all_same_l:
                    sims_a = np.array([float(s_tot_v84[fv, fid_o]) for fid_o in all_same_l])
                    rk_a = int((sims_a > cos_pc).sum()) + 1
                    exps_a = np.exp((sims_a - sims_a.max()) / 0.08)
                    probs_a = exps_a / exps_a.sum()
                    u_loc_a = all_same_l.index(fu)
                    v84_all3_rank_in_layer.append(rk_a)
                    v84_all3_prob_tau08.append(float(probs_a[u_loc_a]))
                    v84_all3_in_top12.append(float(rk_a <= 12))

        branch_parents = [u for u in hier_nodes if len(children_of[u]) >= 2]
        branch3_parents = [u for u in hier_nodes if len(children_of[u]) >= 3]
        sibling_pairs = []
        for u in branch_parents:
            ch = sorted(children_of[u])
            for i in range(len(ch)):
                for j in range(i + 1, len(ch)):
                    sibling_pairs.append((u, ch[i], ch[j]))

        hier_by_t[t_idx] = {
            "task": task,
            "fids": fids,
            "n_ft": n_ft,
            "layers_t": layers_t,
            "threshold_tier": threshold_tier,
            "n_raw_verified_edges": len(raw_edges),
            "n_tree_edges": len(parent_of),
            "parent_of": parent_of,
            "edge_of": edge_of,
            "children_of": children_of,
            "hier_nodes": hier_nodes,
            "roots": roots,
            "depth": depth,
            "comp_id": comp_id,
            "dist_tree": dist_tree,
            "d_hier": d_hier,
            "branch_parents": branch_parents,
            "branch3_parents": branch3_parents,
            "sibling_pairs": sibling_pairs,
            "gromov_largest_tree": gromov_largest,
            "gromov_all_hier": gromov_all_hier,
        }
        v84_diag_by_t[task] = {
            "threshold_tier_used": threshold_tier,
            "discovery_criteria": crit_used,
            "n_raw_dual_view_edges": len(raw_edges),
            "n_tree_immediate_edges": len(parent_of),
            "n_hier_nodes": len(hier_nodes),
            "n_roots": len(roots),
            "n_branch_parents_ge2": len(branch_parents),
            "n_branch_parents_ge3": len(branch3_parents),
            "n_sibling_pairs": len(sibling_pairs),
            "max_depth": max(depth.values()) if depth else 0,
            "mean_parent_child_sym_cos": round(float(np.mean(v84_cos_pc)), 4) if v84_cos_pc else None,
            "same_layer_parent_median_rank_in_v84_sym_cos": round(float(np.median(v84_rank_in_layer)), 1) if v84_rank_in_layer else None,
            "same_layer_parent_in_v84_top12_frac": round(float(np.mean(v84_in_top12)), 4) if v84_in_top12 else None,
            "v84_slate_kl_tau08_prob_on_parent_mean": round(float(np.mean(v84_prob_tau08)), 5) if v84_prob_tau08 else None,
            "same_layer_all3tasks_parent_median_rank_in_v84": round(float(np.median(v84_all3_rank_in_layer)), 1) if v84_all3_rank_in_layer else None,
            "same_layer_all3tasks_parent_in_v84_top12_frac": round(float(np.mean(v84_all3_in_top12)), 4) if v84_all3_in_top12 else None,
            "v84_all3tasks_slate_kl_tau08_prob_on_parent_mean": round(float(np.mean(v84_all3_prob_tau08)), 5) if v84_all3_prob_tau08 else None,
            "gromov_tree_metric_note": "0.0 expected mathematically for exact shortest-path tree metric; inspect gromov_raw_func_dissim_on_hier_nodes & learned_embedding_gromov",
            "gromov_largest_tree": gromov_largest,
            "gromov_raw_func_dissim_on_hier_nodes": gromov_raw_func,
            "gromov_all_hier": gromov_all_hier,
        }
        print(
            f"[ExpB Discovery {task:5s}] raw_edges={len(raw_edges)} tree_edges={len(parent_of)} "
            f"hier_nodes={len(hier_nodes)} branch2+={len(branch_parents)} siblings={len(sibling_pairs)} "
            f"delta_rel_tree={gromov_largest.get('delta_rel_mean', 0):.3f} | "
            f"V8.4_top12_hit={v84_diag_by_t[task]['same_layer_parent_in_v84_top12_frac']}",
            flush=True,
        )

    return {"hier_by_t": hier_by_t, "diagnosis": v84_diag_by_t}


# ---------------------------------------------------------------------------
# Section 2: Symmetric Hierarchy & Asymmetric Cone Lorentz vs Euclidean Training
# ---------------------------------------------------------------------------

def _poincare_cone_penalty(z_parent: torch.Tensor, z_child: torch.Tensor, k_cone: float = 0.10) -> torch.Tensor:
    """Exact Ganea et al. (ICML 2018) Poincare entailment cone aperture penalty mapped from Lorentz."""
    # Map Lorentz z = (z_0, z_s) -> Poincare ball x = z_s / (z_0 + 1)
    xp = z_parent[:, 1:] / (z_parent[:, :1] + 1.0).clamp_min(1e-6)
    xc = z_child[:, 1:] / (z_child[:, :1] + 1.0).clamp_min(1e-6)
    xp_sq = xp.square().sum(dim=-1).clamp(1e-4, 0.999)
    xc_sq = xc.square().sum(dim=-1).clamp(1e-4, 0.999)
    xp_n = xp_sq.sqrt()
    diff_sq = (xp - xc).square().sum(dim=-1).clamp_min(1e-8)

    sin_psi = ((k_cone * (1.0 - xp_sq)) / xp_n.clamp_min(1e-4)).clamp(-0.999, 0.999)
    psi = torch.asin(sin_psi)

    dot = (xp * xc).sum(dim=-1)
    num = dot * (1.0 + xp_sq) - xp_sq * (1.0 + xc_sq)
    den = xp_n * torch.sqrt(diff_sq * ((1.0 + xp_sq * xc_sq - 2.0 * dot).clamp_min(1e-8)))
    cos_xi = (num / den.clamp_min(1e-8)).clamp(-0.99999, 0.99999)
    xi = torch.acos(cos_xi)
    return F.relu(xi - psi).mean()


def train_exp_b_encoder(
    variant_name: str,
    geometry: str,
    lat_dim: int,
    use_cone: bool,
    op_mode: str,
    fp_ab: dict,
    ds_pack: dict,
    hier_by_t: Dict[int, dict],
    epochs: int = 240,
    seed: int = 2026,
) -> Tuple[V83FactorEncoder, dict]:
    """Train Task/Layer/Depth-blind FactorEncoder with STRICTLY symmetric hierarchy objective (unless use_cone)."""
    t0 = time.time()
    torch.manual_seed(seed)
    enc = V83FactorEncoder(geometry=geometry, lat_dim=lat_dim, op_mode=op_mode).to(DEVICE)

    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    xB, sB = fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE)
    xVal, sVal = fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)
    enc.set_even_stats(torch.cat((xA, xB), dim=0))

    real_sub = ds_pack["real_subviews"]
    subA = [(real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE)) for k in sorted(real_sub) if k.startswith("A_sub")]
    subB = [(real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE)) for k in sorted(real_sub) if k.startswith("B_sub")]
    xV64, sV64 = real_sub["val_64"]["x_even"].to(DEVICE), real_sub["val_64"]["s_hat"].to(DEVICE)

    # Pre-index per-task global factor tensors & training hierarchy tensors on GPU
    task_tensors = {}
    for t_idx in range(3):
        ht = hier_by_t[t_idx]
        fids_g = torch.tensor(ht["fids"], device=DEVICE, dtype=torch.long)
        d_target = torch.tensor(ht["d_hier"], device=DEVICE, dtype=torch.float32)
        p_idx, c_idx = [], []
        for vp, up in ht["parent_of"].items():
            p_idx.append(up)
            c_idx.append(vp)
        sib_a, sib_b, sib_p = [], [], []
        for u_s, ca_s, cb_s in ht["sibling_pairs"]:
            sib_p.append(u_s)
            sib_a.append(ca_s)
            sib_b.append(cb_s)

        # Build non-ancestor negative pool per child for ranking loss
        p_t = torch.tensor(p_idx, device=DEVICE, dtype=torch.long)
        c_t = torch.tensor(c_idx, device=DEVICE, dtype=torch.long)
        sib_a_t = torch.tensor(sib_a, device=DEVICE, dtype=torch.long) if sib_a else torch.empty((0,), device=DEVICE, dtype=torch.long)
        sib_b_t = torch.tensor(sib_b, device=DEVICE, dtype=torch.long) if sib_b else torch.empty((0,), device=DEVICE, dtype=torch.long)
        sib_p_t = torch.tensor(sib_p, device=DEVICE, dtype=torch.long) if sib_p else torch.empty((0,), device=DEVICE, dtype=torch.long)

        # Precompute sampled non-parent negative indices per child C: up to 24 far / cousin / non-parent nodes
        neg_cands = []
        d_tr = ht["dist_tree"]
        rng_np = np.random.default_rng(seed + t_idx)
        for ci, pi in zip(c_idx, p_idx):
            non_p = [j for j in range(ht["n_ft"]) if j != ci and j != pi and not (np.isfinite(d_tr[ci, j]) and d_tr[ci, j] <= 1.0)]
            pick = rng_np.choice(non_p, size=min(24, len(non_p)), replace=False)
            neg_cands.append(pick)
        neg_t = torch.tensor(np.stack(neg_cands), device=DEVICE, dtype=torch.long)

        # Weight matrix giving higher priority to real tree edges & siblings than cross-tree pairs
        n_ft = ht["n_ft"]
        in_tree_mat = torch.tensor(np.isfinite(d_tr), device=DEVICE, dtype=torch.bool)
        w_mat = torch.where(in_tree_mat, torch.full((n_ft, n_ft), 4.0, device=DEVICE), torch.full((n_ft, n_ft), 0.25, device=DEVICE))
        w_mat.fill_diagonal_(0.0)

        task_tensors[t_idx] = {
            "fids_g": fids_g, "d_target": d_target, "w_mat": w_mat,
            "p_t": p_t, "c_t": c_t, "neg_t": neg_t,
            "sib_a_t": sib_a_t, "sib_b_t": sib_b_t, "sib_p_t": sib_p_t,
        }

    def _compute_hier_loss(z_all: torch.Tensor, v_all: torch.Tensor) -> torch.Tensor:
        tot = z_all.new_zeros(())
        for t_idx in range(3):
            tt = task_tensors[t_idx]
            z_t = z_all[tt["fids_g"]]
            d_m = _model_dist_matrix(z_t, geometry)
            l_stress = (tt["w_mat"] * (d_m - tt["d_target"]).square()).sum() / tt["w_mat"].sum().clamp_min(1.0)

            # Symmetric ranking: d(P, C) + margin < d(Neg, C)
            d_pc = d_m[tt["p_t"], tt["c_t"]]                      # [N_e]
            d_nc = d_m[tt["c_t"][:, None], tt["neg_t"]]           # [N_e, 24]
            # Symmetric sibling-parent margin: d(P, C_a) + 0.20 < d(C_a, C_b)
            l_rk_parent = (F.softplus(6.0 * (d_pc[:, None] + 0.35 - d_nc)) / 6.0).mean()
            l_sib = z_all.new_zeros(())
            if int(tt["sib_a_t"].numel()) > 0:
                d_ab = d_m[tt["sib_a_t"], tt["sib_b_t"]]
                d_pa = d_m[tt["sib_p_t"], tt["sib_a_t"]]
                d_pb = d_m[tt["sib_p_t"], tt["sib_b_t"]]
                d_pmax = torch.maximum(d_pa, d_pb)
                l_sib = (F.softplus(6.0 * (d_pmax + 0.20 - d_ab)) / 6.0).mean()

            l_t = l_stress + 0.80 * l_rk_parent + 0.40 * l_sib
            if use_cone:
                l_t = l_t + 0.50 * _poincare_cone_penalty(z_t[tt["p_t"]], z_t[tt["c_t"]], k_cone=0.10)
            tot = tot + l_t / 3.0

        # Strictly node-blind isotropic origin regularization
        l_iso = 1e-3 * v_all.square().sum(dim=-1).mean()
        return tot + l_iso

    @torch.no_grad()
    def _val_score() -> float:
        enc.eval()
        zv1 = enc.encode(xVal, sVal)
        zv2 = enc.encode(xV64, sV64)
        sc = 0.0
        for zv in (zv1, zv2):
            for t_idx in range(3):
                tt = task_tensors[t_idx]
                z_t = zv[tt["fids_g"]]
                d_m = _model_dist_matrix(z_t, geometry)
                l_st = float(((tt["w_mat"] * (d_m - tt["d_target"]).square()).sum() / tt["w_mat"].sum()).item())
                d_pc = d_m[tt["p_t"], tt["c_t"]]
                d_nc = d_m[tt["c_t"][:, None], tt["neg_t"]]
                l_rk = float((F.softplus(6.0 * (d_pc[:, None] + 0.35 - d_nc)) / 6.0).mean().item())
                sc += (l_st + 0.80 * l_rk) / 6.0
        return sc

    opt = torch.optim.AdamW(enc.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_sc, best_ep, best_st = float("inf"), 0, copy.deepcopy(enc.state_dict())
    for ep in range(1, epochs + 1):
        enc.train()
        opt.zero_grad(set_to_none=True)
        xa_in, sa_in = (xA, sA) if ep % 3 == 1 else subA[(ep - 1) % len(subA)]
        xb_in, sb_in = (xB, sB) if ep % 3 == 2 else subB[(ep - 1) % len(subB)]

        vA = enc.forward_tangent(xa_in, sa_in)
        vB = enc.forward_tangent(xb_in, sb_in)
        zA = exp_origin(vA) if geometry == "lorentz" else vA
        zB = exp_origin(vB) if geometry == "lorentz" else vB

        l_h = 0.5 * (_compute_hier_loss(zA, vA) + _compute_hier_loss(zB, vB))
        l_view = enc.dist_sq(zA, zB).mean()
        loss = l_h + 0.15 * l_view
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            sc_v = _val_score()
            if sc_v < best_sc:
                best_sc, best_ep, best_st = sc_v, ep, copy.deepcopy(enc.state_dict())

    enc.load_state_dict(best_st)
    enc.eval()
    print(f"  [ExpB Train {variant_name:26s}] best_ep={best_ep:3d} val_sc={best_sc:.4f} time={time.time()-t0:.1f}s", flush=True)
    return enc, {
        "variant": variant_name,
        "geometry": geometry,
        "lat_dim": lat_dim,
        "uses_asymmetric_cone_supervision": bool(use_cone),
        "best_epoch": best_ep,
        "best_val_score": round(best_sc, 5),
        "runtime_sec": round(time.time() - t0, 2),
    }


def train_exp_b_slate_kl_control(
    variant_name: str,
    op_mode: str,
    fp_ab: dict,
    ds_pack: dict,
    comp_a_v84: dict,
    catalog: List[dict],
    epochs: int = 240,
    seed: int = 2026,
) -> Tuple[V83FactorEncoder, dict]:
    """Same-init, same-data causal control replacing Exp-B hierarchy loss with symmetric Slate-KL (TAU_A=0.08)."""
    t0 = time.time()
    torch.manual_seed(seed)
    enc = V83FactorEncoder(geometry="lorentz", lat_dim=64, op_mode=op_mode).to(DEVICE)

    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    xB, sB = fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE)
    xVal, sVal = fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)
    enc.set_even_stats(torch.cat((xA, xB), dim=0))

    real_sub = ds_pack["real_subviews"]
    subA = [(real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE)) for k in sorted(real_sub) if k.startswith("A_sub")]
    subB = [(real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE)) for k in sorted(real_sub) if k.startswith("B_sub")]
    xV64, sV64 = real_sub["val_64"]["x_even"].to(DEVICE), real_sub["val_64"]["s_hat"].to(DEVICE)

    s_tot = ((comp_a_v84["s_resp"] + comp_a_v84["s_act"] + comp_a_v84["s_write"]) / 3.0).to(DEVICE)
    # Precompute intra-task, same-layer candidate pools (mirroring V8.4's symmetric Top-k cosine Slate-KL)
    by_tl: Dict[Tuple[int, int], List[int]] = {}
    for it in catalog:
        by_tl.setdefault((it["task_idx"], it["layer"]), []).append(it["fid"])

    slate_rows = []
    for (ti, li), fids_tl in by_tl.items():
        if len(fids_tl) < 2:
            continue
        fids_t = torch.tensor(fids_tl, device=DEVICE, dtype=torch.long)
        sim_tl = s_tot[fids_t][:, fids_t]
        eye_tl = torch.eye(len(fids_tl), device=DEVICE, dtype=torch.bool)
        p_t = F.softmax((sim_tl / 0.08).masked_fill(eye_tl, -1e9), dim=-1)
        slate_rows.append((fids_t, eye_tl, p_t))

    def _slate_kl_loss(z_all: torch.Tensor, v_all: torch.Tensor) -> torch.Tensor:
        tot = z_all.new_zeros(())
        for fids_t, eye_tl, p_t in slate_rows:
            z_tl = z_all[fids_t]
            d_sq = lorentz_dist_sq_matrix(z_tl, z_tl)
            log_q = F.log_softmax((-d_sq / 0.20).masked_fill(eye_tl, -1e9), dim=-1)
            kl = (p_t * (p_t.clamp_min(1e-12).log() - log_q)).masked_fill(eye_tl, 0.0).sum(dim=-1).mean()
            tot = tot + kl / float(len(slate_rows))
        return tot + 1e-3 * v_all.square().sum(dim=-1).mean()

    opt = torch.optim.AdamW(enc.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    best_sc, best_ep, best_st = float("inf"), 0, copy.deepcopy(enc.state_dict())

    for ep in range(1, epochs + 1):
        enc.train()
        opt.zero_grad(set_to_none=True)
        xa_in, sa_in = (xA, sA) if ep % 3 == 1 else subA[(ep - 1) % len(subA)]
        xb_in, sb_in = (xB, sB) if ep % 3 == 2 else subB[(ep - 1) % len(subB)]
        vA = enc.forward_tangent(xa_in, sa_in)
        vB = enc.forward_tangent(xb_in, sb_in)
        zA = exp_origin(vA)
        zB = exp_origin(vB)
        loss = 0.5 * (_slate_kl_loss(zA, vA) + _slate_kl_loss(zB, vB)) + 0.15 * enc.dist_sq(zA, zB).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep % 20 == 0 or ep == epochs:
            enc.eval()
            with torch.no_grad():
                zv1 = enc.encode(xVal, sVal)
                zv2 = enc.encode(xV64, sV64)
                sc = 0.5 * float(_slate_kl_loss(zv1, enc.manifold_to_tangent(zv1)).item() + _slate_kl_loss(zv2, enc.manifold_to_tangent(zv2)).item())
                if sc < best_sc:
                    best_sc, best_ep, best_st = sc, ep, copy.deepcopy(enc.state_dict())

    enc.load_state_dict(best_st)
    enc.eval()
    print(f"  [ExpB Ctrl  {variant_name:26s}] best_ep={best_ep:3d} val_sc={best_sc:.4f} time={time.time()-t0:.1f}s", flush=True)
    return enc, {
        "variant": variant_name,
        "geometry": "lorentz",
        "lat_dim": 64,
        "uses_asymmetric_cone_supervision": False,
        "uses_symmetric_slate_kl_control": True,
        "best_epoch": best_ep,
        "best_val_score": round(best_sc, 5),
        "runtime_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Decodability Preservation Check (`V84RegionDecoder` on Exp-B Lorentz-64D)
# ---------------------------------------------------------------------------

def train_and_verify_expb_decodability(
    enc_expb: V83FactorEncoder,
    fp_ab: dict,
    ds_pack: dict,
    mb_pack: dict,
    wrapper,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    catalog: List[dict],
) -> dict:
    """Train PacketL1 Decoder on frozen Exp-B Lorentz-64D and blind-verify RW FVU & 8-block CLIP acc."""
    t0 = time.time()
    torch.manual_seed(2026)
    enc_expb.eval().requires_grad_(False)
    micro = mb_pack["micro"]
    eps0_rms = float(mb_pack["eps0_rms"])
    grams_gpu = {k: v.to(DEVICE) for k, v in mb_pack["grams"].items() if k[0] in ("train_fp_a", "train_fp_b", "val_b_fp")}
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    fids_by_b = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    alpha_by_b = {b: micro["alpha_true_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    g_by_b = {
        b: torch.tensor([abs(float(catalog[f]["gamma"])) for f in micro["fids_by_block"][b]], device=DEVICE, dtype=torch.float32)
        for b in BLOCKS_8
    }
    np_by_b = {
        b: torch.tensor([len(pk["prim_ids"]) for pk in micro["basis_by_block"][b]["packets"]], device=DEVICE, dtype=torch.float32)
        for b in BLOCKS_8
    }
    real_sub = ds_pack["real_subviews"]

    with torch.no_grad():
        z_views = [
            ("train_fp_a", enc_expb.encode(fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE))),
            ("train_fp_b", enc_expb.encode(fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE))),
        ]
        for sk in sorted(real_sub):
            if sk.startswith("A_sub"):
                z_views.append(("train_fp_a", enc_expb.encode(real_sub[sk]["x_even"].to(DEVICE), real_sub[sk]["s_hat"].to(DEVICE))))
            elif sk.startswith("B_sub"):
                z_views.append(("train_fp_b", enc_expb.encode(real_sub[sk]["x_even"].to(DEVICE), real_sub[sk]["s_hat"].to(DEVICE))))
        z_val = enc_expb.encode(fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE))
        z_val64 = enc_expb.encode(real_sub["val_64"]["x_even"].to(DEVICE), real_sub["val_64"]["s_hat"].to(DEVICE))
        z_aud = enc_expb.encode(fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE))

    dec = V84RegionDecoder(geometry="lorentz", lat_dim=64, m_l_by_blk=m_l_by_blk).to(DEVICE)
    opt = torch.optim.AdamW(dec.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 160
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    best_sc, best_st = float("inf"), copy.deepcopy(dec.state_dict())

    for ep in range(1, epochs + 1):
        dec.train()
        opt.zero_grad(set_to_none=True)
        gk, zv = z_views[(ep - 1) % len(z_views)]
        loss = z_val.new_zeros(())
        for b in BLOCKS_8:
            f = fids_by_b[b]
            p = realize_alpha(dec.forward_block(zv[f], b), g_by_b[b])
            l_f = gram_fvu(p, alpha_by_b[b], grams_gpu[(gk, b)], eps0_rms).mean()
            l_l1 = 1.5e-5 * (p @ np_by_b[b]).mean()
            loss = loss + (l_f + l_l1) / float(len(BLOCKS_8))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            dec.eval()
            with torch.no_grad():
                fvs = []
                for b in BLOCKS_8:
                    f = fids_by_b[b]
                    gv = g_by_b[b]
                    mv = grams_gpu[("val_b_fp", b)]
                    p1 = realize_alpha(dec.forward_block(z_val[f], b), gv)
                    p2 = realize_alpha(dec.forward_block(z_val64[f], b), gv)
                    fvs.append(0.5 * float(gram_fvu(p1, alpha_by_b[b], mv, eps0_rms).mean() + gram_fvu(p2, alpha_by_b[b], mv, eps0_rms).mean()))
                sc = float(np.mean(fvs))
                if sc < best_sc:
                    best_sc, best_st = sc, copy.deepcopy(dec.state_dict())

    dec.load_state_dict(best_st)
    dec.eval()
    with torch.no_grad():
        pred_by_b = {b: realize_alpha(dec.forward_block(z_aud[fids_by_b[b]], b), g_by_b[b]) for b in BLOCKS_8}
        aud_meta = probes["splits"]["audit3_int"]
        tok_sub_42 = probes["tok_sub_indices"]
        h_aud_b = {b: aud_meta["h"][b][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE) for b in BLOCKS_8}
        phys_eval = evaluate_physical_rw_fvu(pred_by_b, alpha_by_b, micro, h_aud_b, eps0_rms)

        # Full 8-block CLIP RW accuracy
        dec_slots = {}
        for b in BLOCKS_8:
            bas = micro["basis_by_block"][b]
            fids_b = micro["fids_by_block"][b]
            p_dec = pred_by_b[b].cpu()
            for ti in range(3):
                t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == ti]
                dec_slots[(b, ti)] = collapse_alpha_to_unique_rw_slots(
                    p_dec[t_pos].sum(dim=0), bas, bias_const=phys["biases"][(b, ti)], device=DEVICE, prune_eps=1e-12
                )
        acc_dec, _ = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, dec_slots, ("val_b_fp", "audit3_int"))

    print(f"  [ExpB Decodability] blind RW FVU={phys_eval['rw_exec_fvu_mean']:.5f} acc={acc_dec} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "blind_phys_rw_fvu_mean": phys_eval["rw_exec_fvu_mean"],
        "blind_phys_rw_fvu_median": phys_eval["rw_exec_fvu_median"],
        "blind_phys_rw_fvu_pass_le_005_frac": phys_eval["rw_exec_pass_le_005"],
        "blind_phys_rw_fvu_pass_le_010_frac": phys_eval["rw_exec_pass_le_010"],
        "blind_8block_clip_rw_acc": acc_dec,
        "runtime_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Section 3: Blind `audit3_int` Evaluation of Pillars B1-B4
# ---------------------------------------------------------------------------

def _geodesic_tangent_at_p(z_p: torch.Tensor, z_c: torch.Tensor, geometry: str) -> torch.Tensor:
    """Exact tangent direction Log_{z_p}(z_c) at z_p normalized in T_{z_p}."""
    if geometry == "euclidean":
        v = z_c - z_p
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    # Lorentz log_p(q): alpha = -<p, q>_L >= 1; d = acosh(alpha); v = d / sinh(d) * (q - alpha * p)
    ip = -z_p[:1] * z_c[..., :1] + (z_p[1:] * z_c[..., 1:]).sum(dim=-1, keepdim=True)
    alpha = (-ip).clamp_min(1.0)
    raw = z_c - alpha * z_p
    # Tangent norm sqrt(<raw, raw>_L)
    sq_n = (-raw[..., :1] ** 2 + raw[..., 1:].square().sum(dim=-1, keepdim=True)).clamp_min(1e-12)
    return raw / sq_n.sqrt()


@torch.no_grad()
def evaluate_variant_on_blind_audit(
    vname: str,
    geometry: str,
    z_aud: torch.Tensor,
    v_aud: torch.Tensor,
    hier_by_t: Dict[int, dict],
    feat_aud: Dict[int, dict],
    seed: int = 2026,
) -> dict:
    """Evaluate re-encoded z_aud across Pillars B1 (parent-child), B3 (depth-radius), B4 (siblings)."""
    radii_all = v_aud.norm(dim=-1).cpu().numpy()
    rng_np = np.random.default_rng(seed)
    per_task = {}

    for t_idx, task in enumerate(TASKS):
        ht = hier_by_t[t_idx]
        fids = ht["fids"]
        n_ft = ht["n_ft"]
        fids_g = torch.tensor(fids, device=DEVICE, dtype=torch.long)
        z_t = z_aud[fids_g]
        rad_t = radii_all[fids]
        d_mat = _model_dist_matrix(z_t, geometry).cpu().numpy()
        d_masked = d_mat.copy()
        np.fill_diagonal(d_masked, np.inf)

        # Pillar B1 geometric metrics: Parent-Child Recall@1, Recall@5, AUROC(P->C vs non-ancestors), Tree Distortion
        rec1, rec5, pos_d_list, neg_d_list, rad_mono = [], [], [], [], []
        parent_of = ht["parent_of"]
        d_tr = ht["dist_tree"]
        for ci, pi in parent_of.items():
            row = d_masked[ci]
            order = np.argsort(row)
            rec1.append(float(pi == int(order[0])))
            rec5.append(float(pi in order[:5]))
            d_pc = float(row[pi])
            pos_d_list.append(d_pc)
            rad_mono.append(float(rad_t[ci] > rad_t[pi]))
            non_p = [j for j in range(n_ft) if j != ci and j != pi and not (np.isfinite(d_tr[ci, j]) and d_tr[ci, j] <= 1.0)]
            if non_p:
                picks = rng_np.choice(non_p, size=min(32, len(non_p)), replace=False)
                neg_d_list.extend(row[picks].tolist())

        auroc_pc = _fast_auroc(-np.array(pos_d_list), -np.array(neg_d_list)) if pos_d_list and neg_d_list else 0.5

        # Tree Isometric Distortion (Spearman & relative scale-invariant error over all intra-tree pairs)
        rr_t, cc_t = np.where(np.isfinite(d_tr) & (d_tr > 0.0) & (np.arange(n_ft)[:, None] < np.arange(n_ft)[None, :]))
        if len(rr_t) >= 4:
            dt_vec = d_tr[rr_t, cc_t]
            dm_vec = d_mat[rr_t, cc_t]
            tree_spear = _spearman_val(dt_vec, dm_vec)
            scale_c = float((dt_vec * dm_vec).sum() / max(float((dt_vec * dt_vec).sum()), 1e-12))
            tree_rel_distort = float(np.sqrt(((dm_vec - scale_c * dt_vec) ** 2).sum() / max(float(((scale_c * dt_vec) ** 2).sum()), 1e-12)))
        else:
            tree_spear, tree_rel_distort = 0.0, 1.0

        # Empirical Gromov delta on learned embedding distances over hierarchy nodes (zero tree snapping!)
        h_nodes = ht["hier_nodes"]
        learned_gromov = _compute_gromov_delta(d_mat[np.ix_(h_nodes, h_nodes)]) if len(h_nodes) >= 4 else {}
        h_depths = np.array([ht["depth"][i] for i in h_nodes], dtype=np.float64)
        h_rads = rad_t[h_nodes]
        depth_rad_sp = _spearman_val(h_depths, h_rads)

        breadth_aud = feat_aud[t_idx]["breadth"]
        act_aud = breadth_aud >= 0.005
        neg_log_f = -np.log(np.clip(breadth_aud[act_aud], 1e-6, 1.0))
        all_breadth_rad_sp = _spearman_val(neg_log_f, rad_t[act_aud])

        # 1,000-permutation p-value for edge radial monotonicity P(r_child > r_parent)
        obs_rm = float(np.mean(rad_mono)) if rad_mono else 0.5
        c_idx_arr = np.array(list(parent_of.keys()), dtype=np.int64)
        p_idx_arr = np.array([parent_of[c] for c in c_idx_arr], dtype=np.int64)
        null_rms = []
        for _ in range(1000):
            perm_r = rng_np.permutation(rad_t)
            null_rms.append(float((perm_r[c_idx_arr] > perm_r[p_idx_arr]).mean()))
        null_rms_arr = np.array(null_rms)
        rad_mono_p = float((1.0 + np.sum(null_rms_arr >= obs_rm)) / 1001.0)

        rad_by_depth = {}
        for d_val in sorted(set(ht["depth"].values())):
            nodes_d = [i for i, dv in ht["depth"].items() if dv == d_val]
            rad_by_depth[str(d_val)] = round(float(np.median(rad_t[nodes_d])), 4)

        # Pillar B4 geometric separability: sibling distance ratio, tangent branching angle & branch classification
        sib_ratios, branch_angles_deg = [], []
        for u_s, ca_s, cb_s in ht["sibling_pairs"]:
            d_ab = float(d_mat[ca_s, cb_s])
            d_pa = float(d_mat[u_s, ca_s])
            d_pb = float(d_mat[u_s, cb_s])
            sib_ratios.append(d_ab / max(d_pa, d_pb, 1e-6))
            tp_pair = _geodesic_tangent_at_p(z_t[u_s], z_t[[ca_s, cb_s]], geometry)
            if geometry == "lorentz":
                # Tangent space inner product at z_p: -v0*w0 + v_s.w_s
                ip_tan = float((-tp_pair[0, 0] * tp_pair[1, 0] + (tp_pair[0, 1:] * tp_pair[1, 1:]).sum()).clamp(-1.0, 1.0).item())
            else:
                ip_tan = float((tp_pair[0] * tp_pair[1]).sum().clamp(-1.0, 1.0).item())
            branch_angles_deg.append(math.degrees(math.acos(max(-1.0, min(1.0, ip_tan)))))

        # Subtree Branch Nearest-Anchor Classification for grandchildren (depth >= 2 under a branching parent)
        branch_cls_hits = []
        for r_cand in ht["branch_parents"]:
            anc_children = ht["children_of"][r_cand]
            for br_i, anc_c in enumerate(anc_children):
                # Collect descendants of anc_c
                dq = deque(ht["children_of"][anc_c])
                while dq:
                    gc = dq.popleft()
                    d_to_branches = [d_mat[gc, bc] for bc in anc_children]
                    pred_br = int(np.argmin(d_to_branches))
                    branch_cls_hits.append(float(pred_br == br_i))
                    dq.extend(ht["children_of"][gc])

        per_task[task] = {
            "pillar_b1_geom": {
                "parent_recall_at_1": round(float(np.mean(rec1)), 4) if rec1 else None,
                "parent_recall_at_5": round(float(np.mean(rec5)), 4) if rec5 else None,
                "parent_vs_nonanc_auroc": round(auroc_pc, 4),
                "tree_dist_spearman": round(tree_spear, 4),
                "tree_isometric_distortion": round(tree_rel_distort, 4),
                "learned_embedding_gromov_delta_rel": learned_gromov.get("delta_rel_mean"),
                "learned_embedding_gromov_on_hier_nodes": learned_gromov,
            },
            "pillar_b3_radial_emergence": {
                "edge_r_child_gt_r_parent_frac": round(obs_rm, 4),
                "edge_perm_null_mean": round(float(null_rms_arr.mean()), 4),
                "edge_perm_p": round(rad_mono_p, 5),
                "spearman_tree_depth_vs_r": round(depth_rad_sp, 4),
                "spearman_neglog_breadth_vs_r_all_factors": round(all_breadth_rad_sp, 4),
                "median_radius_by_depth": rad_by_depth,
            },
            "pillar_b4_sibling_geom": {
                "n_sibling_pairs": len(ht["sibling_pairs"]),
                "sib_dist_over_parent_max_mean": round(float(np.mean(sib_ratios)), 4) if sib_ratios else None,
                "parent_tangent_branch_angle_deg_mean": round(float(np.mean(branch_angles_deg)), 2) if branch_angles_deg else None,
                "n_subtree_grandchildren_eval": len(branch_cls_hits),
                "subtree_branch_nearest_acc": round(float(np.mean(branch_cls_hits)), 4) if branch_cls_hits else None,
                "subtree_random_chance": round(float(np.mean([1.0 / len(ht["children_of"][r]) for r in ht["branch_parents"]])), 4) if ht["branch_parents"] else None,
            },
        }

    # Macro summary across 3 tasks
    def _m(sec: str, key: str) -> Optional[float]:
        vals = [per_task[t][sec][key] for t in TASKS if per_task[t][sec][key] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "variant": vname,
        "geometry": geometry,
        "macro": {
            "parent_recall_at_1": _m("pillar_b1_geom", "parent_recall_at_1"),
            "parent_recall_at_5": _m("pillar_b1_geom", "parent_recall_at_5"),
            "parent_vs_nonanc_auroc": _m("pillar_b1_geom", "parent_vs_nonanc_auroc"),
            "tree_dist_spearman": _m("pillar_b1_geom", "tree_dist_spearman"),
            "tree_isometric_distortion": _m("pillar_b1_geom", "tree_isometric_distortion"),
            "learned_embedding_gromov_delta_rel": _m("pillar_b1_geom", "learned_embedding_gromov_delta_rel"),
            "edge_r_child_gt_r_parent_frac": _m("pillar_b3_radial_emergence", "edge_r_child_gt_r_parent_frac"),
            "spearman_tree_depth_vs_r": _m("pillar_b3_radial_emergence", "spearman_tree_depth_vs_r"),
            "spearman_neglog_breadth_vs_r": _m("pillar_b3_radial_emergence", "spearman_neglog_breadth_vs_r_all_factors"),
            "sib_dist_over_parent_max_mean": _m("pillar_b4_sibling_geom", "sib_dist_over_parent_max_mean"),
            "parent_tangent_branch_angle_deg": _m("pillar_b4_sibling_geom", "parent_tangent_branch_angle_deg_mean"),
            "subtree_branch_nearest_acc": _m("pillar_b4_sibling_geom", "subtree_branch_nearest_acc"),
        },
        "per_task": per_task,
    }


@torch.no_grad()
def evaluate_functional_and_clip_causal_pillars(
    hier_by_t: Dict[int, dict],
    feat_aud: Dict[int, dict],
    wrapper,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    micro: dict,
    catalog: List[dict],
    seed: int = 2026,
) -> dict:
    """Audit blind functional persistence, class-label divergence & real 8-block CLIP matched-size ablations."""
    # Precompute full Stage-I RW slots once per block/task
    base_slots_by_t: Dict[int, Dict[int, Tuple[torch.Tensor, ...]]] = {ti: {} for ti in range(3)}
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        alpha_t = micro["alpha_true_by_block"][b]
        for ti in range(3):
            t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == ti]
            base_slots_by_t[ti][b] = collapse_alpha_to_unique_rw_slots(
                alpha_t[t_pos].sum(dim=0), bas, bias_const=phys["biases"][(b, ti)], device=DEVICE, prune_eps=1e-12
            )

    # Single-task fast 8-block CLIP RW eval helper on `audit3_int` (64 imgs/task)
    meta_aud = probes["splits"]["audit3_int"]
    gidx_all = meta_aud["global_indices"]
    tids_all = meta_aud["task_ids"]
    v_vis = wrapper.visual
    blocks = wrapper.block_indices

    def _eval_single_task_clip_rw(t_idx: int, abl_fids_set: set) -> torch.Tensor:
        task = TASKS[t_idx]
        sel_t = torch.where(tids_all == t_idx)[0]
        x = probe["hb4"][:, gidx_all[sel_t]].to(DEVICE).float()
        head_t = heads[task]
        for l_idx, b in enumerate(BLOCKS_8):
            blk = v_vis.transformer.resblocks[blocks[l_idx]]
            x_mid = x + blk.ls_1(blk.attention(blk.ln_1(x)))
            h_l = blk.ln_2(x_mid)
            if not abl_fids_set:
                r_s, b_s, t_s, w_s, c_bias = base_slots_by_t[t_idx][b]
            else:
                bas = micro["basis_by_block"][b]
                fids_b = micro["fids_by_block"][b]
                alpha_t = micro["alpha_true_by_block"][b]
                keep_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx and fid not in abl_fids_set]
                alpha_k = alpha_t[keep_pos].sum(dim=0) if keep_pos else torch.zeros(bas["m_l"], dtype=torch.float32)
                r_s, b_s, t_s, w_s, c_bias = collapse_alpha_to_unique_rw_slots(
                    alpha_k, bas, bias_const=phys["biases"][(b, t_idx)], device=DEVICE, prune_eps=1e-12
                )
            h_flat = h_l.permute(1, 0, 2).reshape(-1, 768)
            pre = F.linear(h_flat, r_s, b_s)
            act = pre * (pre > t_s)
            df = (act @ w_s + c_bias).view(x_mid.shape[1], 197, 768).permute(1, 0, 2)
            x = x_mid + blk.ls_2(blk.mlp(h_l)).float() + df
        xf = x.permute(1, 0, 2)
        xf = xf.mean(dim=1) if v_vis.global_average_pool else xf[:, 0]
        xf = v_vis.ln_post(xf)
        if v_vis.proj is not None:
            xf = xf @ v_vis.proj.float()
        return head_t(xf).cpu()

    rng_np = np.random.default_rng(seed + 42)
    func_causal_by_t = {}

    for t_idx, task in enumerate(TASKS):
        ht = hier_by_t[t_idx]
        fA_aud = feat_aud[t_idx]
        cont_aud, lift_aud = _containment_stats_for_task(fA_aud)
        b_aud = fA_aud["breadth"]

        # 1) Held-out `audit3_int` containment, direction & joint reproduction + random control
        pc_cont, pc_lift, pc_br, rand_cont, rand_lift = [], [], [], [], []
        pc_asym_hits, rand_asym_hits, pc_joint_hits, rand_joint_hits = [], [], [], []
        n_ft = ht["n_ft"]
        for ci, pi in ht["parent_of"].items():
            c_pv = float(cont_aud[pi, ci])
            c_vp = float(cont_aud[ci, pi])
            l_pv = float(lift_aud[pi, ci])
            pc_cont.append(c_pv)
            pc_lift.append(l_pv)
            pc_br.append(float(b_aud[pi] / max(b_aud[ci], 1e-6)))
            pc_asym_hits.append(float(c_pv > c_vp))
            pc_joint_hits.append(float((c_pv >= 0.50) and (l_pv >= 1.10) and (b_aud[pi] > b_aud[ci])))
            r_p = int(rng_np.integers(0, n_ft))
            c_rv = float(cont_aud[r_p, ci])
            c_vr = float(cont_aud[ci, r_p])
            l_rv = float(lift_aud[r_p, ci])
            rand_cont.append(c_rv)
            rand_lift.append(l_rv)
            rand_asym_hits.append(float(c_rv > c_vr))
            rand_joint_hits.append(float((c_rv >= 0.50) and (l_rv >= 1.10) and (b_aud[r_p] > b_aud[ci])))

        # 2) Held-out Sibling Functional Separability (IoU vs Parent Containment, Class-profile Cosine Divergence)
        m_aud = fA_aud["act_mask"].to(DEVICE).float()
        cnt_m = m_aud.sum(dim=1).clamp_min(1.0)
        inter_m = m_aud @ m_aud.T
        union_m = (cnt_m[:, None] + cnt_m[None, :] - inter_m).clamp_min(1.0)
        iou_mat = (inter_m / union_m).cpu().numpy()

        # Per-class mean activation profile across ground-truth audit3_int classes
        lbls_t = fA_aud["labels"].numpy()
        uniq_cls = np.unique(lbls_t)
        img_en = fA_aud["img_energy"].numpy()  # [n_ft, n_img]
        cls_prof = np.zeros((n_ft, len(uniq_cls)), dtype=np.float32)
        for ci_c, c_val in enumerate(uniq_cls):
            cls_prof[:, ci_c] = img_en[:, lbls_t == c_val].mean(axis=1)
        cls_norm = np.linalg.norm(cls_prof, axis=1, keepdims=True)
        cls_prof_n = cls_prof / np.maximum(cls_norm, 1e-8)

        sib_ious, sib_p_conts, sib_cls_cos = [], [], []
        for u_s, ca_s, cb_s in ht["sibling_pairs"]:
            sib_ious.append(float(iou_mat[ca_s, cb_s]))
            sib_p_conts.append(0.5 * (float(cont_aud[u_s, ca_s]) + float(cont_aud[u_s, cb_s])))
            sib_cls_cos.append(float(np.dot(cls_prof_n[ca_s], cls_prof_n[cb_s])))

        # 3) Real 8-block CLIP Causal Ablations on top branching trees (matched-size random control + sibling logit cos)
        lg_full = _eval_single_task_clip_rw(t_idx, set())
        logp_full = F.log_softmax(lg_full, dim=-1)
        p_full = logp_full.exp()

        def _kl_and_dlogit(abl_pos_list: List[int]) -> Tuple[float, torch.Tensor]:
            abl_fids = {ht["fids"][p] for p in abl_pos_list}
            lg_ab = _eval_single_task_clip_rw(t_idx, abl_fids)
            kl = float((p_full * (logp_full - F.log_softmax(lg_ab, dim=-1))).sum(dim=-1).mean().item())
            return kl, (lg_ab - lg_full).reshape(-1)

        # Rank branching parents by total subtree audit energy
        e_node = np.sqrt((img_en ** 2).mean(axis=1))
        br_ranked = sorted(
            ht["branch_parents"],
            key=lambda u: -float(e_node[u] + sum(e_node[c] for c in ht["children_of"][u])),
        )[:6]

        tree_abl_rows = []
        sibling_logit_cos_list = []
        parent_gt_child_hits = []
        subtree_vs_rand_ratios = []

        # Collect subtree helper
        def _subtree(root_u: int) -> List[int]:
            out_l, dq = [], deque([root_u])
            while dq:
                cur = dq.popleft()
                out_l.append(cur)
                dq.extend(ht["children_of"][cur])
            return out_l

        for u_par in br_ranked:
            sub_nodes = _subtree(u_par)
            kl_par, _ = _kl_and_dlogit([u_par])
            ch_list = ht["children_of"][u_par][:3]
            ch_kls, ch_dlogs = [], []
            for ch in ch_list:
                kl_c, dl_c = _kl_and_dlogit([ch])
                ch_kls.append(kl_c)
                ch_dlogs.append(dl_c)
                parent_gt_child_hits.append(float(kl_par >= kl_c))
            for i in range(len(ch_dlogs)):
                for j in range(i + 1, len(ch_dlogs)):
                    c_dl = float(F.cosine_similarity(ch_dlogs[i], ch_dlogs[j], dim=0).item())
                    sibling_logit_cos_list.append(abs(c_dl))

            kl_sub, _ = _kl_and_dlogit(sub_nodes)
            rand_kls = []
            for _ in range(4):
                r_pick = rng_np.choice(n_ft, size=len(sub_nodes), replace=False).tolist()
                kl_r, _ = _kl_and_dlogit(r_pick)
                rand_kls.append(kl_r)
            rand_m = max(float(np.mean(rand_kls)), 1e-8)
            ratio_sr = kl_sub / rand_m
            subtree_vs_rand_ratios.append(ratio_sr)
            tree_abl_rows.append({
                "parent_fid": int(ht["fids"][u_par]),
                "subtree_size": len(sub_nodes),
                "n_children": len(ht["children_of"][u_par]),
                "kl_parent": round(kl_par, 5),
                "kl_single_child_mean": round(float(np.mean(ch_kls)), 5),
                "kl_subtree": round(kl_sub, 5),
                "kl_matched_random_mean": round(rand_m, 5),
                "subtree_over_random_kl_ratio": round(ratio_sr, 2),
            })

        func_causal_by_t[task] = {
            "pillar_b1_audit3_containment": {
                "n_edges": len(pc_cont),
                "contain_P_given_C_mean": round(float(np.mean(pc_cont)), 4) if pc_cont else None,
                "rand_contain_mean": round(float(np.mean(rand_cont)), 4) if rand_cont else None,
                "lift_mean": round(float(np.mean(pc_lift)), 4) if pc_lift else None,
                "rand_lift_mean": round(float(np.mean(rand_lift)), 4) if rand_lift else None,
                "breadth_ratio_P_over_C_median": round(float(np.median(pc_br)), 3) if pc_br else None,
                "reproduced_asym_dir_frac": round(float(np.mean(pc_asym_hits)), 4) if pc_asym_hits else None,
                "rand_asym_dir_frac": round(float(np.mean(rand_asym_hits)), 4) if rand_asym_hits else None,
                "reproduced_joint_contain050_lift110_breadth_frac": round(float(np.mean(pc_joint_hits)), 4) if pc_joint_hits else None,
                "rand_joint_repro_frac": round(float(np.mean(rand_joint_hits)), 4) if rand_joint_hits else None,
            },
            "pillar_b1_real_clip_ablations": {
                "n_trees_tested": len(tree_abl_rows),
                "parent_kl_ge_child_frac": round(float(np.mean(parent_gt_child_hits)), 4) if parent_gt_child_hits else None,
                "subtree_over_matched_random_kl_median": round(float(np.median(subtree_vs_rand_ratios)), 2) if subtree_vs_rand_ratios else None,
                "subtree_over_matched_random_kl_mean": round(float(np.mean(subtree_vs_rand_ratios)), 2) if subtree_vs_rand_ratios else None,
                "trees": tree_abl_rows,
            },
            "pillar_b4_sibling_func_and_clip": {
                "n_sibling_pairs": len(ht["sibling_pairs"]),
                "sibling_token_iou_mean": round(float(np.mean(sib_ious)), 4) if sib_ious else None,
                "mean_parent_containment_on_same_siblings": round(float(np.mean(sib_p_conts)), 4) if sib_p_conts else None,
                "sibling_class_profile_cos_mean": round(float(np.mean(sib_cls_cos)), 4) if sib_cls_cos else None,
                "sibling_clip_logit_shift_abs_cos_mean": round(float(np.mean(sibling_logit_cos_list)), 4) if sibling_logit_cos_list else None,
                "sibling_clip_logit_shift_abs_cos_lt030_frac": round(float(np.mean([c < 0.30 for c in sibling_logit_cos_list])), 4) if sibling_logit_cos_list else None,
            },
        }
        print(
            f"[ExpB BlindFuncCausal {task:5s}] P|C={func_causal_by_t[task]['pillar_b1_audit3_containment']['contain_P_given_C_mean']} "
            f"(rand={func_causal_by_t[task]['pillar_b1_audit3_containment']['rand_contain_mean']}) | "
            f"CLIP Subtree/RandKL med={func_causal_by_t[task]['pillar_b1_real_clip_ablations']['subtree_over_matched_random_kl_median']}x | "
            f"SibIoU={func_causal_by_t[task]['pillar_b4_sibling_func_and_clip']['sibling_token_iou_mean']} "
            f"SibLogitCos={func_causal_by_t[task]['pillar_b4_sibling_func_and_clip']['sibling_clip_logit_shift_abs_cos_mean']}",
            flush=True,
        )

    return func_causal_by_t


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    sup.disable_tf32()
    torch.manual_seed(2026)
    free_tmp = check_disk_budget("/tmp")
    free_data = check_disk_budget("/root/autodl-tmp")
    print(f"[ExpB] Free disk: /tmp={free_tmp:.2f} GiB, /root/autodl-tmp={free_data:.2f} GiB", flush=True)

    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).to(DEVICE).eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    isolation = verify_four_way_split_isolation(probe, probes)
    assert isolation["test_dataset_loads"] == 0, "Protocol violation: test_dataset accessed!"

    phys = torch.load(B512_CACHE_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(B512_CACHE_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    ds_pack = torch.load(V83_CACHE_DIR / "v83_paired_dataset.pt", map_location="cpu", weights_only=False)
    models_ckpt = torch.load(V83_ARTIFACTS_DIR / "v83_models.pt", map_location="cpu", weights_only=False)
    g2_b512_ckpt = torch.load(B512_ARTIFACTS_DIR / "g2_space_models_b5_b12.pt", map_location="cpu", weights_only=False)

    from stage2_b5_b12.g2_space_lorentz_vs_euclid import compute_split_fingerprints_and_affinities_b5_b12
    micro, catalog = mb_pack["micro"], mb_pack["catalog"]
    op_mode = str(models_ckpt["op_mode"])
    trans_params = extract_frozen_block_linear_params(wrapper)

    # Compute V8.4 View-A affinity matrix on train_fp_a strictly to diagnose V8.4 Slate-KL flattening
    comp_a_v84 = compute_split_fingerprints_and_affinities_b5_b12(
        "train_fp_a", catalog, probes, probe, phys, g2_b512_ckpt["bases"], float(mb_pack["eps0_rms"])
    )
    del g2_b512_ckpt

    # Section 1: Extract strictly intra-task full-197-token triggers, Grams & cross-layer transport sensitivity
    feat_A = extract_intra_task_split_features("train_fp_a", wrapper, experts, probe, probes, phys, catalog, trans_params, with_transport=True)
    feat_B = extract_intra_task_split_features("train_fp_b", wrapper, experts, probe, probes, phys, catalog)
    feat_val = extract_intra_task_split_features("val_b_fp", wrapper, experts, probe, probes, phys, catalog)
    feat_aud = extract_intra_task_split_features("audit3_int", wrapper, experts, probe, probes, phys, catalog)

    disc = discover_dual_view_intra_task_hierarchies(feat_A, feat_B, feat_val, catalog, fp_ab, comp_a_v84)
    hier_by_t = disc["hier_by_t"]
    for t_idx, task in enumerate(TASKS):
        assert hier_by_t[t_idx]["n_tree_edges"] >= 15, f"Too few tree edges on {task}: {hier_by_t[t_idx]['n_tree_edges']}"

    # Section 2: Evaluate Frozen V8.4 models + Train Exp-B Symmetric & Cone Encoders
    x_aud_in, s_aud_in = fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE)
    all_variants_eval = {}
    trained_state = {}
    train_summaries = {}

    for vname, g_key, geom in (
        ("frozen_v84_lorentz_64d", "lorentz_64d", "lorentz"),
        ("frozen_v84_euclidean_64d", "euclidean_64d", "euclidean"),
    ):
        fe = V83FactorEncoder(geometry=geom, lat_dim=64, op_mode=op_mode).to(DEVICE)
        fe.load_state_dict(models_ckpt["variants"][g_key]["phase2_frozen"]["encoder"])
        fe.eval().requires_grad_(False)
        with torch.no_grad():
            za = fe.encode(x_aud_in, s_aud_in)
            va = fe.manifold_to_tangent(za)
        all_variants_eval[vname] = evaluate_variant_on_blind_audit(vname, geom, za, va, hier_by_t, feat_aud)
        del fe

    train_specs = (
        ("expb_sym_hier_lorentz_64d", "lorentz", 64, False),
        ("expb_sym_hier_euclidean_64d", "euclidean", 64, False),
        ("expb_sym_hier_lorentz_16d", "lorentz", 16, False),
        ("expb_sym_hier_euclidean_16d", "euclidean", 16, False),
        ("expb_cone_lorentz_64d", "lorentz", 64, True),
    )
    enc_expb_lor64 = None
    for vname, geom, ldim, use_c in train_specs:
        fe, tr_s = train_exp_b_encoder(vname, geom, ldim, use_c, op_mode, fp_ab, ds_pack, hier_by_t, epochs=240)
        train_summaries[vname] = tr_s
        if vname == "expb_sym_hier_lorentz_64d":
            trained_state[vname] = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in fe.state_dict().items()}
        with torch.no_grad():
            za = fe.encode(x_aud_in, s_aud_in)
            va = fe.manifold_to_tangent(za)
        all_variants_eval[vname] = evaluate_variant_on_blind_audit(vname, geom, za, va, hier_by_t, feat_aud)
        if vname == "expb_sym_hier_lorentz_64d":
            enc_expb_lor64 = fe
        else:
            del fe

    # Same-init, same-data causal control: symmetric Slate-KL vs Exp-B hierarchy loss
    fe_ctrl, tr_ctrl = train_exp_b_slate_kl_control(
        "expb_ctrl_slate_kl_lorentz_64d", op_mode, fp_ab, ds_pack, comp_a_v84, catalog, epochs=240,
    )
    train_summaries["expb_ctrl_slate_kl_lorentz_64d"] = tr_ctrl
    with torch.no_grad():
        za_ctrl = fe_ctrl.encode(x_aud_in, s_aud_in)
        va_ctrl = fe_ctrl.manifold_to_tangent(za_ctrl)
    all_variants_eval["expb_ctrl_slate_kl_lorentz_64d"] = evaluate_variant_on_blind_audit(
        "expb_ctrl_slate_kl_lorentz_64d", "lorentz", za_ctrl, va_ctrl, hier_by_t, feat_aud,
    )
    del fe_ctrl

    # Decodability Preservation on expb_sym_hier_lorentz_64d
    dec_pres = train_and_verify_expb_decodability(
        enc_expb_lor64, fp_ab, ds_pack, mb_pack, wrapper, heads, probe, probes, phys, catalog,
    )
    del enc_expb_lor64
    torch.cuda.empty_cache()

    # Section 3: Blind audit3_int Functional Containment, Sibling Separability & Real 8-Block CLIP Causal Ablations
    func_causal = evaluate_functional_and_clip_causal_pillars(
        hier_by_t, feat_aud, wrapper, heads, probe, probes, phys, micro, catalog,
    )

    trees_save = {
        t_idx: {
            "task": ht["task"], "fids": ht["fids"], "n_ft": ht["n_ft"],
            "parent_of": ht["parent_of"], "children_of": ht["children_of"],
            "hier_nodes": ht["hier_nodes"], "depth": ht["depth"],
            "dist_tree": ht["dist_tree"], "sibling_pairs": ht["sibling_pairs"],
            "branch_parents": ht["branch_parents"],
        }
        for t_idx, ht in hier_by_t.items()
    }
    atomic_save(trees_save, ARTIFACTS_DIR / "exp_b_hier_trees.pt")

    ckpt_path = ARTIFACTS_DIR / "exp_b_hierarchy_encoders.pt"
    atomic_save({"op_mode": op_mode, "encoders": trained_state}, ckpt_path)
    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    assert ckpt_mb < 30.0, f"Artifact exceeds size limit: {ckpt_mb:.2f} MiB"

    prov = compute_transitive_stage_provenance(
        "ExpB_IntraTask_Hyperbolic_Capability_Hierarchy",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "v83_step4_H_unified": EXPECTED_V83_H_UNIFIED},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"scope": "Experiment_B_ONLY", "strictly_intra_task": True, "zero_radial_forcing_on_sym": True, "epochs": 240},
    )

    report = {
        "benchmark": "Experiment_B_Intra_Task_Hyperbolic_Capability_Hierarchy",
        "scope": "EXPERIMENT_B_ONLY_INTRA_TASK",
        "data_split_isolation": isolation,
        "section1_discovery_and_v84_flatness_diagnosis": disc["diagnosis"],
        "section2_training_summaries": train_summaries,
        "section2_decodability_preservation_sym_lorentz_64d": dec_pres,
        "section3_geometric_hierarchy_blind_audit3_int": all_variants_eval,
        "section3_functional_and_real_clip_causal_blind_audit3_int": func_causal,
        "artifact_size_mib": round(ckpt_mb, 2),
        "provenance": prov,
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    out_path = REPORTS_DIR / "exp_b_intra_task_hierarchy_report.json"
    atomic_json(report, out_path)
    print(f"\n[ExpB] ALL COMPLETE in {time.time()-t0:.1f}s -> {out_path} (ckpt={ckpt_mb:.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
