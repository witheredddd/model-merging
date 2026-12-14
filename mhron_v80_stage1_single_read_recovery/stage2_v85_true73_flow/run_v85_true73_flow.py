"""MHRON V8.5: True 7.3 3x3 (Expert Trajectory x Input Image Domain) Shared-Bank Cross-Layer Flow
and Clean L1-L4 / Joint Hyperbolic Alignment / Real 8-Block CLIP Family Audit.

Strict protocol:
  1. True 7.3 (s = expert trajectory, t = input image domain) 3x3 matrix over FULL 197 tokens.
  2. Whole shared bank routing B_l: C_l -> C_{l+1} (never sliced by factor task) with W_{s,t} (2/3 diag, 1/6 off).
  3. 100% FULL RW Read bucket evaluation (ZERO Q_FLOW_PRIM=12 truncation).
  4. Compares Frozen Lorentz-64D vs Joint (Unfrozen) Lorentz-64D vs Joint (Unfrozen) Euclidean-64D
     with unbroken L_flow -> B_l -> v_live -> enc causal gradient chain.
  5. Clean separated L1-L4 ledgers: Primary `routed_73_strict_counts` forbids unrouted potential VJP
     or cross-task effects from inflating L3; `intra_only_potential_vjp_counts` and
     `cross_task_separate_ledger` reported separately.
  6. Zero modifications to frozen directories; `test_dataset_loads == 0`.
"""
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_MHRON_V60 = _REPO_ROOT.parent / "mhron_v60"
if str(_MHRON_V60) not in sys.path:
    sys.path.insert(0, str(_MHRON_V60))

import stage1_single_read_support as sup
from phase0_probe_ops import extract_frozen_block_linear_params, run_expert_trajectories
from stage2_b5_b12 import REPORTS_DIR as B512_REPORTS_DIR
from stage2_exp_b_hierarchy import ARTIFACTS_DIR as EXPB_ARTIFACTS_DIR
from stage2_pre_ec.provenance_v82 import (
    check_disk_budget,
    compute_transitive_stage_provenance,
    verify_four_way_split_isolation,
)
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import euclidean_dist_sq_matrix, exp_origin, lorentz_dist_sq_matrix
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)
from stage2_v83 import ARTIFACTS_DIR as V83_ARTIFACTS_DIR, B512_CACHE_DIR, BLOCKS_8, V83_CACHE_DIR
from stage2_v83.step1_v83_microbasis_and_dataset import collapse_alpha_to_unique_rw_slots
from stage2_v83.step3_v83_g2_flow_and_decoder import (
    JumpReLUSTEFn,
    V83CrossLayerFlow,
    V83FactorEncoder,
    transport_y_to_hln2,
)
from stage2_v83.step4_v83_blind_audit_and_73_families import (
    _greedy_weighted_modularity,
    evaluate_full_clip_rw_tasks,
)
from stage2_v84.step1_v84_region_decoder_train import EXPECTED_V83_H_UNIFIED
from stage2_v85_true73_flow import ARTIFACTS_DIR, REPORTS_DIR


def native_priority_weight_matrix(n_tasks: int = 3, alpha_cross: float = 0.25, device=None) -> torch.Tensor:
    denom = 1.0 + max(0, n_tasks - 1) * float(alpha_cross)
    w = torch.full((n_tasks, n_tasks), float(alpha_cross) / denom, dtype=torch.float32, device=device)
    w.fill_diagonal_(1.0 / denom)
    return w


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


# ---------------------------------------------------------------------------
# Full-RW Bucket Construction (Zero Q_FLOW_PRIM Truncation)
# ---------------------------------------------------------------------------

def build_full_rw_buckets_for_block(
    dst_b: int,
    catalog: List[dict],
    micro: dict,
    phys: dict,
    bucket_size: int = 24,
    max_cells: int = 1024,
) -> List[dict]:
    """Partition all C_{l+1} shared-bank factors into adaptive cell-capped full-RW buckets (ZERO truncation)."""
    factors = [it for it in catalog if it["block"] == dst_b]
    # Sort by number of primitives so tight buckets minimize padding and large-q outliers get bv=1
    factors.sort(key=lambda it: (len(it["prim_ids"]), it["fid"]))
    th_by_t = {t: phys["thetas"][(dst_b, t)] for t in range(3)}

    groups: List[List[dict]] = []
    cur_g: List[dict] = []
    for it in factors:
        q_next = len(it["prim_ids"])
        if cur_g and ((len(cur_g) + 1) * q_next > max_cells or len(cur_g) >= bucket_size):
            groups.append(cur_g)
            cur_g = [it]
        else:
            cur_g.append(it)
    if cur_g:
        groups.append(cur_g)

    buckets = []
    for sub in groups:
        bv = len(sub)
        q_max_b = max(len(it["prim_ids"]) for it in sub)

        d_loc = torch.empty(bv, dtype=torch.long)
        fids_b = torch.empty(bv, dtype=torch.long)
        task_b = torch.empty(bv, dtype=torch.long)
        r_b = torch.zeros((bv, q_max_b, 768), dtype=torch.float32)
        b_b = torch.zeros((bv, q_max_b), dtype=torch.float32)
        t_b = torch.zeros((bv, q_max_b), dtype=torch.float32)
        pw_b = torch.zeros((bv, q_max_b), dtype=torch.float32)
        sc_b = torch.zeros((bv, q_max_b), dtype=torch.float32)
        w_eff_b = torch.zeros((bv, q_max_b, 768), dtype=torch.float32)
        valid_b = torch.zeros((bv, q_max_b), dtype=torch.float32)

        for vi, it in enumerate(sub):
            ti = int(it["task_idx"])
            th = th_by_t[ti]
            pids = it["prim_ids"]
            k = int(len(pids))
            pw = it["prim_weights"] * float(it["gamma"])
            w_raw = th[pids, 770:]
            w_n = w_raw.norm(dim=1)

            d_loc[vi] = int(micro["fid_to_blk_pos"][it["fid"]][1])
            fids_b[vi] = int(it["fid"])
            task_b[vi] = ti
            r_b[vi, :k] = th[pids, :768]
            b_b[vi, :k] = th[pids, 768]
            t_b[vi, :k] = th[pids, 769]
            pw_b[vi, :k] = pw
            sc_b[vi, :k] = pw.abs() * w_n
            w_eff_b[vi, :k] = w_raw * pw[:, None]
            valid_b[vi, :k] = 1.0

        buckets.append({
            "d_loc": d_loc,
            "fids": fids_b,
            "task_idx": task_b,
            "r_b": r_b,
            "b_b": b_b,
            "t_b": t_b,
            "pw_b": pw_b,
            "sc_b": sc_b,
            "w_eff_b": w_eff_b.half(),
            "valid_b": valid_b,
            "q_max": q_max_b,
        })
    return buckets


def _select_domain_ordered_indices(
    probes: dict,
    split_specs: Sequence[Tuple[str, int]],
    seed: int,
) -> Tuple[torch.Tensor, int]:
    """Select balanced per-domain image indices ordered strictly as [domain 0 | domain 1 | domain 2]."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    gidx_by_dom = {t: [] for t in range(3)}
    for sp_name, n_per_dom in split_specs:
        meta = probes["splits"][sp_name]
        for t in range(3):
            pos_t = torch.where(meta["task_ids"] == t)[0]
            perm = pos_t[torch.randperm(int(pos_t.numel()), generator=rng)[:n_per_dom]]
            gidx_by_dom[t].append(meta["global_indices"][perm])
    dom_cat = [torch.cat(gidx_by_dom[t], dim=0) for t in range(3)]
    n_imgs_per_dom = int(dom_cat[0].numel())
    assert all(int(x.numel()) == n_imgs_per_dom for x in dom_cat)
    return torch.cat(dom_cat, dim=0), n_imgs_per_dom


@torch.no_grad()
def build_true73_3x3_cache(
    tag: str,
    split_specs: Sequence[Tuple[str, int]],
    seed: int,
    wrapper,
    experts: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    catalog: List[dict],
    micro: dict,
    buckets_by_l: Dict[int, List[dict]],
    img_transport_bs: int = 6,
) -> dict:
    """
    Build True 7.3 (s = expert trajectory, t = domain) 3x3 FULL-197-token + FULL-RW bucket cache in RAM.
    Zero test_dataset access, zero Q_FLOW_PRIM truncation, <= 4 GiB VRAM.
    """
    t0 = time.time()
    gidx_ordered, n_imgs_dom = _select_domain_ordered_indices(probes, split_specs, seed)
    b_imgs = int(gidx_ordered.numel())
    n_tok_dom = n_imgs_dom * 197
    n_tok_tot = b_imgs * 197
    trans_params = extract_frozen_block_linear_params(wrapper)

    # Run expert trajectories in safe mini-batches and concat on CPU
    h_ln2_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8))}
    h_cf_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8) - 1)}
    attn_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8) - 1)}
    s1_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8) - 1)}
    s2_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in range(len(BLOCKS_8) - 1)}

    for p0 in range(0, b_imgs, img_transport_bs):
        p1 = min(b_imgs, p0 + img_transport_bs)
        hb4_b = probe["hb4"][:, gidx_ordered[p0:p1]].to(DEVICE)
        tr = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)
        for l in range(len(BLOCKS_8)):
            h_ln2_by_l[l].append(tr["h_ln2"][l].cpu())
            if l < len(BLOCKS_8) - 1:
                h_cf_by_l[l].append(tr["h_cf_next"][l].cpu())
                attn_by_l[l].append(tr["attn_w"][l].cpu())
                s1_by_l[l].append(tr["std_ln1"][l].cpu())
                s2_by_l[l].append(tr["std_ln2"][l].cpu())
        del hb4_b, tr
        torch.cuda.empty_cache()

    h_ln2_cpu = {l: torch.cat(h_ln2_by_l[l], dim=1) for l in range(len(BLOCKS_8))}       # [3_exp, B_imgs, 197, 768]
    h_cf_cpu = {l: torch.cat(h_cf_by_l[l], dim=1) for l in range(len(BLOCKS_8) - 1)}    # [3_exp, B_imgs, 197, 768]
    attn_cpu = {l: torch.cat(attn_by_l[l], dim=1) for l in range(len(BLOCKS_8) - 1)}    # [3_exp, B_imgs, 12, 197, 197]
    s1_cpu = {l: torch.cat(s1_by_l[l], dim=1) for l in range(len(BLOCKS_8) - 1)}        # [3_exp, B_imgs, 197, 1]
    s2_cpu = {l: torch.cat(s2_by_l[l], dim=1) for l in range(len(BLOCKS_8) - 1)}        # [3_exp, B_imgs, 197, 1]
    del h_ln2_by_l, h_cf_by_l, attn_by_l, s1_by_l, s2_by_l

    ty_shared: Dict[Tuple[int, int], torch.Tensor] = {}
    h_dst_pair: Dict[Tuple[int, int], torch.Tensor] = {}
    h_cf_pair: Dict[Tuple[int, int], torch.Tensor] = {}
    den_pre_tot = torch.zeros((len(BLOCKS_8) - 1, 3, 3), dtype=torch.float64)
    den_act_tot = torch.zeros((len(BLOCKS_8) - 1, 3, 3), dtype=torch.float64)

    for l_idx in range(len(BLOCKS_8) - 1):
        src_b = BLOCKS_8[l_idx]
        tp = trans_params[l_idx]
        src_factors = [it for it in catalog if it["block"] == src_b]
        src_factors.sort(key=lambda it: micro["fid_to_blk_pos"][it["fid"]][1])
        # Verify alignment with micro["fids_by_block"][src_b]
        c_src_all = len(src_factors)
        assert [it["fid"] for it in src_factors] == micro["fids_by_block"][src_b]

        bks = buckets_by_l[l_idx]
        for s in range(3):
            # Transport ALL shared src_factors in block src_b under expert trajectory s
            ty_chunks = []
            for p0 in range(0, b_imgs, img_transport_bs):
                p1 = min(b_imgs, p0 + img_transport_bs)
                b_cur = p1 - p0
                h_sc = h_ln2_cpu[l_idx][s, p0:p1].reshape(-1, 768).float().to(DEVICE)
                y_src = torch.empty((b_cur, 197, c_src_all, 768), device=DEVICE, dtype=torch.float32)
                for src_t in range(3):
                    th_st = phys["thetas"][(src_b, src_t)].to(DEVICE)
                    a_st = activate_phys(h_sc, th_st)
                    for ui, uf in enumerate(src_factors):
                        if int(uf["task_idx"]) != src_t:
                            continue
                        pids = uf["prim_ids"].to(DEVICE)
                        pw = uf["prim_weights"].to(DEVICE) * float(uf["gamma"])
                        y_src[:, :, ui, :] = ((a_st[:, pids] * pw[None, :]) @ th_st[pids, 770:]).view(b_cur, 197, 768)
                    del a_st, th_st
                del h_sc
                ty_c = transport_y_to_hln2(
                    y_src,
                    attn_cpu[l_idx][s, p0:p1].to(DEVICE),
                    s1_cpu[l_idx][s, p0:p1].to(DEVICE),
                    s2_cpu[l_idx][s, p0:p1].to(DEVICE),
                    tp["ln1_w"], tp["ov_h"], tp["ls1_w"], tp["ln2_w"], chunk_c=4,
                )
                ty_chunks.append(ty_c.half().cpu())
                del y_src, ty_c
                torch.cuda.empty_cache()

            ty_shared[(l_idx, s)] = torch.cat(ty_chunks, dim=0)  # [N_tok_tot, C_src_all, 768] FP16 CPU
            del ty_chunks

            # Store only compact FP16 [N_tok_tot, 768] tensors (saves 80+ GiB vs storing padded bucket targets)
            h_dst_cpu_s = h_ln2_cpu[l_idx + 1][s].reshape(n_tok_tot, 768)
            h_cf_cpu_s = h_cf_cpu[l_idx][s].reshape(n_tok_tot, 768)
            h_dst_pair[(l_idx, s)] = h_dst_cpu_s.half().clone()
            h_cf_pair[(l_idx, s)] = h_cf_cpu_s.half().clone()

            h_dst_s = h_dst_cpu_s.float().to(DEVICE)
            h_cf_s = h_cf_cpu_s.float().to(DEVICE)
            dh_s = h_dst_s - h_cf_s

            for bki, bk in enumerate(bks):
                r_b = bk["r_b"].to(DEVICE)       # [bv, q, 768]
                b_b = bk["b_b"].to(DEVICE)       # [bv, q]
                t_b = bk["t_b"].to(DEVICE)       # [bv, q]
                sc_b = bk["sc_b"].to(DEVICE)     # [bv, q] (0 on padded slots)
                pre_cf = torch.einsum("nd,vqd->nvq", h_cf_s, r_b) + b_b.unsqueeze(0)
                pre_real = torch.einsum("nd,vqd->nvq", h_dst_s, r_b) + b_b.unsqueeze(0)
                dpre_true = torch.einsum("nd,vqd->nvq", dh_s, r_b)
                a_cf = pre_cf * (pre_cf > t_b.unsqueeze(0)).float()
                a_real = pre_real * (pre_real > t_b.unsqueeze(0)).float()
                da_true = a_real - a_cf
                m_u = ((pre_real > t_b.unsqueeze(0)) | (pre_cf > t_b.unsqueeze(0)))

                # Exact full-bank per-domain denominators for (l_idx, s, t)
                sc_5d = sc_b.view(1, 1, -1, bk["q_max"])
                dp_t = (dpre_true.view(3, n_tok_dom, -1, bk["q_max"]) * m_u.view(3, n_tok_dom, -1, bk["q_max"]).float() * sc_5d).square().sum(dim=(1, 2, 3)).double().cpu()
                da_t = (da_true.view(3, n_tok_dom, -1, bk["q_max"]) * sc_5d).square().sum(dim=(1, 2, 3)).double().cpu()
                den_pre_tot[l_idx, s] += dp_t
                den_act_tot[l_idx, s] += da_t
            del h_dst_s, h_cf_s, dh_s
            torch.cuda.empty_cache()

    del h_ln2_cpu, h_cf_cpu, attn_cpu, s1_cpu, s2_cpu
    gc.collect()
    print(
        f"[V8.5 True73 Cache {tag:5s}] {b_imgs} imgs ({n_imgs_dom}/dom x 197 = {n_tok_tot} toks, FULL RW) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "n_imgs_dom": n_imgs_dom,
        "n_tok_dom": n_tok_dom,
        "n_tok_tot": n_tok_tot,
        "ty_shared": ty_shared,
        "h_dst": h_dst_pair,
        "h_cf": h_cf_pair,
        "den_pre_tot": den_pre_tot.clamp_min(1e-6),
        "den_act_tot": den_act_tot.clamp_min(1e-6),
    }


def _eval_3x3_bucket_err(
    b_sub: torch.Tensor,
    ty_s_flat: torch.Tensor,
    h_dst_s: torch.Tensor,
    h_cf_s: torch.Tensor,
    dh_s: torch.Tensor,
    r_b: torch.Tensor,
    b_b: torch.Tensor,
    t_b: torch.Tensor,
    sc_b: torch.Tensor,
    n_tok_dom: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return unnormalized [3_doms] FP32 squared errors computed on GPU directly from compact (h_dst_s, h_cf_s)."""
    bv, q_m = r_b.shape[0], r_b.shape[1]
    n_tok_tot = 3 * n_tok_dom
    with torch.no_grad():
        r_flat = r_b.reshape(bv * q_m, 768)
        b_flat = b_b.reshape(1, bv * q_m)
        pre_cf = (h_cf_s @ r_flat.T + b_flat).view(-1, bv, q_m)
        pre_real = (h_dst_s @ r_flat.T + b_flat).view(-1, bv, q_m)
        dpre_true = (dh_s @ r_flat.T).view(-1, bv, q_m)
        t_u = t_b.unsqueeze(0)
        a_cf = pre_cf * (pre_cf > t_u).float()
        da_true = pre_real * (pre_real > t_u).float() - a_cf
        m_u = ((pre_real > t_u) | (pre_cf > t_u)).float()

    dh_v = (b_sub @ ty_s_flat).view(bv, n_tok_tot, 768)
    dpre_hat = torch.bmm(dh_v, r_b.transpose(1, 2)).transpose(0, 1)
    u_hat = pre_cf + dpre_hat
    a_hat = JumpReLUSTEFn.apply(u_hat, t_b.unsqueeze(0), 0.10)
    da_hat = a_hat - a_cf

    sc_5d = sc_b.view(1, 1, bv, q_m)
    err_pre = ((dpre_hat - dpre_true) * m_u).view(3, n_tok_dom, bv, q_m) * sc_5d
    err_act = (da_hat - da_true).view(3, n_tok_dom, bv, q_m) * sc_5d
    return err_pre.square().sum(dim=(1, 2, 3)), err_act.square().sum(dim=(1, 2, 3))


@torch.no_grad()
def evaluate_true73_val(
    flow: V83CrossLayerFlow,
    v_mat: torch.Tensor,
    va_cache: dict,
    buckets_by_l: Dict[int, List[dict]],
    fids_by_b: Dict[int, torch.Tensor],
    w_st: torch.Tensor,
) -> dict:
    flow.eval()
    n_td = va_cache["n_tok_dom"]
    fvu_mat = torch.zeros((len(BLOCKS_8) - 1, 3, 3), dtype=torch.float64)
    for l_idx in range(len(BLOCKS_8) - 1):
        v_src = v_mat[fids_by_b[BLOCKS_8[l_idx]]]
        v_dst = v_mat[fids_by_b[BLOCKS_8[l_idx + 1]]]
        b_full, _ = flow.compute_attention(v_src, v_dst, l_idx, update_ema=False)
        bks = buckets_by_l[l_idx]
        for s in range(3):
            ty_s_flat = va_cache["ty_flat"][(l_idx, s)].to(DEVICE).float()
            h_dst_s = va_cache["h_dst"][(l_idx, s)].to(DEVICE).float()
            h_cf_s = va_cache["h_cf"][(l_idx, s)].to(DEVICE).float()
            dh_s = h_dst_s - h_cf_s
            ea_s = torch.zeros(3, dtype=torch.float64, device=DEVICE)
            for bki, bk in enumerate(bks):
                d_loc = bk["d_loc"]
                _, ea = _eval_3x3_bucket_err(
                    b_full[d_loc], ty_s_flat, h_dst_s, h_cf_s, dh_s,
                    bk["r_b"], bk["b_b"], bk["t_b"], bk["sc_b"], n_td,
                )
                ea_s += ea.double()
            da = va_cache["den_act_tot"][l_idx, s].to(DEVICE)
            # Track exact l_act FVU matrix [3_doms]
            fvu_mat[l_idx, s] = (ea_s / da).cpu()
            del ty_s_flat, h_dst_s, h_cf_s, dh_s
    mat_3x3 = fvu_mat.mean(dim=0)  # [3_exp, 3_dom]
    w_st_cpu = w_st.cpu().double()
    w_score = float((mat_3x3 * w_st_cpu).sum().item() / 3.0)
    diag_fvu = float(mat_3x3.diagonal().mean().item())
    off_mask = ~torch.eye(3, dtype=torch.bool)
    off_fvu = float(mat_3x3[off_mask].mean().item())
    return {
        "val_w_fvu": round(w_score, 5),
        "val_on_domain_fvu": round(diag_fvu, 5),
        "val_off_domain_fvu": round(off_fvu, 5),
        "val_3x3_matrix": [[round(float(mat_3x3[s, t]), 5) for t in range(3)] for s in range(3)],
    }


def train_v85_flow_variant(
    vname: str,
    geometry: str,
    joint_enc: bool,
    init_enc_state: dict,
    op_mode: str,
    fp_ab: dict,
    ds_pack: dict,
    tr_3x3: dict,
    va_3x3: dict,
    buckets_by_l: Dict[int, List[dict]],
    micro: dict,
    catalog: List[dict],
    epochs: int = 140,
    seed: int = 2026,
) -> Tuple[V83FactorEncoder, V83CrossLayerFlow, dict]:
    """Train Frozen or Joint (Unfrozen L_flow -> B_l -> v_live -> enc) True 7.3 3x3 Flow."""
    t0 = time.time()
    torch.manual_seed(seed)
    n_f_by_blk = {b: len(micro["fids_by_block"][b]) for b in BLOCKS_8}
    fids_by_b = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    w_st = native_priority_weight_matrix(3, alpha_cross=0.25, device=DEVICE)

    enc = V83FactorEncoder(geometry=geometry, lat_dim=64, op_mode=op_mode).to(DEVICE)
    enc.load_state_dict(init_enc_state)

    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    xB, sB = fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE)
    xVal, sVal = fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)
    real_sub = ds_pack["real_subviews"]
    subA = [(real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE)) for k in sorted(real_sub) if k.startswith("A_sub")]
    subB = [(real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE)) for k in sorted(real_sub) if k.startswith("B_sub")]

    with torch.no_grad():
        enc.eval()
        z_init_A = enc.encode(xA, sA)
        v_init_A = enc.manifold_to_tangent(z_init_A)
        v_init_B = enc.manifold_to_tangent(enc.encode(xB, sB))
        v_init_val = enc.manifold_to_tangent(enc.encode(xVal, sVal))

        # Precompute intra-task pairwise initial distances for soft G2 stability anchor during joint training
        t_fids = [torch.tensor([it["fid"] for it in catalog if it["task_idx"] == ti], device=DEVICE, dtype=torch.long) for ti in range(3)]
        d_init_t = []
        for f_ti in t_fids:
            z_ti = z_init_A[f_ti]
            d_ti = (lorentz_dist_sq_matrix(z_ti, z_ti) if geometry == "lorentz" else euclidean_dist_sq_matrix(z_ti, z_ti)).clamp_min(0.0).sqrt()
            d_init_t.append(d_ti)

    flow = V83CrossLayerFlow(geometry=geometry, lat_dim=64, n_factors_by_block=n_f_by_blk).to(DEVICE)
    flow.calibrate_tau_({b: v_init_A[fids_by_b[b]] for b in BLOCKS_8}, target_in_deg=8.0)

    if joint_enc:
        enc.requires_grad_(True)
        opt = torch.optim.AdamW(
            [
                {"params": list(flow.parameters()), "lr": 1.5e-3},
                {"params": list(enc.parameters()), "lr": 3.0e-4},
            ],
            weight_decay=1e-4,
        )
    else:
        enc.eval().requires_grad_(False)
        opt = torch.optim.AdamW(flow.parameters(), lr=1.5e-3, weight_decay=1e-4)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    n_td_tr = tr_3x3["n_tok_dom"]

    best_sc = float("inf")
    best_ep = 0
    best_flow_st = copy.deepcopy(flow.state_dict())
    best_enc_st = copy.deepcopy(enc.state_dict())
    best_stats = {}

    for ep in range(1, epochs + 1):
        flow.train()
        opt.zero_grad(set_to_none=True)

        if joint_enc:
            enc.train()
            xa_in, sa_in = (xA, sA) if ep % 3 == 1 else subA[(ep - 1) % len(subA)]
            xb_in, sb_in = (xB, sB) if ep % 3 == 2 else subB[(ep - 1) % len(subB)]
            vA_live = enc.forward_tangent(xa_in, sa_in)
            vB_live = enc.forward_tangent(xb_in, sb_in)
            zA_live = exp_origin(vA_live) if geometry == "lorentz" else vA_live
            zB_live = exp_origin(vB_live) if geometry == "lorentz" else vB_live
            v_flow_live = vA_live if ep % 2 == 1 else vB_live

            # Dual-view + G2 relational anchor preventing collapse while allowing causal Flow reshaping
            l_view = enc.dist_sq(zA_live, zB_live).mean()
            l_g2_pres = vA_live.new_zeros(())
            z_cur = zA_live if ep % 2 == 1 else zB_live
            for ti, f_ti in enumerate(t_fids):
                z_ti = z_cur[f_ti]
                d_sq_ti = lorentz_dist_sq_matrix(z_ti, z_ti) if geometry == "lorentz" else euclidean_dist_sq_matrix(z_ti, z_ti)
                eye_ti = torch.eye(len(f_ti), device=DEVICE, dtype=torch.bool)
                d_cur = d_sq_ti.clamp_min(1e-6).sqrt()
                diff_d = (d_cur - d_init_t[ti]).masked_fill(eye_ti, 0.0)
                l_g2_pres = l_g2_pres + diff_d.square().mean() / 3.0
            l_iso = 1e-3 * 0.5 * (vA_live.square().sum(dim=-1).mean() + vB_live.square().sum(dim=-1).mean())
            loss_surrogate = 0.25 * (0.5 * l_view + 0.5 * l_g2_pres) + l_iso
        else:
            v_flow_live = v_init_A if ep % 2 == 1 else v_init_B
            loss_surrogate = v_flow_live.new_zeros(())

        # Full 7-transition 3x3 shared-bank gradient accumulation with unbroken chain L_flow -> B_l -> v_flow_live -> enc
        for l_idx in range(len(BLOCKS_8) - 1):
            v_src = v_flow_live[fids_by_b[BLOCKS_8[l_idx]]]
            v_dst = v_flow_live[fids_by_b[BLOCKS_8[l_idx + 1]]]
            b_full, _ = flow.compute_attention(v_src, v_dst, l_idx, update_ema=True)
            b_grad = torch.zeros_like(b_full)
            bks = buckets_by_l[l_idx]

            for s in range(3):
                ty_s_flat = tr_3x3["ty_flat"][(l_idx, s)].float()
                h_dst_s = tr_3x3["h_dst"][(l_idx, s)].float()
                h_cf_s = tr_3x3["h_cf"][(l_idx, s)].float()
                dh_s = h_dst_s - h_cf_s
                dp = tr_3x3["den_pre_tot"][l_idx, s]  # [3_dom] on GPU
                da = tr_3x3["den_act_tot"][l_idx, s]  # [3_dom] on GPU
                w_row = w_st[s]  # [3_dom]
                for bki, bk in enumerate(bks):
                    d_loc = bk["d_loc"]
                    b_sub = b_full.detach()[d_loc].requires_grad_(True)
                    ep_d, ea_d = _eval_3x3_bucket_err(
                        b_sub, ty_s_flat, h_dst_s, h_cf_s, dh_s,
                        bk["r_b"], bk["b_b"], bk["t_b"], bk["sc_b"], n_td_tr,
                    )
                    loss_bk = ((w_row / 21.0) * (0.5 * (ep_d / dp) + 0.5 * (ea_d / da))).sum()
                    loss_bk.backward()
                    b_grad[d_loc] += b_sub.grad
                del ty_s_flat, h_dst_s, h_cf_s, dh_s
            loss_surrogate = loss_surrogate + (b_full * b_grad).sum()
        loss_surrogate.backward()

        params_clip = list(flow.parameters()) + (list(enc.parameters()) if joint_enc else [])
        torch.nn.utils.clip_grad_norm_(params_clip, 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            if joint_enc:
                enc.eval()
                with torch.no_grad():
                    v_va_now = enc.manifold_to_tangent(enc.encode(xVal, sVal))
            else:
                v_va_now = v_init_val
            st_v = evaluate_true73_val(flow, v_va_now, va_3x3, buckets_by_l, fids_by_b, w_st)
            print(f"    [{vname} ep={ep:3d}/{epochs}] val_W={st_v['val_w_fvu']:.5f} (on={st_v['val_on_domain_fvu']:.5f}, elapsed={time.time()-t0:.1f}s)", flush=True)
            if st_v["val_w_fvu"] < best_sc:
                best_sc = st_v["val_w_fvu"]
                best_ep = ep
                best_flow_st = copy.deepcopy(flow.state_dict())
                best_enc_st = copy.deepcopy(enc.state_dict())
                best_stats = st_v

    enc.load_state_dict(best_enc_st)
    flow.load_state_dict(best_flow_st)
    enc.eval().requires_grad_(False)
    flow.eval().requires_grad_(False)
    print(
        f"  [V8.5 Train {vname:28s}] ep={best_ep:3d} val_W={best_stats['val_w_fvu']:.4f} "
        f"(on_dom={best_stats['val_on_domain_fvu']:.4f}, off_dom={best_stats['val_off_domain_fvu']:.4f}) time={time.time()-t0:.1f}s",
        flush=True,
    )
    return enc, flow, {
        "variant": vname,
        "geometry": geometry,
        "joint_unfrozen_encoder": bool(joint_enc),
        "best_epoch": best_ep,
        **best_stats,
        "runtime_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Blind `audit3_int` Complete Audit (Full 197-Tok x 100%-Full RW, Zero Truncation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_blind_audit_all_models(
    model_specs: List[Tuple[str, str, V83FactorEncoder, V83CrossLayerFlow]],
    z_frozen_lor_aud: torch.Tensor,
    hier_trees: Optional[dict],
    fp_ab: dict,
    wrapper,
    experts: dict,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    micro: dict,
    catalog: List[dict],
    buckets_by_l: Dict[int, List[dict]],
    seed: int = 2026,
    n_shuf: int = 8,
) -> dict:
    """Streamed layer-by-layer blind `audit3_int` audit (48 balanced imgs x 197 tokens = 9,456 tokens, FULL RW)."""
    t0 = time.time()
    gidx_aud, n_imgs_dom = _select_domain_ordered_indices(probes, [("audit3_int", 16)], seed + 197)
    b_imgs = int(gidx_aud.numel())  # 48 images
    n_tok_dom = n_imgs_dom * 197    # 3,152 toks per domain
    n_tok_tot = b_imgs * 197        # 9,456 toks total
    trans_params = extract_frozen_block_linear_params(wrapper)
    w_st_np = np.array([[2.0 / 3.0 if s == t else 1.0 / 6.0 for t in range(3)] for s in range(3)])
    n_f = len(catalog)
    fids_by_b = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}

    # Precompute full Stage-I CLIP RW logits & accuracy on audit3_int for family ablations
    base_slots = {}
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        alpha_t = micro["alpha_true_by_block"][b]
        for ti in range(3):
            t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == ti]
            base_slots[(b, ti)] = collapse_alpha_to_unique_rw_slots(
                alpha_t[t_pos].sum(dim=0), bas, bias_const=phys["biases"][(b, ti)], device=DEVICE, prune_eps=1e-12
            )
    acc_true_rw, lg_true_rw = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, base_slots, ("audit3_int",))
    logp_base = [F.log_softmax(lg, dim=-1) for lg in lg_true_rw]
    p_base = [lp.exp() for lp in logp_base]

    # Run experts and experts_zero trajectories in 16-image chunks on audit3_int
    experts_zero = {k: (torch.zeros_like(v) if isinstance(v, torch.Tensor) else v) for k, v in experts.items()}
    h_ln2_cpu = {l: [] for l in range(len(BLOCKS_8))}
    h_zero_cpu = {l: [] for l in range(len(BLOCKS_8))}
    h_cf_cpu = {l: [] for l in range(len(BLOCKS_8) - 1)}
    attn_cpu = {l: [] for l in range(len(BLOCKS_8) - 1)}
    s1_cpu = {l: [] for l in range(len(BLOCKS_8) - 1)}
    s2_cpu = {l: [] for l in range(len(BLOCKS_8) - 1)}

    for p0 in range(0, b_imgs, 16):
        p1 = min(b_imgs, p0 + 16)
        hb4_b = probe["hb4"][:, gidx_aud[p0:p1]].to(DEVICE)
        tr = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)
        trz = run_expert_trajectories(wrapper, hb4_b, experts_zero, return_counterfactual=False)
        for l in range(len(BLOCKS_8)):
            h_ln2_cpu[l].append(tr["h_ln2"][l].cpu())
            h_zero_cpu[l].append(trz["h_ln2"][l].cpu())
            if l < len(BLOCKS_8) - 1:
                h_cf_cpu[l].append(tr["h_cf_next"][l].cpu())
                attn_cpu[l].append(tr["attn_w"][l].cpu())
                s1_cpu[l].append(tr["std_ln1"][l].cpu())
                s2_cpu[l].append(tr["std_ln2"][l].cpu())
        del hb4_b, tr, trz
        torch.cuda.empty_cache()

    h_ln2_all = {l: torch.cat(h_ln2_cpu[l], dim=1) for l in range(len(BLOCKS_8))}
    h_zero_all = {l: torch.cat(h_zero_cpu[l], dim=1) for l in range(len(BLOCKS_8))}
    h_cf_all = {l: torch.cat(h_cf_cpu[l], dim=1) for l in range(len(BLOCKS_8) - 1)}
    attn_all = {l: torch.cat(attn_cpu[l], dim=1) for l in range(len(BLOCKS_8) - 1)}
    s1_all = {l: torch.cat(s1_cpu[l], dim=1) for l in range(len(BLOCKS_8) - 1)}
    s2_all = {l: torch.cat(s2_cpu[l], dim=1) for l in range(len(BLOCKS_8) - 1)}
    del h_ln2_cpu, h_zero_cpu, h_cf_cpu, attn_cpu, s1_cpu, s2_cpu

    # Precompute Exp_up(fid) across all 9,456 audit3_int tokens & 100% RW primitives on own expert
    exp_up_by_fid = np.ones(n_f, dtype=np.float64)
    for l_idx in range(1, len(BLOCKS_8)):
        b_now = BLOCKS_8[l_idx]
        for bki, bk in enumerate(buckets_by_l[l_idx - 1]):
            fids_bk = bk["fids"]
            tasks_bk = bk["task_idx"]
            r_b = bk["r_b"].to(DEVICE)
            b_b = bk["b_b"].to(DEVICE)
            t_b = bk["t_b"].to(DEVICE)
            pw_b = bk["pw_b"].to(DEVICE)
            valid_b = bk["valid_b"].to(DEVICE)
            for s in range(3):
                mask_s = (tasks_bk == s)
                if not mask_s.any():
                    continue
                ht = h_ln2_all[l_idx][s].reshape(n_tok_tot, 768).float().to(DEVICE)
                hz = h_zero_all[l_idx - 1 + 1][s].reshape(n_tok_tot, 768).float().to(DEVICE)
                pt = F.linear(ht, r_b[mask_s].reshape(-1, 768), b_b[mask_s].reshape(-1)).view(n_tok_tot, -1, bk["q_max"])
                pz = F.linear(hz, r_b[mask_s].reshape(-1, 768), b_b[mask_s].reshape(-1)).view(n_tok_tot, -1, bk["q_max"])
                at = (pt * (pt > t_b[mask_s].unsqueeze(0)).float() * pw_b[mask_s].unsqueeze(0)).abs() * valid_b[mask_s].unsqueeze(0)
                az = (pz * (pz > t_b[mask_s].unsqueeze(0)).float() * pw_b[mask_s].unsqueeze(0)).abs() * valid_b[mask_s].unsqueeze(0)
                rt = at.sum(dim=-1)
                rz = az.sum(dim=-1)
                act_m = rt > 1e-6
                ratio_f = (torch.minimum(rz, rt) / rt.clamp_min(1e-8)) * act_m.float()
                cnt_m = act_m.float().sum(dim=0)
                frac_zero = ratio_f.sum(dim=0) / cnt_m.clamp_min(1.0)
                for ii, fid_v in enumerate(fids_bk[mask_s].tolist()):
                    if float(cnt_m[ii].item()) > 0.0:
                        exp_up_by_fid[fid_v] = max(0.0, min(1.0, 1.0 - float(frac_zero[ii].item())))
                del ht, hz
        torch.cuda.empty_cache()
    del h_zero_all

    # Encode z_aud, v_aud, z_val for every model and compute Audit C stats
    x_aud_in, s_aud_in = fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE)
    x_val_in, s_val_in = fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)

    per_model_state = {}
    for mname, geom, enc, flow in model_specs:
        za = enc.encode(x_aud_in, s_aud_in)
        zv = enc.encode(x_val_in, s_val_in)
        va = enc.manifold_to_tangent(za)
        d_av = enc.dist_sq_matrix(za, zv)
        cv_top1 = float((d_av.argmin(dim=1) == torch.arange(n_f, device=DEVICE)).float().mean().item())
        if geom == "lorentz":
            d_sh = lorentz_dist_sq_matrix(za, z_frozen_lor_aud).diagonal().clamp_min(0.0).sqrt().cpu().numpy()
        else:
            d_sh = np.zeros(n_f, dtype=np.float64)

        b_mats = []
        geo_sp_before, geo_sp_after = [], []
        for l_idx in range(len(BLOCKS_8) - 1):
            v_src = va[fids_by_b[BLOCKS_8[l_idx]]]
            v_dst = va[fids_by_b[BLOCKS_8[l_idx + 1]]]
            b_l, pi_l = flow.compute_attention(v_src, v_dst, l_idx, update_ema=False)
            b_mats.append(b_l.cpu())
            # Cross-layer alignment between learned routing pi_l[v, u] and -geodesic_dist(z_v, z_u)
            z_src = za[fids_by_b[BLOCKS_8[l_idx]]]
            z_dst = za[fids_by_b[BLOCKS_8[l_idx + 1]]]
            d_sd = (lorentz_dist_sq_matrix(z_dst, z_src) if geom == "lorentz" else euclidean_dist_sq_matrix(z_dst, z_src)).clamp_min(0.0).sqrt()
            geo_sp_after.append(_spearman_val(pi_l.reshape(-1).cpu().numpy(), (-d_sd).reshape(-1).cpu().numpy()))
            if geom == "lorentz":
                zf_src = z_frozen_lor_aud[fids_by_b[BLOCKS_8[l_idx]]]
                zf_dst = z_frozen_lor_aud[fids_by_b[BLOCKS_8[l_idx + 1]]]
                d_fsd = lorentz_dist_sq_matrix(zf_dst, zf_src).clamp_min(0.0).sqrt()
                geo_sp_before.append(_spearman_val(pi_l.reshape(-1).cpu().numpy(), (-d_fsd).reshape(-1).cpu().numpy()))

        # Experiment B tree hierarchy preservation on blind audit3_int z_aud
        expb_pres = {}
        if hier_trees is not None:
            rad_a = va.norm(dim=-1).cpu().numpy()
            rec1_l, rec5_l, auc_l, rm_l = [], [], [], []
            rng_hb = np.random.default_rng(seed + 5)
            for ti, ht in hier_trees.items():
                fids_t = ht["fids"]
                fids_g = torch.tensor(fids_t, device=DEVICE, dtype=torch.long)
                z_t = za[fids_g]
                d_m = (lorentz_dist_sq_matrix(z_t, z_t) if geom == "lorentz" else euclidean_dist_sq_matrix(z_t, z_t)).clamp_min(0.0).sqrt().cpu().numpy()
                np.fill_diagonal(d_m, np.inf)
                r_t = rad_a[fids_t]
                d_tr = ht["dist_tree"]
                pos_d, neg_d = [], []
                for ci, pi_p in ht["parent_of"].items():
                    row = d_m[ci]
                    ord_r = np.argsort(row)
                    rec1_l.append(float(pi_p == int(ord_r[0])))
                    rec5_l.append(float(pi_p in ord_r[:5]))
                    pos_d.append(float(row[pi_p]))
                    rm_l.append(float(r_t[ci] > r_t[pi_p]))
                    non_p = [j for j in range(ht["n_ft"]) if j != ci and j != pi_p and not (np.isfinite(d_tr[ci, j]) and d_tr[ci, j] <= 1.0)]
                    if non_p:
                        picks = rng_hb.choice(non_p, size=min(24, len(non_p)), replace=False)
                        neg_d.extend(row[picks].tolist())
                auc_l.append(_fast_auroc(-np.array(pos_d), -np.array(neg_d)))
            expb_pres = {
                "expb_parent_recall_at_1": round(float(np.mean(rec1_l)), 4),
                "expb_parent_recall_at_5": round(float(np.mean(rec5_l)), 4),
                "expb_parent_vs_nonanc_auroc": round(float(np.mean(auc_l)), 4),
                "expb_edge_r_child_gt_r_parent": round(float(np.mean(rm_l)), 4),
            }

        per_model_state[mname] = {
            "geometry": geom,
            "b_mats": b_mats,
            "radii": va.norm(dim=-1).cpu().numpy(),
            "audit_c": {
                "geodesic_shift_from_frozen_mean": round(float(d_sh.mean()), 4),
                "geodesic_shift_from_frozen_p90": round(float(np.quantile(d_sh, 0.90)), 4),
                "cross_view_top1_self_retrieval_acc": round(cv_top1, 4),
                "cross_layer_route_geodesic_spearman": round(float(np.mean(geo_sp_after)), 4),
                "cross_layer_route_vs_frozen_geodesic_spearman": round(float(np.mean(geo_sp_before)), 4) if geo_sp_before else None,
                "expb_intra_task_hierarchy_preservation": expb_pres,
            },
            # Audit A accumulators: own-expert and full-bank [s, t]
            "act_real": np.zeros((3, 3), dtype=np.float64),
            "act_shuf": np.zeros((3, 3), dtype=np.float64),
            "act_den": np.zeros((3, 3), dtype=np.float64),
            "vec_real": np.zeros((3, 3), dtype=np.float64),
            "vec_shuf": np.zeros((3, 3), dtype=np.float64),
            "vec_den": np.zeros((3, 3), dtype=np.float64),
            "own_vec_real": 0.0,
            "own_vec_shuf": 0.0,
            "own_vec_den": 0.0,
            "cross_mass": [],
            # Audit B node accumulators
            "node_energy": np.zeros(n_f, dtype=np.float64),
            "node_deep_res_num": np.zeros(n_f, dtype=np.float64),
            "node_deep_res_den": np.zeros(n_f, dtype=np.float64),
            "node_routed_err": np.zeros(n_f, dtype=np.float64),
            "node_routed_shuf_err": np.zeros(n_f, dtype=np.float64),
            "node_routed_den": np.zeros(n_f, dtype=np.float64),
            "node_has_l1": np.zeros(n_f, dtype=bool),
            "node_has_l2": np.zeros(n_f, dtype=bool),
            "node_routed_drop_max": np.zeros(n_f, dtype=np.float64),
            "node_intra_pot_vjp": np.zeros(n_f, dtype=np.float64),
            "node_cross_pot_vjp": np.zeros(n_f, dtype=np.float64),
            "node_cross_routed_err": np.zeros(n_f, dtype=np.float64),
            "node_cross_routed_shuf_err": np.zeros(n_f, dtype=np.float64),
            "node_cross_routed_den": np.zeros(n_f, dtype=np.float64),
            "l2_total_edges": 0,
            "l2_rad_ok": 0,
            "adj_sym": np.zeros((n_f, n_f), dtype=np.float64),
            "n_dag_edges": 0,
        }

    # Stream transitions l_idx = 0..6 one at a time
    gen = torch.Generator(device="cpu").manual_seed(seed + 850)
    for l_idx in range(len(BLOCKS_8) - 1):
        src_b = BLOCKS_8[l_idx]
        tp = trans_params[l_idx]
        src_factors = [it for it in catalog if it["block"] == src_b]
        src_factors.sort(key=lambda it: micro["fid_to_blk_pos"][it["fid"]][1])
        src_fids = [int(it["fid"]) for it in src_factors]
        src_t_arr = np.array([int(it["task_idx"]) for it in src_factors])
        dst_fids = micro["fids_by_block"][BLOCKS_8[l_idx + 1]]
        dst_t_arr = np.array([int(catalog[f]["task_idx"]) for f in dst_fids])
        c_src_all = len(src_factors)
        bks = buckets_by_l[l_idx]

        # Record cross-task routing mass fraction per model
        same_t_mat = torch.tensor((dst_t_arr[:, None] == src_t_arr[None, :]), dtype=torch.bool)
        for mname, st_m in per_model_state.items():
            bm = st_m["b_mats"][l_idx]
            st_m["cross_mass"].append(float(bm[~same_t_mat].sum() / bm.sum().clamp_min(1e-12)))

        perms_s = [torch.randperm(c_src_all, generator=gen).to(DEVICE) for _ in range(n_shuf)]

        for s in range(3):
            # Streamed full-197-token transport under expert s (chunks of 16 imgs)
            ty_chunks = []
            for p0 in range(0, b_imgs, 16):
                p1 = min(b_imgs, p0 + 16)
                b_cur = p1 - p0
                h_sc = h_ln2_all[l_idx][s, p0:p1].reshape(-1, 768).float().to(DEVICE)
                y_src = torch.empty((b_cur, 197, c_src_all, 768), device=DEVICE, dtype=torch.float32)
                for src_t in range(3):
                    th_st = phys["thetas"][(src_b, src_t)].to(DEVICE)
                    a_st = activate_phys(h_sc, th_st)
                    for ui, uf in enumerate(src_factors):
                        if int(uf["task_idx"]) != src_t:
                            continue
                        pids = uf["prim_ids"].to(DEVICE)
                        pw = uf["prim_weights"].to(DEVICE) * float(uf["gamma"])
                        y_src[:, :, ui, :] = ((a_st[:, pids] * pw[None, :]) @ th_st[pids, 770:]).view(b_cur, 197, 768)
                    del a_st, th_st
                del h_sc
                ty_c = transport_y_to_hln2(
                    y_src,
                    attn_all[l_idx][s, p0:p1].to(DEVICE),
                    s1_all[l_idx][s, p0:p1].to(DEVICE),
                    s2_all[l_idx][s, p0:p1].to(DEVICE),
                    tp["ln1_w"], tp["ov_h"], tp["ls1_w"], tp["ln2_w"], chunk_c=4,
                )
                ty_chunks.append(ty_c.half())
                del y_src, ty_c
                torch.cuda.empty_cache()

            # Chunk into 6 domain-aligned halves (~1,576 tokens each) + flattened FP16 [C_src, nt_c * 768] for zero-einsum bmm & low VRAM
            r_src_e = torch.empty((n_tok_tot, c_src_all), device=DEVICE, dtype=torch.float32)
            ty_flat_chunks = []
            chunk_sz = (n_tok_dom + 1) // 2
            for dom_t, ty_dom_h_raw in enumerate(ty_chunks):
                ty_dom_h = ty_dom_h_raw.reshape(n_tok_dom, c_src_all, 768)
                dom_off = dom_t * n_tok_dom
                for s0 in range(0, n_tok_dom, chunk_sz):
                    s1 = min(n_tok_dom, s0 + chunk_sz)
                    t0_g, t1_g = dom_off + s0, dom_off + s1
                    ty_sub_f = ty_dom_h[s0:s1].float()
                    r_src_e[t0_g:t1_g] = ty_sub_f.norm(dim=-1)
                    ty_cf_h = ty_sub_f.permute(1, 0, 2).contiguous().view(c_src_all, -1).half()
                    ty_flat_chunks.append((dom_t, t0_g, t1_g, ty_cf_h))
                    del ty_sub_f
            del ty_chunks
            torch.cuda.empty_cache()

            h_dst_s_cpu = h_ln2_all[l_idx + 1][s].reshape(n_tok_tot, 768)
            h_cf_s_cpu = h_cf_all[l_idx][s].reshape(n_tok_tot, 768)

            for bk in bks:
                bv, q_m = int(bk["d_loc"].numel()), int(bk["q_max"])
                d_loc = bk["d_loc"].to(DEVICE)
                fids_bk = bk["fids"].tolist()
                tasks_bk = bk["task_idx"].tolist()
                r_b = bk["r_b"].to(DEVICE)
                r_b_T = r_b.transpose(1, 2).contiguous()
                b_b = bk["b_b"].to(DEVICE)
                t_b = bk["t_b"].to(DEVICE)
                pw_b = bk["pw_b"].to(DEVICE)
                sc_b = bk["sc_b"].to(DEVICE)
                w_eff_b = bk["w_eff_b"].to(DEVICE).float()   # [bv, q, 768]
                valid_b = bk["valid_b"].to(DEVICE)           # [bv, q]
                pw_sq = (pw_b ** 2).double() * valid_b.double()
                r_flat = r_b.reshape(bv * q_m, 768)
                b_flat = b_b.reshape(1, bv * q_m)
                t_u = t_b.unsqueeze(0)

                act_den_dom = torch.zeros((3, bv), device=DEVICE, dtype=torch.float64)
                vec_den_dom = torch.zeros((3, bv), device=DEVICE, dtype=torch.float64)
                a_real_sq_v = torch.zeros(bv, device=DEVICE, dtype=torch.float64)
                vjp_den_raw = torch.zeros(bv, device=DEVICE, dtype=torch.float64)
                vjp_num_bv = torch.zeros((bv, c_src_all), device=DEVICE, dtype=torch.float64)
                den_da_raw = torch.zeros(bv, device=DEVICE, dtype=torch.float64)
                a_real_sc_sq_bv = torch.zeros(bv, device=DEVICE, dtype=torch.float64)
                a_real_tok_bk = torch.zeros((n_tok_tot, bv), device=DEVICE, dtype=torch.float32)

                b_mats_bk = {mname: st_m["b_mats"][l_idx].to(DEVICE)[d_loc] for mname, st_m in per_model_state.items()}
                act_er_m = {mname: torch.zeros((3, bv), device=DEVICE, dtype=torch.float64) for mname in per_model_state}
                act_es_m = {mname: torch.zeros((3, bv), device=DEVICE, dtype=torch.float64) for mname in per_model_state}
                vec_er_m = {mname: torch.zeros((3, bv), device=DEVICE, dtype=torch.float64) for mname in per_model_state}
                vec_es_m = {mname: torch.zeros((3, bv), device=DEVICE, dtype=torch.float64) for mname in per_model_state}

                own_vis = [vi for vi in range(bv) if tasks_bk[vi] == s]
                cand_by_vi = {}
                drops_num_by_vi = {}
                l1_num_by_vi = {}
                for vi in own_vis:
                    cm = torch.zeros(c_src_all, device=DEVICE, dtype=torch.bool)
                    for bm_v in b_mats_bk.values():
                        br_m = bm_v[vi]
                        cm |= (br_m / br_m.sum().clamp_min(1e-12)) >= 0.04
                        cm |= (br_m >= 0.04)
                    c_idx = torch.nonzero(cm, as_tuple=False).squeeze(-1)
                    cand_by_vi[vi] = c_idx
                    if c_idx.numel() > 0:
                        drops_num_by_vi[vi] = torch.zeros(c_idx.numel(), device=DEVICE, dtype=torch.float64)
                        l1_num_by_vi[vi] = torch.zeros(c_idx.numel(), device=DEVICE, dtype=torch.float64)

                for dom_t, t0_g, t1_g, ty_cf_h in ty_flat_chunks:
                    nt_c = t1_g - t0_g
                    ty_cf = ty_cf_h.float()
                    h_dst_c = h_dst_s_cpu[t0_g:t1_g].float().to(DEVICE)
                    h_cf_c = h_cf_s_cpu[t0_g:t1_g].float().to(DEVICE)
                    dh_c = h_dst_c - h_cf_c

                    pre_cf = (h_cf_c @ r_flat.T + b_flat).view(nt_c, bv, q_m)
                    pre_real = (h_dst_c @ r_flat.T + b_flat).view(nt_c, bv, q_m)
                    dpre_true = (dh_c @ r_flat.T).view(nt_c, bv, q_m)
                    a_cf = (pre_cf * (pre_cf > t_u).float()) * valid_b.unsqueeze(0)
                    a_real = (pre_real * (pre_real > t_u).float()) * valid_b.unsqueeze(0)
                    da_true = a_real - a_cf

                    act_den_dom[dom_t] += (da_true.square().sum(dim=0).double() * pw_sq).sum(dim=-1)
                    vec_den_dom[dom_t] += torch.bmm(da_true.transpose(0, 1), w_eff_b).square().sum(dim=(1, 2)).double()
                    a_real_sq_v += torch.bmm(a_real.transpose(0, 1), w_eff_b).square().sum(dim=(1, 2)).double()

                    m_uv_mask = (((pre_real > t_u) | (pre_cf > t_u)).float()) * valid_b.unsqueeze(0)
                    vjp_den_raw += (dpre_true * sc_b.unsqueeze(0) * m_uv_mask).square().sum(dim=(0, 2)).double()

                    for mname, b_mat in b_mats_bk.items():
                        dh_r = (b_mat @ ty_cf).view(bv, nt_c, 768)
                        dpre_r = torch.bmm(dh_r, r_b_T).transpose(0, 1)
                        u_r = pre_cf + dpre_r
                        a_r = (u_r * (u_r > t_u).float()) * valid_b.unsqueeze(0)
                        err_r = a_r - a_real
                        act_er_m[mname][dom_t] += (err_r.square().sum(dim=0).double() * pw_sq).sum(dim=-1)
                        vec_er_m[mname][dom_t] += torch.bmm(err_r.transpose(0, 1), w_eff_b).square().sum(dim=(1, 2)).double()
                        del dh_r, dpre_r, u_r, a_r, err_r

                        act_es_c = torch.zeros(bv, device=DEVICE, dtype=torch.float64)
                        vec_es_c = torch.zeros(bv, device=DEVICE, dtype=torch.float64)
                        for p_s in perms_s:
                            dh_sh = (b_mat[:, p_s] @ ty_cf).view(bv, nt_c, 768)
                            dpre_sh = torch.bmm(dh_sh, r_b_T).transpose(0, 1)
                            u_sh = pre_cf + dpre_sh
                            a_sh = (u_sh * (u_sh > t_u).float()) * valid_b.unsqueeze(0)
                            err_sh = a_sh - a_real
                            act_es_c += (err_sh.square().sum(dim=0).double() * pw_sq).sum(dim=-1) / float(n_shuf)
                            vec_es_c += torch.bmm(err_sh.transpose(0, 1), w_eff_b).square().sum(dim=(1, 2)).double() / float(n_shuf)
                            del dh_sh, dpre_sh, u_sh, a_sh, err_sh
                        act_es_m[mname][dom_t] += act_es_c
                        vec_es_m[mname][dom_t] += vec_es_c

                    # Exact chunked VJP + Routed Causal Drop + L1 Continuation
                    a_tok_c = (a_real * pw_b.unsqueeze(0).abs()).sum(dim=-1)
                    a_real_tok_bk[t0_g:t1_g] = a_tok_c
                    ty_c_3d = ty_cf.view(c_src_all, nt_c, 768)
                    for vi in own_vis:
                        r_t_v = r_b_T[vi]
                        tv = t_b[vi]
                        scv = sc_b[vi]
                        pwv = pw_b[vi].abs() * valid_b[vi]
                        valv = valid_b[vi]
                        mv_u = m_uv_mask[:, vi, :].unsqueeze(0)
                        for u0 in range(0, c_src_all, 32):
                            u1 = min(c_src_all, u0 + 32)
                            dp_c = torch.matmul(ty_c_3d[u0:u1], r_t_v)
                            vjp_num_bv[vi, u0:u1] += (dp_c * scv.view(1, 1, q_m) * mv_u).square().sum(dim=(1, 2)).double()
                            del dp_c

                        da_v_sc = (da_true[:, vi, :] * scv.unsqueeze(0)).unsqueeze(0)
                        den_da_raw[vi] += da_v_sc.square().sum().double()
                        a_real_sc_sq_bv[vi] += (a_real[:, vi, :] * scv.unsqueeze(0)).square().sum().double()

                        c_idx = cand_by_vi[vi]
                        if c_idx.numel() > 0:
                            gd_c = a_tok_c[:, vi] > 1e-6
                            k_cand = int(c_idx.numel())
                            pr_v = pre_real[:, vi, :].unsqueeze(0)
                            pc_v = pre_cf[:, vi, :].unsqueeze(0)
                            ac_v = a_cf[:, vi, :].unsqueeze(0)
                            for c0 in range(0, k_cand, 32):
                                c1 = min(k_cand, c0 + 32)
                                dp_sub = torch.matmul(ty_c_3d[c_idx[c0:c1]], r_t_v)
                                if gd_c.any():
                                    u_ab = pr_v[:, gd_c, :] - dp_sub[:, gd_c, :]
                                    a_ab = (u_ab * (u_ab > tv.view(1, 1, q_m)).float()) * valv.view(1, 1, q_m)
                                    r_ab = (a_ab * pwv.view(1, 1, q_m)).sum(dim=-1)
                                    drops_num_by_vi[vi][c0:c1] += (a_tok_c[gd_c, vi].unsqueeze(0) - r_ab).clamp_min(0.0).sum(dim=1).double()
                                    del u_ab, a_ab, r_ab
                                u_cont = pc_v + dp_sub
                                a_cont = (u_cont * (u_cont > tv.view(1, 1, q_m)).float()) * valv.view(1, 1, q_m)
                                da_cont = (a_cont - ac_v) * scv.view(1, 1, q_m)
                                l1_num_by_vi[vi][c0:c1] += (da_v_sc - da_cont).square().sum(dim=(1, 2)).double()
                                del dp_sub, u_cont, a_cont, da_cont
                    del ty_cf, ty_c_3d, h_dst_c, h_cf_c, dh_c, pre_cf, pre_real, dpre_true, a_cf, a_real, da_true, m_uv_mask

                a_real_sq_v = a_real_sq_v.clamp_min(1e-12)
                vec_den_all = vec_den_dom.sum(dim=0)
                act_den_all = act_den_dom.sum(dim=0)
                vjp_den_v = vjp_den_raw.clamp_min(1e-8)

                for mname, st_m in per_model_state.items():
                    for dom_t in range(3):
                        st_m["act_real"][s, dom_t] += float(act_er_m[mname][dom_t].sum().item())
                        st_m["act_shuf"][s, dom_t] += float(act_es_m[mname][dom_t].sum().item())
                        st_m["act_den"][s, dom_t] += float(act_den_dom[dom_t].sum().item())
                        st_m["vec_real"][s, dom_t] += float(vec_er_m[mname][dom_t].sum().item())
                        st_m["vec_shuf"][s, dom_t] += float(vec_es_m[mname][dom_t].sum().item())
                        st_m["vec_den"][s, dom_t] += float(vec_den_dom[dom_t].sum().item())

                    act_er_v = act_er_m[mname].sum(dim=0)
                    act_es_v = act_es_m[mname].sum(dim=0)
                    vec_er_v = vec_er_m[mname].sum(dim=0)
                    vec_es_v = vec_es_m[mname].sum(dim=0)
                    for vi in range(bv):
                        dst_fid = fids_bk[vi]
                        if tasks_bk[vi] == s:
                            st_m["own_vec_real"] += float(vec_er_v[vi].item())
                            st_m["own_vec_shuf"] += float(vec_es_v[vi].item())
                            st_m["own_vec_den"] += float(vec_den_all[vi].item())
                            st_m["node_energy"][dst_fid] = float(a_real_sq_v[vi].item())
                            st_m["node_deep_res_num"][dst_fid] = float(vec_er_v[vi].item())
                            st_m["node_deep_res_den"][dst_fid] = max(float(a_real_sq_v[vi].item()), 1e-12)
                            st_m["node_routed_err"][dst_fid] = float(act_er_v[vi].item())
                            st_m["node_routed_shuf_err"][dst_fid] = float(act_es_v[vi].item())
                            st_m["node_routed_den"][dst_fid] = float(act_den_all[vi].item())
                        else:
                            st_m["node_cross_routed_err"][dst_fid] += float(act_er_v[vi].item())
                            st_m["node_cross_routed_shuf_err"][dst_fid] += float(act_es_v[vi].item())
                            st_m["node_cross_routed_den"][dst_fid] += float(act_den_all[vi].item())

                intra_src_mask = torch.tensor(src_t_arr == s, device=DEVICE, dtype=torch.bool)
                for vi in own_vis:
                    dst_fid = fids_bk[vi]
                    vjps = (vjp_num_bv[vi] / vjp_den_v[vi]).clamp_min(0.0).sqrt()
                    if intra_src_mask.any():
                        intra_pvjp = float(vjps[intra_src_mask].max().item())
                        cross_pvjp = float(vjps[~intra_src_mask].max().item()) if (~intra_src_mask).any() else 0.0
                        for st_m in per_model_state.values():
                            st_m["node_intra_pot_vjp"][dst_fid] = max(st_m["node_intra_pot_vjp"][dst_fid], intra_pvjp)
                            st_m["node_cross_pot_vjp"][dst_fid] = max(st_m["node_cross_pot_vjp"][dst_fid], cross_pvjp)

                    gd_v = a_real_tok_bk[:, vi] > 1e-6
                    if gd_v.any():
                        conds = (r_src_e[gd_v] > 1e-6).float().mean(dim=0)
                        drop_den_vi = float(a_real_tok_bk[gd_v, vi].double().sum().clamp_min(1e-8).item())
                    else:
                        conds = torch.zeros(c_src_all, device=DEVICE)
                        drop_den_vi = 1e-8

                    cand_idx = cand_by_vi[vi]
                    if cand_idx.numel() > 0:
                        den_da_v = max(float(den_da_raw[vi].item()), 1e-8)
                        a_real_sc_sq = max(float(a_real_sc_sq_bv[vi].item()), 1e-8)
                        has_nt = float(den_da_raw[vi].item() / a_real_sc_sq) >= 0.05
                        drops_c = (drops_num_by_vi[vi] / drop_den_vi).float()
                        l1_fvus_c = (l1_num_by_vi[vi] / den_da_v).float()

                        for mname, st_m in per_model_state.items():
                            br_m = b_mats_bk[mname][vi]
                            pi_m = br_m / br_m.sum().clamp_min(1e-12)
                            r_v_rad = float(st_m["radii"][dst_fid])
                            den_r = max(st_m["node_routed_den"][dst_fid], 1e-12)
                            shuf_deg_v = (st_m["node_routed_shuf_err"][dst_fid] - st_m["node_routed_err"][dst_fid]) / den_r
                            r2_flow_v = 1.0 - (st_m["node_routed_err"][dst_fid] / den_r)

                            for ci_pos, u_glob in enumerate(cand_idx.tolist()):
                                u_fid = src_fids[u_glob]
                                pi_uv = float(pi_m[u_glob].item())
                                b_uv = float(br_m[u_glob].item())
                                if pi_uv < 0.05 and b_uv < 0.05:
                                    continue
                                cond_u = float(conds[u_glob].item())
                                drop_u = float(drops_c[ci_pos].item())
                                fvu_u = float(l1_fvus_c[ci_pos].item())
                                st_m["node_routed_drop_max"][dst_fid] = max(st_m["node_routed_drop_max"][dst_fid], drop_u)

                                if has_nt and fvu_u <= 0.05 and cond_u >= 0.80:
                                    st_m["node_has_l1"][dst_fid] = True
                                if cond_u >= 0.80 and drop_u >= 0.15:
                                    st_m["node_has_l2"][dst_fid] = True
                                    st_m["l2_total_edges"] += 1
                                    if r_v_rad > float(st_m["radii"][u_fid]):
                                        st_m["l2_rad_ok"] += 1

                                # Verified B_l-routed causal DAG edge (zero unrouted inflation!)
                                if pi_uv >= 0.10 and shuf_deg_v > 0.02 and (drop_u >= 0.10 or r2_flow_v >= 0.15):
                                    ew = b_uv * max(shuf_deg_v, 0.02)
                                    st_m["adj_sym"][u_fid, dst_fid] += ew
                                    st_m["adj_sym"][dst_fid, u_fid] += ew
                                    st_m["n_dag_edges"] += 1
            del ty_flat_chunks, r_src_e
            torch.cuda.empty_cache()

    del h_ln2_all, h_cf_all, attn_all, s1_all, s2_all
    gc.collect()

    # Finalize Audit A, Audit B (strict 3-ledger separation), and Audit D (CLIP family ablations) per model
    rng_np = np.random.default_rng(seed + 999)
    results = {}
    for mname, st_m in per_model_state.items():
        # Audit A summary
        def _pack(r_mat, s_mat, d_mat, mask):
            rv = float(r_mat[mask].sum() / max(d_mat[mask].sum(), 1e-12))
            sv = float(s_mat[mask].sum() / max(d_mat[mask].sum(), 1e-12))
            return {"real_fvu": round(rv, 5), "shuf8_fvu": round(sv, 5), "shuffle_degradation": round(sv - rv, 5)}

        diag_mask = np.eye(3, dtype=bool)
        off_mask = ~diag_mask
        w_sum_ar = float((w_st_np * st_m["act_real"]).sum() / max((w_st_np * st_m["act_den"]).sum(), 1e-12))
        w_sum_as = float((w_st_np * st_m["act_shuf"]).sum() / max((w_st_np * st_m["act_den"]).sum(), 1e-12))
        w_sum_vr = float((w_st_np * st_m["vec_real"]).sum() / max((w_st_np * st_m["vec_den"]).sum(), 1e-12))
        w_sum_vs = float((w_st_np * st_m["vec_shuf"]).sum() / max((w_st_np * st_m["vec_den"]).sum(), 1e-12))

        ovr = st_m["own_vec_real"] / max(st_m["own_vec_den"], 1e-12)
        ovs = st_m["own_vec_shuf"] / max(st_m["own_vec_den"], 1e-12)

        audit_a = {
            "full_197tok_full_rw_zero_truncation": True,
            "n_tokens_evaluated": n_tok_tot,
            "cross_task_routing_mass_frac_mean": round(float(np.mean(st_m["cross_mass"])), 4),
            "full_prim_act": {
                "on_domain_diag": _pack(st_m["act_real"], st_m["act_shuf"], st_m["act_den"], diag_mask),
                "off_domain_cross": _pack(st_m["act_real"], st_m["act_shuf"], st_m["act_den"], off_mask),
                "w_st_weighted": {"real_fvu": round(w_sum_ar, 5), "shuf8_fvu": round(w_sum_as, 5), "shuffle_degradation": round(w_sum_as - w_sum_ar, 5)},
                "matrix_3x3_real_fvu": [[round(float(st_m["act_real"][s, t] / max(st_m["act_den"][s, t], 1e-12)), 5) for t in range(3)] for s in range(3)],
            },
            "full_768d_vec": {
                "on_domain_diag": _pack(st_m["vec_real"], st_m["vec_shuf"], st_m["vec_den"], diag_mask),
                "off_domain_cross": _pack(st_m["vec_real"], st_m["vec_shuf"], st_m["vec_den"], off_mask),
                "w_st_weighted": {"real_fvu": round(w_sum_vr, 5), "shuf8_fvu": round(w_sum_vs, 5), "shuffle_degradation": round(w_sum_vs - w_sum_vr, 5)},
                "own_expert_downstream_only": {"real_fvu": round(ovr, 5), "shuf8_fvu": round(ovs, 5), "shuffle_degradation": round(ovs - ovr, 5)},
            },
        }

        # Audit B: Three strictly separated L1-L4 ledgers
        layer_med_e = {b: float(np.median([st_m["node_energy"][f] for f in micro["fids_by_block"][b]])) for b in BLOCKS_8[1:]}
        cnt_routed_strict = {"b5_root": len(micro["fids_by_block"][5]), "L1_continuation": 0, "L2_refinement": 0, "L3_routed_dependent": 0, "L4_independent_birth": 0, "unverified_candidate": 0}
        cnt_intra_pot = copy.deepcopy(cnt_routed_strict)
        l4_ret = []
        cross_r2_list = []

        for it in catalog:
            b, fid = it["block"], it["fid"]
            if b == 5:
                continue
            den_r = max(st_m["node_routed_den"][fid], 1e-12)
            r2_f = 1.0 - (st_m["node_routed_err"][fid] / den_r)
            sdeg = (st_m["node_routed_shuf_err"][fid] - st_m["node_routed_err"][fid]) / den_r
            rdrop = st_m["node_routed_drop_max"][fid]
            dr_frac = st_m["node_deep_res_num"][fid] / max(st_m["node_deep_res_den"][fid], 1e-12)
            en_ok = st_m["node_energy"][fid] >= 0.10 * layer_med_e[b]
            eu = exp_up_by_fid[fid]

            c_den = max(st_m["node_cross_routed_den"][fid], 1e-12)
            cross_r2_list.append(1.0 - st_m["node_cross_routed_err"][fid] / c_den)

            # Ledger 1: Strict B_l-routed only
            if st_m["node_has_l1"][fid]:
                ls = "L1_continuation"
            elif st_m["node_has_l2"][fid]:
                ls = "L2_refinement"
            elif (r2_f >= 0.15) and (sdeg > 0.02) and (rdrop >= 0.15):
                ls = "L3_routed_dependent"
            else:
                ls = "L4_independent_birth" if (en_ok and dr_frac > 0.05 and eu < 0.15) else "unverified_candidate"
                if ls == "L4_independent_birth":
                    l4_ret.append(1.0 - eu)
            cnt_routed_strict[ls] += 1

            # Ledger 2: Counterfactual intra-only potential VJP
            if st_m["node_has_l1"][fid]:
                lp = "L1_continuation"
            elif st_m["node_has_l2"][fid]:
                lp = "L2_refinement"
            elif max(st_m["node_intra_pot_vjp"][fid], rdrop) >= 0.15:
                lp = "L3_routed_dependent"
            else:
                lp = "L4_independent_birth" if (en_ok and dr_frac > 0.05 and eu < 0.15) else "unverified_candidate"
            cnt_intra_pot[lp] += 1

        audit_b = {
            "routed_73_strict_counts": cnt_routed_strict,
            "intra_only_potential_vjp_counts": cnt_intra_pot,
            "l2_homologous_edges": st_m["l2_total_edges"],
            "l2_radial_consistent_frac": round(st_m["l2_rad_ok"] / max(st_m["l2_total_edges"], 1), 4),
            "l4_strict_mean_retention": round(float(np.mean(l4_ret)), 4) if l4_ret else None,
            "cross_task_separate_ledger": {
                "cross_task_routing_mass_frac_mean": round(float(np.mean(st_m["cross_mass"])), 4),
                "cross_task_potential_vjp_mean": round(float(st_m["node_cross_pot_vjp"][166:].mean()), 4),
                "cross_task_potential_vjp_ge015_frac": round(float((st_m["node_cross_pot_vjp"][166:] >= 0.15).mean()), 4),
                "cross_task_routed_r2_mean": round(float(np.mean(cross_r2_list)), 4),
            },
        }

        # Audit D: Verified Routed Families & Top-12 Real 8-Block CLIP Selective Ablations + Matched-Size Random Controls
        comm_ids, mod_q = _greedy_weighted_modularity(st_m["adj_sym"])
        fam_groups: Dict[int, List[int]] = {}
        for fn, cc in enumerate(comm_ids):
            fam_groups.setdefault(cc, []).append(fn)
        multi_fams = [fids for fids in fam_groups.values() if len(fids) >= 2]
        multi_fams.sort(key=lambda fids: (-sum(st_m["node_energy"][f] for f in fids), -len(fids)))
        cross_layer_fams = [fids for fids in multi_fams if len({catalog[f]["block"] for f in fids}) >= 2]
        cross_task_cnt = sum(1 for fids in multi_fams if len({catalog[f]["task_idx"] for f in fids}) >= 2)

        top_abl = []
        ratios_vs_rand = []
        for f_rank, abl_fids in enumerate(multi_fams[:12]):
            def _run_abl_set(aset: set) -> Tuple[dict, dict]:
                slots_ab = {}
                for b in BLOCKS_8:
                    bas = micro["basis_by_block"][b]
                    fids_b = micro["fids_by_block"][b]
                    alpha_t = micro["alpha_true_by_block"][b]
                    for ti in range(3):
                        kp = [p for p, fd in enumerate(fids_b) if catalog[fd]["task_idx"] == ti and fd not in aset]
                        ak = alpha_t[kp].sum(dim=0) if kp else torch.zeros(bas["m_l"], dtype=torch.float32)
                        slots_ab[(b, ti)] = collapse_alpha_to_unique_rw_slots(
                            ak, bas, bias_const=phys["biases"][(b, ti)], device=DEVICE, prune_eps=1e-12
                        )
                acc_ab, lg_ab = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, slots_ab, ("audit3_int",))
                kl_t = {tn: float((p_base[ti] * (logp_base[ti] - F.log_softmax(lg_ab[ti], dim=-1))).sum(dim=-1).mean()) for ti, tn in enumerate(TASKS)}
                dacc_t = {tn: round(acc_ab[tn] - acc_true_rw[tn], 3) for tn in TASKS}
                return kl_t, dacc_t

            kl_t, dacc_t = _run_abl_set(set(abl_fids))
            max_kl_fam = max(kl_t.values())
            # 4 task-count-matched random ablations
            task_cnts = {ti: sum(1 for f in abl_fids if catalog[f]["task_idx"] == ti) for ti in range(3)}
            fids_by_t = {ti: [it["fid"] for it in catalog if it["task_idx"] == ti] for ti in range(3)}
            rand_max_kls = []
            for _ in range(4):
                r_set = set()
                for ti, k_ti in task_cnts.items():
                    if k_ti > 0:
                        r_set.update(rng_np.choice(fids_by_t[ti], size=k_ti, replace=False).tolist())
                kl_r, _ = _run_abl_set(r_set)
                rand_max_kls.append(max(kl_r.values()))
            rand_m = max(float(np.mean(rand_max_kls)), 1e-8)
            ratio_f = max_kl_fam / rand_m
            ratios_vs_rand.append(ratio_f)
            top_abl.append({
                "family_rank": f_rank + 1,
                "n_nodes": len(abl_fids),
                "n_tasks": len({catalog[f]["task_idx"] for f in abl_fids}),
                "n_blocks": len({catalog[f]["block"] for f in abl_fids}),
                "max_kl": round(max_kl_fam, 5),
                "matched_random_max_kl_mean": round(rand_m, 5),
                "family_over_random_kl_ratio": round(ratio_f, 2),
                "worst_dacc_pp": min(dacc_t.values()),
                "kl_by_task": {k: round(v, 5) for k, v in kl_t.items()},
                "dacc_pp_by_task": dacc_t,
            })

        audit_d = {
            "n_verified_routed_dag_edges": st_m["n_dag_edges"],
            "modularity_Q": round(float(mod_q), 4),
            "n_multinode_families": len(multi_fams),
            "n_cross_layer_families": len(cross_layer_fams),
            "n_cross_task_families": cross_task_cnt,
            "top12_max_kl": round(max((x["max_kl"] for x in top_abl), default=0.0), 5),
            "top12_worst_dacc_pp": round(min((x["worst_dacc_pp"] for x in top_abl), default=0.0), 3),
            "family_over_matched_random_kl_ratio_median": round(float(np.median(ratios_vs_rand)), 2) if ratios_vs_rand else None,
            "family_over_matched_random_kl_ratio_mean": round(float(np.mean(ratios_vs_rand)), 2) if ratios_vs_rand else None,
            "top12_families": top_abl,
        }

        print(
            f"  [V8.5 Blind {mname:28s}] OnDom_vec(real={audit_a['full_768d_vec']['on_domain_diag']['real_fvu']:.4f}, "
            f"deg={audit_a['full_768d_vec']['on_domain_diag']['shuffle_degradation']:+.4f}) | "
            f"W_st(deg={audit_a['full_768d_vec']['w_st_weighted']['shuffle_degradation']:+.4f}) | "
            f"L1={cnt_routed_strict['L1_continuation']} L2={cnt_routed_strict['L2_refinement']} L3={cnt_routed_strict['L3_routed_dependent']} "
            f"L4={cnt_routed_strict['L4_independent_birth']} | Fam/RandKL med={audit_d['family_over_matched_random_kl_ratio_median']}x",
            flush=True,
        )

        results[mname] = {
            "audit_a_3x3_full197_fullrw": audit_a,
            "audit_b_clean_l1_l4_ledgers": audit_b,
            "audit_c_coordinate_shift_and_hierarchy": st_m["audit_c"],
            "audit_d_verified_clip_families": audit_d,
        }

    return {"runtime_sec": round(time.time() - t0, 2), "acc_true_rw": acc_true_rw, "models": results}


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    sup.disable_tf32()
    torch.manual_seed(2026)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    free_tmp = check_disk_budget("/tmp")
    free_data = check_disk_budget("/root/autodl-tmp")
    print(f"[V8.5 True73 Flow] Free disk: /tmp={free_tmp:.2f} GiB, /root/autodl-tmp={free_data:.2f} GiB", flush=True)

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
    mb_pack.pop("grams", None)
    ds_pack = torch.load(V83_CACHE_DIR / "v83_paired_dataset.pt", map_location="cpu", weights_only=False)
    models_ckpt = torch.load(V83_ARTIFACTS_DIR / "v83_models.pt", map_location="cpu", weights_only=False)

    tree_path = EXPB_ARTIFACTS_DIR / "exp_b_hier_trees.pt"
    hier_trees = torch.load(tree_path, map_location="cpu", weights_only=False) if tree_path.exists() else None

    micro, catalog = mb_pack["micro"], mb_pack["catalog"]
    op_mode = str(models_ckpt["op_mode"])
    buckets_by_l = {l_idx: build_full_rw_buckets_for_block(BLOCKS_8[l_idx + 1], catalog, micro, phys, bucket_size=24, max_cells=1024) for l_idx in range(len(BLOCKS_8) - 1)}

    # True 7.3 Train (4/dom: 2 from A + 2 from B = 12 imgs -> 2,364 FULL toks) & Val (3/dom: 9 imgs -> 1,773 FULL toks)
    tr_3x3 = build_true73_3x3_cache("train", [("train_fp_a", 2), ("train_fp_b", 2)], 4040, wrapper, experts, probe, probes, phys, catalog, micro, buckets_by_l, img_transport_bs=6)
    va_3x3 = build_true73_3x3_cache("val", [("val_b_fp", 3)], 4041, wrapper, experts, probe, probes, phys, catalog, micro, buckets_by_l, img_transport_bs=6)

    # Pre-stage FP16 train 3x3 cache & compact read buckets directly onto GPU (~13.2 GiB VRAM) -> ZERO per-epoch PCIe copies
    buckets_gpu = {
        l_idx: [
            {
                "d_loc": bk["d_loc"].to(DEVICE),
                "r_b": bk["r_b"].to(DEVICE),
                "b_b": bk["b_b"].to(DEVICE),
                "t_b": bk["t_b"].to(DEVICE),
                "sc_b": bk["sc_b"].to(DEVICE),
            }
            for bk in bks
        ]
        for l_idx, bks in buckets_by_l.items()
    }
    tr_3x3["ty_flat"] = {
        k: v.permute(1, 0, 2).contiguous().view(v.shape[1], -1).to(DEVICE)
        for k, v in tr_3x3.pop("ty_shared").items()
    }
    va_3x3["ty_flat"] = {
        k: v.permute(1, 0, 2).contiguous().view(v.shape[1], -1)
        for k, v in va_3x3.pop("ty_shared").items()
    }
    tr_3x3["h_dst"] = {k: v.to(DEVICE) for k, v in tr_3x3["h_dst"].items()}
    tr_3x3["h_cf"] = {k: v.to(DEVICE) for k, v in tr_3x3["h_cf"].items()}
    tr_3x3["den_pre_tot"] = tr_3x3["den_pre_tot"].to(DEVICE).float()
    tr_3x3["den_act_tot"] = tr_3x3["den_act_tot"].to(DEVICE).float()
    print(f"[V8.5 True73 GPU Staged] VRAM allocated={torch.cuda.memory_allocated()/1e9:.2f} GiB | n_buckets={sum(len(v) for v in buckets_gpu.values())}", flush=True)

    specs = (
        ("v85_true73_frozen_lorentz_64d", "lorentz", False, models_ckpt["variants"]["lorentz_64d"]["phase2_frozen"]["encoder"]),
        ("v85_true73_joint_lorentz_64d", "lorentz", True, models_ckpt["variants"]["lorentz_64d"]["phase2_frozen"]["encoder"]),
        ("v85_true73_joint_euclidean_64d", "euclidean", True, models_ckpt["variants"]["euclidean_64d"]["phase2_frozen"]["encoder"]),
    )

    train_summaries = {}
    trained_pairs = []
    ckpt_save = {}
    n_f_by_blk = {b: len(micro["fids_by_block"][b]) for b in BLOCKS_8}
    tmp_ckpts = []
    for vname, geom, joint_f, init_st in specs:
        tmp_p = ARTIFACTS_DIR / f"_tmp_v85_{vname}.pt"
        tmp_ckpts.append(tmp_p)
        if tmp_p.exists():
            saved_v = torch.load(tmp_p, map_location="cpu", weights_only=False)
            fe = V83FactorEncoder(geometry=geom, lat_dim=64, op_mode=op_mode).to(DEVICE)
            fe.load_state_dict(saved_v["encoder"])
            fe.eval().requires_grad_(False)
            fl = V83CrossLayerFlow(geometry=geom, lat_dim=64, n_factors_by_block=n_f_by_blk).to(DEVICE)
            fl.load_state_dict(saved_v["flow"])
            fl.eval().requires_grad_(False)
            tr_s = saved_v["summary"]
            print(f"  [V8.5 Resume {vname:28s}] loaded cached weights (val_W={tr_s['val_w_fvu']:.4f})", flush=True)
        else:
            fe, fl, tr_s = train_v85_flow_variant(
                vname, geom, joint_f, init_st, op_mode, fp_ab, ds_pack, tr_3x3, va_3x3, buckets_gpu, micro, catalog, epochs=140,
            )
            atomic_save(
                {
                    "encoder": {k: v.cpu() for k, v in fe.state_dict().items()},
                    "flow": {k: v.cpu() for k, v in fl.state_dict().items()},
                    "summary": tr_s,
                },
                tmp_p,
            )
        train_summaries[vname] = tr_s
        trained_pairs.append((vname, geom, fe, fl))
        ckpt_save[vname] = {
            "flow": {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in fl.state_dict().items()},
        }
        if vname == "v85_true73_joint_lorentz_64d":
            ckpt_save[vname]["encoder"] = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in fe.state_dict().items()}

    ckpt_path = ARTIFACTS_DIR / "v85_true73_flow_models.pt"
    atomic_save({"op_mode": op_mode, "models": ckpt_save}, ckpt_path)
    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    assert ckpt_mb < 30.0, f"Artifact exceeds 30 MiB: {ckpt_mb:.2f} MiB"

    # Reference frozen Lorentz-64D coordinates on audit3_int for coordinate shift diagnostic
    fe_froz = V83FactorEncoder(geometry="lorentz", lat_dim=64, op_mode=op_mode).to(DEVICE)
    fe_froz.load_state_dict(models_ckpt["variants"]["lorentz_64d"]["phase2_frozen"]["encoder"])
    fe_froz.eval().requires_grad_(False)
    with torch.no_grad():
        z_frozen_lor_aud = fe_froz.encode(fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE))
    del fe_froz

    # Free RAM & VRAM caches before streamed full-9,456-token audit3_int evaluation
    del tr_3x3, va_3x3, buckets_gpu
    gc.collect()
    torch.cuda.empty_cache()

    audit_res = run_blind_audit_all_models(
        trained_pairs, z_frozen_lor_aud, hier_trees, fp_ab, wrapper, experts, heads, probe, probes, phys, micro, catalog, buckets_by_l,
    )

    prov = compute_transitive_stage_provenance(
        "V85_True73_3x3_SharedBank_Full197_FullRW_Flow",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "v83_step4_H_unified": EXPECTED_V83_H_UNIFIED},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"true_73_3x3": "expert_s_x_domain_t", "full_197_tokens": True, "full_rw_zero_truncation": True, "epochs": 140},
    )

    report = {
        "benchmark": "MHRON_V85_True_73_3x3_SharedBank_Full197_FullRW_Flow",
        "protocol_fixes_vs_v84": [
            "s=expert_trajectory, t=input_image_domain (never sliced by factor task)",
            "whole_shared_bank_routing B_l: C_l -> C_{l+1} with W_{s,t} (2/3 diag, 1/6 off-diag)",
            "100_percent_full_197_tokens_and_full_rw_primitives (zero Q_FLOW_PRIM=12 truncation)",
            "unbroken_causal_gradient_chain L_flow -> B_l -> v_live -> encoder for joint models",
            "routed_73_strict_counts forbid unrouted potential VJP or cross-task inflation of L3",
        ],
        "data_split_isolation": isolation,
        "training_summaries": train_summaries,
        "blind_audit3_int": audit_res,
        "artifact_size_mib": round(ckpt_mb, 2),
        "provenance": prov,
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    out_path = REPORTS_DIR / "v85_true73_flow_report.json"
    atomic_json(report, out_path)
    for tmp_p in tmp_ckpts:
        tmp_p.unlink(missing_ok=True)
    print(f"\n[V8.5 True73 Flow] ALL COMPLETE in {time.time()-t0:.1f}s -> {out_path} (ckpt={ckpt_mb:.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
