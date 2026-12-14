"""MHRON V8.4 Step 3 (Track B): Restored 7.3 Native-Priority 3x3 Task-Pair Supervised Cross-Layer Flow
and Full 197-Token x Full-RW-Component Control Audit.

Strictly uses frozen Stage I, frozen G1 (1,348 factors), and frozen `phase2_frozen` G2 encoders.
Zero disk transport caches written; zero `test_dataset` access (`test_dataset_loads == 0`).
"""
import copy
import json
import math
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
from phase0_probe_ops import extract_frozen_block_linear_params, run_expert_trajectories
from stage2_b5_b12 import REPORTS_DIR as B512_REPORTS_DIR
from stage2_pre_ec.provenance_v82 import (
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
from stage2_v83 import ARTIFACTS_DIR as V83_ARTIFACTS_DIR, B512_CACHE_DIR, BLOCKS_8, V83_CACHE_DIR
from stage2_v83.step1_v83_microbasis_and_dataset import collapse_alpha_to_unique_rw_slots
from stage2_v83.step3_v83_g2_flow_and_decoder import (
    JumpReLUSTEFn,
    Q_FLOW_PRIM,
    V83CrossLayerFlow,
    V83FactorEncoder,
    transport_y_to_hln2,
)
from stage2_v83.step4_v83_blind_audit_and_73_families import (
    _greedy_weighted_modularity,
    _spearman_corr,
    evaluate_full_clip_rw_tasks,
)
from stage2_v84 import V84_ARTIFACTS_DIR, V84_REPORTS_DIR
from stage2_v84.step1_v84_region_decoder_train import EXPECTED_V83_H_UNIFIED


def native_priority_weight_matrix(n_tasks: int, alpha_cross: float, device=None, dtype=torch.float32) -> torch.Tensor:
    """7.3 exact W_{s,t}: diagonal 1/(1+(T-1)*a)=2/3, off-diagonal a/(1+(T-1)*a)=1/6 at T=3, a=0.25."""
    t = int(n_tasks)
    a = float(alpha_cross)
    denom = 1.0 + max(0, t - 1) * a
    w = torch.full((t, t), a / denom, dtype=dtype, device=device)
    w.fill_diagonal_(1.0 / denom)
    return w


# ---------------------------------------------------------------------------
# Stage 1: In-Memory 3x3 Task-Pair Physical Transport Cache (ZERO Disk Cache)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_3x3_flow_transport_cache(
    split_name: str,
    n_imgs_per_task: int,
    seed: int,
    wrapper,
    experts: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    catalog: List[dict],
    micro: dict,
) -> dict:
    """Build complete 3x3 (source task s -> dst task t) physical transport cache strictly in RAM."""
    t0 = time.time()
    meta = probes["splits"][split_name]
    tok_42_orig = probes["tok_84_orig_indices"][probes["tok_sub_indices"]]
    trans_params = extract_frozen_block_linear_params(wrapper)

    rng = torch.Generator(device="cpu").manual_seed(seed)
    sel_pos = torch.cat(
        [torch.where(meta["task_ids"] == t)[0][torch.randperm(int((meta["task_ids"] == t).sum()), generator=rng)[:n_imgs_per_task]] for t in range(3)],
        dim=0,
    )
    b_imgs = int(len(sel_pos))
    n_tok_42 = b_imgs * int(len(tok_42_orig))
    tok_keep_flat = torch.cat([im * 197 + tok_42_orig.long() for im in range(b_imgs)], dim=0).to(DEVICE)

    hb4_b = probe["hb4"][:, meta["global_indices"][sel_pos]].to(DEVICE)
    traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)
    del hb4_b

    ty_src: Dict[Tuple[int, int], torch.Tensor] = {}
    src_local_pos_map: Dict[Tuple[int, int], torch.Tensor] = {}
    dst_meta_map: Dict[Tuple[int, int], dict] = {}
    pair_data: Dict[Tuple[int, int, int], dict] = {}

    for l_idx in range(len(BLOCKS_8) - 1):
        src_b, dst_b = BLOCKS_8[l_idx], BLOCKS_8[l_idx + 1]
        tp = trans_params[l_idx]

        # Compute T_Y^{(s)} once per upstream source task s
        for s in range(3):
            src_factors = [it for it in catalog if it["block"] == src_b and it["task_idx"] == s]
            src_local_pos_map[(l_idx, s)] = torch.tensor([micro["fid_to_blk_pos"][it["fid"]][1] for it in src_factors], dtype=torch.long)
            h_src_full = traj["h_ln2"][l_idx][s].reshape(-1, 768).float()
            th_src = phys["thetas"][(src_b, s)].to(DEVICE)
            a_src_full = activate_phys(h_src_full, th_src)

            y_src = torch.empty((b_imgs, 197, len(src_factors), 768), device=DEVICE, dtype=torch.float32)
            for u_i, uf in enumerate(src_factors):
                pids = uf["prim_ids"].to(DEVICE)
                pw = uf["prim_weights"].to(DEVICE) * float(uf["gamma"])
                yu = (a_src_full[:, pids] * pw[None, :]) @ th_src[pids, 770:]
                y_src[:, :, u_i, :] = yu.view(b_imgs, 197, 768)
            t_y_full = transport_y_to_hln2(
                y_src, traj["attn_w"][l_idx][s], traj["std_ln1"][l_idx][s], traj["std_ln2"][l_idx][s],
                tp["ln1_w"], tp["ov_h"], tp["ls1_w"], tp["ln2_w"],
            )
            ty_src[(l_idx, s)] = t_y_full[tok_keep_flat].half().cpu()
            del a_src_full, y_src, t_y_full

        # Select downstream Top-12 primitives once per target task t (fixed read basis across all source s)
        for t in range(3):
            dst_factors = [it for it in catalog if it["block"] == dst_b and it["task_idx"] == t]
            dst_pos = torch.tensor([micro["fid_to_blk_pos"][it["fid"]][1] for it in dst_factors], dtype=torch.long)
            th_dst = phys["thetas"][(dst_b, t)].to(DEVICE)
            h_dst_native = traj["h_ln2"][l_idx + 1][t].reshape(-1, 768).float()[tok_keep_flat]
            a_native = activate_phys(h_dst_native, th_dst)

            c_dst = len(dst_factors)
            r_dst = torch.zeros((c_dst, Q_FLOW_PRIM, 768), dtype=torch.float32)
            b_dst = torch.zeros((c_dst, Q_FLOW_PRIM), dtype=torch.float32)
            tau_dst = torch.zeros((c_dst, Q_FLOW_PRIM), dtype=torch.float32)
            scale_dst = torch.zeros((c_dst, Q_FLOW_PRIM), dtype=torch.float32)
            for v_i, vf in enumerate(dst_factors):
                pids = vf["prim_ids"].to(DEVICE)
                pw = vf["prim_weights"].to(DEVICE) * float(vf["gamma"])
                w_norm = th_dst[pids, 770:].norm(dim=1)
                e_prim = a_native[:, pids].norm(dim=0) * pw.abs() * w_norm
                k_keep = min(Q_FLOW_PRIM, len(pids))
                p_sel = pids[torch.topk(e_prim, k_keep).indices]
                top_loc = torch.topk(e_prim, k_keep).indices
                r_dst[v_i, :k_keep] = th_dst[p_sel, :768].cpu()
                b_dst[v_i, :k_keep] = th_dst[p_sel, 768].cpu()
                tau_dst[v_i, :k_keep] = th_dst[p_sel, 769].cpu()
                scale_dst[v_i, :k_keep] = (pw[top_loc].abs() * w_norm[top_loc]).cpu()

            dst_meta_map[(l_idx, t)] = {
                "dst_local_pos": dst_pos,
                "r_dst": r_dst,
                "b_dst": b_dst,
                "tau_dst": tau_dst,
                "scale_dst": scale_dst,
            }

            r_d = r_dst.to(DEVICE)
            b_d = b_dst.to(DEVICE)
            t_d = tau_dst.to(DEVICE)
            for s in range(3):
                h_dst_s = traj["h_ln2"][l_idx + 1][s].reshape(-1, 768).float()[tok_keep_flat]
                h_cf_s = traj["h_cf_next"][l_idx][s].reshape(-1, 768).float()[tok_keep_flat]
                dh_s = h_dst_s - h_cf_s
                pre_cf = torch.einsum("nd,vqd->nvq", h_cf_s, r_d) + b_d.unsqueeze(0)
                pre_real = torch.einsum("nd,vqd->nvq", h_dst_s, r_d) + b_d.unsqueeze(0)
                dp_true = torch.einsum("nd,vqd->nvq", dh_s, r_d)
                a_cf = pre_cf * (pre_cf > t_d.unsqueeze(0)).float()
                a_real = pre_real * (pre_real > t_d.unsqueeze(0)).float()
                pair_data[(l_idx, s, t)] = {
                    "pre_cf": pre_cf.half().cpu(),
                    "dpre_true": dp_true.half().cpu(),
                    "da_true": (a_real - a_cf).half().cpu(),
                    "m_u": ((pre_real > t_d.unsqueeze(0)) | (pre_cf > t_d.unsqueeze(0))).bool().cpu(),
                }
            del r_d, b_d, t_d

    del traj
    torch.cuda.empty_cache()
    print(f"[V8.4 TrackB 3x3 Cache] {split_name} ({b_imgs} imgs -> {n_tok_42} toks) built in {time.time()-t0:.1f}s", flush=True)
    return {
        "n_tok": n_tok_42,
        "ty_src": ty_src,
        "src_local_pos": src_local_pos_map,
        "dst_meta": dst_meta_map,
        "pair_data": pair_data,
    }


def compute_3x3_pair_flow_loss(
    b_sub: torch.Tensor,  # [c_dst_t, c_src_s]
    ty_s: torch.Tensor,   # [N_tok, c_src_s, 768] float32 on GPU
    r_dst: torch.Tensor,
    tau_dst: torch.Tensor,
    sc_dst: torch.Tensor,
    pd: dict,
) -> Tuple[torch.Tensor, float]:
    pre_cf = pd["pre_cf"].to(DEVICE).float()
    dpre_true = pd["dpre_true"].to(DEVICE).float()
    da_true = pd["da_true"].to(DEVICE).float()
    m_u = pd["m_u"].to(DEVICE).float()

    dh = torch.einsum("vc,ncd->nvd", b_sub, ty_s)
    dpre_hat = torch.einsum("nvd,vqd->nvq", dh, r_dst)
    u_hat = pre_cf + dpre_hat
    a_hat = JumpReLUSTEFn.apply(u_hat, tau_dst.unsqueeze(0), 0.10)
    da_hat = a_hat - (pre_cf * (pre_cf > tau_dst.unsqueeze(0)).float())

    w_q = sc_dst.unsqueeze(0)
    l_pre = ((dpre_hat - dpre_true) * w_q * m_u).square().sum() / (dpre_true * w_q * m_u).square().sum().clamp_min(1e-6)
    l_act_n = ((da_hat - da_true) * w_q).square().sum()
    l_act_d = (da_true * w_q).square().sum().clamp_min(1e-6)
    l_act = l_act_n / l_act_d
    return 0.5 * l_pre + 0.5 * l_act, float(l_act.detach())


@torch.no_grad()
def evaluate_3x3_flow_val(
    flow: V83CrossLayerFlow,
    v_mat: torch.Tensor,
    cache_val: dict,
    fids_by_b: Dict[int, torch.Tensor],
    w_st: torch.Tensor,
) -> Tuple[float, float, float]:
    flow.eval()
    w_tot, intra_l, cross_l = [], [], []
    for l_idx in range(len(BLOCKS_8) - 1):
        v_src = v_mat[fids_by_b[BLOCKS_8[l_idx]]]
        v_dst = v_mat[fids_by_b[BLOCKS_8[l_idx + 1]]]
        b_full, _ = flow.compute_attention(v_src, v_dst, l_idx, update_ema=False)
        for s in range(3):
            ty_s = cache_val["ty_src"][(l_idx, s)].to(DEVICE).float()
            s_pos = cache_val["src_local_pos"][(l_idx, s)].to(DEVICE)
            for t in range(3):
                dm = cache_val["dst_meta"][(l_idx, t)]
                d_pos = dm["dst_local_pos"].to(DEVICE)
                b_sub = b_full[d_pos][:, s_pos]
                _, fvu_a = compute_3x3_pair_flow_loss(
                    b_sub, ty_s, dm["r_dst"].to(DEVICE), dm["tau_dst"].to(DEVICE),
                    dm["scale_dst"].to(DEVICE), cache_val["pair_data"][(l_idx, s, t)],
                )
                w_tot.append(float(w_st[s, t].item()) * fvu_a)
                (intra_l if s == t else cross_l).append(fvu_a)
    # Sum weighted over 9 pairs and divide by 3 (per row normalization sum(W_st)=3)
    w_mean = float(np.sum(w_tot) / (3.0 * 7.0))
    return w_mean, float(np.mean(intra_l)), float(np.mean(cross_l))


def train_3x3_flow(
    name: str,
    geometry: str,
    v_tr: torch.Tensor,
    v_va: torch.Tensor,
    tr_cache: dict,
    va_cache: dict,
    micro: dict,
    epochs: int = 240,
    seed: int = 2026,
) -> Tuple[V83CrossLayerFlow, dict]:
    t0 = time.time()
    torch.manual_seed(seed)
    n_f_by_blk = {b: len(micro["fids_by_block"][b]) for b in BLOCKS_8}
    fids_by_b = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    w_st = native_priority_weight_matrix(3, alpha_cross=0.25, device=DEVICE, dtype=torch.float32)

    flow = V83CrossLayerFlow(geometry=geometry, lat_dim=64, n_factors_by_block=n_f_by_blk).to(DEVICE)
    flow.calibrate_tau_({b: v_tr[fids_by_b[b]] for b in BLOCKS_8}, target_in_deg=8.0)

    opt = torch.optim.AdamW(flow.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_sc, best_ep, best_st = float("inf"), 0, None
    best_stats = {}
    for ep in range(1, epochs + 1):
        flow.train()
        opt.zero_grad(set_to_none=True)
        for l_idx in range(len(BLOCKS_8) - 1):
            v_src = v_tr[fids_by_b[BLOCKS_8[l_idx]]]
            v_dst = v_tr[fids_by_b[BLOCKS_8[l_idx + 1]]]
            b_full, _ = flow.compute_attention(v_src, v_dst, l_idx, update_ema=True)
            b_grad = torch.zeros_like(b_full)
            for s in range(3):
                ty_s = tr_cache["ty_src"][(l_idx, s)].to(DEVICE).float()
                s_pos = tr_cache["src_local_pos"][(l_idx, s)].to(DEVICE)
                for t in range(3):
                    dm = tr_cache["dst_meta"][(l_idx, t)]
                    d_pos = dm["dst_local_pos"].to(DEVICE)
                    b_sub_leaf = b_full.detach()[d_pos][:, s_pos].requires_grad_(True)
                    lf_st, _ = compute_3x3_pair_flow_loss(
                        b_sub_leaf, ty_s, dm["r_dst"].to(DEVICE), dm["tau_dst"].to(DEVICE),
                        dm["scale_dst"].to(DEVICE), tr_cache["pair_data"][(l_idx, s, t)],
                    )
                    ((w_st[s, t] / 21.0) * lf_st).backward()
                    b_grad[d_pos.unsqueeze(1), s_pos.unsqueeze(0)] += b_sub_leaf.grad
                del ty_s
            b_full.backward(b_grad)

        torch.nn.utils.clip_grad_norm_(flow.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            w_fvu, i_fvu, c_fvu = evaluate_3x3_flow_val(flow, v_va, va_cache, fids_by_b, w_st)
            if w_fvu < best_sc:
                best_sc, best_ep, best_st = w_fvu, ep, copy.deepcopy(flow.state_dict())
                best_stats = {"val_w_fvu": round(w_fvu, 5), "val_intra_fvu": round(i_fvu, 5), "val_cross_fvu": round(c_fvu, 5)}

    flow.load_state_dict(best_st)
    flow.eval()
    print(f"  [TrackB TrainFlow {name:20s}] best_ep={best_ep:3d} val_W={best_stats['val_w_fvu']:.4f} (intra={best_stats['val_intra_fvu']:.4f}, cross={best_stats['val_cross_fvu']:.4f}) time={time.time()-t0:.1f}s", flush=True)
    return flow, {"name": name, "geometry": geometry, "best_epoch": best_ep, **best_stats, "runtime_sec": round(time.time() - t0, 2)}


# ---------------------------------------------------------------------------
# Comprehensive Blind 42-Tok 3x3 + Restored-7.3 L1-L4 & Family CLIP Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def audit_flow_and_73_mechanisms(
    mname: str,
    flow: V83CrossLayerFlow,
    v_aud: torch.Tensor,
    radii_aud: np.ndarray,
    aud_3x3: dict,
    exp_up_by_fid: Dict[int, float],
    micro: dict,
    catalog: List[dict],
    wrapper,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    true_slots: dict,
    acc_true_rw: dict,
    lg_true_rw: List[torch.Tensor],
    seed: int = 2026,
    n_shuf: int = 8,
) -> Tuple[dict, List[torch.Tensor]]:
    """Run 3x3 Real/Shuffle FVU + Pairwise VJP/CausalDrop + Restored-7.3 L1-L4 + Greedy Families & Top-12 CLIP Ablation."""
    flow.eval()
    n_f = len(catalog)
    fids_by_b = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    gen = torch.Generator(device="cpu").manual_seed(seed + 707)
    w_st_np = np.array([[2.0 / 3.0 if s == t else 1.0 / 6.0 for t in range(3)] for s in range(3)])

    b_mats_by_l = []
    # Aggregate errors separately across (intra, cross)
    err_real_sum = {"intra": 0.0, "cross": 0.0, "weighted": 0.0}
    den_sum = {"intra": 0.0, "cross": 0.0, "weighted": 0.0}
    err_shuf_sum = {"intra": 0.0, "cross": 0.0, "weighted": 0.0}
    cross_mass_list, per_trans = [], []

    # Per-node L1-L4 trackers (aggregate native + cross upstream causal influence)
    node_vjp_max_intra = np.zeros(n_f, dtype=np.float64)
    node_drop_max_intra = np.zeros(n_f, dtype=np.float64)
    node_vjp_max_cross = np.zeros(n_f, dtype=np.float64)
    node_drop_max_cross = np.zeros(n_f, dtype=np.float64)
    node_deep_res_num = np.zeros(n_f, dtype=np.float64)
    node_deep_res_den = np.zeros(n_f, dtype=np.float64)
    node_energy = np.zeros(n_f, dtype=np.float64)
    node_has_l1 = np.zeros(n_f, dtype=bool)
    node_has_l2 = np.zeros(n_f, dtype=bool)
    l2_total_edges, l2_rad_ok = 0, 0
    adj_sym = np.zeros((n_f, n_f), dtype=np.float64)
    n_dag_edges = 0
    in_deg_dag = np.zeros(n_f, dtype=np.int64)
    out_deg_dag = np.zeros(n_f, dtype=np.int64)

    for l_idx in range(len(BLOCKS_8) - 1):
        src_b, dst_b = BLOCKS_8[l_idx], BLOCKS_8[l_idx + 1]
        src_fids, dst_fids = micro["fids_by_block"][src_b], micro["fids_by_block"][dst_b]
        b_full, _ = flow.compute_attention(v_aud[fids_by_b[src_b]], v_aud[fids_by_b[dst_b]], l_idx, update_ema=False)
        b_mats_by_l.append(b_full.cpu())

        src_t_arr = np.array([catalog[f]["task_idx"] for f in src_fids])
        dst_t_arr = np.array([catalog[f]["task_idx"] for f in dst_fids])
        same_t = torch.tensor((dst_t_arr[:, None] == src_t_arr[None, :]), device=DEVICE, dtype=torch.bool)
        c_mass = float(b_full[~same_t].sum() / b_full.sum().clamp_min(1e-12))
        cross_mass_list.append(c_mass)

        tr_intra_r, tr_intra_s, tr_cross_r, tr_cross_s = [], [], [], []
        for t in range(3):
            dm = aud_3x3["dst_meta"][(l_idx, t)]
            d_loc = dm["dst_local_pos"]
            c_dst_t = len(d_loc)
            r_dst = dm["r_dst"].to(DEVICE)
            tau_dst = dm["tau_dst"].to(DEVICE)
            sc = dm["scale_dst"].to(DEVICE)
            w_q = sc.unsqueeze(0)

            for s in range(3):
                ty_s = aud_3x3["ty_src"][(l_idx, s)].to(DEVICE).float()
                s_loc = aud_3x3["src_local_pos"][(l_idx, s)]
                c_src_s = len(s_loc)
                b_sub = b_full[d_loc.to(DEVICE)][:, s_loc.to(DEVICE)]
                pd = aud_3x3["pair_data"][(l_idx, s, t)]
                pre_cf = pd["pre_cf"].to(DEVICE).float()
                dpre_true = pd["dpre_true"].to(DEVICE).float()
                da_true = pd["da_true"].to(DEVICE).float()
                a_cf = pre_cf * (pre_cf > tau_dst.unsqueeze(0)).float()
                a_real = a_cf + da_true
                pre_real = pre_cf + dpre_true

                dh_r = torch.einsum("vc,ncd->nvd", b_sub, ty_s)
                dpre_r = torch.einsum("nvd,vqd->nvq", dh_r, r_dst)
                a_hat = (pre_cf + dpre_r) * ((pre_cf + dpre_r) > tau_dst.unsqueeze(0)).float()
                err_v = ((a_hat - a_real) * w_q).square().sum(dim=(0, 2)).double()
                den_v = (da_true * w_q).square().sum(dim=(0, 2)).double()
                real_fvu = float(err_v.sum() / den_v.sum().clamp_min(1e-8))

                sh_fvus = []
                shuf_err_v = torch.zeros((n_shuf, c_dst_t), device=DEVICE, dtype=torch.float64)
                for si in range(n_shuf):
                    perm = torch.randperm(c_src_s, generator=gen).to(DEVICE)
                    dh_sh = torch.einsum("vc,ncd->nvd", b_sub[:, perm], ty_s)
                    dpre_sh = torch.einsum("nvd,vqd->nvq", dh_sh, r_dst)
                    a_sh = (pre_cf + dpre_sh) * ((pre_cf + dpre_sh) > tau_dst.unsqueeze(0)).float()
                    evs = ((a_sh - a_real) * w_q).square().sum(dim=(0, 2)).double()
                    shuf_err_v[si] = evs
                    sh_fvus.append(float(evs.sum() / den_v.sum().clamp_min(1e-8)))

                sh_mean_err = float(shuf_err_v.mean(dim=0).sum())
                w_val = float(w_st_np[s, t])
                bucket = "intra" if s == t else "cross"
                err_real_sum[bucket] += float(err_v.sum())
                err_shuf_sum[bucket] += sh_mean_err
                den_sum[bucket] += float(den_v.sum())
                err_real_sum["weighted"] += w_val * float(err_v.sum())
                err_shuf_sum["weighted"] += w_val * sh_mean_err
                den_sum["weighted"] += w_val * float(den_v.sum())

                if s == t:
                    tr_intra_r.append(real_fvu)
                    tr_intra_s.append(float(np.mean(sh_fvus)))
                else:
                    tr_cross_r.append(real_fvu)
                    tr_cross_s.append(float(np.mean(sh_fvus)))

                # Pairwise VJP & Causal Drop + L1/L2 + 7.3 Deep Residual & Node Energy
                r_src_w = torch.einsum("ncd,vqd->ncvq", ty_s, r_dst)  # [1008, ~56, ~56, 12]
                a_real_w = a_real * w_q
                da_true_w = da_true * w_q
                r_real_tok = a_real_w.abs().sum(dim=-1)
                r_src_e = ty_s.norm(dim=-1)

                for vi in range(c_dst_t):
                    dst_fid = dst_fids[int(d_loc[vi])]
                    if s == t:
                        node_energy[dst_fid] = float(a_real_w[:, vi, :].square().sum())
                        node_deep_res_num[dst_fid] = float(err_v[vi])
                        node_deep_res_den[dst_fid] = float(a_real_w[:, vi, :].square().sum())

                    dp_uv = r_src_w[:, :, vi, :]
                    u_ab = pre_real[:, vi : vi + 1, :] - dp_uv
                    a_ab = u_ab * (u_ab > tau_dst[vi].view(1, 1, Q_FLOW_PRIM)).float()
                    r_ab = (a_ab * w_q[:, vi : vi + 1, :]).abs().sum(dim=-1)
                    rv_tok = r_real_tok[:, vi]
                    gd_v = rv_tok > 1e-6
                    if gd_v.any():
                        drops = (rv_tok[gd_v, None] - r_ab[gd_v]).clamp_min(0.0).sum(dim=0) / rv_tok[gd_v].sum().clamp_min(1e-8)
                        conds = (r_src_e[gd_v] > 1e-6).float().mean(dim=0)
                    else:
                        drops = torch.zeros(c_src_s, device=DEVICE)
                        conds = torch.zeros(c_src_s, device=DEVICE)

                    vjp_den = (dpre_true[:, vi, :] * sc[vi].unsqueeze(0)).square().sum().clamp_min(1e-8)
                    vjps = ((dp_uv * sc[vi].view(1, 1, Q_FLOW_PRIM)).square().sum(dim=(0, 2)) / vjp_den).clamp_min(0.0).sqrt()

                    mv, md = float(vjps.max()), float(drops.max())
                    if s == t:
                        node_vjp_max_intra[dst_fid] = max(node_vjp_max_intra[dst_fid], mv)
                        node_drop_max_intra[dst_fid] = max(node_drop_max_intra[dst_fid], md)

                        u_cont = pre_cf[:, vi : vi + 1, :] + dp_uv
                        a_cont = u_cont * (u_cont > tau_dst[vi].view(1, 1, Q_FLOW_PRIM)).float()
                        da_cont = (a_cont - a_cf[:, vi : vi + 1, :]) * w_q[:, vi : vi + 1, :]
                        l1_fvus = (da_true_w[:, vi : vi + 1, :] - da_cont).square().sum(dim=(0, 2)) / den_v[vi].clamp_min(1e-8)
                        has_nt = float(den_v[vi] / max(float(node_deep_res_den[dst_fid]), 1e-8)) >= 0.05
                        for ui in range(c_src_s):
                            sfid = src_fids[int(s_loc[ui])]
                            if has_nt and float(l1_fvus[ui]) <= 0.05 and float(conds[ui]) >= 0.80:
                                node_has_l1[dst_fid] = True
                            if float(conds[ui]) >= 0.80 and float(drops[ui]) >= 0.15:
                                node_has_l2[dst_fid] = True
                                l2_total_edges += 1
                                if radii_aud[dst_fid] > radii_aud[sfid]:
                                    l2_rad_ok += 1
                    else:
                        node_vjp_max_cross[dst_fid] = max(node_vjp_max_cross[dst_fid], mv)
                        node_drop_max_cross[dst_fid] = max(node_drop_max_cross[dst_fid], md)

                    # Add multi-parent weighted DAG edges when strong causal edge or positive flow shuffle drop exists
                    fvu_sh_v = (shuf_err_v[:, vi] / den_v[vi].clamp_min(1e-8)).cpu().numpy()
                    delta_v = float(fvu_sh_v.mean()) - float(err_v[vi] / den_v[vi].clamp_min(1e-8))
                    z_v = delta_v / (float(fvu_sh_v.std(ddof=1)) / math.sqrt(float(n_shuf)) + 1e-6)
                    strong_dep = max(mv, md) >= 0.15
                    if (s == t and (strong_dep or (delta_v > 0.005 and z_v >= 1.5))) or (s != t and strong_dep and delta_v > 0.005):
                        bv = b_sub[vi].cpu().numpy()
                        bs = float(bv.sum())
                        if bs > 1e-12:
                            dw = max(delta_v, 0.01)
                            kept = [(ui, float(bv[ui])) for ui in range(c_src_s) if (bv[ui] / bs >= 0.15 and bv[ui] > 0.05)]
                            if not kept:
                                kb = int(np.argmax(bv))
                                if bv[kb] > 0.05:
                                    kept = [(kb, float(bv[kb]))]
                            for ui, bw in kept:
                                u_fid = src_fids[int(s_loc[ui])]
                                ew = bw * dw * (1.0 if s == t else 0.25)
                                adj_sym[u_fid, dst_fid] += ew
                                adj_sym[dst_fid, u_fid] += ew
                                in_deg_dag[dst_fid] += 1
                                out_deg_dag[u_fid] += 1
                                n_dag_edges += 1
                del r_src_w

        ir, is_ = float(np.mean(tr_intra_r)), float(np.mean(tr_intra_s))
        cr, cs = float(np.mean(tr_cross_r)), float(np.mean(tr_cross_s))
        per_trans.append({
            "transition": f"B{src_b}->B{dst_b}",
            "tau": round(float(flow.get_tau(l_idx)), 4),
            "intra_real_fvu": round(ir, 5), "intra_8shuf_fvu": round(is_, 5), "intra_shuf_deg": round(is_ - ir, 5),
            "cross_real_fvu": round(cr, 5), "cross_8shuf_fvu": round(cs, 5), "cross_shuf_deg": round(cs - cr, 5),
            "cross_task_routing_mass_frac": round(c_mass, 4),
        })

    # True L1-L4 Counts: BOTH V8.3 Legacy AND Restored-7.3 Strict Energy/DeepResidual Gates
    layer_med_e = {b: float(np.median([node_energy[f] for f in micro["fids_by_block"][b]])) for b in BLOCKS_8[1:]}
    cnt_strict = {"b5_root": len(micro["fids_by_block"][5]), "L1_continuation": 0, "L2_refinement": 0, "L3_routed_dependent": 0, "L4_independent_birth": 0, "unverified_candidate": 0}
    cnt_legacy = copy.deepcopy(cnt_strict)
    l4_ret_strict = []
    for it in catalog:
        b, fid = it["block"], it["fid"]
        if b == 5:
            continue
        mv_all = max(node_vjp_max_intra[fid], node_vjp_max_cross[fid])
        md_all = max(node_drop_max_intra[fid], node_drop_max_cross[fid])
        eu = exp_up_by_fid[fid]
        dr_frac = node_deep_res_num[fid] / max(node_deep_res_den[fid], 1e-12)
        en_ok = node_energy[fid] >= 0.10 * layer_med_e[b]

        if node_has_l1[fid]:
            lbl_s = lbl_l = "L1_continuation"
        elif node_has_l2[fid]:
            lbl_s = lbl_l = "L2_refinement"
        elif max(mv_all, md_all) >= 0.15:
            lbl_s = lbl_l = "L3_routed_dependent"
        else:
            lbl_l = "L4_independent_birth" if eu < 0.15 else "unverified_candidate"
            lbl_s = "L4_independent_birth" if (en_ok and dr_frac > 0.05 and eu < 0.15) else "unverified_candidate"
            if lbl_s == "L4_independent_birth":
                l4_ret_strict.append(1.0 - eu)
        cnt_strict[lbl_s] += 1
        cnt_legacy[lbl_l] += 1

    # Greedy Modularity Capability Families + Top-12 Real Nonlinear CLIP Selective Ablations
    comm_ids, mod_q = _greedy_weighted_modularity(adj_sym)
    fam_groups: Dict[int, List[int]] = {}
    for fn, cc in enumerate(comm_ids):
        fam_groups.setdefault(cc, []).append(fn)
    multi_fams = [fids for fids in fam_groups.values() if len(fids) >= 2]
    multi_fams.sort(key=lambda fids: (-sum(node_energy[f] for f in fids), -len(fids)))
    cross_fam_cnt = sum(1 for fids in multi_fams if len({catalog[f]["task_idx"] for f in fids}) >= 2)
    cross_layer_fam_cnt = sum(1 for fids in multi_fams if len({catalog[f]["block"] for f in fids}) >= 2)

    logp_base = [F.log_softmax(lg, dim=-1) for lg in lg_true_rw]
    p_base = [lp.exp() for lp in logp_base]
    top_abl = []
    for f_rank, abl_fids in enumerate(multi_fams[:12]):
        abl_set = set(abl_fids)
        slots_abl = {}
        for b in BLOCKS_8:
            bas = micro["basis_by_block"][b]
            fids_b = micro["fids_by_block"][b]
            alpha_t = micro["alpha_true_by_block"][b]
            for t_idx in range(3):
                keep_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx and fid not in abl_set]
                alpha_k = alpha_t[keep_pos].sum(dim=0) if keep_pos else torch.zeros(bas["m_l"], dtype=torch.float32)
                slots_abl[(b, t_idx)] = collapse_alpha_to_unique_rw_slots(
                    alpha_k, bas, bias_const=phys["biases"][(b, t_idx)], device=DEVICE, prune_eps=1e-12
                )
        acc_ab, lg_ab = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, slots_abl, ("val_b_fp", "audit3_int"))
        kl_t = {tn: round(float((p_base[ti] * (logp_base[ti] - F.log_softmax(lg_ab[ti], dim=-1))).sum(dim=-1).mean()), 5) for ti, tn in enumerate(TASKS)}
        dacc_t = {tn: round(acc_ab[tn] - acc_true_rw[tn], 3) for tn in TASKS}
        top_abl.append({
            "family_rank": f_rank + 1, "n_nodes": len(abl_fids),
            "n_tasks": len({catalog[f]["task_idx"] for f in abl_fids}),
            "n_blocks": len({catalog[f]["block"] for f in abl_fids}),
            "max_kl": max(kl_t.values()), "worst_dacc_pp": min(dacc_t.values()),
            "kl_by_task": kl_t, "dacc_pp_by_task": dacc_t,
        })

    def _agg(k: str) -> dict:
        r = err_real_sum[k] / max(den_sum[k], 1e-12)
        s = err_shuf_sum[k] / max(den_sum[k], 1e-12)
        return {"real_fvu": round(r, 5), "shuf8_fvu": round(s, 5), "shuffle_degradation": round(s - r, 5)}

    summary = {
        "model": mname,
        "overall_42tok_flow": {
            "intra_task": _agg("intra"),
            "cross_task": _agg("cross"),
            "w_st_native_priority_weighted": _agg("weighted"),
            "cross_task_routing_mass_frac_mean": round(float(np.mean(cross_mass_list)), 4),
        },
        "per_transition": per_trans,
        "l1_l4_mechanistic_audit": {
            "restored_73_strict_counts": cnt_strict,
            "v83_legacy_counts": cnt_legacy,
            "l2_homologous_edges": l2_total_edges,
            "l2_radial_consistent_frac": round(l2_rad_ok / max(l2_total_edges, 1), 4),
            "l4_strict_mean_retention": round(float(np.mean(l4_ret_strict)), 4) if l4_ret_strict else None,
            "intra_vjp_mean": round(float(node_vjp_max_intra[166:].mean()), 4),
            "intra_drop_mean": round(float(node_drop_max_intra[166:].mean()), 4),
            "cross_vjp_mean": round(float(node_vjp_max_cross[166:].mean()), 4),
            "cross_drop_mean": round(float(node_drop_max_cross[166:].mean()), 4),
        },
        "capability_families_and_clip_ablations": {
            "n_dag_edges": n_dag_edges, "modularity_Q": round(float(mod_q), 4),
            "n_multinode_families": len(multi_fams), "n_cross_task_families": cross_fam_cnt,
            "n_cross_layer_families": cross_layer_fam_cnt,
            "top12_max_kl": round(max((x["max_kl"] for x in top_abl), default=0.0), 5),
            "top12_worst_dacc_pp": round(min((x["worst_dacc_pp"] for x in top_abl), default=0.0), 3),
            "top12_families": top_abl,
        },
    }
    ov = summary["overall_42tok_flow"]
    print(
        f"  [TrackB Audit42 {mname:23s}] Intra(real={ov['intra_task']['real_fvu']:.4f}, deg={ov['intra_task']['shuffle_degradation']:+.4f}) | "
        f"Cross(real={ov['cross_task']['real_fvu']:.4f}, deg={ov['cross_task']['shuffle_degradation']:+.4f}) | "
        f"W_st(real={ov['w_st_native_priority_weighted']['real_fvu']:.4f}, deg={ov['w_st_native_priority_weighted']['shuffle_degradation']:+.4f}) | "
        f"cmass={ov['cross_task_routing_mass_frac_mean']:.3f} | L4_73={cnt_strict['L4_independent_birth']}(leg={cnt_legacy['L4_independent_birth']}) Q={mod_q:.3f}",
        flush=True,
    )
    return summary, b_mats_by_l


# ---------------------------------------------------------------------------
# Full 197-Token x Full-RW-Component Control Audit (Zero Top-12 Truncation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_full_197tok_control_audit(
    model_names: List[str],
    b_mats_by_model: Dict[str, List[torch.Tensor]],
    wrapper,
    experts: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    catalog: List[dict],
    micro: dict,
    seed: int = 2026,
    n_shuf: int = 8,
) -> dict:
    """100% Stage-I primitives across all 197 tokens x 48 blind audit3_int imgs (9,456 tokens)."""
    t0 = time.time()
    meta_aud = probes["splits"]["audit3_int"]
    sel_16 = torch.cat([torch.where(meta_aud["task_ids"] == t)[0][:16] for t in range(3)], dim=0)
    hb4_48 = probe["hb4"][:, meta_aud["global_indices"][sel_16]].to(DEVICE)
    traj = run_expert_trajectories(wrapper, hb4_48, experts, return_counterfactual=True, return_attn=True)
    del hb4_48
    trans_params = extract_frozen_block_linear_params(wrapper)
    gen = torch.Generator(device="cpu").manual_seed(seed + 197)
    w_st_np = np.array([[2.0 / 3.0 if s == t else 1.0 / 6.0 for t in range(3)] for s in range(3)])

    acc_stats: Dict[str, Dict[str, Dict[str, float]]] = {
        mn: {bk: {"act_r": 0.0, "act_s": 0.0, "act_d": 0.0, "vec_r": 0.0, "vec_s": 0.0, "vec_d": 0.0}
             for bk in ("intra", "cross", "weighted")}
        for mn in model_names
    }

    for l_idx in range(len(BLOCKS_8) - 1):
        src_b, dst_b = BLOCKS_8[l_idx], BLOCKS_8[l_idx + 1]
        tp = trans_params[l_idx]
        for s in range(3):
            src_factors = [it for it in catalog if it["block"] == src_b and it["task_idx"] == s]
            s_loc = torch.tensor([micro["fid_to_blk_pos"][it["fid"]][1] for it in src_factors], device=DEVICE, dtype=torch.long)
            h_src_full = traj["h_ln2"][l_idx][s].reshape(-1, 768).float()
            th_src = phys["thetas"][(src_b, s)].to(DEVICE)
            a_src_full = activate_phys(h_src_full, th_src)

            y_src = torch.empty((48, 197, len(src_factors), 768), device=DEVICE, dtype=torch.float32)
            for u_i, uf in enumerate(src_factors):
                pids = uf["prim_ids"].to(DEVICE)
                pw = uf["prim_weights"].to(DEVICE) * float(uf["gamma"])
                y_src[:, :, u_i, :] = ((a_src_full[:, pids] * pw[None, :]) @ th_src[pids, 770:]).view(48, 197, 768)

            t_y_197 = transport_y_to_hln2(
                y_src, traj["attn_w"][l_idx][s], traj["std_ln1"][l_idx][s], traj["std_ln2"][l_idx][s],
                tp["ln1_w"], tp["ov_h"], tp["ls1_w"], tp["ln2_w"],
            )  # [9456, c_src_s, 768]
            del a_src_full, y_src

            h_dst_s = traj["h_ln2"][l_idx + 1][s].reshape(-1, 768).float()
            h_cf_s = traj["h_cf_next"][l_idx][s].reshape(-1, 768).float()
            perms_s = [torch.randperm(len(src_factors), generator=gen).to(DEVICE) for _ in range(n_shuf)]

            for t in range(3):
                dst_factors = [it for it in catalog if it["block"] == dst_b and it["task_idx"] == t]
                d_loc = torch.tensor([micro["fid_to_blk_pos"][it["fid"]][1] for it in dst_factors], device=DEVICE, dtype=torch.long)
                th_dst = phys["thetas"][(dst_b, t)].to(DEVICE)
                bucket = "intra" if s == t else "cross"
                w_val = float(w_st_np[s, t])

                # Slice B_sub per model for this (l_idx, s, t)
                b_subs = {mn: b_mats_by_model[mn][l_idx].to(DEVICE)[d_loc][:, s_loc] for mn in model_names}

                for vi, vf in enumerate(dst_factors):
                    pids = vf["prim_ids"].to(DEVICE)
                    pw = vf["prim_weights"].to(DEVICE) * float(vf["gamma"])
                    r_v = th_dst[pids, :768]
                    b_v = th_dst[pids, 768]
                    t_v = th_dst[pids, 769]
                    w_eff = th_dst[pids, 770:] * pw[:, None]
                    g_w = (w_eff @ w_eff.T).double()

                    pre_cf = F.linear(h_cf_s, r_v, b_v)
                    pre_real = F.linear(h_dst_s, r_v, b_v)
                    a_cf = pre_cf * (pre_cf > t_v).float()
                    a_real = pre_real * (pre_real > t_v).float()
                    da_true = a_real - a_cf

                    da_sq = float((da_true * pw[None, :]).square().sum().item())
                    vec_den = float(((da_true.T @ da_true).double() * g_w).sum().item())
                    pw_sq = (pw ** 2).double()

                    for mn in model_names:
                        b_row = b_subs[mn][vi]  # [c_src_s]
                        dh_r = torch.einsum("c,ncd->nd", b_row, t_y_197)
                        u_r = pre_cf + (dh_r @ r_v.T)
                        err_r = (u_r * (u_r > t_v).float()) - a_real
                        ar_e = float(((err_r.square().sum(dim=0).double()) * pw_sq).sum().item())
                        vr_e = float(((err_r.T @ err_r).double() * g_w).sum().clamp_min(0.0).item())

                        # 8 shuffles
                        b_sh = torch.stack([b_row[p] for p in perms_s], dim=0)  # [8, c_src_s]
                        dh_sh = torch.einsum("kc,ncd->knd", b_sh, t_y_197)
                        u_sh = pre_cf.unsqueeze(0) + (dh_sh @ r_v.T)
                        err_sh = (u_sh * (u_sh > t_v).float()) - a_real.unsqueeze(0)
                        as_e = float(((err_sh.square().sum(dim=1).mean(dim=0).double()) * pw_sq).sum().item())
                        # Mean 768D output error across 8 shuffles
                        e_mat_sh = torch.einsum("kni,knj->kij", err_sh, err_sh).mean(dim=0).double()
                        vs_e = float((e_mat_sh * g_w).sum().clamp_min(0.0).item())

                        acc_stats[mn][bucket]["act_r"] += ar_e
                        acc_stats[mn][bucket]["act_s"] += as_e
                        acc_stats[mn][bucket]["act_d"] += da_sq
                        acc_stats[mn][bucket]["vec_r"] += vr_e
                        acc_stats[mn][bucket]["vec_s"] += vs_e
                        acc_stats[mn][bucket]["vec_d"] += vec_den

                        acc_stats[mn]["weighted"]["act_r"] += w_val * ar_e
                        acc_stats[mn]["weighted"]["act_s"] += w_val * as_e
                        acc_stats[mn]["weighted"]["act_d"] += w_val * da_sq
                        acc_stats[mn]["weighted"]["vec_r"] += w_val * vr_e
                        acc_stats[mn]["weighted"]["vec_s"] += w_val * vs_e
                        acc_stats[mn]["weighted"]["vec_d"] += w_val * vec_den
            del t_y_197
            torch.cuda.empty_cache()

    del traj
    torch.cuda.empty_cache()

    out = {"n_tokens_evaluated": 9456, "zero_top12_truncation": True, "models": {}}
    for mn in model_names:
        m_res = {}
        for bk in ("intra", "cross", "weighted"):
            d = acc_stats[mn][bk]
            ar = d["act_r"] / max(d["act_d"], 1e-12)
            as_ = d["act_s"] / max(d["act_d"], 1e-12)
            vr = d["vec_r"] / max(d["vec_d"], 1e-12)
            vs = d["vec_s"] / max(d["vec_d"], 1e-12)
            m_res[bk] = {
                "full_prim_act_real_fvu": round(ar, 5),
                "full_prim_act_8shuf_fvu": round(as_, 5),
                "full_prim_act_shuf_deg": round(as_ - ar, 5),
                "full_768d_vec_real_fvu": round(vr, 5),
                "full_768d_vec_8shuf_fvu": round(vs, 5),
                "full_768d_vec_shuf_deg": round(vs - vr, 5),
            }
        out["models"][mn] = m_res
        print(
            f"  [TrackB Full197 {mn:23s}] Intra(vec_r={m_res['intra']['full_768d_vec_real_fvu']:.4f}, deg={m_res['intra']['full_768d_vec_shuf_deg']:+.4f}) | "
            f"Cross(vec_r={m_res['cross']['full_768d_vec_real_fvu']:.4f}, deg={m_res['cross']['full_768d_vec_shuf_deg']:+.4f}) | "
            f"W_st(vec_r={m_res['weighted']['full_768d_vec_real_fvu']:.4f}, deg={m_res['weighted']['full_768d_vec_shuf_deg']:+.4f})",
            flush=True,
        )
    out["runtime_sec"] = round(time.time() - t0, 2)
    return out


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()
    V84_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    V84_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    check_disk_budget(V84_ARTIFACTS_DIR)

    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step1_rep = json.loads((V84_REPORTS_DIR / "step1_v84_region_construction_and_train_report.json").read_text())
    assert step1_rep["frozen_upstream"]["v83_H_unified"] == EXPECTED_V83_H_UNIFIED
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    phys = torch.load(B512_CACHE_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(B512_CACHE_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    models_ckpt = torch.load(V83_ARTIFACTS_DIR / "v83_models.pt", map_location="cpu", weights_only=False)

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    isolation = verify_four_way_split_isolation(probe, probes)
    assert isolation["test_dataset_loads"] == 0

    micro, catalog = mb_pack["micro"], mb_pack["catalog"]
    op_mode = str(models_ckpt["op_mode"])
    n_f_by_blk = {b: len(micro["fids_by_block"][b]) for b in BLOCKS_8}

    # Build in-memory 3x3 train & val caches (ZERO disk writes)
    tr_3x3 = build_3x3_flow_transport_cache("train_fp_a", 12, 3030, wrapper, experts, probe, probes, phys, catalog, micro)
    va_3x3 = build_3x3_flow_transport_cache("val_b_fp", 8, 3031, wrapper, experts, probe, probes, phys, catalog, micro)

    # Encode frozen phase2_frozen train & val tangent vectors
    v_tr_map, v_va_map, v_aud_map, rad_aud_map = {}, {}, {}, {}
    for geom_key, geom_name in (("lorentz_64d", "lorentz"), ("euclidean_64d", "euclidean")):
        fe = V83FactorEncoder(geometry=geom_name, lat_dim=64, op_mode=op_mode).to(DEVICE)
        fe.load_state_dict(models_ckpt["variants"][geom_key]["phase2_frozen"]["encoder"])
        fe.eval().requires_grad_(False)
        with torch.no_grad():
            v_tr_map[geom_name] = fe.manifold_to_tangent(fe.encode(fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)))
            v_va_map[geom_name] = fe.manifold_to_tangent(fe.encode(fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)))
            za = fe.encode(fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE))
            v_aud_map[geom_name] = fe.manifold_to_tangent(za)
            rad_aud_map[geom_name] = v_aud_map[geom_name].norm(dim=-1).cpu().numpy()
        del fe

    # Train 3x3 Native-Priority Flows
    flow_lor_3x3, tr_sum_lor = train_3x3_flow("v84_3x3_lorentz_64d", "lorentz", v_tr_map["lorentz"], v_va_map["lorentz"], tr_3x3, va_3x3, micro, epochs=240)
    flow_euc_3x3, tr_sum_euc = train_3x3_flow("v84_3x3_euclidean_64d", "euclidean", v_tr_map["euclidean"], v_va_map["euclidean"], tr_3x3, va_3x3, micro, epochs=240)

    flow_ckpt_path = V84_ARTIFACTS_DIR / "v84_cross_task_flows.pt"
    atomic_save({
        "op_mode": op_mode,
        "alpha_cross": 0.25,
        "v84_3x3_lorentz_64d": {k: v.cpu() for k, v in flow_lor_3x3.state_dict().items()},
        "v84_3x3_euclidean_64d": {k: v.cpu() for k, v in flow_euc_3x3.state_dict().items()},
    }, flow_ckpt_path)
    tot_art_mb = (V84_ARTIFACTS_DIR / "v84_region_decoders.pt").stat().st_size / (1024.0 * 1024.0) + flow_ckpt_path.stat().st_size / (1024.0 * 1024.0)
    assert tot_art_mb < 60.0, f"Combined V8.4 artifacts exceed 60 MiB: {tot_art_mb:.2f} MiB"

    # Free train/val 3x3 caches cleanly before audit3_int
    del tr_3x3, va_3x3
    torch.cuda.empty_cache()

    # Build blind audit3_int 3x3 cache + shared L4 exp_up + Stage-I CLIP reference
    aud_3x3 = build_3x3_flow_transport_cache("audit3_int", 8, 3032, wrapper, experts, probe, probes, phys, catalog, micro)

    # Phase3 reference encoder embeddings on audit3_int for frozen V8.3 baseline comparison
    fe_p3 = V83FactorEncoder(geometry="lorentz", lat_dim=64, op_mode=op_mode).to(DEVICE)
    fe_p3.load_state_dict(models_ckpt["variants"]["lorentz_64d"]["phase3_joint"]["encoder"])
    fe_p3.eval().requires_grad_(False)
    with torch.no_grad():
        v_aud_p3 = fe_p3.manifold_to_tangent(fe_p3.encode(fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE)))
        rad_aud_p3 = v_aud_p3.norm(dim=-1).cpu().numpy()
    del fe_p3

    fl_v83_p3 = V83CrossLayerFlow(geometry="lorentz", lat_dim=64, n_factors_by_block=n_f_by_blk).to(DEVICE)
    fl_v83_p3.load_state_dict(models_ckpt["variants"]["lorentz_64d"]["phase3_joint"]["flow"])
    fl_v83_p2 = V83CrossLayerFlow(geometry="lorentz", lat_dim=64, n_factors_by_block=n_f_by_blk).to(DEVICE)
    fl_v83_p2.load_state_dict(models_ckpt["variants"]["lorentz_64d"]["phase2_frozen"]["flow"])

    # Shared Stage-I CLIP baseline for ablations + L4 upstream zeroing exp_up
    true_slots = {}
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        alpha_t = micro["alpha_true_by_block"][b]
        for ti in range(3):
            t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == ti]
            true_slots[(b, ti)] = collapse_alpha_to_unique_rw_slots(
                alpha_t[t_pos].sum(dim=0), bas, bias_const=phys["biases"][(b, ti)], device=DEVICE, prune_eps=1e-12
            )
    acc_true_rw, lg_true_rw = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, true_slots, ("val_b_fp", "audit3_int"))

    meta_aud = probes["splits"]["audit3_int"]
    sel_l4 = torch.cat([torch.where(meta_aud["task_ids"] == t)[0][:16] for t in range(3)], dim=0)
    hb4_l4 = probe["hb4"][:, meta_aud["global_indices"][sel_l4]].to(DEVICE)
    experts_zero = {k: (torch.zeros_like(v) if torch.is_tensor(v) else v) for k, v in experts.items()}
    traj_real_l4 = run_expert_trajectories(wrapper, hb4_l4, experts, return_counterfactual=False)
    traj_zero_l4 = run_expert_trajectories(wrapper, hb4_l4, experts_zero, return_counterfactual=False)
    tok_42_orig = probes["tok_84_orig_indices"][probes["tok_sub_indices"]]
    tok_l4_keep = torch.cat([im * 197 + tok_42_orig.long() for im in range(len(sel_l4))], dim=0).to(DEVICE)
    exp_up_by_fid: Dict[int, float] = {}
    with torch.no_grad():
        for l_idx, b in enumerate(BLOCKS_8):
            for ti in range(3):
                hr = traj_real_l4["h_ln2"][l_idx][ti].reshape(-1, 768).float()[tok_l4_keep]
                h0 = traj_zero_l4["h_ln2"][l_idx][ti].reshape(-1, 768).float()[tok_l4_keep]
                th = phys["thetas"][(b, ti)].to(DEVICE)
                ar, a0 = activate_phys(hr, th), activate_phys(h0, th)
                for it in [x for x in catalog if x["block"] == b and x["task_idx"] == ti]:
                    pids = it["prim_ids"].to(DEVICE)
                    pw = it["prim_weights"].to(DEVICE) * float(it["gamma"])
                    yr = ((ar[:, pids] * pw[None, :]) @ th[pids, 770:]).norm(dim=1)
                    y0 = ((a0[:, pids] * pw[None, :]) @ th[pids, 770:]).norm(dim=1)
                    ret = float(torch.minimum(y0, yr).sum() / yr.sum().clamp_min(1e-8))
                    exp_up_by_fid[it["fid"]] = max(0.0, min(1.0, 1.0 - ret))
    del traj_real_l4, traj_zero_l4, hb4_l4
    torch.cuda.empty_cache()

    eval_specs = [
        ("v83_diag_lorentz_p3", fl_v83_p3, v_aud_p3, rad_aud_p3),
        ("v83_diag_lorentz_p2", fl_v83_p2, v_aud_map["lorentz"], rad_aud_map["lorentz"]),
        ("v84_3x3_lorentz_64d", flow_lor_3x3, v_aud_map["lorentz"], rad_aud_map["lorentz"]),
        ("v84_3x3_euclidean_64d", flow_euc_3x3, v_aud_map["euclidean"], rad_aud_map["euclidean"]),
    ]

    flow_audits = {}
    b_mats_by_model = {}
    for mname, fl_m, va_m, ra_m in eval_specs:
        rep_m, bm_m = audit_flow_and_73_mechanisms(
            mname, fl_m, va_m, ra_m, aud_3x3, exp_up_by_fid, micro, catalog,
            wrapper, heads, probe, probes, phys, true_slots, acc_true_rw, lg_true_rw,
        )
        flow_audits[mname] = rep_m
        b_mats_by_model[mname] = bm_m

    del aud_3x3
    torch.cuda.empty_cache()

    full_197_rep = run_full_197tok_control_audit(
        [x[0] for x in eval_specs], b_mats_by_model, wrapper, experts, probe, probes, phys, catalog, micro
    )

    prov = compute_transitive_stage_provenance(
        "MHRON_V84_Step3_TrackB_3x3_Flow_And_Full197_Control",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "v84_step1_H_unified": step1_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"encoder_source": "phase2_frozen", "alpha_cross": 0.25, "epochs": 240, "full_197_audit": True, "ec_loop_executed": False},
    )
    atomic_json({
        "data_split_isolation": isolation,
        "training_summary": {"v84_3x3_lorentz_64d": tr_sum_lor, "v84_3x3_euclidean_64d": tr_sum_euc},
        "combined_v84_artifacts_mib": round(tot_art_mb, 2),
        "blind_42tok_3x3_flow_and_73_mechanisms": flow_audits,
        "blind_full_197tok_full_prim_control": full_197_rep,
        "ec_loop_executed": False,
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }, V84_REPORTS_DIR / "step3_v84_cross_task_flow_and_full197_report.json")
    print(f"[V8.4 Step 3] COMPLETE in {time.time()-t0:.1f}s (combined_artifacts={tot_art_mb:.2f} MiB, test_dataset_loads={isolation['test_dataset_loads']})", flush=True)


if __name__ == "__main__":
    main()
