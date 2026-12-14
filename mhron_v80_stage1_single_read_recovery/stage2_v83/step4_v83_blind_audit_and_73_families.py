"""MHRON V8.3 Step 4: Strictly Read-Only Blind Audit (`audit3_int`, ZERO `test_dataset` loads):
  A) Four Independent Factor-Decoder Tests (Anchor, Cross-View Re-encoded + 8-Block CLIP RW Execution,
     Unseen `synth_holdout` Val, and Blind `synth_holdout` Physical RW Execution on `audit3_int`)
     comparing `Phase-2 Frozen Encoder` vs `Phase-3 Paired Joint` across `Lorentz-64D`, `Lorentz-32D`,
     and `Euclidean-64D`.
  B) G2 Re-Encoded Relational Audit + Full Restored 7.3 Cross-Layer Flow & Mechanistic Family Audit:
     - 7-transition 8-shuffle paired counterfactual degradation
     - True L1-L4 Mechanistic Evolution Audit (L1 Continuation, L2 Homologous Refinement + radial frac,
       L3 Routed Dependency, L4 True Independent Birth via zeroed-upstream trajectories)
     - Multi-parent weighted DAG + Deterministic Greedy Modularity Capability Families
     - Real Nonlinear CLIP Selective Ablations on Top-12 Highest-Energy Capability Families.
"""
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
from phase0_probe_ops import run_expert_trajectories
from stage2_b5_b12 import ARTIFACTS_DIR as B512_ARTIFACTS_DIR
from stage2_b5_b12 import BLOCKS_8, REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.g2_space_lorentz_vs_euclid import (
    build_intra_and_inter_slates_b5_b12,
    compute_split_fingerprints_and_affinities_b5_b12,
    evaluate_space_split_b5_b12,
)
from stage2_b5_b12.p4_region_jacobian_native_audit import gram_fvu, log_origin_smooth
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
    load_experts,
    load_v71_probe,
)
from stage2_v83 import ARTIFACTS_DIR, B512_CACHE_DIR, REPORTS_DIR, V83_CACHE_DIR
from stage2_v83.step1_v83_microbasis_and_dataset import (
    collapse_alpha_to_unique_rw_slots,
    eval_unique_slots,
)
from stage2_v83.step2_v83_direct_upper_bound import evaluate_physical_rw_fvu
from stage2_v83.step3_v83_g2_flow_and_decoder import (
    Q_FLOW_PRIM,
    V83CrossLayerFlow,
    V83FactorEncoder,
    V83NonNegativeFactorDecoder,
    build_flow_transport_cache_for_split,
    compute_flow_loss_from_b,
)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return 0.0
    rho, _ = stats.spearmanr(x, y)
    return float(rho) if np.isfinite(rho) else 0.0


def _greedy_weighted_modularity(adj_w: np.ndarray) -> Tuple[List[int], float]:
    """Deterministic greedy modularity optimization on symmetric non-negative DAG weight matrix."""
    n = int(adj_w.shape[0])
    if n == 0:
        return [], 0.0
    m2 = float(adj_w.sum())
    if m2 <= 1e-12:
        return list(range(n)), 0.0

    k = adj_w.sum(axis=1)
    comm = list(range(n))
    tot = k.copy()
    nbrs = [np.nonzero(adj_w[i] > 1e-12)[0] for i in range(n)]

    for _ in range(40):
        moved = False
        for i in range(n):
            if len(nbrs[i]) == 0:
                continue
            ci = comm[i]
            tot[ci] -= k[i]
            k_i = k[i]
            w_to_c: Dict[int, float] = {}
            for j in nbrs[i]:
                cj = comm[j]
                w_to_c[cj] = w_to_c.get(cj, 0.0) + float(adj_w[i, j])
            k_i_in_cur = w_to_c.get(ci, 0.0)
            best_c, best_gain = ci, 0.0
            for c_cand, w_ic in w_to_c.items():
                if c_cand == ci:
                    continue
                gain = (w_ic - k_i_in_cur) - k_i * (tot[c_cand] - tot[ci]) / m2
                if gain > best_gain + 1e-10:
                    best_gain = gain
                    best_c = c_cand
            comm[i] = best_c
            tot[best_c] += k_i
            if best_c != ci:
                moved = True
        if not moved:
            break

    remap: Dict[int, int] = {}
    comp_comm = []
    for c in comm:
        if c not in remap:
            remap[c] = len(remap)
        comp_comm.append(remap[c])

    q_val = 0.0
    for i in range(n):
        for j in nbrs[i]:
            if comp_comm[i] == comp_comm[j]:
                q_val += float(adj_w[i, j])
    for cid in range(len(remap)):
        s_c = sum(float(k[i]) for i in range(n) if comp_comm[i] == cid)
        q_val -= (s_c * s_c) / m2
    return comp_comm, float(q_val / m2)


@torch.no_grad()
def evaluate_full_clip_rw_tasks(
    wrapper,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    slots_by_blk_task: Dict[Tuple[int, int], Tuple[torch.Tensor, ...]],
    split_names: Sequence[str] = ("audit3_int",),
) -> Tuple[Dict[str, float], List[torch.Tensor]]:
    """Run consecutive 8-block Base-CLIP + RW slots trajectory on held-out images (ZERO test_dataset)."""
    v = wrapper.visual
    bidx = wrapper.block_indices
    idx_all = torch.cat([probes["splits"][s]["global_indices"] for s in split_names], dim=0)
    tid_all = torch.cat([probes["splits"][s]["task_ids"] for s in split_names], dim=0)
    lbl_all = torch.cat([probes["splits"][s]["labels"] for s in split_names], dim=0)

    accs = {}
    logits_list = []
    with torch.amp.autocast(device_type="cuda", enabled=False):
        for t_idx, tname in enumerate(TASKS):
            mask = tid_all == t_idx
            x = probe["hb4"][:, idx_all[mask]].float().to(DEVICE)
            lbl = lbl_all[mask].to(DEVICE)
            for l_idx, b in enumerate(BLOCKS_8):
                blk = v.transformer.resblocks[bidx[l_idx]]
                mlp = blk.mlp
                xm = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                hl = blk.ln_2(xm)
                y_base = blk.ls_2(mlp(hl)).float()
                sl = slots_by_blk_task[(b, t_idx)]
                b_now = hl.shape[1]
                y_rw = eval_unique_slots(hl.permute(1, 0, 2).reshape(b_now * 197, 768), sl).view(b_now, 197, 768).permute(1, 0, 2)
                x = xm + y_base + y_rw
            xf = x.permute(1, 0, 2)
            xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
            xf = v.ln_post(xf)
            if v.proj is not None:
                xf = xf @ v.proj.float()
            lg = heads[tname](xf)
            accs[tname] = round(100.0 * float((lg.argmax(dim=-1) == lbl).float().mean()), 3)
            logits_list.append(lg.cpu())
    accs["macro"] = round(float(np.mean([accs[t] for t in TASKS])), 3)
    return accs, logits_list


@torch.no_grad()
def audit_decoder_four_tests(
    encoder: V83FactorEncoder,
    decoder: V83NonNegativeFactorDecoder,
    fp_ab: dict,
    ds_pack: dict,
    mb_pack: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    wrapper,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    logits_true_rw_ref: List[torch.Tensor],
) -> dict:
    """Run all 4 mandatory Decoder tests on held-out/blind splits."""
    encoder.eval()
    decoder.eval()
    micro = mb_pack["micro"]
    catalog = mb_pack["catalog"]
    grams_gpu = {k: v.to(DEVICE) for k, v in mb_pack["grams"].items()}
    eps0_rms = float(mb_pack["eps0_rms"])
    synth_ho = ds_pack["synth_holdout"]

    fids_gpu = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    alpha_true_gpu = {b: micro["alpha_true_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    syn_ho_a_gpu = {b: synth_ho["alphas_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    n_ho_b = len(synth_ho["alphas_by_block"][5])

    z_A = encoder.encode(fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE))
    z_Aud = encoder.encode(fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE))
    z_HoVal = encoder.encode(synth_ho["x_even_val"].to(DEVICE), synth_ho["s_hat_val"].to(DEVICE))
    z_HoAud = encoder.encode(synth_ho["x_even_aud"].to(DEVICE), synth_ho["s_hat_aud"].to(DEVICE))

    t1_gram, t2_gram, t3_gram, t4_gram = [], [], [], []
    t4_intra_g, t4_cross_g = [], []
    pred_cv_by_b, pred_ho_aud_by_b = {}, {}
    per_blk_cv = {}

    for b_idx, b in enumerate(BLOCKS_8):
        fids = fids_gpu[b]
        mA = grams_gpu[("audit3_int", b)]
        mV = grams_gpu[("val_b_fp", b)]
        p1 = decoder.forward_block(z_A[fids], b)
        p2 = decoder.forward_block(z_Aud[fids], b)
        pred_cv_by_b[b] = p2.cpu()
        f1 = gram_fvu(p1, alpha_true_gpu[b], mA, eps0_rms).cpu().tolist()
        f2 = gram_fvu(p2, alpha_true_gpu[b], mA, eps0_rms).cpu().tolist()
        t1_gram.extend(f1)
        t2_gram.extend(f2)
        per_blk_cv[f"B{b}"] = {
            "t1_anchor_gram_mean": round(float(np.mean(f1)), 5),
            "t2_cross_view_gram_mean": round(float(np.mean(f2)), 5),
            "t2_cross_view_gram_median": round(float(np.median(f2)), 5),
        }

        s0, s1 = b_idx * n_ho_b, (b_idx + 1) * n_ho_b
        p3 = decoder.forward_block(z_HoVal[s0:s1], b)
        p4 = decoder.forward_block(z_HoAud[s0:s1], b)
        pred_ho_aud_by_b[b] = p4.cpu()
        t3_gram.extend(gram_fvu(p3, syn_ho_a_gpu[b], mV, eps0_rms).cpu().tolist())
        f4 = gram_fvu(p4, syn_ho_a_gpu[b], mA, eps0_rms).cpu().tolist()
        t4_gram.extend(f4)
        flags_b = synth_ho["is_cross_task"][s0:s1]
        for val, flg in zip(f4, flags_b):
            if flg:
                t4_cross_g.append(val)
            else:
                t4_intra_g.append(val)

    rw_cv = evaluate_physical_rw_fvu(pred_cv_by_b, micro["alpha_true_by_block"], micro, h_aud_by_b, eps0_rms)
    rw_syn = evaluate_physical_rw_fvu(pred_ho_aud_by_b, synth_ho["alphas_by_block"], micro, h_aud_by_b, eps0_rms)

    # Full 8-block single-task CLIP RW execution from cross-view blind audit3_int decoded alpha_hat
    slots_dec_clip = {}
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        p_b = pred_cv_by_b[b].to(DEVICE)
        for t_idx in range(3):
            t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx]
            alpha_t_sum = p_b[t_pos].sum(dim=0)
            slots_dec_clip[(b, t_idx)] = collapse_alpha_to_unique_rw_slots(
                alpha_t_sum, bas, bias_const=phys["biases"][(b, t_idx)], device=DEVICE, prune_eps=1e-12
            )
    clip_acc, clip_logits = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, slots_dec_clip, ("audit3_int",))
    kl_vs_rw = {}
    for t_idx, tname in enumerate(TASKS):
        p_ref = F.softmax(logits_true_rw_ref[t_idx], dim=-1)
        log_p_ref = F.log_softmax(logits_true_rw_ref[t_idx], dim=-1)
        log_q = F.log_softmax(clip_logits[t_idx], dim=-1)
        kl_vs_rw[tname] = round(float((p_ref * (log_p_ref - log_q)).sum(dim=-1).mean()), 5)

    return {
        "test1_anchor_gram_fvu_mean": round(float(np.mean(t1_gram)), 5),
        "test2_cross_view_gram_fvu_mean": round(float(np.mean(t2_gram)), 5),
        "test2_cross_view_gram_fvu_median": round(float(np.median(t2_gram)), 5),
        "test2_cross_view_gram_fvu_p90": round(float(np.quantile(t2_gram, 0.90)), 5),
        "test2_cross_view_pass_le_005": round(float((np.array(t2_gram) <= 0.05).mean()), 4),
        "test2_cross_view_pass_le_015": round(float((np.array(t2_gram) <= 0.15).mean()), 4),
        "test2_cross_view_physical_rw": rw_cv,
        "test2_8block_clip_rw_acc": clip_acc,
        "test2_8block_clip_kl_vs_true_rw": kl_vs_rw,
        "test3_unseen_synth_val_gram_fvu_mean": round(float(np.mean(t3_gram)), 5),
        "test4_blind_synth_audit_gram_fvu_mean": round(float(np.mean(t4_gram)), 5),
        "test4_blind_synth_intra_gram_fvu_mean": round(float(np.mean(t4_intra_g)), 5),
        "test4_blind_synth_cross_gram_fvu_mean": round(float(np.mean(t4_cross_g)), 5),
        "test4_blind_synth_physical_rw": rw_syn,
        "per_block_cross_view": per_blk_cv,
    }


@torch.no_grad()
def run_restored_73_flow_and_family_audit(
    encoder: V83FactorEncoder,
    flow: V83CrossLayerFlow,
    fp_ab: dict,
    mb_pack: dict,
    flow_aud_cache: dict,
    wrapper,
    heads: dict,
    experts: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    seed: int = 2026,
    n_shuf: int = 8,
    top_k_abl: int = 12,
) -> dict:
    """
    Full V8.3 restoration of MHRON 7.3 Audit 3 on blind `audit3_int`:
      1) Paired 8-shuffle counterfactual Flow FVU across all 7 adjacent transitions B5->B6 .. B11->B12
      2) True L1-L4 Mechanistic Evolution Audit (with real zeroed-upstream expert trajectories for L4)
      3) Multi-parent weighted DAG + Greedy Modularity capability families
      4) Real Nonlinear CLIP Selective Ablations on Top-12 highest-energy families (`val_b_fp U audit3_int`).
    """
    t0 = time.time()
    encoder.eval()
    flow.eval()
    micro = mb_pack["micro"]
    catalog = mb_pack["catalog"]
    n_f = len(catalog)
    fids_gpu = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}

    z_Aud = encoder.encode(fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE))
    v_Aud = encoder.manifold_to_tangent(z_Aud)
    radii_aud = (log_origin_smooth(z_Aud).norm(dim=-1) if encoder.geometry == "lorentz" else z_Aud.norm(dim=-1)).cpu().numpy()

    gen = torch.Generator(device="cpu").manual_seed(seed + 707)

    # 1) Build B_l across all 7 transitions + 8-shuffle counterfactual FVU
    b_mats_by_l: List[torch.Tensor] = []
    per_trans_flow = []
    tot_act_err_real, tot_act_err_shuf, tot_act_den = 0.0, 0.0, 0.0

    # Per-node L1-L4 & shuffle accumulators
    node_stats: Dict[int, dict] = {}
    for it in catalog:
        if it["block"] == 5:
            node_stats[it["fid"]] = {"role": "b5_root", "delta_v": 0.0, "z_v": 0.0, "max_vjp": 0.0, "max_drop": 0.0, "exp_up": 1.0}

    # Precompute L4 upstream-zeroing factor energy retention across audit3_int (16 imgs/task = 48 imgs)
    meta_aud = probes["splits"]["audit3_int"]
    sel_l4 = torch.cat([torch.where(meta_aud["task_ids"] == t)[0][:16] for t in range(3)], dim=0)
    hb4_l4 = probe["hb4"][:, meta_aud["global_indices"][sel_l4]].to(DEVICE)
    experts_zero = {k: (torch.zeros_like(v) if torch.is_tensor(v) else v) for k, v in experts.items()}
    traj_real_l4 = run_expert_trajectories(wrapper, hb4_l4, experts, return_counterfactual=False)
    traj_zero_l4 = run_expert_trajectories(wrapper, hb4_l4, experts_zero, return_counterfactual=False)
    tok_42_orig = probes["tok_84_orig_indices"][probes["tok_sub_indices"]]
    tok_l4_keep = torch.cat([im * 197 + tok_42_orig.long() for im in range(len(sel_l4))], dim=0).to(DEVICE)

    exp_up_by_fid: Dict[int, float] = {}
    for l_idx, b in enumerate(BLOCKS_8):
        for t_idx in range(3):
            hr = traj_real_l4["h_ln2"][l_idx][t_idx].reshape(-1, 768).float()[tok_l4_keep]
            h0 = traj_zero_l4["h_ln2"][l_idx][t_idx].reshape(-1, 768).float()[tok_l4_keep]
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            ar = activate_phys(hr, th)
            a0 = activate_phys(h0, th)
            for it in [x for x in catalog if x["block"] == b and x["task_idx"] == t_idx]:
                pids = it["prim_ids"].to(DEVICE)
                pw = it["prim_weights"].to(DEVICE) * float(it["gamma"])
                yr = ((ar[:, pids] * pw[None, :]) @ th[pids, 770:]).norm(dim=1)
                y0 = ((a0[:, pids] * pw[None, :]) @ th[pids, 770:]).norm(dim=1)
                ret = float(torch.minimum(y0, yr).sum() / yr.sum().clamp_min(1e-8))
                exp_up_by_fid[it["fid"]] = max(0.0, min(1.0, 1.0 - ret))
    del traj_real_l4, traj_zero_l4, hb4_l4

    class_counts = {"b5_root": 0, "L1_continuation": 0, "L2_refinement": 0, "L3_routed_dependent": 0, "L4_independent_birth": 0, "unverified_candidate": 0}
    class_counts["b5_root"] = sum(1 for it in catalog if it["block"] == 5)
    l2_radial_consistent, l2_total_edges = 0, 0
    l4_retentions = []
    adj_sym = np.zeros((n_f, n_f), dtype=np.float64)
    n_dag_edges = 0
    in_deg_dag = np.zeros(n_f, dtype=np.int64)
    out_deg_dag = np.zeros(n_f, dtype=np.int64)

    for l_idx in range(len(BLOCKS_8) - 1):
        src_b, dst_b = BLOCKS_8[l_idx], BLOCKS_8[l_idx + 1]
        src_fids = micro["fids_by_block"][src_b]
        dst_fids = micro["fids_by_block"][dst_b]
        v_src = v_Aud[fids_gpu[src_b]]
        v_dst = v_Aud[fids_gpu[dst_b]]
        b_full, _ = flow.compute_attention(v_src, v_dst, l_idx, update_ema=False)
        b_mats_by_l.append(b_full.cpu())

        # Cross-task mass fraction in unmasked B_full
        src_t_arr = np.array([catalog[f]["task_idx"] for f in src_fids])
        dst_t_arr = np.array([catalog[f]["task_idx"] for f in dst_fids])
        same_task_mask = torch.tensor((dst_t_arr[:, None] == src_t_arr[None, :]), device=DEVICE, dtype=torch.bool)
        cross_task_mass_frac = float(b_full[~same_task_mask].sum() / b_full.sum().clamp_min(1e-12))

        tr_real_fvus = []
        tr_shuf_fvus = [[] for _ in range(n_shuf)]
        col_load_all = b_full.sum(dim=0)
        in_deg_all = (b_full > 1e-3).sum(dim=1).float()
        col_tot = col_load_all.sum().clamp_min(1e-12)
        p_col = (col_load_all / col_tot).clamp_min(1e-12)
        n_eff_par = float(torch.exp(-(p_col * p_col.log()).sum()))
        rad_src = radii_aud[src_fids]
        rad_corr_load = _spearman_corr(rad_src, col_load_all.cpu().numpy())

        for t_idx in range(3):
            td = flow_aud_cache["trans_data"][(l_idx, t_idx)]
            s_loc = td["src_local_pos"]
            d_loc = td["dst_local_pos"]
            c_src_t, c_dst_t = len(s_loc), len(d_loc)
            b_sub = b_full[d_loc.to(DEVICE)][:, s_loc.to(DEVICE)]  # [c_dst_t, c_src_t]

            t_y = td["T_Y"].to(DEVICE).float()
            r_dst = td["r_dst"].to(DEVICE)
            tau_dst = td["tau_dst"].to(DEVICE)
            sc = td["scale_dst"].to(DEVICE)
            pre_cf = td["pre_cf"].to(DEVICE).float()
            dpre_true = td["dpre_true"].to(DEVICE).float()
            da_true = td["da_true"].to(DEVICE).float()
            a_cf = pre_cf * (pre_cf > tau_dst.unsqueeze(0)).float()
            a_real = a_cf + da_true
            pre_real = pre_cf + dpre_true
            w_q = sc.unsqueeze(0)

            dh_real = torch.einsum("vc,ncd->nvd", b_sub, t_y)
            dpre_hat = torch.einsum("nvd,vqd->nvq", dh_real, r_dst)
            a_hat = (pre_cf + dpre_hat) * ((pre_cf + dpre_hat) > tau_dst.unsqueeze(0)).float()
            err_v = ((a_hat - a_real) * w_q).square().sum(dim=(0, 2)).double()
            den_v = (da_true * w_q).square().sum(dim=(0, 2)).double()
            tr_real_fvus.append(float(err_v.sum() / den_v.sum().clamp_min(1e-8)))
            tot_act_err_real += float(err_v.sum())
            tot_act_den += float(den_v.sum())

            shuf_err_v = torch.zeros((n_shuf, c_dst_t), device=DEVICE, dtype=torch.float64)
            for s_i in range(n_shuf):
                perm = torch.randperm(c_src_t, generator=gen).to(DEVICE)
                dh_sh = torch.einsum("vc,ncd->nvd", b_sub[:, perm], t_y)
                dpre_sh = torch.einsum("nvd,vqd->nvq", dh_sh, r_dst)
                a_sh = (pre_cf + dpre_sh) * ((pre_cf + dpre_sh) > tau_dst.unsqueeze(0)).float()
                ev_sh = ((a_sh - a_real) * w_q).square().sum(dim=(0, 2)).double()
                shuf_err_v[s_i] = ev_sh
                tr_shuf_fvus[s_i].append(float(ev_sh.sum() / den_v.sum().clamp_min(1e-8)))
            tot_act_err_shuf += float(shuf_err_v.mean(dim=0).sum())

            # Pairwise causal drop, VJP attribution, co-activation & L1 continuation for True L1-L4
            # Compute all-pair upstream read perturbations per downstream factor v_i
            r_src_weighted = torch.einsum("ncd,vqd->ncvq", t_y, r_dst)  # [N_tok, c_src_t, c_dst_t, Q]
            # Wait: [1008, 55, 55, 12] ~ 140 MB FP32, fits easily!
            a_cf_tot = (a_cf * w_q).square().sum(dim=(0, 2))
            da_true_w = da_true * w_q
            a_real_w = a_real * w_q
            r_real_tok = (a_real_w.abs().sum(dim=-1))  # [N_tok, c_dst_t]
            r_src_e = t_y.norm(dim=-1)  # [N_tok, c_src_t]

            for v_i in range(c_dst_t):
                dst_fid = dst_fids[int(d_loc[v_i])]
                fvu_tr_v = float(err_v[v_i] / den_v[v_i].clamp_min(1e-8))
                fvu_sh_v = (shuf_err_v[:, v_i] / den_v[v_i].clamp_min(1e-8)).cpu().numpy()
                delta_v = float(fvu_sh_v.mean()) - fvu_tr_v
                se_v = float(fvu_sh_v.std(ddof=1)) / math.sqrt(float(n_shuf))
                z_v = delta_v / (se_v + 1e-6)

                dp_uv = r_src_weighted[:, :, v_i, :]  # [N_tok, c_src_t, Q]
                u_ab = pre_real[:, v_i : v_i + 1, :] - dp_uv
                a_ab = u_ab * (u_ab > tau_dst[v_i].view(1, 1, Q_FLOW_PRIM)).float()
                r_ab = (a_ab * w_q[:, v_i : v_i + 1, :]).abs().sum(dim=-1)  # [N_tok, c_src_t]
                rv_tok = r_real_tok[:, v_i]
                gd_v = rv_tok > 1e-6
                if gd_v.any():
                    drops = ((rv_tok[gd_v, None] - r_ab[gd_v]).clamp_min(0.0).sum(dim=0) / rv_tok[gd_v].sum().clamp_min(1e-8))
                    conds = ((r_src_e[gd_v] > 1e-6).float().mean(dim=0))
                else:
                    drops = torch.zeros(c_src_t, device=DEVICE)
                    conds = torch.zeros(c_src_t, device=DEVICE)

                u_cont = pre_cf[:, v_i : v_i + 1, :] + dp_uv
                a_cont = u_cont * (u_cont > tau_dst[v_i].view(1, 1, Q_FLOW_PRIM)).float()
                da_cont = (a_cont - a_cf[:, v_i : v_i + 1, :]) * w_q[:, v_i : v_i + 1, :]
                l1_fvus = ((da_true_w[:, v_i : v_i + 1, :] - da_cont).square().sum(dim=(0, 2)) / den_v[v_i].clamp_min(1e-8))

                vjp_den_v = (dpre_true[:, v_i, :] * sc[v_i].unsqueeze(0)).square().sum().clamp_min(1e-8)
                vjps = ((dp_uv * sc[v_i].view(1, 1, Q_FLOW_PRIM)).square().sum(dim=(0, 2)) / vjp_den_v).clamp_min(0.0).sqrt()

                has_nt_delta = float(den_v[v_i] / (a_real_w[:, v_i, :].square().sum().clamp_min(1e-8))) >= 0.05
                best_l1_u, best_l2_u = None, None
                best_l1_fvu, best_l2_drop = 999.0, -1.0
                max_vjp, max_drop = float(vjps.max()), float(drops.max())
                exp_up = exp_up_by_fid[dst_fid]

                for u_i in range(c_src_t):
                    src_fid = src_fids[int(s_loc[u_i])]
                    fu, cu, du = float(l1_fvus[u_i]), float(conds[u_i]), float(drops[u_i])
                    if has_nt_delta and fu <= 0.05 and cu >= 0.80 and fu < best_l1_fvu:
                        best_l1_u, best_l1_fvu = src_fid, fu
                    if cu >= 0.80 and du >= 0.15:
                        l2_total_edges += 1
                        if radii_aud[dst_fid] > radii_aud[src_fid]:
                            l2_radial_consistent += 1
                        if du > best_l2_drop:
                            best_l2_u, best_l2_drop = src_fid, du

                if best_l1_u is not None:
                    cls_lbl = "L1_continuation"
                elif best_l2_u is not None:
                    cls_lbl = "L2_refinement"
                elif max(max_vjp, max_drop) >= 0.15:
                    cls_lbl = "L3_routed_dependent"
                elif exp_up < 0.15 and max_vjp < 0.15 and max_drop < 0.15:
                    cls_lbl = "L4_independent_birth"
                    l4_retentions.append(1.0 - exp_up)
                else:
                    cls_lbl = "unverified_candidate"

                class_counts[cls_lbl] += 1
                node_stats[dst_fid] = {
                    "role": cls_lbl,
                    "delta_v": delta_v,
                    "z_v": z_v,
                    "max_vjp": max_vjp,
                    "max_drop": max_drop,
                    "exp_up": exp_up,
                }

                # Add multi-parent weighted edges into evolution DAG for nodes with positive causal flow or L1-L3
                if cls_lbl in ("L1_continuation", "L2_refinement", "L3_routed_dependent") or (delta_v > 0.005 and z_v >= 1.5):
                    bv = b_sub[v_i].cpu().numpy()
                    bs = float(bv.sum())
                    if bs > 1e-12:
                        dw = max(delta_v, 0.01)
                        kept = [(u_i, float(bv[u_i])) for u_i in range(c_src_t) if (bv[u_i] / bs >= 0.15 and bv[u_i] > 0.05)]
                        if not kept:
                            kb = int(np.argmax(bv))
                            if bv[kb] > 0.05:
                                kept = [(kb, float(bv[kb]))]
                        for u_i, bw in kept:
                            u_fid = src_fids[int(s_loc[u_i])]
                            ew = bw * dw
                            adj_sym[u_fid, dst_fid] += ew
                            adj_sym[dst_fid, u_fid] += ew
                            in_deg_dag[dst_fid] += 1
                            out_deg_dag[u_fid] += 1
                            n_dag_edges += 1
            del r_src_weighted

        f_real_l = float(np.mean(tr_real_fvus))
        f_shuf_vec = [float(np.mean(tr_shuf_fvus[s_i])) for s_i in range(n_shuf)]
        f_shuf_l = float(np.mean(f_shuf_vec))
        per_trans_flow.append({
            "transition": f"B{src_b}->B{dst_b}",
            "tau": round(float(flow.get_tau(l_idx)), 4),
            "fvu_act_real": round(f_real_l, 5),
            "fvu_act_8shuffle": round(f_shuf_l, 5),
            "shuffle_degradation": round(f_shuf_l - f_real_l, 5),
            "mean_in_deg": round(float(in_deg_all.mean()), 2),
            "N_eff_parents": round(n_eff_par, 2),
            "cross_task_routing_mass_frac": round(cross_task_mass_frac, 4),
            "radial_spearman_col_load": round(rad_corr_load, 4),
        })

    # Greedy modularity families + Top-12 Real Nonlinear CLIP Family Ablations
    comm_ids, mod_q = _greedy_weighted_modularity(adj_sym)
    fam_groups: Dict[int, List[int]] = {}
    for fid_n, cid_c in enumerate(comm_ids):
        fam_groups.setdefault(cid_c, []).append(fid_n)

    tot_e_all = max(sum(float(it["p_bar"]) for it in catalog), 1e-12)
    families = []
    for members in fam_groups.values():
        e_t = [0.0, 0.0, 0.0]
        blks_in = set()
        for f_id in members:
            it = catalog[f_id]
            e_t[it["task_idx"]] += float(it["p_bar"])
            blks_in.add(it["block"])
        e_sum = sum(e_t)
        families.append({
            "members": members,
            "n_instances": len(members),
            "layer_span_count": len(blks_in),
            "energy_share": round(e_sum / tot_e_all, 5),
            "energy_val": e_sum,
            "task_idx_dominant": int(np.argmax(e_t)),
            "n_active_tasks": sum(1 for v in e_t if v / max(e_sum, 1e-12) >= 0.05),
        })
    families.sort(key=lambda r: -r["energy_val"])

    cum_e, n50, n80, n90 = 0.0, None, None, None
    for idx_r, fam in enumerate(families, start=1):
        cum_e += fam["energy_share"]
        if n50 is None and cum_e >= 0.50:
            n50 = idx_r
        if n80 is None and cum_e >= 0.80:
            n80 = idx_r
        if n90 is None and cum_e >= 0.90:
            n90 = idx_r

    # Base full Stage-I RW CLIP reference on `val_b_fp U audit3_int` (zero training split / zero test_dataset)
    true_slots = {}
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        alpha_t = micro["alpha_true_by_block"][b]
        for t_idx in range(3):
            t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx]
            true_slots[(b, t_idx)] = collapse_alpha_to_unique_rw_slots(
                alpha_t[t_pos].sum(dim=0), bas, bias_const=phys["biases"][(b, t_idx)], device=DEVICE, prune_eps=1e-12
            )
    acc_base, lg_base = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, true_slots, ("val_b_fp", "audit3_int"))
    logp_base = [F.log_softmax(l, dim=-1) for l in lg_base]
    p_base = [lp.exp() for lp in logp_base]

    top12_ablations = []
    for r_idx, fam in enumerate(families[: min(top_k_abl, len(families))], start=1):
        abl_set = set(fam["members"])
        slots_abl = dict(true_slots)
        touched_bt = {(catalog[f]["block"], catalog[f]["task_idx"]) for f in abl_set}
        for b, t_idx in touched_bt:
            bas = micro["basis_by_block"][b]
            fids_b = micro["fids_by_block"][b]
            alpha_t = micro["alpha_true_by_block"][b]
            keep_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx and fid not in abl_set]
            alpha_kept = alpha_t[keep_pos].sum(dim=0) if keep_pos else torch.zeros(bas["m_l"], dtype=torch.float32)
            slots_abl[(b, t_idx)] = collapse_alpha_to_unique_rw_slots(
                alpha_kept, bas, bias_const=phys["biases"][(b, t_idx)], device=DEVICE, prune_eps=1e-12
            )
        acc_ab, lg_ab = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, slots_abl, ("val_b_fp", "audit3_int"))
        kl_t, dacc_t = {}, {}
        for ti, tn in enumerate(TASKS):
            kl_t[tn] = round(float((p_base[ti] * (logp_base[ti] - F.log_softmax(lg_ab[ti], dim=-1))).sum(dim=-1).mean()), 5)
            dacc_t[tn] = round(acc_ab[tn] - acc_base[tn], 3)
        top12_ablations.append({
            "family_rank": r_idx,
            "n_instances": fam["n_instances"],
            "layer_span_count": fam["layer_span_count"],
            "energy_share": fam["energy_share"],
            "delta_acc_pp": {**dacc_t, "macro": round(acc_ab["macro"] - acc_base["macro"], 3)},
            "kl_div": {**kl_t, "mean": round(float(np.mean(list(kl_t.values()))), 5)},
        })

    overall_real = tot_act_err_real / max(tot_act_den, 1e-8)
    overall_shuf = tot_act_err_shuf / max(tot_act_den, 1e-8)
    return {
        "flow_overall_fvu_act_real": round(overall_real, 5),
        "flow_overall_fvu_act_8shuffle": round(overall_shuf, 5),
        "flow_overall_shuffle_degradation": round(overall_shuf - overall_real, 5),
        "per_transition": per_trans_flow,
        "true_l1_l4_audit": {
            "node_class_counts": class_counts,
            "l2_homologous_edges": l2_total_edges,
            "l2_radial_consistent_frac": round(l2_radial_consistent / max(l2_total_edges, 1), 4),
            "l4_mean_retention_under_zero_up": round(float(np.mean(l4_retentions)), 4) if l4_retentions else None,
        },
        "capability_families": {
            "modularity_Q": round(mod_q, 4),
            "n_dag_edges": int(n_dag_edges),
            "n_splitting_parents": int((out_deg_dag > 1).sum()),
            "n_merging_children": int((in_deg_dag > 1).sum()),
            "n_families_total": len(families),
            "n_multi_layer_families": sum(1 for f in families if f["layer_span_count"] >= 2),
            "coverage_milestones": {"N_50": n50, "N_80": n80, "N_90": n90},
        },
        "real_clip_val_plus_audit_base_rw_acc": acc_base,
        "top12_family_real_clip_ablations": top12_ablations,
        "runtime_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    check_disk_budget("/root/autodl-tmp")
    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step3_rep = json.loads((REPORTS_DIR / "step3_v83_training_summary.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    phys = torch.load(B512_CACHE_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(B512_CACHE_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    g2_ckpt = torch.load(B512_ARTIFACTS_DIR / "g2_space_models_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    ds_pack = torch.load(V83_CACHE_DIR / "v83_paired_dataset.pt", map_location="cpu", weights_only=False)
    models_ckpt = torch.load(ARTIFACTS_DIR / "v83_models.pt", map_location="cpu", weights_only=False)

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    isolation = verify_four_way_split_isolation(probe, probes)

    catalog = mb_pack["catalog"]
    micro = mb_pack["micro"]
    eps0_rms = float(mb_pack["eps0_rms"])
    eps0_s = float(mb_pack["eps0_s"])
    bases = g2_ckpt["bases"]
    w_inter = g2_ckpt["w_inter"]
    layers_np = np.array([it["layer"] for it in catalog], dtype=np.int64)
    tasks_np = np.array([it["task_idx"] for it in catalog], dtype=np.int64)
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    n_f_by_blk = {b: len(micro["fids_by_block"][b]) for b in BLOCKS_8}

    tok_sub_42 = probes["tok_sub_indices"]
    h_aud_by_b = {
        b: probes["splits"]["audit3_int"]["h"][b][:, tok_sub_42, :].reshape(-1, 768).float()
        for b in BLOCKS_8
    }

    # Base Stage-I RW CLIP reference on blind audit3_int
    true_slots = {}
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        alpha_t = micro["alpha_true_by_block"][b]
        for t_idx in range(3):
            t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx]
            true_slots[(b, t_idx)] = collapse_alpha_to_unique_rw_slots(
                alpha_t[t_pos].sum(dim=0), bas, bias_const=phys["biases"][(b, t_idx)], device=DEVICE, prune_eps=1e-12
            )
    acc_true_rw_aud, lg_true_rw_aud = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, true_slots, ("audit3_int",))

    # G2 audit slates & blind audit3_int Flow transport cache
    comp_a = compute_split_fingerprints_and_affinities_b5_b12("train_fp_a", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_b = compute_split_fingerprints_and_affinities_b5_b12("train_fp_b", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_aud = compute_split_fingerprints_and_affinities_b5_b12("audit3_int", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    sl_a = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_a, layers_np, w_inter, seed=2026, use_pure_ref_positives=False)
    sl_aud = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_aud, layers_np, w_inter, seed=2029, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=True)

    flow_aud_cache = build_flow_transport_cache_for_split(
        "audit3_int", 16, 4040, wrapper, experts, probe, probes, phys, catalog, micro
    )

    op_mode = str(models_ckpt["op_mode"])
    results_variants = {}
    for vname, vdata in models_ckpt["variants"].items():
        geom = vdata["geometry"]
        dim = int(vdata["lat_dim"])
        print(f"\n[V8.3 Step 4] Blind Auditing `{vname}` (op_mode={op_mode})...", flush=True)

        # Evaluate Phase-2 Frozen Encoder vs Phase-3 Paired Joint
        phase_reports = {}
        for pkey in ("phase2_frozen", "phase3_joint"):
            enc_m = V83FactorEncoder(geometry=geom, lat_dim=dim, op_mode=op_mode).to(DEVICE)
            fl_m = V83CrossLayerFlow(geometry=geom, lat_dim=dim, n_factors_by_block=n_f_by_blk).to(DEVICE)
            dec_m = V83NonNegativeFactorDecoder(geometry=geom, lat_dim=dim, m_l_by_block=m_l_by_blk).to(DEVICE)
            enc_m.load_state_dict(vdata[pkey]["encoder"])
            fl_m.load_state_dict(vdata[pkey]["flow"])
            dec_m.load_state_dict(vdata[pkey]["decoder"])
            enc_m.eval().requires_grad_(False)
            fl_m.eval().requires_grad_(False)
            dec_m.eval().requires_grad_(False)

            dec_tests = audit_decoder_four_tests(
                enc_m, dec_m, fp_ab, ds_pack, mb_pack, h_aud_by_b,
                wrapper, heads, probe, probes, phys, lg_true_rw_aud,
            )
            g2_aud = evaluate_space_split_b5_b12(
                enc_m, comp_a, comp_aud, sl_aud, catalog, layers_np, tasks_np,
                n_perm=500 if pkey == "phase3_joint" else 0, compute_fixed_viewa=False,
            )
            p_rep = {"decoder_4tests": dec_tests, "g2_reencoded_audit": g2_aud}
            if pkey == "phase3_joint":
                p_rep["restored_73_flow_and_families"] = run_restored_73_flow_and_family_audit(
                    enc_m, fl_m, fp_ab, mb_pack, flow_aud_cache,
                    wrapper, heads, experts, probe, probes, phys,
                )
            phase_reports[pkey] = p_rep
            print(
                f"  [{vname:13s} | {pkey:13s}] T1={dec_tests['test1_anchor_gram_fvu_mean']:.4f} | "
                f"T2(gram/rw)={dec_tests['test2_cross_view_gram_fvu_mean']:.4f}/{dec_tests['test2_cross_view_physical_rw']['rw_exec_fvu_mean']:.4f} "
                f"(8blk_clip={dec_tests['test2_8block_clip_rw_acc']['macro']:.2f}%) | "
                f"T3={dec_tests['test3_unseen_synth_val_gram_fvu_mean']:.4f} | "
                f"T4(gram/rw)={dec_tests['test4_blind_synth_audit_gram_fvu_mean']:.4f}/{dec_tests['test4_blind_synth_physical_rw']['rw_exec_fvu_mean']:.4f} | "
                f"G2_r16={g2_aud['intra_recall_at_16']:.4f}",
                flush=True,
            )
        results_variants[vname] = phase_reports

    prov = compute_transitive_stage_provenance(
        "Step4_V83_Blind_Decoder_And_73_Family_Audit",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "step3_upstream_H_unified": step3_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"op_mode": op_mode, "n_shuf": 8, "top_k_abl": 12, "ec_loop_executed": False},
    )
    out = {
        "blocks_covered": list(BLOCKS_8),
        "n_active_factors": len(catalog),
        "op_mode": op_mode,
        "ec_loop_executed": False,
        "data_split_isolation": isolation,
        "true_stage1_rw_8block_clip_audit3_int_acc": acc_true_rw_aud,
        "variants_blind_audit3_int": results_variants,
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(out, REPORTS_DIR / "step4_v83_blind_decoder_and_flow_report.json")
    print(f"[V8.3 Step 4] COMPLETE in {time.time() - t0:.1f}s (test_dataset_loads={isolation['test_dataset_loads']})", flush=True)


if __name__ == "__main__":
    main()
