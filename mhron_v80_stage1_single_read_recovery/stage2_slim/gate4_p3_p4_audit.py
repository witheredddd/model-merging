"""Gate 4: Independent blind audit on audit3_int — P3 Real Cross-Layer Intervention + P4 Bounded Hyperbolic Region Exploration (NO geodesic scan)."""
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_slim import ARTIFACTS_DIR, REPORTS_DIR
from stage2_slim.models import CapabilitySpaceModel, euclidean_dist_sq_matrix, exp_map, lorentz_dist_sq_matrix, project_tangent
from stage2_slim.sparse_native_solver import (
    decode_group_set_slots,
    eval_compiled_delta_on_states,
    eval_rw_slots,
    get_ls2_vec,
    solve_sparse_native_mlp,
)
from stage2_v80.data_splits import BLOCKS, DEVICE, TASKS, WIDTH, atomic_json, load_experts, load_v71_probe
from stage2_v80.stage1_freeze import load_frozen_block_theta


def sample_unit_tangent_lorentz(z: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Sample unit tangent vector v in T_z H^d (kappa=-1): <z, v>_L = 0, <v, v>_L = 1."""
    # z has shape [..., d+1]
    u = torch.randn(z.shape, generator=generator, device="cpu", dtype=torch.float32).to(z.device)
    u[..., 0] = 0.0  # pure spatial seed avoids collinearity with z
    v = project_tangent(z, u)
    norm_sq = (-v[..., :1].square() + v[..., 1:].square().sum(dim=-1, keepdim=True)).clamp_min(1e-12)
    return v / norm_sq.sqrt()


def sym_func_dev(c1: torch.Tensor, c2: torch.Tensor, eps0_rms: float) -> float:
    n_tok = float(len(c1))
    num = float((c1 - c2).square().sum(dtype=torch.float64))
    den = float(c1.square().sum(dtype=torch.float64) + c2.square().sum(dtype=torch.float64)) + (eps0_rms ** 2) * n_tok
    return math.sqrt(num / max(den, 1e-12))


@torch.no_grad()
def run_p3_cross_layer_audit(
    wrapper,
    experts: dict,
    probe: dict,
    probes: dict,
    groups: List[dict],
    z_lor: torch.Tensor,
    z_euc: torch.Tensor,
    eps0_rms: float,
) -> dict:
    """Real CLIP residual-stream do(C_U = 0) causal intervention on audit3_int (B5->B6, B6->B7, B5->B7)."""
    print("\n[Gate 4 · P3] Running real CLIP cross-layer causal intervention on audit3_int...", flush=True)
    aud_meta = probes["splits"]["audit3_int"]
    hb4_aud_all = probe["hb4"][:, aud_meta["global_indices"]]

    # Load raw Stage-I physical params per (t_idx, block)
    raw_thetas, raw_biases = {}, {}
    for b in BLOCKS:
        th_b, ob_b, _, _ = load_frozen_block_theta(b, device=DEVICE)
        for t in range(3):
            raw_thetas[(t, b)] = th_b[t * WIDTH : (t + 1) * WIDTH]
            raw_biases[(t, b)] = ob_b[t]

    v = wrapper.visual
    blocks_idx = wrapper.block_indices
    flow_pairs = ((5, 6), (6, 7), (5, 7))
    rng = torch.Generator(device="cpu").manual_seed(4040)

    def pick_stratified_groups(t_idx: int, blk: int, n_pick: int = 24) -> List[dict]:
        nonbias = sorted(
            [g for g in groups if not g["is_bias"] and g["task_idx"] == t_idx and g["block"] == blk and g["energy_A_frob"] > 1e-5],
            key=lambda x: x["energy_A_frob"],
            reverse=True,
        )
        if len(nonbias) <= n_pick:
            return nonbias
        # 8 top + 8 mid + 8 low-active stratified
        idx_bins = np.linspace(0, len(nonbias) - 1, n_pick, dtype=int)
        return [nonbias[i] for i in idx_bins]

    def sample_matched_random_group(orig_g: dict, active_pool: torch.Tensor, prim_e: torch.Tensor) -> torch.Tensor:
        k = max(1, orig_g["size"])
        # Match energy quantile tertile of constituent primitives
        g_locs = orig_g["local_ids"]
        mean_e = float(prim_e[g_locs].mean())
        pool_e = prim_e[active_pool]
        med = float(pool_e.median())
        cands = active_pool[pool_e >= med] if mean_e >= med else active_pool[pool_e <= med]
        if len(cands) < k:
            cands = active_pool
        perm = torch.randperm(len(cands), generator=rng)[:k]
        return cands[perm].to(DEVICE)

    pair_reports = {}
    all_real_top_imp, all_rand_top_imp = [], []
    all_lor_d, all_euc_d, all_imp_vals = [], [], []
    all_align_vals = []

    for src, dst in flow_pairs:
        src_l = src - 5
        dst_l = dst - 5
        p_key = f"B{src}->B{dst}"
        pair_reports[p_key] = {}

        real_imp_list, rand_imp_list = [], []
        lor_dists_p, euc_dists_p, imp_p = [], [], []
        pos_align_cnt, neg_align_cnt, neu_align_cnt = 0, 0, 0

        for t_idx, task in enumerate(TASKS):
            task_mask = aud_meta["task_ids"] == t_idx
            hb4_t = hb4_aud_all[:, task_mask].float().to(DEVICE)  # [197, 64, 768]
            n_img = hb4_t.shape[1]

            # Propagate up to src block ln_2 under true expert
            with torch.amp.autocast(device_type="cuda", enabled=False):
                x_pre_src = hb4_t
                for l in range(src_l):
                    blk = v.transformer.resblocks[blocks_idx[l]]
                    mlp = blk.mlp
                    x_m = x_pre_src + blk.ls_1(blk.attention(blk.ln_1(x_pre_src)))
                    h_l = blk.ln_2(x_m)
                    ut = F.linear(h_l, mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float(), mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float())
                    yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float(), mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float())
                    x_pre_src = x_m + blk.ls_2(yt).float()

                blk_s = v.transformer.resblocks[blocks_idx[src_l]]
                mlp_s = blk_s.mlp
                x_mid_s = x_pre_src + blk_s.ls_1(blk_s.attention(blk_s.ln_1(x_pre_src)))
                h_src = blk_s.ln_2(x_mid_s)  # [197, 64, 768]
                ut_s = F.linear(h_src, mlp_s.c_fc.weight.float() + experts["dW1"][t_idx, src_l].float(), mlp_s.c_fc.bias.float() + experts["db1"][t_idx, src_l].float())
                yt_s = F.linear(mlp_s.gelu(ut_s), mlp_s.c_proj.weight.float() + experts["dW2"][t_idx, src_l].float(), mlp_s.c_proj.bias.float() + experts["db2"][t_idx, src_l].float())
                x_after_src_ref = x_mid_s + blk_s.ls_2(yt_s).float()

                def prop_to_dst_ln2(x_in: torch.Tensor) -> torch.Tensor:
                    res = x_in
                    for l in range(src_l + 1, dst_l):
                        blk = v.transformer.resblocks[blocks_idx[l]]
                        mlp = blk.mlp
                        xm = res + blk.ls_1(blk.attention(blk.ln_1(res)))
                        hl = blk.ln_2(xm)
                        ut = F.linear(hl, mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float(), mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float())
                        yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float(), mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float())
                        res = xm + blk.ls_2(yt).float()
                    blk_d = v.transformer.resblocks[blocks_idx[dst_l]]
                    return blk_d.ln_2(res + blk_d.ls_1(blk_d.attention(blk_d.ln_1(res))))

                h_dst_ref = prop_to_dst_ln2(x_after_src_ref).reshape(-1, 768)  # [N_tok, 768]

            th_src = raw_thetas[(t_idx, src)]
            th_dst = raw_thetas[(t_idx, dst)]
            h_src_flat = h_src.reshape(-1, 768)
            pre_src = F.linear(h_src_flat, th_src[:, :768], th_src[:, 768])
            a_src = pre_src * (pre_src > th_src[:, 769])
            w_src = th_src[:, 770:]
            prim_e = a_src.norm(dim=0) * w_src.norm(dim=1)
            active_pool = torch.where(prim_e > 1e-7)[0].cpu()

            pre_dst_ref = F.linear(h_dst_ref, th_dst[:, :768], th_dst[:, 768])
            a_dst_ref = pre_dst_ref * (pre_dst_ref > th_dst[:, 769])  # [N_tok, 8192]
            w_dst = th_dst[:, 770:]

            dst_groups = [g for g in groups if not g["is_bias"] and g["task_idx"] == t_idx and g["block"] == dst]
            dst_gids = torch.tensor([g["gid"] for g in dst_groups], device=DEVICE, dtype=torch.long)
            # Precompute baseline downstream group energy denom: ||C_V(h_dst_ref)||_F^2 + eps0^2 * N_tok
            n_tok_aud = float(len(h_dst_ref))
            dst_denoms = []
            for g in dst_groups:
                loc = g["local_ids"].to(DEVICE)
                cg = a_dst_ref[:, loc] @ w_dst[loc]
                dst_denoms.append(float(cg.square().sum()) + (eps0_rms ** 2) * n_tok_aud)
            dst_denom_t = torch.tensor(dst_denoms, device=DEVICE, dtype=torch.float32)

            src_picks = pick_stratified_groups(t_idx, src, n_pick=24)
            eps_tot = (eps0_rms ** 2) * n_tok_aud

            for u_g in src_picks:
                u_loc = u_g["local_ids"].to(DEVICE)
                r_loc = sample_matched_random_group(u_g, active_pool, prim_e.cpu())

                for is_rand, loc_set in ((False, u_loc), (True, r_loc)):
                    delta_x = (a_src[:, loc_set] @ w_src[loc_set]).reshape_as(h_src)
                    h_dst_ab = prop_to_dst_ln2(x_after_src_ref - delta_x).reshape(-1, 768)
                    transport_ref = h_dst_ref - h_dst_ab  # Exact frozen-network intermediate transport Delta_h_dst

                    pre_ab = F.linear(h_dst_ab, th_dst[:, :768], th_dst[:, 768])
                    da_dst = a_dst_ref - pre_ab * (pre_ab > th_dst[:, 769])  # [N_tok, 8192]

                    # Compute I(U -> V_m) & signed S_align(U -> V_m) across all dst_groups in task
                    imp_vec = torch.empty(len(dst_groups), device=DEVICE)
                    align_vec = torch.empty(len(dst_groups), device=DEVICE)
                    tr_norm_sq = float(transport_ref.square().sum())
                    for j_g, vg in enumerate(dst_groups):
                        v_loc = vg["local_ids"].to(DEVICE)
                        dy = da_dst[:, v_loc] @ w_dst[v_loc]
                        dy_sq = float(dy.square().sum())
                        imp_vec[j_g] = dy_sq / float(dst_denom_t[j_g])
                        dot_tr = float((dy * transport_ref).sum())
                        align_vec[j_g] = dot_tr / (math.sqrt(max(dy_sq * tr_norm_sq, 0.0)) + eps_tot)

                    if is_rand:
                        rand_imp_list.append(float(imp_vec.max()))
                        all_rand_top_imp.append(float(imp_vec.max()))
                    else:
                        real_imp_list.append(float(imp_vec.max()))
                        all_real_top_imp.append(float(imp_vec.max()))

                        # Top-responsive downstream partners for alignment summary
                        top_mask = imp_vec > 0.05
                        if top_mask.any():
                            for av in align_vec[top_mask].tolist():
                                all_align_vals.append(av)
                                if av > 0.05:
                                    pos_align_cnt += 1
                                elif av < -0.05:
                                    neg_align_cnt += 1
                                else:
                                    neu_align_cnt += 1

                        # Distance vs causal coupling correspondence (Lorentz vs Euclidean)
                        u_gid = torch.tensor([u_g["gid"]], device=DEVICE, dtype=torch.long)
                        dl = lorentz_dist_sq_matrix(z_lor[u_gid], z_lor[dst_gids]).clamp_min(0.0).sqrt().squeeze(0)
                        de = euclidean_dist_sq_matrix(z_euc[u_gid], z_euc[dst_gids]).clamp_min(0.0).sqrt().squeeze(0)
                        lor_dists_p.extend(dl.cpu().tolist())
                        euc_dists_p.extend(de.cpu().tolist())
                        imp_p.extend(imp_vec.cpu().tolist())

        all_lor_d.extend(lor_dists_p)
        all_euc_d.extend(euc_dists_p)
        all_imp_vals.extend(imp_p)

        imp_arr = np.array(imp_p)
        lor_arr = np.array(lor_dists_p)
        euc_arr = np.array(euc_dists_p)
        rho_lor, _ = stats.spearmanr(-lor_arr, imp_arr)
        rho_euc, _ = stats.spearmanr(-euc_arr, imp_arr)

        # Top 10% causal pairs vs bottom 50% negligible pairs AUROC
        q90 = np.quantile(imp_arr, 0.90)
        q50 = np.quantile(imp_arr, 0.50)
        sel = (imp_arr >= q90) | (imp_arr <= q50)
        y_bin = (imp_arr[sel] >= q90).astype(int)
        auroc_lor = float(roc_auc_score(y_bin, -lor_arr[sel])) if len(np.unique(y_bin)) == 2 else 0.5
        auroc_euc = float(roc_auc_score(y_bin, -euc_arr[sel])) if len(np.unique(y_bin)) == 2 else 0.5

        pair_reports[p_key] = {
            "n_upstream_groups_tested": len(real_imp_list),
            "real_max_causal_mean": round(float(np.mean(real_imp_list)), 4),
            "rand_max_causal_mean": round(float(np.mean(rand_imp_list)), 4),
            "real_vs_rand_ratio": round(float(np.mean(real_imp_list) / max(np.mean(rand_imp_list), 1e-8)), 3),
            "alignment_counts_I_gt_0.05": {"pos_cont": pos_align_cnt, "neg_supp": neg_align_cnt, "neutral": neu_align_cnt},
            "spearman_neg_dist_vs_I": {"lorentz_64d": round(float(rho_lor), 4), "euclidean_64d": round(float(rho_euc), 4)},
            "top10pct_vs_bot50pct_causal_auroc": {"lorentz_64d": round(auroc_lor, 4), "euclidean_64d": round(auroc_euc, 4)},
        }
        print(
            f"  [P3 {p_key}] real_I={pair_reports[p_key]['real_max_causal_mean']:.3f} vs rand={pair_reports[p_key]['rand_max_causal_mean']:.3f} "
            f"| AUROC(Lor={auroc_lor:.3f}, Euc={auroc_euc:.3f}) align(+:{pos_align_cnt}, -:{neg_align_cnt})",
            flush=True,
        )

    # Bootstrap 95% CI on excess max causal response (real - rand matched control)
    diffs = np.array(all_real_top_imp) - np.array(all_rand_top_imp)
    bs_rng = np.random.default_rng(2026)
    bs_means = [float(np.mean(diffs[bs_rng.integers(0, len(diffs), size=len(diffs))])) for _ in range(1000)]
    w_stat, w_p = stats.wilcoxon(diffs, alternative="greater")

    imp_all_arr = np.array(all_imp_vals)
    q90_all = np.quantile(imp_all_arr, 0.90)
    q50_all = np.quantile(imp_all_arr, 0.50)
    sel_all = (imp_all_arr >= q90_all) | (imp_all_arr <= q50_all)
    y_all = (imp_all_arr[sel_all] >= q90_all).astype(int)

    return {
        "pairs": pair_reports,
        "overall": {
            "n_interventions": len(diffs),
            "real_mean_max_I": round(float(np.mean(all_real_top_imp)), 4),
            "rand_mean_max_I": round(float(np.mean(all_rand_top_imp)), 4),
            "excess_mean": round(float(np.mean(diffs)), 4),
            "excess_bootstrap_95ci": [round(float(np.percentile(bs_means, 2.5)), 4), round(float(np.percentile(bs_means, 97.5)), 4)],
            "wilcoxon_pval": float(w_p),
            "overall_causal_auroc_lorentz": round(float(roc_auc_score(y_all, -np.array(all_lor_d)[sel_all])), 4),
            "overall_causal_auroc_euclidean": round(float(roc_auc_score(y_all, -np.array(all_euc_d)[sel_all])), 4),
            "alignment_distribution": {
                "mean": round(float(np.mean(all_align_vals)), 4) if all_align_vals else 0.0,
                "p10": round(float(np.percentile(all_align_vals, 10)), 4) if all_align_vals else 0.0,
                "p90": round(float(np.percentile(all_align_vals, 90)), 4) if all_align_vals else 0.0,
            },
        },
    }


def run_p4_bounded_region_audit(
    model_lor: CapabilitySpaceModel,
    model_euc: CapabilitySpaceModel,
    groups: List[dict],
    probes: dict,
    space_ckpt: dict,
    locked_cfg: dict,
    wrapper,
    experts: dict,
) -> dict:
    """Bounded Hyperbolic Capability Region Exploration + Sparse Compilation Response Consistency (NO geodesic scan)."""
    print("\n[Gate 4 · P4] Calibrating bounded region radius rho_G on audit3_sel & running multi-directional audit on audit3_int...", flush=True)
    eps0_rms = float(space_ckpt["eps0_rms"])
    s_A = space_ckpt["s_hat_A"].to(DEVICE)
    e_A = space_ckpt["log_e_A"].to(DEVICE)
    s_B = space_ckpt["s_hat_B"].to(DEVICE)
    e_B = space_ckpt["log_e_B"].to(DEVICE)

    with torch.no_grad():
        zA_lor, spA_lor, _ = model_lor.encode_latent(s_A, e_A)
        zB_lor, _, _ = model_lor.encode_latent(s_B, e_B)
        drift_lor = model_lor.dist_sq(zA_lor, zB_lor).clamp_min(0.0).sqrt()
        dmat_lor = model_lor.dist_sq_matrix(zA_lor, zA_lor).clamp_min(0.0).sqrt()
        dmat_lor.fill_diagonal_(1e9)
        nn_lor = dmat_lor.min(dim=1).values

        zA_euc, spA_euc, _ = model_euc.encode_latent(s_A, e_A)
        zB_euc, _, _ = model_euc.encode_latent(s_B, e_B)
        drift_euc = model_euc.dist_sq(zA_euc, zB_euc).clamp_min(0.0).sqrt()
        dmat_euc = model_euc.dist_sq_matrix(zA_euc, zA_euc).clamp_min(0.0).sqrt()
        dmat_euc.fill_diagonal_(1e9)
        nn_euc = dmat_euc.min(dim=1).values

    # Calibrate bounds strictly on audit3_sel!
    raw_rho = torch.minimum(drift_lor, 0.40 * nn_lor)
    rho_min = float(torch.quantile(raw_rho, 0.10).clamp_min(0.01))
    rho_max = float(torch.quantile(raw_rho, 0.90).clamp_max(0.50))
    rho_lor = raw_rho.clamp(rho_min, rho_max)

    # Verify median functional deviation on audit3_sel <= 0.20, scale uniformly down if exceeded
    tok_sub = probes["tok_sub_indices"]
    rng = torch.Generator(device="cpu").manual_seed(4041)

    with torch.no_grad():
        sel_gids = []
        for b in BLOCKS:
            for t_idx in range(3):
                cands = sorted([g for g in groups if not g["is_bias"] and g["block"] == b and g["task_idx"] == t_idx], key=lambda x: x["energy_A_frob"], reverse=True)
                picks = [cands[i]["gid"] for i in np.linspace(0, max(len(cands) - 1, 0), 10, dtype=int)]
                sel_gids.extend(picks)
        sel_gids_t = torch.tensor(sel_gids, device=DEVICE, dtype=torch.long)

        # Check calibration on audit3_sel
        sel_devs = []
        for scale_try in (1.0, 0.5, 0.25):
            sel_devs = []
            for gid in sel_gids:
                g = groups[gid]
                q_sel = probes["splits"]["audit3_sel"]["h"][g["block"]][:, tok_sub, :].reshape(-1, 768).to(DEVICE)[:2048]
                z0 = zA_lor[gid : gid + 1]
                sp0 = spA_lor[gid : gid + 1]
                v_t = sample_unit_tangent_lorentz(z0, rng)
                z1 = exp_map(z0, (float(rho_lor[gid]) * scale_try) * v_t)
                c0 = model_lor.eval_decoded(model_lor.decode_slots(z0, sp0), q_sel)[0]
                c1 = model_lor.eval_decoded(model_lor.decode_slots(z1, sp0), q_sel)[0]
                sel_devs.append(sym_func_dev(c0, c1, eps0_rms))
            if float(np.median(sel_devs)) <= 0.20 or scale_try == 0.25:
                rho_scale = scale_try
                break
        rho_lor = rho_lor * rho_scale
        rho_bounds_frozen = {"rho_min": round(rho_min * rho_scale, 5), "rho_max": round(rho_max * rho_scale, 5), "scale": rho_scale, "audit3_sel_median_dev": round(float(np.median(sel_devs)), 4)}

        # Also freeze Euclidean local radius at matched drift/nn cap for control
        raw_rho_e = torch.minimum(drift_euc, 0.40 * nn_euc)
        rho_euc = raw_rho_e.clamp(float(torch.quantile(raw_rho_e, 0.10).clamp_min(0.01)), float(torch.quantile(raw_rho_e, 0.90))) * rho_scale

    print(f"  [P4] Frozen Lorentz rho bounds: {rho_bounds_frozen}", flush=True)

    # 1) Geometric & Functional Stability on untouched audit3_int (90 stratified groups x 8 directions x 2 radii {0.5 rho_G, 1.0 rho_G})
    def audit_region_geometry_and_func(model, zA, spA, rho_vec, is_lorentz: bool) -> dict:
        geom_manifold_errs, geom_radius_errs, voronoi_hits = [], [], []
        func_cossims, func_sym_devs, sf_vals = {0.5: [], 1.0: []}, {0.5: [], 1.0: []}, {0.5: [], 1.0: []}
        dead_cnt, cliff_cnt, tot_samples = 0, 0, 0

        with torch.no_grad():
            for gid in sel_gids:
                g = groups[gid]
                q_aud = probes["splits"]["audit3_int"]["h"][g["block"]].reshape(-1, 768).to(DEVICE)
                z0 = zA[gid : gid + 1]
                sp0 = spA[gid : gid + 1]
                c0 = model.eval_decoded(model.decode_slots(z0, sp0), q_aud)[0]
                c0_norm = float(c0.norm()) + eps0_rms * math.sqrt(float(len(q_aud)))

                for mult in (0.5, 1.0):
                    r_step = float(rho_vec[gid]) * mult
                    for _k in range(8):
                        if is_lorentz:
                            v_t = sample_unit_tangent_lorentz(z0, rng)
                            z1 = exp_map(z0, r_step * v_t)
                            m_err = abs(float((-z1[0, 0] ** 2 + z1[0, 1:].square().sum())) + 1.0)
                            geom_manifold_errs.append(m_err)
                        else:
                            v_t = torch.randn(z0.shape, generator=rng).to(z0.device)
                            v_t = v_t / v_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                            z1 = z0 + r_step * v_t

                        d_step = float(model.dist_sq(z0, z1).clamp_min(0.0).sqrt())
                        geom_radius_errs.append(abs(d_step - r_step))
                        nn_idx = int(model.dist_sq_matrix(z1, zA).argmin())
                        voronoi_hits.append(1.0 if nn_idx == gid else 0.0)

                        c1 = model.eval_decoded(model.decode_slots(z1, sp0), q_aud)[0]
                        dev = sym_func_dev(c0, c1, eps0_rms)
                        cos = float((c0 * c1).sum() / (c0.norm() * c1.norm() + (eps0_rms ** 2) * len(q_aud)))
                        sf = float((c1 - c0).norm()) / (max(r_step, 1e-8) * c0_norm)

                        func_cossims[mult].append(cos)
                        func_sym_devs[mult].append(dev)
                        sf_vals[mult].append(sf)
                        tot_samples += 1
                        if sf < 1e-2:
                            dead_cnt += 1
                        if dev > 0.50:
                            cliff_cnt += 1

        return {
            "n_groups_sampled": len(sel_gids),
            "n_tangent_samples_per_radius": len(sel_gids) * 8,
            "max_manifold_err": float(np.max(geom_manifold_errs)) if geom_manifold_errs else 0.0,
            "max_radius_err": float(np.max(geom_radius_errs)),
            "voronoi_identity_retention_rate": round(float(np.mean(voronoi_hits)), 4),
            "r_0.5_rho": {
                "cossim_mean": round(float(np.mean(func_cossims[0.5])), 4),
                "sym_dev_median": round(float(np.median(func_sym_devs[0.5])), 4),
                "sf_median": round(float(np.median(sf_vals[0.5])), 4),
                "sf_p90": round(float(np.percentile(sf_vals[0.5], 90)), 4),
            },
            "r_1.0_rho": {
                "cossim_mean": round(float(np.mean(func_cossims[1.0])), 4),
                "sym_dev_median": round(float(np.median(func_sym_devs[1.0])), 4),
                "sf_median": round(float(np.median(sf_vals[1.0])), 4),
                "sf_p90": round(float(np.percentile(sf_vals[1.0], 90)), 4),
            },
            "dead_zone_rate_sf_lt_0.01": round(dead_cnt / max(tot_samples, 1), 4),
            "cliff_rate_dev_gt_0.50": round(cliff_cnt / max(tot_samples, 1), 4),
        }

    reg_lor_rep = audit_region_geometry_and_func(model_lor, zA_lor, spA_lor, rho_lor, is_lorentz=True)
    reg_euc_rep = audit_region_geometry_and_func(model_euc, zA_euc, spA_euc, rho_euc, is_lorentz=False)
    print(f"  [P4 Region] Lorentz Voronoi={reg_lor_rep['voronoi_identity_retention_rate']}, 1.0rho cos={reg_lor_rep['r_1.0_rho']['cossim_mean']}, dev={reg_lor_rep['r_1.0_rho']['sym_dev_median']}", flush=True)

    # 2) Local Parameter Realizability & Sparse Compilation Response Consistency on audit3_int
    # Calibrate tau_delta = 0.02 * E_blk on audit3_sel strictly!
    v = wrapper.visual
    blocks_idx = wrapper.block_indices
    tok_84 = torch.tensor([0] + list(range(1, 197, 2))[:83], dtype=torch.long)
    h_opt_by_b = {
        b: torch.cat(
            (probes["splits"]["train_fp_a"]["h"][b][:, tok_84, :], probes["splits"]["train_fp_b"]["h"][b][:, tok_84, :]),
            dim=0,
        ).reshape(-1, 768)
        for b in BLOCKS
    }
    e_blk_sel = {}
    for l_idx, b in enumerate(BLOCKS):
        h_s = probes["splits"]["audit3_sel"]["h"][b][:, tok_sub, :].reshape(-1, 768).to(DEVICE)
        # Task-averaged expert block norm on audit3_sel
        en_list = []
        for t_idx in range(3):
            df_t = sup.compute_target_diff_fp32(wrapper, h_s, experts, t_idx, l_idx)
            en_list.append(float(df_t.square().sum(dim=1).mean().sqrt()))
        e_blk_sel[b] = float(np.mean(en_list))

    # Block-level regional perturbations (one per module = 9 modules: top-16 groups perturbed together inside R_G, plus 18 single-group regional perturbations)
    # Using frozen locked_cfg on train_fp_a U train_fp_b probes, evaluated blindly on audit3_int!
    blk_resp_rows = []
    single_realize_rows = []

    for l_idx, b in enumerate(BLOCKS):
        blk = v.transformer.resblocks[blocks_idx[l_idx]]
        h_aud = probes["splits"]["audit3_int"]["h"][b].reshape(-1, 768).to(DEVICE)
        h_opt = h_opt_by_b[b]
        tau_delta = 0.02 * e_blk_sel[b]
        eps_delta_rms = 0.01 * e_blk_sel[b]

        for t_idx, task in enumerate(TASKS):
            nonbias = sorted([g for g in groups if not g["is_bias"] and g["block"] == b and g["task_idx"] == t_idx], key=lambda x: x["energy_A_frob"], reverse=True)
            top16_gids = [g["gid"] for g in nonbias[:16]]
            bias_gids = [g["gid"] for g in groups if g["is_bias"] and g["block"] == b and g["task_idx"] == t_idx]
            base_gids = bias_gids + top16_gids

            # Clone zA_lor / spA_lor and perturb top16_gids within R_G (s_G strictly unchanged!)
            z_pert = zA_lor.clone()
            with torch.no_grad():
                for gid in top16_gids:
                    v_t = sample_unit_tangent_lorentz(zA_lor[gid : gid + 1], rng)
                    z_pert[gid : gid + 1] = exp_map(zA_lor[gid : gid + 1], float(rho_lor[gid]) * v_t)

                slots_0 = decode_group_set_slots(model_lor, zA_lor, spA_lor, base_gids)
                slots_1 = decode_group_set_slots(model_lor, z_pert, spA_lor, base_gids)
                c0_aud = eval_rw_slots(h_aud, slots_0)
                c1_aud = eval_rw_slots(h_aud, slots_1)
                d_func_shift = c1_aud - c0_aud

            sol_0 = solve_sparse_native_mlp(blk, h_opt, slots_0, eps0_rms, **locked_cfg, seed=5000 + 10 * b + t_idx)
            sol_1 = solve_sparse_native_mlp(blk, h_opt, slots_1, eps0_rms, **locked_cfg, seed=5000 + 10 * b + t_idx)

            ev_p = eval_compiled_delta_on_states(blk, h_aud, sol_1, slots_1, eps0_rms)
            with torch.no_grad():
                mlp = blk.mlp
                ls2 = get_ls2_vec(blk, DEVICE)
                w1_0, b1_0 = mlp.c_fc.weight.float().to(DEVICE), mlp.c_fc.bias.float().to(DEVICE)
                w2_0, b2_0 = mlp.c_proj.weight.float().to(DEVICE), mlp.c_proj.bias.float().to(DEVICE)
                df_0 = ls2 * F.linear(mlp.gelu(F.linear(h_aud, w1_0 + sol_0["dW1"].to(DEVICE), b1_0 + sol_0["db1"].to(DEVICE))), w2_0 + sol_0["dW2"].to(DEVICE), b2_0 + sol_0["db2"].to(DEVICE))
                df_1 = ls2 * F.linear(mlp.gelu(F.linear(h_aud, w1_0 + sol_1["dW1"].to(DEVICE), b1_0 + sol_1["db1"].to(DEVICE))), w2_0 + sol_1["dW2"].to(DEVICE), b2_0 + sol_1["db2"].to(DEVICE))
                d_nat_shift = df_1 - df_0

                # Token filter: keep tokens where functional shift norm >= tau_delta
                shift_norms = d_func_shift.norm(dim=1)
                keep_tok = shift_norms >= tau_delta
                excl_frac = float((~keep_tok).float().mean())
                use_mask = keep_tok if int(keep_tok.sum()) >= 64 else torch.ones_like(keep_tok)
                df_f = d_func_shift[use_mask]
                dn_f = d_nat_shift[use_mask]
                eps_tot = (eps_delta_rms ** 2) * float(len(df_f))
                e_resp = float((dn_f - df_f).square().sum(dtype=torch.float64) / (df_f.square().sum(dtype=torch.float64) + eps_tot))
                cos_resp = float((dn_f * df_f).sum(dtype=torch.float64) / (math.sqrt(max(float(dn_f.square().sum()) * float(df_f.square().sum()), 0.0)) + eps_tot))
                r_amp = float(math.sqrt(max(float(dn_f.square().sum()), 0.0)) / (math.sqrt(max(float(df_f.square().sum()), 0.0)) + math.sqrt(eps_tot)))

            blk_resp_rows.append({
                "module": f"B{b}_{task}",
                "e_native_perturbed": round(ev_p["e_native"], 5),
                "k_active": sol_1["k_active"],
                "low_energy_excluded_frac": round(excl_frac, 4),
                "e_response": round(e_resp, 5),
                "response_cossim": round(cos_resp, 4),
                "r_amp": round(r_amp, 4),
            })
            print(
                f"  [P4 Compile B{b} {task}] E_nat={ev_p['e_native']:.4f} k_act={sol_1['k_active']} "
                f"excl={100*excl_frac:.1f}% E_resp={e_resp:.4f} cos={cos_resp:.4f} R_amp={r_amp:.3f}",
                flush=True,
            )

            # 2 single-group regional realizations per module
            for j_s in (0, 2):
                sgid = nonbias[j_s]["gid"]
                with torch.no_grad():
                    v_s = sample_unit_tangent_lorentz(zA_lor[sgid : sgid + 1], rng)
                    z_s_p = exp_map(zA_lor[sgid : sgid + 1], float(rho_lor[sgid]) * v_s)
                    sl_s = model_lor.decode_slots(z_s_p, spA_lor[sgid : sgid + 1])
                    sl_s_flat = tuple(x.reshape(-1, 768) if x.ndim == 3 else x.reshape(-1) for x in sl_s)
                sol_s = solve_sparse_native_mlp(blk, h_opt, sl_s_flat, eps0_rms, **locked_cfg, seed=6000 + sgid)
                ev_s = eval_compiled_delta_on_states(blk, h_aud, sol_s, sl_s_flat, eps0_rms)
                single_realize_rows.append({
                    "module": f"B{b}_{task}",
                    "gid": sgid,
                    "e_native_perturbed": round(ev_s["e_native"], 5),
                    "cossim": round(ev_s["cossim"], 4),
                    "k_active": sol_s["k_active"],
                })

    return {
        "frozen_rho_bounds": rho_bounds_frozen,
        "no_geodesic_scan_note": "Independent long-distance geodesic scan intentionally omitted per architecture spec; bounded tangent exploration inside R_G only.",
        "lorentz_region_stability": reg_lor_rep,
        "euclidean_region_stability_control": reg_euc_rep,
        "local_single_group_realizability": {
            "n_tested": len(single_realize_rows),
            "mean_e_native": round(float(np.mean([r["e_native_perturbed"] for r in single_realize_rows])), 5),
            "mean_cossim": round(float(np.mean([r["cossim"] for r in single_realize_rows])), 4),
            "mean_k_active": round(float(np.mean([r["k_active"] for r in single_realize_rows])), 1),
            "rows": single_realize_rows,
        },
        "sparse_compilation_response_consistency": {
            "n_modules": len(blk_resp_rows),
            "mean_e_native_perturbed": round(float(np.mean([r["e_native_perturbed"] for r in blk_resp_rows])), 5),
            "mean_e_response": round(float(np.mean([r["e_response"] for r in blk_resp_rows])), 5),
            "mean_response_cossim": round(float(np.mean([r["response_cossim"] for r in blk_resp_rows])), 4),
            "mean_r_amp": round(float(np.mean([r["r_amp"] for r in blk_resp_rows])), 4),
            "mean_low_energy_excluded_frac": round(float(np.mean([r["low_energy_excluded_frac"] for r in blk_resp_rows])), 4),
            "modules": blk_resp_rows,
        },
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)

    groups_lib = torch.load(ARTIFACTS_DIR / "groups_library.pt", map_location="cpu", weights_only=False)
    probes = torch.load(ARTIFACTS_DIR / "probes_base_B567.pt", map_location="cpu", weights_only=False)
    space_ckpt = torch.load(ARTIFACTS_DIR / "space_models.pt", map_location="cpu", weights_only=False)
    gate2_ckpt = torch.load(ARTIFACTS_DIR / "gate2_compiled_experts.pt", map_location="cpu", weights_only=False)
    groups = groups_lib["groups"]
    locked_cfg = gate2_ckpt["locked_solver_config"]
    eps0_rms = float(space_ckpt["eps0_rms"])

    model_lor = CapabilitySpaceModel(geometry="lorentz").to(DEVICE)
    model_lor.load_state_dict(space_ckpt["lorentz"]["state_dict"])
    model_lor.eval().requires_grad_(False)

    model_euc = CapabilitySpaceModel(geometry="euclidean").to(DEVICE)
    model_euc.load_state_dict(space_ckpt["euclidean"]["state_dict"])
    model_euc.eval().requires_grad_(False)

    with torch.no_grad():
        z_lor, _, _ = model_lor.encode_latent(space_ckpt["s_hat_A"].to(DEVICE), space_ckpt["log_e_A"].to(DEVICE))
        z_euc, _, _ = model_euc.encode_latent(space_ckpt["s_hat_A"].to(DEVICE), space_ckpt["log_e_A"].to(DEVICE))

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    p3_rep = run_p3_cross_layer_audit(wrapper, experts, probe, probes, groups, z_lor, z_euc, eps0_rms)
    p4_rep = run_p4_bounded_region_audit(model_lor, model_euc, groups, probes, space_ckpt, locked_cfg, wrapper, experts)

    report = {
        "audit_split": "audit3_int",
        "calibration_split": "audit3_sel",
        "p3_cross_layer_causal_audit": p3_rep,
        "p4_bounded_region_audit": p4_rep,
    }
    atomic_json(report, REPORTS_DIR / "gate4_p3_p4_audit_report.json")
    print("[Gate 4] COMPLETE. Report:", REPORTS_DIR / "gate4_p3_p4_audit_report.json", flush=True)


if __name__ == "__main__":
    main()
