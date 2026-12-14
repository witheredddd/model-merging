"""MHRON V8.4 Step 2 (Track A): Dense Blind Audit on `audit3_int` (A1-A4).

Evaluates `lorentz_64d_region`, `lorentz_64d_point_only`, and `euclidean_64d_region`
(all on frozen `phase2_frozen` G2 encoder) on unseen `audit3_int` (`seed=9999`, `test_dataset_loads == 0`):
  - A1: Center anchors + unseen `z_aud` physical RW FVU & 8-block CLIP RW accuracy + subspace capture
  - A2: Dense interior (16 ellipsoid 4-shell draws + 16 geodesic hull draws = 32 draws/region = 43,136 pts)
  - A3: Dense boundary (all 2*r_sub principal-axis vertices + 16 random ellipsoid boundary draws +
        in-subspace adversarial NN boundary + off-subspace 64D geodesic NN diagnostic) + L0 & equivariance
  - A4: Multi-region Post-Decoder RW compose on all 768 blind `synth_holdout` mixtures & 3-task CLIP fusion.
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.p4_region_jacobian_native_audit import gram_fvu
from stage2_pre_ec.provenance_v82 import (
    compute_transitive_stage_provenance,
    verify_four_way_split_isolation,
)
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    load_experts,
    load_v71_probe,
)
from stage2_v83 import ARTIFACTS_DIR as V83_ARTIFACTS_DIR, B512_CACHE_DIR, BLOCKS_8, V83_CACHE_DIR
from stage2_v83.step1_v83_microbasis_and_dataset import collapse_alpha_to_unique_rw_slots
from stage2_v83.step2_v83_direct_upper_bound import evaluate_physical_rw_fvu
from stage2_v83.step3_v83_g2_flow_and_decoder import V83FactorEncoder
from stage2_v83.step4_v83_blind_audit_and_73_families import evaluate_full_clip_rw_tasks
from stage2_v84 import V84_ARTIFACTS_DIR, V84_REPORTS_DIR
from stage2_v84.step1_v84_region_decoder_train import (
    EXPECTED_V83_H_UNIFIED,
    MAX_SUB_RANK,
    V84RegionDecoder,
    geodesic_interp,
    inverse_parallel_transport_to_origin,
    log_map_at,
    manifold_dist,
    map_origin_tangent_to_manifold,
    realize_alpha,
    sample_empirical_ellipsoid_shell,
    sample_geodesic_hull,
)


def _dist_summary(vals: np.ndarray) -> dict:
    return {
        "n": int(len(vals)),
        "mean": round(float(vals.mean()), 5),
        "median": round(float(np.median(vals)), 5),
        "p90": round(float(np.quantile(vals, 0.90)), 5),
        "p95": round(float(np.quantile(vals, 0.95)), 5),
        "p99": round(float(np.quantile(vals, 0.99)), 5),
        "max": round(float(vals.max()), 5),
        "pass_le_005": round(float((vals <= 0.05).mean()), 4),
    }


@torch.no_grad()
def eval_exact_batched_physical_rw_gram(
    pred_draws_by_b: Dict[int, torch.Tensor],  # [D, N_b, M_b]
    true_alpha_by_b: Dict[int, torch.Tensor],  # [N_b, M_b]
    micro: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    eps0_rms: float,
    valid_mask_by_b: Optional[Dict[int, torch.Tensor]] = None,  # [D, N_b] bool
    prune_eps: float = 1e-12,
) -> dict:
    """Algebraically exact 8,064-token Stage-I physical RW execution over arbitrarily many draws via G_A * G_W."""
    fvus, l0_preds, l0_trues = [], [], []
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        r_mat = bas["R_mat"].to(DEVICE)
        h_b = h_aud_by_b[b].to(DEVICE)
        eps_tot = (eps0_rms ** 2) * float(len(h_b))
        r_u = bas["prim_r"].to(DEVICE)
        b_u = bas["prim_b"].to(DEVICE)
        tau_u = bas["prim_tau"].to(DEVICE)
        w_u = bas["prim_w"].to(DEVICE)

        a_u = torch.empty((len(h_b), bas["p_l_unique"]), device=DEVICE, dtype=torch.float32)
        for p0 in range(0, len(h_b), 4096):
            p1 = min(len(h_b), p0 + 4096)
            pre_c = F.linear(h_b[p0:p1], r_u, b_u)
            a_u[p0:p1] = pre_c * (pre_c > tau_u)
        del r_u, b_u, tau_u

        tc_mat = true_alpha_by_b[b].to(DEVICE) @ r_mat.T  # [N_b, P]
        p_draws = pred_draws_by_b[b].to(DEVICE)           # [D, N_b, M_b]
        d_cnt, n_b, _ = p_draws.shape
        pc_draws = p_draws.reshape(d_cnt * n_b, -1) @ r_mat.T
        pc_draws = pc_draws.view(d_cnt, n_b, -1)
        vm = valid_mask_by_b[b].to(DEVICE) if valid_mask_by_b is not None else None

        for pos in range(n_b):
            ct = tc_mat[pos]
            kt = ct.abs() > prune_eps
            n_kt = int(kt.sum().item())
            pc_p = pc_draws[:, pos]  # [D, P]
            if vm is not None:
                v_idx = torch.where(vm[:, pos])[0]
                if len(v_idx) == 0:
                    continue
                pc_p = pc_p[v_idx]
            kp_d = pc_p.abs() > prune_eps  # [D_v, P]
            union_m = kt | kp_d.any(dim=0)
            u_idx = torch.where(union_m)[0]

            A_sub = a_u[:, u_idx]
            w_sub = w_u[u_idx]
            Q_u = (A_sub.T @ A_sub).double() * (w_sub @ w_sub.T).double()

            ct_u = ct[u_idx].double() * kt[u_idx].double()
            den = max(float(ct_u @ Q_u @ ct_u) + eps_tot, 1e-12)
            # Zero-masked err vectors per draw [D_v, |U|]
            cp_u = torch.where(kp_d[:, u_idx], pc_p[:, u_idx], torch.zeros_like(pc_p[:, u_idx])).double()
            E = cp_u - ct_u.unsqueeze(0)
            QE = E @ Q_u
            errs = (E * QE).sum(dim=-1).clamp_min(0.0).cpu().numpy() / den

            fvus.extend(errs.tolist())
            l0_preds.extend(kp_d.sum(dim=-1).cpu().tolist())
            l0_trues.extend([n_kt] * len(errs))

        del a_u, w_u
        torch.cuda.empty_cache()

    arr = np.array(fvus, dtype=np.float64)
    l0p = float(np.mean(l0_preds))
    l0t = float(np.mean(l0_trues))
    return {
        "n_executions": int(len(arr)),
        "rw_exec_fvu": _dist_summary(arr),
        "pred_unique_prim_l0_mean": round(l0p, 1),
        "true_unique_prim_l0_mean": round(l0t, 1),
        "l0_ratio": round(l0p / max(l0t, 1e-8), 4),
    }


@torch.no_grad()
def evaluate_data_layer_equivariance(dec: V84RegionDecoder, z_anc: torch.Tensor, micro: dict, catalog: List[dict]) -> float:
    max_err = 0.0
    for b in BLOCKS_8:
        fids = torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long)
        gv = torch.tensor([abs(float(catalog[f]["gamma"])) for f in micro["fids_by_block"][b]], device=DEVICE)
        r_mat = micro["basis_by_block"][b]["R_mat"].to(DEVICE)
        a_st = dec.forward_block(z_anc[fids], b)
        c_pos = realize_alpha(a_st, gv, s_rel=+1.0) @ r_mat.T
        c_neg = realize_alpha(a_st, gv, s_rel=-1.0) @ r_mat.T
        max_err = max(max_err, float((c_pos + c_neg).abs().max().item()))
    return max_err


@torch.no_grad()
def audit_one_variant_dense(
    vname: str,
    dec: V84RegionDecoder,
    f_enc: V83FactorEncoder,
    reg_t: dict,
    x_aud: torch.Tensor,
    s_aud: torch.Tensor,
    micro: dict,
    catalog: List[dict],
    grams_aud: Dict[int, torch.Tensor],
    h_aud_by_b: Dict[int, torch.Tensor],
    wrapper,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    eps0_rms: float,
    rng_seed: int = 9999,
) -> Tuple[dict, dict]:
    geom = dec.geometry
    dec.eval()
    f_enc.eval()
    z_aud = f_enc.encode(x_aud.to(DEVICE), s_aud.to(DEVICE))
    z_anc = reg_t["z_anchor"].to(DEVICE)
    u_vw = reg_t["u_views"].to(DEVICE)
    wb = reg_t["w_basis"].to(DEVICE)
    sa = reg_t["s_axes"].to(DEVICE)
    sm = reg_t["sub_mask"].to(DEVICE)
    s_rank = reg_t["sub_rank"].to(DEVICE)
    rmax = reg_t["r_max"].to(DEVICE)

    fids_by_b = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    g_by_b = {
        b: torch.tensor([abs(float(catalog[f]["gamma"])) for f in micro["fids_by_block"][b]], device=DEVICE, dtype=torch.float32)
        for b in BLOCKS_8
    }
    med_alpha_cpu = {b: micro["alpha_true_by_block"][b][reg_t["medoid_pos_by_b"][b]] for b in BLOCKS_8}
    a_med_by_b = {b: med_alpha_cpu[b].to(DEVICE) for b in BLOCKS_8}

    # --- A1: Anchor, Unseen z_aud, & Empirical Subspace Capture ---
    d_aud = manifold_dist(z_aud, z_anc, geom)
    frac_aud_in_rmax = float((d_aud <= rmax + 1e-6).float().mean().item())
    tan_aud = log_map_at(z_anc, z_aud, geom)
    u_aud = inverse_parallel_transport_to_origin(z_anc, tan_aud, geom)
    proj_aud = torch.einsum("ndr,nr->nd", wb, torch.einsum("ndr,nd->nr", wb, u_aud))
    aud_sub_frac = (proj_aud.norm(dim=-1) / u_aud.norm(dim=-1).clamp_min(1e-8)).cpu().numpy()

    pred_zaud_by_b, pred_zanc_by_b = {}, {}
    slots_zaud_clip, slots_zanc_clip = {}, {}
    for b in BLOCKS_8:
        f, gv = fids_by_b[b], g_by_b[b]
        bas = micro["basis_by_block"][b]
        p_au = realize_alpha(dec.forward_block(z_aud[f], b), gv)
        p_an = realize_alpha(dec.forward_block(z_anc[f], b), gv)
        pred_zaud_by_b[b], pred_zanc_by_b[b] = p_au.cpu(), p_an.cpu()
        fids_list = micro["fids_by_block"][b]
        for t_idx in range(3):
            t_pos = [p for p, fid in enumerate(fids_list) if catalog[fid]["task_idx"] == t_idx]
            slots_zaud_clip[(b, t_idx)] = collapse_alpha_to_unique_rw_slots(
                p_au[t_pos].sum(dim=0), bas, bias_const=phys["biases"][(b, t_idx)], device=DEVICE, prune_eps=1e-12
            )
            slots_zanc_clip[(b, t_idx)] = collapse_alpha_to_unique_rw_slots(
                p_an[t_pos].sum(dim=0), bas, bias_const=phys["biases"][(b, t_idx)], device=DEVICE, prune_eps=1e-12
            )
    g1_zaud = evaluate_physical_rw_fvu(pred_zaud_by_b, med_alpha_cpu, micro, h_aud_by_b, eps0_rms)
    g1_zanc = evaluate_physical_rw_fvu(pred_zanc_by_b, med_alpha_cpu, micro, h_aud_by_b, eps0_rms)
    clip_zaud, _ = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, slots_zaud_clip, ("audit3_int",))
    clip_zanc, _ = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, slots_zanc_clip, ("audit3_int",))
    del slots_zaud_clip, slots_zanc_clip

    # --- A2: Dense Interior (16 4-shell ellipsoid draws + 16 geodesic hull draws = 32 draws/region) ---
    gen = torch.Generator(device=DEVICE).manual_seed(rng_seed)
    shell_bounds = [(0.05, 0.225), (0.225, 0.45), (0.45, 0.675), (0.675, 0.90)]
    g2_ell_fvu, g2_hull_fvu, g2_all_fvu = [], [], []
    g2_pair_true, g2_pair_self = [], []
    per_shell_fvu = {f"ellipsoid_shell_{i+1}_{lo:.3f}_{hi:.3f}": [] for i, (lo, hi) in enumerate(shell_bounds)}
    ell_draws_by_b, hull_draws_by_b = {}, {}

    for b in BLOCKS_8:
        f, gv, at, m_a = fids_by_b[b], g_by_b[b], a_med_by_b[b], grams_aud[b]
        e_true = torch.einsum("ni,ij,nj->n", at, m_a, at) + (eps0_rms ** 2) * float(len(h_aud_by_b[b]))
        draws_ell, draws_hull = [], []
        for s_idx, (lo, hi) in enumerate(shell_bounds):
            for _ in range(4):
                ze, _ = sample_empirical_ellipsoid_shell(z_anc[f], wb[f], sa[f], sm[f], rmax[f], lo, hi, geom, gen)
                pe = realize_alpha(dec.forward_block(ze, b), gv)
                draws_ell.append(pe)
                fe = gram_fvu(pe, at, m_a, eps0_rms).cpu().tolist()
                per_shell_fvu[f"ellipsoid_shell_{s_idx+1}_{lo:.3f}_{hi:.3f}"].extend(fe)
                g2_ell_fvu.extend(fe)
                g2_all_fvu.extend(fe)
        for h_mode in ("dirichlet", "pairwise"):
            for _ in range(8):
                zh = sample_geodesic_hull(z_anc[f], u_vw[f], rmax[f], geom, mode=h_mode, generator=gen)
                ph = realize_alpha(dec.forward_block(zh, b), gv)
                draws_hull.append(ph)
                fh = gram_fvu(ph, at, m_a, eps0_rms).cpu().tolist()
                g2_hull_fvu.extend(fh)
                g2_all_fvu.extend(fh)

        p_all = torch.stack(draws_ell + draws_hull, dim=0)  # [32, N_b, M_b]
        ell_draws_by_b[b] = torch.stack(draws_ell, dim=0).cpu()
        hull_draws_by_b[b] = torch.stack(draws_hull, dim=0).cpu()
        diff_mean = p_all - p_all.mean(dim=0, keepdim=True)
        pair_num = (2.0 * 32.0 / 31.0) * torch.einsum("dni,ij,dnj->dn", diff_mean, m_a, diff_mean).mean(dim=0)
        e_self = torch.einsum("dni,ij,dnj->dn", p_all, m_a, p_all).mean(dim=0) + (eps0_rms ** 2) * float(len(h_aud_by_b[b]))
        g2_pair_true.extend((pair_num / e_true.clamp_min(1e-12)).cpu().tolist())
        g2_pair_self.extend((pair_num / e_self.clamp_min(1e-12)).cpu().tolist())

    g2_rw_ell = eval_exact_batched_physical_rw_gram(ell_draws_by_b, med_alpha_cpu, micro, h_aud_by_b, eps0_rms)
    g2_rw_hull = eval_exact_batched_physical_rw_gram(hull_draws_by_b, med_alpha_cpu, micro, h_aud_by_b, eps0_rms)
    del ell_draws_by_b, hull_draws_by_b

    # --- A3: Dense Boundary (all 2*r_sub vertices + 16 tau=1.00 draws + In-Subspace & Off-Subspace Adv NN) ---
    eq_err = evaluate_data_layer_equivariance(dec, z_anc, micro, catalog)
    vert_draws_by_b, vert_mask_by_b = {}, {}
    rand_b_draws_by_b, adv_in_draws_by_b, adv_off_draws_by_b = {}, {}, {}
    v_own, v_comp, v_win = [], [], []
    rb_own, rb_comp, rb_win = [], [], []
    in_adv_own, in_adv_comp, in_adv_win = [], [], []
    off_adv_own, off_adv_comp, off_adv_win = [], [], []

    for b in BLOCKS_8:
        f, gv, at, m_a = fids_by_b[b], g_by_b[b], a_med_by_b[b], grams_aud[b]
        nn_pos = reg_t["nn_pos_by_b"][b].to(DEVICE)
        at_nn = at[nn_pos]
        sr_b = s_rank[f]  # [N_b]

        # 3A) All 2*r_sub principal-axis antipodal boundary vertices
        vd_list, vm_list = [], []
        for ax in range(MAX_SUB_RANK):
            for sgn in (1.0, -1.0):
                active = sr_b > ax
                u_ax = sgn * sa[f, ax : ax + 1] * wb[f, :, ax]  # [N_b, 64]
                zv, _ = map_origin_tangent_to_manifold(z_anc[f], u_ax, rmax[f], geom)
                pv = realize_alpha(dec.forward_block(zv, b), gv)
                vd_list.append(pv.cpu())
                vm_list.append(active.cpu())
                fo = gram_fvu(pv, at, m_a, eps0_rms)
                fc = gram_fvu(pv, at_nn, m_a, eps0_rms)
                act_idx = active.cpu().numpy()
                v_own.extend(fo.cpu().numpy()[act_idx].tolist())
                v_comp.extend(fc.cpu().numpy()[act_idx].tolist())
                v_win.extend((fo < fc).cpu().numpy()[act_idx].tolist())
        vert_draws_by_b[b] = torch.stack(vd_list, dim=0)
        vert_mask_by_b[b] = torch.stack(vm_list, dim=0)

        # 3B) 16 random empirical ellipsoid surface draws (tau = 1.00)
        rb_list = []
        for _ in range(16):
            zrb, _ = sample_empirical_ellipsoid_shell(z_anc[f], wb[f], sa[f], sm[f], rmax[f], 1.0, 1.0, geom, gen)
            prb = realize_alpha(dec.forward_block(zrb, b), gv)
            rb_list.append(prb.cpu())
            fo = gram_fvu(prb, at, m_a, eps0_rms)
            fc = gram_fvu(prb, at_nn, m_a, eps0_rms)
            rb_own.extend(fo.cpu().tolist())
            rb_comp.extend(fc.cpu().tolist())
            rb_win.extend((fo < fc).cpu().tolist())
        rand_b_draws_by_b[b] = torch.stack(rb_list, dim=0)

        # 3C) In-Subspace Adversarial NN Boundary (project log_mu(mu_nn) into span(W_k) & scale to ellipsoid surface)
        z_nn = z_anc[f[nn_pos]]
        tan_nn = log_map_at(z_anc[f], z_nn, geom)
        u_nn = inverse_parallel_transport_to_origin(z_anc[f], tan_nn, geom)
        beta = torch.einsum("ndr,nd->nr", wb[f], u_nn) * sm[f]
        zero_proj = beta.norm(dim=-1, keepdim=True) < 1e-8
        beta_fallback = torch.cat([torch.ones((len(f), 1), device=DEVICE), torch.zeros((len(f), MAX_SUB_RANK - 1), device=DEVICE)], dim=-1)
        beta = torch.where(zero_proj, beta_fallback, beta)
        ell_norm = torch.sqrt(((beta / sa[f].clamp_min(1e-8)) ** 2 * sm[f]).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        c_adv = beta / ell_norm
        u_adv_in = torch.einsum("ndr,nr->nd", wb[f], c_adv)
        z_adv_in, _ = map_origin_tangent_to_manifold(z_anc[f], u_adv_in, rmax[f], geom)
        p_adv_in = realize_alpha(dec.forward_block(z_adv_in, b), gv)
        adv_in_draws_by_b[b] = p_adv_in.unsqueeze(0).cpu()
        fo_in = gram_fvu(p_adv_in, at, m_a, eps0_rms)
        fc_in = gram_fvu(p_adv_in, at_nn, m_a, eps0_rms)
        in_adv_own.extend(fo_in.cpu().tolist())
        in_adv_comp.extend(fc_in.cpu().tolist())
        in_adv_win.extend((fo_in < fc_in).cpu().tolist())

        # 3D) Off-Subspace Raw 64D Geodesic NN Boundary (extrapolation diagnostic toward mu_nn)
        d_to_nn = manifold_dist(z_anc[f], z_nn, geom).clamp_min(1e-8)
        z_adv_off = geodesic_interp(z_anc[f], z_nn, (rmax[f] / d_to_nn).unsqueeze(-1), geom)
        p_adv_off = realize_alpha(dec.forward_block(z_adv_off, b), gv)
        adv_off_draws_by_b[b] = p_adv_off.unsqueeze(0).cpu()
        fo_off = gram_fvu(p_adv_off, at, m_a, eps0_rms)
        fc_off = gram_fvu(p_adv_off, at_nn, m_a, eps0_rms)
        off_adv_own.extend(fo_off.cpu().tolist())
        off_adv_comp.extend(fc_off.cpu().tolist())
        off_adv_win.extend((fo_off < fc_off).cpu().tolist())

    g3_rw_vert = eval_exact_batched_physical_rw_gram(vert_draws_by_b, med_alpha_cpu, micro, h_aud_by_b, eps0_rms, valid_mask_by_b=vert_mask_by_b)
    g3_rw_rb = eval_exact_batched_physical_rw_gram(rand_b_draws_by_b, med_alpha_cpu, micro, h_aud_by_b, eps0_rms)
    g3_rw_in_adv = eval_exact_batched_physical_rw_gram(adv_in_draws_by_b, med_alpha_cpu, micro, h_aud_by_b, eps0_rms)
    g3_rw_off_adv = eval_exact_batched_physical_rw_gram(adv_off_draws_by_b, med_alpha_cpu, micro, h_aud_by_b, eps0_rms)
    del vert_draws_by_b, rand_b_draws_by_b, adv_in_draws_by_b, adv_off_draws_by_b

    l0_true = g1_zanc["true_unique_prim_l0_mean"]
    l0_ratios = {
        "anchor": round(g1_zanc["pred_unique_prim_l0_mean"] / max(l0_true, 1e-8), 4),
        "blind_zaud": round(g1_zaud["pred_unique_prim_l0_mean"] / max(l0_true, 1e-8), 4),
        "interior_ellipsoid": g2_rw_ell["l0_ratio"],
        "interior_hull": g2_rw_hull["l0_ratio"],
        "boundary_vertices": g3_rw_vert["l0_ratio"],
        "boundary_surface16": g3_rw_rb["l0_ratio"],
        "boundary_in_subspace_adv": g3_rw_in_adv["l0_ratio"],
    }

    rep = {
        "variant": vname,
        "geometry": geom,
        "unseen_audit3_inside_rmax_frac": round(frac_aud_in_rmax, 4),
        "unseen_audit3_shift_in_subspace_frac": _dist_summary(aud_sub_frac),
        "A1_anchor_and_unseen_view": {
            "from_anchor_mu": {**g1_zanc, "clip_8blk_rw_audit3_int": clip_zanc},
            "from_unseen_z_aud": {**g1_zaud, "clip_8blk_rw_audit3_int": clip_zaud},
        },
        "A2_dense_interior_32draws_per_region": {
            "ellipsoid_16draws_gram_fvu": _dist_summary(np.array(g2_ell_fvu)),
            "geodesic_hull_16draws_gram_fvu": _dist_summary(np.array(g2_hull_fvu)),
            "combined_32draws_gram_fvu": _dist_summary(np.array(g2_all_fvu)),
            "pairwise_consistency_vs_true_gram_fvu": _dist_summary(np.array(g2_pair_true)),
            "pairwise_consistency_vs_self_gram_fvu": _dist_summary(np.array(g2_pair_self)),
            "per_shell_mean_fvu": {k: round(float(np.mean(v)), 5) for k, v in per_shell_fvu.items()},
            "physical_8064tok_rw_ellipsoid_16draws": g2_rw_ell,
            "physical_8064tok_rw_hull_16draws": g2_rw_hull,
        },
        "A3_dense_boundary_and_sparsity": {
            "principal_axis_vertices_2r": {
                "own_gram_fvu": _dist_summary(np.array(v_own)),
                "competitor_gram_fvu_mean": round(float(np.mean(v_comp)), 5),
                "own_vs_competitor_win_rate": round(float(np.mean(v_win)), 5),
                "physical_rw_exec": g3_rw_vert,
            },
            "ellipsoid_surface_16draws": {
                "own_gram_fvu": _dist_summary(np.array(rb_own)),
                "competitor_gram_fvu_mean": round(float(np.mean(rb_comp)), 5),
                "own_vs_competitor_win_rate": round(float(np.mean(rb_win)), 5),
                "physical_rw_exec": g3_rw_rb,
            },
            "in_subspace_adversarial_nn_boundary": {
                "own_gram_fvu": _dist_summary(np.array(in_adv_own)),
                "competitor_gram_fvu_mean": round(float(np.mean(in_adv_comp)), 5),
                "own_vs_competitor_win_rate": round(float(np.mean(in_adv_win)), 5),
                "physical_rw_exec": g3_rw_in_adv,
            },
            "off_subspace_64d_geodesic_nn_diagnostic": {
                "own_gram_fvu": _dist_summary(np.array(off_adv_own)),
                "competitor_gram_fvu_mean": round(float(np.mean(off_adv_comp)), 5),
                "own_vs_competitor_win_rate": round(float(np.mean(off_adv_win)), 5),
                "physical_rw_exec": g3_rw_off_adv,
            },
            "l0_ratios_zero_topk": l0_ratios,
            "data_layer_polarity_equivariance_max_err": eq_err,
        },
    }
    print(
        f"  [TrackA Blind {vname:22s}] A1(mu={g1_zanc['rw_exec_fvu_mean']:.4f}, zaud={g1_zaud['rw_exec_fvu_mean']:.4f}, clip={clip_zaud['macro']:.2f}%) | "
        f"A2(ell={g2_rw_ell['rw_exec_fvu']['mean']:.4f}, hull={g2_rw_hull['rw_exec_fvu']['mean']:.4f}, pair={np.mean(g2_pair_true):.4f}, max={max(g2_all_fvu):.4f}) | "
        f"A3(vert_rw={g3_rw_vert['rw_exec_fvu']['mean']:.4f} win={np.mean(v_win)*100:.2f}%, surf_rw={g3_rw_rb['rw_exec_fvu']['mean']:.4f}, "
        f"in_adv_rw={g3_rw_in_adv['rw_exec_fvu']['mean']:.4f} win={np.mean(in_adv_win)*100:.2f}%, off64_adv_rw={g3_rw_off_adv['rw_exec_fvu']['mean']:.4f}, L0r={l0_ratios['anchor']:.2f}/{l0_ratios['boundary_vertices']:.2f})",
        flush=True,
    )
    return rep, {"pred_zanc_by_b": pred_zanc_by_b, "pred_zaud_by_b": pred_zaud_by_b}


# ---------------------------------------------------------------------------
# A4: Multi-Region Post-Decoder RW Composition & 3-Task Simultaneous CLIP Fusion
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage6_composition_and_clip_fusion(
    decoders: Dict[str, V84RegionDecoder],
    reg_by_geom: Dict[str, dict],
    anchor_preds_by_v: Dict[str, dict],
    synth_ho: dict,
    micro: dict,
    catalog: List[dict],
    grams_aud: Dict[int, torch.Tensor],
    h_aud_by_b: Dict[int, torch.Tensor],
    wrapper,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    eps0_rms: float,
) -> dict:
    synth_comp = {}
    for vname, dec in decoders.items():
        geom = dec.geometry
        pa_anc = anchor_preds_by_v[vname]["pred_zanc_by_b"]
        pa_aud = anchor_preds_by_v[vname]["pred_zaud_by_b"]

        for tag, pa_map in (("anchor_compose", pa_anc), ("blind_zaud_compose", pa_aud)):
            comp_by_b, intra_g, cross_g = {}, [], []
            for b in BLOCKS_8:
                specs = synth_ho["specs_by_block"][b]
                pa_b = pa_map[b].to(DEVICE)
                comp_b = torch.zeros((len(specs), micro["basis_by_block"][b]["m_l"]), device=DEVICE)
                for i_s, sp in enumerate(specs):
                    for f_id, w_v in zip(sp["fids"], sp["weights"]):
                        _, pos = micro["fid_to_blk_pos"][int(f_id)]
                        comp_b[i_s].add_(pa_b[pos], alpha=float(w_v))
                comp_by_b[b] = comp_b.cpu()
                fvs = gram_fvu(comp_b, synth_ho["alphas_by_block"][b].to(DEVICE), grams_aud[b], eps0_rms).cpu().tolist()
                for vf, sp in zip(fvs, specs):
                    (cross_g if sp["is_cross_task"] else intra_g).append(vf)
            rw_c = evaluate_physical_rw_fvu(comp_by_b, synth_ho["alphas_by_block"], micro, h_aud_by_b, eps0_rms)
            synth_comp[f"{vname}|{tag}"] = {**rw_c, "intra_gram_fvu_mean": round(float(np.mean(intra_g)), 5), "cross_gram_fvu_mean": round(float(np.mean(cross_g)), 5)}

        # Outer-shell empirical ellipsoid 4 seeds (tau in [0.50, 1.00]) + Geodesic hull compose
        rt = reg_by_geom[geom]
        mu, u_vw, wb, sa, sm, rmax = (
            rt["z_anchor"].to(DEVICE), rt["u_views"].to(DEVICE), rt["w_basis"].to(DEVICE),
            rt["s_axes"].to(DEVICE), rt["sub_mask"].to(DEVICE), rt["r_max"].to(DEVICE),
        )
        for s_tag, is_hull in (("outer_ellipsoid_4seeds", False), ("geodesic_hull_4seeds", True)):
            fvu_s, l0_s, cr_s = [], [], []
            for s_i in range(4):
                gen = torch.Generator(device=DEVICE).manual_seed(9999 + 101 * s_i)
                comp_s, cg = {}, []
                for b in BLOCKS_8:
                    specs = synth_ho["specs_by_block"][b]
                    f = torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long)
                    gv = torch.tensor([abs(float(catalog[fid]["gamma"])) for fid in micro["fids_by_block"][b]], device=DEVICE)
                    if is_hull:
                        zs = sample_geodesic_hull(mu[f], u_vw[f], rmax[f], geom, mode="mixed", generator=gen)
                    else:
                        zs, _ = sample_empirical_ellipsoid_shell(mu[f], wb[f], sa[f], sm[f], rmax[f], 0.50, 1.00, geom, generator=gen)
                    pa_b = realize_alpha(dec.forward_block(zs, b), gv)
                    comp_b = torch.zeros((len(specs), micro["basis_by_block"][b]["m_l"]), device=DEVICE)
                    for i_s, sp in enumerate(specs):
                        for f_id, w_v in zip(sp["fids"], sp["weights"]):
                            _, pos = micro["fid_to_blk_pos"][int(f_id)]
                            comp_b[i_s].add_(pa_b[pos], alpha=float(w_v))
                    comp_s[b] = comp_b.cpu()
                    for vf, sp in zip(gram_fvu(comp_b, synth_ho["alphas_by_block"][b].to(DEVICE), grams_aud[b], eps0_rms).cpu().tolist(), specs):
                        if sp["is_cross_task"]:
                            cg.append(vf)
                rw_s = evaluate_physical_rw_fvu(comp_s, synth_ho["alphas_by_block"], micro, h_aud_by_b, eps0_rms)
                fvu_s.append(rw_s["rw_exec_fvu_mean"])
                l0_s.append(rw_s["pred_unique_prim_l0_mean"])
                cr_s.append(float(np.mean(cg)))
            synth_comp[f"{vname}|{s_tag}"] = {
                "rw_exec_fvu_mean": round(float(np.mean(fvu_s)), 5),
                "rw_exec_fvu_std": round(float(np.std(fvu_s)), 5),
                "rw_exec_fvu_worst": round(float(np.max(fvu_s)), 5),
                "cross_gram_fvu_mean": round(float(np.mean(cr_s)), 5),
                "pred_unique_prim_l0_mean": round(float(np.mean(l0_s)), 1),
            }

    for kc, vc in synth_comp.items():
        if "4seeds" in kc:
            print(f"  [TrackA Synth {kc:44s}] FVU={vc['rw_exec_fvu_mean']:.4f}+/-{vc['rw_exec_fvu_std']:.4f} L0={vc['pred_unique_prim_l0_mean']:.1f}", flush=True)
        else:
            print(f"  [TrackA Synth {kc:44s}] FVU={vc['rw_exec_fvu_mean']:.4f} (cross={vc['cross_gram_fvu_mean']:.4f}) L0={vc['pred_unique_prim_l0_mean']:.1f}", flush=True)

    # 3-Task Simultaneous 8-Block CLIP RW Fusion Baseline
    gen_fus = torch.Generator(device=DEVICE).manual_seed(9999)
    rtl = reg_by_geom["lorentz"]
    z_out_lor, _ = sample_empirical_ellipsoid_shell(
        rtl["z_anchor"].to(DEVICE), rtl["w_basis"].to(DEVICE), rtl["s_axes"].to(DEVICE),
        rtl["sub_mask"].to(DEVICE), rtl["r_max"].to(DEVICE), 0.50, 1.00, "lorentz", generator=gen_fus,
    )
    fus_sources = {
        "stage1_true_rw": {b: micro["alpha_true_by_block"][b].to(DEVICE) for b in BLOCKS_8},
        "lorentz_64d_region_anchor": {b: anchor_preds_by_v["lorentz_64d_region"]["pred_zanc_by_b"][b].to(DEVICE) for b in BLOCKS_8},
        "lorentz_64d_region_outer_ellipsoid": {
            b: realize_alpha(
                decoders["lorentz_64d_region"].forward_block(z_out_lor[torch.tensor(micro["fids_by_block"][b], device=DEVICE)], b),
                torch.tensor([abs(float(catalog[f]["gamma"])) for f in micro["fids_by_block"][b]], device=DEVICE),
            )
            for b in BLOCKS_8
        },
        "lorentz_64d_point_only_anchor": {b: anchor_preds_by_v["lorentz_64d_point_only"]["pred_zanc_by_b"][b].to(DEVICE) for b in BLOCKS_8},
        "euclidean_64d_region_anchor": {b: anchor_preds_by_v["euclidean_64d_region"]["pred_zanc_by_b"][b].to(DEVICE) for b in BLOCKS_8},
    }
    clip_fusion = {}
    for lam_tag, lam_t in (("lambda_1_3", 1.0 / 3.0), ("lambda_0_5", 0.5)):
        res_lam = {}
        for sname, p_map in fus_sources.items():
            fused_slots = {}
            for b in BLOCKS_8:
                bas = micro["basis_by_block"][b]
                sl_b = collapse_alpha_to_unique_rw_slots(
                    lam_t * p_map[b].sum(dim=0), bas,
                    bias_const=lam_t * sum(phys["biases"][(b, ti)] for ti in range(3)),
                    device=DEVICE, prune_eps=1e-12,
                )
                for ti in range(3):
                    fused_slots[(b, ti)] = sl_b
            acc_m, _ = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, fused_slots, ("audit3_int",))
            res_lam[sname] = acc_m
            print(f"  [TrackA 3-Task CLIP {lam_tag} {sname:34s}] mean={acc_m['macro']:.2f}% ({acc_m})", flush=True)
        clip_fusion[lam_tag] = res_lam

    return {"synth_holdout_768_composition": synth_comp, "simultaneous_3task_8blk_clip_rw_fusion_audit3_int": clip_fusion}


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(9999)
    t0 = time.time()
    V84_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step1_rep = json.loads((V84_REPORTS_DIR / "step1_v84_region_construction_and_train_report.json").read_text())
    assert step1_rep["frozen_upstream"]["v83_H_unified"] == EXPECTED_V83_H_UNIFIED
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    phys = torch.load(B512_CACHE_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(B512_CACHE_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    ds_pack = torch.load(V83_CACHE_DIR / "v83_paired_dataset.pt", map_location="cpu", weights_only=False)
    models_ckpt = torch.load(V83_ARTIFACTS_DIR / "v83_models.pt", map_location="cpu", weights_only=False)
    v84_ckpt = torch.load(V84_ARTIFACTS_DIR / "v84_region_decoders.pt", map_location="cpu", weights_only=False)

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    isolation = verify_four_way_split_isolation(probe, probes)
    assert isolation["test_dataset_loads"] == 0

    micro, catalog, eps0_rms = mb_pack["micro"], mb_pack["catalog"], float(mb_pack["eps0_rms"])
    op_mode = str(v84_ckpt["op_mode"])
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    grams_aud = {b: mb_pack["grams"][("audit3_int", b)].to(DEVICE) for b in BLOCKS_8}
    tok_sub_42 = probes["tok_sub_indices"]
    h_aud_by_b = {b: probes["splits"]["audit3_int"]["h"][b][:, tok_sub_42, :].reshape(-1, 768).float() for b in BLOCKS_8}

    f_enc_lor = V83FactorEncoder(geometry="lorentz", lat_dim=64, op_mode=op_mode).to(DEVICE)
    f_enc_lor.load_state_dict(models_ckpt["variants"]["lorentz_64d"]["phase2_frozen"]["encoder"])
    f_enc_lor.eval().requires_grad_(False)

    f_enc_euc = V83FactorEncoder(geometry="euclidean", lat_dim=64, op_mode=op_mode).to(DEVICE)
    f_enc_euc.load_state_dict(models_ckpt["variants"]["euclidean_64d"]["phase2_frozen"]["encoder"])
    f_enc_euc.eval().requires_grad_(False)

    variant_specs = [
        ("lorentz_64d_region", "lorentz", f_enc_lor, v84_ckpt["regions"]["lorentz"]),
        ("lorentz_64d_point_only", "lorentz", f_enc_lor, v84_ckpt["regions"]["lorentz"]),
        ("euclidean_64d_region", "euclidean", f_enc_euc, v84_ckpt["regions"]["euclidean"]),
    ]

    decoders_map, blind_reports, anchor_preds_by_v = {}, {}, {}
    x_aud, s_aud = fp_ab["x_even_aud"], fp_ab["s_hat_aud"]
    for vname, geom, f_enc, reg_t in variant_specs:
        dec = V84RegionDecoder(geometry=geom, lat_dim=64, m_l_by_blk=m_l_by_blk).to(DEVICE)
        dec.load_state_dict(v84_ckpt["decoders"][vname])
        dec.eval().requires_grad_(False)
        decoders_map[vname] = dec
        rep_v, anc_p = audit_one_variant_dense(
            vname, dec, f_enc, reg_t, x_aud, s_aud, micro, catalog, grams_aud, h_aud_by_b,
            wrapper, heads, probe, probes, phys, eps0_rms, rng_seed=9999,
        )
        blind_reports[vname] = rep_v
        anchor_preds_by_v[vname] = anc_p

    stage6_rep = run_stage6_composition_and_clip_fusion(
        decoders_map,
        {"lorentz": v84_ckpt["regions"]["lorentz"], "euclidean": v84_ckpt["regions"]["euclidean"]},
        anchor_preds_by_v, ds_pack["synth_holdout"], micro, catalog, grams_aud, h_aud_by_b,
        wrapper, heads, probe, probes, phys, eps0_rms,
    )

    prov = compute_transitive_stage_provenance(
        "MHRON_V84_Step2_TrackA_Dense_Blind_Audit",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "v84_step1_H_unified": step1_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"encoder_source": "phase2_frozen", "blind_rng_seed": 9999, "ec_loop_executed": False},
    )
    atomic_json({
        "data_split_isolation": isolation,
        "encoder_source": "phase2_frozen",
        "blind_dense_audits": blind_reports,
        "stage6_multi_region_composition_and_fusion": stage6_rep,
        "ec_loop_executed": False,
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }, V84_REPORTS_DIR / "step2_v84_four_gates_and_composition_report.json")
    print(f"[V8.4 Step 2] COMPLETE in {time.time()-t0:.1f}s (test_dataset_loads={isolation['test_dataset_loads']})", flush=True)


if __name__ == "__main__":
    main()
