"""
Unified Birth-Preserving Cross-Layer Capability Family Extractor & Independence Proof (MHRON 6.0, 8-Layer B5..B12).

Read-only post-training analyzer for JointRWLorentzNetwork checkpoints:
  1. Computes held-out activation stats on val_b_fp and immediate-parent counterfactual dependence (dep_ratio) on audit3_sel_idx.
  2. Explicitly preserves NEWBORN (Birth) capabilities emerging at intermediate/deep layers (B6..B12) rather than forcing them into upstream roots.
  3. Unifies tasks into shared task-agnostic capability families (no 3x per-task duplication) via non-chaining greedy geodesic balls + DAG inheritance.
  4. Runs a 4-way quantitative independence & distinctness proof + R_fam radius stability sweep, and exports JSON + 4-panel PNG.
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from audit_mhron60_lorentz import _load_joint_ckpt
from mhron60_common import (
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    build_full_dev_hb4,
    disable_tf32,
    get_git_commit,
    load_clip_and_heads,
    lorentz_radius,
    sha256_file,
)
from phase0_probe_ops import (
    build_disjoint_fp_splits,
    build_or_load_probe_b4_val,
    load_phase0_experts,
    run_expert_trajectories,
)
from rw_set_lorentz import JointRWLorentzNetwork, batched_multihead_lorentz_dist, native_gelu


def _block_name(net: JointRWLorentzNetwork, loc_l: int) -> str:
    glob_l = int(net.layer_indices[loc_l])
    return f"B{DEFAULT_BLOCKS[glob_l] + 1}"


@torch.no_grad()
def collect_heldout_atom_metrics(
    net: JointRWLorentzNetwork,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    splits: Dict[str, object],
    device: torch.device,
    img_chunk: int = 32,
) -> Dict[str, object]:
    """Measure held-out atom energy per task on val_b_fp and counterfactual dep_ratio on audit3_sel_idx."""
    L = len(net.dicts)
    T = len(TASKS_3)
    K = int(net.dicts[0].K)

    val_h = splits["val_b_fp"]["h_ln2_layers"]  # [L, T, N_imgs, 197, 768] BF16 on CPU
    N_val = int(val_h.shape[2])
    sum_a2 = torch.zeros((L, T, K), dtype=torch.float64)
    sum_nz = torch.zeros((L, T, K), dtype=torch.float64)
    n_ctx = float(N_val * 197)

    for loc_l in range(L):
        dl = net.dicts[loc_l]
        for p0 in range(0, N_val, img_chunk):
            p1 = min(N_val, p0 + img_chunk)
            hb = val_h[loc_l, :, p0:p1].reshape(T, (p1 - p0) * 197, 768).to(device)
            a_b = dl(hb)["a"].float()  # [T, B*197, K]
            sum_a2[loc_l] += (a_b * a_b).sum(dim=1).cpu().double()
            sum_nz[loc_l] += (a_b.abs() > 1e-6).sum(dim=1).cpu().double()
            del hb, a_b

    rms_a = torch.sqrt((sum_a2 / max(1.0, n_ctx)).clamp_min(0.0)).float()  # [L, T, K]
    act_freq = (sum_nz / max(1.0, n_ctx)).float()  # [L, T, K]

    c_all = torch.stack([dl.c.detach().float().cpu() for dl in net.dicts], dim=0)  # [L, T, K]
    rms_contrib = c_all.abs() * rms_a  # [L, T, K]
    signed_contrib = c_all * rms_a     # [L, T, K]
    act_total = rms_contrib.mean(dim=1)  # [L, K]
    energy_sq = (rms_contrib ** 2).sum(dim=1)  # [L, K]

    # Counterfactual dependence ratio dep_ratio[loc_l, k] for loc_l >= 1 on audit3_sel_idx (first 96 imgs = 32/task)
    sel_idx = splits["audit3_sel_idx"][:96]
    N_cf = int(sel_idx.numel())
    cf_num = torch.zeros((L, K), dtype=torch.float64)
    cf_den = torch.zeros((L, K), dtype=torch.float64)

    for p0 in range(0, N_cf, img_chunk):
        p1 = min(N_cf, p0 + img_chunk)
        hb4_b = probe["hb4"][:, sel_idx[p0:p1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=False)
        b_cur = p1 - p0
        for loc_l in range(1, L):
            glob_dst = int(net.layer_indices[loc_l])
            glob_src = int(net.layer_indices[loc_l - 1])
            if glob_dst != glob_src + 1:
                continue
            dl = net.dicts[loc_l]
            a_real = dl(traj["h_ln2"][glob_dst].reshape(T, b_cur * 197, 768))["a"].float()
            a_cf = dl(traj["h_cf_next"][glob_src].reshape(T, b_cur * 197, 768))["a"].float()
            diff = a_real - a_cf
            cf_num[loc_l] += (diff * diff).sum(dim=(0, 1)).cpu().double()
            cf_den[loc_l] += (a_real * a_real).sum(dim=(0, 1)).cpu().double()
        del hb4_b, traj

    dep_ratio = torch.zeros((L, K), dtype=torch.float32)
    dep_ratio[1:] = torch.sqrt((cf_num[1:] / cf_den[1:].clamp_min(1e-12)).clamp_min(0.0)).float()
    dep_ratio[1:] = dep_ratio[1:].clamp(0.0, 2.0)

    return {
        "rms_a": rms_a,
        "act_freq": act_freq,
        "c_all": c_all,
        "rms_contrib": rms_contrib,
        "signed_contrib": signed_contrib,
        "act_total": act_total,
        "energy_sq": energy_sq,
        "dep_ratio": dep_ratio,
    }


def _pair_mh_dist(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
    """Element-wise multi-head Lorentz distance between [N, H, D+1] and [N, H, D+1] -> [N]."""
    return batched_multihead_lorentz_dist(z_a, z_b.unsqueeze(1)).squeeze(-1)


def _one_to_many_mh_dist(z_one: torch.Tensor, z_many: torch.Tensor) -> torch.Tensor:
    """Broadcast distance from [H, D+1] to [M, H, D+1] -> [M]."""
    return batched_multihead_lorentz_dist(z_one.unsqueeze(0), z_many.unsqueeze(0)).squeeze(0)


@torch.no_grad()
def compute_hyperbolic_coords_and_flows(
    net: JointRWLorentzNetwork,
    device: torch.device,
) -> Dict[str, object]:
    """Compute unified multi-head Lorentz coordinates z, radii r_H, and cross-layer flow A_l."""
    L = len(net.dicts)
    kappa_G = float(net.proj.kappa_G.item())

    z_layers, q_layers, k_layers, r_layers, d_layers = [], [], [], [], []
    for loc_l in range(L):
        zl, ql, kl = net.encode_layer(loc_l)
        r_heads = lorentz_radius(zl)  # [K, H]
        r_eff = torch.sqrt((r_heads * r_heads).mean(dim=-1).clamp_min(0.0))
        z_layers.append(zl.detach())
        q_layers.append(ql.detach())
        k_layers.append(kl.detach())
        r_layers.append(r_eff.detach().cpu())
        d_layers.append(F.normalize(net.dicts[loc_l].d_raw.detach().float(), dim=-1, eps=1e-8).cpu())

    A_list = []
    top_par_idx = [None]
    top_par_w = [None]
    in_mass = [None]
    pi_null = [None]
    d_pc = [None]
    dr_edge = [None]

    for loc_l in range(L - 1):
        A_l, pi_l = net.flow.compute_attention(k_layers[loc_l], q_layers[loc_l + 1], loc_l, row_chunk=1536)
        max_w, par_i = A_l.max(dim=1)
        mass = A_l.sum(dim=1)
        pnull = pi_l
        d_geod = kappa_G * _pair_mh_dist(z_layers[loc_l + 1], z_layers[loc_l][par_i])
        dr = r_layers[loc_l + 1] - r_layers[loc_l][par_i.cpu()]

        A_list.append(A_l.cpu())
        top_par_idx.append(par_i.cpu())
        top_par_w.append(max_w.cpu())
        in_mass.append(mass.cpu())
        pi_null.append(pnull.cpu())
        d_pc.append(d_geod.cpu())
        dr_edge.append(dr)

    return {
        "kappa_G": kappa_G,
        "z_layers_gpu": z_layers,
        "z_layers": [z.cpu() for z in z_layers],
        "r_layers": r_layers,
        "d_layers": d_layers,
        "A_list": A_list,
        "top_par_idx": top_par_idx,
        "top_par_w": top_par_w,
        "in_mass": in_mass,
        "pi_null": pi_null,
        "d_pc": d_pc,
        "dr_edge": dr_edge,
    }


def _multihead_lorentz_centroid(z_pts: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted ambient mean projected onto multi-head hyperboloid L^D [H, D+1]."""
    w = weights.float().clamp_min(1e-8)
    w = w / w.sum()
    z_mean = (z_pts.float() * w.view(-1, 1, 1)).sum(dim=0)  # [H, D+1]
    sp = z_mean[:, 1:]
    norm_t = torch.sqrt(1.0 + (sp * sp).sum(dim=-1, keepdim=True).clamp_min(0.0))
    return torch.cat([norm_t, sp], dim=-1)


@torch.no_grad()
def extract_birth_preserving_families(
    net: JointRWLorentzNetwork,
    atom_metrics: Dict[str, object],
    geom_data: Dict[str, object],
    r_fam: float,
    device: torch.device,
    act_thresh: float = 1e-4,
    in_mass_thresh: float = 0.05,
    top_par_w_thresh: float = 0.015,
    dep_thresh: float = 0.15,
) -> Dict[str, object]:
    """
    Classify every active atom as L0_ROOT, NEWBORN, or INHERITED, group Birth/Root cohorts via non-chaining
    greedy hyperbolic balls (keeping tasks unified), and propagate family IDs down causal inheritance edges.
    """
    L = len(net.dicts)
    K = int(net.dicts[0].K)
    kappa_G = float(geom_data["kappa_G"])
    act_total = atom_metrics["act_total"]       # [L, K]
    rms_contrib = atom_metrics["rms_contrib"]   # [L, T, K]
    signed_contrib = atom_metrics["signed_contrib"]
    energy_sq = atom_metrics["energy_sq"]       # [L, K]
    dep_ratio = atom_metrics["dep_ratio"]       # [L, K]

    active = act_total > act_thresh             # [L, K]

    # Calibrate geodesic continuity threshold from strongly parent-driven causal edges
    causal_d_vals = []
    for loc_l in range(1, L):
        par_i = geom_data["top_par_idx"][loc_l]
        par_act = active[loc_l - 1][par_i]
        strong = active[loc_l] & par_act & (dep_ratio[loc_l] >= 0.25) & (geom_data["top_par_w"][loc_l] >= 0.05)
        if strong.any():
            causal_d_vals.append(geom_data["d_pc"][loc_l][strong])
    if causal_d_vals:
        all_cd = torch.cat(causal_d_vals, dim=0)
        d_cont_thresh = max(0.85, float(torch.quantile(all_cd, 0.85).item()))
    else:
        d_cont_thresh = max(0.85, 1.6 * float(r_fam))

    # Role: 0=inactive, 1=root (L0), 2=newborn (B6..B12 birth), 3=inherited
    role = torch.zeros((L, K), dtype=torch.int64)
    role[0][active[0]] = 1
    birth_reason_counts = {"low_flow": 0, "low_dep": 0, "par_inactive": 0, "geod_jump": 0}

    for loc_l in range(1, L):
        par_i = geom_data["top_par_idx"][loc_l]
        par_act = active[loc_l - 1][par_i]
        m_act = active[loc_l]

        c_flow = (geom_data["in_mass"][loc_l] < in_mass_thresh) | (geom_data["top_par_w"][loc_l] < top_par_w_thresh)
        c_dep = dep_ratio[loc_l] < dep_thresh
        c_inact = ~par_act
        c_jump = geom_data["d_pc"][loc_l] > d_cont_thresh

        is_nb = m_act & (c_flow | c_dep | c_inact | c_jump)
        is_inh = m_act & (~is_nb)

        role[loc_l][is_nb] = 2
        role[loc_l][is_inh] = 3

        birth_reason_counts["low_flow"] += int((m_act & c_flow).sum().item())
        birth_reason_counts["low_dep"] += int((m_act & c_dep).sum().item())
        birth_reason_counts["par_inactive"] += int((m_act & c_inact).sum().item())
        birth_reason_counts["geod_jump"] += int((m_act & c_jump).sum().item())

    # Greedy non-chaining geodesic balls within each birth layer (0..L-1) so newborns are never swallowed by earlier roots
    fam_id = torch.full((L, K), -1, dtype=torch.int64)
    raw_families: List[dict] = []

    for l_b in range(L):
        seed_mask = (role[l_b] == 1) | (role[l_b] == 2)
        seed_idx = torch.nonzero(seed_mask, as_tuple=False).squeeze(-1)
        if seed_idx.numel() == 0:
            continue
        order = torch.argsort(act_total[l_b][seed_idx], descending=True)
        seed_sorted = seed_idx[order].tolist()
        assigned = set()
        z_l_gpu = geom_data["z_layers_gpu"][l_b]

        seed_tensor = torch.tensor(seed_sorted, dtype=torch.long, device=device)
        z_seeds = z_l_gpu[seed_tensor]  # [N_s, H, D+1]

        for pos_i, k_anchor in enumerate(seed_sorted):
            if k_anchor in assigned:
                continue
            fid = len(raw_families)
            # Vectorized geodesic distance from anchor to remaining seeds in this cohort
            dists = (kappa_G * _one_to_many_mh_dist(z_l_gpu[k_anchor], z_seeds[pos_i:])).cpu()
            members = [seed_sorted[j] for j in range(pos_i, len(seed_sorted)) if seed_sorted[j] not in assigned and float(dists[j - pos_i]) <= r_fam]
            if not members:
                members = [k_anchor]
            for km in members:
                assigned.add(km)
                fam_id[l_b, km] = fid
            raw_families.append({
                "raw_id": fid,
                "birth_loc_l": l_b,
                "birth_block": _block_name(net, l_b),
                "is_newborn_cohort": bool(l_b > 0),
                "anchor_atom": int(k_anchor),
                "root_atoms": [int(x) for x in members],
            })

    # Causal DAG inheritance propagation across layers 1..L-1
    for loc_l in range(1, L):
        inh_idx = torch.nonzero(role[loc_l] == 3, as_tuple=False).squeeze(-1)
        if inh_idx.numel() > 0:
            par_i = geom_data["top_par_idx"][loc_l][inh_idx]
            fam_id[loc_l, inh_idx] = fam_id[loc_l - 1, par_i]

    assert not ((active) & (fam_id < 0)).any(), "Found active atom with unassigned family!"

    # Aggregate full family summaries & sort descending by total energy_sq
    M_tot = len(raw_families)
    families_unsorted = []
    tot_energy_all = float(energy_sq[active].sum().item())

    for fid in range(M_tot):
        meta = raw_families[fid]
        per_layer_atoms: Dict[int, List[int]] = {}
        task_es = np.zeros(len(TASKS_3), dtype=np.float64)
        task_signed = np.zeros(len(TASKS_3), dtype=np.float64)
        z_pts, z_w, r_vals = [], [], []
        min_l, max_l = L, -1
        n_atoms = 0

        for loc_l in range(L):
            m_fl = fam_id[loc_l] == fid
            if not m_fl.any():
                continue
            idx_fl = torch.nonzero(m_fl, as_tuple=False).squeeze(-1)
            per_layer_atoms[loc_l] = [int(x) for x in idx_fl.tolist()]
            n_atoms += int(idx_fl.numel())
            min_l = min(min_l, loc_l)
            max_l = max(max_l, loc_l)
            task_es += (rms_contrib[loc_l, :, idx_fl] ** 2).sum(dim=1).numpy()
            task_signed += signed_contrib[loc_l, :, idx_fl].sum(dim=1).numpy()
            z_pts.append(geom_data["z_layers"][loc_l][idx_fl])
            z_w.append(act_total[loc_l][idx_fl])
            r_vals.append(geom_data["r_layers"][loc_l][idx_fl])

        z_cat = torch.cat(z_pts, dim=0)
        w_cat = torch.cat(z_w, dim=0)
        r_cat = torch.cat(r_vals, dim=0)
        centroid = _multihead_lorentz_centroid(z_cat, w_cat)
        r_cent = float(torch.sqrt((lorentz_radius(centroid) ** 2).mean()).item())

        # Mean within-family geodesic spread to centroid
        d_to_cent = kappa_G * _one_to_many_mh_dist(centroid, z_cat)
        within_d = float((d_to_cent * (w_cat / w_cat.sum().clamp_min(1e-8))).sum().item())

        fam_energy = float(task_es.sum())
        task_shares = (task_es / max(fam_energy, 1e-12)).tolist()
        n_active_tasks = sum(1 for sh in task_shares if sh >= 0.05)

        families_unsorted.append({
            "raw_id": fid,
            "birth_loc_l": meta["birth_loc_l"],
            "birth_block": meta["birth_block"],
            "max_loc_l": max_l,
            "max_block": _block_name(net, max_l),
            "layer_span": max_l - meta["birth_loc_l"] + 1,
            "is_newborn_cohort": meta["is_newborn_cohort"],
            "n_atoms": n_atoms,
            "n_root_atoms": len(meta["root_atoms"]),
            "atoms_by_layer": per_layer_atoms,
            "energy_sq": fam_energy,
            "energy_share": fam_energy / max(tot_energy_all, 1e-12),
            "task_shares": {TASKS_3[t]: round(float(task_shares[t]), 4) for t in range(len(TASKS_3))},
            "task_signed_norm": {TASKS_3[t]: round(float(task_signed[t]), 4) for t in range(len(TASKS_3))},
            "n_active_tasks_ge5pct": int(n_active_tasks),
            "is_cross_task_shared": bool(n_active_tasks >= 2),
            "r_centroid": round(r_cent, 4),
            "r_median_atom": round(float(r_cat.median().item()), 4),
            "within_geodesic_spread": round(within_d, 4),
            "centroid_tensor": centroid,
        })

    # Re-index families cleanly sorted descending by total energy_sq
    families_unsorted.sort(key=lambda d: (-d["energy_sq"], d["birth_loc_l"], -d["n_atoms"]))
    old_to_new = {f["raw_id"]: new_i for new_i, f in enumerate(families_unsorted)}
    for new_i, f in enumerate(families_unsorted):
        f["family_id"] = new_i

    fam_id_sorted = torch.full_like(fam_id, -1)
    for old_id, new_id in old_to_new.items():
        fam_id_sorted[fam_id == old_id] = new_id

    # Cumulative coverage milestones
    cum_e = 0.0
    n_50, n_80, n_90 = None, None, None
    for idx_f, f in enumerate(families_unsorted, start=1):
        cum_e += f["energy_share"]
        if n_50 is None and cum_e >= 0.50:
            n_50 = idx_f
        if n_80 is None and cum_e >= 0.80:
            n_80 = idx_f
        if n_90 is None and cum_e >= 0.90:
            n_90 = idx_f

    # Role stats per layer
    per_layer_roles = []
    for loc_l in range(L):
        n_act = int(active[loc_l].sum().item())
        n_rt = int((role[loc_l] == 1).sum().item())
        n_nb = int((role[loc_l] == 2).sum().item())
        n_in = int((role[loc_l] == 3).sum().item())
        r_nb = geom_data["r_layers"][loc_l][role[loc_l] == 2]
        r_in = geom_data["r_layers"][loc_l][role[loc_l] == 3]
        r_rt = geom_data["r_layers"][loc_l][role[loc_l] == 1]
        per_layer_roles.append({
            "block": _block_name(net, loc_l),
            "n_active": n_act,
            "n_root": n_rt,
            "n_newborn": n_nb,
            "n_inherited": n_in,
            "energy_newborn_frac": round(float(energy_sq[loc_l][role[loc_l] == 2].sum().item() / max(float(energy_sq[loc_l][active[loc_l]].sum().item()), 1e-12)), 4),
            "r_median_root": round(float(r_rt.median().item()), 4) if r_rt.numel() > 0 else None,
            "r_median_newborn": round(float(r_nb.median().item()), 4) if r_nb.numel() > 0 else None,
            "r_median_inherited": round(float(r_in.median().item()), 4) if r_in.numel() > 0 else None,
            "median_dep_ratio_active": round(float(dep_ratio[loc_l][active[loc_l]].median().item()), 4) if (loc_l > 0 and n_act > 0) else None,
        })

    n_newborn_fams = sum(1 for f in families_unsorted if f["is_newborn_cohort"])
    n_shared_fams = sum(1 for f in families_unsorted if f["is_cross_task_shared"])

    return {
        "r_fam": float(r_fam),
        "d_cont_thresh": round(float(d_cont_thresh), 4),
        "total_families": len(families_unsorted),
        "n_root_families": len(families_unsorted) - n_newborn_fams,
        "n_newborn_families": n_newborn_fams,
        "n_cross_task_shared_families": n_shared_fams,
        "coverage_milestones": {"N_50": n_50, "N_80": n_80, "N_90": n_90},
        "max_single_family_energy_share": round(families_unsorted[0]["energy_share"], 4) if families_unsorted else 0.0,
        "birth_reason_counts": birth_reason_counts,
        "per_layer_roles": per_layer_roles,
        "role_tensor": role,
        "active_tensor": active,
        "fam_id_tensor": fam_id_sorted,
        "families": families_unsorted,
    }


def _offdiag_stats(mat: np.ndarray) -> Dict[str, float]:
    n = mat.shape[0]
    if n < 2:
        return {"median_abs": 0.0, "mean_abs": 0.0, "p90_abs": 0.0, "max_abs": 0.0, "frac_lt_025": 1.0}
    iu = np.triu_indices(n, k=1)
    vals = np.abs(mat[iu])
    return {
        "median_abs": round(float(np.median(vals)), 4),
        "mean_abs": round(float(np.mean(vals)), 4),
        "p90_abs": round(float(np.percentile(vals, 90)), 4),
        "max_abs": round(float(np.max(vals)), 4),
        "frac_lt_025": round(float((vals < 0.25).mean()), 4),
    }


def _matched_random_family_slices(
    families_eval: Sequence[dict],
    active_tensor: torch.Tensor,
    seed: int = 123,
) -> List[Dict[int, List[int]]]:
    """Create size-matched random atom groups per layer from active atoms as a null control."""
    rng = np.random.default_rng(seed)
    L = active_tensor.shape[0]
    active_pools = {l: torch.nonzero(active_tensor[l], as_tuple=False).squeeze(-1).numpy().copy() for l in range(L)}
    # Shuffle each layer once without replacement if enough, else sample without replacement per group
    perm_pools = {l: rng.permutation(active_pools[l]) for l in range(L)}
    offsets = {l: 0 for l in range(L)}
    rand_fams = []
    for f in families_eval:
        d_by_l: Dict[int, List[int]] = {}
        for loc_l, idx_list in f["atoms_by_layer"].items():
            cnt = len(idx_list)
            pool = perm_pools[loc_l]
            off = offsets[loc_l]
            if off + cnt <= len(pool):
                chosen = pool[off : off + cnt]
                offsets[loc_l] = off + cnt
            else:
                chosen = rng.choice(active_pools[loc_l], size=min(cnt, len(active_pools[loc_l])), replace=False)
            d_by_l[loc_l] = [int(x) for x in chosen.tolist()]
        rand_fams.append(d_by_l)
    return rand_fams


@torch.no_grad()
def _compute_activation_corr_for_groups(
    net: JointRWLorentzNetwork,
    groups_by_layer: Sequence[Dict[int, List[int]]],
    val_h: torch.Tensor,
    device: torch.device,
    img_chunk: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute M x M pooled and task-centered Pearson correlation matrices of family token norms on val_b_fp."""
    M = len(groups_by_layer)
    L, T, N_imgs, S_tok, _ = val_h.shape
    N_ctx = N_imgs * S_tok

    # Pre-index which groups exist in each layer
    groups_per_l: List[List[Tuple[int, torch.Tensor]]] = [[] for _ in range(L)]
    for m, g_map in enumerate(groups_by_layer):
        for loc_l, atoms in g_map.items():
            if len(atoms) > 0:
                groups_per_l[loc_l].append((m, torch.tensor(atoms, dtype=torch.long, device=device)))

    d_layers = [F.normalize(net.dicts[l].d_raw.detach().float(), dim=-1, eps=1e-8) for l in range(L)]
    c_layers = [net.dicts[l].c.detach().float() for l in range(L)]

    # Stream over image chunks to accumulate exact 768D family vector norms [M, T, N_ctx] cleanly in < 2 GB VRAM
    norms = torch.zeros((M, T, N_ctx), dtype=torch.float32)
    for p0 in range(0, N_imgs, img_chunk):
        p1 = min(N_imgs, p0 + img_chunk)
        b_cur = p1 - p0
        y_acc = torch.zeros((M, T, b_cur * S_tok, 768), device=device, dtype=torch.float32)
        for loc_l in range(L):
            if not groups_per_l[loc_l]:
                continue
            hb = val_h[loc_l, :, p0:p1].reshape(T, b_cur * S_tok, 768).to(device)
            a_b = net.dicts[loc_l](hb)["a"].float()  # [T, B*197, K]
            d_l = d_layers[loc_l]
            c_l = c_layers[loc_l]
            for m, idx_t in groups_per_l[loc_l]:
                ca_sub = a_b[:, :, idx_t] * c_l[:, None, idx_t]
                y_acc[m].add_(torch.matmul(ca_sub, d_l[idx_t]))
            del hb, a_b
        norms[:, :, p0 * S_tok : p1 * S_tok] = y_acc.norm(dim=-1).cpu()
        del y_acc

    # 1) Pooled Pearson correlation across T * N_ctx tokens
    X_pool = norms.reshape(M, T * N_ctx)
    X_pool = X_pool - X_pool.mean(dim=1, keepdim=True)
    X_pool = X_pool / X_pool.norm(dim=1, keepdim=True).clamp_min(1e-8)
    corr_pooled = (X_pool @ X_pool.T).numpy()

    # 2) Task-centered Pearson correlation (removes domain-level task firing offsets!)
    X_tc = norms - norms.mean(dim=2, keepdim=True)
    X_tc = X_tc.reshape(M, T * N_ctx)
    X_tc = X_tc / X_tc.norm(dim=1, keepdim=True).clamp_min(1e-8)
    corr_tc = (X_tc @ X_tc.T).numpy()
    return corr_pooled, corr_tc


@torch.no_grad()
def _compute_write_subspace_cosine(
    geom_data: Dict[str, object],
    atom_metrics: Dict[str, object],
    groups_by_layer: Sequence[Dict[int, List[int]]],
    device: torch.device,
) -> np.ndarray:
    """Compute M x M weighted 768D write-subspace overlap ||W_m^T W_n||_F / (||W_m||_F ||W_n||_F)."""
    M = len(groups_by_layer)
    L = len(geom_data["d_layers"])
    grams = []
    frob_norms = []
    for g_map in groups_by_layer:
        parts = []
        for loc_l in range(L):
            atoms = g_map.get(loc_l, [])
            if not atoms:
                continue
            idx_t = torch.tensor(atoms, dtype=torch.long)
            w_row = torch.sqrt(atom_metrics["energy_sq"][loc_l][idx_t].clamp_min(1e-12)).unsqueeze(-1)
            parts.append((w_row * geom_data["d_layers"][loc_l][idx_t]).to(device))
        W_m = torch.cat(parts, dim=0)  # [N_m, 768]
        G_m = W_m.T @ W_m              # [768, 768]
        fn = float(torch.linalg.matrix_norm(G_m).item())
        grams.append(G_m)
        frob_norms.append(max(fn, 1e-12))

    # Note: tr(G_m G_n) = ||W_m W_n^T||_F^2 -> cosine of Gram operators = sqrt(<G_m, G_n>_F) / (||W_m||^2 ...)
    # Equivalently normalized HS inner product <G_m, G_n>_F / (||G_m||_F ||G_n||_F) in [0, 1]
    cos_mat = np.eye(M, dtype=np.float32)
    flat_G = torch.stack([g.reshape(-1) for g in grams], dim=0)  # [M, 768*768]
    flat_G = flat_G / flat_G.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cos_mat = (flat_G @ flat_G.T).clamp(0.0, 1.0).cpu().numpy()
    return cos_mat


@torch.no_grad()
def run_real_clip_family_ablations(
    net: JointRWLorentzNetwork,
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    val_preprocess,
    families: Sequence[dict],
    abl_fam_indices: Sequence[int],
    device: torch.device,
    bs: int = 128,
) -> Dict[str, object]:
    """Run exact real CLIP Dev forward passes (6,189 imgs) ablating each selected family independently."""
    dev_pack = build_full_dev_hb4(wrapper, heads, val_preprocess, device)
    v = wrapper.visual
    blocks = wrapper.block_indices
    glob_to_loc = {glob_l: loc_l for loc_l, glob_l in enumerate(net.layer_indices)}

    d_layers = [F.normalize(net.dicts[l].d_raw.detach().float(), dim=-1, eps=1e-8) for l in range(len(net.dicts))]
    e_layers = [net.dicts[l].effective_read_vectors().detach() for l in range(len(net.dicts))]

    def _eval_with_zero_masks(zero_masks_by_loc: List[torch.Tensor]) -> Tuple[Dict[str, float], List[torch.Tensor]]:
        accs = {}
        logits_by_task = []
        for t_idx, task in enumerate(TASKS_3):
            s0, s1 = dev_pack["slices"][t_idx]
            hb4_t = dev_pack["hb4_all"][:, s0:s1]
            lbl_t = dev_pack["lbl_list"][t_idx]
            head_t = dev_pack["heads"][t_idx]
            N = int(lbl_t.numel())
            corr = 0
            lg_chunks = []
            for p0 in range(0, N, bs):
                p1 = min(N, p0 + bs)
                x = hb4_t[:, p0:p1].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                    for l, blk_idx in enumerate(blocks):
                        blk = v.transformer.resblocks[blk_idx]
                        mlp = blk.mlp
                        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                        h_l = blk.ln_2(x)
                        if l in glob_to_loc:
                            loc_l = glob_to_loc[l]
                            y_base = blk.ls_2(mlp(h_l))
                            B_now = h_l.shape[1]
                            ht = h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                            with torch.amp.autocast(device_type=device.type, enabled=False):
                                dl = net.dicts[loc_l]
                                h_f = (ht.float() - dl.h_mean) / dl.h_rms.clamp_min(1e-6)
                                u = torch.matmul(h_f, e_layers[loc_l].T) + dl.b_enc.unsqueeze(0)
                                a = native_gelu(u) * (u > dl.theta).float()
                                c_t = dl.c[t_idx] * zero_masks_by_loc[loc_l]
                                dF_hat = torch.matmul(a * c_t.unsqueeze(0), d_layers[loc_l]) + dl.beta_dec[t_idx].unsqueeze(0)
                                dF_hat = dF_hat.view(B_now, 197, 768).permute(1, 0, 2)
                                x = (x.float() + y_base.float() + dF_hat).to(torch.bfloat16)
                        else:
                            x = x + blk.ls_2(mlp(h_l))
                    xf = x.permute(1, 0, 2)
                    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                    xf = v.ln_post(xf)
                    if v.proj is not None:
                        xf = xf @ v.proj
                lg = head_t(xf.float())
                lg_chunks.append(lg.cpu())
                corr += int((lg.argmax(dim=-1) == lbl_t[p0:p1]).sum().item())
            accs[task] = 100.0 * corr / float(N)
            logits_by_task.append(torch.cat(lg_chunks, dim=0))
        accs["macro"] = sum(accs.values()) / float(len(TASKS_3))
        return accs, logits_by_task

    ones_masks = [torch.ones(net.dicts[l].K, device=device, dtype=torch.float32) for l in range(len(net.dicts))]
    acc_base, logits_base = _eval_with_zero_masks(ones_masks)
    log_p_base = [F.log_softmax(lg, dim=-1) for lg in logits_base]
    p_base = [lpb.exp() for lpb in log_p_base]

    ablation_rows = []
    shift_vecs = []
    for fid in abl_fam_indices:
        fam = families[fid]
        masks = [m.clone() for m in ones_masks]
        for loc_l, atom_list in fam["atoms_by_layer"].items():
            if atom_list:
                masks[loc_l][torch.tensor(atom_list, dtype=torch.long, device=device)] = 0.0
        acc_abl, logits_abl = _eval_with_zero_masks(masks)

        kl_by_t = {}
        dacc_by_t = {}
        task_parts = []
        for t_idx, task in enumerate(TASKS_3):
            log_q = F.log_softmax(logits_abl[t_idx], dim=-1)
            kl_t = float((p_base[t_idx] * (log_p_base[t_idx] - log_q)).sum(dim=-1).mean().item())
            kl_by_t[task] = round(kl_t, 5)
            dacc_by_t[task] = round(acc_abl[task] - acc_base[task], 3)
            # Normalize logit shift by sqrt(N_t * C_t) so all 3 tasks weigh equally in cosine geometry
            dl_t = (logits_abl[t_idx] - logits_base[t_idx]).reshape(-1)
            dl_t = dl_t / math.sqrt(float(dl_t.numel()))
            task_parts.append(dl_t)

        shift_vecs.append(torch.cat(task_parts, dim=0))
        ablation_rows.append({
            "family_id": fid,
            "birth_block": fam["birth_block"],
            "max_block": fam["max_block"],
            "n_atoms": fam["n_atoms"],
            "energy_share": round(fam["energy_share"], 4),
            "is_newborn_cohort": fam["is_newborn_cohort"],
            "task_shares": fam["task_shares"],
            "delta_acc_pp": {**dacc_by_t, "macro": round(acc_abl["macro"] - acc_base["macro"], 3)},
            "kl_div": {**kl_by_t, "mean": round(sum(kl_by_t.values()) / float(len(TASKS_3)), 5)},
        })

    S_mat = torch.stack(shift_vecs, dim=0)
    S_norm = S_mat / S_mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    logit_cos_mat = (S_norm @ S_norm.T).numpy()

    return {
        "n_dev_images": dev_pack["n_per_task"],
        "base_replaced_acc_pp": {k: round(v, 3) for k, v in acc_base.items()},
        "ablated_families": ablation_rows,
        "logit_shift_cos_matrix": np.round(logit_cos_mat, 4).tolist(),
        "logit_shift_cos_stats": _offdiag_stats(logit_cos_mat),
    }


def make_figure(
    out_png: str,
    net: JointRWLorentzNetwork,
    fam_res: dict,
    scan_rows: List[dict],
    proof_res: dict,
    abl_res: dict,
):
    """Create crisp 4-panel publication PNG summarizing 8-layer families, birth preservation & independence proofs."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5), dpi=300)
    fig.subplots_adjust(hspace=0.33, wspace=0.25, top=0.91, bottom=0.07, left=0.06, right=0.97)

    blocks = [row["block"] for row in fam_res["per_layer_roles"]]
    x_l = np.arange(len(blocks))

    # Panel A: 8-Layer Role Breakdown (Root vs Newborn vs Inherited) + Top Unified Cross-Layer Families
    ax1 = axes[0, 0]
    n_rt = np.array([row["n_root"] for row in fam_res["per_layer_roles"]], dtype=float)
    n_nb = np.array([row["n_newborn"] for row in fam_res["per_layer_roles"]], dtype=float)
    n_in = np.array([row["n_inherited"] for row in fam_res["per_layer_roles"]], dtype=float)
    ax1.bar(x_l, n_rt, color="#2b5c8f", label="L0 Root Atoms")
    ax1.bar(x_l, n_in, bottom=n_rt, color="#6aaed6", label="Inherited along Causal Flow")
    ax1.bar(x_l, n_nb, bottom=n_rt + n_in, color="#e66101", label="Newborn (Preserved Births)")
    ax1.set_xticks(x_l)
    ax1.set_xticklabels(blocks)
    ax1.set_ylabel("Active RW Atoms per Layer")
    ax1.set_title(
        f"A. 8-Layer Depth Roles: Inherited vs Preserved Newborn Atoms\n"
        f"Total Unified Families={fam_res['total_families']} (Roots={fam_res['n_root_families']}, "
        f"Newborns={fam_res['n_newborn_families']}, Cross-Task={fam_res['n_cross_task_shared_families']})"
    )
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Geodesic Radius Hierarchy + Radius Stability Sweep
    ax2 = axes[0, 1]
    r_in = [row["r_median_inherited"] if row["r_median_inherited"] is not None else np.nan for row in fam_res["per_layer_roles"]]
    r_nb = [row["r_median_newborn"] if row["r_median_newborn"] is not None else np.nan for row in fam_res["per_layer_roles"]]
    ax2.plot(x_l, r_in, marker="o", linewidth=2.0, color="#2b5c8f", label="Inherited Median r_H")
    ax2.plot(x_l, r_nb, marker="s", linewidth=2.0, color="#e66101", label="Newborn Median r_H")
    ax2.axhline(
        proof_res["newborn_to_root_centroid_geod"]["median"],
        color="#1b7837", linestyle="--", linewidth=1.4,
        label=f"Newborn->Root Sep ({proof_res['newborn_to_root_centroid_geod']['median']:.2f}) vs Within ({proof_res['within_spread_median']:.2f})"
    )
    ax2.set_xticks(x_l)
    ax2.set_xticklabels(blocks)
    ax2.set_ylim(0.60, 1.56)
    ax2.set_ylabel("Lorentz Geodesic Scale")
    ax2.set_title(
        f"B. Hyperbolic Geometry Separation & R_fam Robustness\n"
        f"Between/Within Ratio = {proof_res['between_over_within_ratio']:.2f}x | "
        f"N80 across R_fam={[r['N_80'] for r in scan_rows]}"
    )
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.45), frameon=True, framealpha=0.95)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Inset showing R_fam sweep cleanly separated from the legend
    ax2_in = ax2.inset_axes([0.56, 0.14, 0.41, 0.42])
    rs = [r["r_fam"] for r in scan_rows]
    ax2_in.plot(rs, [r["N_80"] for r in scan_rows], marker="o", color="#4d4d4d", linewidth=1.5, label="N_80")
    ax2_in.plot(rs, [r["N_50"] for r in scan_rows], marker="^", color="#984ea3", linewidth=1.5, label="N_50")
    ax2_in.axvline(fam_res["r_fam"], color="#e66101", linestyle=":", linewidth=1.2)
    ax2_in.set_title("R_fam Sensitivity", fontsize=8)
    ax2_in.tick_params(labelsize=7)
    ax2_in.legend(fontsize=7, loc="upper right")
    ax2_in.grid(True, alpha=0.3)

    # Panel C: Task-Centered Activation Correlation Matrix vs Causal Logit-Shift Cosine
    ax3 = axes[1, 0]
    corr_tc = np.abs(np.array(proof_res["task_centered_corr_matrix"]))
    np.fill_diagonal(corr_tc, np.nan)
    im = ax3.imshow(corr_tc, cmap="YlOrRd", vmin=0.0, vmax=0.75, aspect="auto")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("|Task-Centered Pearson r|")
    tc_s = proof_res["task_centered_corr_stats"]
    rn_s = proof_res["random_null_task_centered_corr_stats"]
    ws_s = proof_res["write_subspace_cos_stats"]
    ws_rn = proof_res["random_null_write_subspace_cos_stats"]
    ax3.set_title(
        f"C. Top-{corr_tc.shape[0]} Held-Out Independence (Task-Centered |r|)\n"
        f"Act |r| med={tc_s['median_abs']:.3f} (<0.25: {100*tc_s['frac_lt_025']:.1f}% | Null={rn_s['median_abs']:.3f}) | "
        f"Write cos={ws_s['median_abs']:.3f} (Null={ws_rn['median_abs']:.3f})"
    )
    ax3.set_xlabel("Core Unified Family Rank (F0..)")
    ax3.set_ylabel("Core Unified Family Rank (F0..)")

    # Panel D: Real CLIP Dev Selective Ablations (Top-12 Root & Newborn Families)
    ax4 = axes[1, 1]
    rows = abl_res["ablated_families"]
    y_pos = np.arange(len(rows))
    k_dtd = np.array([r["kl_div"]["DTD"] for r in rows])
    k_car = np.array([r["kl_div"]["Cars"] for r in rows])
    k_mni = np.array([r["kl_div"]["MNIST"] for r in rows])
    h = 0.25
    ax4.barh(y_pos - h, k_dtd, height=h, color="#1b9e77", label="DTD KL")
    ax4.barh(y_pos, k_car, height=h, color="#d95f02", label="Cars KL")
    ax4.barh(y_pos + h, k_mni, height=h, color="#7570b3", label="MNIST KL")
    ylabels = [
        f"F{r['family_id']} ({r['birth_block']}->{r['max_block']}{'*' if r['is_newborn_cohort'] else ''})"
        for r in rows
    ]
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(ylabels)
    ax4.invert_yaxis()
    ax4.set_xlabel("Real CLIP Dev KL(Base || Family Ablated)")
    lcos = abl_res["logit_shift_cos_stats"]
    ax4.set_title(
        f"D. Real CLIP Dev Selective Ablations (* = Newborn Family)\n"
        f"12x12 Causal Logit-Shift |cos| med={lcos['median_abs']:.3f}, <0.25={100*lcos['frac_lt_025']:.1f}%"
    )
    ax4.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax4.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "MHRON 6.0 Complete 8-Layer (B5–B12) Unified Capability Families & Independence Proof",
        fontsize=13.5, fontweight="bold", y=0.97,
    )
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--r_fam", type=float, default=0.55)
    parser.add_argument("--r_scan", type=str, default="0.35,0.45,0.55,0.65,0.75")
    parser.add_argument("--top_m_eval", type=int, default=24)
    parser.add_argument("--top_k_abl", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf32_state = disable_tf32()

    net, _, ckpt = _load_joint_ckpt(args.ckpt, device)
    L = len(net.dicts)
    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    experts = load_phase0_experts(device=device)
    probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, experts, device=device)
    splits = build_disjoint_fp_splits(
        wrapper, probe, experts, device=device,
        n_per_task=64, batch_imgs=24, seed=args.seed, layer_indices=net.layer_indices,
    )

    print(f"[Extract] Loaded L={L} layers={[ _block_name(net, l) for l in range(L) ]}, K={net.dicts[0].K}", flush=True)
    atom_metrics = collect_heldout_atom_metrics(net, wrapper, probe, experts, splits, device=device)
    geom_data = compute_hyperbolic_coords_and_flows(net, device=device)

    # 1) Radius sensitivity sweep
    r_values = [float(x) for x in args.r_scan.split(",") if x.strip()]
    scan_rows = []
    main_fam_res = None
    for rv in r_values:
        fr = extract_birth_preserving_families(net, atom_metrics, geom_data, r_fam=rv, device=device)
        scan_rows.append({
            "r_fam": rv,
            "total_families": fr["total_families"],
            "n_root_families": fr["n_root_families"],
            "n_newborn_families": fr["n_newborn_families"],
            "n_cross_task_shared": fr["n_cross_task_shared_families"],
            "N_50": fr["coverage_milestones"]["N_50"],
            "N_80": fr["coverage_milestones"]["N_80"],
            "N_90": fr["coverage_milestones"]["N_90"],
            "max_share": fr["max_single_family_energy_share"],
        })
        if abs(rv - args.r_fam) < 1e-6:
            main_fam_res = fr
    if main_fam_res is None:
        main_fam_res = extract_birth_preserving_families(net, atom_metrics, geom_data, r_fam=args.r_fam, device=device)

    families = main_fam_res["families"]
    M_eval = min(args.top_m_eval, len(families))
    eval_fams = families[:M_eval]
    eval_groups = [f["atoms_by_layer"] for f in eval_fams]
    rand_groups = _matched_random_family_slices(eval_fams, main_fam_res["active_tensor"], seed=args.seed + 7)

    # 2) Quantitative Proofs 1, 2, 3
    val_h = splits["val_b_fp"]["h_ln2_layers"]
    corr_pool, corr_tc = _compute_activation_corr_for_groups(net, eval_groups, val_h, device=device)
    _, corr_tc_null = _compute_activation_corr_for_groups(net, rand_groups, val_h, device=device)
    w_cos = _compute_write_subspace_cosine(geom_data, atom_metrics, eval_groups, device=device)
    w_cos_null = _compute_write_subspace_cosine(geom_data, atom_metrics, rand_groups, device=device)

    # Centroid geometry distances
    kappa_G = float(geom_data["kappa_G"])
    cents = torch.stack([f["centroid_tensor"] for f in eval_fams], dim=0).to(device)
    if M_eval >= 2:
        d_c_rows = []
        for i in range(M_eval):
            d_c_rows.append((kappa_G * _one_to_many_mh_dist(cents[i], cents)).cpu().numpy())
        cent_dist = np.stack(d_c_rows, axis=0)
        iu = np.triu_indices(M_eval, k=1)
        between_med = float(np.median(cent_dist[iu]))
    else:
        between_med = 0.0
    within_med = float(np.median([f["within_geodesic_spread"] for f in eval_fams])) if eval_fams else 0.0

    # Newborn centroid separation from nearest L0 root centroid
    root_cents = [f["centroid_tensor"] for f in families if not f["is_newborn_cohort"]]
    nb_cents = [f["centroid_tensor"] for f in families if f["is_newborn_cohort"]]
    nb_to_root_dists = []
    if root_cents and nb_cents:
        rc_t = torch.stack(root_cents, dim=0).to(device)
        for nbc in nb_cents:
            d_r = (kappa_G * _one_to_many_mh_dist(nbc.to(device), rc_t)).min().item()
            nb_to_root_dists.append(float(d_r))

    proof_res = {
        "m_eval": M_eval,
        "pooled_corr_stats": _offdiag_stats(corr_pool),
        "task_centered_corr_stats": _offdiag_stats(corr_tc),
        "random_null_task_centered_corr_stats": _offdiag_stats(corr_tc_null),
        "task_centered_corr_matrix": np.round(corr_tc, 4).tolist(),
        "write_subspace_cos_stats": _offdiag_stats(w_cos),
        "random_null_write_subspace_cos_stats": _offdiag_stats(w_cos_null),
        "write_subspace_cos_matrix": np.round(w_cos, 4).tolist(),
        "within_spread_median": round(within_med, 4),
        "between_centroid_median": round(between_med, 4),
        "between_over_within_ratio": round(between_med / max(within_med, 1e-6), 3),
        "newborn_to_root_centroid_geod": {
            "count": len(nb_to_root_dists),
            "median": round(float(np.median(nb_to_root_dists)), 4) if nb_to_root_dists else 0.0,
            "p10": round(float(np.percentile(nb_to_root_dists, 10)), 4) if nb_to_root_dists else 0.0,
        },
    }

    # Free probe & GPU caches before full 6,189-image real CLIP Dev ablations
    geom_data.pop("z_layers_gpu", None)
    del splits, probe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3) Proof 4: Real CLIP Dev selective ablations (Top-8 overall + up to 4 top newborn families)
    k_total = min(args.top_k_abl, len(families))
    abl_ids = list(range(min(8, k_total)))
    nb_cands = [f["family_id"] for f in families if f["is_newborn_cohort"] and f["family_id"] not in abl_ids]
    abl_ids.extend(nb_cands[: max(0, k_total - len(abl_ids))])
    for f in families:
        if len(abl_ids) >= k_total:
            break
        if f["family_id"] not in abl_ids:
            abl_ids.append(f["family_id"])
    abl_res = run_real_clip_family_ablations(
        net, wrapper, heads, enc.val_preprocess, families, abl_ids, device=device, bs=64
    )

    # Prepare clean JSON report (drop heavyweight tensor fields)
    clean_families = []
    for f in families[:60]:
        cf = {k: v for k, v in f.items() if k not in ("centroid_tensor", "atoms_by_layer")}
        cf["layer_atom_counts"] = {_block_name(net, l): len(v) for l, v in f["atoms_by_layer"].items()}
        clean_families.append(cf)

    out_png = os.path.join(args.out_dir, "mhron60_8layer_families_and_independence.png")
    fam_summary_for_json = {
        k: v for k, v in main_fam_res.items() if k not in ("role_tensor", "active_tensor", "fam_id_tensor", "families")
    }
    make_figure(out_png, net, fam_summary_for_json, scan_rows, proof_res, abl_res)

    report = {
        "ckpt": args.ckpt,
        "ckpt_sha256": sha256_file(args.ckpt),
        "git_commit": get_git_commit(),
        "tf32_state": tf32_state,
        "layers": [_block_name(net, l) for l in range(L)],
        "K_per_layer": int(net.dicts[0].K),
        "r_fam": float(args.r_fam),
        "r_scan": scan_rows,
        "family_extraction": fam_summary_for_json,
        "top_families": clean_families,
        "independence_proofs": proof_res,
        "real_clip_ablations": abl_res,
        "out_png": out_png,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = os.path.join(args.out_dir, "families_8layer_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[Families 8L] total={fam_summary_for_json['total_families']} "
        f"(root={fam_summary_for_json['n_root_families']}, newborn={fam_summary_for_json['n_newborn_families']}, "
        f"shared={fam_summary_for_json['n_cross_task_shared_families']}) | "
        f"N50={fam_summary_for_json['coverage_milestones']['N_50']} "
        f"N80={fam_summary_for_json['coverage_milestones']['N_80']} "
        f"N90={fam_summary_for_json['coverage_milestones']['N_90']} | "
        f"tc_r_med={proof_res['task_centered_corr_stats']['median_abs']} (null={proof_res['random_null_task_centered_corr_stats']['median_abs']}) | "
        f"w_cos_med={proof_res['write_subspace_cos_stats']['median_abs']} (null={proof_res['random_null_write_subspace_cos_stats']['median_abs']}) | "
        f"logit_cos_med={abl_res['logit_shift_cos_stats']['median_abs']} | elapsed={report['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
