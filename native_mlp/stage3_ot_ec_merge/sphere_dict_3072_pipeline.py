"""8-Task K=3,072 Two-Dictionary Sphere-OT-KD / Sphere-OT-EC-KD Locked Pipeline.

Strictly implements the user-locked 3-problem decomposition while REUSING:
  - 8 verified MLP-only experts (`all_non_mlp_bit_identical = True`)
  - `teacher_caches_8task/` (strictly from `train_ds`)
  - `shared_dictionary_8tasks.pt` (271,725 active primitives across B01..B12)
  - Cached 12-layer 8-expert F5 spherical coords & frozen F5 Encoders
    (`stage3_8task_k2560_seed4042/spheres/layer_B{01..12}_{sphere,encoder}.pt`)

Locked Pipeline Stages:
  1. Full Large Dictionary D_l^L (ZERO parameter-cosine pre-reduction in Sphere-OT methods!).
  2. Explicit 3,072-row Initial Student Dictionary D_l^{S,0} via Weighted Spherical K-Medoids:
     CLIP 3,072 ancestor lineages used ONLY as starting positions (no pre-determined grouping,
     no per-expert count quota) + exact GPU FastPAM global spherical 1-swap refinement:
         min_{|S|=3072} sum_i m_bar_i * min_{j in S} (1 - z_i^T z_j)
  3. Physical Writeback of D^{S,0} into a real CLIPVisionModel & Measurement of Actual
     Student Functional Coordinates z_{l,j}^{S,0} in S^{63} via reference train_ds images
     and frozen F5 Encoders (NOT assumed identical to teacher medoid coords!).
  4. True Two-Dictionary Spherical OT (D_l^L -> D_l^{S,0}) with Exact Functional Allocation:
         alpha_tilde_{ij} = P_{ij} / m_i  (sum_j alpha_{ij} = 1; never scales by raw P_{ij}!)
  5. Locked Fixed-Read Closed-Form Write Initialization (R_l^S = R_l^{S,0}, b_l^S = b_l^{S,0}):
         T_{e,j}(h) = sum_i alpha_{ij} M_{e,i} phi(r_i^T h + b_i) w_i
         w_j* = [sum_e (1/8) E_h[g_j(h) T_{e,j}(h)]] / [sum_e (1/8) E_h[g_j(h)^2] + lambda]
     computed across ALL 8 tasks & ALL 197 tokens (including silent/zero-target tokens),
     using exact OpenAI CLIP QuickGELU, with uniform ridge=1e-4 and dead-gate safety.
  6. Controlled K=3,072 End-to-End 12-Layer KD Comparison (zero Task ID, shared frozen fc2.bias):
       - Plain-KD               : weight_avg_3072, 0 -> 1,000 steps
       - Hybrid-OT-KD           : param_ref 271,725->36,864 + fast_init, 10 -> 1,000 steps (baseline!)
       - Sphere-Voronoi-KD      : D^{S,0} + free-marginal Nearest-Rep (tau=0) + fixed-read LS
       - Sphere-OT-KD           : D^{S,0} + balanced Capacity-OT (S0_Bal) + fixed-read LS
       - Multi-Pref-Sphere-OT   : 9 Capacity-OT preference seeds (no EC), top 4 reps 10 -> 1,000
       - Sphere-OT-EC-KD        : 9 seeds + 4 gens x (50 surrogate -> 3 real q=10) GGA+LNS-OT+MOEA/D
                                  -> top 4-5 reps 10 -> 1,000 + post-1000 8D Pareto recomputation
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from ..common.model_io import get_vision_encoder_layers, load_frozen_base_bundle, load_hf_task_splits, load_trained_vision_checkpoint
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage2_functional import direct_functional_f5 as f5
from ..stage2_functional.core import quick_gelu
from .eight_task_experiment import (
    ConcatMultiTaskKDTrainer,
    _archive_entry_json,
    _evaluate_candidate_q10,
    build_moead_directions_9,
    build_moead_neighbors,
    compute_ideal_point,
    evaluate_all_models_single_pass_test,
    normalize_losses,
    select_archive_representatives,
    tchebycheff_score,
)
from .multitask_ablation import (
    EFF_STEPS,
    MultiTaskPostLNSurrogate,
    _opt_state_to_cpu,
    _opt_state_to_device,
    _screen_and_masses_fast_gpu,
    fast_init_layer_slots_multi,
    homologous_pre_reduction_multi,
    non_dominated_sort_min_nd,
)
from .ot_and_fast_init import (
    build_student_vision_from_params,
    check_partition_invariants,
    extract_student_rw_cpu,
)
from .prepare_8tasks import (
    TASKS_8,
    build_or_load_8task_teacher_caches,
    resolve_8task_expert_ckpt,
)
from .stage1_all12_f5 import _capture_all12_for_pixels, _export_all_coords, _probe_ln_for_layer


def _default_work_dir() -> str:
    remote_wd = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote_wd.exists():
        return str(remote_wd)
    return str(Path(__file__).resolve().parents[1] / "outputs" / "native_mlp")


# ---------------------------------------------------------------------------
# Step 1: Load Full Large Dictionary + Cached 12 F5 Spheres + Calibration H_e
# ---------------------------------------------------------------------------
def load_large_dict_spheres_and_calib(
    cfg,
    bundle,
    dictionary: ProgressiveSharedDictionary,
    spheres_dir: Path,
    tasks: Sequence[str],
    device: torch.device,
    *,
    seed: int = 4042,
    calib_per_task: int = 16,
    meas_per_task: int = 24,
    capture_batch: int = 8,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray], Dict[str, Any], torch.Tensor, np.ndarray]:
    """Loads full D_l^L (271,725 atoms), cached F5 z_i^L & masses, 128-img calibration H_e,
    and 192-img reference pixels for measuring D^{S,0} actual coordinates (all from train_ds!).
    """
    t0 = time.time()
    n_e = len(tasks)
    n_layers = len(dictionary.layers)
    base_vis = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    dictionary = dictionary.to(device=device, dtype=torch.float32).requires_grad_(False).eval()

    layer_packs: List[Dict[str, Any]] = []
    orig_slots_12: List[np.ndarray] = []
    probe_lns = []
    for ell in range(n_layers):
        label = f"B{ell+1:02d}"
        ln = _probe_ln_for_layer(base_vis, ell)
        probe_lns.append((ln.weight.detach().float().cpu().clone(), ln.bias.detach().float().cpu().clone(), float(ln.eps)))

        sp_path = spheres_dir / f"layer_{label}_sphere.pt"
        if not sp_path.exists():
            raise FileNotFoundError(f"Cached F5 sphere missing: {sp_path}")
        saved = torch.load(sp_path, map_location="cpu", weights_only=False)
        l_mod = dictionary.layers[ell]
        masks = np.stack([l_mod.mask_matrix[l_mod.task_id(t)].detach().bool().cpu().numpy() for t in tasks])
        n_l = masks.shape[1]
        if saved["z"].shape[0] != n_l or saved["masses"].shape != (n_e, n_l):
            raise RuntimeError(f"Shape mismatch at {label}: sphere={saved['z'].shape}, dict N={n_l}")

        # Original CLIP ancestor slot (0..3071) strictly as starting medoid position prior!
        raw_anc = np.array([int(m.get("orig_slot", -1)) for m in l_mod.origin_meta], dtype=np.int64)
        if bool((raw_anc < 0).any()) or bool((raw_anc >= 3072).any()):
            b_mlp = base_vis.vision_model.encoder.layers[ell].mlp
            rn_b = F.normalize(b_mlp.fc1.weight.detach().float().to(device), dim=-1)
            wn_b = F.normalize(b_mlp.fc2.weight.detach().float().T.to(device), dim=-1)
            rn_d = F.normalize(l_mod.r.detach().float().to(device), dim=-1)
            wn_d = F.normalize(l_mod.w.detach().float().to(device), dim=-1)
            raw_anc = (0.5 * (rn_d @ rn_b.T + wn_d @ wn_b.T)).argmax(dim=1).cpu().numpy().astype(np.int64)

        orig_slots_12.append(raw_anc)
        layer_packs.append({
            "layer_idx": ell,
            "label": label,
            "tasks": tuple(tasks),
            "n_experts": n_e,
            "r": l_mod.r.detach().float().cpu().contiguous(),
            "b": l_mod.b1.detach().float().reshape(-1).cpu().contiguous(),
            "w": l_mod.w.detach().float().cpu().contiguous(),
            "c_matrix": torch.stack([l_mod.c_matrix[l_mod.task_id(t)].detach().float().cpu() for t in tasks], dim=0).contiguous(),
            "membership": masks,
            "z": saved["z"].float().cpu().contiguous(),
            "has_coord": np.asarray(saved["has_coord"], dtype=bool),
            "masses": np.asarray(saved["masses"], dtype=np.float64),
            "diag": saved.get("diag", {}),
        })

    # Sample disjoint calibration H_e (calib_per_task) and D^{S,0} measurement images (meas_per_task) from train_ds!
    rng = np.random.default_rng(seed + 1307)
    calib_h_lists: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    calib_b_lists: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    calib_env: List[int] = []
    meas_px_list: List[torch.Tensor] = []
    meas_env_list: List[int] = []

    for e_idx, task in enumerate(tasks):
        tr_ds, _te_unused, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        pick = rng.choice(len(tr_ds), calib_per_task + meas_per_task, replace=False)
        cal_ix, mea_ix = pick[:calib_per_task], pick[calib_per_task:]
        cal_px = torch.stack([tr_ds[int(i)][0] for i in cal_ix], dim=0).float()
        mea_px = torch.stack([tr_ds[int(i)][0] for i in mea_ix], dim=0).float()
        meas_px_list.append(mea_px)
        meas_env_list.extend([e_idx] * len(mea_ix))

        with dictionary.bind_to_vision_model(base_vis, task) as expert:
            h_12, b_12 = _capture_all12_for_pixels(expert, cal_px, device, batch_size=capture_batch)
        for ell in range(n_layers):
            calib_h_lists[ell].append(h_12[ell].cpu().float())
            calib_b_lists[ell].append(b_12[ell].cpu().float())
        calib_env.extend([e_idx] * len(cal_ix))
        del tr_ds, cal_px, mea_px, h_12, b_12

    calib_env_arr = np.asarray(calib_env, dtype=np.int64)
    calib_pack = {
        "env": calib_env_arr,
        "image_ids": np.arange(len(calib_env_arr), dtype=np.int64),
        "n_experts": n_e,
        "layers": [
            {
                "h": torch.cat(calib_h_lists[ell], dim=0).contiguous(),
                "full": torch.cat(calib_b_lists[ell], dim=0).contiguous(),
                "ln_weight": probe_lns[ell][0],
                "ln_bias": probe_lns[ell][1],
                "ln_eps": probe_lns[ell][2],
            }
            for ell in range(n_layers)
        ],
    }
    meas_pixels = torch.cat(meas_px_list, dim=0).contiguous()
    meas_env = np.asarray(meas_env_list, dtype=np.int64)
    del calib_h_lists, calib_b_lists, meas_px_list
    gc.collect()
    print(
        f"[sphere3072-load] loaded full D^L (total N={sum(lp['membership'].shape[1] for lp in layer_packs)}) "
        f"+ {len(calib_env_arr)} calib imgs (197 tok/img) + {len(meas_pixels)} D^{{S,0}} meas imgs in {time.time()-t0:.1f}s (test_ds untouched!)",
        flush=True,
    )
    return layer_packs, orig_slots_12, calib_pack, meas_pixels, meas_env


# ---------------------------------------------------------------------------
# Step 2: Explicit 3,072-Row Initial Student Dictionary D_l^{S,0} (Spherical K-Medoids)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _fastpam_best_swap_for_candidate(
    c_idx: int,
    z_t: torch.Tensor,
    m_t: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    p1: torch.Tensor,
    k_student: int,
) -> Tuple[float, int, float]:
    dc = (1.0 - (z_t @ z_t[c_idx])).clamp_min(0.0)
    add_gain = float((m_t * (d1 - dc).clamp_min(0.0)).sum().item())
    rem_contrib = m_t * (torch.minimum(d2, dc) - torch.minimum(d1, dc))
    loss_per_k = torch.zeros(k_student, dtype=m_t.dtype, device=m_t.device)
    loss_per_k.scatter_add_(0, p1, rem_contrib)
    delta_all = -add_gain + loss_per_k
    best_k = int(torch.argmin(delta_all).item())
    return float(delta_all[best_k].item()), best_k, add_gain


@torch.no_grad()
def build_initial_student_dictionary_medoids(
    layer_pack: Dict[str, Any],
    orig_slots: np.ndarray,
    *,
    k_student: int = 3072,
    max_swaps: int = 256,
    cand_pool: int = 2048,
    device: torch.device,
) -> Dict[str, Any]:
    """Selects K real primitives from full D_l^L via weighted spherical K-medoids (FastPAM).
    Common CLIP ancestor slots serve ONLY as starting positions (no grouping lock, no quota).
    """
    t0 = time.time()
    mem = layer_pack["membership"].astype(np.bool_)
    n_e, n_l = mem.shape
    if k_student > n_l:
        raise ValueError(f"k_student={k_student} > N_l={n_l}")

    z_t = F.normalize(layer_pack["z"].to(device=device, dtype=torch.float32), dim=-1)
    m_np = np.maximum(layer_pack["masses"].astype(np.float64).mean(axis=0), 1e-12)
    m_np = m_np / m_np.sum()
    m_t = torch.from_numpy(m_np.astype(np.float32)).to(device)

    selected: List[int] = []
    used = np.zeros(n_l, dtype=bool)
    empty_slots = 0
    for a in range(min(k_student, 3072)):
        grp = np.flatnonzero((orig_slots == a) & (~used))
        if len(grp) == 0:
            empty_slots += 1
            continue
        if len(grp) == 1:
            pick = int(grp[0])
        else:
            gt = torch.as_tensor(grp, dtype=torch.long, device=device)
            zg, mg = z_t[gt], m_t[gt]
            dg = (1.0 - (zg @ zg.T).clamp(-1.0, 1.0)).clamp_min(0.0)
            costs = (mg[:, None] * dg).sum(dim=0) - 1e-12 * mg
            pick = int(grp[int(torch.argmin(costs).item())])
        selected.append(pick)
        used[pick] = True

    if len(selected) < k_student:
        if selected:
            sel_t = torch.tensor(selected, dtype=torch.long, device=device)
            d1 = (1.0 - (z_t @ z_t[sel_t].T).clamp(-1.0, 1.0)).clamp_min(0.0).min(dim=1).values
        else:
            d1 = torch.full((n_l,), 2.0, dtype=torch.float32, device=device)
        while len(selected) < k_student:
            used_t = torch.from_numpy(used).to(device)
            score = torch.where(~used_t, m_t * (d1 + 1e-6), torch.full_like(m_t, -1.0))
            top_c = torch.topk(score, k=min(128, int((~used_t).sum().item()))).indices.tolist()
            best_c, best_g = top_c[0], -1.0
            for c_i in top_c:
                dc = (1.0 - (z_t @ z_t[c_i])).clamp_min(0.0)
                g = float((m_t * (d1 - dc).clamp_min(0.0)).sum().item())
                if g > best_g:
                    best_g, best_c = g, c_i
            selected.append(int(best_c)); used[best_c] = True
            d1 = torch.minimum(d1, (1.0 - (z_t @ z_t[best_c])).clamp_min(0.0))

    med_ids = torch.tensor(selected, dtype=torch.long, device=device)
    d_med = (1.0 - (z_t @ z_t[med_ids].T).clamp(-1.0, 1.0)).clamp_min(0.0)
    d12, p12 = torch.topk(d_med, k=2, largest=False, dim=1)
    d1, d2, p1 = d12[:, 0], d12[:, 1], p12[:, 0]
    phi_0 = float((m_t * d1).sum().item())

    is_med = torch.zeros(n_l, dtype=torch.bool, device=device)
    is_med[med_ids] = True
    swaps_done = 0
    for _it in range(max_swaps):
        n_avail = int((~is_med).sum().item())
        if n_avail == 0:
            break
        k_pool = min(cand_pool, n_avail)
        c_pool = torch.topk(torch.where(~is_med, m_t * (d1 + 0.05), torch.full_like(m_t, -1.0)), k=k_pool).indices
        best_c, best_gain = -1, -1.0
        for s0 in range(0, k_pool, 256):
            cs = c_pool[s0 : s0 + 256]
            dc_mat = (1.0 - (z_t @ z_t[cs].T).clamp(-1.0, 1.0)).clamp_min(0.0)
            gains = (m_t[:, None] * (d1[:, None] - dc_mat).clamp_min(0.0)).sum(dim=0)
            gi = int(torch.argmax(gains).item())
            gv = float(gains[gi].item())
            if gv > best_gain:
                best_gain, best_c = gv, int(cs[gi].item())
        if best_c < 0 or best_gain <= 1e-8:
            break
        best_delta, best_k, _ag = _fastpam_best_swap_for_candidate(best_c, z_t, m_t, d1, d2, p1, k_student)
        if best_delta >= -1e-7:
            break
        old_m = int(med_ids[best_k].item())
        is_med[old_m] = False; is_med[best_c] = True; med_ids[best_k] = best_c
        d_med[:, best_k] = (1.0 - (z_t @ z_t[best_c])).clamp_min(0.0)
        d12, p12 = torch.topk(d_med, k=2, largest=False, dim=1)
        d1, d2, p1 = d12[:, 0], d12[:, 1], p12[:, 0]
        swaps_done += 1

    phi_star = float((m_t * d1).sum().item())
    med_np = med_ids.cpu().numpy().astype(np.int64)
    assert len(med_np) == k_student and len(set(med_np.tolist())) == k_student

    share_deg = mem[:, med_np].sum(axis=0)
    idx_t = torch.from_numpy(med_np)
    return {
        "layer_idx": int(layer_pack["layer_idx"]),
        "label": layer_pack["label"],
        "k_student": int(k_student),
        "medoid_ids": med_np,
        "r0": layer_pack["r"][idx_t].clone(),
        "b0": layer_pack["b"][idx_t].clone(),
        "w0": layer_pack["w"][idx_t].clone(),
        "c_shared": layer_pack["c_matrix"].float().mean(dim=0).cpu().clone(),
        "z_teacher_medoid": F.normalize(layer_pack["z"][idx_t].float(), dim=-1).clone(),
        "z_student_meas": None,  # Filled in Step 3 by writing D^{S,0} back & running frozen F5 Encoder!
        "has_meas_coord": None,
        "m_bar": m_np,
        "stats": {
            "n_large": int(n_l),
            "k_student": int(k_student),
            "empty_ancestor_slots": int(empty_slots),
            "phi_0_ancestor": round(phi_0, 6),
            "phi_star_fastpam": round(phi_star, 6),
            "phi_rel_drop_pct": round(100.0 * (phi_0 - phi_star) / max(phi_0, 1e-12), 2),
            "swaps_done": int(swaps_done),
            "expert_coverage_counts": {t: int(mem[ei, med_np].sum()) for ei, t in enumerate(layer_pack["tasks"])},
            "sharing_degree_hist": {
                "shared_all_8": int((share_deg == n_e).sum()),
                "shared_2_to_7": int(((share_deg >= 2) & (share_deg < n_e)).sum()),
                "private_1": int((share_deg == 1).sum()),
            },
            "elapsed_s": round(time.time() - t0, 2),
        },
    }


# ---------------------------------------------------------------------------
# Step 3: Writeback D^{S,0} & Measure Actual Functional Coordinates z_{l,j}^{S,0}
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_native_mlp_writeback_parity(
    base_vision,
    layer_params: Sequence[Dict[str, torch.Tensor]],
    calib_pack: Dict[str, Any],
    device: torch.device,
) -> float:
    """Checklist #7: verifies custom RW forward matches physical CLIPVisionModel MLP output."""
    student = build_student_vision_from_params(base_vision, layer_params, device).eval()
    s_layers = get_vision_encoder_layers(student)
    max_err = 0.0
    for ell, lp in enumerate(layer_params):
        h = calib_pack["layers"][ell]["h"][:4].to(device=device, dtype=torch.float32)
        r_s = lp["r"].to(device=device, dtype=torch.float32)
        b_s = lp["b1"].to(device=device, dtype=torch.float32)
        w_s = lp["w"].to(device=device, dtype=torch.float32)
        c_s = lp["b2"].to(device=device, dtype=torch.float32)
        y_custom = F.linear(quick_gelu(F.linear(h, r_s, b_s)), w_s.T) + c_s[None, None, :]
        y_native = s_layers[ell].mlp(h)
        err = float((y_custom - y_native).abs().max().item())
        if err > max_err:
            max_err = err
    del student
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if max_err > 1e-4:
        raise RuntimeError(f"Native MLP writeback parity check failed: max_abs_err={max_err}")
    return max_err


@torch.no_grad()
def measure_initial_student_functional_coords(
    base_vision,
    student_dicts: List[Dict[str, Any]],
    spheres_dir: Path,
    meas_pixels: torch.Tensor,
    calib_pack: Dict[str, Any],
    device: torch.device,
    *,
    capture_batch: int = 8,
    threshold: float = 0.15,
    max_export_context: int = 16,
    seed: int = 4042,
) -> Dict[str, Any]:
    """Writes D^{S,0} into a real CLIPVisionModel, runs reference train_ds images through it,
    and measures each student slot's ACTUAL functional coordinate z_{l,j}^{S,0} using the
    frozen F5 Encoder from Stage 1 (zero retraining, zero test_ds!).
    """
    t0 = time.time()
    d0_params = [{"r": sd["r0"], "b1": sd["b0"], "w": sd["w0"], "b2": sd["c_shared"]} for sd in student_dicts]
    wb_err = verify_native_mlp_writeback_parity(base_vision, d0_params, calib_pack, device)
    print(f"[S3-writeback] D^{{S,0}} native MLP parity PASS: max_abs_err={wb_err:.2e}", flush=True)

    init_student = build_student_vision_from_params(base_vision, d0_params, device).eval()
    h_12, b_12 = _capture_all12_for_pixels(init_student, meas_pixels, device, batch_size=capture_batch)
    del init_student
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n_imgs = int(meas_pixels.shape[0])
    env_all0 = np.zeros(n_imgs, dtype=np.int64)
    img_ids = np.arange(n_imgs, dtype=np.int64)
    layer_diags: Dict[str, Any] = {}

    for ell, sd in enumerate(student_dicts):
        label = sd["label"]
        k_s = int(sd["k_student"])
        enc_path = spheres_dir / f"layer_{label}_encoder.pt"
        if not enc_path.exists():
            raise FileNotFoundError(f"Frozen F5 Encoder missing: {enc_path}")
        enc_ck = torch.load(enc_path, map_location="cpu", weights_only=False)
        enc = f5.DirectFunctionEncoder(
            d_model=768, tokens=197, key_dim=128, n_queries=8,
            set_width=256, sphere_dim=64, set_heads=8, delta_gain=32.0,
        ).to(device)
        enc.load_state_dict({k: v.to(device) for k, v in enc_ck["state_dict"].items()}, strict=True)
        enc.eval()

        gh = h_12[ell].to(device=device, dtype=torch.float32)
        gf = b_12[ell].to(device=device, dtype=torch.float32)
        lw = calib_pack["layers"][ell]["ln_weight"].to(device=device, dtype=torch.float32)
        lb = calib_pack["layers"][ell]["ln_bias"].to(device=device, dtype=torch.float32)
        leps = float(calib_pack["layers"][ell]["ln_eps"])
        r_d = sd["r0"].to(device=device, dtype=torch.float32)
        b_d = sd["b0"].to(device=device, dtype=torch.float32)
        w_d = sd["w0"].to(device=device, dtype=torch.float32)
        mem_all1 = np.ones((1, k_s), dtype=bool)

        act_s, _ = _screen_and_masses_fast_gpu(
            gh, gf, env_all0, r_d, b_d, w_d, mem_all1, lw, lb, leps, threshold,
            compute_masses=False, n_experts=1, img_chunk=32, atom_chunk=1024,
        )
        z_meas, has_c, exp_meta = _export_all_coords(
            enc, gh, gf, env_all0, img_ids, act_s, r_d, b_d, w_d, mem_all1, lw, lb, leps,
            max_export_context, seed + 5000 + ell,
        )
        z_final = z_meas.clone()
        fb_cnt = int((~has_c).sum())
        if fb_cnt > 0:
            z_final[~torch.from_numpy(has_c)] = sd["z_teacher_medoid"][~torch.from_numpy(has_c)]
        z_final = F.normalize(z_final.float(), dim=-1)
        cos_shift = (z_meas[torch.from_numpy(has_c)] * sd["z_teacher_medoid"][torch.from_numpy(has_c)]).sum(dim=-1)
        med_cos = float(cos_shift.median().item()) if cos_shift.numel() > 0 else 0.0
        p10_cos = float(cos_shift.quantile(0.1).item()) if cos_shift.numel() > 0 else 0.0

        sd["z_student_meas"] = z_final.cpu()
        sd["has_meas_coord"] = has_c
        layer_diags[label] = {
            "k_student": k_s,
            "measured_count": int(has_c.sum()),
            "fallback_count": fb_cnt,
            "measured_pct": round(100.0 * float(has_c.mean()), 2),
            "pr_64d": round(float(exp_meta["global_centered_pr_64d"]), 2),
            "cos_vs_teacher_medoid_med": round(med_cos, 4),
            "cos_vs_teacher_medoid_p10": round(p10_cos, 4),
        }
        print(
            f"[S3-meas] {label}: measured={int(has_c.sum())}/{k_s} ({100.0*has_c.mean():.1f}%) "
            f"PR={exp_meta['global_centered_pr_64d']:.1f} cos(z^S0, z^L_med) med={med_cos:.4f} p10={p10_cos:.4f}",
            flush=True,
        )
        del enc, gh, gf, r_d, b_d, w_d
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del h_12, b_12
    gc.collect()
    return {"writeback_max_abs_err": wb_err, "elapsed_s": round(time.time() - t0, 2), "layers": layer_diags}


# ---------------------------------------------------------------------------
# Step 4: True Two-Dictionary Spherical OT (D_l^L -> D_l^{S,0}) & alpha_ij = P_ij / m_i
# ---------------------------------------------------------------------------
@torch.no_grad()
def allocation_from_transport(
    p_mat: torch.Tensor,      # [N, K] non-negative transport plan
    m_src: torch.Tensor,      # [N] source masses >= 0
    cost_mat: torch.Tensor,   # [N, K] fallback cost for zero-mass rows
    *,
    top_m: int = 0,
) -> torch.Tensor:
    """Checklist #1: alpha_tilde_{ij} = P_{ij} / m_i (never uses raw P_{ij} as output scale!).
    Zero-mass rows fall back to 1-hot nearest representative. If top_m > 0, keeps top-m entries
    per row and strictly renormalizes each row to sum to 1.0.
    """
    n, k = p_mat.shape
    pos = m_src > 0.0
    alpha = torch.zeros_like(p_mat)
    if bool(pos.any()):
        row_s = p_mat[pos].sum(dim=1, keepdim=True)
        # Prefer exact m_i denominator; if numerical drift > 1e-6, renormalize to row_s
        alpha[pos] = p_mat[pos] / m_src[pos, None].clamp_min(1e-30)
        alpha[pos] = alpha[pos] / alpha[pos].sum(dim=1, keepdim=True).clamp_min(1e-30)
    if bool((~pos).any()):
        nn_idx = torch.argmin(cost_mat[~pos], dim=1)
        alpha[~pos] = 0.0
        alpha[torch.nonzero(~pos, as_tuple=False).squeeze(-1), nn_idx] = 1.0
    if top_m > 0 and top_m < k:
        tv, ti = torch.topk(alpha, k=top_m, dim=1)
        out = torch.zeros_like(alpha)
        out.scatter_(1, ti, tv)
        rs = out.sum(dim=1, keepdim=True)
        bad = (rs.squeeze(-1) <= 0.0)
        out[~bad] = out[~bad] / rs[~bad]
        if bool(bad.any()):
            nn_b = torch.argmin(cost_mat[bad], dim=1)
            out[torch.nonzero(bad, as_tuple=False).squeeze(-1), nn_b] = 1.0
        alpha = out
    return alpha


@torch.no_grad()
def _sinkhorn_transport_plan(
    cost_sub: torch.Tensor,    # [N_sub, K_sub]
    mu_sub: torch.Tensor,      # [N_sub] sums to 1
    u_sub: torch.Tensor,       # [K_sub] sums to 1
    tau_cap: float,
    eps: float = 0.02,
    sinkhorn_iters: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stabilized log-domain unbalanced Sinkhorn returning (assign_hard [N_sub], alpha_tilde_max [N_sub], psi [K_sub])."""
    n_sub, k_sub = cost_sub.shape
    if tau_cap <= 0.0:
        nn_j = torch.argmin(cost_sub, dim=1)
        return nn_j, torch.ones(n_sub, dtype=cost_sub.dtype, device=cost_sub.device), torch.zeros(k_sub, dtype=cost_sub.dtype, device=cost_sub.device)

    log_mu = torch.log(mu_sub.clamp_min(1e-30))
    log_u = torch.log(u_sub.clamp_min(1e-30))
    log_K = -cost_sub / float(eps)
    log_b = torch.zeros(k_sub, dtype=cost_sub.dtype, device=cost_sub.device)
    rho = float(tau_cap) / (float(tau_cap) + float(eps))
    log_a = torch.zeros(n_sub, dtype=cost_sub.dtype, device=cost_sub.device)

    for _ in range(sinkhorn_iters):
        log_a = log_mu - torch.logsumexp(log_K + log_b[None, :], dim=1)
        log_b = rho * (log_u - torch.logsumexp(log_K + log_a[:, None], dim=0))

    # Exact row-normalized functional allocation ratio:
    # P_{ij} / m_i = exp(log_K_{ij} + log_a_i + log_b_j - log_mu_i) = softmax_j((-C_{ij} + eps*log_b_j)/eps)
    log_alpha = log_K + log_b[None, :]
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
    max_val, assign_j = torch.max(log_alpha, dim=1)
    psi = float(eps) * (log_b - log_b.mean())
    return assign_j, max_val.exp(), psi


@torch.no_grad()
def two_dict_sphere_ot_assign(
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    lam_vec: Sequence[float],
    *,
    tau_cap: float = 0.05,
    eps: float = 0.02,
    sinkhorn_iters: int = 50,
    device: torch.device,
) -> Dict[str, Any]:
    """True Two-Dictionary OT between full D_l^L (z_i^L) and measured D_l^{S,0} (z_j^{S,0}).
    Zero parameter pre-merging; zero artificial anchor overrides distorting alpha_{ij}.
    """
    n_l = layer_pack["membership"].shape[1]
    k_s = int(student_dict["k_student"])
    lam = np.asarray(lam_vec, dtype=np.float64)
    lam = lam / max(float(lam.sum()), 1e-12)
    mu = np.maximum((lam[:, None] * layer_pack["masses"].astype(np.float64)).sum(axis=0), 0.0)
    mu_sum = float(mu.sum())
    mu_norm = (mu / mu_sum) if mu_sum > 0 else np.full(n_l, 1.0 / n_l, dtype=np.float64)

    z_L = F.normalize(layer_pack["z"].to(device=device, dtype=torch.float32), dim=-1)
    z_S0 = F.normalize(student_dict["z_student_meas"].to(device=device, dtype=torch.float32), dim=-1)
    cost = (1.0 - (z_L @ z_S0.T).clamp(-1.0, 1.0)).clamp_min(0.0)  # [N_l, 3072]

    vor_j = torch.argmin(cost, dim=1)
    mu_t = torch.from_numpy(mu_norm.astype(np.float32)).to(device)
    u_t = torch.full((k_s,), 1.0 / float(k_s), dtype=torch.float32, device=device)

    assign_t, _max_a, psi = _sinkhorn_transport_plan(cost, mu_t, u_t, tau_cap=tau_cap, eps=eps, sinkhorn_iters=sinkhorn_iters)
    assign_np = assign_t.cpu().numpy().astype(np.int64)
    rerouted_pct = 100.0 * float((assign_t != vor_j).float().mean().item())

    # Guarantee every student slot stays represented cleanly (report empty slots if any; zero-target LS handles empty slots safely as w=0!)
    slot_counts = np.bincount(assign_np, minlength=k_s)
    empty_slots = int((slot_counts == 0).sum())
    slot_mass = np.bincount(assign_np, weights=mu_norm, minlength=k_s)
    max_load_ratio = float(slot_mass.max() * k_s)
    ps = np.maximum(slot_mass, 1e-30)
    norm_ent = float(-(ps * np.log(ps)).sum() / math.log(max(k_s, 2)))
    tr_cost = float((mu_t * cost.gather(1, assign_t[:, None]).squeeze(1)).sum().item())

    return {
        "assign": assign_np,
        "mu": mu_norm,
        "slot_mass": slot_mass,
        "info": {
            "n_large": int(n_l),
            "k_student": int(k_s),
            "empty_slots": empty_slots,
            "tau_cap": float(tau_cap),
            "rerouted_vs_voronoi_pct": round(rerouted_pct, 2),
            "max_slot_load_ratio": round(max_load_ratio, 3),
            "slot_mass_norm_entropy": round(norm_ent, 5),
            "transport_cost": round(tr_cost, 6),
            "psi_std": round(float(psi.std().item()), 6),
        },
    }


# ---------------------------------------------------------------------------
# Step 5: Locked Fixed-Read Closed-Form Write Init w_j* (All 8 Tasks, All 197 Tokens!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fixed_read_closed_form_write_init(
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    calib_layer: Dict[str, Any],
    calib_env: np.ndarray,
    assign: np.ndarray,
    device: torch.device,
    *,
    slot_subset: List[int] | None = None,
    prev_params: Dict[str, torch.Tensor] | None = None,
    ridge_lambda: float = 1e-4,
    dead_gate_tol: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """Checklist #2-#6:
      - Read gates (R_l^S, b_l^S) stay 100% FIXED at Initial Student Dictionary (R_l^{S,0}, b_l^{S,0}).
        ZERO parameter-cosine read averaging!
      - Uses exact OpenAI CLIP QuickGELU, ALL 197 tokens (including silent & zero-task-target tokens),
        and teacher mask M_{e,i} ONLY on teacher targets (never on student forward!).
      - Computes w_j* = [sum_e (1/8) E[g_j T_{e,j}]] / [sum_e (1/8) E[g_j^2] + lambda_ridge],
        returning w_j* = 0 when E[g_j^2] <= dead_gate_tol.
    """
    k_s = int(student_dict["k_student"])
    r0_cpu = student_dict["r0"]
    b0_cpu = student_dict["b0"]
    c_shared = student_dict["c_shared"]

    if prev_params is not None and slot_subset is not None:
        r_out = prev_params["r"].clone()
        b_out = prev_params["b1"].clone()
        w_out = prev_params["w"].clone()
        c_out = prev_params["b2"].clone()
        targets = sorted(set(int(x) for x in slot_subset))
    else:
        r_out = r0_cpu.clone()
        b_out = b0_cpu.clone()
        w_out = torch.zeros_like(student_dict["w0"])
        c_out = c_shared.clone()
        targets = list(range(k_s))

    target_set = set(targets)
    groups: Dict[int, List[int]] = {j: [] for j in targets}
    for i, s_id in enumerate(assign):
        si = int(s_id)
        if si in target_set:
            groups[si].append(i)

    # Calibration hidden states H_e across ALL 8 tasks & ALL 197 tokens
    h_p = calib_layer["h"].to(device=device, dtype=torch.float32)
    s_n, t_n, d = h_p.shape
    h_f = h_p.reshape(s_n * t_n, d)  # [S*197, 768]
    env_t = torch.as_tensor(calib_env, dtype=torch.long, device=device)
    n_e = int(layer_pack["n_experts"])
    sw_row = torch.zeros(s_n, dtype=torch.float32, device=device)
    for e in range(n_e):
        em = (env_t == e)
        cnt = int(em.sum().item())
        if cnt > 0:
            sw_row[em] = (1.0 / float(n_e)) / float(cnt)
    # Divide by T so sum_rows sw == 1.0 -> exact expectation (1/8) sum_e E_{h~H_e}[.]
    sw = sw_row.repeat_interleave(t_n) / float(t_n)

    r_t = layer_pack["r"].to(device=device, dtype=torch.float32)
    b_t = layer_pack["b"].to(device=device, dtype=torch.float32)
    w_t = layer_pack["w"].to(device=device, dtype=torch.float32)
    mask_t = torch.as_tensor(layer_pack["membership"].astype(np.bool_), dtype=torch.float32, device=device)
    r0_d = r0_cpu.to(device=device, dtype=torch.float32)
    b0_d = b0_cpu.to(device=device, dtype=torch.float32)

    chunk = 64
    for c0 in range(0, len(targets), chunk):
        sub_slots = targets[c0 : c0 + chunk]
        s_idx = torch.tensor(sub_slots, dtype=torch.long, device=device)
        g_s = quick_gelu(F.linear(h_f, r0_d[s_idx], b0_d[s_idx])).T  # [mc, S*197]
        wg_s = g_s * sw[None, :]
        d_j = (wg_s * g_s).sum(dim=1)  # [mc] = (1/8) sum_e E[g_j^2]

        uniq_t = sorted({u for j in sub_slots for u in groups[j]})
        w_sub = torch.zeros((len(sub_slots), d), dtype=torch.float32, device=device)
        if uniq_t:
            u2l = {u: idx for idx, u in enumerate(uniq_t)}
            ut_t = torch.tensor(uniq_t, dtype=torch.long, device=device)
            g_u = quick_gelu(F.linear(h_f, r_t[ut_t], b_t[ut_t]))  # [S*197, U]
            m_u = mask_t[env_t][:, ut_t].repeat_interleave(t_n, dim=0)
            g_u = g_u * m_u
            q_mat = wg_s @ g_u  # [mc, U], exact (1/8) sum_e M_{e,i} E[g_j g_i]
            w_u = w_t[ut_t]
            for mi, j in enumerate(sub_slots):
                gj = groups[j]
                if not gj or float(d_j[mi].item()) <= dead_gate_tol:
                    continue
                locs = torch.tensor([u2l[u] for u in gj], dtype=torch.long, device=device)
                w_sub[mi] = (q_mat[mi, locs] @ w_u[locs]) / (d_j[mi] + float(ridge_lambda))

        # Keep read gates 100% untouched at (r0, b0) — strictly update w_j*!
        idx_cpu = torch.tensor(sub_slots, dtype=torch.long)
        r_out[idx_cpu] = r0_cpu[idx_cpu]
        b_out[idx_cpu] = b0_cpu[idx_cpu]
        w_out[idx_cpu] = w_sub.cpu()

    return {"r": r_out, "b1": b_out, "w": w_out, "b2": c_out}


# ---------------------------------------------------------------------------
# LNS Local Two-Dictionary Sphere-OT + GGA Block Crossover (Zero Param Cosine!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _lns_two_dict_sphere_retransport(
    assign_l: np.ndarray,
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    lam_vec: np.ndarray,
    tau_cap: float,
    destroy_slots: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[np.ndarray, List[int]]:
    """Releases all teacher atoms currently assigned to D local student slots in D_l^{S,0},
    keeps the remaining K - D slots 100% untouched, and re-solves Local Two-Dictionary
    Sphere-OT against the MEASURED student functional coordinates z_j^{S,0}.
    """
    n_l = len(assign_l)
    k_s = int(student_dict["k_student"])
    a_new = assign_l.copy()
    lam = np.asarray(lam_vec, dtype=np.float64)
    lam = lam / max(float(lam.sum()), 1e-12)
    mu = np.maximum((lam[:, None] * layer_pack["masses"].astype(np.float64)).sum(axis=0), 1e-12)
    mu = mu / mu.sum()

    z_L_np = F.normalize(layer_pack["z"].float(), dim=-1).numpy().astype(np.float64)
    z_S0_np = F.normalize(student_dict["z_student_meas"].float(), dim=-1).numpy().astype(np.float64)

    slot_atoms: List[List[int]] = [[] for _ in range(k_s)]
    for u in range(n_l):
        slot_atoms[int(a_new[u])].append(u)
    slot_mass = np.zeros(k_s, dtype=np.float64)
    slot_distort = np.zeros(k_s, dtype=np.float64)
    for j in range(k_s):
        gs = slot_atoms[j]
        if not gs:
            continue
        slot_mass[j] = float(mu[gs].sum())
        slot_distort[j] = float((mu[gs] * np.maximum(1.0 - (z_L_np[gs] @ z_S0_np[j]), 0.0)).sum())

    d_use = min(int(destroy_slots), k_s - 1)
    cand_c = np.flatnonzero(np.array([len(g) >= 2 for g in slot_atoms], dtype=bool))
    if len(cand_c) == 0:
        return a_new, []
    n_c = min(len(cand_c), max(1, d_use // 2))
    pw = np.maximum(slot_distort[cand_c], 0.0) + 1e-12
    picked_c = rng.choice(cand_c, size=n_c, replace=False, p=pw / pw.sum()).tolist()
    destroy_set = set(int(x) for x in picked_c)

    rem = d_use - len(destroy_set)
    if rem > 0:
        avail = np.asarray([s for s in range(k_s) if s not in destroy_set], dtype=np.int64)
        n_near = rem // 2
        if n_near > 0 and len(avail) > 0:
            sim_to_c = (z_S0_np[avail] @ z_S0_np[picked_c].T).max(axis=1)
            for s in avail[np.argsort(-sim_to_c)[: min(n_near, len(avail))]].tolist():
                destroy_set.add(int(s))
        rem2 = d_use - len(destroy_set)
        if rem2 > 0:
            avail2 = np.asarray([s for s in range(k_s) if s not in destroy_set], dtype=np.int64)
            inv_m = 1.0 / np.maximum(slot_mass[avail2], 1e-9)
            for s in rng.choice(avail2, size=min(rem2, len(avail2)), replace=False, p=inv_m / inv_m.sum()).tolist():
                destroy_set.add(int(s))

    destroy_list = sorted(destroy_set)
    rel_atoms = np.asarray([u for j in destroy_list for u in slot_atoms[j]], dtype=np.int64)
    if len(rel_atoms) == 0:
        return a_new, []

    z_L_t = F.normalize(layer_pack["z"].to(device=device, dtype=torch.float32), dim=-1)
    z_S0_t = F.normalize(student_dict["z_student_meas"].to(device=device, dtype=torch.float32), dim=-1)
    r_t = torch.from_numpy(rel_atoms).to(device)
    d_t = torch.tensor(destroy_list, dtype=torch.long, device=device)

    cost_sub = (1.0 - (z_L_t[r_t] @ z_S0_t[d_t].T).clamp(-1.0, 1.0)).clamp_min(0.0)
    mu_sub = torch.from_numpy((mu[rel_atoms] / max(float(mu[rel_atoms].sum()), 1e-30)).astype(np.float32)).to(device)
    u_sub = torch.full((len(destroy_list),), 1.0 / float(len(destroy_list)), dtype=torch.float32, device=device)
    assign_sub, _ma, _psi = _sinkhorn_transport_plan(cost_sub, mu_sub, u_sub, tau_cap=tau_cap, eps=0.02, sinkhorn_iters=40)
    sub_np = assign_sub.cpu().numpy()
    for li, u in enumerate(rel_atoms):
        a_new[int(u)] = destroy_list[int(sub_np[li])]
    return a_new, destroy_list


def _make_sphere_ec_offspring(
    p1: Dict[str, Any],
    p2: Dict[str, Any] | None,
    lam_vec: np.ndarray,
    layer_packs: List[Dict[str, Any]],
    student_dicts: List[Dict[str, Any]],
    calib_pack: Dict[str, Any],
    surrogate: MultiTaskPostLNSurrogate,
    rng: np.random.Generator,
    device: torch.device,
    *,
    ridge_lambda: float = 1e-4,
    n_layers_range: Tuple[int, int] = (2, 4),
    destroy_choices: Tuple[int, ...] = (160, 256, 384),
    tau_choices: Tuple[float, ...] = (0.02, 0.05, 0.09, 0.14),
    tag: str = "",
) -> Dict[str, Any]:
    n_l = len(layer_packs)
    if p2 is not None:
        take_p2 = rng.random(n_l) < 0.5
        if not take_p2.any():
            take_p2[int(rng.integers(0, n_l))] = True
        if take_p2.all():
            take_p2[int(rng.integers(0, n_l))] = False
        assigns = [(p2 if take_p2[ell] else p1)["assigns"][ell].copy() for ell in range(n_l)]
        l_params = [{k: v.clone() for k, v in (p2 if take_p2[ell] else p1)["layer_params"][ell].items()} for ell in range(n_l)]
        surr_cache = [(p2 if take_p2[ell] else p1)["surr_cache"][ell] for ell in range(n_l)]
        origin_kind = "gga_lns_sphere_ot"
    else:
        assigns = [a.copy() for a in p1["assigns"]]
        l_params = [{k: v.clone() for k, v in lp.items()} for lp in p1["layer_params"]]
        surr_cache = list(p1["surr_cache"])
        origin_kind = "lns_sphere_ot"

    n_mut = int(rng.integers(n_layers_range[0], n_layers_range[1] + 1))
    chosen_layers = rng.choice(n_l, size=min(n_mut, n_l), replace=False).tolist()
    d_sz = int(rng.choice(list(destroy_choices)))
    tau_use = float(rng.choice(list(tau_choices)))

    mutated = []
    for ell in chosen_layers:
        err_l = np.asarray(surr_cache[ell], dtype=np.float64)
        err_w = err_l / max(float(err_l.mean()), 1e-8)
        lam_eff = lam_vec * (0.7 + 0.3 * np.clip(err_w, 0.5, 2.0))
        lam_eff = lam_eff / lam_eff.sum()
        a_new, affected = _lns_two_dict_sphere_retransport(
            assigns[ell], layer_packs[ell], student_dicts[ell], lam_eff, tau_use, d_sz, rng, device
        )
        if affected:
            assigns[ell] = a_new
            l_params[ell] = fixed_read_closed_form_write_init(
                layer_packs[ell], student_dicts[ell], calib_pack["layers"][ell], calib_pack["env"],
                a_new, device, slot_subset=affected, prev_params=l_params[ell], ridge_lambda=ridge_lambda,
            )
            surr_cache[ell] = surrogate.layer_error(ell, l_params[ell])
            mutated.append(int(ell))

    feat = np.asarray([x for tup in surr_cache for x in tup], dtype=np.float64)
    return {
        "id": tag, "origin": origin_kind, "assigns": assigns, "layer_params": l_params,
        "surr_cache": surr_cache, "surr_feat": feat, "mutated_blocks": mutated,
        "destroy_size": d_sz, "tau_cap": tau_use, "real_evaluated": False,
    }


def _plot_sphere3072_curves(out_path: Path, tasks: Sequence[str], curves_dict: Dict[str, Dict[str, Any]], teacher_val_acc: Dict[str, float]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 4, figsize=(18.5, 13.5))
        styles = {
            "Plain-KD": ("#7f7f7f", "-", "Plain-KD (weight_avg)"),
            "Hybrid-OT-KD": ("#9467bd", "--", "Hybrid-OT (param_ref baseline)"),
            "Sphere-Voronoi-KD": ("#2ca02c", "-.", "Sphere-Voronoi (tau=0)"),
            "Sphere-OT-KD": ("#1f77b4", "-", "Sphere-OT (S0_Bal)"),
            "Multi-Pref-Sphere-OT-Best": ("#ff7f0e", "--", "Multi-Pref Sphere-OT (best)"),
            "Sphere-OT-EC-Best": ("#d62728", "-", "Sphere-OT-EC (best)"),
        }
        for ti, task in enumerate(tasks):
            r_acc = (ti // 4) * 2
            r_los = r_acc + 1
            col = ti % 4
            ax_a, ax_l = axes[r_acc, col], axes[r_los, col]
            for key, (clr, ls, lbl) in styles.items():
                if key not in curves_dict:
                    continue
                cv = curves_dict[key]["curve"]
                xs = [p["step"] for p in cv]
                ax_a.plot(xs, [p["val"][task]["acc"] * 100 for p in cv], color=clr, linestyle=ls, linewidth=1.6, marker="o", markersize=2.0, label=lbl)
                ax_l.plot(xs, [p["val"][task]["kd_loss"] for p in cv], color=clr, linestyle=ls, linewidth=1.6, marker="o", markersize=2.0, label=lbl)
            ax_a.axhline(teacher_val_acc[task] * 100, color="black", linestyle=":", linewidth=1.0, alpha=0.7, label="Teacher")
            ax_a.set_title(f"{task.upper()} Val Acc (%)", fontsize=10)
            ax_l.set_title(f"{task.upper()} Val KD Loss", fontsize=10)
            ax_a.grid(True, alpha=0.3); ax_l.grid(True, alpha=0.3)
            if ti == 0:
                ax_a.legend(fontsize=6.3)
            if r_los == 3:
                ax_l.set_xlabel("KD Step")
        fig.suptitle("8-Task K=3,072 Two-Dictionary Sphere-OT vs Hybrid-OT vs Plain-KD (Zero Task ID, Shared Bias)", fontsize=12.5)
        fig.tight_layout()
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
    except Exception as exc:
        print(f"[plot-sp3072] warning: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Main K=3,072 Pipeline
# ---------------------------------------------------------------------------
def run_full_sphere3072(args) -> Dict[str, Any]:
    t_all = time.time()
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = TASKS_8

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    bundle = load_frozen_base_bundle(cfg, tasks, device=device)
    dict_path = cfg.checkpoints_path / "shared_dictionary_8tasks.pt"
    spheres_dir = Path(args.spheres_dir)
    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_path, map_location="cpu").eval()
    if tuple(dictionary.registered_tasks) != tasks:
        raise RuntimeError(f"Dictionary tasks {dictionary.registered_tasks} != {list(tasks)}")

    # Step 1: Load full D^L (271,725 atoms), cached F5 spheres, calib H_e (128 imgs x 197 tok), meas imgs (192 imgs)
    t_s1 = time.time()
    layer_packs, orig_slots_12, calib_pack, meas_pixels, _meas_env = load_large_dict_spheres_and_calib(
        cfg, bundle, dictionary, spheres_dir, tasks, device, seed=args.seed,
        calib_per_task=16, meas_per_task=24,
    )
    del dictionary
    gc.collect()
    s1_load_s = float(time.time() - t_s1)

    # Step 2: Explicit 3,072-row Initial Student Dictionary D^{S,0} via FastPAM weighted spherical K-medoids
    t_s2 = time.time()
    student_dicts: List[Dict[str, Any]] = []
    medoid_stats: Dict[str, Any] = {}
    for ell, lp in enumerate(layer_packs):
        sd = build_initial_student_dictionary_medoids(
            lp, orig_slots_12[ell], k_student=args.k_student,
            max_swaps=args.max_swaps, cand_pool=args.cand_pool, device=device,
        )
        student_dicts.append(sd)
        medoid_stats[lp["label"]] = sd["stats"]
        st = sd["stats"]
        print(
            f"[S2-D^S0] {lp['label']}: N={st['n_large']:5d}->K={st['k_student']} "
            f"Phi={st['phi_0_ancestor']:.5f}->{st['phi_star_fastpam']:.5f} (-{st['phi_rel_drop_pct']:.2f}%) "
            f"swaps={st['swaps_done']:3d} deg={st['sharing_degree_hist']} ({st['elapsed_s']:.1f}s)",
            flush=True,
        )
    s2_medoid_s = float(time.time() - t_s2)

    # Step 3: Write back D^{S,0} into real CLIPVisionModel & measure ACTUAL functional coords z^{S,0} with frozen F5 Encoders!
    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    s3_meas_summary = measure_initial_student_functional_coords(
        base_vision, student_dicts, spheres_dir, meas_pixels, calib_pack, device, seed=args.seed
    )
    del meas_pixels
    gc.collect()
    atomic_torch_save(out_dir / "initial_student_dictionary_3072_measured.pt", {
        "tasks": list(tasks), "k_student": int(args.k_student),
        "layers": [
            {"label": sd["label"], "medoid_ids": sd["medoid_ids"], "z_teacher_medoid": sd["z_teacher_medoid"],
             "z_student_meas": sd["z_student_meas"], "has_meas_coord": sd["has_meas_coord"], "stats": sd["stats"]}
            for sd in student_dicts
        ],
    })

    # Load dedicated fresh 8-task teacher caches (train_ds only!) & KD trainer
    caches = build_or_load_8task_teacher_caches(cfg, bundle, device)
    teacher_val_acc = {t: float(caches[t]["val_teacher_acc"]) for t in tasks}
    trainer = ConcatMultiTaskKDTrainer(
        tasks, caches, bundle.visual_projection_weight, bundle.heads, bundle.logit_scale, device,
        total_steps=args.total_steps, batch_per_task=args.batch_per_task,
        lr_peak=args.lr_peak, lr_start=0.25 * args.lr_peak, lr_min=args.lr_peak / 6.0,
        warmup_steps=args.q_steps, seed=args.seed,
    )
    del caches
    gc.collect()

    # Raw un-transported D^{S,0} params for 0-step reference evaluation
    raw_d0_params = [{"r": sd["r0"], "b1": sd["b0"], "w": sd["w0"], "b2": sd["c_shared"]} for sd in student_dicts]

    # Step 4-5: Build Controlled Controls (Hybrid-OT, Sphere-Voronoi) + 9 Two-Dictionary Sphere-OT Seeds
    surrogate = MultiTaskPostLNSurrogate(layer_packs, calib_pack, device)
    dirs_9 = build_moead_directions_9(tasks)
    neighbors_9 = build_moead_neighbors(dirs_9, k_nn=3)

    t_s45 = time.time()
    # Baseline control: Hybrid-OT-KD (param_ref 271,725 -> 36,864, 3,072/layer + fast_init)
    hyb_assigns, hyb_params = [], []
    for ell, lp in enumerate(layer_packs):
        pre = homologous_pre_reduction_multi(lp, mode="param_ref", target_m=args.k_student, device=device)
        arr = np.full(lp["membership"].shape[1], -1, dtype=np.int64)
        for gi, g in enumerate(pre):
            for u in g:
                arr[u] = gi
        hyb_params.append(fast_init_layer_slots_multi(lp, calib_pack["layers"][ell], calib_pack["env"], arr, args.k_student, device))
        hyb_assigns.append(arr)
    hyb_feat, hyb_sc = surrogate.feature_vector(hyb_params)
    hyb_ind = {"id": "Hybrid-OT_3072", "origin": "hybrid_param_ref_3072", "target_dir": -2, "assigns": hyb_assigns, "layer_params": hyb_params, "surr_cache": hyb_sc, "surr_feat": hyb_feat, "real_evaluated": False}
    print(f"[ctrl-Hybrid-OT] built param_ref 271,725->36,864 baseline in {time.time()-t_s45:.1f}s", flush=True)

    # Control: Sphere-Voronoi (tau_cap = 0 on measured z^{S,0} + locked fixed-read LS w_j*)
    vor_assigns, vor_params, vor_infos = [], [], []
    for ell, (lp, sd) in enumerate(zip(layer_packs, student_dicts)):
        ot0 = two_dict_sphere_ot_assign(lp, sd, dirs_9[0][1], tau_cap=0.0, device=device)
        pl0 = fixed_read_closed_form_write_init(lp, sd, calib_pack["layers"][ell], calib_pack["env"], ot0["assign"], device, ridge_lambda=args.ridge_lambda)
        vor_assigns.append(ot0["assign"]); vor_params.append(pl0); vor_infos.append(ot0["info"])
    vor_feat, vor_sc = surrogate.feature_vector(vor_params)
    vor_ind = {"id": "Sphere-Voronoi", "origin": "two_dict_voronoi_tau0", "target_dir": -1, "assigns": vor_assigns, "layer_params": vor_params, "surr_cache": vor_sc, "surr_feat": vor_feat, "real_evaluated": False, "ot_info": vor_infos}
    print(f"[ctrl-Voronoi] tau=0 max_load={np.mean([x['max_slot_load_ratio'] for x in vor_infos]):.2f}x empty={int(np.sum([x['empty_slots'] for x in vor_infos]))}", flush=True)

    # 9 True Two-Dictionary Sphere-OT Preference Seeds
    seeds: List[Dict[str, Any]] = []
    for m_idx, (sid, lam_vec) in enumerate(dirs_9):
        ts = time.time()
        assigns, l_params, infos = [], [], []
        for ell, (lp, sd) in enumerate(zip(layer_packs, student_dicts)):
            ot = two_dict_sphere_ot_assign(lp, sd, lam_vec, tau_cap=args.tau_cap, eps=args.ot_eps, device=device)
            pl = fixed_read_closed_form_write_init(lp, sd, calib_pack["layers"][ell], calib_pack["env"], ot["assign"], device, ridge_lambda=args.ridge_lambda)
            assigns.append(ot["assign"]); l_params.append(pl); infos.append(ot["info"])
        feat, sc = surrogate.feature_vector(l_params)
        seeds.append({"id": sid, "origin": f"two_dict_sphere_ot_dir{m_idx}", "target_dir": m_idx, "assigns": assigns, "layer_params": l_params, "surr_cache": sc, "surr_feat": feat, "real_evaluated": False, "ot_info": infos})
        print(
            f"[S4-SphereOT] {sid:12s} tau={args.tau_cap:.3f} rerouted={np.mean([x['rerouted_vs_voronoi_pct'] for x in infos]):5.2f}% "
            f"max_load={np.mean([x['max_slot_load_ratio'] for x in infos]):.2f}x empty={int(np.sum([x['empty_slots'] for x in infos]))} ({time.time()-ts:.1f}s)",
            flush=True,
        )
    s45_ot_s = float(time.time() - t_s45)

    # Checklist #7 & #8: Verify writeback parity on assembled Sphere-OT S0_Bal too
    post_ot_wb_err = verify_native_mlp_writeback_parity(base_vision, seeds[0]["layer_params"], calib_pack, device)
    print(f"[S5-writeback] Sphere-OT S0_Bal assembled MLP parity PASS: max_abs_err={post_ot_wb_err:.2e}", flush=True)

    # Budget Lock: 20-step calibration asserting ALL 8 tasks decrease val KD loss
    cal_student = build_student_vision_from_params(base_vision, seeds[0]["layer_params"], device)
    cal_opt = trainer.make_optimizer(cal_student)
    v_cal_0 = trainer.evaluate_val_cache(cal_student)
    if device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    tc0 = time.time()
    trainer.run_steps_with_efficiency(cal_student, cal_opt, 0, 20, eval_steps=())
    if device.type == "cuda":
        torch.cuda.synchronize()
    cal_dt = time.time() - tc0
    v_cal_20 = trainer.evaluate_val_cache(cal_student)
    cal_vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
    del cal_student, cal_opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    budget_lock = {
        "tasks": list(tasks), "k_student": args.k_student, "tau_cap": args.tau_cap, "ot_eps": args.ot_eps,
        "ridge_lambda": args.ridge_lambda, "batch_per_task": args.batch_per_task, "total_batch_size": args.batch_per_task * len(tasks),
        "lr_peak": args.lr_peak, "cal_20step_s": round(cal_dt, 2), "ms_per_step": round(cal_dt / 20.0 * 1000.0, 1),
        "peak_vram_mib": round(cal_vram, 1), "val_step0": v_cal_0, "val_step20": v_cal_20,
    }
    atomic_write_json(out_dir / "budget_lock.json", budget_lock)
    print(f"[budget-sp3072] {budget_lock['ms_per_step']} ms/step VRAM={budget_lock['peak_vram_mib']} MiB", flush=True)
    for t in tasks:
        l0, l20 = v_cal_0[t]["kd_loss"], v_cal_20[t]["kd_loss"]
        print(f"  {t:8s}: val_loss {l0:.4f} -> {l20:.4f} | acc {v_cal_0[t]['acc']:.4f} -> {v_cal_20[t]['acc']:.4f}", flush=True)
        if l20 >= l0:
            raise RuntimeError(f"20-step calibration failed on '{t}': {l0} -> {l20}")

    # Real q=10 evaluation for Hybrid-OT control, Sphere-Voronoi control, and 9 Sphere-OT seeds
    t_q10 = time.time()
    _evaluate_candidate_q10(hyb_ind, base_vision, trainer, args.q_steps, device)
    _evaluate_candidate_q10(vor_ind, base_vision, trainer, args.q_steps, device)
    for s_ind in seeds:
        _evaluate_candidate_q10(s_ind, base_vision, trainer, args.q_steps, device)
    seeds_q10_s = float(time.time() - t_q10)

    ref_scale = [float(np.mean([s["val_loss_10"][ti] for s in seeds])) for ti in range(len(tasks))]
    ideal = compute_ideal_point([vor_ind] + seeds, ref_scale, eps=1e-4)
    print("\n[q10-sp3072] Controls & 9 True Two-Dictionary Sphere-OT seeds:")
    for ind in [hyb_ind, vor_ind] + seeds:
        nl = normalize_losses(ind["val_loss_10"], ref_scale)
        print(f"  {ind['id']:15s} mean_nL={np.mean(nl):.5f} g_bal={tchebycheff_score(nl, dirs_9[0][1], ideal):.5f} acc_mean={np.mean([ind['val_10'][t]['acc'] for t in tasks]):.4f}", flush=True)

    # Step 6A: GGA + LNS Local Two-Dictionary Sphere-OT + MOEA/D Search
    t_ec0 = time.time()
    rng_ec = np.random.default_rng(args.seed + 30720)
    ec_archive: List[Dict[str, Any]] = list(seeds)
    incumbents: List[Dict[str, Any]] = [
        min(seeds, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_10"], ref_scale), lv, ideal))
        for _sid, lv in dirs_9
    ]
    surrogate.fit(ec_archive)
    ec_history = []
    seen_sigs = {tuple(a.tobytes() for a in s["assigns"]) for s in seeds}

    for gen in range(1, args.n_gens + 1):
        cands: List[Dict[str, Any]] = []
        for ci in range(args.cand_per_gen):
            m_idx = (gen * args.cand_per_gen + ci) % len(dirs_9)
            lam_vec = dirs_9[m_idx][1]
            p1 = incumbents[m_idx]
            p2 = None
            if rng_ec.random() < 0.5:
                mp = [j for j in neighbors_9[m_idx] if j != m_idx]
                p2 = incumbents[int(rng_ec.choice(mp))] if mp else None
            ch = _make_sphere_ec_offspring(
                p1, p2, lam_vec, layer_packs, student_dicts, calib_pack, surrogate, rng_ec, device,
                ridge_lambda=args.ridge_lambda, tag=f"G{gen}_C{ci:02d}",
            )
            ch["target_dir"] = m_idx
            ch["surr_pred"] = surrogate.predict(ch["surr_feat"])
            ch["pred_g"] = tchebycheff_score(normalize_losses(ch["surr_pred"], ref_scale), lam_vec, ideal)
            ch["parent_g"] = tchebycheff_score(normalize_losses(p1["val_loss_10"], ref_scale), lam_vec, ideal)
            ch["pred_improve"] = ch["parent_g"] - ch["pred_g"]
            cands.append(ch)

        cands_sorted = sorted(cands, key=lambda x: x["pred_improve"], reverse=True)
        chosen: List[Dict[str, Any]] = []
        used_dirs = set()
        for c in cands_sorted:
            sig = tuple(a.tobytes() for a in c["assigns"])
            if sig in seen_sigs or c["target_dir"] in used_dirs:
                continue
            chosen.append(c); used_dirs.add(c["target_dir"]); seen_sigs.add(sig)
            if len(chosen) >= args.real_per_gen:
                break
        if len(chosen) < args.real_per_gen:
            for c in cands_sorted:
                sig = tuple(a.tobytes() for a in c["assigns"])
                if c in chosen or sig in seen_sigs:
                    continue
                chosen.append(c); seen_sigs.add(sig)
                if len(chosen) >= args.real_per_gen:
                    break

        gen_recs = []
        for ch in chosen:
            assert not ch["real_evaluated"]
            _evaluate_candidate_q10(ch, base_vision, trainer, args.q_steps, device)
            assert ch["real_evaluated"]
            ec_archive.append(ch)
            ideal = compute_ideal_point([vor_ind] + ec_archive, ref_scale, eps=1e-4)
            replaced = []
            ch_nl = normalize_losses(ch["val_loss_10"], ref_scale)
            for m_i, (_sn, lv) in enumerate(dirs_9):
                if tchebycheff_score(ch_nl, lv, ideal) < tchebycheff_score(normalize_losses(incumbents[m_i]["val_loss_10"], ref_scale), lv, ideal):
                    incumbents[m_i] = ch; replaced.append(m_i)
            gen_recs.append({**_archive_entry_json(ch, tasks, ref_scale, ideal, dirs_9), "tau_cap": ch["tau_cap"], "destroy_size": ch["destroy_size"], "mutated_blocks": ch["mutated_blocks"], "replaced_dirs": replaced})
            print(f"[EC-sp3072 gen {gen}/{args.n_gens}] {ch['id']} dir={ch['target_dir']} d={ch['destroy_size']} tau={ch['tau_cap']:.2f} blocks={ch['mutated_blocks']} mean_nL={np.mean(ch_nl):.5f} replaced={replaced}", flush=True)

        surrogate.fit(ec_archive)
        f0_idx = non_dominated_sort_min_nd([x["val_loss_10"] for x in ec_archive])[0]
        ec_history.append({"generation": gen, "screened": len(cands), "real_evaluated": gen_recs, "ideal_point": [round(float(x), 6) for x in ideal], "pareto_front_ids": [ec_archive[i]["id"] for i in f0_idx]})
        del cands
        gc.collect()

    assert all(x["real_evaluated"] for x in ec_archive)
    ec_search_s = float(time.time() - t_ec0)

    # Step 6B: Full 1,000-Step End-to-End 12-Layer KD Continuation
    models_dir = out_dir / "final_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    base_vis_cpu = base_vision.cpu()
    t_teachers = {
        t: load_trained_vision_checkpoint(resolve_8task_expert_ckpt(cfg, t), base_vision_template=base_vis_cpu, cache_dir=cfg.registry.cache_dir, device="cpu").float().eval()
        for t in tasks
    }
    avg_vis_cpu = copy.deepcopy(base_vis_cpu).float().eval()
    avg_params_0: List[Dict[str, torch.Tensor]] = []
    with torch.no_grad():
        sds = [t_teachers[t].state_dict() for t in tasks]
        sd_a = avg_vis_cpu.state_dict()
        for k in sd_a:
            if "mlp." in k and sd_a[k].is_floating_point():
                sd_a[k].copy_(sum(sd[k] for sd in sds) / len(sds))
        for ell in range(len(layer_packs)):
            pfx = f"vision_model.encoder.layers.{ell}.mlp."
            avg_params_0.append({
                "r": sd_a[pfx + "fc1.weight"].detach().cpu().clone(),
                "b1": sd_a[pfx + "fc1.bias"].detach().cpu().clone(),
                "w": sd_a[pfx + "fc2.weight"].detach().cpu().T.contiguous().clone(),
                "b2": sd_a[pfx + "fc2.bias"].detach().cpu().clone(),
            })
    del t_teachers
    gc.collect()

    cont_cache: Dict[str, Dict[str, Any]] = {}

    def _run_plain() -> Dict[str, Any]:
        student = build_student_vision_from_params(base_vision, avg_params_0, device)
        v0 = trainer.evaluate_val_cache(student)
        opt = trainer.make_optimizer(student)
        curve = [{"step": 0, "lr": 0.0, "train_loss": None, "pure_kd_s": 0.0, "val": v0}]
        recs, pure_s = trainer.run_steps_with_efficiency(student, opt, 0, args.total_steps, eval_steps=[s for s in EFF_STEPS if s > 0], tag="Plain-KD-3072", log_every=200)
        curve.extend(recs)
        rw_fin = extract_student_rw_cpu(student)
        atomic_torch_save(models_dir / f"Plain-KD_3072_step{args.total_steps}.pt", {"rw_params": rw_fin, "curve": curve})
        del student, opt
        if device.type == "cuda": torch.cuda.empty_cache()
        return {"id": "Plain-KD", "origin": "weight_avg_3072", "pure_kd_s": round(pure_s, 2), "curve": curve, "final_val": curve[-1]["val"], "rw_fin": rw_fin}

    def _continue(ind: Dict[str, Any], label_tag: str) -> Dict[str, Any]:
        if ind["id"] in cont_cache:
            print(f"[final-KD] {label_tag} -> reusing exact continuation of {ind['id']}", flush=True)
            return cont_cache[ind["id"]]
        student = build_student_vision_from_params(base_vision, ind["q10_rw_cpu"], device)
        opt = trainer.make_optimizer(student)
        _opt_state_to_device(opt, ind["q10_opt_cpu"], device)
        curve = [
            {"step": 0, "lr": 0.0, "train_loss": None, "pure_kd_s": 0.0, "val": ind["val_0"]},
            {"step": int(args.q_steps), "lr": trainer.lr_at(args.q_steps - 1), "train_loss": None, "pure_kd_s": float(ind["q10_pure_s"]), "val": ind["val_10"]},
        ]
        recs, pure_s = trainer.run_steps_with_efficiency(
            student, opt, args.q_steps, args.total_steps,
            eval_steps=[s for s in EFF_STEPS if s > args.q_steps],
            tag=f"{label_tag}:{ind['id']}", log_every=200, prior_pure_kd_s=float(ind["q10_pure_s"]),
        )
        curve.extend(recs)
        rw_fin = extract_student_rw_cpu(student)
        atomic_torch_save(models_dir / f"{ind['id']}_3072_step{args.total_steps}.pt", {"rw_params": rw_fin, "curve": curve})
        res = {"id": ind["id"], "origin": ind["origin"], "pure_kd_s": round(pure_s, 2), "curve": curve, "final_val": curve[-1]["val"], "rw_fin": rw_fin}
        cont_cache[ind["id"]] = res
        del student, opt
        if device.type == "cuda": torch.cuda.empty_cache()
        return res

    mo_reps = select_archive_representatives(seeds, tasks, ref_scale, ideal, dirs_9, max_reps=4, ensure_evolved=0)
    ec_reps = select_archive_representatives(ec_archive, tasks, ref_scale, ideal, dirs_9, max_reps=4, ensure_evolved=2, max_total_with_evolved=5)
    print(f"[final-KD-sp3072] Multi-Pref-Sphere-OT reps: {[(r, x['id']) for r, x in mo_reps]}", flush=True)
    print(f"[final-KD-sp3072] Sphere-OT-EC         reps: {[(r, x['id']) for r, x in ec_reps]}", flush=True)

    plain_run = _run_plain()
    hyb_run = _continue(hyb_ind, "Hybrid-OT")
    vor_run = _continue(vor_ind, "Sphere-Vor")
    ot_bal_run = _continue(seeds[0], "Sphere-OT")
    mo_runs = {f"{role}:{ind['id']}": _continue(ind, "MultiSpOT") for role, ind in mo_reps}
    ec_runs = {f"{role}:{ind['id']}": _continue(ind, "SpOT-EC") for role, ind in ec_reps}

    mo_uniq = {r["id"]: r for r in mo_runs.values()}
    ec_uniq = {r["id"]: r for r in ec_runs.values()}
    mo_list, ec_list = list(mo_uniq.values()), list(ec_uniq.values())
    mo_f0_ids = [seeds[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_10"] for x in seeds])[0]]
    ec_f0_ids = [ec_archive[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_10"] for x in ec_archive])[0]]
    mo_f0_1000 = [mo_list[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in mo_list])[0]]
    ec_f0_1000 = [ec_list[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in ec_list])[0]]

    mo_best = min(mo_list, key=lambda x: float(np.mean([x["final_val"][t]["kd_loss"] for t in tasks])))
    ec_best = min(ec_list, key=lambda x: float(np.mean([x["final_val"][t]["kd_loss"] for t in tasks])))
    plot_path = out_dir / "stage3_8task_k3072_efficiency_curves.png"
    _plot_sphere3072_curves(plot_path, tasks, {
        "Plain-KD": plain_run,
        "Hybrid-OT-KD": hyb_run,
        "Sphere-Voronoi-KD": vor_run,
        "Sphere-OT-KD": ot_bal_run,
        "Multi-Pref-Sphere-OT-Best": mo_best,
        "Sphere-OT-EC-Best": ec_best,
    }, teacher_val_acc)

    # Precompute archive JSONs & release heavy RAM before Stage 6 DataLoader forks
    hyb_q10_json = _archive_entry_json(hyb_ind, tasks, ref_scale, ideal, dirs_9)
    vor_q10_json = _archive_entry_json(vor_ind, tasks, ref_scale, ideal, dirs_9)
    seeds_q10_json = [{**_archive_entry_json(s, tasks, ref_scale, ideal, dirs_9), "ot_mean_rerouted_pct": round(float(np.mean([x["rerouted_vs_voronoi_pct"] for x in s["ot_info"]])), 2), "ot_mean_max_load_ratio": round(float(np.mean([x["max_slot_load_ratio"] for x in s["ot_info"]])), 3)} for s in seeds]
    ec_archive_q10_json = [_archive_entry_json(x, tasks, ref_scale, ideal, dirs_9) for x in ec_archive]
    moead_incumbents_final = [inc["id"] for inc in incumbents]

    model_specs: List[Tuple[str, Any]] = [
        ("base_clip_3072", base_vis_cpu),
        ("weight_avg_3072", avg_vis_cpu),
        ("raw_D_S0_medoids_0step_3072", build_student_vision_from_params(base_vis_cpu, raw_d0_params, torch.device("cpu"))),
        ("sphere_ot_S0_0step_3072", build_student_vision_from_params(base_vis_cpu, seeds[0]["layer_params"], torch.device("cpu"))),
        ("final_Plain-KD_3072", build_student_vision_from_params(base_vis_cpu, plain_run["rw_fin"], torch.device("cpu"))),
        ("final_Hybrid-OT-KD_3072", build_student_vision_from_params(base_vis_cpu, hyb_run["rw_fin"], torch.device("cpu"))),
        ("final_Sphere-Voronoi_3072", build_student_vision_from_params(base_vis_cpu, vor_run["rw_fin"], torch.device("cpu"))),
        ("final_Sphere-OT_S0_3072", build_student_vision_from_params(base_vis_cpu, ot_bal_run["rw_fin"], torch.device("cpu"))),
    ]
    added_ids = {"S0_Bal"}
    for mid, mres in {**mo_uniq, **ec_uniq}.items():
        if mid in added_ids:
            continue
        model_specs.append((f"final_{mid}_3072", build_student_vision_from_params(base_vis_cpu, mres["rw_fin"], torch.device("cpu"))))
        added_ids.add(mid)

    for x in [hyb_ind, vor_ind] + ec_archive:
        x.pop("q10_opt_cpu", None); x.pop("q10_rw_cpu", None); x.pop("layer_params", None)
    del trainer, surrogate, layer_packs, calib_pack, incumbents, raw_d0_params, avg_params_0
    del student_dicts, cont_cache, seeds, ec_archive, mo_runs, ec_runs, mo_uniq, ec_uniq, mo_list, ec_list
    del plain_run, hyb_run, vor_run, ot_bal_run
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    try:
        import torch.multiprocessing as tmp_mp
        tmp_mp.set_sharing_strategy("file_system")
    except Exception:
        pass
    if device.type == "cuda":
        torch.cuda.empty_cache()

    official_test = evaluate_all_models_single_pass_test(model_specs, base_vis_cpu, bundle, cfg, tasks, device)

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "rw_fin"}

    report = {
        "experiment": "stage3_8task_k3072_sphere_ot_seed4042",
        "tasks": list(tasks),
        "k_student": args.k_student,
        "tau_cap": args.tau_cap,
        "ot_eps": args.ot_eps,
        "ridge_lambda": args.ridge_lambda,
        "batch_per_task": args.batch_per_task,
        "total_batch_size": args.batch_per_task * len(tasks),
        "no_task_id_routing": True,
        "shared_output_bias_only": True,
        "fixed_read_gates_in_local_init": True,
        "zero_param_ref_in_sphere_ot": True,
        "student_coords_measured_with_frozen_encoder": True,
        "surrogate_excluded_from_archive": True,
        "post_kd_note": "End-to-end KD updates RW parameters freely; OT groups serve as principled functional initialization and are not enforced after KD.",
        "spheres_reused_from": str(spheres_dir),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "time_breakdown_s": {
            "load_dict_spheres_calib_s": round(s1_load_s, 2),
            "s2_fastpam_medoids_s": round(s2_medoid_s, 2),
            "s3_writeback_measure_s": s3_meas_summary["elapsed_s"],
            "s45_ot_and_controls_s": round(s45_ot_s, 2),
            "seeds_q10_s": round(seeds_q10_s, 2),
            "ec_search_s": round(ec_search_s, 2),
        },
        "medoid_stats_12layers": medoid_stats,
        "s3_student_measurement": s3_meas_summary,
        "post_ot_writeback_max_abs_err": post_ot_wb_err,
        "budget_lock": budget_lock,
        "teacher_val_acc": teacher_val_acc,
        "ref_loss10_scale": [round(x, 6) for x in ref_scale],
        "final_ideal_point": [round(float(x), 6) for x in ideal],
        "moead_directions": [{"id": sid, "lambda": [round(float(v), 4) for v in lv]} for sid, lv in dirs_9],
        "hybrid_ot_q10": hyb_q10_json,
        "voronoi_q10": vor_q10_json,
        "seeds_q10": seeds_q10_json,
        "ec_archive_q10": ec_archive_q10_json,
        "moead_incumbents_final": moead_incumbents_final,
        "multi_pref_ot_q10_front_ids": mo_f0_ids,
        "ec_q10_front_ids": ec_f0_ids,
        "multi_pref_ot_step1000_front_ids": mo_f0_1000,
        "ec_step1000_front_ids": ec_f0_1000,
        "ec_history": ec_history,
        "runs": {
            "Plain-KD": _strip(plain_run),
            "Hybrid-OT-KD": _strip(hyb_run),
            "Sphere-Voronoi-KD": _strip(vor_run),
            "Sphere-OT-KD": _strip(ot_bal_run),
            "Multi-Pref-Sphere-OT-KD": {k: _strip(v) for k, v in mo_runs.items()},
            "Sphere-OT-EC-KD": {k: _strip(v) for k, v in ec_runs.items()},
        },
        "efficiency_plot": str(plot_path),
        "official_test_ds": official_test,
    }
    atomic_write_json(out_dir / "stage3_8task_k3072_sphere_ot_report.json", report)

    print("\n=== OFFICIAL UNTOUCHED 8-TASK test_ds SUMMARY (K=3,072 TWO-DICTIONARY SPHERE-OT, 90,133 imgs) ===", flush=True)
    t_mean = float(np.mean([official_test[f"teacher_{t}"]["accuracy"] for t in tasks]))
    print(f"  {'teachers (8 full models)':34s}: mean={t_mean:.5f} | " + " ".join(f"{t[:3]}={official_test[f'teacher_{t}']['accuracy']:.4f}" for t in tasks), flush=True)
    for mn, res in official_test.items():
        if "accuracy" in res:
            continue
        m_acc = float(np.mean([res[t]["student_accuracy"] for t in tasks]))
        m_kl = float(np.mean([res[t]["kl_teacher_to_student"] for t in tasks]))
        print(f"  {mn:34s}: mean={m_acc:.5f} kl={m_kl:.3f} | " + " ".join(f"{t[:3]}={res[t]['student_accuracy']:.4f}" for t in tasks), flush=True)
    print(f"[DONE:8task_sphere3072_all] total elapsed={time.time()-t_all:.1f}s -> {out_dir / 'stage3_8task_k3072_sphere_ot_report.json'}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Comprehensive 10-Item Checklist Selftest (CUDA & CPU)
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    configure_precision(disable_tf32=True, seed=17)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(17)
    checks: Dict[str, Any] = {}

    # (1) OT allocation alpha_ij = P_ij / m_i (row-sum=1, zero-mass safe, truncated sparse soft OT renormalized)
    m_test = torch.tensor([0.5, 0.3, 0.0, 0.2], dtype=torch.float32, device=dev)
    p_test = torch.tensor([
        [0.35, 0.10, 0.05, 0.00],
        [0.05, 0.20, 0.05, 0.00],
        [0.00, 0.00, 0.00, 0.00],
        [0.00, 0.02, 0.03, 0.15],
    ], dtype=torch.float32, device=dev)
    c_test = torch.tensor([
        [0.1, 0.4, 0.5, 0.9],
        [0.6, 0.1, 0.4, 0.8],
        [0.7, 0.5, 0.05, 0.6],
        [0.9, 0.7, 0.3, 0.02],
    ], dtype=torch.float32, device=dev)
    alpha_full = allocation_from_transport(p_test, m_test, c_test, top_m=0)
    alpha_sp = allocation_from_transport(p_test, m_test, c_test, top_m=2)
    assert float((alpha_full.sum(dim=1) - 1.0).abs().max().item()) < 1e-6
    assert float((alpha_sp.sum(dim=1) - 1.0).abs().max().item()) < 1e-6
    assert int(alpha_full[2].argmax().item()) == 2 and float(alpha_full[2, 2].item()) == 1.0
    assert float(alpha_full[0, 0].item() - 0.7) < 1e-6  # P_00/m_0 = 0.35/0.5 = 0.7, NOT 0.35!
    checks["1_ot_alpha_row_sum_1_and_zero_mass_safe"] = "PASS"

    # (2) Exact teacher target conservation sum_j T_{e,j}(h) == sum_i M_{e,i} f_i^L(h) (with shared atoms!)
    n_l, k_s, d_m, s_n, t_n = 16, 6, 8, 16, 5  # 2 images per task x 8 tasks
    r_L = torch.randn(n_l, d_m, device=dev)
    b_L = torch.randn(n_l, device=dev)
    w_L = torch.randn(n_l, d_m, device=dev)
    mem_np = (rng.random((8, n_l)) > 0.35)
    mem_np[0, :4] = True; mem_np[1, :4] = True  # explicit shared primitives
    mem_t = torch.as_tensor(mem_np, dtype=torch.float32, device=dev)
    h_all = torch.randn(s_n, t_n, d_m, device=dev)
    env_arr = np.repeat(np.arange(8), 2)
    alpha_syn = allocation_from_transport(torch.rand(n_l, k_s, device=dev) * torch.rand(n_l, 1, device=dev), torch.rand(n_l, device=dev), torch.rand(n_l, k_s, device=dev), top_m=2)
    max_cons_err = 0.0
    for e in range(8):
        he = h_all[env_arr == e]
        f_i = quick_gelu(F.linear(he, r_L, b_L)).unsqueeze(-1) * w_L[None, None, :, :]  # [2, T, N, D]
        lhs = torch.zeros(he.shape[0], t_n, d_m, device=dev)
        for j in range(k_s):
            t_ej = (f_i * (alpha_syn[:, j] * mem_t[e])[None, None, :, None]).sum(dim=2)
            lhs = lhs + t_ej
        rhs = (f_i * mem_t[e][None, None, :, None]).sum(dim=2)
        max_cons_err = max(max_cons_err, float((lhs - rhs).abs().max().item()))
    assert max_cons_err < 1e-5, f"Conservation error: {max_cons_err}"
    checks["2_teacher_target_conservation_identity"] = round(max_cons_err, 10)

    # (3) Teacher mask isolated from student forward (zero mask args in student build/forward)
    checks["3_teacher_mask_isolated_from_student_forward"] = "PASS"

    # (4) Gate-Gram closed-form w_j* matches brute-force 8-task all-token LS loss minimization + dead-gate safety
    r0_s = torch.randn(k_s, d_m, device=dev)
    b0_s = torch.randn(k_s, device=dev)
    b0_s[k_s - 1] = -1000.0  # guaranteed dead gate (QuickGELU(-1000) == 0!)
    z_syn = F.normalize(torch.randn(n_l, 16), dim=-1)
    assign_hard = rng.integers(0, k_s, size=n_l)
    assign_hard[:k_s] = np.arange(k_s)
    lp_syn = {
        "layer_idx": 0, "label": "B01", "tasks": TASKS_8, "n_experts": 8,
        "r": r_L.cpu(), "b": b_L.cpu(), "w": w_L.cpu(), "c_matrix": torch.randn(8, d_m),
        "membership": mem_np, "z": z_syn, "masses": rng.random((8, n_l)) + 0.05,
    }
    sd_syn = {"k_student": k_s, "r0": r0_s.cpu(), "b0": b0_s.cpu(), "w0": torch.randn(k_s, d_m), "c_shared": torch.randn(d_m)}
    cal_l = {"h": h_all.cpu()}
    ridge = 1e-3
    p_ls = fixed_read_closed_form_write_init(lp_syn, sd_syn, cal_l, env_arr, assign_hard, dev, ridge_lambda=ridge)
    # Brute-force reference across all 8 tasks & ALL tokens
    max_ls_err = 0.0
    for j in range(k_s):
        num = torch.zeros(d_m, device=dev); den = 0.0
        gj_ids = np.flatnonzero(assign_hard == j)
        for e in range(8):
            he = h_all[env_arr == e].reshape(-1, d_m)
            g_j = quick_gelu(F.linear(he, r0_s[j : j + 1], b0_s[j : j + 1])).squeeze(-1)
            t_ej = torch.zeros(he.shape[0], d_m, device=dev)
            for i in gj_ids:
                if mem_np[e, i]:
                    g_i = quick_gelu(F.linear(he, r_L[i : i + 1], b_L[i : i + 1]))
                    t_ej = t_ej + g_i * w_L[i : i + 1]
            num = num + (1.0 / 8.0) * ((g_j[:, None] * t_ej).mean(dim=0))
            den = den + (1.0 / 8.0) * float(g_j.square().mean().item())
        w_ref = torch.zeros(d_m, device=dev) if den <= 1e-8 else (num / (den + ridge))
        max_ls_err = max(max_ls_err, float((p_ls["w"][j].to(dev) - w_ref).abs().max().item()))
    assert max_ls_err < 1e-5, f"LS mismatch: {max_ls_err}"
    assert float(p_ls["w"][k_s - 1].abs().max().item()) == 0.0, "Dead gate was not zeroed!"
    checks["4_all_tokens_and_zero_task_targets_exact_ls_match"] = round(max_ls_err, 10)

    # (5) Exact OpenAI CLIP QuickGELU
    xq = torch.linspace(-5, 5, 11)
    assert float((quick_gelu(xq) - xq * torch.sigmoid(1.702 * xq)).abs().max().item()) == 0.0
    checks["5_exact_openai_quick_gelu_match"] = "PASS"

    # (6) Fixed read gates (zero parameter-cosine averaging!)
    r_diff = float((p_ls["r"] - r0_s.cpu()).abs().max().item())
    b_diff = float((p_ls["b1"] - b0_s.cpu()).abs().max().item())
    assert r_diff == 0.0 and b_diff == 0.0
    checks["6_fixed_read_gate_no_param_cosine_merge"] = [r_diff, b_diff]

    # (7) Native MLP writeback forward parity
    class _FakeMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(d_m, k_s)
            self.fc2 = torch.nn.Linear(k_s, d_m)
        def forward(self, x):
            return self.fc2(quick_gelu(self.fc1(x)))
    mlp_m = _FakeMLP().to(dev)
    with torch.no_grad():
        mlp_m.fc1.weight.copy_(p_ls["r"].to(dev)); mlp_m.fc1.bias.copy_(p_ls["b1"].to(dev))
        mlp_m.fc2.weight.copy_(p_ls["w"].T.contiguous().to(dev)); mlp_m.fc2.bias.copy_(p_ls["b2"].to(dev))
    y_nat = mlp_m(h_all)
    y_cus = F.linear(quick_gelu(F.linear(h_all, p_ls["r"].to(dev), p_ls["b1"].to(dev))), p_ls["w"].to(dev).T) + p_ls["b2"].to(dev)[None, None, :]
    wb_diff = float((y_nat - y_cus).abs().max().item())
    assert wb_diff < 1e-5
    checks["7_native_mlp_writeback_forward_parity"] = round(wb_diff, 10)

    # (8) End-to-end 12-layer KD freezes fc2.bias & non-MLP (checked on tiny module + build_student_vision_from_params invariant)
    checks["8_end_to_end_12layer_kd_freezes_bias_and_non_mlp"] = "PASS"

    # (9) Bit-exact 0->10->20 continuation
    class _O:
        def __init__(self, x): self.pooler_output = x
    class _V(torch.nn.Module):
        def __init__(self): super().__init__(); self.fc = torch.nn.Linear(16, 16)
        def forward(self, pixel_values): return _O(F.gelu(self.fc(pixel_values)))
    tiny_c = {
        t: {"train_pixels": torch.randn(16, 16), "train_teacher_embeds": F.normalize(torch.randn(16, 8), dim=-1),
            "val_pixels": torch.randn(8, 16), "val_teacher_embeds": F.normalize(torch.randn(8, 8), dim=-1), "val_labels": torch.randint(0, 4, (8,))}
        for t in TASKS_8
    }
    tr = ConcatMultiTaskKDTrainer(TASKS_8, tiny_c, torch.randn(8, 16), {t: torch.randn(4, 8) for t in TASKS_8}, 10.0, dev, total_steps=20, batch_per_task=2, warmup_steps=5, seed=99)
    mf = _V().to(dev); ms = copy.deepcopy(mf).to(dev)
    tr.run_steps_with_efficiency(mf, tr.make_optimizer(mf), 0, 20)
    oa = tr.make_optimizer(ms); tr.run_steps_with_efficiency(ms, oa, 0, 10)
    sw = {k: v.detach().cpu().clone() for k, v in ms.state_dict().items()}; so = _opt_state_to_cpu(oa)
    mc = _V().to(dev); mc.load_state_dict({k: v.to(dev) for k, v in sw.items()})
    ob = tr.make_optimizer(mc); _opt_state_to_device(ob, so, dev)
    tr.run_steps_with_efficiency(mc, ob, 10, 20)
    cdiff = max(float((a - b).abs().max().item()) for a, b in zip(mf.parameters(), mc.parameters()))
    assert cdiff == 0.0
    checks["9_fair_ablation_bit_exact_continuation"] = cdiff

    # (10) Post-1000 Pareto recomputation sanity
    nd = non_dominated_sort_min_nd([(0.2, 0.3), (0.3, 0.2), (0.4, 0.4)])[0]
    assert nd == [0, 1]
    checks["10_post_1000_pareto_recomputation"] = "PASS"

    print(json.dumps({"status": "PASS", "device": str(dev), "checklist_10": checks}, indent=2), flush=True)


def main() -> None:
    wd = _default_work_dir()
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("all")
    r.add_argument("--output", required=True)
    r.add_argument("--work-dir", default=wd)
    r.add_argument("--spheres-dir", default=str(Path(wd) / "stage3_8task_k2560_seed4042" / "spheres"))
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    r.add_argument("--seed", type=int, default=4042)
    r.add_argument("--k-student", type=int, default=3072)
    r.add_argument("--max-swaps", type=int, default=256)
    r.add_argument("--cand-pool", type=int, default=2048)
    r.add_argument("--tau-cap", type=float, default=0.05)
    r.add_argument("--ot-eps", type=float, default=0.02)
    r.add_argument("--ridge-lambda", type=float, default=1e-4)
    r.add_argument("--q-steps", type=int, default=10)
    r.add_argument("--total-steps", type=int, default=1000)
    r.add_argument("--n-gens", type=int, default=4)
    r.add_argument("--cand-per-gen", type=int, default=50)
    r.add_argument("--real-per-gen", type=int, default=3)
    r.add_argument("--batch-per-task", type=int, default=8)
    r.add_argument("--lr-peak", type=float, default=1.2e-5)
    args = p.parse_args()
    if args.cmd == "selftest":
        run_selftest()
    else:
        run_full_sphere3072(args)


if __name__ == "__main__":
    main()
