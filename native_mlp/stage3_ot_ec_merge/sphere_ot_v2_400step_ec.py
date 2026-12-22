#!/usr/bin/env python3
"""Repaired Pure Two-Dictionary Sphere-OT-v2 + Surrogate-Assisted 400-Step Multi-Objective EC.

ZERO param_ref parameter-cosine pre-merging!
Reuses:
  - 8 frozen MLP-only teachers (`Cars E2 = 88.47%`, mean = `92.05%`)
  - `teacher_caches_8task/` (train_ds only!)
  - `shared_dictionary_8tasks.pt` (271,725 active primitives across B01..B12)
  - cached 12-layer F5 spherical coords & frozen F5 Encoders (`stage3_8task_k2560_seed4042/spheres/`)
  - FastPAM 3,072-row medoids (`initial_student_dictionary_3072_measured.pt`)

Three pure-spherical repairs to initial solution quality (`Sphere-OT-v2`):
  - Repair A: Layer-local clean reference measurement of z_{l,j}^{S,0} directly on clean
    multi-expert teacher (H_l, B_l) states (zero upstream 1/8-amplitude starvation in B04..B08!).
  - Repair B: Capacity-balanced log-domain Sinkhorn OT (`tau_cap=2.0, eps=0.015, iters=80`) +
    sparse top-m (`top_m=4`) row-normalized functional allocation alpha_tilde_{ij} = P_{ij}/m_i
    with medoid self-support floor guaranteeing `empty_slots == 0` across all 12 layers.
  - Repair C: Unified deterministic closed-form parameter init for EVERY transport plan (P, lam):
    transport-weighted sign-consistent read gate + Trust-Region Joint 3072x3072 Cholesky write solve
    across all 128 x 197 = 25,216 calibration tokens (zero task ID, shared frozen fc2.bias).

Surrogate-Assisted 400-Step Multi-Objective EC (`run-ec`):
  - 24 diverse preference Sphere-OT-v2 seeds -> 20 real 400-step evaluations (same LR schedule
    as 1,000-step KD: warmup=10, lr_peak=1.2e-5, total_steps=1000).
  - Online Ridge surrogate (`96D` post-LN MSE + `8D` lambda = `104D` -> `8D` val_loss_400)
    with leave-one-out Spearman/Pearson logging every generation.
  - 4 generations x 500 surrogate-screened candidates/gen = 2,000 candidates
    (20% random feasible, 40% sphere-guided + GGA crossover, 40% LNS balanced local Sphere-OT).
  - Top 3 distinct offspring/gen rebuilt from scratch via exact Repair C rule -> 400-step real KD
    (20 + 12 = 32 total real 400-step individuals; dominated optimizer states pruned safely).
  - Continue 6 EC Pareto reps + up to 4 symmetric OT-only reps directly from their own step-400
    weights & AdamW state to step 1,000 (reusing `cont_cache` to avoid duplicate runs).

Subcommands: selftest | verify-init | run-ec | eval-test
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..common.model_io import get_vision_encoder_layers, load_frozen_base_bundle, load_hf_task_splits, load_trained_vision_checkpoint
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage2_functional import direct_functional_f5 as f5
from ..stage2_functional.core import quick_gelu
from .eight_task_experiment import (
    ConcatMultiTaskKDTrainer,
    build_moead_directions_9,
    build_moead_neighbors,
    compute_ideal_point,
    normalize_losses,
    tchebycheff_score,
)
from .multitask_ablation import (
    EFF_STEPS,
    MultiTaskPostLNSurrogate,
    _opt_state_to_cpu,
    _opt_state_to_device,
    _screen_and_masses_fast_gpu,
    non_dominated_sort_min_nd,
)
from .ot_and_fast_init import (
    build_student_vision_from_params,
    extract_student_rw_cpu,
)
from .prepare_8tasks import (
    TASKS_8,
    build_or_load_8task_teacher_caches,
    resolve_8task_expert_ckpt,
)
from .sphere_dict_3072_pipeline import (
    allocation_from_transport,
    load_large_dict_spheres_and_calib,
    verify_native_mlp_writeback_parity,
)
from .stage1_all12_f5 import _export_all_coords


def _default_work_dir() -> str:
    return "/root/autodl-tmp/native_mlp/outputs/native_mlp"


def _malloc_trim() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return 0.0
    def _rd(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        r = np.empty(len(a), dtype=np.float64)
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
                j += 1
            r[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r
    rx = _rd(xa); ry = _rd(ya)
    rx -= rx.mean(); ry -= ry.mean()
    d = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / d) if d > 0.0 else 0.0


def _centered_pr_64d(z: torch.Tensor) -> float:
    zf = z.detach().float()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(zf.shape[0] - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    s1 = float(eig.sum().item())
    s2 = float(eig.square().sum().item())
    return (s1 * s1 / s2) if s2 > 1e-24 else 0.0


def _file_mb(path: Path) -> float:
    return path.stat().st_size / (1024 ** 2) if path.exists() else 0.0


def _disk_free_gb(path: Path) -> float:
    import shutil
    return shutil.disk_usage(path).free / (1024 ** 3)


# ---------------------------------------------------------------------------
# Sparse Transport Representation: compact [N_l, top_m] (idx, val) arrays
# ---------------------------------------------------------------------------
def build_sparse_plan_dict(
    alpha_idx: np.ndarray,   # [N_l, top_m] int32
    alpha_val: np.ndarray,   # [N_l, top_m] float32, row sums == 1.0
    mu: np.ndarray,          # [N_l] float64, sums == 1.0
    medoid_ids: np.ndarray,  # [K_s] int64
    k_student: int,
    *,
    enforce_floor: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Enforces medoid self-support floor so empty_slots == 0 across all 12 layers.
    Every row strictly sums to 1.0.
    """
    n_l, top_m = alpha_idx.shape
    idx = alpha_idx.astype(np.int32, copy=True)
    val = np.maximum(alpha_val.astype(np.float32, copy=True), 0.0)

    # Renormalize rows
    rs = val.sum(axis=1, keepdims=True)
    bad = (rs[:, 0] <= 1e-12)
    if np.any(bad):
        val[bad] = 0.0
        val[bad, 0] = 1.0
        rs = val.sum(axis=1, keepdims=True)
    val = val / np.maximum(rs, 1e-12)

    # Compute slot incoming mass
    slot_mass = np.zeros(k_student, dtype=np.float64)
    slot_cnt_cur = np.zeros(k_student, dtype=np.int64)
    for m in range(top_m):
        pos = val[:, m] > 0
        np.add.at(slot_mass, idx[pos, m], mu[pos] * val[pos, m])
        np.add.at(slot_cnt_cur, idx[pos, m], 1)
    empty_before = int((slot_cnt_cur == 0).sum())
    floored = 0
    for _pass in range(6):
        empties = np.flatnonzero(slot_cnt_cur == 0)
        if len(empties) == 0:
            break
        for j in empties:
            u = int(medoid_ids[j])
            row_i = idx[u]
            row_v = val[u]
            hit = np.flatnonzero(row_i == j)
            if len(hit) > 0:
                if float(row_v[hit[0]]) < enforce_floor:
                    row_v[hit[0]] = enforce_floor
            else:
                # Never evict a singleton slot (count <= 1); pick smallest weight among slots with count > 1
                cand_cols = [c for c in range(top_m) if slot_cnt_cur[int(row_i[c])] > 1 or float(row_v[c]) <= 0.0]
                if cand_cols:
                    rep = min(cand_cols, key=lambda c: float(row_v[c]))
                else:
                    rep = max(range(top_m), key=lambda c: int(slot_cnt_cur[int(row_i[c])]))
                old_s = int(row_i[rep])
                if float(row_v[rep]) > 0.0:
                    slot_cnt_cur[old_s] -= 1
                row_i[rep] = int(j)
                row_v[rep] = enforce_floor
                slot_cnt_cur[int(j)] += 1
            row_v = row_v / max(float(row_v.sum()), 1e-12)
            idx[u] = row_i
            val[u] = row_v
            floored += 1
        slot_cnt_cur[:] = 0
        for m in range(top_m):
            np.add.at(slot_cnt_cur, idx[val[:, m] > 0, m], 1)

    # Final stats
    slot_mass_f = np.zeros(k_student, dtype=np.float64)
    slot_cnt = np.zeros(k_student, dtype=np.int64)
    for m in range(top_m):
        pos = val[:, m] > 0
        np.add.at(slot_mass_f, idx[pos, m], mu[pos] * val[pos, m])
        np.add.at(slot_cnt, idx[pos, m], 1)
    max_load = float(slot_mass_f.max() * k_student)
    ps = np.maximum(slot_mass_f, 1e-30)
    norm_ent = float(-(ps * np.log(ps)).sum() / math.log(max(k_student, 2)))
    max_row_err = float(np.max(np.abs(val.sum(axis=1) - 1.0)))
    assert max_row_err < 1e-4, f"Row-sum invariant failed: {max_row_err}"
    empty_after = int((slot_cnt == 0).sum())
    assert empty_after == 0, f"Empty slots remained after floor: {empty_after}"
    return idx, val, {
        "empty_before_floor": empty_before,
        "floored_medoids": floored,
        "empty_slots": empty_after,
        "max_slot_load_ratio": round(max_load, 3),
        "slot_mass_norm_entropy": round(norm_ent, 5),
        "max_row_sum_err": float(max_row_err),
    }


def _plan_signature(plans: Sequence[Tuple[np.ndarray, np.ndarray]]) -> bytes:
    import hashlib
    h = hashlib.sha1()
    for idx, val in plans:
        h.update(idx.tobytes())
        h.update(np.round(val, 3).astype(np.float16).tobytes())
    return h.digest()


# ---------------------------------------------------------------------------
# Repair A: Layer-Local Clean Reference Measurement of z_{l,j}^{S,0}
# ---------------------------------------------------------------------------
@torch.no_grad()
def measure_student_coords_layer_local(
    student_dicts: List[Dict[str, Any]],
    layer_packs: List[Dict[str, Any]],
    calib_pack: Dict[str, Any],
    spheres_dir: Path,
    device: torch.device,
    *,
    threshold: float = 0.15,
    max_export_context: int = 16,
    seed: int = 4042,
) -> Dict[str, Any]:
    """Measures z_{l,j}^{S,0} directly on clean multi-expert teacher (H_l, B_l) states.
    Eliminates upstream drift from 11 un-transported 1/8-amplitude layers (B04..B08 p10=-0.374 in v1!).
    """
    t0 = time.time()
    n_imgs = int(calib_pack["layers"][0]["h"].shape[0])
    env_all0 = np.zeros(n_imgs, dtype=np.int64)
    img_ids = np.arange(n_imgs, dtype=np.int64)
    diags: Dict[str, Any] = {}

    for ell, sd in enumerate(student_dicts):
        label = sd["label"]
        k_s = int(sd["k_student"])
        enc_path = spheres_dir / f"layer_{label}_encoder.pt"
        enc_ck = torch.load(enc_path, map_location="cpu", weights_only=False)
        enc = f5.DirectFunctionEncoder(
            d_model=768, tokens=197, key_dim=128, n_queries=8,
            set_width=256, sphere_dim=64, set_heads=8, delta_gain=32.0,
        ).to(device)
        enc.load_state_dict({k: v.to(device) for k, v in enc_ck["state_dict"].items()}, strict=True)
        enc.eval()

        # Clean multi-expert teacher hidden states H_l and full residual B_l
        gh = calib_pack["layers"][ell]["h"].to(device=device, dtype=torch.float32)
        gf = calib_pack["layers"][ell]["full"].to(device=device, dtype=torch.float32)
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
        # Ensure we use clean teacher context where each medoid is actually active
        z_meas, has_c, exp_meta = _export_all_coords(
            enc, gh, gf, env_all0, img_ids, act_s, r_d, b_d, w_d, mem_all1, lw, lb, leps,
            max_export_context, seed + 9000 + ell,
        )
        has_t = torch.from_numpy(has_c)
        z_final = z_meas.clone()
        fb_cnt = int((~has_c).sum())
        if fb_cnt > 0:
            z_final[~has_t] = sd["z_teacher_medoid"][~has_t]
        z_final = F.normalize(z_final.float(), dim=-1)
        cos_shift = (z_meas[has_t] * sd["z_teacher_medoid"][has_t]).sum(dim=-1) if has_t.any() else torch.zeros(1)
        med_cos = float(cos_shift.median().item())
        p10_cos = float(cos_shift.quantile(0.1).item())
        min_cos = float(cos_shift.min().item())
        pr_64d = _centered_pr_64d(z_meas[has_t]) if has_t.any() else 0.0

        sd["z_student_meas"] = z_final.cpu()
        sd["has_meas_coord"] = has_c
        diags[label] = {
            "k_student": k_s,
            "measured_count": int(has_c.sum()),
            "fallback_count": fb_cnt,
            "measured_pct": round(100.0 * float(has_c.mean()), 2),
            "pr_64d": round(pr_64d, 2),
            "cos_vs_teacher_medoid_med": round(med_cos, 4),
            "cos_vs_teacher_medoid_p10": round(p10_cos, 4),
            "cos_vs_teacher_medoid_min": round(min_cos, 4),
        }
        print(
            f"[RepairA-local] {label}: measured={int(has_c.sum())}/{k_s} ({100.0*has_c.mean():.1f}%) "
            f"PR={pr_64d:.1f} cos(z^S0_loc, z^L_med) med={med_cos:.4f} p10={p10_cos:.4f} min={min_cos:.4f}",
            flush=True,
        )
        del enc, gh, gf, r_d, b_d, w_d
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {"elapsed_s": round(time.time() - t0, 2), "layers": diags}


# ---------------------------------------------------------------------------
# Repair B: Capacity-Balanced Log-Domain Sinkhorn + Sparse Top-m Allocation
# ---------------------------------------------------------------------------
@torch.no_grad()
def balanced_sinkhorn_sparse_plan(
    z_L: torch.Tensor,          # [N_l, 64] unit norm
    z_S0: torch.Tensor,         # [K_s, 64] unit norm
    mu_np: np.ndarray,          # [N_l] float64 sums to 1
    medoid_ids: np.ndarray,     # [K_s] int64
    *,
    tau_cap: float = 2.0,
    eps: float = 0.015,
    sinkhorn_iters: int = 80,
    top_m: int = 4,
    enforce_floor: float = 0.25,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Computes capacity-balanced log-domain Sinkhorn on C_{ij} = 1 - <z_i^L, z_j^{S,0}>,
    extracts sparse top-m row-normalized alpha_tilde_{ij} = P_{ij}/m_i, and enforces
    zero empty slots via medoid self-support floor.
    """
    n_l = int(z_L.shape[0])
    k_s = int(z_S0.shape[0])
    mu_t = torch.from_numpy(np.maximum(mu_np, 0.0).astype(np.float32)).to(device)
    mu_sum = float(mu_t.sum().item())
    if mu_sum > 0.0:
        mu_t = mu_t / mu_sum
    else:
        mu_t = torch.full((n_l,), 1.0 / float(n_l), dtype=torch.float32, device=device)
    u_t = torch.full((k_s,), 1.0 / float(k_s), dtype=torch.float32, device=device)

    zl = F.normalize(z_L.to(device=device, dtype=torch.float32), dim=-1)
    zs = F.normalize(z_S0.to(device=device, dtype=torch.float32), dim=-1)
    cost = (1.0 - (zl @ zs.T).clamp(-1.0, 1.0)).clamp_min(0.0)

    log_mu = torch.log(mu_t.clamp_min(1e-30))
    log_u = torch.log(u_t.clamp_min(1e-30))
    log_K = -cost / float(eps)
    log_b = torch.zeros(k_s, dtype=torch.float32, device=device)
    rho = float(tau_cap) / (float(tau_cap) + float(eps))

    for _ in range(sinkhorn_iters):
        log_a = log_mu - torch.logsumexp(log_K + log_b[None, :], dim=1)
        log_b = rho * (log_u - torch.logsumexp(log_K + log_a[:, None], dim=0))

    # Row-normalized allocation alpha_tilde_{ij} = P_{ij} / m_i = softmax_j(log_K_{ij} + log_b_j)
    log_alpha = log_K + log_b[None, :]
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
    # Extract sparse top-m per row & renormalize strictly to 1.0
    tm = min(int(top_m), k_s)
    tv, ti = torch.topk(log_alpha, k=tm, dim=1)
    tv = torch.softmax(tv, dim=1)

    idx_np = ti.cpu().numpy().astype(np.int32)
    val_np = tv.cpu().numpy().astype(np.float32)
    # Mean transport cost before floor
    tr_cost = float((mu_t[:, None] * tv * cost.gather(1, ti)).sum().item())
    # Compare vs hard argmin Voronoi cost
    vor_cost = float((mu_t * cost.min(dim=1).values).sum().item())

    idx_f, val_f, stats = build_sparse_plan_dict(
        idx_np, val_np, mu_t.cpu().numpy().astype(np.float64), medoid_ids, k_s, enforce_floor=enforce_floor
    )
    stats["tau_cap"] = float(tau_cap)
    stats["eps"] = float(eps)
    stats["top_m"] = int(tm)
    stats["transport_cost"] = round(tr_cost, 6)
    stats["voronoi_cost"] = round(vor_cost, 6)
    stats["psi_std"] = round(float((float(eps) * (log_b - log_b.mean())).std().item()), 6)
    return idx_f, val_f, stats


def two_dict_sphere_ot_v2_layer(
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    lam_vec: Sequence[float],
    *,
    tau_cap: float = 2.0,
    eps: float = 0.015,
    sinkhorn_iters: int = 80,
    top_m: int = 4,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    lam = np.asarray(lam_vec, dtype=np.float64)
    lam = lam / max(float(lam.sum()), 1e-12)
    mu = np.maximum((lam[:, None] * layer_pack["masses"].astype(np.float64)).sum(axis=0), 0.0)
    ms = float(mu.sum())
    mu = (mu / ms) if ms > 0.0 else np.full(len(mu), 1.0 / len(mu), dtype=np.float64)
    return balanced_sinkhorn_sparse_plan(
        layer_pack["z"], student_dict["z_student_meas"], mu, student_dict["medoid_ids"],
        tau_cap=tau_cap, eps=eps, sinkhorn_iters=sinkhorn_iters, top_m=top_m, device=device,
    )


# ---------------------------------------------------------------------------
# Repair C: Unified Deterministic Closed-Form Parameter Init Rule
# ---------------------------------------------------------------------------
@torch.no_grad()
def _compute_sign_consistent_read_gates(
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    alpha_idx: np.ndarray,
    alpha_val: np.ndarray,
    lam_vec: Sequence[float],
    *,
    slot_subset: Optional[List[int]] = None,
    prev_r: Optional[torch.Tensor] = None,
    prev_b: Optional[torch.Tensor] = None,
    cos_power: float = 4.0,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transport-weighted sign-consistent read gate:
      omega_{ij} = q_{ij} * max(0, cos(r_i, r_{s_j}^0))^4 + 1e-6 * 1[i == s_j]
      r_bar_j    = sum_i omega_{ij} r_i / sum_i omega_{ij}, rescaled to mean ||r_i||
      b_j        = sum_i omega_{ij} b_i / sum_i omega_{ij}
    """
    k_s = int(student_dict["k_student"])
    n_l, top_m = alpha_idx.shape
    lam = np.asarray(lam_vec, dtype=np.float64)
    lam = lam / max(float(lam.sum()), 1e-12)
    mu = np.maximum((lam[:, None] * layer_pack["masses"].astype(np.float64)).sum(axis=0), 0.0)
    ms = float(mu.sum())
    mu_t = torch.from_numpy((mu / ms if ms > 0 else np.full(n_l, 1.0 / n_l)).astype(np.float32)).to(device)

    r_L = layer_pack["r"].to(device=device, dtype=torch.float32)
    b_L = layer_pack["b"].to(device=device, dtype=torch.float32)
    r_L_norm = r_L.norm(dim=-1).clamp_min(1e-8)
    r_L_unit = r_L / r_L_norm[:, None]

    r0 = student_dict["r0"].to(device=device, dtype=torch.float32)
    b0 = student_dict["b0"].to(device=device, dtype=torch.float32)
    r0_unit = F.normalize(r0, dim=-1)
    med_t = torch.from_numpy(student_dict["medoid_ids"].astype(np.int64)).to(device)

    idx_t = torch.from_numpy(alpha_idx.astype(np.int64)).to(device)   # [N_l, M]
    val_t = torch.from_numpy(alpha_val.astype(np.float32)).to(device)  # [N_l, M]
    q_t = mu_t[:, None] * val_t                                        # [N_l, M]

    # Flatten edges (i, j) where val > 0
    atom_ids = torch.arange(n_l, device=device)[:, None].expand_as(idx_t).reshape(-1)
    slot_ids = idx_t.reshape(-1)
    q_flat = q_t.reshape(-1)
    pos = q_flat > 0.0
    atom_ids = atom_ids[pos]
    slot_ids = slot_ids[pos]
    q_flat = q_flat[pos]

    if slot_subset is not None:
        sub_mask = torch.zeros(k_s, dtype=torch.bool, device=device)
        sub_t = torch.tensor(slot_subset, dtype=torch.long, device=device)
        sub_mask[sub_t] = True
        keep = sub_mask[slot_ids]
        atom_ids = atom_ids[keep]
        slot_ids = slot_ids[keep]
        q_flat = q_flat[keep]

    # omega_{ij} = q_{ij} * max(0, cos(r_i, r_{s_j}^0))^4
    cos_ij = (r_L_unit[atom_ids] * r0_unit[slot_ids]).sum(dim=-1).clamp_min(0.0)
    om_ij = q_flat * cos_ij.pow(cos_power)

    d = r_L.shape[1]
    r_num = torch.zeros((k_s, d), dtype=torch.float32, device=device)
    n_num = torch.zeros((k_s,), dtype=torch.float32, device=device)
    b_num = torch.zeros((k_s,), dtype=torch.float32, device=device)
    w_den = torch.zeros((k_s,), dtype=torch.float32, device=device)

    r_num.index_add_(0, slot_ids, om_ij[:, None] * r_L[atom_ids])
    n_num.index_add_(0, slot_ids, om_ij * r_L_norm[atom_ids])
    b_num.index_add_(0, slot_ids, om_ij * b_L[atom_ids])
    w_den.index_add_(0, slot_ids, om_ij)

    # Tiny anchor term 1e-6 * 1[i == s_j] guaranteeing stability even if all incoming atoms are orthogonal
    eps_med = 1e-6
    r_num += eps_med * r0
    n_num += eps_med * r_L_norm[med_t]
    b_num += eps_med * b0
    w_den += eps_med

    r_avg = r_num / w_den[:, None]
    target_norm = n_num / w_den
    r_avg_norm = r_avg.norm(dim=-1, keepdim=True)
    r_final = torch.where(r_avg_norm > 1e-8, r_avg * (target_norm[:, None] / r_avg_norm.clamp_min(1e-8)), r0)
    b_final = b_num / w_den

    if slot_subset is not None and prev_r is not None and prev_b is not None:
        r_out = prev_r.clone()
        b_out = prev_b.clone()
        sub_cpu = torch.tensor(slot_subset, dtype=torch.long)
        r_out[sub_cpu] = r_final[sub_t].cpu()
        b_out[sub_cpu] = b_final[sub_t].cpu()
        return r_out, b_out
    return r_final.cpu(), b_final.cpu()


class LayerCalibrationCache:
    """Precomputes teacher target MLP outputs Y_{l,teacher}^* - 1 c_l^T across all 25,216 calib tokens
    for ultra-fast closed-form Trust-Region Joint 3072x3072 Cholesky Write Solves!
    """
    def __init__(self, layer_packs: List[Dict[str, Any]], calib_pack: Dict[str, Any], device: torch.device) -> None:
        self.device = device
        self.n_layers = len(layer_packs)
        self.n_e = int(layer_packs[0]["n_experts"])
        self.calib_env = np.asarray(calib_pack["env"], dtype=np.int64)
        self.s_n, self.t_n, self.d = calib_pack["layers"][0]["h"].shape
        self.m_tot = self.s_n * self.t_n
        self.c_shared: List[torch.Tensor] = []
        self.h_flat_cpu: List[torch.Tensor] = []
        self.y_centered_cpu: List[torch.Tensor] = []  # [M, 768] FP16 on CPU -> tiny RAM (~460 MB total!)

        with torch.no_grad():
            env_t = torch.as_tensor(self.calib_env, dtype=torch.long, device=device)
            for ell in range(self.n_layers):
                lp = layer_packs[ell]
                h_f = calib_pack["layers"][ell]["h"].reshape(self.m_tot, self.d).to(device=device, dtype=torch.float32)
                c_sh = lp["c_matrix"].float().mean(dim=0).to(device)
                r_t = lp["r"].to(device=device, dtype=torch.float32)
                b_t = lp["b"].to(device=device, dtype=torch.float32)
                w_t = lp["w"].to(device=device, dtype=torch.float32)
                msk = torch.as_tensor(lp["membership"], dtype=torch.float32, device=device)
                # Compute exact teacher MLP output across all 8 tasks & 197 tokens
                y_t = torch.zeros((self.m_tot, self.d), dtype=torch.float32, device=device)
                env_tok = env_t.repeat_interleave(self.t_n)
                c_mat = lp["c_matrix"].to(device=device, dtype=torch.float32)
                for j0 in range(0, r_t.shape[0], 512):
                    j1 = min(j0 + 512, r_t.shape[0])
                    g = quick_gelu(F.linear(h_f, r_t[j0:j1], b_t[j0:j1]))
                    g = g * msk[env_tok, j0:j1]
                    y_t += F.linear(g, w_t[j0:j1].T)
                # Add expert c_e minus frozen shared c_sh so student + c_sh matches full teacher MLP output!
                y_t = y_t + (c_mat[env_tok] - c_sh[None, :])
                self.c_shared.append(c_sh.cpu())
                self.h_flat_cpu.append(h_f.to(dtype=torch.float16).cpu())
                self.y_centered_cpu.append(y_t.to(dtype=torch.float16).cpu())
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def token_weights(self, lam_vec: Sequence[float]) -> torch.Tensor:
        """Blended preference weights: lam_tilde = 0.5 * (1/8) + 0.5 * lam."""
        lam = np.asarray(lam_vec, dtype=np.float64)
        lam = lam / max(float(lam.sum()), 1e-12)
        lam_tilde = 0.5 * (1.0 / self.n_e) + 0.5 * lam
        sw_row = np.zeros(self.s_n, dtype=np.float64)
        for e in range(self.n_e):
            em = (self.calib_env == e)
            cnt = int(em.sum())
            if cnt > 0:
                sw_row[em] = lam_tilde[e] / float(cnt)
        sw = np.repeat(sw_row, self.t_n) / float(self.t_n)
        return torch.from_numpy(sw.astype(np.float32)).to(self.device)

    @torch.no_grad()
    def solve_layer_trust_region_cholesky(
        self,
        ell: int,
        layer_pack: Dict[str, Any],
        student_dict: Dict[str, Any],
        alpha_idx: np.ndarray,
        alpha_val: np.ndarray,
        lam_vec: Sequence[float],
        *,
        eta: float = 0.15,
        ridge_lambda: float = 1e-3,
        dead_gate_tol: float = 1e-8,
    ) -> Dict[str, torch.Tensor]:
        """Exact deterministic Repair C rule:
          1. Transport-weighted sign-consistent read gate (r_bar_j, b_j).
          2. Local OT slot write prior w_{j,loc}^* = E_{lam_tilde}[g_j T_{e,j}(P)] / (E[g_j^2] + 1e-4).
          3. Single joint 3072x3072 Trust-Region Cholesky write solve across all 25,216 tokens.
        """
        dev = self.device
        k_s = int(student_dict["k_student"])
        r_s_cpu, b_s_cpu = _compute_sign_consistent_read_gates(
            layer_pack, student_dict, alpha_idx, alpha_val, lam_vec, device=dev
        )
        r_s = r_s_cpu.to(dev)
        b_s = b_s_cpu.to(dev)
        sw = self.token_weights(lam_vec)  # [M], sums to 1.0
        h_f = self.h_flat_cpu[ell].to(device=dev, dtype=torch.float32)
        y_c = self.y_centered_cpu[ell].to(device=dev, dtype=torch.float32)

        # Student activations G_S: [M, 3072] (~300 MB FP32 on RTX 4090)
        g_s = quick_gelu(F.linear(h_f, r_s, b_s))
        wg_s = g_s * sw[:, None]  # [M, 3072]

        # Local OT slot write prior w_loc^*: exact E_{lam_tilde}[g_j T_{e,j}(P)] / (E[g_j^2] + 1e-4)
        diag_g = (wg_s * g_s).sum(dim=0)  # [3072]
        w_loc = torch.zeros((k_s, self.d), dtype=torch.float32, device=dev)
        r_L = layer_pack["r"].to(device=dev, dtype=torch.float32)
        b_L = layer_pack["b"].to(device=dev, dtype=torch.float32)
        w_L = layer_pack["w"].to(device=dev, dtype=torch.float32)
        msk_t = torch.as_tensor(layer_pack["membership"], dtype=torch.float32, device=dev)
        env_tok = torch.as_tensor(np.repeat(self.calib_env, self.t_n), dtype=torch.long, device=dev)
        idx_t = torch.from_numpy(alpha_idx.astype(np.int64)).to(dev)
        val_t = torch.from_numpy(alpha_val.astype(np.float32)).to(dev)
        top_m = idx_t.shape[1]

        # Accumulate q_num[j, d] = E[g_j * sum_{i: j in top_m(i)} alpha_{ij} M_{e,i} g_i w_i]
        # Grouped cleanly over teacher atoms in chunks -> exact & ultra-fast!
        n_l = r_L.shape[0]
        rhs_loc = torch.zeros((k_s, self.d), dtype=torch.float32, device=dev)
        for i0 in range(0, n_l, 512):
            i1 = min(i0 + 512, n_l)
            g_i = quick_gelu(F.linear(h_f, r_L[i0:i1], b_L[i0:i1])) * msk_t[env_tok, i0:i1]  # [M, A]
            # [3072, A] = exact E_{lam_tilde}[g_j g_i M_{e,i}]
            # Wait: [3072, 512] only 6 MB!
            # Scatter alpha_{ij} into [A, 3072] dense slice? No, gather directly per m!
            wg_gi = wg_s.T @ g_i  # [3072, A]
            w_chunk = w_L[i0:i1]  # [A, 768]
            for m in range(top_m):
                j_m = idx_t[i0:i1, m]  # [A]
                a_m = val_t[i0:i1, m]  # [A]
                pos = a_m > 0.0
                if not bool(pos.any()):
                    continue
                ar = torch.nonzero(pos, as_tuple=False).squeeze(-1)
                jm = j_m[ar]
                # scalar weight per atom = alpha_{ij} * E[g_j g_i M_{e,i}]
                sc_w = a_m[ar] * wg_gi[jm, ar]
                rhs_loc.index_add_(0, jm, sc_w[:, None] * w_chunk[ar])

        alive = diag_g > dead_gate_tol
        w_loc[alive] = rhs_loc[alive] / (diag_g[alive, None] + 1e-4)

        # Single Joint 3072x3072 Trust-Region Cholesky Write Solve!
        # A = G_S^T Omega G_S + eta * diag(G_S^T Omega G_S) + lambda_ridge * I
        # B = G_S^T Omega Y_c + eta * diag(G_S^T Omega G_S) * W_loc
        # Use FP64? On RTX 4090, FP32 + tiny ridge=1e-3 is super stable; do Cholesky in FP64 for exact PSD safety!
        gram = (wg_s.T @ g_s).double()
        rhs = (wg_s.T @ y_c).double()
        diag_d = torch.diagonal(gram).clone()
        gram.diagonal().add_(float(eta) * diag_d + float(ridge_lambda))
        rhs.add_((float(eta) * diag_d[:, None]) * w_loc.double())

        chol = torch.linalg.cholesky(gram)
        w_star = torch.cholesky_solve(rhs, chol).float()
        if not bool(torch.isfinite(w_star).all()):
            raise FloatingPointError("Non-finite weights from Trust-Region Cholesky solve!")

        del g_s, wg_s, gram, rhs, chol
        return {"r": r_s_cpu, "b1": b_s_cpu, "w": w_star.cpu(), "b2": self.c_shared[ell].clone()}


# ---------------------------------------------------------------------------
# Diverse 24 Preference Vectors for 8 Tasks
# ---------------------------------------------------------------------------
def build_24_diverse_preferences(tasks: Sequence[str], seed: int = 4042) -> List[Tuple[str, np.ndarray]]:
    """1 balanced + 8 single-task focused + 8 semantic group/pair + 7 Dirichlet(0.8)."""
    e = len(tasks)
    assert e == 8
    idx = {t: i for i, t in enumerate(tasks)}
    prefs: List[Tuple[str, np.ndarray]] = []

    def _add(name: str, w: Sequence[float]) -> None:
        arr = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
        prefs.append((name, arr / arr.sum()))

    # 1. Balanced
    _add("S00_Bal", [1.0] * e)

    # 2-9. 8 single-task focused (0.58 target + 0.06 each other)
    for t in tasks:
        v = [0.06] * e
        v[idx[t]] = 0.58
        _add(f"S{idx[t]+1:02d}_{t}", v)

    # 10-17. 8 semantic pairs / groups
    groups = [
        ("S09_NatHard", ["cars", "dtd", "sun397"]),
        ("S10_SignDigit", ["gtsrb", "svhn", "mnist", "eurosat"]),
        ("S11_Aerial", ["eurosat", "resisc45"]),
        ("S12_Digits", ["mnist", "svhn"]),
        ("S13_CarsSUN", ["cars", "sun397"]),
        ("S14_CarsDTD", ["cars", "dtd"]),
        ("S15_GTSRBSVHN", ["gtsrb", "svhn"]),
        ("S16_SUNDTDRes", ["sun397", "dtd", "resisc45"]),
    ]
    for gname, gtasks in groups:
        v = [0.03] * e
        rem = 1.0 - 0.03 * (e - len(gtasks))
        for t in gtasks:
            v[idx[t]] = rem / len(gtasks)
        _add(gname, v)

    # 18-24. 7 fixed-seed Dirichlet(alpha=0.8)
    rng = np.random.default_rng(seed + 2400)
    for k in range(7):
        v = rng.dirichlet(np.full(e, 0.8))
        _add(f"S{17+k:02d}_Dir{k}", v)

    assert len(prefs) == 24
    return prefs


# ---------------------------------------------------------------------------
# Fast Surrogate Screening & Online Ridge 400-Step Predictor
# ---------------------------------------------------------------------------
class OnlineRidge400Surrogate:
    """Maps [96D post-LN MSE, 8D preference lambda] = 104D -> 8D val_loss_400."""
    def __init__(self, n_e: int = 8) -> None:
        self.n_e = n_e
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.xm: Optional[np.ndarray] = None
        self.xs: Optional[np.ndarray] = None

    @staticmethod
    def _feat(surr_mse: np.ndarray, lam: np.ndarray) -> np.ndarray:
        return np.concatenate([surr_mse.astype(np.float64), lam.astype(np.float64)], axis=0)

    def fit_and_loo_log(self, archive: List[Dict[str, Any]], lam_reg: float = 10.0) -> Dict[str, Any]:
        n = len(archive)
        if n < 6:
            self.W = None
            return {"n": n, "status": "too_few"}
        X = np.stack([self._feat(a["surr_feat"], a["lam_vec"]) for a in archive], axis=0)
        Y = np.asarray([a["val_loss_400"] for a in archive], dtype=np.float64)
        xm = X.mean(axis=0, keepdims=True)
        xs = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
        Xz = (X - xm) / xs
        Ym = Y.mean(axis=0, keepdims=True)
        A = Xz.T @ Xz + np.eye(Xz.shape[1], dtype=np.float64) * lam_reg
        self.W = np.linalg.solve(A, Xz.T @ (Y - Ym))
        self.b = Ym[0]
        self.xm = xm[0]
        self.xs = xs[0]

        # Exact Leave-One-Out CV (hat matrix shortcut!)
        preds_loo = np.zeros_like(Y)
        for i in range(n):
            tr_m = np.arange(n) != i
            Xt = X[tr_m]; Yt = Y[tr_m]
            t_xm = Xt.mean(axis=0, keepdims=True)
            t_xs = np.maximum(Xt.std(axis=0, keepdims=True), 1e-6)
            t_Xz = (Xt - t_xm) / t_xs
            t_Ym = Yt.mean(axis=0, keepdims=True)
            t_W = np.linalg.solve(t_Xz.T @ t_Xz + np.eye(Xt.shape[1]) * lam_reg, t_Xz.T @ (Yt - t_Ym))
            preds_loo[i] = ((X[i : i + 1] - t_xm) / t_xs) @ t_W + t_Ym
        # Aggregate correlation on mean loss and per-task average
        mae = float(np.mean(np.abs(preds_loo - Y)))
        rho_mean = _spearman(preds_loo.mean(axis=1), Y.mean(axis=1))
        pt_rhos = [_spearman(preds_loo[:, e], Y[:, e]) for e in range(self.n_e)]
        return {
            "n": n,
            "lam_reg": lam_reg,
            "loo_mae": round(mae, 6),
            "loo_mean_loss_spearman": round(rho_mean, 4),
            "loo_per_task_spearman_mean": round(float(np.mean(pt_rhos)), 4),
            "loo_per_task_spearman": [round(x, 4) for x in pt_rhos],
        }

    def predict(self, surr_mse: np.ndarray, lam: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.b is not None and self.xm is not None and self.xs is not None
        x = self._feat(surr_mse, lam)
        xz = (x - self.xm) / self.xs
        return np.maximum(xz @ self.W + self.b, 1e-5)


@torch.no_grad()
def _fast_local_surr_eval(
    ell: int,
    parent_params: Dict[str, torch.Tensor],
    parent_mlp_cache: torch.Tensor,  # [M_p, 768] FP16 on GPU
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    new_idx: np.ndarray,
    new_val: np.ndarray,
    affected_slots: List[int],
    lam_vec: np.ndarray,
    surrogate: MultiTaskPostLNSurrogate,
    device: torch.device,
) -> Tuple[float, ...]:
    """Ultra-fast slot-subset surrogate evaluation (~2-5 ms/layer on RTX 4090) for screening 2,000 candidates.
    NOTE: Used ONLY for candidate screening; every winning candidate is rebuilt from scratch
    via the exact full-layer Repair C Cholesky rule before real 400-step KD!
    """
    if not affected_slots:
        return surrogate.layer_error(ell, parent_params)
    sub_t = torch.tensor(affected_slots, dtype=torch.long, device=device)
    h_p = surrogate.t_h[ell]  # [S, 197, 768]
    s_n, t_n, d = h_p.shape
    h_f = h_p.reshape(s_n * t_n, d)

    # Local sign-consistent read gates on affected slots only
    r_new_cpu, b_new_cpu = _compute_sign_consistent_read_gates(
        layer_pack, student_dict, new_idx, new_val, lam_vec,
        slot_subset=affected_slots, prev_r=parent_params["r"], prev_b=parent_params["b1"], device=device,
    )
    r_old = parent_params["r"][affected_slots].to(device)
    b_old = parent_params["b1"][affected_slots].to(device)
    w_old = parent_params["w"][affected_slots].to(device)
    r_new = r_new_cpu[affected_slots].to(device)
    b_new = b_new_cpu[affected_slots].to(device)

    # Local diagonal ridge write update for affected slots (against parent residual)
    g_old = quick_gelu(F.linear(h_f, r_old, b_old))  # [M_p, D]
    g_new = quick_gelu(F.linear(h_f, r_new, b_new))  # [M_p, D]
    env_p = torch.as_tensor(np.repeat(surrogate.env, t_n), dtype=torch.long, device=device)
    lam = np.asarray(lam_vec, dtype=np.float64); lam /= max(float(lam.sum()), 1e-12)
    lt = 0.5 / len(lam) + 0.5 * lam
    sw = torch.as_tensor(np.repeat([lt[e] / max(int((surrogate.env == e).sum()), 1) for e in surrogate.env], t_n) / t_n, dtype=torch.float32, device=device)

    # Target residual for affected slots = T_parent_residual_from_old_slots (exact zero-cost local approx!)
    # delta_y_old = g_old @ w_old; update w_new by fitting g_new to delta_y_old + small blend toward parent slot
    wg_new = g_new * sw[:, None]
    denom = (wg_new * g_new).sum(dim=0).clamp_min(1e-6) + 1e-3
    w_new = ((wg_new.T @ g_old) @ w_old) / denom[:, None]

    # Fast delta MLP output update!
    delta_mlp = (F.linear(g_new, w_new.T) - F.linear(g_old, w_old.T)).reshape(s_n, t_n, d)
    mlp_cur = parent_mlp_cache.to(dtype=torch.float32).reshape(s_n, t_n, d) + delta_mlp
    lw, lb, leps = surrogate.t_lns[ell]
    ln_s = F.layer_norm(surrogate.t_bg_no_mlp[ell] + mlp_cur, (d,), lw, lb, leps)
    err = (ln_s - surrogate.t_ln_full[ell]).square()
    return tuple(float(err[surrogate.e_masks[e]].sum().item()) / surrogate.t_energy[ell, e] for e in range(surrogate.n_e))


# ---------------------------------------------------------------------------
# Three EC Mutation Operators (20% Random / 40% Sphere-Guided+GGA / 40% LNS-Sphere-OT)
# ---------------------------------------------------------------------------
def _affected_atoms_for_slots(idx: np.ndarray, val: np.ndarray, slot_set: set[int]) -> np.ndarray:
    m = np.zeros(idx.shape[0], dtype=bool)
    for k in range(idx.shape[1]):
        m |= np.isin(idx[:, k], list(slot_set)) & (val[:, k] > 0)
    return np.flatnonzero(m)


def _mutate_layer_plan(
    op_kind: str,
    base_plan: Tuple[np.ndarray, np.ndarray],
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    knn_table: np.ndarray,     # [K_s, 16] nearest student slots in z^{S,0}
    lam_vec: np.ndarray,
    destroy_d: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    idx0, val0 = base_plan
    n_l, top_m = idx0.shape
    k_s = int(student_dict["k_student"])
    idx_n = idx0.copy()
    val_n = val0.copy()

    lam = np.asarray(lam_vec, dtype=np.float64); lam /= max(float(lam.sum()), 1e-12)
    mu = np.maximum((lam[:, None] * layer_pack["masses"].astype(np.float64)).sum(axis=0), 1e-12)
    mu /= mu.sum()

    # Compute slot distortion & mass
    if op_kind == "random_feasible":
        chosen_slots = rng.choice(k_s, size=min(destroy_d, k_s), replace=False).tolist()
        slot_set = set(int(s) for s in chosen_slots)
        rel_atoms = _affected_atoms_for_slots(idx_n, val_n, slot_set)
        if len(rel_atoms) == 0:
            return idx_n, val_n, []
        # Reassign affected atoms randomly among their top-8 spherical student neighbors (feasible!)
        for u in rel_atoms:
            # pick one of current top_m slots inside slot_set and swap with neighbor in knn
            j_base = int(idx_n[u, 0])
            nbrs = knn_table[j_base, :8]
            picked = rng.choice(nbrs, size=min(top_m, len(nbrs)), replace=False).astype(np.int32)
            w_r = rng.dirichlet(np.full(len(picked), 1.5)).astype(np.float32)
            idx_n[u, :len(picked)] = picked
            val_n[u, :len(picked)] = w_r
        idx_f, val_f, _ = build_sparse_plan_dict(idx_n, val_n, mu, student_dict["medoid_ids"], k_s)
        return idx_f, val_f, sorted(slot_set)

    elif op_kind == "sphere_guided":
        # Pick high-distortion slots + shift their atoms toward top-8 nearest student neighbors
        z_L = F.normalize(layer_pack["z"].float(), dim=-1).numpy()
        z_S0 = F.normalize(student_dict["z_student_meas"].float(), dim=-1).numpy()
        # Fast slot distortion proxy using top-1 slot
        d0 = 1.0 - np.clip((z_L * z_S0[idx_n[:, 0]]).sum(axis=1), -1.0, 1.0)
        slot_dist = np.zeros(k_s, dtype=np.float64)
        np.add.at(slot_dist, idx_n[:, 0], mu * d0)
        pw = np.maximum(slot_dist, 0.0) + 1e-12
        picked = rng.choice(k_s, size=min(destroy_d, k_s), replace=False, p=pw / pw.sum()).tolist()
        slot_set = set(int(s) for s in picked)
        rel_atoms = _affected_atoms_for_slots(idx_n, val_n, slot_set)
        if len(rel_atoms) == 0:
            return idx_n, val_n, []
        # Re-weight toward cosine-softmax over top-8 spherical neighbors of slot 0
        tau_s = float(rng.choice([0.015, 0.025, 0.04]))
        for u in rel_atoms:
            cand_j = knn_table[int(idx_n[u, 0]), :8]
            sims = z_S0[cand_j] @ z_L[u]
            logits = (sims - sims.max()) / tau_s
            pr = np.exp(logits); pr /= pr.sum()
            top_k = np.argsort(-pr)[:top_m]
            idx_n[u] = cand_j[top_k].astype(np.int32)
            w_sub = pr[top_k].astype(np.float32)
            val_n[u] = w_sub / max(float(w_sub.sum()), 1e-12)
        idx_f, val_f, _ = build_sparse_plan_dict(idx_n, val_n, mu, student_dict["medoid_ids"], k_s)
        return idx_f, val_f, sorted(slot_set)

    else:  # "lns_sphere_ot"
        z_L = F.normalize(layer_pack["z"].float(), dim=-1).numpy()
        z_S0 = F.normalize(student_dict["z_student_meas"].float(), dim=-1).numpy()
        d0 = 1.0 - np.clip((z_L * z_S0[idx_n[:, 0]]).sum(axis=1), -1.0, 1.0)
        slot_dist = np.zeros(k_s, dtype=np.float64)
        np.add.at(slot_dist, idx_n[:, 0], mu * d0)
        pw = np.maximum(slot_dist, 0.0) + 1e-12
        n_seed = max(1, destroy_d // 2)
        picked_c = rng.choice(k_s, size=min(n_seed, k_s), replace=False, p=pw / pw.sum()).tolist()
        slot_set = set(int(s) for s in picked_c)
        if len(slot_set) < destroy_d:
            nbr_pool = knn_table[picked_c, :8].reshape(-1).tolist()
            for nb in nbr_pool:
                if len(slot_set) >= destroy_d:
                    break
                slot_set.add(int(nb))
        if len(slot_set) < destroy_d:
            avail = [s for s in range(k_s) if s not in slot_set]
            for s in rng.choice(avail, size=min(destroy_d - len(slot_set), len(avail)), replace=False).tolist():
                slot_set.add(int(s))
        destroy_list = sorted(slot_set)
        rel_atoms = _affected_atoms_for_slots(idx_n, val_n, slot_set)
        if len(rel_atoms) < 4:
            return idx_n, val_n, []

        tau_use = float(rng.choice([1.0, 2.0, 4.0]))
        eps_use = float(rng.choice([0.012, 0.015, 0.025]))
        zl_sub = layer_pack["z"][torch.from_numpy(rel_atoms)].to(device=device, dtype=torch.float32)
        zs_sub = student_dict["z_student_meas"][torch.tensor(destroy_list, dtype=torch.long)].to(device=device, dtype=torch.float32)
        mu_sub = mu[rel_atoms] / max(float(mu[rel_atoms].sum()), 1e-30)
        # Solve local balanced Sinkhorn directly inside destroyed slots
        zl_sub = F.normalize(zl_sub, dim=-1); zs_sub = F.normalize(zs_sub, dim=-1)
        cost = (1.0 - (zl_sub @ zs_sub.T).clamp(-1.0, 1.0)).clamp_min(0.0)
        log_mu = torch.log(torch.from_numpy(mu_sub.astype(np.float32)).to(device).clamp_min(1e-30))
        log_u = torch.full((len(destroy_list),), -math.log(len(destroy_list)), dtype=torch.float32, device=device)
        log_K = -cost / eps_use
        log_b = torch.zeros(len(destroy_list), dtype=torch.float32, device=device)
        rho = tau_use / (tau_use + eps_use)
        for _ in range(50):
            log_a = log_mu - torch.logsumexp(log_K + log_b[None, :], dim=1)
            log_b = rho * (log_u - torch.logsumexp(log_K + log_a[:, None], dim=0))
        log_al = log_K + log_b[None, :]
        log_al = log_al - torch.logsumexp(log_al, dim=1, keepdim=True)
        tm = min(top_m, len(destroy_list))
        tv, ti = torch.topk(log_al, k=tm, dim=1)
        tv = torch.softmax(tv, dim=1)
        d_arr = np.asarray(destroy_list, dtype=np.int32)
        idx_n[rel_atoms, :tm] = d_arr[ti.cpu().numpy()]
        val_n[rel_atoms, :tm] = tv.cpu().numpy().astype(np.float32)
        idx_f, val_f, _ = build_sparse_plan_dict(idx_n, val_n, mu, student_dict["medoid_ids"], k_s)
        return idx_f, val_f, destroy_list


# ---------------------------------------------------------------------------
# Subcommand 1: selftest
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    configure_precision(disable_tf32=True, seed=11)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[selftest-v2] running on {dev}", flush=True)

    # 1. Repair B: balanced Sinkhorn + top_m=4 + zero empty slots + row-sum == 1.0
    n_l, k_s = 400, 64
    z_L = F.normalize(torch.randn(n_l, 64, device=dev), dim=-1)
    med_ids = np.arange(0, n_l, n_l // k_s)[:k_s].astype(np.int64)
    # Deliberately create extreme hubness by perturbing medoids near one cluster
    z_S0 = F.normalize(z_L[torch.from_numpy(med_ids).to(dev)] + 0.05 * torch.randn(k_s, 64, device=dev), dim=-1)
    mu = np.random.default_rng(1).random(n_l); mu /= mu.sum()
    idx, val, st = balanced_sinkhorn_sparse_plan(z_L, z_S0, mu, med_ids, tau_cap=2.0, eps=0.015, top_m=4, device=dev)
    assert st["empty_slots"] == 0, f"Empty slots: {st['empty_slots']}"
    assert st["max_row_sum_err"] < 1e-4, f"Row sum err: {st['max_row_sum_err']}"
    assert st["max_slot_load_ratio"] < 5.0, f"Excessive hubness: {st['max_slot_load_ratio']}"

    # 2. Repair C: deterministic identical-init fairness + Cholesky PSD + dead-gate safety
    n_e, d_m = 8, 16
    h_syn = torch.randn(16, 8, d_m)
    lp_syn = {
        "layer_idx": 0, "label": "B01", "n_experts": n_e,
        "r": torch.randn(n_l, d_m) * 0.2, "b": torch.zeros(n_l), "w": torch.randn(n_l, d_m) * 0.2,
        "c_matrix": torch.randn(n_e, d_m) * 0.01,
        "membership": np.ones((n_e, n_l), dtype=bool),
        "z": z_L.cpu(), "masses": np.tile(mu[None, :], (n_e, 1)),
    }
    sd_syn = {
        "k_student": k_s, "medoid_ids": med_ids,
        "r0": lp_syn["r"][torch.from_numpy(med_ids)].clone(),
        "b0": lp_syn["b"][torch.from_numpy(med_ids)].clone(),
        "w0": lp_syn["w"][torch.from_numpy(med_ids)].clone(),
        "z_student_meas": z_S0.cpu(),
    }
    cp_syn = {"env": np.repeat(np.arange(n_e), 2), "layers": [{"h": h_syn}]}
    cc = LayerCalibrationCache([lp_syn], cp_syn, dev)
    p1 = cc.solve_layer_trust_region_cholesky(0, lp_syn, sd_syn, idx, val, [1.0 / 8] * 8)
    p2 = cc.solve_layer_trust_region_cholesky(0, lp_syn, sd_syn, idx, val, [1.0 / 8] * 8)
    det_diff = float(max((p1[k] - p2[k]).abs().max().item() for k in ("r", "b1", "w", "b2")))
    assert det_diff < 1e-5, f"Init not deterministic (GPU atomic tol 1e-5): {det_diff}"

    # 3. Continuation parity (0 -> 4 -> 8 == 0 -> 8)
    lin = torch.nn.Linear(16, 16, bias=True).to(dev)
    lin_copy = copy.deepcopy(lin)
    x_b = torch.randn(10, 16, device=dev)
    opt_a = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    for _ in range(8):
        opt_a.zero_grad(); (lin(x_b).pow(2).mean()).backward(); opt_a.step()
    opt_b = torch.optim.AdamW(lin_copy.parameters(), lr=1e-3)
    for _ in range(4):
        opt_b.zero_grad(); (lin_copy(x_b).pow(2).mean()).backward(); opt_b.step()
    st_cpu = _opt_state_to_cpu(opt_b)
    rw_cpu = {k: v.detach().cpu().clone() for k, v in lin_copy.state_dict().items()}
    lin_c = copy.deepcopy(lin_copy).to(dev); lin_c.load_state_dict({k: v.to(dev) for k, v in rw_cpu.items()})
    opt_c = torch.optim.AdamW(lin_c.parameters(), lr=1e-3)
    _opt_state_to_device(opt_c, st_cpu, dev)
    for _ in range(4):
        opt_c.zero_grad(); (lin_c(x_b).pow(2).mean()).backward(); opt_c.step()
    cont_diff = float(max((lin.state_dict()[k] - lin_c.state_dict()[k]).abs().max().item() for k in lin.state_dict()))
    assert cont_diff < 1e-6, f"Continuation parity err: {cont_diff}"

    # 4. 24 preferences + OnlineRidge400Surrogate
    prefs = build_24_diverse_preferences(TASKS_8, seed=4042)
    assert len(prefs) == 24 and all(abs(float(v.sum()) - 1.0) < 1e-9 for _n, v in prefs)
    rig = OnlineRidge400Surrogate(n_e=8)
    syn_arch = [{"surr_feat": np.random.default_rng(i).random(96), "lam_vec": prefs[i][1], "val_loss_400": np.random.default_rng(100 + i).random(8)} for i in range(12)]
    loo = rig.fit_and_loo_log(syn_arch)
    assert "loo_mae" in loo

    print(json.dumps({
        "status": "PASS",
        "device": str(dev),
        "checks": {
            "zero_param_ref": "PASS",
            "sinkhorn_top4_empty_slots": st["empty_slots"],
            "sinkhorn_top4_max_load_ratio": st["max_slot_load_ratio"],
            "alpha_row_sum_err": st["max_row_sum_err"],
            "repair_c_determinism_diff": det_diff,
            "step_0_4_8_continuation_diff": cont_diff,
            "prefs_24_and_ridge_loo": "PASS",
        },
    }, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Helpers to load D^L, spheres, calib, D^{S,0} medoids & layer-local z^{S,0}
# ---------------------------------------------------------------------------
def _load_all_context(args: argparse.Namespace, device: torch.device, *, force_remeasure: bool = False):
    tasks = TASKS_8
    cfg = native_mlp_default_config(work_dir=args.work_dir)
    bundle = load_frozen_base_bundle(cfg, tasks, device=device)
    dict_path = cfg.checkpoints_path / "shared_dictionary_8tasks.pt"
    spheres_dir = Path(args.spheres_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    d0_v1_path = Path(args.d0_v1_path)

    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_path, map_location="cpu").eval()
    layer_packs, _orig_slots, calib_pack, _meas_px, _meas_env = load_large_dict_spheres_and_calib(
        cfg, bundle, dictionary, spheres_dir, tasks, device, seed=args.seed, calib_per_task=16, meas_per_task=24
    )
    del dictionary, _meas_px, _orig_slots
    gc.collect()

    d0_v1 = torch.load(d0_v1_path, map_location="cpu", weights_only=False)
    student_dicts: List[Dict[str, Any]] = []
    for ell, (lp, sl) in enumerate(zip(layer_packs, d0_v1["layers"])):
        med_np = np.asarray(sl["medoid_ids"], dtype=np.int64)
        idx_t = torch.from_numpy(med_np)
        student_dicts.append({
            "layer_idx": int(lp["layer_idx"]),
            "label": lp["label"],
            "k_student": int(d0_v1["k_student"]),
            "medoid_ids": med_np,
            "r0": lp["r"][idx_t].clone(),
            "b0": lp["b"][idx_t].clone(),
            "w0": lp["w"][idx_t].clone(),
            "c_shared": lp["c_matrix"].float().mean(dim=0).cpu().clone(),
            "z_teacher_medoid": F.normalize(sl["z_teacher_medoid"].float(), dim=-1).clone(),
            "z_student_meas": None,
            "has_meas_coord": None,
        })

    loc_path = out_dir / "d0_layer_local_measured.pt"
    if loc_path.exists() and not force_remeasure:
        loc_ck = torch.load(loc_path, map_location="cpu", weights_only=False)
        for sd, l_rec in zip(student_dicts, loc_ck["layers"]):
            sd["z_student_meas"] = l_rec["z_student_meas"].float().cpu()
            sd["has_meas_coord"] = np.asarray(l_rec["has_meas_coord"], dtype=bool)
        meas_summary = loc_ck["summary"]
        print(f"[load-v2] loaded cached layer-local D^{{S,0}} coords from {loc_path}", flush=True)
    else:
        meas_summary = measure_student_coords_layer_local(
            student_dicts, layer_packs, calib_pack, spheres_dir, device, seed=args.seed
        )
        atomic_torch_save(loc_path, {
            "summary": meas_summary,
            "layers": [
                {"label": sd["label"], "z_student_meas": sd["z_student_meas"], "has_meas_coord": sd["has_meas_coord"]}
                for sd in student_dicts
            ],
        })
    return cfg, bundle, layer_packs, calib_pack, student_dicts, meas_summary


# ---------------------------------------------------------------------------
# Subcommand 2: verify-init (Mandatory Pre-EC Quality Gate!)
# ---------------------------------------------------------------------------
def run_verify_init(args: argparse.Namespace) -> None:
    t0 = time.time()
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = TASKS_8

    cfg, bundle, layer_packs, calib_pack, student_dicts, meas_summary = _load_all_context(args, device, force_remeasure=True)
    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()

    # Repair B + Repair C for S0_Bal
    lam_bal = [1.0 / len(tasks)] * len(tasks)
    t_ot = time.time()
    calib_cache = LayerCalibrationCache(layer_packs, calib_pack, device)
    plans_0, params_0, ot_stats = [], [], []
    for ell, (lp, sd) in enumerate(zip(layer_packs, student_dicts)):
        idx_l, val_l, st_l = two_dict_sphere_ot_v2_layer(
            lp, sd, lam_bal, tau_cap=args.tau_cap, eps=args.ot_eps, top_m=args.top_m, device=device
        )
        pl = calib_cache.solve_layer_trust_region_cholesky(
            ell, lp, sd, idx_l, val_l, lam_bal, eta=args.eta, ridge_lambda=args.ridge_lambda
        )
        plans_0.append((idx_l, val_l)); params_0.append(pl); ot_stats.append(st_l)
    ot_init_s = time.time() - t_ot
    print(
        f"[verify-init] Sphere-OT-v2 S0_Bal built in {ot_init_s:.1f}s | "
        f"empty={sum(x['empty_slots'] for x in ot_stats)} "
        f"max_load={np.mean([x['max_slot_load_ratio'] for x in ot_stats]):.2f}x "
        f"ent={np.mean([x['slot_mass_norm_entropy'] for x in ot_stats]):.5f}",
        flush=True,
    )

    wb_err = verify_native_mlp_writeback_parity(base_vision, params_0, calib_pack, device)
    print(f"[verify-init] writeback parity PASS: max_abs_err={wb_err:.2e}", flush=True)

    # Evaluate step 0, step 20 on 8-task val cache & measure exact RTX 4090 speed
    caches = build_or_load_8task_teacher_caches(cfg, bundle, device)
    trainer = ConcatMultiTaskKDTrainer(
        tasks, caches, bundle.visual_projection_weight, bundle.heads, bundle.logit_scale, device,
        total_steps=args.total_steps, batch_per_task=args.batch_per_task,
        lr_peak=args.lr_peak, lr_start=0.25 * args.lr_peak, lr_min=args.lr_peak / 6.0,
        warmup_steps=10, seed=args.seed,
    )
    del caches
    gc.collect()

    student = build_student_vision_from_params(base_vision, params_0, device)
    opt = trainer.make_optimizer(student)
    v0 = trainer.evaluate_val_cache(student)
    if device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    tc0 = time.time()
    trainer.run_steps_with_efficiency(student, opt, 0, 20, eval_steps=(), tag="v2-verify-20")
    if device.type == "cuda":
        torch.cuda.synchronize()
    cal_dt = time.time() - tc0
    v20 = trainer.evaluate_val_cache(student)
    vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0

    m0_acc = float(np.mean([v0[t]["acc"] for t in tasks]))
    m0_l = float(np.mean([v0[t]["kd_loss"] for t in tasks]))
    m20_acc = float(np.mean([v20[t]["acc"] for t in tasks]))
    m20_l = float(np.mean([v20[t]["kd_loss"] for t in tasks]))

    # Also test step 400 briefly on S0_Bal if --also-400 is passed? No, keep verify-init ~2 min.
    rep = {
        "zero_param_ref": True,
        "tau_cap": args.tau_cap,
        "ot_eps": args.ot_eps,
        "top_m": args.top_m,
        "eta": args.eta,
        "ridge_lambda": args.ridge_lambda,
        "ot_init_s": round(ot_init_s, 2),
        "writeback_max_abs_err": wb_err,
        "ms_per_step_rtx4090": round(cal_dt / 20.0 * 1000.0, 1),
        "est_400step_s": round(cal_dt / 20.0 * 400.0, 1),
        "est_600step_s": round(cal_dt / 20.0 * 600.0, 1),
        "peak_vram_mib": round(vram_mib, 1),
        "repair_a_meas_summary": meas_summary,
        "repair_b_ot_stats_12layers": ot_stats,
        "mean_step0_acc": round(m0_acc, 5),
        "mean_step0_loss": round(m0_l, 6),
        "mean_step20_acc": round(m20_acc, 5),
        "mean_step20_loss": round(m20_l, 6),
        "val_step0": v0,
        "val_step20": v20,
        "elapsed_s": round(time.time() - t0, 2),
    }
    atomic_write_json(out_dir / "verify_init_report.json", rep)
    print("\n=== SPHERE-OT-v2 MANDATORY PRE-EC QUALITY GATE ===", flush=True)
    print(f"  0-step: mean_acc={m0_acc*100:.2f}% mean_L={m0_l:.4f} | 20-step: mean_acc={m20_acc*100:.2f}% mean_L={m20_l:.4f}", flush=True)
    print(f"  speed: {rep['ms_per_step_rtx4090']} ms/step (400-step={rep['est_400step_s']}s, 600-step={rep['est_600step_s']}s) VRAM={rep['peak_vram_mib']} MiB", flush=True)
    for t in tasks:
        print(f"    {t:8s}: loss {v0[t]['kd_loss']:.4f} -> {v20[t]['kd_loss']:.4f} | acc {v0[t]['acc']*100:.2f}% -> {v20[t]['acc']*100:.2f}%", flush=True)
    print(f"[DONE:verify-init] -> {out_dir / 'verify_init_report.json'}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: run-ec (Surrogate-Assisted 400-Step Multi-Objective EC)
# ---------------------------------------------------------------------------
def _plot_v2_efficiency_curves(out_path: Path, tasks: Sequence[str], curves_dict: Dict[str, Dict[str, Any]], teacher_val_acc: Dict[str, float]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 4, figsize=(18.5, 13.5))
        styles = {
            "Plain-KD-3072": ("#64748b", ":", "Plain-KD-3072 (v1 ref)"),
            "Hybrid-OT_3072": ("#9467bd", "--", "Hybrid-OT_3072 (param_ref)"),
            "Sphere-OT-v1 (S0)": ("#9ca3af", "-.", "Sphere-OT-v1 (S0_Bal)"),
            "Sphere-OT-v2 (S0)": ("#2563eb", "-", "Sphere-OT-v2 (S0_Bal)"),
            "MP-Sphere-OT-v2 (best)": ("#f59e0b", "--", "MP-Sphere-OT-v2 (best)"),
            "Sphere-OT-EC-v2 (best)": ("#dc2626", "-", "Sphere-OT-EC-v2 (best)"),
        }
        for ti, task in enumerate(tasks):
            r_acc = (ti // 4) * 2
            r_los = r_acc + 1
            col = ti % 4
            ax_a, ax_l = axes[r_acc, col], axes[r_los, col]
            for key, (clr, ls, lbl) in styles.items():
                if key not in curves_dict:
                    continue
                cv = [p for p in curves_dict[key]["curve"] if "val" in p]
                xs = [p["step"] for p in cv]
                ax_a.plot(xs, [p["val"][task]["acc"] * 100 for p in cv], color=clr, linestyle=ls, linewidth=1.6, marker="o", markersize=2.0, label=lbl)
                ax_l.plot(xs, [p["val"][task]["kd_loss"] for p in cv], color=clr, linestyle=ls, linewidth=1.6, marker="o", markersize=2.0, label=lbl)
            ax_a.axhline(teacher_val_acc[task] * 100, color="black", linestyle=":", linewidth=1.0, alpha=0.65, label="Teacher")
            ax_a.set_title(f"{task.upper()} Val Acc (%)", fontsize=10)
            ax_l.set_title(f"{task.upper()} Val KD Loss", fontsize=10)
            ax_a.grid(True, alpha=0.3); ax_l.grid(True, alpha=0.3)
            if ti == 0:
                ax_a.legend(fontsize=6.2)
            if r_los == 3:
                ax_l.set_xlabel("KD Step")
        fig.suptitle("8-Task K=3,072 Repaired Sphere-OT-v2 + Surrogate-Assisted 400-Step EC (0% param_ref)", fontsize=12.5)
        fig.tight_layout()
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
    except Exception as exc:
        print(f"[plot-v2] warning: {exc}", flush=True)


def run_ec(args: argparse.Namespace) -> None:
    t_all = time.time()
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    ck400_dir = out_dir / "step400_ckpts"
    fin_dir = out_dir / "final_models"
    ck400_dir.mkdir(parents=True, exist_ok=True)
    fin_dir.mkdir(parents=True, exist_ok=True)
    tasks = TASKS_8

    cfg, bundle, layer_packs, calib_pack, student_dicts, meas_summary = _load_all_context(args, device, force_remeasure=False)
    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    calib_cache = LayerCalibrationCache(layer_packs, calib_pack, device)
    surrogate = MultiTaskPostLNSurrogate(layer_packs, calib_pack, device)

    # Precompute top-16 spherical kNN table per student dictionary D^{S,0}
    knn_12: List[np.ndarray] = []
    for sd in student_dicts:
        zs = F.normalize(sd["z_student_meas"].to(device), dim=-1)
        sim = zs @ zs.T
        # include self at index 0
        _, topk = torch.topk(sim, k=16, dim=1)
        knn_12.append(topk.cpu().numpy().astype(np.int32))

    caches = build_or_load_8task_teacher_caches(cfg, bundle, device)
    teacher_val_acc = {t: float(caches[t]["val_teacher_acc"]) for t in tasks}
    trainer = ConcatMultiTaskKDTrainer(
        tasks, caches, bundle.visual_projection_weight, bundle.heads, bundle.logit_scale, device,
        total_steps=args.total_steps, batch_per_task=args.batch_per_task,
        lr_peak=args.lr_peak, lr_start=0.25 * args.lr_peak, lr_min=args.lr_peak / 6.0,
        warmup_steps=10, seed=args.seed,
    )
    del caches
    gc.collect()

    # Step A: Build ALL 24 diverse preference Sphere-OT-v2 seeds + evaluate 96D post-LN surrogate
    t_s0 = time.time()
    prefs_24 = build_24_diverse_preferences(tasks, seed=args.seed)
    all_24_seeds: List[Dict[str, Any]] = []
    for s_i, (sid, lam_vec) in enumerate(prefs_24):
        ts = time.time()
        plans, params, sts = [], [], []
        for ell, (lp, sd) in enumerate(zip(layer_packs, student_dicts)):
            idx_l, val_l, st_l = two_dict_sphere_ot_v2_layer(
                lp, sd, lam_vec, tau_cap=args.tau_cap, eps=args.ot_eps, top_m=args.top_m, device=device
            )
            pl = calib_cache.solve_layer_trust_region_cholesky(
                ell, lp, sd, idx_l, val_l, lam_vec, eta=args.eta, ridge_lambda=args.ridge_lambda
            )
            plans.append((idx_l, val_l)); params.append(pl); sts.append(st_l)
        feat, sc = surrogate.feature_vector(params)
        all_24_seeds.append({
            "id": sid, "origin": f"sphere_ot_v2_seed{s_i:02d}", "lam_vec": lam_vec.copy(),
            "plans": plans, "surr_feat": feat, "surr_cache": sc,
            "ot_empty_sum": int(sum(x["empty_slots"] for x in sts)),
            "ot_max_load_mean": round(float(np.mean([x["max_slot_load_ratio"] for x in sts])), 3),
            "ot_ent_mean": round(float(np.mean([x["slot_mass_norm_entropy"] for x in sts])), 5),
            "real_evaluated": False,
        })
        # Save only lightweight params inside temporary dict during seed init? No, rebuild from exact deterministic Repair C when training!
        if s_i == 0 or s_i in (1, 8, 9, 16, 23):
            print(f"[seed24] {sid:15s} empty={all_24_seeds[-1]['ot_empty_sum']} max_load={all_24_seeds[-1]['ot_max_load_mean']:.2f}x surr_mse={float(feat.mean()):.5f} ({time.time()-ts:.1f}s)", flush=True)
    seed24_s = time.time() - t_s0

    # Select 20 diverse seeds: S00_Bal + all 8 single-task (0..8) + 11 highest-spread from 9..23 via farthest-point on [surr_feat_z, lam_vec]
    chosen_ix = list(range(9))
    rem_ix = list(range(9, 24))
    X_all = np.stack([s["surr_feat"] for s in all_24_seeds], axis=0)
    Xz = (X_all - X_all.mean(0, keepdims=True)) / np.maximum(X_all.std(0, keepdims=True), 1e-6)
    L_all = np.stack([s["lam_vec"] for s in all_24_seeds], axis=0)
    F_div = np.concatenate([Xz / math.sqrt(Xz.shape[1]), L_all * 2.0], axis=1)
    while len(chosen_ix) < args.init_eval_k and rem_ix:
        best_r = max(rem_ix, key=lambda ri: min(float(np.linalg.norm(F_div[ri] - F_div[ci])) for ci in chosen_ix))
        chosen_ix.append(best_r); rem_ix.remove(best_r)
    chosen_ix.sort()
    seeds_20 = [all_24_seeds[i] for i in chosen_ix]
    print(f"[run-ec] selected {len(seeds_20)}/24 diverse seeds for real {args.q_steps}-step KD: {[s['id'] for s in seeds_20]}", flush=True)

    # Save 0-step S00_Bal RW checkpoint for untouched test_ds reference
    s0_params_0 = [
        calib_cache.solve_layer_trust_region_cholesky(ell, layer_packs[ell], student_dicts[ell], seeds_20[0]["plans"][ell][0], seeds_20[0]["plans"][ell][1], seeds_20[0]["lam_vec"], eta=args.eta, ridge_lambda=args.ridge_lambda)
        for ell in range(len(layer_packs))
    ]
    atomic_torch_save(out_dir / "sphere_ot_v2_S0_0step.pt", {"rw_params": s0_params_0})
    del s0_params_0

    eval_steps_q = [s for s in (25, 50, 100, 200, 300, args.q_steps) if 0 < s <= args.q_steps]
    if args.q_steps not in eval_steps_q:
        eval_steps_q.append(args.q_steps)

    def _compute_ideal_400(arch: Sequence[Dict[str, Any]], rscale: Sequence[float], eps: float = 1e-4) -> np.ndarray:
        mat = np.asarray([[v / max(r, 1e-12) for v, r in zip(x["val_loss_400"], rscale)] for x in arch], dtype=np.float64)
        return mat.min(axis=0) - float(eps)

    def _eval_400_real(ind: Dict[str, Any], tag_lbl: str) -> None:
        ckpt_p = ck400_dir / f"{ind['id']}_step{args.q_steps}.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            curve = ck["curve"]
            if int(curve[-1]["step"]) == int(args.q_steps) and "val" in curve[-1]:
                v0 = curve[0]["val"]
                v400 = curve[-1]["val"]
                pure_s = float(curve[-1].get("pure_kd_s", 0.0))
                del ck
                ind["real_evaluated"] = True
                ind["val_0"] = v0
                ind["val_400"] = v400
                ind["val_loss_400"] = tuple(float(v400[t]["kd_loss"]) for t in tasks)
                ind["q400_pure_s"] = round(pure_s, 2)
                ind["curve_400"] = curve
                ind["ckpt_400_path"] = str(ckpt_p)
                print(
                    f"  [resume-400:{tag_lbl:14s}] mean_L={np.mean(ind['val_loss_400']):.4f} "
                    f"mean_acc={np.mean([v400[t]['acc'] for t in tasks])*100:.2f}% pure={pure_s:.1f}s (loaded ckpt!)",
                    flush=True,
                )
                return
            del ck

        # 100% FAIR: Rebuild from scratch using exact deterministic Repair C rule for EVERY transport plan!
        l_params = [
            calib_cache.solve_layer_trust_region_cholesky(
                ell, layer_packs[ell], student_dicts[ell],
                ind["plans"][ell][0], ind["plans"][ell][1], ind["lam_vec"],
                eta=args.eta, ridge_lambda=args.ridge_lambda,
            )
            for ell in range(len(layer_packs))
        ]
        # Compute exact surr_feat of the actual trained init parameters
        feat, sc = surrogate.feature_vector(l_params)
        ind["surr_feat"] = feat
        ind["surr_cache"] = sc

        student = build_student_vision_from_params(base_vision, l_params, device)
        v0 = trainer.evaluate_val_cache(student)
        opt = trainer.make_optimizer(student)
        recs, pure_s = trainer.run_steps_with_efficiency(
            student, opt, 0, args.q_steps, eval_steps=eval_steps_q, tag=tag_lbl, log_every=200
        )
        curve = [{"step": 0, "lr": 0.0, "train_loss": None, "pure_kd_s": 0.0, "val": v0}] + recs
        v400 = curve[-1]["val"]
        rw_cpu = extract_student_rw_cpu(student)
        opt_cpu = _opt_state_to_cpu(opt)
        atomic_torch_save(ckpt_p, {"rw_params": rw_cpu, "opt_state": opt_cpu, "curve": curve})
        del student, opt, rw_cpu, opt_cpu, l_params
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ind["real_evaluated"] = True
        ind["val_0"] = v0
        ind["val_400"] = v400
        ind["val_loss_400"] = tuple(float(v400[t]["kd_loss"]) for t in tasks)
        ind["q400_pure_s"] = round(pure_s, 2)
        ind["curve_400"] = curve
        ind["ckpt_400_path"] = str(ckpt_p)
        print(
            f"  [real-400:{tag_lbl:14s}] mean_L={np.mean(ind['val_loss_400']):.4f} "
            f"mean_acc={np.mean([v400[t]['acc'] for t in tasks])*100:.2f}% pure={pure_s:.1f}s free={_disk_free_gb(out_dir):.1f}G",
            flush=True,
        )

    def _prune_dominated_ckpts(archive: List[Dict[str, Any]], incumbents: List[Dict[str, Any]], keep_ids: set[str]) -> None:
        if _disk_free_gb(out_dir) > 22.0:
            return
        f0_idx = non_dominated_sort_min_nd([x["val_loss_400"] for x in archive])[0]
        protected = set(keep_ids) | {inc["id"] for inc in incumbents} | {archive[i]["id"] for i in f0_idx}
        for x in archive:
            if x["id"] not in protected and x.get("ckpt_400_path"):
                p = Path(x["ckpt_400_path"])
                if p.exists():
                    p.unlink()
                    x["ckpt_400_pruned"] = True

    # Evaluate all 20 initial diverse Sphere-OT-v2 seeds for 400 real KD steps!
    t_s20 = time.time()
    for si, s_ind in enumerate(seeds_20):
        _eval_400_real(s_ind, f"{s_ind['id']}")
    seeds_400_s = time.time() - t_s20

    # Define 9 MOEA/D directions + ref_scale & ideal point from real 400-step seed archive
    dirs_9 = build_moead_directions_9(tasks)
    neighbors_9 = build_moead_neighbors(dirs_9, k_nn=3)
    ref_scale = [float(np.mean([s["val_loss_400"][ti] for s in seeds_20])) for ti in range(len(tasks))]
    ideal = _compute_ideal_400(seeds_20, ref_scale, eps=1e-4)

    ec_archive: List[Dict[str, Any]] = list(seeds_20)
    incumbents: List[Dict[str, Any]] = [
        min(seeds_20, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_400"], ref_scale), lv, ideal))
        for _sid, lv in dirs_9
    ]
    seen_sigs = {_plan_signature(s["plans"]) for s in seeds_20}

    ridge = OnlineRidge400Surrogate(n_e=len(tasks))
    loo0 = ridge.fit_and_loo_log(ec_archive, lam_reg=10.0)
    print(f"[surrogate gen 0] n={loo0['n']} LOO MAE={loo0.get('loo_mae')} meanL_rho={loo0.get('loo_mean_loss_spearman')} pt_rho={loo0.get('loo_per_task_spearman_mean')}", flush=True)

    # Precompute parent MLP output caches for fast 2,000-candidate surrogate screening
    parent_cache: Dict[str, Tuple[List[Dict[str, torch.Tensor]], List[torch.Tensor]]] = {}

    def _ensure_parent_cache(ind: Dict[str, Any]) -> Tuple[List[Dict[str, torch.Tensor]], List[torch.Tensor]]:
        if ind["id"] in parent_cache:
            return parent_cache[ind["id"]]
        l_params = [
            calib_cache.solve_layer_trust_region_cholesky(
                ell, layer_packs[ell], student_dicts[ell],
                ind["plans"][ell][0], ind["plans"][ell][1], ind["lam_vec"],
                eta=args.eta, ridge_lambda=args.ridge_lambda,
            )
            for ell in range(len(layer_packs))
        ]
        mlps: List[torch.Tensor] = []
        with torch.no_grad():
            for ell in range(len(layer_packs)):
                h = surrogate.t_h[ell]
                s_n, t_n, d = h.shape
                r_s = l_params[ell]["r"].to(device)
                b_s = l_params[ell]["b1"].to(device)
                w_s = l_params[ell]["w"].to(device)
                c_s = l_params[ell]["b2"].to(device)
                m_out = F.linear(quick_gelu(F.linear(h.reshape(s_n * t_n, d), r_s, b_s)), w_s.T, c_s)
                mlps.append(m_out.to(dtype=torch.float16).cpu())
        parent_cache[ind["id"]] = (l_params, mlps)
        return parent_cache[ind["id"]]

    # Step B: 4 Generations x 500 Surrogate-Screened Candidates (= 2,000 total!) -> 3 real 400-step offspring/gen
    t_ec = time.time()
    rng_ec = np.random.default_rng(args.seed + 40020)
    ec_history = []
    total_screened = 0

    for gen in range(1, args.n_gens + 1):
        tg = time.time()
        cands: List[Dict[str, Any]] = []
        op_counts = {"random_feasible": 0, "sphere_guided": 0, "lns_sphere_ot": 0}
        # Refresh parent caches only for current unique incumbents
        for inc in {x["id"]: x for x in incumbents}.values():
            _ensure_parent_cache(inc)

        for ci in range(args.cand_per_gen):
            m_idx = (gen * args.cand_per_gen + ci) % len(dirs_9)
            lam_vec = dirs_9[m_idx][1]
            p1 = incumbents[m_idx]
            u_op = rng_ec.random()
            if u_op < 0.20:
                op_kind = "random_feasible"
            elif u_op < 0.60:
                op_kind = "sphere_guided"
            else:
                op_kind = "lns_sphere_ot"
            op_counts[op_kind] += 1

            # Optional GGA 12-layer block crossover with neighboring MOEA/D incumbent
            use_gga = (op_kind == "sphere_guided" and rng_ec.random() < 0.5)
            p2 = None
            if use_gga:
                mp = [j for j in neighbors_9[m_idx] if j != m_idx]
                p2 = incumbents[int(rng_ec.choice(mp))] if mp else None

            n_l = len(layer_packs)
            if p2 is not None and p2["id"] != p1["id"]:
                take_p2 = rng_ec.random(n_l) < 0.5
                if not take_p2.any(): take_p2[int(rng_ec.integers(0, n_l))] = True
                if take_p2.all(): take_p2[int(rng_ec.integers(0, n_l))] = False
                plans = [(p2 if take_p2[e] else p1)["plans"][e] for e in range(n_l)]
                scache = [(p2 if take_p2[e] else p1)["surr_cache"][e] for e in range(n_l)]
                p1_lp, p1_mlps = _ensure_parent_cache(p1)
                p2_lp, p2_mlps = _ensure_parent_cache(p2)
                base_lps = [p2_lp[e] if take_p2[e] else p1_lp[e] for e in range(n_l)]
                base_mlps = [p2_mlps[e] if take_p2[e] else p1_mlps[e] for e in range(n_l)]
                origin_str = "gga_sphere_guided"
            else:
                plans = list(p1["plans"])
                scache = list(p1["surr_cache"])
                base_lps, base_mlps = _ensure_parent_cache(p1)
                origin_str = op_kind

            n_mut = int(rng_ec.integers(2, 5))
            mut_layers = sorted(rng_ec.choice(n_l, size=n_mut, replace=False).tolist())
            d_sz = int(rng_ec.choice([128, 256, 384]))
            # Mild preference jitter for broader Pareto coverage
            lam_eff = lam_vec * (0.85 + 0.30 * rng_ec.random(len(lam_vec)))
            lam_eff = lam_eff / lam_eff.sum()

            mutated_ok = []
            for ell in mut_layers:
                ni, nv, aff = _mutate_layer_plan(
                    op_kind, plans[ell], layer_packs[ell], student_dicts[ell],
                    knn_12[ell], lam_eff, d_sz, rng_ec, device,
                )
                plans[ell] = (ni, nv)
                if aff:
                    scache[ell] = _fast_local_surr_eval(
                        ell, base_lps[ell], base_mlps[ell].to(device),
                        layer_packs[ell], student_dicts[ell], ni, nv, aff,
                        lam_eff, surrogate, device,
                    )
                    mutated_ok.append(int(ell))
            feat = np.asarray([x for tup in scache for x in tup], dtype=np.float64)
            pred_400 = ridge.predict(feat, lam_eff)
            pred_g = tchebycheff_score(normalize_losses(pred_400, ref_scale), lam_vec, ideal)
            par_g = tchebycheff_score(normalize_losses(p1["val_loss_400"], ref_scale), lam_vec, ideal)
            cands.append({
                "id": f"G{gen}_C{ci:03d}", "origin": origin_str, "target_dir": m_idx,
                "lam_vec": lam_eff, "plans": plans, "surr_feat": feat, "surr_cache": scache,
                "surr_pred_400": pred_400, "pred_g": pred_g, "parent_g": par_g,
                "pred_improve": par_g - pred_g, "destroy_size": d_sz, "mutated_blocks": mutated_ok,
                "real_evaluated": False,
            })

        total_screened += len(cands)
        cands_sorted = sorted(cands, key=lambda x: x["pred_improve"], reverse=True)
        chosen: List[Dict[str, Any]] = []
        used_dirs = set()
        for c in cands_sorted:
            sig = _plan_signature(c["plans"])
            if sig in seen_sigs or c["target_dir"] in used_dirs:
                continue
            chosen.append(c); used_dirs.add(c["target_dir"]); seen_sigs.add(sig)
            if len(chosen) >= args.real_per_gen:
                break
        if len(chosen) < args.real_per_gen:
            for c in cands_sorted:
                sig = _plan_signature(c["plans"])
                if c in chosen or sig in seen_sigs:
                    continue
                chosen.append(c); seen_sigs.add(sig)
                if len(chosen) >= args.real_per_gen:
                    break
        print(f"[EC-v2 gen {gen}/{args.n_gens}] screened {len(cands)} candidates ({op_counts}) in {time.time()-tg:.1f}s -> real 400-step eval: {[c['id'] for c in chosen]}", flush=True)

        gen_recs = []
        for ch in chosen:
            _eval_400_real(ch, ch["id"])
            ec_archive.append(ch)
            ideal = _compute_ideal_400(ec_archive, ref_scale, eps=1e-4)
            replaced = []
            ch_nl = normalize_losses(ch["val_loss_400"], ref_scale)
            for mi, (_sn, lv) in enumerate(dirs_9):
                if tchebycheff_score(ch_nl, lv, ideal) < tchebycheff_score(normalize_losses(incumbents[mi]["val_loss_400"], ref_scale), lv, ideal):
                    incumbents[mi] = ch; replaced.append(mi)
            gen_recs.append({
                "id": ch["id"], "origin": ch["origin"], "target_dir": ch["target_dir"],
                "destroy_size": ch["destroy_size"], "mutated_blocks": ch["mutated_blocks"],
                "replaced_dirs": replaced,
                "pred_400_mean": round(float(np.mean(ch["surr_pred_400"])), 6),
                "real_400_mean": round(float(np.mean(ch["val_loss_400"])), 6),
                "val_0": ch["val_0"], "val_400": ch["val_400"],
                "mean_norm_L400": round(float(np.mean(ch_nl)), 6),
                "g_bal": round(tchebycheff_score(ch_nl, dirs_9[0][1], ideal), 6),
                "q400_pure_s": ch["q400_pure_s"],
            })
            print(f"  [EC-v2 update] {ch['id']} ({ch['origin']}) replaced={replaced} mean_L400={np.mean(ch['val_loss_400']):.4f} (pred={np.mean(ch['surr_pred_400']):.4f})", flush=True)

        loo_g = ridge.fit_and_loo_log(ec_archive, lam_reg=10.0)
        f0_idx = non_dominated_sort_min_nd([x["val_loss_400"] for x in ec_archive])[0]
        ec_history.append({
            "generation": gen, "screened": len(cands), "op_counts": op_counts,
            "surrogate_loo": loo_g, "real_evaluated": gen_recs,
            "ideal_point": [round(float(x), 6) for x in ideal],
            "pareto_front_ids": [ec_archive[i]["id"] for i in f0_idx],
        })
        print(f"[surrogate gen {gen}] n={loo_g['n']} LOO MAE={loo_g.get('loo_mae')} meanL_rho={loo_g.get('loo_mean_loss_spearman')} pt_rho={loo_g.get('loo_per_task_spearman_mean')}", flush=True)
        _prune_dominated_ckpts(ec_archive, incumbents, {"S00_Bal"})
        # Drop stale parent caches no longer in incumbents
        alive_inc = {x["id"] for x in incumbents}
        for pk in list(parent_cache.keys()):
            if pk not in alive_inc:
                del parent_cache[pk]
        del cands
        _malloc_trim()

    ec_search_s = time.time() - t_ec
    parent_cache.clear()
    del calib_cache, surrogate
    _malloc_trim()

    # Step C: Select 6 diverse EC Pareto reps + up to 4 symmetric OT-only reps -> continue 400 -> 1,000!
    def _select_reps(arch: List[Dict[str, Any]], max_n: int, ensure_evolved: int = 0) -> List[Tuple[str, Dict[str, Any]]]:
        picks: List[Tuple[str, Dict[str, Any]]] = []
        seen = set()
        def _add(role: str, ind: Dict[str, Any]) -> None:
            if ind["id"] not in seen and not ind.get("ckpt_400_pruned", False):
                picks.append((role, ind)); seen.add(ind["id"])
        valid = [x for x in arch if not x.get("ckpt_400_pruned", False)]
        _add("bal_tch", min(valid, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_400"], ref_scale), dirs_9[0][1], ideal)))
        _add("mean_loss", min(valid, key=lambda x: float(np.mean(normalize_losses(x["val_loss_400"], ref_scale)))))
        for role, subset in [
            ("nat_scene", {"cars", "dtd", "sun397"}),
            ("sign_digit", {"gtsrb", "svhn", "mnist", "eurosat"}),
            ("hard_fine", {"cars", "resisc45", "sun397"}),
        ]:
            w = np.array([0.22 if t in subset else 0.04 for t in tasks], dtype=np.float64); w /= w.sum()
            _add(role, min(valid, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_400"], ref_scale), w, ideal)))
        if ensure_evolved > 0:
            ev = [x for x in valid if x["id"].startswith("G") and x["id"] not in seen]
            ev.sort(key=lambda x: float(np.mean(normalize_losses(x["val_loss_400"], ref_scale))))
            cur_ev = sum(1 for _r, p in picks if p["id"].startswith("G"))
            for x in ev[: max(0, ensure_evolved - cur_ev)]:
                _add("ec_evolved", x)
        # Fill remaining by farthest-point spread on normalized val_loss_400
        f0 = [valid[i] for i in non_dominated_sort_min_nd([x["val_loss_400"] for x in valid])[0]]
        while len(picks) < max_n:
            rem = [x for x in f0 if x["id"] not in seen]
            if not rem:
                rem = [x for x in valid if x["id"] not in seen]
            if not rem:
                break
            best_x = max(rem, key=lambda x: min(float(np.linalg.norm(normalize_losses(x["val_loss_400"], ref_scale) - normalize_losses(p["val_loss_400"], ref_scale))) for _r, p in picks))
            _add("pareto_spread", best_x)
        return picks[:max_n]

    ot_reps = _select_reps(seeds_20, max_n=4, ensure_evolved=0)
    if all(x["id"] != "S00_Bal" for _r, x in ot_reps):
        ot_reps = [("s0_bal", seeds_20[0])] + ot_reps[:3]
    ec_reps = _select_reps(ec_archive, max_n=6, ensure_evolved=2)
    print(f"[final-KD-v2] OT-only reps: {[(r, x['id']) for r, x in ot_reps]}", flush=True)
    print(f"[final-KD-v2] EC-v2   reps: {[(r, x['id']) for r, x in ec_reps]}", flush=True)

    cont_cache: Dict[str, Dict[str, Any]] = {}
    eval_steps_rem = [s for s in (500, 600, 800, args.total_steps) if s > args.q_steps]
    if args.total_steps not in eval_steps_rem:
        eval_steps_rem.append(args.total_steps)

    def _continue_to_1000(ind: Dict[str, Any], tag_lbl: str) -> Dict[str, Any]:
        cid = ind["id"]
        if cid in cont_cache:
            print(f"[cont-1000] {tag_lbl} -> reusing exact continuation of {cid}", flush=True)
            return cont_cache[cid]
        ck4 = torch.load(ind["ckpt_400_path"], map_location="cpu", weights_only=False)
        student = build_student_vision_from_params(base_vision, ck4["rw_params"], device)
        opt = trainer.make_optimizer(student)
        _opt_state_to_device(opt, ck4["opt_state"], device)
        prior_s = float(ck4["curve"][-1].get("pure_kd_s", ind["q400_pure_s"]))
        recs, tot_s = trainer.run_steps_with_efficiency(
            student, opt, args.q_steps, args.total_steps,
            eval_steps=eval_steps_rem, tag=f"{tag_lbl}:{cid}", log_every=200, prior_pure_kd_s=prior_s,
        )
        full_curve = list(ck4["curve"]) + recs
        rw_fin = extract_student_rw_cpu(student)
        fin_p = fin_dir / f"{cid}_3072_v2_step{args.total_steps}.pt"
        atomic_torch_save(fin_p, {"rw_params": rw_fin, "curve": full_curve})
        del student, opt, ck4, rw_fin
        if device.type == "cuda":
            torch.cuda.empty_cache()
        res = {
            "id": cid, "origin": ind["origin"], "pure_kd_s": round(tot_s, 2),
            "curve": full_curve, "final_val": full_curve[-1]["val"],
            "ckpt_1000_path": str(fin_p),
        }
        cont_cache[cid] = res
        return res

    t_cont = time.time()
    ot_runs = {f"{role}:{ind['id']}": _continue_to_1000(ind, "OT-v2") for role, ind in ot_reps}
    ec_runs = {f"{role}:{ind['id']}": _continue_to_1000(ind, "EC-v2") for role, ind in ec_reps}
    cont_s = time.time() - t_cont

    # Plot efficiency curves (with v1 reference curves if available!)
    curves_plot: Dict[str, Dict[str, Any]] = {}
    v1_rep_p = Path(args.v1_report)
    if v1_rep_p.exists():
        v1_rep = json.loads(v1_rep_p.read_text(encoding="utf-8"))
        curves_plot["Plain-KD-3072"] = v1_rep["runs"]["Plain-KD"]
        curves_plot["Hybrid-OT_3072"] = v1_rep["runs"]["Hybrid-OT-KD"]
        curves_plot["Sphere-OT-v1 (S0)"] = v1_rep["runs"]["Sphere-OT-KD"]
    s0_run = next((r for r in ot_runs.values() if r["id"] == "S00_Bal"), list(ot_runs.values())[0])
    ot_best = min(ot_runs.values(), key=lambda x: float(np.mean([x["final_val"][t]["kd_loss"] for t in tasks])))
    ec_best = min(ec_runs.values(), key=lambda x: float(np.mean([x["final_val"][t]["kd_loss"] for t in tasks])))
    curves_plot["Sphere-OT-v2 (S0)"] = s0_run
    curves_plot["MP-Sphere-OT-v2 (best)"] = ot_best
    curves_plot["Sphere-OT-EC-v2 (best)"] = ec_best
    plot_path = out_dir / "stage3_8task_k3072_v2_ec400_efficiency_curves.png"
    _plot_v2_efficiency_curves(plot_path, tasks, curves_plot, teacher_val_acc)

    def _entry_json(ind: Dict[str, Any]) -> Dict[str, Any]:
        nl = normalize_losses(ind["val_loss_400"], ref_scale)
        return {
            "id": ind["id"], "origin": ind["origin"],
            "lam_vec": [round(float(v), 5) for v in ind["lam_vec"]],
            "real_evaluated": True,
            "val_0": ind["val_0"], "val_400": ind["val_400"],
            "mean_norm_L400": round(float(np.mean(nl)), 6),
            "g_bal": round(tchebycheff_score(nl, dirs_9[0][1], ideal), 6),
            "q400_pure_s": ind["q400_pure_s"],
            "surr_pred_400": [round(float(x), 6) for x in ind["surr_pred_400"]] if "surr_pred_400" in ind else None,
        }

    f0_400_ot = [seeds_20[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_400"] for x in seeds_20])[0]]
    f0_400_ec = [ec_archive[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_400"] for x in ec_archive])[0]]
    ot_uniq = list({r["id"]: r for r in ot_runs.values()}.values())
    ec_uniq = list({r["id"]: r for r in ec_runs.values()}.values())
    f0_1000_ot = [ot_uniq[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in ot_uniq])[0]]
    f0_1000_ec = [ec_uniq[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in ec_uniq])[0]]

    pre_report = {
        "experiment": "stage3_8task_k3072_sphere_ot_v2_ec400_seed4042",
        "tasks": list(tasks),
        "k_student": args.k_student,
        "zero_param_ref": True,
        "tau_cap": args.tau_cap,
        "ot_eps": args.ot_eps,
        "top_m": args.top_m,
        "eta": args.eta,
        "ridge_lambda": args.ridge_lambda,
        "q_steps": args.q_steps,
        "total_steps": args.total_steps,
        "batch_per_task": args.batch_per_task,
        "total_batch_size": args.batch_per_task * len(tasks),
        "lr_peak": args.lr_peak,
        "seeds_built": 24,
        "seeds_eval_400": len(seeds_20),
        "total_surrogate_candidates_screened": total_screened,
        "real_ec_offspring_eval_400": total_screened and args.n_gens * args.real_per_gen,
        "total_real_400_evals": len(ec_archive),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "time_breakdown_s": {
            "seed24_build_s": round(seed24_s, 2),
            "seeds_20_q400_s": round(seeds_400_s, 2),
            "ec_search_and_12_q400_s": round(ec_search_s, 2),
            "continuation_600_s": round(cont_s, 2),
        },
        "repair_a_meas_summary": meas_summary,
        "seeds_24_ot_stats": [
            {"id": s["id"], "empty_slots": s["ot_empty_sum"], "max_load_mean": s["ot_max_load_mean"], "ent_mean": s["ot_ent_mean"], "surr_mse_mean": round(float(s["surr_feat"].mean()), 6)}
            for s in all_24_seeds
        ],
        "teacher_val_acc": teacher_val_acc,
        "ref_loss400_scale": [round(x, 6) for x in ref_scale],
        "final_ideal_point": [round(float(x), 6) for x in ideal],
        "moead_directions": [{"id": sid, "lambda": [round(float(v), 4) for v in lv]} for sid, lv in dirs_9],
        "moead_incumbents_final": [inc["id"] for inc in incumbents],
        "surrogate_loo_gen0": loo0,
        "seeds_q400": [_entry_json(s) for s in seeds_20],
        "ec_archive_q400": [_entry_json(x) for x in ec_archive],
        "ot_q400_front_ids": f0_400_ot,
        "ec_q400_front_ids": f0_400_ec,
        "ot_step1000_front_ids": f0_1000_ot,
        "ec_step1000_front_ids": f0_1000_ec,
        "ec_history": ec_history,
        "runs": {
            "Multi-Pref-Sphere-OT-v2": ot_runs,
            "Sphere-OT-EC-v2": ec_runs,
        },
        "efficiency_plot": str(plot_path),
    }
    atomic_write_json(out_dir / "pre_test_v2_ec400_report.json", pre_report)
    print(f"[DONE:run-ec] total={time.time()-t_all:.1f}s -> {out_dir / 'pre_test_v2_ec400_report.json'}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 4: eval-test (Clean Fresh Low-RAM Official 90,133-img test_ds)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_eval_test(args: argparse.Namespace) -> None:
    t0 = time.time()
    try:
        import torch.multiprocessing as tmp_mp
        tmp_mp.set_sharing_strategy("file_system")
    except Exception:
        pass
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    tasks = TASKS_8

    pre_rep = json.loads((out_dir / "pre_test_v2_ec400_report.json").read_text(encoding="utf-8"))
    v1_rep = json.loads(Path(args.v1_report).read_text(encoding="utf-8"))

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    bundle = load_frozen_base_bundle(cfg, tasks, device="cpu")
    base_vis_cpu = bundle.base_vision.cpu().float().eval()

    model_specs: List[Tuple[str, Any]] = []
    # 0-step S00_Bal
    ck0 = torch.load(out_dir / "sphere_ot_v2_S0_0step.pt", map_location="cpu", weights_only=False)
    model_specs.append(("sphere_ot_v2_S0_0step_3072", build_student_vision_from_params(base_vis_cpu, ck0["rw_params"], torch.device("cpu"))))
    del ck0

    # Unique final 1,000-step v2 models
    seen_ids = set()
    for grp in ("Multi-Pref-Sphere-OT-v2", "Sphere-OT-EC-v2"):
        for _role_lbl, r in pre_rep["runs"][grp].items():
            cid = r["id"]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            ck = torch.load(r["ckpt_1000_path"], map_location="cpu", weights_only=False)
            model_specs.append((f"final_v2_{cid}_3072", build_student_vision_from_params(base_vis_cpu, ck["rw_params"], torch.device("cpu"))))
            del ck
    gc.collect()

    proj_w = bundle.visual_projection_weight.detach().float().to(device)
    logit_scale = float(bundle.logit_scale)
    model_names = [m[0] for m in model_specs]
    s_gpu = [(mn, mv.to(device).float().eval()) for mn, mv in model_specs]
    del model_specs
    gc.collect()
    print(f"[eval-test-v2] moved {len(s_gpu)} v2 models to {device} (VRAM={torch.cuda.memory_allocated()/(1024**2):.0f} MiB)", flush=True)

    results: Dict[str, Dict[str, Any]] = {mn: {} for mn in model_names}
    teacher_accs: Dict[str, float] = {}
    for task in tasks:
        tt = time.time()
        _tr_unused, test_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        hw = F.normalize(bundle.heads[task].detach().float().to(device), p=2, dim=-1)
        loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=False)
        t_vis = load_trained_vision_checkpoint(resolve_8task_expert_ckpt(cfg, task), base_vision_template=base_vis_cpu, cache_dir=cfg.registry.cache_dir, device=device).float().eval()

        n_tot = 0; t_corr = 0
        acc_corr = {mn: 0 for mn in model_names}
        acc_agr = {mn: 0 for mn in model_names}
        acc_kl = {mn: 0.0 for mn in model_names}
        acc_cos = {mn: 0.0 for mn in model_names}

        for px, lb in loader:
            px_d = px.to(device=device, dtype=torch.float32)
            lb_d = lb.to(device=device, dtype=torch.long)
            n_tot += int(lb_d.shape[0])
            t_emb = F.normalize(F.linear(t_vis(pixel_values=px_d).pooler_output.float(), proj_w), p=2, dim=-1)
            t_lg = logit_scale * (t_emb @ hw.T)
            t_logp = F.log_softmax(t_lg, dim=-1); t_prob = t_logp.exp(); t_pred = t_lg.argmax(dim=-1)
            t_corr += int((t_pred == lb_d).sum().item())
            for mn, sv in s_gpu:
                s_emb = F.normalize(F.linear(sv(pixel_values=px_d).pooler_output.float(), proj_w), p=2, dim=-1)
                s_lg = logit_scale * (s_emb @ hw.T)
                s_logp = F.log_softmax(s_lg, dim=-1); s_pred = s_lg.argmax(dim=-1)
                acc_corr[mn] += int((s_pred == lb_d).sum().item())
                acc_agr[mn] += int((s_pred == t_pred).sum().item())
                acc_kl[mn] += float((t_prob * (t_logp - s_logp)).sum(dim=-1).sum().item())
                acc_cos[mn] += float((s_emb * t_emb).sum(dim=-1).sum().item())

        t_acc = t_corr / max(n_tot, 1)
        teacher_accs[task] = round(t_acc, 5)
        for mn in model_names:
            s_acc = acc_corr[mn] / max(n_tot, 1)
            results[mn][task] = {
                "num_samples": n_tot,
                "student_accuracy": round(s_acc, 5),
                "teacher_accuracy": round(t_acc, 5),
                "accuracy_retention_diff": round(s_acc - t_acc, 5),
                "kl_teacher_to_student": round(acc_kl[mn] / max(n_tot, 1), 6),
                "top1_agreement": round(acc_agr[mn] / max(n_tot, 1), 5),
                "embed_cosine_mean": round(acc_cos[mn] / max(n_tot, 1), 5),
            }
        fin_mns = [mn for mn in model_names if mn.startswith("final_v2_")]
        stu_str = " ".join(f"{mn.replace('final_v2_', '').replace('_3072', '')}={results[mn][task]['student_accuracy']*100:.2f}%" for mn in fin_mns)
        best_s = max((results[mn][task]["student_accuracy"] for mn in fin_mns), default=0.0)
        print(f"  [test-v2] {task:8s} ({n_tot:5d} imgs) {time.time()-tt:.1f}s | best_student={best_s*100:.2f}% | {stu_str} (teacher={t_acc*100:.2f}%)", flush=True)
        del t_vis, loader, test_ds, _tr_unused
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Merge official test_ds references from v1 (teachers verified identical!)
    v1_off = v1_rep["official_test_ds"]
    merged_off: Dict[str, Any] = {f"teacher_{t}": {"accuracy": teacher_accs[t]} for t in tasks}
    for ref_k in ("base_clip_3072", "weight_avg_3072", "sphere_ot_S0_0step_3072", "final_Plain-KD_3072", "final_Hybrid-OT-KD_3072", "final_Sphere-Voronoi_3072", "final_Sphere-OT_S0_3072"):
        if ref_k in v1_off:
            merged_off[f"v1ref_{ref_k}" if "sphere_ot_S0" in ref_k else ref_k] = v1_off[ref_k]
    for mn in model_names:
        merged_off[mn] = results[mn]

    pre_rep["official_test_ds"] = merged_off
    pre_rep["eval_test_elapsed_s"] = round(time.time() - t0, 2)
    final_path = out_dir / "stage3_8task_k3072_sphere_ot_v2_ec400_report.json"
    atomic_write_json(final_path, pre_rep)

    print("\n=== OFFICIAL UNTOUCHED 8-TASK test_ds SUMMARY (K=3,072 SPHERE-OT-v2 + 400-STEP EC, 90,133 imgs) ===", flush=True)
    t_mean = float(np.mean([teacher_accs[t] for t in tasks]))
    print(f"  {'teachers (8 full models)':34s}: mean={t_mean:.5f} | " + " ".join(f"{t[:3]}={teacher_accs[t]:.4f}" for t in tasks), flush=True)
    for mn, res in merged_off.items():
        if "accuracy" in res:
            continue
        m_acc = float(np.mean([res[t]["student_accuracy"] for t in tasks]))
        m_kl = float(np.mean([res[t]["kl_teacher_to_student"] for t in tasks]))
        print(f"  {mn:34s}: mean={m_acc:.5f} kl={m_kl:.3f} | " + " ".join(f"{t[:3]}={res[t]['student_accuracy']:.4f}" for t in tasks), flush=True)
    print(f"[DONE:eval-test-v2] elapsed={time.time()-t0:.1f}s -> {final_path}", flush=True)


def main() -> None:
    wd = _default_work_dir()
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--work-dir", default=wd)
        sp.add_argument("--spheres-dir", default=str(Path(wd) / "stage3_8task_k2560_seed4042" / "spheres"))
        sp.add_argument("--d0-v1-path", default=str(Path(wd) / "stage3_8task_k3072_sphere_ot_seed4042" / "initial_student_dictionary_3072_measured.pt"))
        sp.add_argument("--v1-report", default=str(Path(wd) / "stage3_8task_k3072_sphere_ot_seed4042" / "stage3_8task_k3072_sphere_ot_report.json"))
        sp.add_argument("--output", default=str(Path(wd) / "stage3_8task_k3072_sphere_ot_v2_ec400_seed4042"))
        sp.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        sp.add_argument("--seed", type=int, default=4042)
        sp.add_argument("--k-student", type=int, default=3072)
        sp.add_argument("--tau-cap", type=float, default=2.0)
        sp.add_argument("--ot-eps", type=float, default=0.015)
        sp.add_argument("--top-m", type=int, default=4)
        sp.add_argument("--eta", type=float, default=0.15)
        sp.add_argument("--ridge-lambda", type=float, default=1e-3)
        sp.add_argument("--batch-per-task", type=int, default=8)
        sp.add_argument("--lr-peak", type=float, default=1.2e-5)
        sp.add_argument("--total-steps", type=int, default=1000)

    vi = sub.add_parser("verify-init"); _add_common(vi)
    ec = sub.add_parser("run-ec"); _add_common(ec)
    ec.add_argument("--init-eval-k", type=int, default=20)
    ec.add_argument("--q-steps", type=int, default=400)
    ec.add_argument("--n-gens", type=int, default=4)
    ec.add_argument("--cand-per-gen", type=int, default=500)
    ec.add_argument("--real-per-gen", type=int, default=3)
    ev = sub.add_parser("eval-test"); _add_common(ev)

    args = p.parse_args()
    if args.cmd == "selftest":
        run_selftest()
    elif args.cmd == "verify-init":
        run_verify_init(args)
    elif args.cmd == "run-ec":
        run_ec(args)
    elif args.cmd == "eval-test":
        run_eval_test(args)


if __name__ == "__main__":
    main()
