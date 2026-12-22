"""Student Medoid Dictionary, Frozen Spherical Projection, Capacity-Balanced OT & Closed-Form Solve
(`stage4_transport_evolution_distill/student_dict_and_transport.py`).

Implements the first half of Pipeline Stage 4 in exact mathematical sequence:
  1. Initial Student Dictionary (`select_student_medoids_fastpam`):
     Selects `K = 3,072` representative primitives per layer from the `271,725`-primitive shared
     teacher dictionary `D_l^L` via weighted spherical FastPAM K-medoids on `S^{63}`.
  2. Layer-Local Frozen Spherical Projection (`project_student_dictionary_onto_sphere`):
     Projects every student medoid slot onto `S^{63}` directly on clean multi-expert teacher
     `(H_l, B_l)` hidden states using the frozen Stage-3 `DirectFunctionEncoder` (`layer_B{01..12}_encoder.pt`).
  3. Capacity-Balanced Log-Domain Spherical Sinkhorn OT (`solve_capacity_balanced_sinkhorn_ot`):
     Computes sparse `top_m = 4` row-normalized functional allocation `alpha_tilde_{ij} = P_{ij} / m_i`
     with a medoid self-support floor guaranteeing `empty_slots == 0` across all 12 layers (`0% param_ref`).
  4. Closed-Form Student Parameter Synthesis (`CalibrationTargetCache.solve_trust_region_cholesky_parameters`):
     Transport-weighted sign-consistent read gates + `3072 x 3072` Trust-Region Joint Cholesky write solve
     across all `128 x 197 = 25,216` multi-task calibration tokens (zero task ID, shared frozen `fc2.bias`).
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from core.architecture import (
    FrozenBaseBundle,
    atomic_torch_save,
    build_student_vision_from_params,
    get_vision_encoder_layers,
    quick_gelu_exact as quick_gelu,
)
from core.config import ProjectConfig
from core.datasets import load_task_splits
from stage2_shared_dictionary import ProgressiveSharedDictionary
from stage3_spherical_space import (
    DirectFunctionEncoder,
    capture_all12_for_pixels,
    export_all_coords,
    probe_ln_for_layer,
    screen_and_masses_fast_gpu,
)


def centered_participation_rank_64d(z: torch.Tensor) -> float:
    """Computes centered participation rank `(tr Cov)^2 / tr(Cov^2)` on `64D` spherical coordinates."""
    zf = z.detach().float()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(zf.shape[0] - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    s1 = float(eig.sum().item())
    s2 = float(eig.square().sum().item())
    return (s1 * s1 / s2) if s2 > 1e-24 else 0.0


def transport_plan_signature(plans: Sequence[Tuple[np.ndarray, np.ndarray]]) -> bytes:
    """Compact SHA-1 signature over 12-layer sparse transport plans `(alpha_idx, alpha_val)`."""
    h = hashlib.sha1()
    for idx, val in plans:
        h.update(idx.tobytes())
        h.update(np.round(val, 3).astype(np.float16).tobytes())
    return h.digest()


def exact_transport_plan_sha256(
    plans: Sequence[Tuple[np.ndarray, np.ndarray]],
    build_meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Full-precision SHA-256 fingerprint over exact 12-layer `(alpha_idx, alpha_val)` arrays and build metadata.

    Used to cryptographically bind every cached `step-400` / `step-1000` distillation checkpoint to the exact
    transport matrix and training recipe that produced it.
    """
    h = hashlib.sha256()
    for idx, val in plans:
        idx_c = np.ascontiguousarray(idx, dtype=np.int32)
        val_c = np.ascontiguousarray(val, dtype=np.float32)
        h.update(str(idx_c.shape).encode("utf-8"))
        h.update(idx_c.tobytes())
        h.update(val_c.tobytes())
    if build_meta is not None:
        meta_bytes = json.dumps(build_meta, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        h.update(b"|meta|")
        h.update(meta_bytes)
    return h.hexdigest()


def checkpoint_matches_plan_sha256(
    ckpt_payload: Dict[str, Any],
    expected_sha256: str,
    target_step: int,
) -> bool:
    """Returns True iff a loaded checkpoint matches the exact expected `plan_sha256` and completed `target_step`."""
    saved_sha = ckpt_payload.get("plan_sha256")
    if not isinstance(saved_sha, str) or saved_sha != expected_sha256:
        return False
    curve = ckpt_payload.get("curve")
    if not isinstance(curve, list) or not curve:
        return False
    last = curve[-1]
    return isinstance(last, dict) and int(last.get("step", -1)) == int(target_step) and ("val" in last)


# --- 1. Load Shared Teacher Dictionary, Cached S^63 Coordinates & Calibration States ---

def load_teacher_spheres_and_calibration(
    cfg: ProjectConfig,
    bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    spheres_dir: Path,
    tasks: Sequence[str],
    device: torch.device,
    *,
    seed: int = 4042,
    calib_per_task: int = 16,
    meas_reserve_per_task: int = 24,
    capture_batch: int = 8,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray], Dict[str, Any]]:
    """Loads full teacher dictionary `D_l^L`, Stage-3 spherical coordinates/masses, and `train_ds` calibration states.

    Note: `meas_reserve_per_task=24` preserves the deterministic calibration sampling stride
    (`pick[:calib_per_task]` from `calib_per_task + 24` with `seed + 1307`).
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
        label = f"B{ell + 1:02d}"
        ln = probe_ln_for_layer(base_vis, ell)
        probe_lns.append((ln.weight.detach().float().cpu().clone(), ln.bias.detach().float().cpu().clone(), float(ln.eps)))

        sp_path = spheres_dir / f"layer_{label}_sphere.pt"
        if not sp_path.exists():
            raise FileNotFoundError(
                f"Cached spherical space missing: {sp_path}. Run `python main.py train-spherical-encoders` (Stage 3) first."
            )
        saved = torch.load(sp_path, map_location="cpu", weights_only=False)
        l_mod = dictionary.layers[ell]
        masks = np.stack([l_mod.mask_matrix[l_mod.task_id(t)].detach().bool().cpu().numpy() for t in tasks])
        n_l = masks.shape[1]
        if saved["z"].shape[0] != n_l or saved["masses"].shape != (n_e, n_l):
            raise RuntimeError(f"Shape mismatch at {label}: sphere={saved['z'].shape}, dict N={n_l}")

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

    rng = np.random.default_rng(seed + 1307)
    calib_h_lists: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    calib_b_lists: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    calib_env: List[int] = []

    for e_idx, task in enumerate(tasks):
        tr_ds, _te_unused, _ = load_task_splits(task, cfg, bundle.image_processor)
        pick = rng.choice(len(tr_ds), calib_per_task + meas_reserve_per_task, replace=False)
        cal_ix = pick[:calib_per_task]
        cal_px = torch.stack([tr_ds[int(i)][0] for i in cal_ix], dim=0).float()

        with dictionary.bind_to_vision_model(base_vis, task) as expert:
            h_12, b_12 = capture_all12_for_pixels(expert, cal_px, device, batch_size=capture_batch)
        for ell in range(n_layers):
            calib_h_lists[ell].append(h_12[ell].cpu().float())
            calib_b_lists[ell].append(b_12[ell].cpu().float())
        calib_env.extend([e_idx] * len(cal_ix))
        del tr_ds, cal_px, h_12, b_12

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
    del calib_h_lists, calib_b_lists
    gc.collect()
    print(
        f"[stage4-calib] Loaded teacher D^L (N={sum(lp['membership'].shape[1] for lp in layer_packs)}) "
        f"+ {len(calib_env_arr)} calib imgs (197 tok/img) in {time.time() - t0:.1f}s (test_ds untouched!)",
        flush=True,
    )
    return layer_packs, orig_slots_12, calib_pack


# --- 2. Initial Student Dictionary D_l^{S,0} via Weighted Spherical FastPAM Medoids ---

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
def select_student_medoids_fastpam(
    layer_pack: Dict[str, Any],
    orig_slots: np.ndarray,
    *,
    k_student: int = 3072,
    max_swaps: int = 256,
    cand_pool: int = 2048,
    device: torch.device,
) -> Dict[str, Any]:
    """Selects `K` real primitives from `D_l^L` via weighted spherical K-medoids (FastPAM 1-swap).

    Common CLIP ancestor slots serve solely as starting positions (no grouping lock, no per-task quota).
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
            selected.append(int(best_c))
            used[best_c] = True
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
        is_med[old_m] = False
        is_med[best_c] = True
        med_ids[best_k] = best_c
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
        "z_student_meas": None,
        "has_meas_coord": None,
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


# --- 3. Frozen Spherical Encoder Layer-Local Projection of Student Dictionary D^{S,0} ---

@torch.no_grad()
def project_student_dictionary_onto_sphere(
    student_dicts: List[Dict[str, Any]],
    calib_pack: Dict[str, Any],
    spheres_dir: Path,
    device: torch.device,
    *,
    threshold: float = 0.15,
    max_export_context: int = 16,
    seed: int = 4042,
) -> Dict[str, Any]:
    """Measures `z_{l,j}^{S,0} in S^{63}` directly on clean multi-expert teacher `(H_l, B_l)` states
    using the frozen Stage-3 `DirectFunctionEncoder` (`layer_B{01..12}_encoder.pt`).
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
        if not enc_path.exists():
            raise FileNotFoundError(f"Frozen spherical encoder missing at {enc_path}")
        enc_ck = torch.load(enc_path, map_location="cpu", weights_only=False)
        enc = DirectFunctionEncoder(
            d_model=768, tokens=197, key_dim=128, n_queries=8,
            set_width=256, sphere_dim=64, set_heads=8, delta_gain=32.0,
        ).to(device)
        enc.load_state_dict({k: v.to(device) for k, v in enc_ck["state_dict"].items()}, strict=True)
        enc.eval()

        gh = calib_pack["layers"][ell]["h"].to(device=device, dtype=torch.float32)
        gf = calib_pack["layers"][ell]["full"].to(device=device, dtype=torch.float32)
        lw = calib_pack["layers"][ell]["ln_weight"].to(device=device, dtype=torch.float32)
        lb = calib_pack["layers"][ell]["ln_bias"].to(device=device, dtype=torch.float32)
        leps = float(calib_pack["layers"][ell]["ln_eps"])
        r_d = sd["r0"].to(device=device, dtype=torch.float32)
        b_d = sd["b0"].to(device=device, dtype=torch.float32)
        w_d = sd["w0"].to(device=device, dtype=torch.float32)
        mem_all1 = np.ones((1, k_s), dtype=bool)

        act_s, _ = screen_and_masses_fast_gpu(
            gh, gf, env_all0, r_d, b_d, w_d, mem_all1, lw, lb, leps, threshold,
            compute_masses=False, n_experts=1, img_chunk=32, atom_chunk=1024,
        )
        z_meas, has_c, _exp_meta = export_all_coords(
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
        pr_64d = centered_participation_rank_64d(z_meas[has_t]) if has_t.any() else 0.0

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
            f"[stage4-proj] {label}: projected={int(has_c.sum())}/{k_s} ({100.0 * has_c.mean():.1f}%) "
            f"PR={pr_64d:.1f} cos(z^S0_loc, z^L_med) med={med_cos:.4f} p10={p10_cos:.4f} min={min_cos:.4f}",
            flush=True,
        )
        del enc, gh, gf, r_d, b_d, w_d
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {"elapsed_s": round(time.time() - t0, 2), "layers": diags}


def prepare_projected_student_dictionary(
    cfg: ProjectConfig,
    layer_packs: List[Dict[str, Any]],
    orig_slots_12: List[np.ndarray],
    calib_pack: Dict[str, Any],
    spheres_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    version_tag: Optional[str] = None,
    medoid_cache_override: Optional[str] = None,
    force_rebuild_medoids: bool = False,
    force_reproject: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Builds or loads `K = 3,072` FastPAM medoids `D^{S,0}` and projects them via frozen spherical encoders."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fus_cfg = cfg.fusion
    k_student = int(fus_cfg.student_width)
    medoid_path = (
        Path(medoid_cache_override)
        if medoid_cache_override
        else cfg.initial_student_medoid_path(out_dir=out_dir, version_tag=version_tag, k_student=k_student)
    )

    student_dicts: List[Dict[str, Any]] = []
    if medoid_path.exists() and not force_rebuild_medoids:
        d0_ck = torch.load(medoid_path, map_location="cpu", weights_only=False)
        if int(d0_ck.get("k_student", -1)) == k_student and len(d0_ck.get("layers", [])) == len(layer_packs):
            for lp, sl in zip(layer_packs, d0_ck["layers"]):
                med_np = np.asarray(sl["medoid_ids"], dtype=np.int64)
                idx_t = torch.from_numpy(med_np)
                student_dicts.append({
                    "layer_idx": int(lp["layer_idx"]),
                    "label": lp["label"],
                    "k_student": k_student,
                    "medoid_ids": med_np,
                    "r0": lp["r"][idx_t].clone(),
                    "b0": lp["b"][idx_t].clone(),
                    "w0": lp["w"][idx_t].clone(),
                    "c_shared": lp["c_matrix"].float().mean(dim=0).cpu().clone(),
                    "z_teacher_medoid": F.normalize(sl["z_teacher_medoid"].float(), dim=-1).clone(),
                    "z_student_meas": None,
                    "has_meas_coord": None,
                    "stats": sl.get("stats", {}),
                })
            print(f"[stage4-medoid] Loaded cached {k_student}-primitive student medoids from {medoid_path}", flush=True)

    if not student_dicts:
        print(f"[stage4-medoid] Selecting {k_student}-primitive student medoids via spherical FastPAM...", flush=True)
        for ell, lp in enumerate(layer_packs):
            sd = select_student_medoids_fastpam(
                lp,
                orig_slots_12[ell],
                k_student=k_student,
                max_swaps=fus_cfg.fastpam_max_swaps,
                cand_pool=fus_cfg.fastpam_candidate_pool,
                device=device,
            )
            student_dicts.append(sd)
            st = sd["stats"]
            print(
                f"  [FastPAM] {lp['label']}: N={st['n_large']:5d}->K={st['k_student']} "
                f"Phi={st['phi_0_ancestor']:.5f}->{st['phi_star_fastpam']:.5f} (-{st['phi_rel_drop_pct']:.2f}%) "
                f"swaps={st['swaps_done']:3d} ({st['elapsed_s']:.1f}s)",
                flush=True,
            )
        save_medoid_p = out_dir / f"initial_student_dictionary_{k_student}.pt"
        atomic_torch_save(
            save_medoid_p,
            {
                "tasks": list(layer_packs[0]["tasks"]),
                "k_student": k_student,
                "layers": [
                    {
                        "label": sd["label"],
                        "medoid_ids": sd["medoid_ids"],
                        "z_teacher_medoid": sd["z_teacher_medoid"],
                        "stats": sd["stats"],
                    }
                    for sd in student_dicts
                ],
            },
        )

    proj_cache_path = out_dir / "d0_layer_local_measured.pt"
    if proj_cache_path.exists() and not force_reproject and not force_rebuild_medoids:
        loc_ck = torch.load(proj_cache_path, map_location="cpu", weights_only=False)
        if len(loc_ck.get("layers", [])) == len(student_dicts):
            for sd, l_rec in zip(student_dicts, loc_ck["layers"]):
                sd["z_student_meas"] = l_rec["z_student_meas"].float().cpu()
                sd["has_meas_coord"] = np.asarray(l_rec["has_meas_coord"], dtype=bool)
            print(f"[stage4-proj] Loaded cached frozen-encoder student coordinates from {proj_cache_path}", flush=True)
            return student_dicts, loc_ck["summary"]

    # Safely reuse read-only frozen-encoder medoid projections from the baseline K=3,072 run (never its KD checkpoints)
    if (not proj_cache_path.exists()) and (not force_reproject) and (not force_rebuild_medoids) and (not version_tag) and k_student == 3072:
        ro_proj_p = cfg.work_path / "stage3_8task_k3072_sphere_ot_v2_ec400_seed4042" / "d0_layer_local_measured.pt"
        if ro_proj_p.exists():
            loc_ck = torch.load(ro_proj_p, map_location="cpu", weights_only=False)
            layers_ro = loc_ck.get("layers", [])
            if (
                len(layers_ro) == len(student_dicts)
                and all(tuple(lr["z_student_meas"].shape) == (k_student, cfg.spherical_space.sphere_dim) for lr in layers_ro)
            ):
                for sd, l_rec in zip(student_dicts, layers_ro):
                    sd["z_student_meas"] = l_rec["z_student_meas"].float().cpu()
                    sd["has_meas_coord"] = np.asarray(l_rec["has_meas_coord"], dtype=bool)
                atomic_torch_save(proj_cache_path, loc_ck)
                print(
                    f"[stage4-proj] Reused read-only frozen-encoder medoid projections from {ro_proj_p} -> {proj_cache_path}",
                    flush=True,
                )
                return student_dicts, loc_ck["summary"]

    proj_summary = project_student_dictionary_onto_sphere(
        student_dicts,
        calib_pack,
        spheres_dir,
        device,
        threshold=cfg.spherical_space.active_threshold,
        max_export_context=cfg.spherical_space.max_export_context_images,
        seed=fus_cfg.seed,
    )
    atomic_torch_save(
        proj_cache_path,
        {
            "summary": proj_summary,
            "layers": [
                {"label": sd["label"], "z_student_meas": sd["z_student_meas"], "has_meas_coord": sd["has_meas_coord"]}
                for sd in student_dicts
            ],
        },
    )
    return student_dicts, proj_summary


# --- 4. Capacity-Balanced Log-Domain Spherical Sinkhorn OT & Support Floor ---

def canonical_primitive_masses(layer_pack: Dict[str, Any]) -> np.ndarray:
    """Fixed positive teacher primitive masses `m_{l,i} > 0` summing to `1.0` across layer `l`.

    Every EC individual's transport matrix is `P_{l,ij} = m_{l,i} * alpha_tilde_{l,ij}` so row sums
    satisfy exact mass conservation `sum_j P_{l,ij} = m_{l,i}` independent of any task preference.
    """
    m = np.maximum(layer_pack["masses"].astype(np.float64).mean(axis=0), 1e-12)
    return m / m.sum()


def canonicalize_and_verify_transport_plan(
    alpha_idx: np.ndarray,
    alpha_val: np.ndarray,
    m_l: np.ndarray,
    k_student: int,
    *,
    max_nnz: int = 4,
    mass_tol: float = 1e-5,
    input_row_sum_tol: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Strictly validates inputs BEFORE normalization, coalesces duplicate active slot indices,
    sorts columns descending, polishes row sums in float32, and verifies all four constraints:
      1. Mass conservation : `sum_j P_{l,ij} == m_{l,i}`
      2. Non-negativity    : `P_{l,ij} >= 0` (rejects negatives immediately; never silently clamps)
      3. Non-empty slots   : `sum_i P_{l,ij} > 0` for all `j in [0, K)`
      4. Row sparsity      : `||P_{l,i:}||_0 <= max_nnz` (`4`)
    """
    raw_idx = np.asarray(alpha_idx)
    raw_val = np.asarray(alpha_val)
    m_arr = np.asarray(m_l, dtype=np.float64)

    if raw_idx.ndim != 2 or raw_val.ndim != 2 or raw_idx.shape != raw_val.shape:
        raise ValueError(f"Expected matching 2D (alpha_idx, alpha_val) shapes, got {raw_idx.shape} vs {raw_val.shape}")
    if not np.issubdtype(raw_idx.dtype, np.integer):
        raise ValueError(f"alpha_idx must have integer dtype, got {raw_idx.dtype}")
    n_l, top_m = raw_idx.shape
    if n_l < 1 or top_m < 1 or int(k_student) < 1:
        raise ValueError(f"Invalid dimensions: N_l={n_l}, top_m={top_m}, k_student={k_student}")
    if top_m > max_nnz:
        raise ValueError(f"Transport row width {top_m} exceeds sparsity limit max_nnz={max_nnz}")
    if m_arr.ndim != 1 or m_arr.shape[0] != n_l:
        raise ValueError(f"Mass vector shape {m_arr.shape} != ({n_l},)")

    # Strict pre-normalization checks (NaN / Inf / negative weights / out-of-range indices / unnormalized rows)
    if not bool(np.isfinite(raw_val).all()):
        raise ValueError("Transport weights contain NaN or Inf!")
    if not bool(np.isfinite(m_arr).all()) or bool((m_arr <= 0.0).any()):
        raise ValueError("Teacher primitive masses m_l must be finite and strictly positive!")
    min_raw = float(raw_val.min())
    if not (min_raw >= 0.0):
        raise ValueError(f"Negative transport weight rejected before normalization: min={min_raw:.3e}")
    if bool((raw_idx < 0).any()) or bool((raw_idx >= int(k_student)).any()):
        raise ValueError(f"Student slot index out of range [0, {int(k_student)})!")

    raw_rs = raw_val.astype(np.float64).sum(axis=1)
    max_in_err = float(np.max(np.abs(raw_rs - 1.0)))
    if not (max_in_err <= input_row_sum_tol):
        raise AssertionError(
            f"Transport row sum deviates from 1.0 before normalization: max_err={max_in_err:.3e} > tol={input_row_sum_tol:.3e}"
        )

    idx = raw_idx.astype(np.int32, copy=True)
    val = raw_val.astype(np.float32, copy=True)

    # Coalesce duplicate active slot entries within each row
    for c1 in range(top_m):
        for c2 in range(c1 + 1, top_m):
            dup = (val[:, c1] > 0.0) & (val[:, c2] > 0.0) & (idx[:, c1] == idx[:, c2])
            if np.any(dup):
                val[dup, c1] += val[dup, c2]
                val[dup, c2] = 0.0

    # Zero-out indices on empty entries cleanly & sort descending by weight per row
    bad = val.sum(axis=1) <= 1e-12
    if np.any(bad):
        raise AssertionError(f"Transport plan has {int(bad.sum())} zero-mass rows!")

    order = np.argsort(-val, axis=1, kind="mergesort")
    rows_ar = np.arange(n_l)[:, None]
    idx = idx[rows_ar, order]
    val = val[rows_ar, order]
    idx[val == 0.0] = 0

    rs = val.sum(axis=1, keepdims=True)
    val = (val / np.maximum(rs, 1e-12)).astype(np.float32)

    # NaN-safe post-canonicalization verification of all 4 mathematical constraints
    if not bool(np.isfinite(val).all()) or not (float(val.min()) >= 0.0):
        raise AssertionError(f"Invalid weights after canonicalization: min={float(val.min())}")
    row_mass_err = np.abs(m_arr * (val.sum(axis=1).astype(np.float64) - 1.0))
    max_mass_err = float(row_mass_err.max())
    if not (max_mass_err < mass_tol):
        raise AssertionError(f"Mass conservation violated: max_mass_err={max_mass_err:.3e}")

    nnz_per_row = (val > 0.0).sum(axis=1)
    max_row_nnz = int(nnz_per_row.max())
    if max_row_nnz > max_nnz:
        raise AssertionError(f"Row sparsity violated: max_nnz={max_row_nnz} > {max_nnz}")

    slot_mass = np.zeros(k_student, dtype=np.float64)
    slot_cnt = np.zeros(k_student, dtype=np.int64)
    for c in range(top_m):
        pos = val[:, c] > 0.0
        np.add.at(slot_mass, idx[pos, c], m_arr[pos] * val[pos, c].astype(np.float64))
        np.add.at(slot_cnt, idx[pos, c], 1)

    empty_slots = int((slot_cnt == 0).sum())
    if empty_slots > 0 or not bool((slot_mass > 0.0).all()):
        raise AssertionError(f"Non-empty slot constraint violated: empty_slots={empty_slots}")

    max_load = float(slot_mass.max() * k_student)
    ps = np.maximum(slot_mass / max(float(slot_mass.sum()), 1e-30), 1e-30)
    norm_ent = float(-(ps * np.log(ps)).sum() / math.log(max(k_student, 2)))
    return idx, val, {
        "empty_slots": empty_slots,
        "max_mass_err": max_mass_err,
        "max_row_nnz": max_row_nnz,
        "max_slot_load_ratio": round(max_load, 3),
        "slot_mass_norm_entropy": round(norm_ent, 5),
        "min_slot_count": int(slot_cnt.min()),
        "max_slot_count": int(slot_cnt.max()),
        "max_row_sum_err": float(np.max(np.abs(val.sum(axis=1) - 1.0))),
    }


def compute_dynamic_group_medoids(
    z_L: torch.Tensor,          # [N_l, 64]
    alpha_idx: np.ndarray,      # [N_l, top_m] int32
    alpha_val: np.ndarray,      # [N_l, top_m] float32
    m_l: np.ndarray,            # [N_l] float64
    k_student: int,
) -> np.ndarray:
    """Exact weighted spherical group medoid for every active student slot `j in [0, K)`:

        i_j^* = argmin_{i: P_{ij} > 0} sum_{k: P_{kj} > 0} P_{kj} * (1 - <z_i^L, z_k^L>)
              = argmin_{i: P_{ij} > 0} (M_j - <z_i^L, sum_{k} P_{kj} z_k^L>)

    Computed exactly in float64 with deterministic tie-breaking `(obj, -P_{ij}, atom_id)`.
    """
    if not bool(torch.isfinite(z_L).all().item()):
        raise ValueError("z_L contains NaN or Inf!")
    raw_idx = np.asarray(alpha_idx)
    raw_val = np.asarray(alpha_val)
    m_arr = np.asarray(m_l, dtype=np.float64)
    if not np.issubdtype(raw_idx.dtype, np.integer):
        raise ValueError(f"alpha_idx must have integer dtype, got {raw_idx.dtype}")
    if not bool(np.isfinite(raw_val).all()) or not (float(raw_val.min()) >= 0.0):
        raise ValueError("alpha_val must be finite and non-negative!")
    if not bool(np.isfinite(m_arr).all()) or bool((m_arr <= 0.0).any()):
        raise ValueError("m_l must be finite and strictly positive!")
    if bool((raw_idx < 0).any()) or bool((raw_idx >= int(k_student)).any()):
        raise ValueError(f"Student slot index out of range [0, {int(k_student)})!")

    z_u = F.normalize(z_L.detach().float(), dim=-1).cpu().numpy().astype(np.float64)
    n_l, top_m = raw_idx.shape
    p_mat = m_arr[:, None] * raw_val.astype(np.float64)
    pos = p_mat > 0.0
    atom_ids = np.broadcast_to(np.arange(n_l, dtype=np.int64)[:, None], (n_l, top_m))[pos]
    slot_ids = alpha_idx.astype(np.int64)[pos]
    p_flat = p_mat[pos]

    slot_mass = np.zeros(k_student, dtype=np.float64)
    zeta = np.zeros((k_student, z_u.shape[1]), dtype=np.float64)
    np.add.at(slot_mass, slot_ids, p_flat)
    np.add.at(zeta, slot_ids, p_flat[:, None] * z_u[atom_ids])

    obj = slot_mass[slot_ids] - np.einsum("ed,ed->e", z_u[atom_ids], zeta[slot_ids])
    order = np.lexsort((atom_ids, -p_flat, obj, slot_ids))
    uniq_slots, first_ix = np.unique(slot_ids[order], return_index=True)
    if len(uniq_slots) != k_student:
        raise AssertionError(f"Dynamic medoids found {len(uniq_slots)}/{k_student} non-empty slots!")
    return atom_ids[order[first_ix]].astype(np.int64)


def enforce_sparse_transport_support_floor(
    alpha_idx: np.ndarray,   # [N_l, top_m] int32
    alpha_val: np.ndarray,   # [N_l, top_m] float32
    mu: np.ndarray,          # [N_l] float64, sums to 1.0
    medoid_ids: np.ndarray,  # [K_s] int64
    k_student: int,
    *,
    enforce_floor: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Enforces medoid self-support floor so `empty_slots == 0` across all 12 layers while every row sums strictly to 1."""
    _n_l, top_m = alpha_idx.shape
    idx = alpha_idx.astype(np.int32, copy=True)
    val = np.maximum(alpha_val.astype(np.float32, copy=True), 0.0)

    rs = val.sum(axis=1, keepdims=True)
    bad = rs[:, 0] <= 1e-12
    if np.any(bad):
        val[bad] = 0.0
        val[bad, 0] = 1.0
        rs = val.sum(axis=1, keepdims=True)
    val = val / np.maximum(rs, 1e-12)

    slot_cnt_cur = np.zeros(k_student, dtype=np.int64)
    for m in range(top_m):
        pos = val[:, m] > 0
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

    idx_c, val_c, stats = canonicalize_and_verify_transport_plan(idx, val, mu, k_student, max_nnz=top_m)
    stats["empty_before_floor"] = empty_before
    stats["floored_medoids"] = floored
    return idx_c, val_c, stats


@torch.no_grad()
def solve_capacity_balanced_sinkhorn_ot(
    z_L: torch.Tensor,          # [N_l, 64] unit norm
    z_S0: torch.Tensor,         # [K_s, 64] unit norm
    mu_np: np.ndarray,          # [N_l] float64
    medoid_ids: np.ndarray,     # [K_s] int64
    *,
    tau_cap: float = 2.0,
    eps: float = 0.015,
    sinkhorn_iters: int = 80,
    top_m: int = 4,
    enforce_floor: float = 0.25,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Solves capacity-balanced log-domain Sinkhorn OT on `C_{ij} = 1 - <z_i^L, z_j^{S,0}>`
    and extracts sparse `top_m` row-normalized functional allocations `alpha_tilde_{ij} = P_{ij} / m_i`.
    """
    n_l = int(z_L.shape[0])
    k_s = int(z_S0.shape[0])
    mu_t = torch.from_numpy(np.maximum(mu_np, 0.0).astype(np.float32)).to(device)
    mu_sum = float(mu_t.sum().item())
    mu_t = (mu_t / mu_sum) if mu_sum > 0.0 else torch.full((n_l,), 1.0 / float(n_l), dtype=torch.float32, device=device)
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

    log_alpha = log_K + log_b[None, :]
    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
    tm = min(int(top_m), k_s)
    tv, ti = torch.topk(log_alpha, k=tm, dim=1)
    tv = torch.softmax(tv, dim=1)

    idx_np = ti.cpu().numpy().astype(np.int32)
    val_np = tv.cpu().numpy().astype(np.float32)
    tr_cost = float((mu_t[:, None] * tv * cost.gather(1, ti)).sum().item())
    vor_cost = float((mu_t * cost.min(dim=1).values).sum().item())

    idx_f, val_f, stats = enforce_sparse_transport_support_floor(
        idx_np, val_np, mu_t.cpu().numpy().astype(np.float64), medoid_ids, k_s, enforce_floor=enforce_floor
    )
    stats["tau_cap"] = float(tau_cap)
    stats["eps"] = float(eps)
    stats["top_m"] = int(tm)
    stats["transport_cost"] = round(tr_cost, 6)
    stats["voronoi_cost"] = round(vor_cost, 6)
    stats["psi_std"] = round(float((float(eps) * (log_b - log_b.mean())).std().item()), 6)
    return idx_f, val_f, stats


def compute_layer_spherical_transport_plan(
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    lam_vec: Sequence[float],
    *,
    tau_cap: float = 2.0,
    eps: float = 0.015,
    sinkhorn_iters: int = 80,
    top_m: int = 4,
    enforce_floor: float = 0.25,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Computes preference-weighted source distribution `mu_l(lambda)` and solves two-dictionary spherical OT."""
    lam = np.asarray(lam_vec, dtype=np.float64)
    lam = lam / max(float(lam.sum()), 1e-12)
    mu = np.maximum((lam[:, None] * layer_pack["masses"].astype(np.float64)).sum(axis=0), 0.0)
    ms = float(mu.sum())
    mu = (mu / ms) if ms > 0.0 else np.full(len(mu), 1.0 / len(mu), dtype=np.float64)
    return solve_capacity_balanced_sinkhorn_ot(
        layer_pack["z"],
        student_dict["z_student_meas"],
        mu,
        student_dict["medoid_ids"],
        tau_cap=tau_cap,
        eps=eps,
        sinkhorn_iters=sinkhorn_iters,
        top_m=top_m,
        enforce_floor=enforce_floor,
        device=device,
    )


# --- 5. Deterministic Closed-Form Parameter Synthesis (Read Gates + Cholesky Write) ---

@torch.no_grad()
def compute_sign_consistent_read_gates(
    layer_pack: Dict[str, Any],
    student_dict: Dict[str, Any],
    alpha_idx: np.ndarray,
    alpha_val: np.ndarray,
    lam_vec: Optional[Sequence[float]] = None,
    *,
    slot_subset: Optional[List[int]] = None,
    prev_r: Optional[torch.Tensor] = None,
    prev_b: Optional[torch.Tensor] = None,
    cos_power: float = 4.0,
    use_dynamic_group_medoids: bool = True,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transport-weighted sign-consistent read gate synthesis:
        `omega_{ij} = P_{ij} * max(0, cos(r_i, r_{i_j^*}^L))^4 + 1e-6 * 1[i == i_j^*]`
    where `i_j^*` is the dynamic weighted spherical medoid of slot `j`'s CURRENT incoming teacher
    primitives (`use_dynamic_group_medoids=True`), falling back to the initial `D^{S,0}` medoid only
    if explicitly disabled. Rescaled to preserve weighted mean read-vector L2 norm.
    """
    k_s = int(student_dict["k_student"])
    n_l, _top_m = alpha_idx.shape
    if lam_vec is None:
        mu = canonical_primitive_masses(layer_pack)
    else:
        lam = np.asarray(lam_vec, dtype=np.float64)
        lam = lam / max(float(lam.sum()), 1e-12)
        mu = np.maximum((lam[:, None] * layer_pack["masses"].astype(np.float64)).sum(axis=0), 0.0)
        ms = float(mu.sum())
        mu = (mu / ms) if ms > 0 else np.full(n_l, 1.0 / n_l, dtype=np.float64)
    mu_t = torch.from_numpy(mu.astype(np.float32)).to(device)

    r_L = layer_pack["r"].to(device=device, dtype=torch.float32)
    b_L = layer_pack["b"].to(device=device, dtype=torch.float32)
    r_L_norm = r_L.norm(dim=-1).clamp_min(1e-8)
    r_L_unit = r_L / r_L_norm[:, None]

    if use_dynamic_group_medoids:
        ref_med_np = compute_dynamic_group_medoids(layer_pack["z"], alpha_idx, alpha_val, mu, k_s)
        med_t = torch.from_numpy(ref_med_np).to(device)
        r_ref = r_L[med_t]
        b_ref = b_L[med_t]
        r_ref_unit = r_L_unit[med_t]
    else:
        med_t = torch.from_numpy(student_dict["medoid_ids"].astype(np.int64)).to(device)
        r_ref = student_dict["r0"].to(device=device, dtype=torch.float32)
        b_ref = student_dict["b0"].to(device=device, dtype=torch.float32)
        r_ref_unit = F.normalize(r_ref, dim=-1)

    idx_t = torch.from_numpy(alpha_idx.astype(np.int64)).to(device)
    val_t = torch.from_numpy(alpha_val.astype(np.float32)).to(device)
    q_t = mu_t[:, None] * val_t

    atom_ids = torch.arange(n_l, device=device)[:, None].expand_as(idx_t).reshape(-1)
    slot_ids = idx_t.reshape(-1)
    q_flat = q_t.reshape(-1)
    pos = q_flat > 0.0
    atom_ids, slot_ids, q_flat = atom_ids[pos], slot_ids[pos], q_flat[pos]

    sub_t: Optional[torch.Tensor] = None
    if slot_subset is not None:
        sub_mask = torch.zeros(k_s, dtype=torch.bool, device=device)
        sub_t = torch.tensor(slot_subset, dtype=torch.long, device=device)
        sub_mask[sub_t] = True
        keep = sub_mask[slot_ids]
        atom_ids, slot_ids, q_flat = atom_ids[keep], slot_ids[keep], q_flat[keep]

    cos_ij = (r_L_unit[atom_ids] * r_ref_unit[slot_ids]).sum(dim=-1).clamp_min(0.0)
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

    eps_med = 1e-6
    r_num += eps_med * r_ref
    n_num += eps_med * r_L_norm[med_t]
    b_num += eps_med * b_ref
    w_den += eps_med

    r_avg = r_num / w_den[:, None]
    target_norm = n_num / w_den
    r_avg_norm = r_avg.norm(dim=-1, keepdim=True)
    r_final = torch.where(r_avg_norm > 1e-8, r_avg * (target_norm[:, None] / r_avg_norm.clamp_min(1e-8)), r_ref)
    b_final = b_num / w_den

    if slot_subset is not None and sub_t is not None and prev_r is not None and prev_b is not None:
        r_out = prev_r.clone()
        b_out = prev_b.clone()
        sub_cpu = torch.tensor(slot_subset, dtype=torch.long)
        r_out[sub_cpu] = r_final[sub_t].cpu()
        b_out[sub_cpu] = b_final[sub_t].cpu()
        return r_out, b_out
    return r_final.cpu(), b_final.cpu()


class CalibrationTargetCache:
    """预计算全量 `128 x 197 = 25,216` 个跨任务校准 Token 的教师中心化 MLP 目标输出 `Y_{l,teacher}^* - 1 c_l^T`，
    用于执行精确、无随机噪声的 `3072 x 3072` 信赖域联合 Cholesky 闭式写矩阵求解。

    为什么主线方案必须采用 `3072 x 3072` 信赖域联合 Cholesky 闭式解？
      1. 消除跨槽位“共激活重复累加”（Co-activation Crosstalk）：
         球面 Sinkhorn OT 只解决了离散分配（哪些教师原语合并进学生槽位 j），但学生整层输出是全部
         `K = 3,072` 个槽位的线性求和 `Y_hat = G_S W + 1 c_l^T`。由于球面上相邻的一批学生槽位经常在同一批
         Token 上共激活（Gram 矩阵 `G_S^T D_lam G_S` 存在大量非对角项 `E[g_j g_{j'}] != 0`），若仅按对角近似
         独立加权每个槽位的写向量 `W_loc`，同一份教师特征会被多个共激活槽位重复写出，经 12 层残差级联后严重偏离
         LayerNorm 工作点。引入联合 Cholesky 消去跨槽位串扰后，0 步未经任何梯度训练的学生验证集平均准确率从
         局部合成的 `~41.04%` 直接跃升至 `83.35%`（20 步即达 `86.18%`）。
      2. 信赖域局部 OT 先验锚定（防止稀疏槽位在小校准集上过拟合）：
         固定符号一致合成后的读门控 `G_S` 后，关于写矩阵 `W in R^{3072 x 768}` 的层输出拟合是严格凸二次规划：
             min_W || D_lam^{1/2} (G_S W - Y_l^*) ||_F^2
                   + eta || diag(G_S^T D_lam G_S)^{1/2} (W - W_loc) ||_F^2
                   + lambda_ridge || W ||_F^2
         正规方程左端 `(G_S^T D_lam G_S + eta * diag(G_S^T D_lam G_S) + lambda_ridge * I)` 为严格对称正定的
         `3072 x 3072` 矩阵：高频共激活槽位由全局 Gram 矩阵协调写向量分工，低频稀疏槽位自动平滑退回局部 OT
         传输先验 `W_loc`，通过一次 FP64 Cholesky 分解即可在百毫秒级同时解出全部 `768` 列全局最优解。
      3. 进化搜索（EC）中的零噪声确定性“基因型 -> 表现型”解码器：
         在 Stage 4 进化搜索中，变异/交叉算子作用在离散稀疏传输方案 `(P, lambda)`（基因型）上；筛选每代 500 个
         候选时采用毫秒级局部对角增量评估，而所有初始 OT 种子与每代 Top-3 优胜子代在进入 400 步真实蒸馏前，
         均统一通过该闭式 Cholesky 规则一对一确定性重建初始网络（表现型），彻底消除随机批次与优化器步长噪声。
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
        self.y_centered_cpu: List[torch.Tensor] = []

        with torch.no_grad():
            env_t = torch.as_tensor(self.calib_env, dtype=torch.long, device=device)
            env_tok = env_t.repeat_interleave(self.t_n)
            for ell in range(self.n_layers):
                lp = layer_packs[ell]
                h_f = calib_pack["layers"][ell]["h"].reshape(self.m_tot, self.d).to(device=device, dtype=torch.float32)
                c_sh = lp["c_matrix"].float().mean(dim=0).to(device)
                r_t = lp["r"].to(device=device, dtype=torch.float32)
                b_t = lp["b"].to(device=device, dtype=torch.float32)
                w_t = lp["w"].to(device=device, dtype=torch.float32)
                msk = torch.as_tensor(lp["membership"], dtype=torch.float32, device=device)
                c_mat = lp["c_matrix"].to(device=device, dtype=torch.float32)

                y_t = torch.zeros((self.m_tot, self.d), dtype=torch.float32, device=device)
                for j0 in range(0, r_t.shape[0], 512):
                    j1 = min(j0 + 512, r_t.shape[0])
                    g = quick_gelu(F.linear(h_f, r_t[j0:j1], b_t[j0:j1])) * msk[env_tok, j0:j1]
                    y_t += F.linear(g, w_t[j0:j1].T)
                y_t = y_t + (c_mat[env_tok] - c_sh[None, :])
                self.c_shared.append(c_sh.cpu())
                self.h_flat_cpu.append(h_f.to(dtype=torch.float16).cpu())
                self.y_centered_cpu.append(y_t.to(dtype=torch.float16).cpu())

        if device.type == "cuda":
            torch.cuda.empty_cache()

    def token_weights(self, lam_vec: Optional[Sequence[float]] = None) -> torch.Tensor:
        """Token weights: uniform `1/E` when `lam_vec is None`, else `0.5 * (1/E) + 0.5 * lam`."""
        if lam_vec is None:
            lam_tilde = np.full(self.n_e, 1.0 / self.n_e, dtype=np.float64)
        else:
            lam = np.asarray(lam_vec, dtype=np.float64)
            lam = lam / max(float(lam.sum()), 1e-12)
            lam_tilde = 0.5 * (1.0 / self.n_e) + 0.5 * lam
        sw_row = np.zeros(self.s_n, dtype=np.float64)
        for e in range(self.n_e):
            em = self.calib_env == e
            cnt = int(em.sum())
            if cnt > 0:
                sw_row[em] = lam_tilde[e] / float(cnt)
        sw = np.repeat(sw_row, self.t_n) / float(self.t_n)
        return torch.from_numpy(sw.astype(np.float32)).to(self.device)

    @torch.no_grad()
    def solve_trust_region_cholesky_parameters(
        self,
        ell: int,
        layer_pack: Dict[str, Any],
        student_dict: Dict[str, Any],
        alpha_idx: np.ndarray,
        alpha_val: np.ndarray,
        lam_vec: Optional[Sequence[float]] = None,
        *,
        cos_power: float = 4.0,
        eta: float = 0.15,
        ridge_lambda: float = 1e-3,
        dead_gate_tol: float = 1e-8,
        use_dynamic_group_medoids: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """对任意传输方案 `(alpha_idx, alpha_val)` 执行统一的确定性闭式学生 RW 参数重建 `Build(P)`：
          Step A: 基于当前分组加权球面 medoid `i_j^*` 合成符号一致读门控 `(r_S, b_S)`，固定 `G_S in R^{25216 x 3072}`；
          Step B: 按槽位对角投影构造局部 OT 写先验 `W_loc in R^{3072 x 768}`（保障低频槽位不偏离传输语义）；
          Step C: 组装带信赖域锚定（`eta=0.15`）与岭正则（`ridge_lambda=1e-3`）的 `3072 x 3072` 对称正定正规方程，
                  使用 FP64 Cholesky 闭式一次性解出消除跨槽位共激活串扰的全局最优写矩阵 `W^*`。
        """
        dev = self.device
        k_s = int(student_dict["k_student"])
        # Step A: 合成符号一致读方向与偏置 (r_S, b_S)，计算固定门控激活矩阵 G_S
        r_s_cpu, b_s_cpu = compute_sign_consistent_read_gates(
            layer_pack,
            student_dict,
            alpha_idx,
            alpha_val,
            lam_vec,
            cos_power=cos_power,
            use_dynamic_group_medoids=use_dynamic_group_medoids,
            device=dev,
        )
        r_s = r_s_cpu.to(dev)
        b_s = b_s_cpu.to(dev)
        sw = self.token_weights(lam_vec)
        h_f = self.h_flat_cpu[ell].to(device=dev, dtype=torch.float32)
        y_c = self.y_centered_cpu[ell].to(device=dev, dtype=torch.float32)

        g_s = quick_gelu(F.linear(h_f, r_s, b_s))
        wg_s = g_s * sw[:, None]
        diag_g = (wg_s * g_s).sum(dim=0)

        # Step B: 计算单槽位独立对角投影的局部 OT 写先验 W_loc（作为信赖域锚点，保护稀疏激活槽位）
        w_loc = torch.zeros((k_s, self.d), dtype=torch.float32, device=dev)
        r_L = layer_pack["r"].to(device=dev, dtype=torch.float32)
        b_L = layer_pack["b"].to(device=dev, dtype=torch.float32)
        w_L = layer_pack["w"].to(device=dev, dtype=torch.float32)
        msk_t = torch.as_tensor(layer_pack["membership"], dtype=torch.float32, device=dev)
        env_tok = torch.as_tensor(np.repeat(self.calib_env, self.t_n), dtype=torch.long, device=dev)
        idx_t = torch.from_numpy(alpha_idx.astype(np.int64)).to(dev)
        val_t = torch.from_numpy(alpha_val.astype(np.float32)).to(dev)
        top_m = idx_t.shape[1]

        n_l = r_L.shape[0]
        rhs_loc = torch.zeros((k_s, self.d), dtype=torch.float32, device=dev)
        for i0 in range(0, n_l, 512):
            i1 = min(i0 + 512, n_l)
            g_i = quick_gelu(F.linear(h_f, r_L[i0:i1], b_L[i0:i1])) * msk_t[env_tok, i0:i1]
            wg_gi = wg_s.T @ g_i
            w_chunk = w_L[i0:i1]
            for m in range(top_m):
                j_m = idx_t[i0:i1, m]
                a_m = val_t[i0:i1, m]
                pos = a_m > 0.0
                if not bool(pos.any()):
                    continue
                ar = torch.nonzero(pos, as_tuple=False).squeeze(-1)
                jm = j_m[ar]
                sc_w = a_m[ar] * wg_gi[jm, ar]
                rhs_loc.index_add_(0, jm, sc_w[:, None] * w_chunk[ar])

        alive = diag_g > dead_gate_tol
        w_loc[alive] = rhs_loc[alive] / (diag_g[alive, None] + 1e-4)

        # Step C: FP64 组装 3072 x 3072 联合 Gram 矩阵（含非对角共激活项 E[g_j g_{j'}] + 信赖域对角项 + Ridge），
        #         一次 Cholesky 分解闭式联立求解全部 768 个输出维度的最优写矩阵 W^*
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


@torch.no_grad()
def measure_native_mlp_writeback_error(
    base_vision: Any,
    layer_params: Sequence[Dict[str, torch.Tensor]],
    calib_pack: Dict[str, Any],
    device: torch.device,
) -> float:
    """Measures maximum absolute discrepancy between RW operator output and physical `CLIPMLP` forward."""
    student = build_student_vision_from_params(base_vision, list(layer_params), device).eval()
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
    return max_err
