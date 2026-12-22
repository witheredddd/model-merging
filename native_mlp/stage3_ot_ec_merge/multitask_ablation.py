"""4-Task (`cars, mnist, dtd, eurosat`) K=2,560 Sphere-OT-EC-KD Controlled Ablation & Efficiency Study.

Separates OT contribution, EC contribution, and distillation efficiency across 4 matched methods:
  1. Plain-KD      (1,000 steps): 4-expert weight average top-2,560 neurons, 0 -> 1,000 steps
  2. OT-KD         (1,030 steps): best of 4 shared OT seeds at q=10 (40 steps) -> 990 steps
  3. OT-Random-KD  (1,110 steps): 4 shared OT seeds + 8 random feasible mutations (120) -> 990 steps
  4. OT-EC-KD      (1,110 steps): 4 shared OT seeds + 4 gens x (16 surrogate -> 2 real q=10) (120) -> 990 steps
     (+ optional extra non-dominated 4D Pareto extremes tracked separately from the 1,110-step budget)

Strict Guarantees:
- Uniform K_l = 2,560 across all 12 ViT-B/16 blocks, ZERO Task ID, ZERO Decoder, single shared frozen fc2.bias.
- ZERO test_ds access before final Step 7 evaluation after all training is complete.
- Surrogate predictions screen candidates only and NEVER enter the real 4D Pareto archive.
- Bit-exact 0->10 + restore + 10->1000 optimizer continuation verified by `selftest`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common.evaluation import evaluate_classifier_accuracy, evaluate_teacher_fidelity
from ..common.model_io import (
    UnifiedCLIPClassifier,
    get_vision_encoder_layers,
    load_frozen_base_bundle,
    load_hf_task_splits,
    load_trained_vision_checkpoint,
)
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage1_dictionary.teacher_cache import build_or_load_teacher_cache
from ..stage2_functional import direct_functional_f5 as f5
from ..stage2_functional.core import Observation, native_effect, quick_gelu
from ..stage2_functional.data import NativeData, Partition, active_image_count, choose_rows
from .ot_and_fast_init import (
    _safe_unit_directions,
    build_student_vision_from_params,
    check_partition_invariants,
    extract_student_rw_cpu,
)
from .stage1_all12_f5 import _capture_all12_for_pixels, _export_all_coords, _probe_ln_for_layer, _screen_gpu

TASKS_4: tuple[str, ...] = ("cars", "mnist", "dtd", "eurosat")
EFF_STEPS: tuple[int, ...] = (0, 10, 25, 50, 100, 150, 200, 300, 400, 500, 600, 800, 1000)


def _default_work_dir() -> str:
    remote_wd = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote_wd.exists():
        return str(remote_wd)
    return str(Path(__file__).resolve().parents[1] / "outputs" / "native_mlp")


# ---------------------------------------------------------------------------
# General E-Dimensional Pareto Utilities (Minimization)
# ---------------------------------------------------------------------------
def dominates_min_nd(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def non_dominated_sort_min_nd(objs: list[tuple[float, ...]]) -> list[list[int]]:
    n = len(objs)
    s_list: list[list[int]] = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates_min_nd(objs[p], objs[q]):
                s_list[p].append(q)
            elif dominates_min_nd(objs[q], objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in s_list[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
        else:
            break
    return fronts


def crowding_distances_min_nd(objs: list[tuple[float, ...]], front: list[int]) -> dict[int, float]:
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    dim = len(objs[0])
    dist = {idx: 0.0 for idx in front}
    for m in range(dim):
        s = sorted(front, key=lambda idx: objs[idx][m])
        dist[s[0]] = float("inf")
        dist[s[-1]] = float("inf")
        rng = objs[s[-1]][m] - objs[s[0]][m]
        if rng < 1e-12:
            continue
        for k in range(1, len(s) - 1):
            dist[s[k]] += (objs[s[k + 1]][m] - objs[s[k - 1]][m]) / rng
    return dist


def nsga2_select_min_nd(pop: list[dict[str, Any]], n_keep: int) -> list[dict[str, Any]]:
    objs = [ind["val_loss_10"] for ind in pop]
    fronts = non_dominated_sort_min_nd(objs)
    selected: list[dict[str, Any]] = []
    for f in fronts:
        if len(selected) + len(f) <= n_keep:
            selected.extend(pop[idx] for idx in f)
        else:
            cd = crowding_distances_min_nd(objs, f)
            for idx in sorted(f, key=lambda x: cd[x], reverse=True)[: n_keep - len(selected)]:
                selected.append(pop[idx])
            break
    return selected


def normalized_j(val_loss: Sequence[float], ref_scale: Sequence[float]) -> float:
    return float(np.mean([float(v) / max(float(r), 1e-12) for v, r in zip(val_loss, ref_scale)]))


# ---------------------------------------------------------------------------
# Stage 1: General E-Expert Single-Pass 12-Layer Capture & F5 Spherical Spaces
# ---------------------------------------------------------------------------
@torch.no_grad()
def _screen_and_masses_fast_gpu(
    gh: torch.Tensor,
    gfull: torch.Tensor,
    env: np.ndarray,
    r: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    membership: np.ndarray,
    lw: torch.Tensor,
    lb: torch.Tensor,
    leps: float,
    threshold: float,
    *,
    compute_masses: bool = False,
    n_experts: int = 4,
    img_chunk: int = 32,
    atom_chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact algebraic rank-1 LayerNorm Frobenius norm screening (+ optional single-pass mass accumulation).
    Identical to ||LN(full) - LN(full - quick_gelu(h @ r_j + b_j) * w_j)||_F without 4D [B, A, T, D] allocation.
    """
    dev = gh.device
    n_rows, t_n, d = gh.shape
    k = r.shape[0]
    thr_sq = float(threshold) * float(threshold)
    inv_d = 1.0 / float(d)

    rf = r.float()
    bf = b.float()
    wf = w.float()
    lw_f = lw.float()
    wc = wf - wf.mean(dim=-1, keepdim=True)               # [K, D]
    wc_mean_sq = wc.square().mean(dim=-1)                 # [K]
    uw = wc * lw_f[None, :]                               # [K, D]
    gww = uw.square().sum(dim=-1)                         # [K]
    mem_t = torch.as_tensor(membership, dtype=torch.bool, device=dev)  # [E, K]
    env_t = torch.as_tensor(env, dtype=torch.long, device=dev)         # [R]

    out_act = torch.zeros((n_rows, k), dtype=torch.bool, device=dev)
    en_gpu = torch.zeros((n_experts, k), dtype=torch.float64, device=dev) if compute_masses else None

    for i0 in range(0, n_rows, img_chunk):
        i1 = min(i0 + img_chunk, n_rows)
        b_n = i1 - i0
        bt = b_n * t_n
        ev_b = env_t[i0:i1]
        h_b = gh[i0:i1].float()
        f_b = gfull[i0:i1].float()
        c_b = f_b - f_b.mean(dim=-1, keepdim=True)
        v0 = c_b.square().mean(dim=-1) + float(leps)      # [B, T]
        s0 = torch.rsqrt(v0)                              # [B, T]
        uc_b = c_b * lw_f[None, None, :]                  # [B, T, D]
        gcc = uc_b.square().sum(dim=-1)                   # [B, T]

        h_flat = h_b.reshape(bt, d)
        c_flat = c_b.reshape(bt, d)
        uc_flat = uc_b.reshape(bt, d)

        for j0 in range(0, k, atom_chunk):
            j1 = min(j0 + atom_chunk, k)
            allowed = mem_t[ev_b, j0:j1]                  # [B, A]
            if not bool(allowed.any()):
                continue
            a_n = j1 - j0
            a_tok = quick_gelu(F.linear(h_flat, rf[j0:j1], bf[j0:j1])).reshape(b_n, t_n, a_n)
            c_dot = (c_flat @ wc[j0:j1].T).reshape(b_n, t_n, a_n)
            uc_dot = (uc_flat @ uw[j0:j1].T).reshape(b_n, t_n, a_n)

            delta_v = (-2.0 * inv_d) * a_tok * c_dot + a_tok.square() * wc_mean_sq[None, None, j0:j1]
            v1 = v0[:, :, None] + delta_v
            if bool((v1 <= 0).any()):
                raise FloatingPointError("Non-positive LayerNorm variance in _screen_and_masses_fast_gpu")
            s1 = torch.rsqrt(v1)
            # Cancellation-free s0 - s1 = (v1 - v0) * (s0 * s1)^2 / (s0 + s1)
            s0_3 = s0[:, :, None]
            ds = delta_v * (s0_3 * s1).square() / (s0_3 + s1)
            sa = s1 * a_tok
            tok_sq = (
                ds.square() * gcc[:, :, None]
                + 2.0 * ds * sa * uc_dot
                + sa.square() * gww[None, None, j0:j1]
            )
            norms_sq = tok_sq.clamp_min(0.0).sum(dim=1)   # [B, A]
            out_act[i0:i1, j0:j1] = (norms_sq >= thr_sq) & allowed
            if en_gpu is not None:
                msq = norms_sq.double() * allowed.double()
                for e in range(n_experts):
                    em = ev_b == e
                    if bool(em.any()):
                        en_gpu[e, j0:j1] += msq[em].sum(dim=0)

    masses_np = None
    if en_gpu is not None:
        en_np = en_gpu.cpu().numpy()
        masses_np = np.zeros_like(en_np)
        for e in range(n_experts):
            tot = max(float(en_np[e].sum()), 1e-30)
            masses_np[e] = en_np[e] / tot
    return out_act.cpu().numpy(), masses_np


def _compute_masses_multi(
    gh: torch.Tensor,
    gfull: torch.Tensor,
    env: np.ndarray,
    r: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    membership: np.ndarray,
    lw: torch.Tensor,
    lb: torch.Tensor,
    leps: float,
    n_experts: int,
    img_chunk: int = 8,
    atom_chunk: int = 128,
) -> np.ndarray:
    """Exact post-LN functional contribution mass per (expert, atom) -> [E, N_l] normalized rows."""
    n_rows, _, d = gh.shape
    k = r.shape[0]
    en = np.zeros((n_experts, k), dtype=np.float64)
    for i in range(0, n_rows, img_chunk):
        i1 = min(i + img_chunk, n_rows)
        h = gh[i:i1]
        full = gfull[i:i1]
        ev = env[i:i1]
        base = F.layer_norm(full, (d,), lw, lb, leps)
        for j in range(0, k, atom_chunk):
            j1 = min(j + atom_chunk, k)
            allowed = membership[ev, j:j1]
            if not allowed.any():
                continue
            gate = quick_gelu(F.linear(h, r[j:j1], b[j:j1]))
            eff = gate.transpose(1, 2)[..., None] * w[None, j:j1, None]
            dm = base[:, None] - F.layer_norm(full[:, None] - eff, (d,), lw, lb, leps)
            norms_sq = dm.flatten(-2).square().sum(dim=-1).double().cpu().numpy() * allowed
            for e in range(n_experts):
                em = ev == e
                if em.any():
                    en[e, j:j1] += norms_sq[em].sum(axis=0)
    out = np.zeros_like(en)
    for e in range(n_experts):
        tot = max(float(en[e].sum()), 1e-30)
        out[e] = en[e] / tot
    return out


@torch.no_grad()
def _cross_expert_disjoint_twin_recovery(
    z: torch.Tensor,
    has_coord: np.ndarray,
    r: torch.Tensor,
    w: torch.Tensor,
    membership: np.ndarray,
    device: torch.device | None = None,
    query_chunk: int = 1024,
) -> dict[str, Any]:
    """For atoms belonging to a proper subset of experts, measure whether spherical 1-NN
    among disjoint-membership atoms recovers a high-parameter-similarity homologous twin (pcos > 0.95).
    """
    n_e, _n_l = membership.shape
    bits = 1 << np.arange(n_e, dtype=np.int64)
    mask_int = (membership.astype(np.int64) * bits[:, None]).sum(axis=0)
    full_mask = (1 << n_e) - 1
    cand_q = np.flatnonzero((mask_int != full_mask) & has_coord)
    if len(cand_q) == 0:
        return {"n_queries": 0, "n_with_true_disjoint_twin": 0, "hits_pcos_gt_0_95": 0, "rate": None}

    dev = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    pool = np.flatnonzero(has_coord)
    rn_p = F.normalize(r.detach().float().to(dev), dim=-1)[torch.as_tensor(pool, dtype=torch.long, device=dev)]
    wn_p = F.normalize(w.detach().float().to(dev), dim=-1)[torch.as_tensor(pool, dtype=torch.long, device=dev)]
    zf_p = z.detach().float().to(dev)[torch.as_tensor(pool, dtype=torch.long, device=dev)]
    mask_p = torch.as_tensor(mask_int[pool], dtype=torch.long, device=dev)

    hits = 0
    has_twin = 0
    for s in range(0, len(cand_q), query_chunk):
        q_arr = cand_q[s : s + query_chunk]
        q_idx = torch.as_tensor(q_arr, dtype=torch.long, device=dev)
        mask_q = torch.as_tensor(mask_int[q_arr], dtype=torch.long, device=dev)
        rn_q = F.normalize(r.detach().float().to(dev)[q_idx], dim=-1)
        wn_q = F.normalize(w.detach().float().to(dev)[q_idx], dim=-1)
        zf_q = z.detach().float().to(dev)[q_idx]

        disjoint = (mask_q[:, None] & mask_p[None, :]) == 0
        has_any = disjoint.any(dim=1)
        pcos = 0.5 * (rn_q @ rn_p.T + wn_q @ wn_p.T)
        sim_z = zf_q @ zf_p.T
        pcos_masked = pcos.masked_fill(~disjoint, -2.0)
        sim_z_masked = sim_z.masked_fill(~disjoint, -2.0)

        twin_flag = has_any & (pcos_masked.max(dim=1).values > 0.95)
        nn_idx = sim_z_masked.argmax(dim=1, keepdim=True)
        nn_pcos = pcos.gather(1, nn_idx).squeeze(1)
        has_twin += int(twin_flag.sum().item())
        hits += int((twin_flag & (nn_pcos > 0.95)).sum().item())

    return {
        "n_queries": int(len(cand_q)),
        "n_with_true_disjoint_twin": int(has_twin),
        "hits_pcos_gt_0_95": int(hits),
        "rate": round(hits / max(has_twin, 1), 4) if has_twin > 0 else None,
    }


def _pick_layer_splits_multi(
    parts: dict[str, Partition],
    membership: np.ndarray,
    context: int,
    seed: int,
    max_total: int = 2048,
) -> tuple[dict[str, np.ndarray], int]:
    """Balanced active-atom selection across all-shared, partially-shared, and per-expert private pools."""
    rng = np.random.default_rng(seed)
    tr_ctx = parts["train_ctx"]
    tr_qry = parts["train_qry"]
    n_e, n_l = membership.shape
    use_cnt = membership.sum(axis=0)
    # Build disjoint buckets: all-shared, partial-shared, and each single-task private
    raw_buckets = [np.flatnonzero(use_cnt == n_e)]
    if n_e > 2:
        raw_buckets.append(np.flatnonzero((use_cnt >= 2) & (use_cnt < n_e)))
    for e in range(n_e):
        raw_buckets.append(np.flatnonzero((use_cnt == 1) & membership[e]))
    raw_buckets = [b for b in raw_buckets if len(b) > 0]

    for try_ctx, min_q in ((context, 4), (4, 2), (2, 2)):
        min_c = 2 * try_ctx
        good_buckets = []
        total_good = 0
        for bk in raw_buckets:
            good = np.asarray([
                a for a in bk
                if active_image_count(tr_ctx, int(a)) >= min_c and active_image_count(tr_qry, int(a)) >= min_q
            ], dtype=np.int64)
            if len(good) > 0:
                good_buckets.append(good)
                total_good += len(good)
        if total_good >= 96:
            # Allocate max_total evenly across buckets, redistributing surplus
            chosen = []
            rem_cap = max_total
            sorted_b = sorted(good_buckets, key=len)
            for bi, g in enumerate(sorted_b):
                share = max(1, rem_cap // max(len(sorted_b) - bi, 1))
                take = min(len(g), share)
                pick = rng.choice(g, take, replace=False) if len(g) > take else g
                chosen.append(pick)
                rem_cap -= len(pick)
            tr, va, un = [], [], []
            for g in chosen:
                ord_g = rng.permutation(g)
                nv = max(1, int(round(0.15 * len(ord_g)))) if len(ord_g) >= 6 else 0
                nu = max(1, int(round(0.10 * len(ord_g)))) if len(ord_g) >= 10 else 0
                va.extend(ord_g[:nv].tolist())
                un.extend(ord_g[nv : nv + nu].tolist())
                tr.extend(ord_g[nv + nu :].tolist())
            return {
                "train": rng.permutation(np.asarray(tr, dtype=np.int64)),
                "val": rng.permutation(np.asarray(va, dtype=np.int64)),
                "unseen": rng.permutation(np.asarray(un, dtype=np.int64)),
            }, try_ctx
    raise RuntimeError("Insufficient active atoms in layer even at ctx=2")


def capture_all12_multitask(
    cfg,
    dictionary: ProgressiveSharedDictionary,
    bundle,
    tasks: Sequence[str],
    device: torch.device,
    *,
    seed: int = 4042,
    train_images_per_task: int = 64,
    val_images_per_task: int = 24,
    capture_batch: int = 8,
    active_threshold: float = 0.15,
    probe_per_task: int = 16,
) -> dict[str, Any]:
    """Single-pass 12-layer capture across ALL E experts strictly from train_ds (ZERO test_ds access!)."""
    t0 = time.time()
    n_e = len(tasks)
    vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    dictionary = dictionary.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    n_layers = len(dictionary.layers)

    probe_lns = []
    for ell in range(n_layers):
        ln = _probe_ln_for_layer(vision, ell)
        probe_lns.append((
            ln.weight.detach().float().clone(),
            ln.bias.detach().float().clone(),
            float(ln.eps),
        ))

    split_order = ("train", "val_ctx", "val_qry")
    image_records: dict[str, list[tuple[str, str, int]]] = {sp: [] for sp in split_order}
    train_ds_map = {}
    rng = np.random.default_rng(seed)
    for task in tasks:
        tr_ds, _te_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        train_ds_map[task] = tr_ds
        idx = rng.choice(len(tr_ds), train_images_per_task + 2 * val_images_per_task, replace=False)
        p1, p2, p3 = np.split(idx, [train_images_per_task, train_images_per_task + val_images_per_task])
        image_records["train"].extend([(task, "train", int(i)) for i in p1])
        image_records["val_ctx"].extend([(task, "train", int(i)) for i in p2])
        image_records["val_qry"].extend([(task, "train", int(i)) for i in p3])

    flat = [tuple(x) for sp in split_order for x in image_records[sp]]
    assert len(flat) == len(set(flat)), "physical image overlap across splits"

    pixels: dict[str, torch.Tensor] = {}
    raw_ids: dict[str, np.ndarray] = {}
    offset = 0
    for sp in split_order:
        recs = image_records[sp]
        pixels[sp] = torch.stack([train_ds_map[t][i][0] for t, _s, i in recs], dim=0).float()
        raw_ids[sp] = np.arange(offset, offset + len(recs), dtype=np.int64)
        offset += len(recs)
    del train_ds_map

    caps: dict[str, dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]]] = {sp: {} for sp in split_order}
    phys_oracles = []
    for e_idx, task in enumerate(tasks):
        with dictionary.bind_to_vision_model(vision, task) as expert:
            for sp in split_order:
                h_12, b_12 = _capture_all12_for_pixels(expert, pixels[sp], device, batch_size=capture_batch)
                caps[sp][e_idx] = (h_12, b_12)
                print(f"[stage1-4t-cap] {task:8s} / {sp:7s}: {len(pixels[sp])} images (all 12 layers)", flush=True)
            if e_idx == 0:
                h_tr_12, b_tr_12 = caps["train"][0]
                for ell in range(n_layers):
                    dl = dictionary.layers[ell]
                    lw, lb, leps = probe_lns[ell]
                    gid = 0
                    ht = h_tr_12[ell][:4].to(device)
                    bt = b_tr_12[ell][:4].to(device)
                    e_exp = native_effect(
                        ht,
                        dl.r[gid : gid + 1].detach().float().expand(len(ht), -1),
                        dl.b1[gid : gid + 1].detach().float().reshape(1).expand(len(ht)),
                        dl.w[gid : gid + 1].detach().float().expand(len(ht), -1),
                    )
                    exp_d = F.layer_norm(bt, (768,), lw, lb, leps) - F.layer_norm(bt - e_exp, (768,), lw, lb, leps)
                    saved_w = dl.w[gid].detach().clone()
                    try:
                        with torch.no_grad():
                            dl.w[gid].zero_()
                        _hwo, bwo = _capture_all12_for_pixels(expert, pixels["train"][:4], device, batch_size=4)
                    finally:
                        with torch.no_grad():
                            dl.w[gid].copy_(saved_w)
                    act_d = F.layer_norm(bt, (768,), lw, lb, leps) - F.layer_norm(bwo[ell].to(device), (768,), lw, lb, leps)
                    max_abs = float((act_d - exp_d).abs().max().item())
                    en = exp_d.flatten(1).square().sum(1)
                    ok = en >= (active_threshold ** 2)
                    rel_sq = float(((act_d - exp_d).flatten(1).square().sum(1)[ok] / en[ok]).max().item()) if bool(ok.any()) else None
                    phys_oracles.append({
                        "layer": f"B{ell+1:02d}",
                        "atom_id": gid,
                        "max_abs_err": round(max_abs, 8),
                        "active_max_rel_sq_err": round(rel_sq, 10) if rel_sq is not None else None,
                    })
                    if max_abs > 2e-3 or (rel_sq is not None and rel_sq > 1e-3):
                        raise RuntimeError(f"Physical zero-write oracle failed at B{ell+1}: max_abs={max_abs}, rel_sq={rel_sq}")

    per_layer_parts: list[dict[str, Partition]] = []
    for ell in range(n_layers):
        parts_ell: dict[str, Partition] = {}
        for sp in split_order:
            h_cat = torch.cat([caps[sp][e][0][ell] for e in range(n_e)], dim=0)
            b_cat = torch.cat([caps[sp][e][1][ell] for e in range(n_e)], dim=0)
            env_arr = np.repeat(np.arange(n_e), len(raw_ids[sp]))
            img_arr = np.tile(raw_ids[sp], n_e)
            parts_ell[sp] = Partition(h_cat, b_cat, env_arr, img_arr, active=None)
        tr_ctx, tr_qry = f5._split_partition_by_physical_image(parts_ell["train"], frac_a=2.0 / 3.0, seed=seed + 1)
        parts_ell["train_ctx"] = tr_ctx
        parts_ell["train_qry"] = tr_qry
        per_layer_parts.append(parts_ell)

    records_flat = [r for sp in split_order for r in image_records[sp]]
    image_env = np.asarray([list(tasks).index(r[0]) for r in records_flat])
    rng_p = np.random.default_rng(seed + 802)
    p0 = per_layer_parts[0]["train_ctx"]
    pr_rows = []
    for e in range(n_e):
        cands = np.flatnonzero((p0.env == e) & (image_env[p0.image] == e))
        pr_rows.extend(rng_p.choice(cands, min(probe_per_task, len(cands)), replace=False).tolist())
    pr_rows_arr = np.sort(np.asarray(pr_rows, dtype=np.int64))
    pr_ix = torch.from_numpy(pr_rows_arr)

    probe_pack = {
        "env": p0.env[pr_rows_arr].copy(),
        "image_ids": p0.image[pr_rows_arr].copy(),
        "n_experts": n_e,
        "layers": [
            {
                "h": per_layer_parts[ell]["train_ctx"].h.index_select(0, pr_ix).clone(),
                "full": per_layer_parts[ell]["train_ctx"].full.index_select(0, pr_ix).clone(),
                "ln_weight": probe_lns[ell][0].cpu(),
                "ln_bias": probe_lns[ell][1].cpu(),
                "ln_eps": probe_lns[ell][2],
            }
            for ell in range(n_layers)
        ],
    }

    elapsed = time.time() - t0
    print(f"[stage1-4t-cap] DONE all 12 layers + 12 physical oracles in {elapsed:.1f}s (test_ds untouched!)", flush=True)
    return {
        "tasks": tuple(tasks),
        "per_layer_parts": per_layer_parts,
        "probe_lns": probe_lns,
        "probe_pack": probe_pack,
        "physical_oracles": phys_oracles,
        "elapsed_s": round(elapsed, 2),
    }


def train_or_load_all12_f5_multitask(
    cap_pack: dict[str, Any],
    dictionary: ProgressiveSharedDictionary,
    out_dir: Path,
    device: torch.device,
    *,
    epochs: int = 40,
    lr: float = 3e-5,
    context: int = 4,
    max_export_context: int = 16,
    threshold: float = 0.15,
    seed: int = 4042,
    resume: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train (once each) or reload all 12 F5 spherical functional spaces across E=4 experts."""
    spheres_dir = out_dir / "spheres"
    spheres_dir.mkdir(parents=True, exist_ok=True)
    tasks = cap_pack["tasks"]
    n_e = len(tasks)
    n_layers = len(dictionary.layers)
    layer_packs: list[dict[str, Any]] = []
    report_layers: dict[str, Any] = {}
    t_stage1 = time.time()

    for ell in range(n_layers):
        label = f"B{ell+1:02d}"
        cache_path = spheres_dir / f"layer_{label}_sphere.pt"
        l_mod = dictionary.layers[ell]
        masks = np.stack([l_mod.mask_matrix[l_mod.task_id(t)].detach().bool().cpu().numpy() for t in tasks])
        n_l = masks.shape[1]
        r_cpu = l_mod.r.detach().float().cpu().contiguous()
        b_cpu = l_mod.b1.detach().float().reshape(-1).cpu().contiguous()
        w_cpu = l_mod.w.detach().float().cpu().contiguous()
        c_cpu = torch.stack([l_mod.c_matrix[l_mod.task_id(t)].detach().float().cpu() for t in tasks], dim=0).contiguous()

        if resume and cache_path.exists():
            saved = torch.load(cache_path, map_location="cpu", weights_only=False)
            if saved["z"].shape[0] == n_l and saved["masses"].shape == (n_e, n_l):
                layer_packs.append({
                    "layer_idx": ell, "label": label, "tasks": tasks, "n_experts": n_e,
                    "r": r_cpu, "b": b_cpu, "w": w_cpu, "c_matrix": c_cpu,
                    "membership": masks, "z": saved["z"], "has_coord": saved["has_coord"],
                    "masses": saved["masses"], "diag": saved["diag"],
                })
                report_layers[label] = saved["diag"]
                print(f"[stage1-4t] {label}: resumed cached sphere (N={n_l}, PR={saved['diag']['export']['global_centered_pr_64d']})", flush=True)
                continue

        t_l = time.time()
        parts = cap_pack["per_layer_parts"][ell]
        lw, lb, leps = cap_pack["probe_lns"][ell]
        lw, lb = lw.to(device), lb.to(device)
        r_d, b_d, w_d = r_cpu.to(device), b_cpu.to(device), w_cpu.to(device)

        gpu_parts = {}
        masses = None
        for sp in ("train_ctx", "train_qry", "val_ctx", "val_qry"):
            gh = parts[sp].h.to(device=device, dtype=torch.float32)
            gf = parts[sp].full.to(device=device, dtype=torch.float32)
            act_sp, m_sp = _screen_and_masses_fast_gpu(
                gh, gf, parts[sp].env, r_d, b_d, w_d, masks, lw, lb, leps, threshold,
                compute_masses=(sp == "train_ctx"), n_experts=n_e, img_chunk=32, atom_chunk=1024,
            )
            parts[sp].active = act_sp
            if sp == "train_ctx":
                masses = m_sp
            gpu_parts[sp] = (gh, gf)
        assert masses is not None
        # Dummy kind array (0=all-shared, 1=private-or-partial) for f5 metric compatibility
        use_cnt = masks.sum(axis=0)
        kind_compat = np.where(use_cnt == n_e, 0, np.where(masks[0], 1, 2)).astype(np.int64)
        data = NativeData(parts, r_d, b_d, w_d, masks, np.arange(n_l, dtype=np.int64), kind_compat, lw, lb, leps, threshold, {"layer": ell + 1})

        gh_cb = torch.cat([gpu_parts["train_ctx"][0], gpu_parts["val_ctx"][0]], dim=0)
        gf_cb = torch.cat([gpu_parts["train_ctx"][1], gpu_parts["val_ctx"][1]], dim=0)
        env_cb = np.concatenate([parts["train_ctx"].env, parts["val_ctx"].env], axis=0)
        img_cb = np.concatenate([parts["train_ctx"].image, parts["val_ctx"].image], axis=0)
        act_cb = np.concatenate([parts["train_ctx"].active, parts["val_ctx"].active], axis=0)

        torch.manual_seed(seed + ell * 37)
        np.random.seed(seed + ell * 37)
        splits, ctx_eff = _pick_layer_splits_multi(parts, masks, context, seed + 2 + ell * 13, max_total=2048)
        df_tr = f5._stable_pair_banks(data, gpu_parts, "train_qry", splits["train"], q_max=8, seed=seed + 10 + ell)
        df_vu = f5.compute_bidirectional_dfunc(data, gpu_parts, "val_qry", splits["val"], q_max=8, min_co_count=2, seed=seed + 17 + ell)

        def _align_df(df_orig, orig_atoms, kept):
            idx = np.asarray([int(np.flatnonzero(orig_atoms == x)[0]) for x in kept], dtype=np.int64)
            out_d = {"d_func": df_orig["d_func"][np.ix_(idx, idx)], "valid_bidir": df_orig["valid_bidir"][np.ix_(idx, idx)]}
            if "positive_weight" in df_orig:
                out_d["positive_weight"] = df_orig["positive_weight"][np.ix_(idx, idx)]
            return out_d

        enc = f5.DirectFunctionEncoder(d_model=768, tokens=197, key_dim=128, n_queries=8, set_width=256, sphere_dim=64, set_heads=8, delta_gain=32.0).to(device)
        enc.eval()
        k_vu0, z_vu0, za_vu0, zb_vu0 = f5._encode_atoms_from_part(enc, data, gpu_parts, "val_ctx", splits["val"], ctx_eff, seed + 31 + ell)
        vu0 = f5._eval_relation_metrics(z_vu0, za_vu0, zb_vu0, _align_df(df_vu, splits["val"], k_vu0), kind_compat[k_vu0], 0.05)

        valid_anchors = np.flatnonzero(df_tr["valid_bidir"].any(axis=1))
        batch_anc = 24
        steps_ep = max(1, math.ceil(len(valid_anchors) / batch_anc))
        tot_steps = epochs * steps_ep
        warmup = max(1, steps_ep)
        opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
        rng_tr = np.random.default_rng(seed + 20 + ell)
        tr_atoms_g = splits["train"]
        tr_p = parts["train_ctx"]

        best_loss = float("inf")
        best_ep = -1
        best_vu = None
        best_sd = None
        step = 0
        for ep in range(1, epochs + 1):
            enc.train()
            order = rng_tr.permutation(valid_anchors)
            for s in range(0, len(order), batch_anc):
                anc_b = order[s : s + batch_anc]
                pos_p = []
                for i in anc_b:
                    ev = np.flatnonzero(df_tr["valid_bidir"][i])
                    pw = df_tr["positive_weight"][i, ev].astype(np.float64)
                    pn = pw / pw.sum() if pw.sum() > 0 else None
                    pos_p.append(int(rng_tr.choice(ev, p=pn)))
                uniq_loc = np.unique(np.r_[anc_b, np.asarray(pos_p, dtype=np.int64)])
                ix_m = np.ix_(uniq_loc, uniq_loc)
                v_sub = df_tr["valid_bidir"][ix_m]
                p_sub = df_tr["positive_weight"][ix_m]
                q_sub = np.where(v_sub, 1.0 - df_tr["d_func"][ix_m], 0.0).astype(np.float32)
                w_sub = f5._evidence_pair_weights(v_sub, pos_mat=p_sub)
                g_ids = tr_atoms_g[uniq_loc]
                ra, rb = [], []
                for a in g_ids:
                    sel = choose_rows(tr_p, int(a), 2 * ctx_eff, rng_tr)
                    ra.append(sel[:ctx_eff])
                    rb.append(sel[ctx_eff:])
                oa = f5._observe_gpu(data, gpu_parts, "train_ctx", g_ids, np.stack(ra))
                ob = f5._observe_gpu(data, gpu_parts, "train_ctx", g_ids, np.stack(rb))
                step += 1
                fac = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, tot_steps - warmup))))
                for pg in opt.param_groups:
                    pg["lr"] = lr * fac
                opt.zero_grad(set_to_none=True)
                z1, z2 = enc(oa), enc(ob)
                zj = F.normalize(0.5 * (z1 + z2), p=2, dim=-1, eps=1e-8)
                rel_l, _al = f5._relation_alignment_loss_torch(zj, w_sub, q_sub)
                loss = rel_l + 0.05 * (1.0 - (z1 * z2).sum(dim=-1)).mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite F5 loss at {label} ep={ep}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()

            if ep == 1 or ep % 5 == 0 or ep == epochs:
                enc.eval()
                kv, zv, zav, zbv = f5._encode_atoms_from_part(enc, data, gpu_parts, "val_ctx", splits["val"], ctx_eff, seed + 31 + ell)
                vum = f5._eval_relation_metrics(zv, zav, zbv, _align_df(df_vu, splits["val"], kv), kind_compat[kv], 0.05)
                if vum["relation_loss"] < best_loss:
                    best_loss = float(vum["relation_loss"])
                    best_ep = ep
                    best_vu = vum
                    best_sd = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}

        enc.load_state_dict({k: v.to(device) for k, v in best_sd.items()}, strict=True)
        enc.eval()
        z_all, has_coord, exp_meta = _export_all_coords(enc, gh_cb, gf_cb, env_cb, img_cb, act_cb, r_d, b_d, w_d, masks, lw, lb, leps, max_export_context, seed + 1000 + ell)
        fusion_prep_s = time.time() - t_l
        t_twin = time.time()
        twin_rec = _cross_expert_disjoint_twin_recovery(z_all, has_coord, r_cpu, w_cpu, masks, device=device)
        twin_diag_s = time.time() - t_twin
        if exp_meta["global_centered_pr_64d"] < 10.0:
            raise RuntimeError(f"F5 encoder collapsed at {label}: PR={exp_meta['global_centered_pr_64d']}")
        atomic_torch_save(spheres_dir / f"layer_{label}_encoder.pt", {"state_dict": best_sd, "epoch": best_ep, "layer": label})

        diag = {
            "source": "trained_f5_4task",
            "n_atoms_layer": int(n_l),
            "ctx_eff": int(ctx_eff),
            "n_train_atoms": int(len(splits["train"])),
            "n_val_atoms": int(len(splits["val"])),
            "step0_val_rel_loss": round(float(vu0["relation_loss"]), 5),
            "step0_val_spearman": round(float(vu0["all_pairs"]["spearman_neg_dfunc"]), 4),
            "step0_val_pr": round(float(vu0["spectrum"]["participation_rank"]), 2),
            "best_epoch": int(best_ep),
            "best_val_rel_loss": round(best_loss, 5),
            "best_val_spearman": round(float(best_vu["all_pairs"]["spearman_neg_dfunc"]), 4),
            "best_val_pr": round(float(best_vu["spectrum"]["participation_rank"]), 2),
            "beat_step0": bool(best_loss < float(vu0["relation_loss"])),
            "export": exp_meta,
            "twin_1nn_recovery": twin_rec,
            "fusion_prep_s": round(fusion_prep_s, 2),
            "twin_diag_s": round(twin_diag_s, 3),
            "elapsed_s": round(time.time() - t_l, 2),
        }
        print(
            f"[stage1-4t] {label}: N={n_l:5d} ep={best_ep:2d}/{epochs} "
            f"val_loss={vu0['relation_loss']:.4f}->{best_loss:.4f} "
            f"sp={vu0['all_pairs']['spearman_neg_dfunc']:+.3f}->{best_vu['all_pairs']['spearman_neg_dfunc']:+.3f} "
            f"PR={exp_meta['global_centered_pr_64d']:.1f} twin_1nn={twin_rec['rate']} "
            f"(prep={fusion_prep_s:.1f}s diag={twin_diag_s:.2f}s)",
            flush=True,
        )

        atomic_torch_save(cache_path, {"z": z_all, "has_coord": has_coord, "masses": masses, "diag": diag})
        layer_packs.append({
            "layer_idx": ell, "label": label, "tasks": tasks, "n_experts": n_e,
            "r": r_cpu, "b": b_cpu, "w": w_cpu, "c_matrix": c_cpu,
            "membership": masks, "z": z_all, "has_coord": has_coord,
            "masses": masses, "diag": diag,
        })
        report_layers[label] = diag

        for sp in ("train_ctx", "train_qry", "val_ctx", "val_qry"):
            parts[sp].active = None
        del gpu_parts, gh_cb, gf_cb, enc, r_d, b_d, w_d, lw, lb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fusion_prep_sum_s = sum(float(d.get("fusion_prep_s", d.get("elapsed_s", 0.0))) for d in report_layers.values())
    raw_wall_sum_s = sum(float(d.get("elapsed_s", 0.0)) for d in report_layers.values())
    vec_vals = [float(d["fusion_prep_s"]) for d in report_layers.values() if "fusion_prep_s" in d]
    vec_proj_12_s = round(12.0 * float(np.mean(vec_vals)), 2) if vec_vals else round(fusion_prep_sum_s, 2)
    summary = {
        "tasks": list(tasks),
        "n_layers": n_layers,
        "total_atoms": int(sum(lp["membership"].shape[1] for lp in layer_packs)),
        "capture_elapsed_s": cap_pack["elapsed_s"],
        "encoder_train_sum_elapsed_s": round(fusion_prep_sum_s, 2),
        "raw_including_cpu_diag_sum_s": round(raw_wall_sum_s, 2),
        "vectorized_projected_12layer_s": vec_proj_12_s,
        "wall_elapsed_s": round(time.time() - t_stage1, 2),
        "physical_oracles": cap_pack["physical_oracles"],
        "layers": report_layers,
    }
    atomic_write_json(out_dir / "stage1_4task_all12_report.json", summary)
    return layer_packs, summary


# ---------------------------------------------------------------------------
# Stage 2: General E-Expert Disjoint-Mask Pre-Reduction, Semi-Relaxed OT & Fast LS Init
# ---------------------------------------------------------------------------
def _safe_unit_directions_multi(layer_pack: dict[str, Any]) -> np.ndarray:
    return _safe_unit_directions(layer_pack)


def homologous_pre_reduction_multi(
    layer_pack: dict[str, Any],
    mode: str = "sphere",
    target_m: int = 3072,
    device: torch.device | None = None,
) -> list[list[int]]:
    """Disjoint-mask greedy homologous pre-reduction (N_l -> target_m) for arbitrary E experts.

    Never merges two atoms sharing an active expert mask bit during homologous pre-reduction,
    preventing intra-expert neuron collisions when condensing 2/3/4-way homologous twins.
    """
    mem = layer_pack["membership"].astype(np.bool_)
    n_e, n_l = mem.shape
    if n_l <= target_m:
        return [[i] for i in range(n_l)]
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if mode == "sphere":
        feat = torch.from_numpy(_safe_unit_directions_multi(layer_pack)).to(dev, dtype=torch.float32)
        sim = (feat @ feat.T).clamp(-1.0, 1.0)
    elif mode == "param_ref":
        rn = F.normalize(layer_pack["r"].to(dev, dtype=torch.float32), dim=-1)
        wn = F.normalize(layer_pack["w"].to(dev, dtype=torch.float32), dim=-1)
        sim = 0.5 * (rn @ rn.T + wn @ wn.T)
    else:
        raise ValueError(f"Unknown pre-reduction mode: {mode}")

    # Bitmask representation (E <= 30)
    bits = (1 << np.arange(n_e, dtype=np.int64))
    mask_int = (mem.astype(np.int64) * bits[:, None]).sum(axis=0)
    mask_t = torch.from_numpy(mask_int).to(dev)
    full_mask = (1 << n_e) - 1

    # Maintain alive clusters on GPU: disallow self & overlapping masks first!
    alive = torch.ones(n_l, dtype=torch.bool, device=dev)
    members: list[list[int]] = [[i] for i in range(n_l)]
    clusters_feat = feat if mode == "sphere" else torch.cat([F.normalize(layer_pack["r"].to(dev, dtype=torch.float32), dim=-1), F.normalize(layer_pack["w"].to(dev, dtype=torch.float32), dim=-1)], dim=1) / math.sqrt(2.0)

    # Disjointness bonus: +10.0 so ALL disjoint-mask twins are paired before any fallback overlap merge
    disjoint = ((mask_t[:, None] & mask_t[None, :]) == 0)
    score = torch.where(disjoint, sim + 10.0, sim)
    score.fill_diagonal_(-1e9)

    # Fast batch-greedy pre-reduction: each round extracts non-conflicting top pairs above threshold,
    # finishing in ~15-40 GPU passes instead of 6,000 sequential argmaxes!
    n_cur = n_l
    while n_cur > target_m:
        need = n_cur - target_m
        row_max, row_arg = torch.max(score, dim=1)
        # Keep only alive rows that have a valid partner
        valid = alive & (row_max > -1e8)
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0:
            break
        # Mutual best or greedy descending batch (up to min(need, 512) pairs per pass)
        v_scores = row_max[v_idx]
        take_k = min(int(v_idx.numel()), max(1, min(need, 512)))
        top_vals, top_pos = torch.topk(v_scores, k=take_k)
        cands = v_idx[top_pos].tolist()
        partners = row_arg[v_idx[top_pos]].tolist()

        used_round: set[int] = set()
        merged_pairs: list[tuple[int, int]] = []
        for a, b in zip(cands, partners):
            if a == b or a in used_round or b in used_round:
                continue
            if not bool(alive[a].item()) or not bool(alive[b].item()):
                continue
            used_round.add(a)
            used_round.add(b)
            merged_pairs.append((a, b))
            if len(merged_pairs) >= need:
                break
        if not merged_pairs:
            # Fallback single highest entry
            flat = int(torch.argmax(score).item())
            merged_pairs.append((flat // n_l, flat % n_l))

        for a, b in merged_pairs:
            members[a].extend(members[b])
            members[b] = []
            alive[b] = False
            mask_t[a] = mask_t[a] | mask_t[b]
            # Mean feature update
            va = clusters_feat[a] + clusters_feat[b]
            clusters_feat[a] = F.normalize(va, dim=0)
            score[b, :] = -1e9
            score[:, b] = -1e9
        # Recompute updated rows/cols for merged `a` in one vectorized matmul!
        a_list = [p[0] for p in merged_pairs]
        a_t = torch.tensor(a_list, dtype=torch.long, device=dev)
        if mode == "sphere":
            new_sim = (clusters_feat[a_t] @ clusters_feat.T).clamp(-1.0, 1.0)
        else:
            new_sim = (clusters_feat[a_t] @ clusters_feat.T).clamp(-1.0, 1.0)
        new_disj = ((mask_t[a_t, None] & mask_t[None, :]) == 0)
        new_sc = torch.where(new_disj, new_sim + 10.0, new_sim)
        new_sc = torch.where(alive[None, :], new_sc, torch.full_like(new_sc, -1e9))
        for ri, ai in enumerate(a_list):
            new_sc[ri, ai] = -1e9
        score[a_t, :] = new_sc
        score[:, a_t] = new_sc.T
        n_cur -= len(merged_pairs)

    clusters = [g for g in members if g]
    assert len(clusters) == target_m, f"Expected {target_m}, got {len(clusters)}"
    flat = [u for g in clusters for u in g]
    assert len(flat) == n_l and len(set(flat)) == n_l
    return clusters


def semi_relaxed_ot_partition_multi(
    layer_pack: dict[str, Any],
    pre_clusters: list[list[int]],
    alpha_vec: Sequence[float],
    k_slots: int = 2560,
    transport_metric: str = "sphere",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Mass-conserving semi-relaxed OT (P_l 1 = mu_l(alpha), non-uniform student marginals) for E experts."""
    masses = np.maximum(layer_pack["masses"].astype(np.float64), 0.0)  # [E, N_l]
    n_e, n_l = masses.shape
    a_arr = np.asarray(alpha_vec, dtype=np.float64)
    a_arr = a_arr / max(float(a_arr.sum()), 1e-12)
    mu_raw = np.maximum((a_arr[:, None] * masses).sum(axis=0), 1e-9)
    mu = mu_raw / mu_raw.sum()

    if transport_metric == "sphere":
        z_all = _safe_unit_directions_multi(layer_pack)
    else:
        rn = F.normalize(layer_pack["r"].float(), dim=-1).numpy().astype(np.float64)
        wn = F.normalize(layer_pack["w"].float(), dim=-1).numpy().astype(np.float64)
        z_all = np.concatenate([rn, wn], axis=1) / math.sqrt(2.0)

    m0 = len(pre_clusters)
    if m0 < k_slots:
        raise ValueError(f"pre_clusters {m0} < k_slots {k_slots}")

    alive = [True] * m0
    members: list[list[int]] = [list(g) for g in pre_clusters]
    c_mass = np.array([float(mu[g].sum()) for g in members], dtype=np.float64)
    c_vec = np.zeros((m0, z_all.shape[1]), dtype=np.float64)
    for r, g in enumerate(members):
        v = (mu[g, None] * z_all[g]).sum(axis=0)
        nv = np.linalg.norm(v)
        c_vec[r] = v / nv if nv > 1e-12 else z_all[g[0]]

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vt = torch.tensor(c_vec, dtype=torch.float32, device=dev)
    mt = torch.tensor(c_mass, dtype=torch.float32, device=dev)
    dist_m = (1.0 - (vt @ vt.T).clamp(-1.0, 1.0)).clamp_min(0.0)
    cost_m = (mt[:, None] * mt[None, :] / (mt[:, None] + mt[None, :]).clamp_min(1e-30)) * dist_m
    cost_m.fill_diagonal_(float("inf"))

    alive_t = torch.ones(m0, dtype=torch.bool, device=dev)
    total_ot_cost = 0.0
    for _ in range(m0 - k_slots):
        flat_idx = int(torch.argmin(cost_m).item())
        a, b = flat_idx // m0, flat_idx % m0
        if a > b:
            a, b = b, a
        total_ot_cost += float(cost_m[a, b].item())
        ma, mb = float(mt[a].item()), float(mt[b].item())
        v_new = ma * vt[a] + mb * vt[b]
        nv = float(v_new.norm().item())
        vt[a] = v_new / nv if nv > 1e-12 else vt[a]
        mt[a] = ma + mb
        members[a].extend(members[b])
        members[b] = []
        alive[b] = False
        alive_t[b] = False
        d_row = (1.0 - (vt @ vt[a]).clamp(-1.0, 1.0)).clamp_min(0.0)
        c_row = (mt * mt[a] / (mt + mt[a]).clamp_min(1e-30)) * d_row
        c_row = torch.where(alive_t, c_row, torch.full_like(c_row, float("inf")))
        c_row[a] = float("inf")
        cost_m[a, :] = c_row
        cost_m[:, a] = c_row
        cost_m[b, :] = float("inf")
        cost_m[:, b] = float("inf")

    assign = np.full(n_l, -1, dtype=np.int64)
    student_mass = np.zeros(k_slots, dtype=np.float64)
    slot_i = 0
    for r in range(m0):
        if alive[r]:
            for u in members[r]:
                assign[u] = slot_i
            student_mass[slot_i] = float(mu[members[r]].sum())
            slot_i += 1
    assert slot_i == k_slots
    inv = check_partition_invariants(assign, n_l, k_slots, mu, mu.copy())
    inv["total_ot_cost"] = round(total_ot_cost, 6)
    return {"assign": assign, "mu": mu, "student_mass": student_mass, "info": inv}


@torch.no_grad()
def fast_init_layer_slots_multi(
    layer_pack: dict[str, Any],
    probe_layer: dict[str, Any],
    probe_env: np.ndarray,
    assign: np.ndarray,
    k_slots: int,
    device: torch.device,
    *,
    slot_subset: list[int] | None = None,
    prev_params: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Zero-iteration closed-form student RW initialization for arbitrary E experts."""
    r_t = layer_pack["r"].to(device=device, dtype=torch.float32)
    b_t = layer_pack["b"].to(device=device, dtype=torch.float32)
    w_t = layer_pack["w"].to(device=device, dtype=torch.float32)
    mask_np = layer_pack["membership"].astype(np.bool_)
    mask_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    n_e = mask_np.shape[0]
    m_comb = layer_pack["masses"].sum(axis=0)

    h_p = probe_layer["h"].to(device=device, dtype=torch.float32)
    s_n, t_n, d = h_p.shape
    h_f = h_p.reshape(s_n * t_n, d)
    env_t = torch.as_tensor(probe_env, dtype=torch.long, device=device)
    sw_row = torch.zeros(s_n, dtype=torch.float32, device=device)
    for e in range(n_e):
        em = env_t == e
        cnt = int(em.sum().item())
        if cnt > 0:
            sw_row[em] = (1.0 / n_e) / cnt
    sw = sw_row.repeat_interleave(t_n)

    if prev_params is not None and slot_subset is not None:
        r_out = prev_params["r"].clone()
        b_out = prev_params["b1"].clone()
        w_out = prev_params["w"].clone()
        c_out = prev_params["b2"].clone()
        targets = sorted(set(int(x) for x in slot_subset))
    else:
        r_out = torch.empty((k_slots, d), dtype=torch.float32, device="cpu")
        b_out = torch.empty((k_slots,), dtype=torch.float32, device="cpu")
        w_out = torch.empty((k_slots, d), dtype=torch.float32, device="cpu")
        c_out = layer_pack["c_matrix"].float().mean(dim=0).cpu()
        targets = list(range(k_slots))

    target_set = set(targets)
    groups: dict[int, list[int]] = {j: [] for j in targets}
    for i, s_id in enumerate(assign):
        si = int(s_id)
        if si in target_set:
            groups[si].append(i)

    rn_cpu = F.normalize(layer_pack["r"].float(), dim=-1).numpy()
    r_np = layer_pack["r"].float().numpy()
    b_np = layer_pack["b"].float().numpy()
    w_np = layer_pack["w"].float().numpy()

    ls_slots: list[int] = []
    ls_groups: list[list[int]] = []
    ls_r_init: list[np.ndarray] = []
    ls_b_init: list[float] = []
    for j in targets:
        g = groups[j]
        if not g:
            raise RuntimeError(f"Empty group for slot {j}")
        if len(g) == 1 and bool(mask_np[:, g[0]].all()):
            u = g[0]
            r_out[j] = torch.from_numpy(r_np[u])
            b_out[j] = float(b_np[u])
            w_out[j] = torch.from_numpy(w_np[u])
            continue
        dom = max(g, key=lambda idx: float(m_comb[idx]))
        hom = [i for i in g if float(rn_cpu[i] @ rn_cpu[dom]) > 0.85]
        w_hom = np.array([max(float(m_comb[i]), 1e-9) for i in hom], dtype=np.float64)
        w_hom /= w_hom.sum()
        r_avg = (w_hom[:, None] * r_np[hom]).sum(axis=0)
        mean_norm = float((w_hom * np.linalg.norm(r_np[hom], axis=1)).sum())
        rn_avg = float(np.linalg.norm(r_avg))
        r_avg = r_avg * (mean_norm / rn_avg) if rn_avg > 1e-8 else r_np[dom]
        b_avg = float((w_hom * b_np[hom]).sum())
        ls_slots.append(j)
        ls_groups.append(g)
        ls_r_init.append(r_avg.astype(np.float32))
        ls_b_init.append(b_avg)

    if ls_slots:
        r_init_all = torch.from_numpy(np.stack(ls_r_init, axis=0)).to(device)
        b_init_all = torch.tensor(ls_b_init, dtype=torch.float32, device=device)
        chunk = 64
        for c0 in range(0, len(ls_slots), chunk):
            c1 = min(c0 + chunk, len(ls_slots))
            sub_g = ls_groups[c0:c1]
            mc = len(sub_g)
            uniq_t = sorted({u for g in sub_g for u in g})
            u2l = {u: idx for idx, u in enumerate(uniq_t)}
            ut_t = torch.tensor(uniq_t, dtype=torch.long, device=device)
            g_u = quick_gelu(F.linear(h_f, r_t[ut_t], b_t[ut_t]))
            m_u = mask_t[env_t][:, ut_t].float().repeat_interleave(t_n, dim=0)
            g_u = g_u * m_u
            g_s = quick_gelu(F.linear(h_f, r_init_all[c0:c1], b_init_all[c0:c1])).T
            wg_s = g_s * sw[None, :]
            denom = (wg_s * g_s).sum(dim=1).clamp_min(1e-12)
            g_coeff = wg_s @ g_u
            w_sub = torch.zeros((mc, d), dtype=torch.float32, device=device)
            w_u_mat = w_t[ut_t]
            for mi, g in enumerate(sub_g):
                locs = torch.tensor([u2l[u] for u in g], dtype=torch.long, device=device)
                w_sub[mi] = g_coeff[mi, locs] @ w_u_mat[locs]
            w_sub = w_sub / denom[:, None]
            idx_cpu = torch.tensor(ls_slots[c0:c1], dtype=torch.long)
            r_out[idx_cpu] = r_init_all[c0:c1].cpu()
            b_out[idx_cpu] = b_init_all[c0:c1].cpu()
            w_out[idx_cpu] = w_sub.cpu()

    return {"r": r_out, "b1": b_out, "w": w_out, "b2": c_out}


class MultiTaskPostLNSurrogate:
    """E-task 12-layer post-LN relative error surrogate + standardized ridge & calibrated prior.

    Screening-only: surrogate predictions NEVER enter the real Pareto archive.
    """
    def __init__(self, layer_packs: list[dict[str, Any]], probe_pack: dict[str, Any], device: torch.device) -> None:
        self.device = device
        self.n_layers = len(layer_packs)
        self.n_e = int(layer_packs[0]["n_experts"])
        self.env = probe_pack["env"]
        self.e_masks = [torch.as_tensor(self.env == e, device=device) for e in range(self.n_e)]
        self.t_h = []
        self.t_bg_no_mlp = []
        self.t_ln_full = []
        self.t_lns = []
        self.t_energy = np.zeros((self.n_layers, self.n_e), dtype=np.float64)

        with torch.no_grad():
            env_t = torch.as_tensor(self.env, dtype=torch.long, device=device)
            for ell in range(self.n_layers):
                pl = probe_pack["layers"][ell]
                lp = layer_packs[ell]
                h = pl["h"].to(device=device, dtype=torch.float32)
                full = pl["full"].to(device=device, dtype=torch.float32)
                lw = pl["ln_weight"].to(device=device, dtype=torch.float32)
                lb = pl["ln_bias"].to(device=device, dtype=torch.float32)
                leps = float(pl["ln_eps"])
                r_t, b_t, w_t = lp["r"].to(device), lp["b"].to(device), lp["w"].to(device)
                msk = torch.as_tensor(lp["membership"], dtype=torch.float32, device=device)
                c_t = lp["c_matrix"].to(device)[env_t]

                mlp_t = torch.zeros_like(full)
                for j0 in range(0, r_t.shape[0], 512):
                    j1 = min(j0 + 512, r_t.shape[0])
                    g = quick_gelu(F.linear(h, r_t[j0:j1], b_t[j0:j1]))
                    g = g * msk[env_t, j0:j1][:, None, :]
                    mlp_t += F.linear(g, w_t[j0:j1].T)
                mlp_t = mlp_t + c_t[:, None, :]
                bg = full - mlp_t
                ln_full = F.layer_norm(full, (768,), lw, lb, leps)
                d_t = ln_full - F.layer_norm(bg, (768,), lw, lb, leps)
                for e in range(self.n_e):
                    self.t_energy[ell, e] = max(float(d_t[self.e_masks[e]].square().sum().item()), 1e-12)
                self.t_h.append(h)
                self.t_bg_no_mlp.append(bg)
                self.t_ln_full.append(ln_full)
                self.t_lns.append((lw, lb, leps))

        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.xm: np.ndarray | None = None
        self.xs: np.ndarray | None = None
        self.prior_scales: np.ndarray = np.ones(self.n_e, dtype=np.float64)

    @torch.no_grad()
    def layer_error(self, ell: int, params_ell: dict[str, torch.Tensor]) -> tuple[float, ...]:
        h = self.t_h[ell]
        r_s = params_ell["r"].to(self.device)
        b_s = params_ell["b1"].to(self.device)
        w_s = params_ell["w"].to(self.device)
        c_s = params_ell["b2"].to(self.device)
        lw, lb, leps = self.t_lns[ell]
        mlp_s = F.linear(quick_gelu(F.linear(h, r_s, b_s)), w_s.T, c_s)
        ln_s = F.layer_norm(self.t_bg_no_mlp[ell] + mlp_s, (768,), lw, lb, leps)
        err = (ln_s - self.t_ln_full[ell]).square()
        return tuple(float(err[self.e_masks[e]].sum().item()) / self.t_energy[ell, e] for e in range(self.n_e))

    def feature_vector(self, layer_params: list[dict[str, torch.Tensor]]) -> tuple[np.ndarray, list[tuple[float, ...]]]:
        scache = [self.layer_error(ell, layer_params[ell]) for ell in range(self.n_layers)]
        feat = np.asarray([x for tup in scache for x in tup], dtype=np.float64)
        return feat, scache

    def fit(self, real_archive: list[dict[str, Any]], lam: float = 1.0) -> None:
        if len(real_archive) < 3:
            self.W = None
            return
        x = np.stack([ind["surr_feat"] for ind in real_archive], axis=0)  # [N, L*E]
        y = np.asarray([ind["val_loss_10"] for ind in real_archive], dtype=np.float64)  # [N, E]
        xm = x.mean(axis=0, keepdims=True)
        xs = np.maximum(x.std(axis=0, keepdims=True), 1e-6)
        xz = (x - xm) / xs
        a_mat = xz.T @ xz + np.eye(xz.shape[1], dtype=np.float64) * lam
        ym = y.mean(axis=0)
        self.xm = xm[0]
        self.xs = xs[0]
        self.b = ym
        self.W = np.linalg.solve(a_mat, xz.T @ (y - ym[None, :]))  # [L*E, E]
        self.prior_scales = np.array([
            float(ym[e] / max(float(x[:, e :: self.n_e].mean()), 1e-8))
            for e in range(self.n_e)
        ], dtype=np.float64)

    def predict(self, feat: np.ndarray) -> tuple[float, ...]:
        priors = np.array([float(feat[e :: self.n_e].mean()) for e in range(self.n_e)], dtype=np.float64)
        if self.W is None or self.b is None or self.xm is None or self.xs is None:
            return tuple(float(p) for p in priors)
        xz = (feat - self.xm) / self.xs
        ridge = self.b + xz @ self.W
        blended = 0.5 * ridge + 0.5 * (self.prior_scales * priors)
        return tuple(float(v) for v in blended)


# ---------------------------------------------------------------------------
# Multi-Task Deterministic KD Trainer (Total Batch = 64 = 16 per task)
# ---------------------------------------------------------------------------
class MultiTaskDeterministicKDTrainer:
    """Bit-exact deterministic batch stream across E tasks so 0->10 + restore + 10->1000
    matches uninterrupted 0->1000 training bit-for-bit.
    """
    def __init__(
        self,
        tasks: Sequence[str],
        caches: dict[str, dict[str, Any]],
        proj_w: torch.Tensor,
        heads: dict[str, torch.Tensor],
        logit_scale: float,
        device: torch.device,
        *,
        total_steps: int = 1000,
        batch_per_task: int = 16,
        lr_peak: float = 1.2e-5,
        lr_start: float = 3.0e-6,
        lr_min: float = 2.0e-6,
        warmup_steps: int = 10,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        seed: int = 4042,
    ) -> None:
        self.tasks = tuple(tasks)
        self.n_e = len(self.tasks)
        self.device = device
        self.proj_w = proj_w.detach().float().to(device)
        self.heads = {t: F.normalize(heads[t].detach().float().to(device), p=2, dim=-1) for t in self.tasks}
        self.logit_scale = float(logit_scale)
        self.total_steps = int(total_steps)
        self.batch_per_task = int(batch_per_task)
        self.lr_peak = float(lr_peak)
        self.lr_start = float(lr_start)
        self.lr_min = float(lr_min)
        self.warmup_steps = int(warmup_steps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)

        self.tr_px = {t: caches[t]["train_pixels"].float().to(device) for t in self.tasks}
        self.tr_emb = {t: caches[t]["train_teacher_embeds"].float().to(device) for t in self.tasks}
        self.va_px = {t: caches[t]["val_pixels"].float().to(device) for t in self.tasks}
        self.va_emb = {t: caches[t]["val_teacher_embeds"].float().to(device) for t in self.tasks}
        self.va_lbl = {t: caches[t]["val_labels"].long().to(device) for t in self.tasks}

        rng = np.random.default_rng(seed + 9001)
        self.batches: dict[str, np.ndarray] = {}
        for t in self.tasks:
            n_t = self.tr_px[t].shape[0]
            self.batches[t] = np.stack([rng.choice(n_t, self.batch_per_task, replace=False) for _ in range(self.total_steps)], axis=0)

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            frac = float(step) / float(max(self.warmup_steps, 1))
            return self.lr_start + frac * (self.lr_peak - self.lr_start)
        prog = float(step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        return self.lr_min + 0.5 * (self.lr_peak - self.lr_min) * (1.0 + math.cos(math.pi * prog))

    def make_optimizer(self, student) -> torch.optim.AdamW:
        return torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=self.lr_start, weight_decay=self.weight_decay)

    def _embed(self, student, px: torch.Tensor) -> torch.Tensor:
        out = student(pixel_values=px).pooler_output
        return F.normalize(F.linear(out, self.proj_w), p=2, dim=-1)

    def run_steps_with_efficiency(
        self,
        student,
        opt: torch.optim.AdamW,
        start_step: int,
        end_step: int,
        *,
        eval_steps: Sequence[int] = (),
        tag: str = "",
        log_every: int = 0,
        prior_pure_kd_s: float = 0.0,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run [start_step, end_step), timing PURE gradient steps (excluding val_cache eval!)."""
        eval_set = set(int(s) for s in eval_steps)
        student.train()
        params = [p for p in student.parameters() if p.requires_grad]
        records: list[dict[str, Any]] = []
        pure_kd_s = float(prior_pure_kd_s)

        for step in range(start_step, end_step):
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            ts0 = time.perf_counter()

            cur_lr = self.lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            task_losses = {}
            for t in self.tasks:
                ix = torch.as_tensor(self.batches[t][step], dtype=torch.long, device=self.device)
                v = self._embed(student, self.tr_px[t].index_select(0, ix))
                lt = (v - self.tr_emb[t].index_select(0, ix)).pow(2).sum(dim=-1).mean()
                task_losses[t] = float(lt.detach().item())
                (lt / float(self.n_e)).backward()
                loss_sum += task_losses[t] / float(self.n_e)
            if not math.isfinite(loss_sum):
                raise FloatingPointError(f"Non-finite KD loss at step {step} ({tag})")
            torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
            opt.step()

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            pure_kd_s += time.perf_counter() - ts0

            cur_step_1 = step + 1
            if cur_step_1 in eval_set or (log_every > 0 and (cur_step_1 % log_every == 0 or cur_step_1 == end_step)):
                rec: dict[str, Any] = {
                    "step": int(cur_step_1),
                    "lr": round(cur_lr, 8),
                    "train_loss": round(loss_sum, 6),
                    "pure_kd_s": round(pure_kd_s, 3),
                }
                if cur_step_1 in eval_set:
                    rec["val"] = self.evaluate_val_cache(student)
                    student.train()
                records.append(rec)
                if log_every > 0 and ("val" in rec or cur_step_1 % log_every == 0 or cur_step_1 == end_step):
                    if "val" in rec:
                        acc_s = " ".join(f"{t[0].upper()}={rec['val'][t]['acc']:.4f}" for t in self.tasks)
                        l_s = " ".join(f"{rec['val'][t]['kd_loss']:.4f}" for t in self.tasks)
                        print(f"  [KD:{tag}] step {cur_step_1:4d}/{end_step} pure={pure_kd_s:5.1f}s tr={loss_sum:.4f} val_L=({l_s}) {acc_s}", flush=True)
                    else:
                        print(f"  [KD:{tag}] step {cur_step_1:4d}/{end_step} pure={pure_kd_s:5.1f}s tr={loss_sum:.4f}", flush=True)
        return records, pure_kd_s

    @torch.no_grad()
    def evaluate_val_cache(self, student, batch_size: int = 64) -> dict[str, dict[str, float]]:
        student.eval()
        out = {}
        for t in self.tasks:
            px_all, em_all, lb_all, hw = self.va_px[t], self.va_emb[t], self.va_lbl[t], self.heads[t]
            loss_sum = 0.0
            corr = 0
            n = int(px_all.shape[0])
            for i0 in range(0, n, batch_size):
                i1 = min(i0 + batch_size, n)
                v = self._embed(student, px_all[i0:i1])
                loss_sum += float((v - em_all[i0:i1]).pow(2).sum(dim=-1).sum().item())
                corr += int(((self.logit_scale * (v @ hw.T)).argmax(dim=-1) == lb_all[i0:i1]).sum().item())
            out[t] = {"kd_loss": round(loss_sum / n, 6), "acc": round(corr / n, 5)}
        return out


def _opt_state_to_cpu(opt: torch.optim.AdamW) -> dict:
    st = copy.deepcopy(opt.state_dict())
    for k, v in st["state"].items():
        st["state"][k] = {sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv)) for sk, sv in v.items()}
    return st


def _opt_state_to_device(opt: torch.optim.AdamW, saved_cpu: dict, device: torch.device) -> None:
    st = copy.deepcopy(saved_cpu)
    for k, v in st["state"].items():
        st["state"][k] = {sk: (sv.to(device) if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
    opt.load_state_dict(st)


# ---------------------------------------------------------------------------
# Operators: Sphere-KNN Mutation (EC), Random Feasible Mutation, Block Crossover
# ---------------------------------------------------------------------------
def build_sphere_knn_table(layer_packs: list[dict[str, Any]], k_nn: int = 24) -> list[np.ndarray]:
    knns = []
    for lp in layer_packs:
        z = _safe_unit_directions_multi(lp).astype(np.float32)
        sim = z @ z.T
        np.fill_diagonal(sim, -2.0)
        k_use = min(k_nn, len(z) - 1)
        idx = np.argpartition(-sim, k_use - 1, axis=1)[:, :k_use]
        row_s = np.take_along_axis(sim, idx, axis=1)
        knns.append(np.take_along_axis(idx, np.argsort(-row_s, axis=1), axis=1).astype(np.int64))
    return knns


def _mutate_individual_multi(
    parent: dict[str, Any],
    layer_packs: list[dict[str, Any]],
    probe_pack: dict[str, Any],
    knn_tables: list[np.ndarray] | None,
    surrogate: MultiTaskPostLNSurrogate | None,
    rng: np.random.Generator,
    k_slots: int,
    device: torch.device,
    *,
    mode: str = "sphere_knn",  # "sphere_knn" | "random"
    n_blocks: int | None = None,
    n_edits_per_block: int = 32,
) -> dict[str, Any]:
    assigns = [a.copy() for a in parent["assigns"]]
    l_params = [{k: v.clone() for k, v in lp.items()} for lp in parent["layer_params"]]
    surr_cache = list(parent["surr_cache"]) if parent.get("surr_cache") is not None else None
    nb = int(n_blocks if n_blocks is not None else rng.choice([1, 2]))
    chosen_blocks = rng.choice(len(layer_packs), nb, replace=False).tolist()

    for ell in chosen_blocks:
        lp = layer_packs[ell]
        a = assigns[ell]
        n_l = len(a)
        counts = np.bincount(a, minlength=k_slots)
        affected: set[int] = set()
        for _ in range(n_edits_per_block):
            multi = np.flatnonzero(counts[a] >= 2)
            if len(multi) == 0:
                break
            u = int(rng.choice(multi))
            old_s = int(a[u])
            if counts[old_s] < 2:
                continue
            if mode == "sphere_knn":
                assert knn_tables is not None
                cands = [int(a[v]) for v in knn_tables[ell][u] if int(a[v]) != old_s]
                if not cands:
                    continue
                new_s = int(cands[int(rng.integers(0, min(8, len(cands))))])
            else:
                # Pure random feasible reassignment (no spherical KNN, no surrogate)
                new_s = int(rng.integers(0, k_slots - 1))
                if new_s >= old_s:
                    new_s += 1
            a[u] = new_s
            counts[old_s] -= 1
            counts[new_s] += 1
            affected.add(old_s)
            affected.add(new_s)

        if affected:
            check_partition_invariants(a, n_l, k_slots, np.zeros(n_l))
            l_params[ell] = fast_init_layer_slots_multi(
                lp, probe_pack["layers"][ell], probe_pack["env"], a, k_slots, device,
                slot_subset=sorted(affected), prev_params=l_params[ell],
            )
            if surrogate is not None and surr_cache is not None:
                surr_cache[ell] = surrogate.layer_error(ell, l_params[ell])

    feat = np.asarray([x for tup in surr_cache for x in tup], dtype=np.float64) if surr_cache is not None else None
    return {
        "assigns": assigns,
        "layer_params": l_params,
        "surr_cache": surr_cache,
        "surr_feat": feat,
        "mutated_blocks": chosen_blocks,
        "real_evaluated": False,
    }


def _crossover_blocks_multi(p1: dict[str, Any], p2: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    n_l = len(p1["assigns"])
    take_p2 = rng.random(n_l) < 0.5
    if not take_p2.any():
        take_p2[int(rng.integers(0, n_l))] = True
    if take_p2.all():
        take_p2[int(rng.integers(0, n_l))] = False
    assigns = [(p2 if take_p2[ell] else p1)["assigns"][ell].copy() for ell in range(n_l)]
    l_params = [{k: v.clone() for k, v in (p2 if take_p2[ell] else p1)["layer_params"][ell].items()} for ell in range(n_l)]
    has_sc = (p1.get("surr_cache") is not None) and (p2.get("surr_cache") is not None)
    surr_cache = [(p2 if take_p2[ell] else p1)["surr_cache"][ell] for ell in range(n_l)] if has_sc else None
    feat = np.asarray([x for tup in surr_cache for x in tup], dtype=np.float64) if surr_cache is not None else None
    return {
        "assigns": assigns,
        "layer_params": l_params,
        "surr_cache": surr_cache,
        "surr_feat": feat,
        "real_evaluated": False,
    }


def _evaluate_candidate_q10_multi(
    ind: dict[str, Any],
    base_vision,
    trainer: MultiTaskDeterministicKDTrainer,
    q_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    student = build_student_vision_from_params(base_vision, ind["layer_params"], device)
    v0 = trainer.evaluate_val_cache(student)
    opt = trainer.make_optimizer(student)
    recs, pure_s = trainer.run_steps_with_efficiency(student, opt, 0, q_steps, eval_steps=(), tag=ind["id"])
    v10 = trainer.evaluate_val_cache(student)
    rw_cpu = extract_student_rw_cpu(student)
    opt_cpu = _opt_state_to_cpu(opt)
    del student, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ind["real_evaluated"] = True
    ind["step_completed"] = int(q_steps)
    ind["val_0"] = v0
    ind["val_10"] = v10
    ind["val_loss_10"] = tuple(float(v10[t]["kd_loss"]) for t in trainer.tasks)
    ind["q10_pure_s"] = round(pure_s, 3)
    ind["q10_rw_cpu"] = rw_cpu
    ind["q10_opt_cpu"] = opt_cpu
    return ind


def _build_seed_multi(
    seed_id: str,
    layer_packs: list[dict[str, Any]],
    probe_pack: dict[str, Any],
    surrogate: MultiTaskPostLNSurrogate,
    pre_mode: str,
    alpha_vec: Sequence[float],
    k_slots: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    assigns, l_params, ot_infos = [], [], []
    for lp in layer_packs:
        pre = homologous_pre_reduction_multi(lp, mode=pre_mode, target_m=3072, device=device)
        ot = semi_relaxed_ot_partition_multi(lp, pre, alpha_vec=alpha_vec, k_slots=k_slots, transport_metric="sphere", device=device)
        params_l = fast_init_layer_slots_multi(lp, probe_pack["layers"][lp["layer_idx"]], probe_pack["env"], ot["assign"], k_slots, device)
        assigns.append(ot["assign"])
        l_params.append(params_l)
        ot_infos.append(ot["info"])
    feat, scache = surrogate.feature_vector(l_params)
    dt = round(time.time() - t0, 2)
    print(f"[seed-4t] built {seed_id} (pre={pre_mode}, alpha={list(alpha_vec)}, K={k_slots}) in {dt:.1f}s", flush=True)
    return {
        "id": seed_id,
        "origin": f"seed_{pre_mode}_{','.join(f'{x:.2f}' for x in alpha_vec)}",
        "assigns": assigns,
        "layer_params": l_params,
        "surr_cache": scache,
        "surr_feat": feat,
        "ot_infos": ot_infos,
        "build_elapsed_s": dt,
        "real_evaluated": False,
    }


def _build_plain_kd_init(teacher_visions: dict[str, Any], tasks: Sequence[str], k_slots: int) -> list[dict[str, torch.Tensor]]:
    """4-expert Task-Arithmetic weight average, keeping top-K neurons per layer by ||r||_2 * ||w||_2."""
    n_l = len(get_vision_encoder_layers(teacher_visions[tasks[0]]))
    out = []
    with torch.no_grad():
        for ell in range(n_l):
            rs, bs, ws, cs = [], [], [], []
            for t in tasks:
                mlp = get_vision_encoder_layers(teacher_visions[t])[ell].mlp
                rs.append(mlp.fc1.weight.detach().float().cpu())
                bs.append(mlp.fc1.bias.detach().float().cpu())
                ws.append(mlp.fc2.weight.detach().float().cpu().T.contiguous())
                cs.append(mlp.fc2.bias.detach().float().cpu())
            r_avg = sum(rs) / len(tasks)
            b_avg = sum(bs) / len(tasks)
            w_avg = sum(ws) / len(tasks)
            c_avg = sum(cs) / len(tasks)
            imp = r_avg.norm(dim=1) * w_avg.norm(dim=1)
            top = torch.topk(imp, k=k_slots, largest=True, sorted=True).indices
            out.append({
                "r": r_avg.index_select(0, top).contiguous(),
                "b1": b_avg.index_select(0, top).contiguous(),
                "w": w_avg.index_select(0, top).contiguous(),
                "b2": c_avg.contiguous(),
            })
    return out


def _compute_efficiency_targets(
    curve: list[dict[str, Any]],
    teacher_val_acc: dict[str, float],
    tasks: Sequence[str],
    overhead_s: float,
) -> dict[str, Any]:
    """Compute earliest step, pure KD time, and total fusion time (including overhead) for targets."""
    targets = {
        "all_within_2pt": lambda val: all(val[t]["acc"] >= teacher_val_acc[t] - 0.02 for t in tasks),
        "all_within_3pt": lambda val: all(val[t]["acc"] >= teacher_val_acc[t] - 0.03 for t in tasks),
        "mean_within_2pt": lambda val: float(np.mean([val[t]["acc"] for t in tasks])) >= float(np.mean([teacher_val_acc[t] for t in tasks])) - 0.02,
    }
    res = {}
    for name, pred in targets.items():
        hit = None
        for r in curve:
            if "val" in r and pred(r["val"]):
                hit = {
                    "reached": True,
                    "step": int(r["step"]),
                    "pure_kd_s": round(float(r["pure_kd_s"]), 2),
                    "total_fusion_s": round(overhead_s + float(r["pure_kd_s"]), 2),
                }
                break
        res[name] = hit if hit is not None else {"reached": False, "step": None, "pure_kd_s": None, "total_fusion_s": None}
    return res


def _plot_efficiency_curves(
    out_path: Path,
    tasks: Sequence[str],
    runs: dict[str, dict[str, Any]],
    teacher_val_acc: dict[str, float],
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_t = len(tasks)
        fig, axes = plt.subplots(2, n_t, figsize=(4.5 * n_t, 7.2), squeeze=False)
        colors = {"Plain-KD": "#7f7f7f", "OT-KD": "#1f77b4", "OT-Random-KD": "#ff7f0e", "OT-EC-KD": "#d62728"}
        for ci, t in enumerate(tasks):
            ax_a, ax_l = axes[0, ci], axes[1, ci]
            for mname, rdata in runs.items():
                pts = [r for r in rdata["curve"] if "val" in r]
                xs = [r["step"] for r in pts]
                accs = [r["val"][t]["acc"] * 100.0 for r in pts]
                loss = [r["val"][t]["kd_loss"] for r in pts]
                col = colors.get(mname, "#2ca02c")
                ax_a.plot(xs, accs, marker="o", markersize=3, linewidth=1.8, color=col, label=mname)
                ax_l.plot(xs, loss, marker="o", markersize=3, linewidth=1.8, color=col, label=mname)
            t_acc = teacher_val_acc[t] * 100.0
            ax_a.axhline(t_acc, linestyle=":", color="black", linewidth=1.0, label="Teacher")
            ax_a.axhline(t_acc - 2.0, linestyle="--", color="gray", linewidth=0.9, label="Teacher - 2pt")
            ax_a.set_title(f"{t.upper()} Val Accuracy (%)")
            ax_a.set_xlabel("KD Step"); ax_a.set_ylabel("Accuracy (%)"); ax_a.grid(True, alpha=0.3)
            ax_l.set_title(f"{t.upper()} Val KD Loss")
            ax_l.set_xlabel("KD Step"); ax_l.set_ylabel("Embed MSE"); ax_l.grid(True, alpha=0.3)
            if ci == 0:
                ax_a.legend(fontsize=8); ax_l.legend(fontsize=8)
        fig.suptitle("4-Task (K=2,560, No Task ID) Distillation Efficiency: Plain-KD vs OT-KD vs OT-Random-KD vs OT-EC-KD", fontsize=11)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        print(f"[plot] warning: {exc}", flush=True)


def _evaluate_official_test_multi(student_vision, bundle, tasks: Sequence[str], test_datasets: dict[str, Any], device: torch.device, teachers: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for task in tasks:
        s_clf = UnifiedCLIPClassifier(student_vision, bundle.visual_projection_weight, bundle.heads[task], bundle.logit_scale).to(device).eval()
        out[task] = evaluate_teacher_fidelity(s_clf, teachers[task], test_datasets[task], batch_size=64, num_workers=4, device=device)
    return out


def _select_extra_pareto_extremes(ec_archive: list[dict[str, Any]], primary_id: str, tasks: Sequence[str], max_extra: int = 2) -> list[tuple[str, dict[str, Any]]]:
    objs = [ind["val_loss_10"] for ind in ec_archive]
    f0 = non_dominated_sort_min_nd(objs)[0]
    front = [ec_archive[i] for i in f0 if ec_archive[i]["id"] != primary_id]
    if not front:
        return []
    # Pick extremes most distinct in normalized trade-off direction from primary
    picks = []
    # 1) Best on Fine-grained + Texture (Cars + DTD mean)
    ft_best = min(front, key=lambda x: x["val_loss_10"][0] + x["val_loss_10"][2])
    picks.append(("pareto_fine_tex", ft_best))
    # 2) Best on Satellite + Digits (EuroSAT + MNIST mean)
    ds_best = min(front, key=lambda x: x["val_loss_10"][3] + x["val_loss_10"][1])
    if ds_best["id"] != ft_best["id"]:
        picks.append(("pareto_dig_sat", ds_best))
    return picks[:max_extra]


def _archive_entry_json(ind: dict[str, Any], tasks: Sequence[str], ref_scale: Sequence[float]) -> dict[str, Any]:
    return {
        "id": ind["id"],
        "origin": ind["origin"],
        "real_evaluated": ind["real_evaluated"],
        "surr_pred": [round(x, 6) for x in ind["surr_pred"]] if ind.get("surr_pred") is not None else None,
        "val_0": ind["val_0"],
        "val_10": ind["val_10"],
        "J_10": round(normalized_j(ind["val_loss_10"], ref_scale), 6),
        "q10_pure_s": ind["q10_pure_s"],
    }


# ---------------------------------------------------------------------------
# Main Full 4-Task Pipeline
# ---------------------------------------------------------------------------
def run_full_4task_ablation(args) -> dict[str, Any]:
    t_all = time.time()
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = TASKS_4

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    bundle = load_frozen_base_bundle(cfg, tasks, device=device)
    dict_path = cfg.checkpoints_path / "shared_dictionary_cars_mnist_dtd_eurosat.pt"
    if not dict_path.exists():
        raise FileNotFoundError(f"4-task dictionary not found at {dict_path}. Run prepare_4tasks.py first.")
    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_path, map_location=device).eval()
    if tuple(dictionary.registered_tasks) != tasks:
        raise RuntimeError(f"Dictionary tasks {dictionary.registered_tasks} != {list(tasks)}")

    # --- Stage 1: Single-pass 12-layer capture + 12 F5 Spherical Spaces ---
    cap_pack = capture_all12_multitask(cfg, dictionary, bundle, tasks, device, seed=args.seed)
    layer_packs, s1_summary = train_or_load_all12_f5_multitask(
        cap_pack, dictionary, out_dir, device, epochs=args.f5_epochs, seed=args.seed, resume=args.resume,
    )
    probe_pack = cap_pack["probe_pack"]
    del cap_pack["per_layer_parts"]
    # Encoder overhead counted fairly in total fusion time for OT/Random/EC methods!
    encoder_overhead_s = float(s1_summary["capture_elapsed_s"]) + float(s1_summary["encoder_train_sum_elapsed_s"])

    # Load teacher caches (train_ds only!) & teacher visions (for Plain-KD init & final test_ds)
    caches = {t: build_or_load_teacher_cache(cfg, t, bundle, device) for t in tasks}
    teacher_val_acc = {t: float(caches[t]["val_teacher_acc"]) for t in tasks}
    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()

    trainer = MultiTaskDeterministicKDTrainer(
        tasks, caches, bundle.visual_projection_weight, bundle.heads, bundle.logit_scale, device,
        total_steps=args.total_steps, batch_per_task=args.batch_per_task,
        lr_peak=args.lr_peak, lr_start=0.25 * args.lr_peak, lr_min=args.lr_peak / 6.0,
        warmup_steps=args.q_steps, seed=args.seed,
    )

    # --- Stage 2: 4 Shared OT Seeds ---
    surrogate = MultiTaskPostLNSurrogate(layer_packs, probe_pack, device)
    knn_tables = build_sphere_knn_table(layer_packs, k_nn=24)
    seed_specs = [
        ("S0_Sphere_Bal", "sphere", (0.25, 0.25, 0.25, 0.25)),
        ("S1_Hybrid_Bal", "param_ref", (0.25, 0.25, 0.25, 0.25)),
        ("S2_FineTex_Prio", "sphere", (0.38, 0.12, 0.38, 0.12)),
        ("S3_DigSat_Prio", "sphere", (0.15, 0.25, 0.20, 0.40)),
    ]
    t_seeds0 = time.time()
    seeds = [
        _build_seed_multi(sid, layer_packs, probe_pack, surrogate, pm, av, args.k_slots, device)
        for sid, pm, av in seed_specs
    ]
    seeds_build_s = float(time.time() - t_seeds0)

    # --- Budget Lock: 20-step rate calibration asserting ALL 4 tasks decrease val KD loss ---
    cal_student = build_student_vision_from_params(base_vision, seeds[0]["layer_params"], device)
    cal_opt = trainer.make_optimizer(cal_student)
    v_cal_0 = trainer.evaluate_val_cache(cal_student)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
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
        "tasks": list(tasks),
        "k_slots": args.k_slots,
        "batch_per_task": args.batch_per_task,
        "total_batch_size": args.batch_per_task * len(tasks),
        "lr_peak": args.lr_peak,
        "cal_20step_s": round(cal_dt, 2),
        "ms_per_step": round(cal_dt / 20.0 * 1000.0, 1),
        "peak_vram_mib": round(cal_vram, 1),
        "val_step0": v_cal_0,
        "val_step20": v_cal_20,
    }
    atomic_write_json(out_dir / "budget_lock.json", budget_lock)
    print(f"[budget-4t] {budget_lock['ms_per_step']} ms/step VRAM={budget_lock['peak_vram_mib']} MiB", flush=True)
    for t in tasks:
        l0, l20 = v_cal_0[t]["kd_loss"], v_cal_20[t]["kd_loss"]
        print(f"  {t:8s}: val_loss {l0:.4f} -> {l20:.4f} | acc {v_cal_0[t]['acc']:.4f} -> {v_cal_20[t]['acc']:.4f}", flush=True)
        if l20 >= l0:
            raise RuntimeError(f"20-step calibration failed to reduce KD loss on '{t}': {l0} -> {l20}")

    # K=3,072 0-step homologous fast-init reference (read-only)
    k3072_params = []
    for lp in layer_packs:
        pre = homologous_pre_reduction_multi(lp, mode="param_ref", target_m=3072, device=device)
        assign_3072 = np.zeros(lp["membership"].shape[1], dtype=np.int64)
        for j, g in enumerate(pre):
            for u in g:
                assign_3072[u] = j
        k3072_params.append(fast_init_layer_slots_multi(lp, probe_pack["layers"][lp["layer_idx"]], probe_pack["env"], assign_3072, 3072, device))
    s3072 = build_student_vision_from_params(base_vision, k3072_params, device)
    k3072_val = trainer.evaluate_val_cache(s3072)
    del s3072
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("[ref:K3072_hom_fast] " + " | ".join(f"{t}={k3072_val[t]['acc']:.4f}" for t in tasks), flush=True)

    # --- Evaluate 4 Shared OT Seeds with q=10 real KD steps (40 steps) ---
    t_seed_q10 = time.time()
    for s_ind in seeds:
        _evaluate_candidate_q10_multi(s_ind, base_vision, trainer, args.q_steps, device)
    seeds_q10_wall_s = float(time.time() - t_seed_q10)
    ref_scale = [float(np.mean([s["val_0"][t]["kd_loss"] for s in seeds])) for t in tasks]
    for s_ind in seeds:
        l10_s = " ".join(f"{x:.4f}" for x in s_ind["val_loss_10"])
        print(f"[seed:q10] {s_ind['id']:16s} J10={normalized_j(s_ind['val_loss_10'], ref_scale):.5f} L10=({l10_s})", flush=True)

    # Method 2 representative: OT-KD (best of 4 shared seeds)
    ot_rep = min(seeds, key=lambda s: normalized_j(s["val_loss_10"], ref_scale))
    ot_overhead_s = encoder_overhead_s + seeds_build_s + seeds_q10_wall_s

    # --- Method 3: OT-Random-KD (same 4 seeds + 8 random feasible mutations, NO sphere-KNN, NO surrogate) ---
    t_rand0 = time.time()
    rng_rand = np.random.default_rng(args.seed + 7777)
    rand_archive = list(seeds)
    rand_pop = nsga2_select_min_nd(list(rand_archive), args.pop_size)
    rand_children = []
    n_extra_evals = args.n_gens * args.real_per_gen  # 8 real q=10 evaluations
    for ri in range(n_extra_evals):
        if len(rand_pop) >= 2 and rng_rand.random() < 0.5:
            p_ix = rng_rand.choice(len(rand_pop), 2, replace=False)
            ch = _crossover_blocks_multi(rand_pop[int(p_ix[0])], rand_pop[int(p_ix[1])], rng_rand)
            ch = _mutate_individual_multi(ch, layer_packs, probe_pack, None, None, rng_rand, args.k_slots, device, mode="random", n_blocks=1, n_edits_per_block=32)
            ch["origin"] = "rand_xover_mut"
        else:
            p_i = int(rng_rand.integers(0, len(rand_pop)))
            ch = _mutate_individual_multi(rand_pop[p_i], layer_packs, probe_pack, None, None, rng_rand, args.k_slots, device, mode="random", n_edits_per_block=32)
            ch["origin"] = "rand_mut"
        ch["id"] = f"R{ri+1:02d}"
        _evaluate_candidate_q10_multi(ch, base_vision, trainer, args.q_steps, device)
        rand_archive.append(ch)
        rand_children.append(ch)
        rand_pop = nsga2_select_min_nd(rand_pop + [ch], args.pop_size)
        l10_s = " ".join(f"{x:.4f}" for x in ch["val_loss_10"])
        print(f"[RAND {ri+1}/{n_extra_evals}] {ch['id']} J10={normalized_j(ch['val_loss_10'], ref_scale):.5f} L10=({l10_s})", flush=True)
    rand_overhead_s = ot_overhead_s + float(time.time() - t_rand0)
    rand_rep = min(rand_archive, key=lambda x: normalized_j(x["val_loss_10"], ref_scale))
    rand_best_child = min(rand_children, key=lambda x: normalized_j(x["val_loss_10"], ref_scale))

    # --- Method 4: OT-EC-KD (same 4 seeds + 4 gens x [16 surrogate -> 2 real q=10]) ---
    t_ec0 = time.time()
    rng_ec = np.random.default_rng(args.seed + 4242)
    ec_archive = list(seeds)
    ec_pop = nsga2_select_min_nd(list(ec_archive), args.pop_size)
    surrogate.fit(ec_archive)
    ec_history = []
    for gen in range(1, args.n_gens + 1):
        cands = []
        for ci in range(args.cand_per_gen):
            if len(ec_pop) >= 2 and rng_ec.random() < 0.5:
                p_ix = rng_ec.choice(len(ec_pop), 2, replace=False)
                ch = _crossover_blocks_multi(ec_pop[int(p_ix[0])], ec_pop[int(p_ix[1])], rng_ec)
                ch = _mutate_individual_multi(ch, layer_packs, probe_pack, knn_tables, surrogate, rng_ec, args.k_slots, device, mode="sphere_knn", n_blocks=1, n_edits_per_block=32)
                ch["origin"] = f"gen{gen}_xover_mut"
            else:
                p_i = int(rng_ec.integers(0, len(ec_pop)))
                ch = _mutate_individual_multi(ec_pop[p_i], layer_packs, probe_pack, knn_tables, surrogate, rng_ec, args.k_slots, device, mode="sphere_knn", n_edits_per_block=32)
                ch["origin"] = f"gen{gen}_mut"
            ch["id"] = f"G{gen}_C{ci:02d}"
            ch["surr_pred"] = surrogate.predict(ch["surr_feat"])
            cands.append(ch)

        pred_objs = [c["surr_pred"] for c in cands]
        p_fronts = non_dominated_sort_min_nd(pred_objs)
        chosen: list[dict[str, Any]] = []
        for f in p_fronts:
            if len(chosen) + len(f) <= args.real_per_gen:
                chosen.extend(cands[i] for i in f)
            else:
                cd = crowding_distances_min_nd(pred_objs, f)
                for i in sorted(f, key=lambda idx: cd[idx], reverse=True)[: args.real_per_gen - len(chosen)]:
                    chosen.append(cands[i])
                break

        gen_recs = []
        for ch in chosen:
            assert not ch["real_evaluated"]
            _evaluate_candidate_q10_multi(ch, base_vision, trainer, args.q_steps, device)
            assert ch["real_evaluated"]
            ec_archive.append(ch)
            gen_recs.append(_archive_entry_json(ch, tasks, ref_scale))
            l10_s = " ".join(f"{x:.4f}" for x in ch["val_loss_10"])
            p_s = " ".join(f"{x:.4f}" for x in ch["surr_pred"])
            print(f"[EC gen {gen}/{args.n_gens}] {ch['id']} J10={normalized_j(ch['val_loss_10'], ref_scale):.5f} pred=({p_s}) REAL=({l10_s})", flush=True)

        ec_pop = nsga2_select_min_nd(ec_pop + chosen, args.pop_size)
        surrogate.fit(ec_archive)
        f0_idx = non_dominated_sort_min_nd([x["val_loss_10"] for x in ec_archive])[0]
        ec_history.append({
            "generation": gen,
            "screened": args.cand_per_gen,
            "real_evaluated": gen_recs,
            "pareto_front_ids": [ec_archive[i]["id"] for i in f0_idx],
        })
    assert all(x["real_evaluated"] for x in ec_archive), "Surrogate leakage into real EC archive!"
    ec_overhead_s = ot_overhead_s + float(time.time() - t_ec0)
    ec_rep = min(ec_archive, key=lambda x: normalized_j(x["val_loss_10"], ref_scale))
    ec_f0_ids = [ec_archive[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_10"] for x in ec_archive])[0]]

    # --- Full 1,000-step Continuation & Efficiency Curves for ALL 4 Matched Methods ---
    models_dir = out_dir / "final_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Load teacher visions for Plain-KD init (weight average)
    teacher_visions = {
        t: load_trained_vision_checkpoint(cfg.resolve_expert_ckpt(t), base_vision_template=base_vision, cache_dir=cfg.registry.cache_dir, device=device).to(device).float().eval().requires_grad_(False)
        for t in tasks
    }
    plain_init_t0 = time.time()
    plain_params_0 = _build_plain_kd_init(teacher_visions, tasks, args.k_slots)
    plain_overhead_s = float(time.time() - plain_init_t0)

    def _run_full_from_0(label: str, init_params: list[dict[str, torch.Tensor]], overhead_s: float, search_steps: int) -> dict[str, Any]:
        student = build_student_vision_from_params(base_vision, init_params, device)
        v0 = trainer.evaluate_val_cache(student)
        opt = trainer.make_optimizer(student)
        curve = [{"step": 0, "lr": 0.0, "train_loss": None, "pure_kd_s": 0.0, "val": v0}]
        recs, pure_s = trainer.run_steps_with_efficiency(
            student, opt, 0, args.total_steps,
            eval_steps=[s for s in EFF_STEPS if s > 0],
            tag=label, log_every=200, prior_pure_kd_s=0.0,
        )
        curve.extend(recs)
        rw_fin = extract_student_rw_cpu(student)
        eff = _compute_efficiency_targets(curve, teacher_val_acc, tasks, overhead_s)
        atomic_torch_save(models_dir / f"{label}_step{args.total_steps}.pt", {"rw_params": rw_fin, "curve": curve})
        del student, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "method": label,
            "individual_id": "weight_avg_top2560",
            "search_grad_steps": int(search_steps),
            "continuation_grad_steps": int(args.total_steps),
            "total_grad_steps": int(search_steps + args.total_steps),
            "overhead_s": round(overhead_s, 2),
            "pure_kd_s": round(pure_s, 2),
            "total_fusion_s": round(overhead_s + pure_s, 2),
            "efficiency_targets": eff,
            "final_val": curve[-1]["val"],
            "curve": curve,
            "rw_fin": rw_fin,
        }

    def _continue_from_q10(label: str, ind: dict[str, Any], overhead_s: float, search_steps: int, cache_done: dict[str, dict[str, Any]]) -> dict[str, Any]:
        # Avoid duplicate identical 990-step GPU runs if two methods picked the EXACT same individual!
        if ind["id"] in cache_done:
            base_res = cache_done[ind["id"]]
            eff = _compute_efficiency_targets(base_res["curve"], teacher_val_acc, tasks, overhead_s)
            print(f"[final-KD] {label} selected SAME individual {ind['id']} (reusing exact bit-identical continuation!)", flush=True)
            return {
                "method": label,
                "individual_id": ind["id"],
                "origin": ind["origin"],
                "reused_continuation_of": base_res["method"],
                "search_grad_steps": int(search_steps),
                "continuation_grad_steps": int(args.total_steps - args.q_steps),
                "total_grad_steps": int(search_steps + args.total_steps - args.q_steps),
                "overhead_s": round(overhead_s, 2),
                "pure_kd_s": base_res["pure_kd_s"],
                "total_fusion_s": round(overhead_s + base_res["pure_kd_s"], 2),
                "efficiency_targets": eff,
                "final_val": base_res["final_val"],
                "curve": base_res["curve"],
                "rw_fin": base_res["rw_fin"],
            }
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
            tag=f"{label}:{ind['id']}", log_every=200, prior_pure_kd_s=float(ind["q10_pure_s"]),
        )
        curve.extend(recs)
        rw_fin = extract_student_rw_cpu(student)
        eff = _compute_efficiency_targets(curve, teacher_val_acc, tasks, overhead_s)
        atomic_torch_save(models_dir / f"{label}_{ind['id']}_step{args.total_steps}.pt", {"rw_params": rw_fin, "curve": curve})
        res = {
            "method": label,
            "individual_id": ind["id"],
            "origin": ind["origin"],
            "reused_continuation_of": None,
            "search_grad_steps": int(search_steps),
            "continuation_grad_steps": int(args.total_steps - args.q_steps),
            "total_grad_steps": int(search_steps + args.total_steps - args.q_steps),
            "overhead_s": round(overhead_s, 2),
            "pure_kd_s": round(pure_s, 2),
            "total_fusion_s": round(overhead_s + pure_s, 2),
            "efficiency_targets": eff,
            "final_val": curve[-1]["val"],
            "curve": curve,
            "rw_fin": rw_fin,
        }
        cache_done[ind["id"]] = res
        del student, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    print(f"[ablation] continuing representatives: OT-KD={ot_rep['id']}, OT-Random-KD={rand_rep['id']} (best child={rand_best_child['id']}), OT-EC-KD={ec_rep['id']} (4D front={ec_f0_ids})", flush=True)
    cont_cache: dict[str, dict[str, Any]] = {}
    method_runs: dict[str, dict[str, Any]] = {}
    method_runs["Plain-KD"] = _run_full_from_0("Plain-KD", plain_params_0, plain_overhead_s, 0)
    method_runs["OT-KD"] = _continue_from_q10("OT-KD", ot_rep, ot_overhead_s, len(seeds) * args.q_steps, cont_cache)
    method_runs["OT-Random-KD"] = _continue_from_q10("OT-Random-KD", rand_rep, rand_overhead_s, (len(seeds) + n_extra_evals) * args.q_steps, cont_cache)
    method_runs["OT-EC-KD"] = _continue_from_q10("OT-EC-KD", ec_rep, ec_overhead_s, (len(seeds) + n_extra_evals) * args.q_steps, cont_cache)

    # Extra non-dominated 4D Pareto extremes (accounted separately from primary 1,110-step comparison!)
    extra_pareto_runs: dict[str, dict[str, Any]] = {}
    for pname, pind in _select_extra_pareto_extremes(ec_archive, ec_rep["id"], tasks, max_extra=2):
        extra_pareto_runs[pname] = _continue_from_q10(f"EC_{pname}", pind, ec_overhead_s, (len(seeds) + n_extra_evals) * args.q_steps, cont_cache)
    if rand_rep["id"] == ot_rep["id"]:
        extra_pareto_runs["random_best_mutated_child"] = _continue_from_q10(
            "RAND_best_child", rand_best_child, rand_overhead_s, (len(seeds) + n_extra_evals) * args.q_steps, cont_cache
        )

    plot_path = out_dir / "stage3_4task_ablation_efficiency_curves.png"
    _plot_efficiency_curves(plot_path, tasks, method_runs, teacher_val_acc)

    # --- Step 7: Final UNTOUCHED Official 4-Task test_ds Evaluation ---
    print("[test-4t] evaluating all models on UNTOUCHED official test_ds (Cars/MNIST/DTD/EuroSAT)...", flush=True)
    teachers = {
        t: UnifiedCLIPClassifier(teacher_visions[t], bundle.visual_projection_weight, bundle.heads[t], bundle.logit_scale).to(device).eval()
        for t in tasks
    }
    test_datasets = {t: load_hf_task_splits(t, cfg, bundle.image_processor)[1] for t in tasks}
    official_test: dict[str, Any] = {}
    for t in tasks:
        official_test[f"teacher_{t}"] = evaluate_classifier_accuracy(teachers[t], test_datasets[t], batch_size=64, num_workers=4, device=device)

    official_test["base_clip_3072"] = _evaluate_official_test_multi(base_vision, bundle, tasks, test_datasets, device, teachers)

    avg_vis = copy.deepcopy(base_vision).to(device).float().eval()
    with torch.no_grad():
        sds = [teacher_visions[t].state_dict() for t in tasks]
        sd_a = avg_vis.state_dict()
        for k in sd_a:
            if "mlp." in k and sd_a[k].is_floating_point():
                sd_a[k].copy_(sum(sd[k] for sd in sds) / len(sds))
    official_test["weight_avg_3072"] = _evaluate_official_test_multi(avg_vis, bundle, tasks, test_datasets, device, teachers)
    del avg_vis, teacher_visions
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for tag, params_list in [
        ("k3072_hom_fast_0step", k3072_params),
        ("plain_kd_k2560_0step", plain_params_0),
        ("ot_seed_s1_k2560_0step", seeds[1]["layer_params"]),
    ]:
        mv = build_student_vision_from_params(base_vision, params_list, device).eval()
        official_test[tag] = _evaluate_official_test_multi(mv, bundle, tasks, test_datasets, device, teachers)
        del mv
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for mname, rdata in method_runs.items():
        mv = build_student_vision_from_params(base_vision, rdata["rw_fin"], device).eval()
        official_test[f"final_{mname}_k2560"] = _evaluate_official_test_multi(mv, bundle, tasks, test_datasets, device, teachers)
        del mv
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for pname, rdata in extra_pareto_runs.items():
        mv = build_student_vision_from_params(base_vision, rdata["rw_fin"], device).eval()
        official_test[f"extra_{pname}_k2560"] = _evaluate_official_test_multi(mv, bundle, tasks, test_datasets, device, teachers)
        del mv
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _strip_rw(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "rw_fin"}

    report = {
        "experiment": "stage3_4task_k2560_seed4042",
        "tasks": list(tasks),
        "k_slots": args.k_slots,
        "batch_per_task": args.batch_per_task,
        "total_batch_size": args.batch_per_task * len(tasks),
        "no_task_id_routing": True,
        "shared_output_bias_only": True,
        "surrogate_excluded_from_archive": True,
        "total_elapsed_s": round(time.time() - t_all, 2),
        "stage1_time_breakdown_s": {
            "capture_s": s1_summary["capture_elapsed_s"],
            "encoder_train_sum_s": s1_summary["encoder_train_sum_elapsed_s"],
            "raw_including_cpu_diag_sum_s": s1_summary["raw_including_cpu_diag_sum_s"],
            "vectorized_projected_12layer_s": s1_summary["vectorized_projected_12layer_s"],
            "seeds_build_s": round(seeds_build_s, 2),
            "seeds_q10_wall_s": round(seeds_q10_wall_s, 2),
            "ot_total_overhead_s": round(ot_overhead_s, 2),
            "random_total_overhead_s": round(rand_overhead_s, 2),
            "ec_total_overhead_s": round(ec_overhead_s, 2),
            "vectorized_projected_ot_overhead_s": round(float(s1_summary["capture_elapsed_s"]) + float(s1_summary["vectorized_projected_12layer_s"]) + seeds_build_s + seeds_q10_wall_s, 2),
            "vectorized_projected_ec_overhead_s": round(float(s1_summary["capture_elapsed_s"]) + float(s1_summary["vectorized_projected_12layer_s"]) + seeds_build_s + seeds_q10_wall_s + (ec_overhead_s - ot_overhead_s), 2),
            "plain_kd_overhead_s": round(plain_overhead_s, 2),
        },
        "budget_lock": budget_lock,
        "teacher_val_acc": teacher_val_acc,
        "ref_loss0_scale": [round(x, 6) for x in ref_scale],
        "k3072_hom_fast_val": k3072_val,
        "shared_ot_seeds_q10": [_archive_entry_json(s, tasks, ref_scale) for s in seeds],
        "random_archive_q10": [_archive_entry_json(x, tasks, ref_scale) for x in rand_archive],
        "ec_archive_q10": [_archive_entry_json(x, tasks, ref_scale) for x in ec_archive],
        "ec_real_4d_pareto_front_ids": ec_f0_ids,
        "ec_history": ec_history,
        "methods": {k: _strip_rw(v) for k, v in method_runs.items()},
        "extra_pareto_extremes": {k: _strip_rw(v) for k, v in extra_pareto_runs.items()},
        "efficiency_plot": str(plot_path),
        "official_test_ds": official_test,
    }
    atomic_write_json(out_dir / "stage3_4task_ablation_report.json", report)
    print("\n=== OFFICIAL UNTOUCHED 4-TASK test_ds RESULTS (NO TASK ID, SHARED BIAS) ===", flush=True)
    for name, res in official_test.items():
        if "accuracy" in res:
            print(f"  {name:30s}: acc={res['accuracy']:.5f}", flush=True)
        else:
            s = " | ".join(f"{t}={res[t]['student_accuracy']:.4f} (KL={res[t]['kl_teacher_to_student']:.3f})" for t in tasks)
            print(f"  {name:30s}: {s}", flush=True)
    print(f"[DONE:4task_all] total elapsed={time.time()-t_all:.1f}s -> {out_dir / 'stage3_4task_ablation_report.json'}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Comprehensive 4-Task Selftest (CUDA & CPU)
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(7)

    # 1. 4-expert disjoint-mask pre-reduction + semi-relaxed OT + fast LS init
    n_e, n_syn, d_m = 4, 60, 32
    r_syn = F.normalize(torch.randn(n_syn, d_m), dim=-1) * 0.5
    b_syn = torch.randn(n_syn) * 0.1
    w_syn = F.normalize(torch.randn(n_syn, d_m), dim=-1) * 0.3
    z_syn = F.normalize(torch.randn(n_syn, 64), dim=-1)
    # 12 4-way shared, 12 x 4 per-expert private (plant exact twins across E0/E2 and E1/E3)
    mem = np.zeros((n_e, n_syn), dtype=bool)
    mem[:, :12] = True
    for e in range(n_e):
        mem[e, 12 + 12 * e : 12 + 12 * (e + 1)] = True
    for k in range(6):
        a, b = 12 + k, 12 + 24 + k
        r_syn[b], b_syn[b], w_syn[b], z_syn[b] = r_syn[a].clone(), b_syn[a].clone(), w_syn[a].clone(), z_syn[a].clone()
    masses = np.stack([rng.random(n_syn) * mem[e] + 1e-4 * mem[e] for e in range(n_e)])
    masses = masses / masses.sum(axis=1, keepdims=True)
    lp = {
        "layer_idx": 0, "label": "B01", "tasks": TASKS_4, "n_experts": n_e,
        "r": r_syn, "b": b_syn, "w": w_syn, "c_matrix": torch.randn(n_e, d_m) * 0.05,
        "membership": mem, "z": z_syn, "has_coord": np.ones(n_syn, dtype=bool), "masses": masses,
    }
    pre = homologous_pre_reduction_multi(lp, mode="sphere", target_m=42, device=dev)
    assert len(pre) == 42
    ot = semi_relaxed_ot_partition_multi(lp, pre, alpha_vec=(0.25, 0.25, 0.25, 0.25), k_slots=30, device=dev)
    chk = check_partition_invariants(ot["assign"], n_syn, 30, ot["mu"], ot["mu"])
    assert chk["min_group_size"] >= 1
    probe_l = {"h": torch.randn(8, 10, d_m), "full": torch.randn(8, 10, d_m), "ln_weight": torch.ones(d_m), "ln_bias": torch.zeros(d_m), "ln_eps": 1e-5}
    p_env = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    fp = fast_init_layer_slots_multi(lp, probe_l, p_env, ot["assign"], 30, dev)
    assert fp["r"].shape == (30, d_m) and torch.isfinite(fp["w"]).all()
    assert torch.allclose(fp["b2"], lp["c_matrix"].mean(dim=0), atol=1e-6)

    # 1b. Exact equivalence of vectorized rank-1 LN screening/masses & GPU twin 1-NN diagnostic
    gh_eq = torch.randn(12, 197, 768, device=dev)
    gf_eq = torch.randn(12, 197, 768, device=dev)
    env_eq = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    r_eq = (F.normalize(torch.randn(96, 768, device=dev), dim=-1) * 0.4)
    b_eq = torch.randn(96, device=dev) * 0.1
    w_eq = (F.normalize(torch.randn(96, 768, device=dev), dim=-1) * 0.3)
    mem_eq = rng.random((4, 96)) > 0.35
    mem_eq[:, :12] = True
    lw_eq = 1.0 + 0.1 * torch.randn(768, device=dev)
    lb_eq = 0.05 * torch.randn(768, device=dev)
    act_ref = _screen_gpu(gh_eq, gf_eq, env_eq, r_eq, b_eq, w_eq, mem_eq, lw_eq, lb_eq, 1e-5, 0.15, img_chunk=6, atom_chunk=32)
    m_ref = _compute_masses_multi(gh_eq, gf_eq, env_eq, r_eq, b_eq, w_eq, mem_eq, lw_eq, lb_eq, 1e-5, 4, img_chunk=6, atom_chunk=32)
    act_fast, m_fast = _screen_and_masses_fast_gpu(gh_eq, gf_eq, env_eq, r_eq, b_eq, w_eq, mem_eq, lw_eq, lb_eq, 1e-5, 0.15, compute_masses=True, n_experts=4, img_chunk=6, atom_chunk=48)
    assert np.array_equal(act_fast, act_ref), f"Screening mismatch: {(act_fast != act_ref).sum()} entries"
    max_mass_diff = float(np.max(np.abs(m_fast - m_ref)))
    assert max_mass_diff < 1e-6, f"Mass mismatch: {max_mass_diff}"
    twin_chk = _cross_expert_disjoint_twin_recovery(z_syn, np.ones(n_syn, dtype=bool), r_syn, w_syn, mem, device=dev)
    assert twin_chk["n_with_true_disjoint_twin"] >= 12 and twin_chk["rate"] == 1.0, f"Twin recovery mismatch: {twin_chk}"

    # 2. 4-task bit-exact 0->10 + restore + 10->20 continuation
    class _TinyOut:
        def __init__(self, x):
            self.pooler_output = x

    class _TinyV(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)
        def forward(self, pixel_values):
            return _TinyOut(F.gelu(self.fc(pixel_values)))

    tiny_c = {
        t: {
            "train_pixels": torch.randn(24, 16),
            "train_teacher_embeds": F.normalize(torch.randn(24, 8), dim=-1),
            "val_pixels": torch.randn(12, 16),
            "val_teacher_embeds": F.normalize(torch.randn(12, 8), dim=-1),
            "val_labels": torch.randint(0, 4, (12,)),
        }
        for t in TASKS_4
    }
    tr = MultiTaskDeterministicKDTrainer(TASKS_4, tiny_c, torch.randn(8, 16), {t: torch.randn(4, 8) for t in TASKS_4}, 10.0, dev, total_steps=20, batch_per_task=4, warmup_steps=5, seed=99)
    m_full = _TinyV().to(dev)
    m_split = copy.deepcopy(m_full).to(dev)
    o_full = tr.make_optimizer(m_full)
    tr.run_steps_with_efficiency(m_full, o_full, 0, 20)
    o_a = tr.make_optimizer(m_split)
    tr.run_steps_with_efficiency(m_split, o_a, 0, 10)
    sw = {k: v.detach().cpu().clone() for k, v in m_split.state_dict().items()}
    so = _opt_state_to_cpu(o_a)
    m_cont = _TinyV().to(dev)
    m_cont.load_state_dict({k: v.to(dev) for k, v in sw.items()})
    o_b = tr.make_optimizer(m_cont)
    _opt_state_to_device(o_b, so, dev)
    tr.run_steps_with_efficiency(m_cont, o_b, 10, 20)
    diff = max(float((a - b).abs().max().item()) for a, b in zip(m_full.parameters(), m_cont.parameters()))
    assert diff == 0.0, f"4-task continuation mismatch: {diff}"

    # 3. 4D NSGA-II + 4D Surrogate monotonic check
    objs = [(0.1, 0.5, 0.8, 0.9), (0.3, 0.2, 0.4, 0.5), (0.9, 0.8, 0.1, 0.2), (0.5, 0.6, 0.9, 0.95)]
    fr = non_dominated_sort_min_nd(objs)
    assert fr[0] == [0, 1, 2] and fr[1] == [3]
    surr = object.__new__(MultiTaskPostLNSurrogate)
    surr.n_e = 4
    surr.W = None
    surr.b = None
    surr.xm = None
    surr.xs = None
    surr.prior_scales = np.ones(4)
    bf = np.full((4, 48), 0.1, dtype=np.float64)
    for ri in range(4):
        bf[ri, 4 + ri] += 0.02 * (ri + 1)
    surr.fit([{"surr_feat": bf[ri], "val_loss_10": (0.4 + 0.02 * ri, 0.2 + 0.01 * ri, 0.5 - 0.01 * ri, 0.3 + 0.01 * (4 - ri))} for ri in range(4)])
    fl, fh = bf[0].copy(), bf[0].copy()
    fl[0], fh[0] = 0.08, 0.15
    pl, ph = surr.predict(fl), surr.predict(fh)
    assert pl[0] < ph[0], f"4D surrogate failed monotonic check: {pl} vs {ph}"

    # 4. Verify local DTD & EuroSAT datasets load with expected counts if present on server
    ds_check = {}
    wd = _default_work_dir()
    cfg = native_mlp_default_config(work_dir=wd)
    from ..common.model_io import build_openai_clip_image_processor, LOCAL_DATASETS_ROOT
    if (LOCAL_DATASETS_ROOT / "dtd" / "train").exists() and (LOCAL_DATASETS_ROOT / "EuroSAT_splits" / "train").exists():
        ip = build_openai_clip_image_processor()
        for t in ("dtd", "eurosat"):
            tr_d, te_d, cnames = load_hf_task_splits(t, cfg, ip)
            ds_check[t] = {"train": len(tr_d), "test": len(te_d), "classes": len(cnames)}
        assert ds_check["dtd"] == {"train": 3760, "test": 1880, "classes": 47}, ds_check["dtd"]
        assert ds_check["eurosat"] == {"train": 16200, "test": 5400, "classes": 10}, ds_check["eurosat"]

    print(json.dumps({
        "status": "PASS",
        "device": str(dev),
        "pre_reduction_42": len(pre),
        "ot_30_invariants": chk,
        "fast_screen_mass_max_diff": max_mass_diff,
        "twin_1nn_gpu_check": twin_chk,
        "continuation_4task_max_diff": diff,
        "nsga2_4d_fronts": fr,
        "surrogate_4d_monotonic_cars": [round(pl[0], 6), round(ph[0], 6)],
        "local_datasets_verified": ds_check,
        "no_task_id_routing": True,
        "shared_bias_exact": True,
        "surrogate_excluded_from_archive": True,
    }, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("all")
    r.add_argument("--output", required=True)
    r.add_argument("--work-dir", default=_default_work_dir())
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    r.add_argument("--seed", type=int, default=4042)
    r.add_argument("--resume", action="store_true", default=True)
    r.add_argument("--k-slots", type=int, default=2560)
    r.add_argument("--f5-epochs", type=int, default=40)
    r.add_argument("--q-steps", type=int, default=10)
    r.add_argument("--total-steps", type=int, default=1000)
    r.add_argument("--n-gens", type=int, default=4)
    r.add_argument("--cand-per-gen", type=int, default=16)
    r.add_argument("--real-per-gen", type=int, default=2)
    r.add_argument("--pop-size", type=int, default=8)
    r.add_argument("--batch-per-task", type=int, default=16)
    r.add_argument("--lr-peak", type=float, default=1.2e-5)

    args = p.parse_args()
    if args.command == "selftest":
        run_selftest()
    else:
        run_full_4task_ablation(args)


if __name__ == "__main__":
    main()
