"""12-Layer 8-Task Spherical Functional Space Builder & Coordinate Exporter (`stage3_spherical_space/spherical_space_builder.py`).

Builds per-layer FP32 activation captures, trains shared `DirectFunctionEncoder` models across all 12
ViT blocks, and exports Stage-4 compatible artifacts:
  - `<spherical_space_dir>/layer_B{01..12}_encoder.pt` : `{"state_dict": best_sd, "epoch": best_ep, "layer": label}`
  - `<spherical_space_dir>/layer_B{01..12}_sphere.pt`  : `{"z": float32[N_l, 64], "has_coord": bool[N_l], "masses": float64[8, N_l], "diag": dict}`
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from core.config import ProjectConfig, build_expert_specs
from core.datasets import ProcessorEvalDataset, load_resisc45_raw_samples, load_task_splits
from core.architecture import (
    FrozenBaseBundle,
    atomic_torch_save,
    atomic_write_json,
    configure_precision,
    get_vision_encoder_layers,
    load_frozen_base_bundle,
    quick_gelu_exact as quick_gelu,
)
from stage2_shared_dictionary import ProgressiveSharedDictionary
from . import functional_set_encoder as f5
from .functional_set_encoder import (
    DirectFunctionEncoder,
    NativeData,
    Observation,
    Partition,
    active_image_count,
    choose_rows,
    native_effect,
)


# --- 1. LayerNorm Probe Resolution & Single-Pass 12-Layer FP32 State Capture ---

def probe_ln_for_layer(vision_model: Any, layer_idx: int) -> Any:
    """Returns the downstream LayerNorm reading block `layer_idx`'s residual output."""
    layers = get_vision_encoder_layers(vision_model)
    if layer_idx < len(layers) - 1:
        return layers[layer_idx + 1].layer_norm1
    return vision_model.vision_model.post_layernorm


@torch.no_grad()
def capture_all12_for_pixels(
    expert_vision: Any,
    pixels: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Single forward pass per batch capturing `(layer_norm2_out, layer_out)` for all 12 ViT blocks in FP32."""
    layers = get_vision_encoder_layers(expert_vision)
    n_l = len(layers)
    hs: List[List[torch.Tensor]] = [[] for _ in range(n_l)]
    bs: List[List[torch.Tensor]] = [[] for _ in range(n_l)]
    buf: Dict[Tuple[str, int], torch.Tensor] = {}

    hooks = []
    for ell in range(n_l):
        hooks.append(
            layers[ell].layer_norm2.register_forward_hook(
                lambda _m, _i, out, e=ell: buf.__setitem__(("h", e), out.detach())
            )
        )
        hooks.append(
            layers[ell].register_forward_hook(
                lambda _m, _i, out, e=ell: buf.__setitem__(
                    ("b", e), (out[0] if isinstance(out, (tuple, list)) else out).detach()
                )
            )
        )
    try:
        for chunk in pixels.split(batch_size):
            buf.clear()
            with torch.autocast(device_type=device.type, enabled=False):
                expert_vision(pixel_values=chunk.to(device=device, dtype=torch.float32))
            for ell in range(n_l):
                h_t, b_t = buf[("h", ell)], buf[("b", ell)]
                if h_t.dtype != torch.float32 or b_t.dtype != torch.float32:
                    raise RuntimeError(f"Non-FP32 capture at B{ell + 1}")
                hs[ell].append(h_t.cpu())
                bs[ell].append(b_t.cpu())
    finally:
        for hk in hooks:
            hk.remove()
    return [torch.cat(x, dim=0) for x in hs], [torch.cat(x, dim=0) for x in bs]


class _EvictingLayerList(list):
    """Sequential 12-layer container freeing layer `idx - 1` from CPU RAM once layer `idx` starts."""

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, int) and idx > 0 and super().__getitem__(idx - 1) is not None:
            super().__setitem__(idx - 1, None)
            gc.collect()
        return super().__getitem__(idx)


def _sample_f5_capture_pixels_for_task(
    task: str,
    cfg: ProjectConfig,
    image_processor: Any,
    rng: np.random.Generator,
    *,
    train_images_per_task: int,
    val_images_per_task: int,
    split_source: str,
    stage1_seed: int,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[Tuple[str, str, int]], List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    """Draws disjoint `(train, val_ctx, val_qry)` images without ever touching `test_ds`.

    - `legacy_rng`: Deterministic draw from `train_ds` (`seed=4042`).
    - `stage1_split`: Draws `train` strictly from Stage-1 `train_indices` and `val_ctx`/`val_qry`
      strictly from Stage-1 held-out `val_indices` (or official RESISC45 `val`).
    """
    tr_ds, _te_unused, _ = load_task_splits(task, cfg, image_processor)
    need_tot = train_images_per_task + 2 * val_images_per_task

    if split_source == "legacy_rng":
        idx = rng.choice(len(tr_ds), need_tot, replace=False)
        p1, p2, p3 = np.split(idx, [train_images_per_task, train_images_per_task + val_images_per_task])
        px_tr = [tr_ds[int(i)][0] for i in p1]
        px_vc = [tr_ds[int(i)][0] for i in p2]
        px_vq = [tr_ds[int(i)][0] for i in p3]
        rec_tr = [(task, "train", int(i)) for i in p1]
        rec_vc = [(task, "train", int(i)) for i in p2]
        rec_vq = [(task, "train", int(i)) for i in p3]
        return px_tr, px_vc, px_vq, rec_tr, rec_vc, rec_vq

    if split_source != "stage1_split":
        raise ValueError(f"Unknown split_source='{split_source}'. Expected 'legacy_rng' or 'stage1_split'.")

    if task == "resisc45" and (Path(cfg.local_datasets_root) / "resisc45" / "NWPU-RESISC45").exists():
        p1 = rng.choice(len(tr_ds), train_images_per_task, replace=False)
        va_samples, _ = load_resisc45_raw_samples(Path(cfg.local_datasets_root), "val")
        va_ds = ProcessorEvalDataset(va_samples, image_processor, is_path_samples=True)
        v_pick = rng.choice(len(va_ds), 2 * val_images_per_task, replace=False)
        p2, p3 = v_pick[:val_images_per_task], v_pick[val_images_per_task:]
        return (
            [tr_ds[int(i)][0] for i in p1],
            [va_ds[int(i)][0] for i in p2],
            [va_ds[int(i)][0] for i in p3],
            [(task, "train", int(i)) for i in p1],
            [(task, "official_val", int(i)) for i in p2],
            [(task, "official_val", int(i)) for i in p3],
        )

    spec = build_expert_specs("unified_e2", seed=stage1_seed)[task]
    split_json = cfg.splits_path / f"{task}_{spec.split_mode}_seed{stage1_seed}.json"
    if split_json.exists():
        sp_data = json.loads(split_json.read_text(encoding="utf-8"))
        avail_trn = np.asarray(sp_data["train_indices"], dtype=np.int64)
        avail_val = np.asarray(sp_data["val_indices"], dtype=np.int64)
    else:
        target_val = spec.val_count if spec.val_count is not None else max(int(round(len(tr_ds) * spec.val_ratio)), 2 * val_images_per_task)
        perm = np.random.default_rng(int(stage1_seed) + sum(ord(c) for c in task)).permutation(len(tr_ds))
        avail_val = perm[:target_val]
        avail_trn = perm[target_val:]

    p1 = rng.choice(avail_trn, train_images_per_task, replace=False)
    v_pick = rng.choice(avail_val, 2 * val_images_per_task, replace=False)
    p2, p3 = v_pick[:val_images_per_task], v_pick[val_images_per_task:]
    return (
        [tr_ds[int(i)][0] for i in p1],
        [tr_ds[int(i)][0] for i in p2],
        [tr_ds[int(i)][0] for i in p3],
        [(task, "stage1_train", int(i)) for i in p1],
        [(task, "stage1_val", int(i)) for i in p2],
        [(task, "stage1_val", int(i)) for i in p3],
    )


def capture_all12_8task_lowmem(
    cfg: ProjectConfig,
    dictionary: ProgressiveSharedDictionary,
    bundle: FrozenBaseBundle,
    tasks: Sequence[str],
    device: torch.device,
    *,
    seed: int = 4042,
    train_images_per_task: int = 24,
    val_images_per_task: int = 8,
    capture_batch: int = 8,
    active_threshold: float = 0.15,
    probe_per_task: int = 12,
    split_source: str = "legacy_rng",
) -> Dict[str, Any]:
    """Single-pass pure-FP32 12-layer capture across all 8 experts without duplicating CPU buffers.

    Pre-splits `train` physical images into `train_ctx` (`2/3`) and `train_qry` (`1/3`) identically to
    `f5._split_partition_by_physical_image(frac_a=2/3, seed=seed+1)` and writes directly into pre-allocated
    per-layer CPU tensors (~34.6 GiB peak for 320 images x 8 experts), evicting layer `ell - 1` as `ell` starts.
    """
    t0 = time.time()
    n_e = len(tasks)
    vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    dictionary = dictionary.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    n_layers = len(dictionary.layers)

    probe_lns = []
    for ell in range(n_layers):
        ln = probe_ln_for_layer(vision, ell)
        probe_lns.append((
            ln.weight.detach().float().clone(),
            ln.bias.detach().float().clone(),
            float(ln.eps),
        ))

    split_order = ("train", "val_ctx", "val_qry")
    image_records: Dict[str, List[Tuple[str, str, int]]] = {sp: [] for sp in split_order}
    px_lists: Dict[str, List[torch.Tensor]] = {sp: [] for sp in split_order}
    rng = np.random.default_rng(seed)

    for task in tasks:
        px_tr, px_vc, px_vq, rec_tr, rec_vc, rec_vq = _sample_f5_capture_pixels_for_task(
            task,
            cfg,
            bundle.image_processor,
            rng,
            train_images_per_task=train_images_per_task,
            val_images_per_task=val_images_per_task,
            split_source=split_source,
            stage1_seed=cfg.shared_dict.seed,
        )
        px_lists["train"].extend(px_tr)
        px_lists["val_ctx"].extend(px_vc)
        px_lists["val_qry"].extend(px_vq)
        image_records["train"].extend(rec_tr)
        image_records["val_ctx"].extend(rec_vc)
        image_records["val_qry"].extend(rec_vq)

    flat = [tuple(x) for sp in split_order for x in image_records[sp]]
    assert len(flat) == len(set(flat)), "physical image overlap across F5 capture splits"

    pixels: Dict[str, torch.Tensor] = {}
    raw_ids: Dict[str, np.ndarray] = {}
    offset = 0
    for sp in split_order:
        pixels[sp] = torch.stack(px_lists[sp], dim=0).float()
        raw_ids[sp] = np.arange(offset, offset + len(px_lists[sp]), dtype=np.int64)
        offset += len(px_lists[sp])
    del px_lists

    # Pre-split "train" physical images identically to f5._split_partition_by_physical_image(frac_a=2/3, seed=seed+1)
    uniq_tr = raw_ids["train"]
    perm_tr = np.random.default_rng(seed + 1).permutation(uniq_tr)
    n_tr_ctx = int(round((2.0 / 3.0) * len(perm_tr)))
    ctx_set = set(perm_tr[:n_tr_ctx].tolist())
    mask_ctx = np.asarray([int(x) in ctx_set for x in uniq_tr], dtype=bool)
    mask_qry = ~mask_ctx
    pixels_4 = {
        "train_ctx": pixels["train"][torch.from_numpy(np.flatnonzero(mask_ctx))].contiguous(),
        "train_qry": pixels["train"][torch.from_numpy(np.flatnonzero(mask_qry))].contiguous(),
        "val_ctx": pixels["val_ctx"],
        "val_qry": pixels["val_qry"],
    }
    ids_4 = {
        "train_ctx": uniq_tr[mask_ctx],
        "train_qry": uniq_tr[mask_qry],
        "val_ctx": raw_ids["val_ctx"],
        "val_qry": raw_ids["val_qry"],
    }
    del pixels
    gc.collect()

    split4_order = ("train_ctx", "train_qry", "val_ctx", "val_qry")
    per_layer_parts: List[Dict[str, Partition]] = []
    for _ell in range(n_layers):
        parts_ell: Dict[str, Partition] = {}
        for sp4 in split4_order:
            n_sp = len(ids_4[sp4])
            h_buf = torch.empty((n_e * n_sp, 197, 768), dtype=torch.float32)
            b_buf = torch.empty_like(h_buf)
            env_arr = np.repeat(np.arange(n_e), n_sp)
            img_arr = np.tile(ids_4[sp4], n_e)
            parts_ell[sp4] = Partition(h_buf, b_buf, env_arr, img_arr, active=None)
        per_layer_parts.append(parts_ell)

    phys_oracles = []
    for e_idx, task in enumerate(tasks):
        with dictionary.bind_to_vision_model(vision, task) as expert:
            for sp4 in split4_order:
                n_sp = len(ids_4[sp4])
                r0 = e_idx * n_sp
                r1 = r0 + n_sp
                h_12, b_12 = capture_all12_for_pixels(expert, pixels_4[sp4], device, batch_size=capture_batch)
                for ell in range(n_layers):
                    per_layer_parts[ell][sp4].h[r0:r1].copy_(h_12[ell])
                    per_layer_parts[ell][sp4].full[r0:r1].copy_(b_12[ell])
                del h_12, b_12
                print(f"[stage3-cap] {task:8s} / {sp4:9s}: {n_sp} images (all 12 layers, in-place FP32)", flush=True)

            # Physical zero-write ablation parity audit across all 12 layers (recorded cleanly into JSON)
            if e_idx == 0:
                for ell in range(n_layers):
                    dl = dictionary.layers[ell]
                    lw, lb, leps = probe_lns[ell]
                    gid = 0
                    ht = per_layer_parts[ell]["train_ctx"].h[:4].to(device)
                    bt = per_layer_parts[ell]["train_ctx"].full[:4].to(device)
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
                        _hwo, bwo = capture_all12_for_pixels(expert, pixels_4["train_ctx"][:4], device, batch_size=4)
                    finally:
                        with torch.no_grad():
                            dl.w[gid].copy_(saved_w)
                    act_d = F.layer_norm(bt, (768,), lw, lb, leps) - F.layer_norm(bwo[ell].to(device), (768,), lw, lb, leps)
                    del _hwo, bwo
                    max_abs = float((act_d - exp_d).abs().max().item())
                    en = exp_d.flatten(1).square().sum(1)
                    ok = en >= (active_threshold ** 2)
                    rel_sq = float(((act_d - exp_d).flatten(1).square().sum(1)[ok] / en[ok]).max().item()) if bool(ok.any()) else None
                    phys_oracles.append({
                        "layer": f"B{ell + 1:02d}",
                        "atom_id": gid,
                        "max_abs_err": round(max_abs, 8),
                        "active_max_rel_sq_err": round(rel_sq, 10) if rel_sq is not None else None,
                        "within_nominal_tol": bool(max_abs <= 2e-3 and (rel_sq is None or rel_sq <= 1e-3)),
                    })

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

    del pixels_4
    gc.collect()
    elapsed = time.time() - t0
    print(f"[stage3-cap] DONE all 12 layers + 12 physical oracles in {elapsed:.1f}s (test_ds untouched!)", flush=True)
    return {
        "tasks": tuple(tasks),
        "split_source": split_source,
        "per_layer_parts": _EvictingLayerList(per_layer_parts),
        "probe_lns": probe_lns,
        "probe_pack": probe_pack,
        "physical_oracles": phys_oracles,
        "elapsed_s": round(elapsed, 2),
    }


# --- 2. Vectorized Rank-1 LN Screening, Mass Accumulation & 64D Sphere Export ---

@torch.no_grad()
def screen_and_masses_fast_gpu(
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
    n_experts: int = 8,
    img_chunk: int = 32,
    atom_chunk: int = 1024,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Exact algebraic rank-1 LayerNorm Frobenius norm screening (+ optional single-pass mass accumulation).

    Mathematically identical to `||LN(full) - LN(full - QuickGELU(h @ r_j + b_j) * w_j)||_F` without 4D allocation.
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
    wc = wf - wf.mean(dim=-1, keepdim=True)
    wc_mean_sq = wc.square().mean(dim=-1)
    uw = wc * lw_f[None, :]
    gww = uw.square().sum(dim=-1)
    mem_t = torch.as_tensor(membership, dtype=torch.bool, device=dev)
    env_t = torch.as_tensor(env, dtype=torch.long, device=dev)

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
        v0 = c_b.square().mean(dim=-1) + float(leps)
        s0 = torch.rsqrt(v0)
        uc_b = c_b * lw_f[None, None, :]
        gcc = uc_b.square().sum(dim=-1)

        h_flat = h_b.reshape(bt, d)
        c_flat = c_b.reshape(bt, d)
        uc_flat = uc_b.reshape(bt, d)

        for j0 in range(0, k, atom_chunk):
            j1 = min(j0 + atom_chunk, k)
            allowed = mem_t[ev_b, j0:j1]
            if not bool(allowed.any()):
                continue
            a_n = j1 - j0
            a_tok = quick_gelu(F.linear(h_flat, rf[j0:j1], bf[j0:j1])).reshape(b_n, t_n, a_n)
            c_dot = (c_flat @ wc[j0:j1].T).reshape(b_n, t_n, a_n)
            uc_dot = (uc_flat @ uw[j0:j1].T).reshape(b_n, t_n, a_n)

            delta_v = (-2.0 * inv_d) * a_tok * c_dot + a_tok.square() * wc_mean_sq[None, None, j0:j1]
            v1 = v0[:, :, None] + delta_v
            if bool((v1 <= 0).any()):
                raise FloatingPointError("Non-positive LayerNorm variance in screen_and_masses_fast_gpu")
            s1 = torch.rsqrt(v1)
            s0_3 = s0[:, :, None]
            ds = delta_v * (s0_3 * s1).square() / (s0_3 + s1)
            sa = s1 * a_tok
            tok_sq = (
                ds.square() * gcc[:, :, None]
                + 2.0 * ds * sa * uc_dot
                + sa.square() * gww[None, None, j0:j1]
            )
            norms_sq = tok_sq.clamp_min(0.0).sum(dim=1)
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


@torch.no_grad()
def export_all_coords(
    encoder: DirectFunctionEncoder,
    gh: torch.Tensor,
    gfull: torch.Tensor,
    env: np.ndarray,
    img_ids: np.ndarray,
    active: np.ndarray,
    r: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    membership: np.ndarray,
    lw: torch.Tensor,
    lb: torch.Tensor,
    leps: float,
    max_context: int,
    seed: int,
) -> Tuple[torch.Tensor, np.ndarray, Dict[str, Any]]:
    """Exports 64D unit-sphere coordinates (`S^63`) for all `N_l` primitives on `train_ctx U val_ctx`."""
    encoder.eval()
    dev = gh.device
    k = r.shape[0]
    d = r.shape[1]
    s_dim = int(encoder.sphere_dim)
    z_out = torch.zeros((k, s_dim), dtype=torch.float32)
    has_coord = np.zeros(k, dtype=bool)
    rng = np.random.default_rng(seed)

    groups: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    sub_thresh_fallback = 0
    exact_zero = 0
    for a in range(k):
        rows = np.flatnonzero(active[:, a])
        if len(rows) > 0:
            uniq_i = np.unique(img_ids[rows])
            m = int(min(max_context, len(uniq_i)))
            pick_imgs = set(rng.choice(uniq_i, m, replace=False).tolist())
            chosen = []
            seen_i = set()
            for rr in rng.permutation(rows):
                im = int(img_ids[rr])
                if im in pick_imgs and im not in seen_i:
                    chosen.append(int(rr))
                    seen_i.add(im)
            groups.setdefault(m, []).append((a, np.asarray(chosen, dtype=np.int64)))
        else:
            m_rows = np.flatnonzero(membership[env, a])
            if len(m_rows) == 0:
                exact_zero += 1
                continue
            g_m = quick_gelu(F.linear(gh[torch.as_tensor(m_rows, device=dev)], r[a : a + 1], b[a : a + 1])).squeeze(-1)
            mag = g_m.abs().sum(dim=-1)
            top_k = min(max_context, len(m_rows))
            vals, locs = torch.topk(mag, k=top_k)
            valid_locs = locs[vals > 1e-8].cpu().numpy()
            if len(valid_locs) == 0:
                exact_zero += 1
                continue
            chosen_raw = m_rows[valid_locs]
            dedup, seen_i = [], set()
            for rr in chosen_raw:
                im = int(img_ids[rr])
                if im not in seen_i:
                    dedup.append(int(rr))
                    seen_i.add(im)
            groups.setdefault(len(dedup), []).append((a, np.asarray(dedup, dtype=np.int64)))
            sub_thresh_fallback += 1

    for m, items in sorted(groups.items()):
        bsz = max(2, min(32, max(2, 512 // m)))
        for s in range(0, len(items), bsz):
            sub = items[s : s + bsz]
            a_arr = np.asarray([x[0] for x in sub], dtype=np.int64)
            r_mat = np.stack([x[1] for x in sub], axis=0)
            nb, cb = r_mat.shape
            rid = torch.as_tensor(r_mat.reshape(-1), dtype=torch.long, device=dev)
            aid = torch.as_tensor(np.repeat(a_arr, cb), dtype=torch.long, device=dev)
            h = gh.index_select(0, rid).float()
            full = gfull.index_select(0, rid).float()
            eff = native_effect(h, r[aid], b[aid], w[aid])
            bg = full - eff
            delta = F.layer_norm(full, (d,), lw, lb, leps) - F.layer_norm(bg, (d,), lw, lb, leps)
            shp = (nb, cb, h.shape[1], d)
            z = encoder(Observation(h.reshape(shp), bg.reshape(shp), delta.reshape(shp)))
            norms = z.norm(dim=-1)
            ok = torch.isfinite(z).all(dim=-1) & (norms > 0.99)
            z_cpu = z.cpu()
            ok_cpu = ok.cpu().numpy()
            for bi, ai in enumerate(a_arr):
                if ok_cpu[bi]:
                    z_out[ai] = z_cpu[bi]
                    has_coord[ai] = True

    idx = np.flatnonzero(has_coord)
    if len(idx) >= 2:
        x = (z_out[idx] - z_out[idx].mean(dim=0, keepdim=True)).double().numpy()
        ev = np.linalg.eigvalsh(x.T @ x)[::-1].clip(0.0)
        ev_n = ev / max(float(ev.sum()), 1e-30)
        pr = float(1.0 / max(float(ev_n @ ev_n), 1e-30))
        top6 = float(ev_n[:6].sum())
    else:
        pr, top6 = 0.0, 0.0

    return z_out, has_coord, {
        "has_coord_count": int(has_coord.sum()),
        "total_atoms": int(k),
        "sub_thresh_nonzero_encoded": int(sub_thresh_fallback),
        "exact_zero_no_coord": int(exact_zero),
        "global_centered_pr_64d": round(pr, 3),
        "global_top6_energy": round(top6, 4),
    }


@torch.no_grad()
def _cross_expert_disjoint_twin_recovery(
    z: torch.Tensor,
    has_coord: np.ndarray,
    r: torch.Tensor,
    w: torch.Tensor,
    membership: np.ndarray,
    device: Optional[torch.device] = None,
    query_chunk: int = 1024,
) -> Dict[str, Any]:
    """Measures whether spherical 1-NN among disjoint-membership primitives recovers homologous twins (`pcos > 0.95`)."""
    n_e, _n_l = membership.shape
    bits = 1 << np.arange(n_e, dtype=np.int64)
    mask_int = (membership.astype(np.int64) * bits[:, None]).sum(axis=0)
    full_mask = (1 << n_e) - 1
    cand_q = np.flatnonzero((mask_int != full_mask) & has_coord)
    if len(cand_q) == 0:
        return {"n_queries": 0, "n_with_true_disjoint_twin": 0, "hits_pcos_gt_0_95": 0, "rate": None}

    dev = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    pool = np.flatnonzero(has_coord)
    pool_t = torch.as_tensor(pool, dtype=torch.long, device=dev)
    rn_p = F.normalize(r.detach().float().to(dev), dim=-1)[pool_t]
    wn_p = F.normalize(w.detach().float().to(dev), dim=-1)[pool_t]
    zf_p = z.detach().float().to(dev)[pool_t]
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
    parts: Dict[str, Partition],
    membership: np.ndarray,
    context: int,
    seed: int,
    max_total: int = 2048,
) -> Tuple[Dict[str, np.ndarray], int]:
    """Balanced active-primitive sampling across all-shared, partially-shared, and per-expert private buckets."""
    rng = np.random.default_rng(seed)
    tr_ctx = parts["train_ctx"]
    tr_qry = parts["train_qry"]
    n_e, _n_l = membership.shape
    use_cnt = membership.sum(axis=0)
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
            good = np.asarray(
                [
                    a for a in bk
                    if active_image_count(tr_ctx, int(a)) >= min_c and active_image_count(tr_qry, int(a)) >= min_q
                ],
                dtype=np.int64,
            )
            if len(good) > 0:
                good_buckets.append(good)
                total_good += len(good)
        if total_good >= 96:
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
    raise RuntimeError("Insufficient active primitives in layer even at ctx=2")


# --- 3. 12-Layer F5 Spherical Encoder Training & Full Coordinate Export ---

def train_or_load_all12_spherical_encoders(
    cap_pack: Optional[Dict[str, Any]],
    dictionary: ProgressiveSharedDictionary,
    spheres_dir: Path,
    report_path: Path,
    device: torch.device,
    *,
    tasks: Sequence[str],
    epochs: int = 40,
    lr: float = 3e-5,
    context: int = 4,
    max_export_context: int = 16,
    threshold: float = 0.15,
    sphere_dim: int = 64,
    delta_gain: float = 32.0,
    seed: int = 4042,
    resume: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Trains (once per layer) or reloads all 12 F5 spherical functional spaces (`B01..B12`)."""
    spheres_dir.mkdir(parents=True, exist_ok=True)
    n_e = len(tasks)
    n_layers = len(dictionary.layers)
    layer_packs: List[Dict[str, Any]] = []
    report_layers: Dict[str, Any] = {}
    t_stage3 = time.time()

    for ell in range(n_layers):
        label = f"B{ell + 1:02d}"
        cache_path = spheres_dir / f"layer_{label}_sphere.pt"
        enc_path = spheres_dir / f"layer_{label}_encoder.pt"
        l_mod = dictionary.layers[ell]
        masks = np.stack([l_mod.mask_matrix[l_mod.task_id(t)].detach().bool().cpu().numpy() for t in tasks])
        n_l = masks.shape[1]
        r_cpu = l_mod.r.detach().float().cpu().contiguous()
        b_cpu = l_mod.b1.detach().float().reshape(-1).cpu().contiguous()
        w_cpu = l_mod.w.detach().float().cpu().contiguous()
        c_cpu = torch.stack([l_mod.c_matrix[l_mod.task_id(t)].detach().float().cpu() for t in tasks], dim=0).contiguous()

        if resume and cache_path.exists() and enc_path.exists():
            saved = torch.load(cache_path, map_location="cpu", weights_only=False)
            if saved["z"].shape == (n_l, sphere_dim) and saved["masses"].shape == (n_e, n_l):
                layer_packs.append({
                    "layer_idx": ell, "label": label, "tasks": tuple(tasks), "n_experts": n_e,
                    "r": r_cpu, "b": b_cpu, "w": w_cpu, "c_matrix": c_cpu,
                    "membership": masks, "z": saved["z"], "has_coord": saved["has_coord"],
                    "masses": saved["masses"], "diag": saved["diag"],
                })
                report_layers[label] = saved["diag"]
                print(
                    f"[stage3-f5] {label}: resumed cached sphere (N={n_l}, PR={saved['diag']['export']['global_centered_pr_64d']})",
                    flush=True,
                )
                continue

        if cap_pack is None:
            raise RuntimeError(f"Missing cached sphere for {label} ({cache_path}), capture pack is required.")

        t_l = time.time()
        parts = cap_pack["per_layer_parts"][ell]
        lw_cpu, lb_cpu, leps = cap_pack["probe_lns"][ell]
        lw, lb = lw_cpu.to(device), lb_cpu.to(device)
        r_d, b_d, w_d = r_cpu.to(device), b_cpu.to(device), w_cpu.to(device)

        gpu_parts: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        masses = None
        for sp in ("train_ctx", "train_qry", "val_ctx", "val_qry"):
            gh = parts[sp].h.to(device=device, dtype=torch.float32)
            gf = parts[sp].full.to(device=device, dtype=torch.float32)
            act_sp, m_sp = screen_and_masses_fast_gpu(
                gh, gf, parts[sp].env, r_d, b_d, w_d, masks, lw, lb, leps, threshold,
                compute_masses=(sp == "train_ctx"), n_experts=n_e, img_chunk=32, atom_chunk=1024,
            )
            parts[sp].active = act_sp
            if sp == "train_ctx":
                masses = m_sp
            gpu_parts[sp] = (gh, gf)
        assert masses is not None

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

        def _align_df(df_orig: Dict[str, Any], orig_atoms: np.ndarray, kept: np.ndarray) -> Dict[str, Any]:
            idx = np.asarray([int(np.flatnonzero(orig_atoms == x)[0]) for x in kept], dtype=np.int64)
            out_d = {"d_func": df_orig["d_func"][np.ix_(idx, idx)], "valid_bidir": df_orig["valid_bidir"][np.ix_(idx, idx)]}
            if "positive_weight" in df_orig:
                out_d["positive_weight"] = df_orig["positive_weight"][np.ix_(idx, idx)]
            return out_d

        enc = DirectFunctionEncoder(
            d_model=768, tokens=197, key_dim=128, n_queries=8,
            set_width=256, sphere_dim=sphere_dim, set_heads=8, delta_gain=delta_gain,
        ).to(device)
        enc.eval()
        k_vu0, z_vu0, za_vu0, zb_vu0 = f5._encode_atoms_from_part(enc, data, gpu_parts, "val_ctx", splits["val"], ctx_eff, seed + 31 + ell)
        assert z_vu0 is not None and za_vu0 is not None and zb_vu0 is not None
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
        best_vu: Optional[Dict[str, Any]] = None
        best_sd: Optional[Dict[str, torch.Tensor]] = None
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
                fac = (
                    step / warmup
                    if step <= warmup
                    else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, tot_steps - warmup))))
                )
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
                assert zv is not None and zav is not None and zbv is not None
                vum = f5._eval_relation_metrics(zv, zav, zbv, _align_df(df_vu, splits["val"], kv), kind_compat[kv], 0.05)
                if vum["relation_loss"] < best_loss:
                    best_loss = float(vum["relation_loss"])
                    best_ep = ep
                    best_vu = vum
                    best_sd = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}

        assert best_sd is not None and best_vu is not None
        enc.load_state_dict({k: v.to(device) for k, v in best_sd.items()}, strict=True)
        enc.eval()
        z_all, has_coord, exp_meta = export_all_coords(
            enc, gh_cb, gf_cb, env_cb, img_cb, act_cb, r_d, b_d, w_d, masks, lw, lb, leps, max_export_context, seed + 1000 + ell
        )
        fusion_prep_s = time.time() - t_l
        t_twin = time.time()
        twin_rec = _cross_expert_disjoint_twin_recovery(z_all, has_coord, r_cpu, w_cpu, masks, device=device)
        twin_diag_s = time.time() - t_twin

        atomic_torch_save(enc_path, {"state_dict": best_sd, "epoch": best_ep, "layer": label})
        diag = {
            "source": f"trained_f5_{n_e}task",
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
            "pr_above_10": bool(exp_meta["global_centered_pr_64d"] >= 10.0),
            "export": exp_meta,
            "twin_1nn_recovery": twin_rec,
            "fusion_prep_s": round(fusion_prep_s, 2),
            "twin_diag_s": round(twin_diag_s, 3),
            "elapsed_s": round(time.time() - t_l, 2),
        }
        print(
            f"[stage3-f5] {label}: N={n_l:5d} ep={best_ep:2d}/{epochs} "
            f"val_loss={vu0['relation_loss']:.4f}->{best_loss:.4f} "
            f"sp={vu0['all_pairs']['spearman_neg_dfunc']:+.3f}->{best_vu['all_pairs']['spearman_neg_dfunc']:+.3f} "
            f"PR={exp_meta['global_centered_pr_64d']:.1f} twin_1nn={twin_rec['rate']} "
            f"(prep={fusion_prep_s:.1f}s diag={twin_diag_s:.2f}s)",
            flush=True,
        )

        atomic_torch_save(cache_path, {"z": z_all, "has_coord": has_coord, "masses": masses, "diag": diag})
        layer_packs.append({
            "layer_idx": ell, "label": label, "tasks": tuple(tasks), "n_experts": n_e,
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
        "spheres_dir": str(spheres_dir),
        "n_layers": n_layers,
        "total_atoms": int(sum(lp["membership"].shape[1] for lp in layer_packs)),
        "capture_elapsed_s": cap_pack["elapsed_s"] if cap_pack is not None else 0.0,
        "encoder_train_sum_elapsed_s": round(fusion_prep_sum_s, 2),
        "raw_including_cpu_diag_sum_s": round(raw_wall_sum_s, 2),
        "vectorized_projected_12layer_s": vec_proj_12_s,
        "wall_elapsed_s": round(time.time() - t_stage3, 2),
        "physical_oracles": cap_pack["physical_oracles"] if cap_pack is not None else [],
        "layers": report_layers,
    }
    atomic_write_json(report_path, summary)
    return layer_packs, summary


def run_stage3_spherical_space(
    cfg: ProjectConfig,
    *,
    version_tag: Optional[str] = None,
    spheres_dir_override: Optional[str] = None,
    split_source: str = "legacy_rng",
    seed: Optional[int] = None,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    train_images_per_task: Optional[int] = None,
    val_images_per_task: Optional[int] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Top-level Pipeline Step 3 orchestrator (`main.py train-spherical-encoders`)."""
    eff_version = version_tag if version_tag is not None else cfg.expert_version
    dict_path = cfg.shared_dictionary_path(eff_version)
    if not dict_path.exists():
        raise FileNotFoundError(
            f"Shared dictionary not found at {dict_path}. Run `python main.py build-shared-dict` (Step 2) first."
        )

    sp_cfg = cfg.spherical_space
    eff_seed = int(seed if seed is not None else sp_cfg.seed)
    spheres_dir = Path(spheres_dir_override) if spheres_dir_override else cfg.spherical_space_dir(eff_version)
    tag_suffix = f"_{eff_version}" if eff_version else ""
    report_path = cfg.reports_path / f"stage3_spherical_space_8tasks{tag_suffix}_report.json"

    configure_precision(disable_tf32=cfg.disable_tf32, seed=eff_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = tuple(cfg.shared_dict.task_order)

    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_path, map_location=device).eval()
    if tuple(dictionary.registered_tasks) != tasks:
        raise ValueError(f"Dictionary tasks {dictionary.registered_tasks} != expected {list(tasks)}")

    all_cached = (not overwrite) and all(
        (spheres_dir / f"layer_B{ell + 1:02d}_sphere.pt").exists()
        and (spheres_dir / f"layer_B{ell + 1:02d}_encoder.pt").exists()
        for ell in range(len(dictionary.layers))
    )

    cap_pack: Optional[Dict[str, Any]] = None
    if not all_cached:
        bundle = load_frozen_base_bundle(cfg, tasks=tasks, device=device)
        cap_pack = capture_all12_8task_lowmem(
            cfg,
            dictionary,
            bundle,
            tasks,
            device,
            seed=eff_seed,
            train_images_per_task=int(train_images_per_task if train_images_per_task is not None else sp_cfg.train_images_per_task),
            val_images_per_task=int(val_images_per_task if val_images_per_task is not None else sp_cfg.val_images_per_task),
            capture_batch=sp_cfg.capture_batch_size,
            active_threshold=sp_cfg.active_threshold,
            probe_per_task=sp_cfg.probe_images_per_task,
            split_source=split_source,
        )

    _layer_packs, summary = train_or_load_all12_spherical_encoders(
        cap_pack,
        dictionary,
        spheres_dir,
        report_path,
        device,
        tasks=tasks,
        epochs=int(epochs if epochs is not None else sp_cfg.epochs),
        lr=float(lr if lr is not None else sp_cfg.lr),
        context=sp_cfg.context_images,
        max_export_context=sp_cfg.max_export_context_images,
        threshold=sp_cfg.active_threshold,
        sphere_dim=sp_cfg.sphere_dim,
        delta_gain=sp_cfg.delta_gain,
        seed=eff_seed,
        resume=(not overwrite),
    )
    if cap_pack is not None:
        cap_pack.clear()
    gc.collect()
    print(f"[DONE:stage3_spherical_space] 12-layer spherical spaces ready at {spheres_dir} -> {report_path}", flush=True)
    return summary


# --- 4. Offline Stage 3 F5 Spherical Encoder Contract Self-Test ---

def run_stage3_selftest() -> Dict[str, Any]:
    """Verifies F5 parameter count (2,799,744), Delta==0 => z==0, set permutation invariance,
    rank-1 LN screening/mass algebraic parity, and _EvictingLayerList / pre-split exactness.
    """
    configure_precision(disable_tf32=True, seed=7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(7)

    # 1. Exact DirectFunctionEncoder parameter count (2,799,744), zero-delta property & set permutation invariance
    enc = DirectFunctionEncoder(
        d_model=768, tokens=197, key_dim=128, n_queries=8,
        set_width=256, sphere_dim=64, set_heads=8, delta_gain=32.0,
    ).to(dev).eval()
    n_params = sum(p.numel() for p in enc.parameters())
    assert n_params == 2_799_744, f"Expected 2,799,744 params, got {n_params}"

    with torch.no_grad():
        h_t = torch.randn(2, 4, 197, 768, device=dev)
        bg_t = torch.randn(2, 4, 197, 768, device=dev)
        z_zero = enc(Observation(h_t, bg_t, torch.zeros_like(h_t)))
        assert float(z_zero.abs().max().item()) == 0.0, "Violated Delta == 0 => z == 0!"

        d_t = torch.randn(2, 4, 197, 768, device=dev) * 0.05
        z_orig = enc(Observation(h_t, bg_t, d_t))
        perm = torch.tensor([2, 0, 3, 1], dtype=torch.long, device=dev)
        z_perm = enc(Observation(h_t[:, perm], bg_t[:, perm], d_t[:, perm]))
        perm_diff = float((z_orig - z_perm).abs().max().item())
        assert perm_diff < 1e-5, f"Set permutation invariance violated: {perm_diff}"

    # 2. Vectorized rank-1 LayerNorm Frobenius norm screening & mass parity vs explicit 4D LN difference
    with torch.no_grad():
        gh_eq = torch.randn(8, 32, 64, device=dev)
        gf_eq = torch.randn(8, 32, 64, device=dev)
        env_eq = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
        r_eq = F.normalize(torch.randn(24, 64, device=dev), dim=-1) * 0.4
        b_eq = torch.randn(24, device=dev) * 0.1
        w_eq = F.normalize(torch.randn(24, 64, device=dev), dim=-1) * 0.3
        mem_eq = rng.random((4, 24)) > 0.3
        mem_eq[:, :4] = True
        lw_eq = 1.0 + 0.1 * torch.randn(64, device=dev)
        lb_eq = 0.05 * torch.randn(64, device=dev)
        leps = 1e-5
        thr = 0.15

        act_fast, m_fast = screen_and_masses_fast_gpu(
            gh_eq, gf_eq, env_eq, r_eq, b_eq, w_eq, mem_eq, lw_eq, lb_eq, leps, thr,
            compute_masses=True, n_experts=4, img_chunk=4, atom_chunk=12,
        )
        assert m_fast is not None

        base_ln = F.layer_norm(gf_eq, (64,), lw_eq, lb_eq, leps)
        gate = quick_gelu(F.linear(gh_eq, r_eq, b_eq))
        eff = gate.transpose(1, 2)[..., None] * w_eq[None, :, None, :]
        dm = base_ln[:, None] - F.layer_norm(gf_eq[:, None] - eff, (64,), lw_eq, lb_eq, leps)
        allowed = mem_eq[env_eq]
        norms_sq_ref = dm.flatten(-2).square().sum(dim=-1).double().cpu().numpy() * allowed
        act_ref = (np.sqrt(norms_sq_ref) >= thr) & allowed
        assert np.array_equal(act_fast, act_ref), "Rank-1 LN screening mismatch!"
        m_ref = np.stack([norms_sq_ref[env_eq == e].sum(axis=0) / max(float(norms_sq_ref[env_eq == e].sum()), 1e-30) for e in range(4)])
        mass_diff = float(np.max(np.abs(m_fast - m_ref)))
        assert mass_diff < 1e-6, f"Rank-1 LN mass mismatch: {mass_diff}"

    # 3. _EvictingLayerList & physical-image pre-split parity
    ev_list = _EvictingLayerList([{"l": 0}, {"l": 1}, {"l": 2}])
    _ = ev_list[1]
    assert list.__getitem__(ev_list, 0) is None
    _ = ev_list[2]
    assert list.__getitem__(ev_list, 1) is None

    raw_ids_t = np.arange(12, dtype=np.int64)
    h_per_e = [torch.randn(12, 5, 4) for _ in range(4)]
    b_per_e = [torch.randn(12, 5, 4) for _ in range(4)]
    part_ref = Partition(
        torch.cat(h_per_e, dim=0),
        torch.cat(b_per_e, dim=0),
        np.repeat(np.arange(4), 12),
        np.tile(raw_ids_t, 4),
        active=None,
    )
    ref_ctx, ref_qry = f5._split_partition_by_physical_image(part_ref, frac_a=2.0 / 3.0, seed=4043)
    perm_t = np.random.default_rng(4043).permutation(raw_ids_t)
    ctx_set_t = set(perm_t[: int(round((2.0 / 3.0) * len(perm_t)))].tolist())
    m_ctx = np.asarray([int(x) in ctx_set_t for x in raw_ids_t], dtype=bool)
    ix_ctx = torch.from_numpy(np.flatnonzero(m_ctx))
    ix_qry = torch.from_numpy(np.flatnonzero(~m_ctx))
    presplit_diff = max(
        float((torch.cat([h_per_e[e][ix_ctx] for e in range(4)], dim=0) - ref_ctx.h).abs().max().item()),
        float((torch.cat([h_per_e[e][ix_qry] for e in range(4)], dim=0) - ref_qry.h).abs().max().item()),
    )
    assert presplit_diff == 0.0

    res = {
        "status": "PASS",
        "device": str(dev),
        "f5_encoder_params": n_params,
        "zero_delta_exact": True,
        "set_permutation_max_diff": perm_diff,
        "rank1_ln_mass_max_diff": mass_diff,
        "evicting_layer_list": "PASS",
        "presplit_max_diff": presplit_diff,
    }
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return res
