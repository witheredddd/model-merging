"""Stage 1: Single-pass 12-layer capture (train_ds only, ZERO test_ds access)
+ reuse frozen B10 F5 Encoder + train B1..B9, B11, B12 once each (exact F5 rule).
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from ..common.model_io import get_vision_encoder_layers, load_hf_task_splits
from ..common.native_ops import atomic_torch_save, atomic_write_json
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage2_functional import direct_functional_f5 as f5
from ..stage2_functional.core import Observation, native_effect, quick_gelu
from ..stage2_functional.data import NativeData, Partition, active_image_count, choose_rows


def _probe_ln_for_layer(vision_model, layer_idx: int):
    layers = get_vision_encoder_layers(vision_model)
    if layer_idx < len(layers) - 1:
        return layers[layer_idx + 1].layer_norm1
    return vision_model.vision_model.post_layernorm


@torch.no_grad()
def _capture_all12_for_pixels(
    expert_vision,
    pixels: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Single forward pass per batch capturing (layer_norm2_out, layer_out) for ALL 12 blocks."""
    layers = get_vision_encoder_layers(expert_vision)
    n_l = len(layers)
    hs: list[list[torch.Tensor]] = [[] for _ in range(n_l)]
    bs: list[list[torch.Tensor]] = [[] for _ in range(n_l)]
    buf: dict[tuple[str, int], torch.Tensor] = {}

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
                    raise RuntimeError(f"Non-FP32 capture at B{ell+1}")
                hs[ell].append(h_t.cpu())
                bs[ell].append(b_t.cpu())
    finally:
        for hk in hooks:
            hk.remove()
    return [torch.cat(x, dim=0) for x in hs], [torch.cat(x, dim=0) for x in bs]


def capture_all12_train_val(
    cfg,
    dictionary: ProgressiveSharedDictionary,
    bundle,
    device: torch.device,
    *,
    reference_splits_path: str | None = None,
    seed: int = 4042,
    train_images: int = 192,
    val_images: int = 64,
    capture_batch: int = 8,
    active_threshold: float = 0.15,
) -> dict[str, Any]:
    """Capture all 12 layers strictly from train_ds (NEVER loads test_ds!)."""
    t0 = time.time()
    tasks = ("cars", "mnist")
    vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    dictionary = dictionary.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    n_layers = len(dictionary.layers)

    # Probe LNs must match across experts on all 12 layers
    probe_lns = []
    for ell in range(n_layers):
        ln = _probe_ln_for_layer(vision, ell)
        probe_lns.append((
            ln.weight.detach().float().clone(),
            ln.bias.detach().float().clone(),
            float(ln.eps),
        ))

    # Build train/val/val_ctx/val_qry image records strictly from train_ds
    train_ds_map = {}
    for task in tasks:
        tr_ds, _te_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        train_ds_map[task] = tr_ds

    split_order = ("train", "val_ctx", "val_qry")
    image_records: dict[str, list[tuple[str, str, int]]] = {}
    if reference_splits_path and Path(reference_splits_path).exists():
        ref_recs = json.loads(Path(reference_splits_path).read_text())["provenance"]["physical_image_records"]
        for sp in split_order:
            recs = [(str(t), str(s), int(i)) for t, s, i in ref_recs[sp]]
            if any(s != "train" for _, s, _ in recs):
                raise RuntimeError(f"Non-train record found in reference split '{sp}'")
            image_records[sp] = recs
        print(f"[stage1-cap] matched F5 train/val physical_image_records ({sum(len(v) for v in image_records.values())} unique train_ds images)", flush=True)
    else:
        rng = np.random.default_rng(seed)
        image_records = {sp: [] for sp in split_order}
        for task in tasks:
            ds_len = len(train_ds_map[task])
            idx = rng.choice(ds_len, train_images + 2 * val_images, replace=False)
            p1, p2, p3 = np.split(idx, [train_images, train_images + val_images])
            image_records["train"].extend([(task, "train", int(i)) for i in p1])
            image_records["val_ctx"].extend([(task, "train", int(i)) for i in p2])
            image_records["val_qry"].extend([(task, "train", int(i)) for i in p3])

    flat = [tuple(x) for sp in split_order for x in image_records[sp]]
    assert len(flat) == len(set(flat)), "train/val physical-image overlap"

    pixels: dict[str, torch.Tensor] = {}
    raw_ids: dict[str, np.ndarray] = {}
    offset = 0
    for sp in split_order:
        recs = image_records[sp]
        pixels[sp] = torch.stack([train_ds_map[t][i][0] for t, _s, i in recs], dim=0)
        raw_ids[sp] = np.arange(offset, offset + len(recs), dtype=np.int64)
        offset += len(recs)
    del train_ds_map

    # Single pass per expert captures all 12 layers!
    caps: dict[str, list[tuple[list[torch.Tensor], list[torch.Tensor]]]] = {sp: [] for sp in split_order}
    phys_oracles: list[dict] = []
    for env_id, task in enumerate(tasks):
        with dictionary.bind_to_vision_model(vision, task) as expert:
            expert.eval()
            for ell in range(n_layers):
                ln_e = _probe_ln_for_layer(expert, ell)
                lw, lb, leps = probe_lns[ell]
                if not (torch.equal(ln_e.weight.float(), lw) and torch.equal(ln_e.bias.float(), lb) and float(ln_e.eps) == leps):
                    raise RuntimeError(f"Probe LN differs across experts at B{ell+1}")
            for sp in split_order:
                print(f"[stage1-cap] {task} / {sp}: {len(pixels[sp])} images (all 12 layers, 1 pass)", flush=True)
                caps[sp].append(_capture_all12_for_pixels(expert, pixels[sp], device, batch_size=capture_batch))

            # Independent physical zero-write forward ablation check on B1..B12 (1st active image per layer)
            if env_id == 0:
                h_tr_12, b_tr_12 = caps["train"][0]
                for ell in range(n_layers):
                    dl = dictionary.layers[ell]
                    m_e = dl.mask_matrix[dl.task_id(task)].detach().bool().cpu().numpy()
                    gid = int(np.flatnonzero(m_e)[0])
                    lw, lb, leps = probe_lns[ell]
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

    # Organize per-layer CPU Partition dicts
    per_layer_parts: list[dict[str, Partition]] = []
    for ell in range(n_layers):
        parts_ell: dict[str, Partition] = {}
        for sp in split_order:
            h_cat = torch.cat([caps[sp][e][0][ell] for e in (0, 1)], dim=0)
            b_cat = torch.cat([caps[sp][e][1][ell] for e in (0, 1)], dim=0)
            env_arr = np.repeat(np.arange(2), len(raw_ids[sp]))
            img_arr = np.tile(raw_ids[sp], 2)
            parts_ell[sp] = Partition(h_cat, b_cat, env_arr, img_arr, active=None)
        tr_ctx, tr_qry = f5._split_partition_by_physical_image(parts_ell["train"], frac_a=2.0 / 3.0, seed=seed + 1)
        parts_ell["train_ctx"] = tr_ctx
        parts_ell["train_qry"] = tr_qry
        per_layer_parts.append(parts_ell)

    # Extract compact 32 Cars + 32 MNIST in-domain train_ctx probe states for fast LS init & surrogate
    records_flat = [r for sp in split_order for r in image_records[sp]]
    image_env = np.asarray([tasks.index(r[0]) for r in records_flat])
    rng_p = np.random.default_rng(seed + 802)
    p0 = per_layer_parts[0]["train_ctx"]
    pr_rows = []
    for e in (0, 1):
        cands = np.flatnonzero((p0.env == e) & (image_env[p0.image] == e))
        pr_rows.extend(rng_p.choice(cands, min(32, len(cands)), replace=False).tolist())
    pr_rows_arr = np.sort(np.asarray(pr_rows, dtype=np.int64))
    pr_ix = torch.from_numpy(pr_rows_arr)

    probe_pack = {
        "env": p0.env[pr_rows_arr].copy(),
        "image_ids": p0.image[pr_rows_arr].copy(),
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
    print(f"[stage1-cap] DONE all 12 layers + 12 physical oracles in {elapsed:.1f}s (test_ds untouched!)", flush=True)
    return {
        "per_layer_parts": per_layer_parts,
        "probe_lns": probe_lns,
        "probe_pack": probe_pack,
        "image_records": image_records,
        "image_env": image_env,
        "physical_oracles": phys_oracles,
        "elapsed_s": round(elapsed, 2),
    }


@torch.no_grad()
def _screen_gpu(gh: torch.Tensor, gfull: torch.Tensor, env: np.ndarray, r: torch.Tensor, b: torch.Tensor, w: torch.Tensor,
                membership: np.ndarray, lw: torch.Tensor, lb: torch.Tensor, leps: float, threshold: float,
                img_chunk: int = 16, atom_chunk: int = 128) -> np.ndarray:
    n_rows, _, d = gh.shape
    k = r.shape[0]
    out = np.zeros((n_rows, k), dtype=bool)
    for i0 in range(0, n_rows, img_chunk):
        i1 = min(i0 + img_chunk, n_rows)
        h, full = gh[i0:i1].float(), gfull[i0:i1].float()
        ec = env[i0:i1]
        base = F.layer_norm(full, (d,), lw, lb, leps)
        for j0 in range(0, k, atom_chunk):
            j1 = min(j0 + atom_chunk, k)
            allowed = membership[ec, j0:j1]
            if not allowed.any():
                continue
            gate = quick_gelu(F.linear(h, r[j0:j1], b[j0:j1]))
            eff = gate.transpose(1, 2)[..., None] * w[None, j0:j1, None, :]
            dm = base[:, None] - F.layer_norm(full[:, None] - eff, (d,), lw, lb, leps)
            norms = dm.flatten(-2).norm(dim=-1).cpu().numpy()
            out[i0:i1, j0:j1] = (norms >= threshold) & allowed
    return out


@torch.no_grad()
def _compute_masses(gh: torch.Tensor, gfull: torch.Tensor, env: np.ndarray, r: torch.Tensor, b: torch.Tensor, w: torch.Tensor,
                    membership: np.ndarray, lw: torch.Tensor, lb: torch.Tensor, leps: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-atom normalized post-LN contribution mass (m_C, m_M) strictly on train_ctx."""
    n_rows, _, d = gh.shape
    k = r.shape[0]
    ln_full = F.layer_norm(gfull.float(), (d,), lw, lb, leps)
    en = np.zeros((k, 2), dtype=np.float64)
    img_chunk = 32 if n_rows > 64 else n_rows
    for i0 in range(0, n_rows, img_chunk):
        i1 = min(i0 + img_chunk, n_rows)
        hc, fc, lc = gh[i0:i1].float(), gfull[i0:i1].float(), ln_full[i0:i1]
        ec = env[i0:i1]
        m0 = torch.as_tensor(ec == 0, device=gh.device)
        m1 = torch.as_tensor(ec == 1, device=gh.device)
        for j0 in range(0, k, 64):
            j1 = min(j0 + 64, k)
            allowed = torch.as_tensor(membership[ec, j0:j1], dtype=torch.float32, device=gh.device)
            if float(allowed.sum().item()) == 0.0:
                continue
            gate = quick_gelu(F.linear(hc, r[j0:j1], b[j0:j1])).transpose(1, 2) * allowed[:, :, None]
            eff = gate[..., None] * w[None, j0:j1, None, :]
            dm = lc[:, None] - F.layer_norm(fc[:, None] - eff, (d,), lw, lb, leps)
            if bool(m0.any()):
                en[j0:j1, 0] += dm[m0].square().sum(dim=(0, 2, 3)).double().cpu().numpy()
            if bool(m1.any()):
                en[j0:j1, 1] += dm[m1].square().sum(dim=(0, 2, 3)).double().cpu().numpy()
    t0 = max(float(en[:, 0].sum()), 1e-12)
    t1 = max(float(en[:, 1].sum()), 1e-12)
    return en[:, 0] / t0, en[:, 1] / t1


@torch.no_grad()
def _export_all_coords(
    encoder: f5.DirectFunctionEncoder,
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
) -> tuple[torch.Tensor, np.ndarray, dict]:
    """Export 64D unit-sphere coordinates for ALL N_l atoms on train_ctx U val_ctx (zero test_ds!)."""
    encoder.eval()
    dev = gh.device
    k = r.shape[0]
    d = r.shape[1]
    z_out = torch.zeros((k, 64), dtype=torch.float32)
    has_coord = np.zeros(k, dtype=bool)
    rng = np.random.default_rng(seed)

    groups: dict[int, list[tuple[int, np.ndarray]]] = {}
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
            # Sub-threshold nonzero atom (mainly rare B01 slots): pick top-m in-member nonzero images
            m_rows = np.flatnonzero(membership[env, a])
            if len(m_rows) == 0:
                exact_zero += 1
                continue
            with torch.no_grad():
                g_m = quick_gelu(F.linear(gh[torch.as_tensor(m_rows, device=dev)], r[a : a + 1], b[a : a + 1])).squeeze(-1)
                mag = g_m.abs().sum(dim=-1)
                top_k = min(max_context, len(m_rows))
                vals, locs = torch.topk(mag, k=top_k)
                valid_locs = locs[vals > 1e-8].cpu().numpy()
            if len(valid_locs) == 0:
                exact_zero += 1
                continue
            chosen = m_rows[valid_locs]
            # Deduplicate physical image IDs
            dedup, seen_i = [], set()
            for rr in chosen:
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
    x = (z_out[idx] - z_out[idx].mean(dim=0, keepdim=True)).double().numpy()
    ev = np.linalg.eigvalsh(x.T @ x)[::-1].clip(0.0)
    ev_n = ev / max(float(ev.sum()), 1e-30)
    pr = float(1.0 / max(float(ev_n @ ev_n), 1e-30))
    return z_out, has_coord, {
        "has_coord_count": int(has_coord.sum()),
        "total_atoms": int(k),
        "sub_thresh_nonzero_encoded": int(sub_thresh_fallback),
        "exact_zero_no_coord": int(exact_zero),
        "global_centered_pr_64d": round(pr, 3),
        "global_top6_energy": round(float(ev_n[:6].sum()), 4),
    }


def _cross_priv_twin_recovery(z: torch.Tensor, has_coord: np.ndarray, r: torch.Tensor, w: torch.Tensor, kind: np.ndarray) -> dict:
    ci = np.flatnonzero((kind == 1) & has_coord)
    mi = np.flatnonzero((kind == 2) & has_coord)
    if len(ci) == 0 or len(mi) == 0:
        return {"n_pairs": 0, "hit_param_cos_gt_0_95": 0, "rate": None}
    rn = F.normalize(r.detach().float(), dim=-1).cpu().numpy()
    wn = F.normalize(w.detach().float(), dim=-1).cpu().numpy()
    sim_p = 0.5 * (rn @ rn.T + wn @ wn.T)
    zf = z.float().numpy()
    sim_z = zf[np.ix_(ci, mi)] if False else (zf[ci] @ zf[mi].T)
    n_p = min(len(ci), len(mi))
    # Fast per-Cars 1-NN in MNIST-private pool
    nn_m = mi[np.argmax(sim_z, axis=1)]
    hits = int(sum(float(sim_p[c, m]) > 0.95 for c, m in zip(ci, nn_m)))
    return {"n_cars_priv": int(len(ci)), "n_mnist_priv": int(len(mi)), "cars_1nn_pcos_gt_0_95": hits, "rate": round(hits / max(len(ci), 1), 4)}


def _pick_layer_splits(parts: dict[str, Partition], kind: np.ndarray, context: int, seed: int) -> tuple[dict[str, np.ndarray], int]:
    """Select up to 2,048 F5 training atoms (832+832 priv + shared), gracefully handling lower B01 activity."""
    rng = np.random.default_rng(seed)
    tr_ctx = parts["train_ctx"]
    tr_qry = parts["train_qry"]
    ctx_eff = context
    for try_ctx, min_q in ((context, 4), (4, 2), (2, 2)):
        min_c = 2 * try_ctx
        groups = []
        ok_all = True
        for k_id, cap in ((0, 384), (1, 832), (2, 832)):
            pool = np.flatnonzero(kind == k_id)
            good = np.asarray([
                a for a in pool
                if active_image_count(tr_ctx, int(a)) >= min_c and active_image_count(tr_qry, int(a)) >= min_q
            ], dtype=np.int64)
            if len(good) < 16:
                ok_all = False
                break
            if len(good) > cap:
                good = rng.choice(good, cap, replace=False)
            groups.append(good)
        if ok_all:
            ctx_eff = try_ctx
            break
    else:
        raise RuntimeError("Insufficient active atoms in layer even at ctx=2")

    tr, va, un = [], [], []
    for good in groups:
        order = rng.permutation(good)
        nv = max(2, int(round(0.125 * len(order))))
        nu = max(2, int(round(0.125 * len(order))))
        va.extend(order[:nv].tolist())
        un.extend(order[nv : nv + nu].tolist())
        tr.extend(order[nv + nu :].tolist())
    return {
        "train": rng.permutation(np.asarray(tr, dtype=np.int64)),
        "val": rng.permutation(np.asarray(va, dtype=np.int64)),
        "unseen": rng.permutation(np.asarray(un, dtype=np.int64)),
    }, ctx_eff


def train_or_load_all12_f5_spaces(
    cap_pack: dict[str, Any],
    dictionary: ProgressiveSharedDictionary,
    out_dir: Path,
    device: torch.device,
    *,
    b10_trained_ckpt: str | None = None,
    epochs: int = 40,
    lr: float = 3e-5,
    context: int = 4,
    max_export_context: int = 16,
    threshold: float = 0.15,
    seed: int = 4042,
    resume: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reuse frozen B10 F5 Encoder and train B1..B9, B11, B12 once each (exact F5 rule)."""
    spheres_dir = out_dir / "spheres"
    spheres_dir.mkdir(parents=True, exist_ok=True)
    n_layers = len(dictionary.layers)
    tasks = ("cars", "mnist")
    layer_packs: list[dict[str, Any]] = []
    report_layers: dict[str, Any] = {}

    for ell in range(n_layers):
        label = f"B{ell+1:02d}"
        cache_path = spheres_dir / f"layer_{label}_sphere.pt"
        l_mod = dictionary.layers[ell]
        masks = np.stack([l_mod.mask_matrix[l_mod.task_id(t)].detach().bool().cpu().numpy() for t in tasks])
        kind = np.where(masks.all(0), 0, np.where(masks[0], 1, 2)).astype(np.int64)
        n_l = len(kind)
        r_cpu = l_mod.r.detach().float().cpu().contiguous()
        b_cpu = l_mod.b1.detach().float().reshape(-1).cpu().contiguous()
        w_cpu = l_mod.w.detach().float().cpu().contiguous()
        c_cpu = l_mod.c_matrix.detach().float().cpu().contiguous()

        if resume and cache_path.exists():
            saved = torch.load(cache_path, map_location="cpu", weights_only=False)
            if saved["z"].shape == (n_l, 64) and saved["m_cars"].shape == (n_l,):
                print(f"[stage1] {label}: resumed cached sphere ({cache_path.name}, PR={saved['diag']['export']['global_centered_pr_64d']})", flush=True)
                layer_packs.append({
                    "layer_idx": ell, "label": label, "r": r_cpu, "b": b_cpu, "w": w_cpu, "c_matrix": c_cpu,
                    "membership": masks, "kind": kind, "z": saved["z"], "has_coord": saved["has_coord"],
                    "m_cars": saved["m_cars"], "m_mnist": saved["m_mnist"], "diag": saved["diag"],
                })
                report_layers[label] = saved["diag"]
                continue

        t_l = time.time()
        parts = cap_pack["per_layer_parts"][ell]
        lw_cpu, lb_cpu, leps = cap_pack["probe_lns"][ell]
        lw, lb = lw_cpu.to(device), lb_cpu.to(device)
        r_d, b_d, w_d = r_cpu.to(device), b_cpu.to(device), w_cpu.to(device)

        gpu_parts = {sp: (parts[sp].h.to(device), parts[sp].full.to(device)) for sp in ("train_ctx", "train_qry", "val_ctx", "val_qry")}
        for sp in ("train_ctx", "train_qry", "val_ctx", "val_qry"):
            parts[sp].active = _screen_gpu(gpu_parts[sp][0], gpu_parts[sp][1], parts[sp].env, r_d, b_d, w_d, masks, lw, lb, leps, threshold)

        m_cars, m_mnist = _compute_masses(gpu_parts["train_ctx"][0], gpu_parts["train_ctx"][1], parts["train_ctx"].env, r_d, b_d, w_d, masks, lw, lb, leps)
        data = NativeData(parts, r_d, b_d, w_d, masks, np.arange(n_l, dtype=np.int64), kind, lw, lb, leps, threshold, {"layer": ell + 1})

        # Build coord_bank = train_ctx U val_ctx (384 unique train_ds physical images, zero test_ds!)
        gh_cb = torch.cat([gpu_parts["train_ctx"][0], gpu_parts["val_ctx"][0]], dim=0)
        gf_cb = torch.cat([gpu_parts["train_ctx"][1], gpu_parts["val_ctx"][1]], dim=0)
        env_cb = np.concatenate([parts["train_ctx"].env, parts["val_ctx"].env], axis=0)
        img_cb = np.concatenate([parts["train_ctx"].image, parts["val_ctx"].image], axis=0)
        act_cb = np.concatenate([parts["train_ctx"].active, parts["val_ctx"].active], axis=0)

        if ell == 9 and b10_trained_ckpt and Path(b10_trained_ckpt).exists():
            # Reuse verified frozen B10 F5 Encoder!
            enc = f5.DirectFunctionEncoder(d_model=768, tokens=197, key_dim=128, n_queries=8, set_width=256, sphere_dim=64, set_heads=8, delta_gain=32.0).to(device)
            enc.load_state_dict(torch.load(b10_trained_ckpt, map_location=device, weights_only=True)["state_dict"], strict=True)
            enc.eval()
            z_all, has_coord, exp_meta = _export_all_coords(enc, gh_cb, gf_cb, env_cb, img_cb, act_cb, r_d, b_d, w_d, masks, lw, lb, leps, max_export_context, seed + 1000 + ell)
            twin_rec = _cross_priv_twin_recovery(z_all, has_coord, r_cpu, w_cpu, kind)
            diag = {
                "source": "reused_frozen_f5_b10",
                "ckpt": b10_trained_ckpt,
                "export": exp_meta,
                "twin_1nn_recovery": twin_rec,
                "elapsed_s": round(time.time() - t_l, 2),
            }
            print(f"[stage1] {label}: REUSED frozen B10 F5 | PR={exp_meta['global_centered_pr_64d']} twin_1nn={twin_rec['rate']} ({time.time()-t_l:.1f}s)", flush=True)
        else:
            # Train exact F5 encoder once for this layer
            torch.manual_seed(seed + ell * 37)
            np.random.seed(seed + ell * 37)
            splits, ctx_eff = _pick_layer_splits(parts, kind, context, seed + 2 + ell * 13)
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
            vu0 = f5._eval_relation_metrics(z_vu0, za_vu0, zb_vu0, _align_df(df_vu, splits["val"], k_vu0), kind[k_vu0], 0.05)

            valid_anchors = np.flatnonzero(df_tr["valid_bidir"].any(axis=1))
            batch_anc = 24
            steps_ep = math.ceil(len(valid_anchors) / batch_anc)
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
                    vum = f5._eval_relation_metrics(zv, zav, zbv, _align_df(df_vu, splits["val"], kv), kind[kv], 0.05)
                    if vum["relation_loss"] < best_loss:
                        best_loss = float(vum["relation_loss"])
                        best_ep = ep
                        best_vu = vum
                        best_sd = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}

            enc.load_state_dict({k: v.to(device) for k, v in best_sd.items()}, strict=True)
            enc.eval()
            z_all, has_coord, exp_meta = _export_all_coords(enc, gh_cb, gf_cb, env_cb, img_cb, act_cb, r_d, b_d, w_d, masks, lw, lb, leps, max_export_context, seed + 1000 + ell)
            twin_rec = _cross_priv_twin_recovery(z_all, has_coord, r_cpu, w_cpu, kind)
            if exp_meta["global_centered_pr_64d"] < 10.0:
                raise RuntimeError(f"F5 encoder collapsed at {label}: PR={exp_meta['global_centered_pr_64d']}")
            atomic_torch_save(spheres_dir / f"layer_{label}_encoder.pt", {"state_dict": best_sd, "epoch": best_ep, "layer": label})
            diag = {
                "source": "trained_f5_once",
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
                "elapsed_s": round(time.time() - t_l, 2),
            }
            print(
                f"[stage1] {label}: ep={best_ep:2d}/{epochs} val_loss={vu0['relation_loss']:.4f}->{best_loss:.4f} "
                f"sp={vu0['all_pairs']['spearman_neg_dfunc']:+.3f}->{best_vu['all_pairs']['spearman_neg_dfunc']:+.3f} "
                f"PR={exp_meta['global_centered_pr_64d']:.1f} twin_1nn={twin_rec['rate']} ({time.time()-t_l:.1f}s)",
                flush=True,
            )

        atomic_torch_save(cache_path, {
            "z": z_all,
            "has_coord": has_coord,
            "m_cars": m_cars,
            "m_mnist": m_mnist,
            "diag": diag,
        })
        layer_packs.append({
            "layer_idx": ell, "label": label, "r": r_cpu, "b": b_cpu, "w": w_cpu, "c_matrix": c_cpu,
            "membership": masks, "kind": kind, "z": z_all, "has_coord": has_coord,
            "m_cars": m_cars, "m_mnist": m_mnist, "diag": diag,
        })
        report_layers[label] = diag

        # Free GPU tensors immediately
        for sp in ("train_ctx", "train_qry", "val_ctx", "val_qry"):
            parts[sp].active = None
        del gpu_parts, gh_cb, gf_cb, enc, r_d, b_d, w_d, lw, lb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "n_layers": n_layers,
        "total_atoms": int(sum(len(lp["kind"]) for lp in layer_packs)),
        "capture_elapsed_s": cap_pack["elapsed_s"],
        "physical_oracles": cap_pack["physical_oracles"],
        "layers": report_layers,
    }
    atomic_write_json(out_dir / "stage1_all12_report.json", summary)
    return layer_packs, summary
