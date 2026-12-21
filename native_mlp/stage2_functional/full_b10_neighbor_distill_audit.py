"""Final Encoder-phase diagnostic on the COMPLETE 5,504-atom Stage-1 B10 dictionary.

Single decisive question (ZERO Encoder retraining, ZERO new losses, ZERO edits to
existing F1-F5 / Clean-STL modules):
  In the complete 5,504-atom B10 shared dictionary (640 shared + 2,432 Cars-private
  + 2,432 MNIST-private), do spherical nearest neighbors from frozen Encoders
  (F5_trained, F5_step0, STL_step0, STL_trained) achieve lower real native RW
  merge/distillation error than endpoint-energy-matched random primitive pairs?
  And how much genuinely low-loss mergeable redundancy exists in the full pool?

Strict 3-way physical-image isolation (reconstructed verbatim from F5 splits.json):
  - coord_bank : val_ctx U val_qry U test_ctx (192 Cars + 192 MNIST = 384 unique
                 held-out physical images; 768 expert-env rows). Used ONLY to screen
                 real active views and extract coordinates for all 4 frozen Encoders.
  - fit_bank   : 64 Cars + 64 MNIST in-domain physical images from train_ctx. Used
                 ONLY to compute training intervention energies E_i^tr, construct
                 endpoint-energy-matched random controls, and fit native RW students.
  - eval_bank  : 64 Cars + 64 MNIST in-domain blind physical images from test_qry.
                 Used ONLY for blind post-LN & CLIP ViT-B/16 tail evaluation.

All pairing plans & exported 5,504-atom coordinates are saved BEFORE fitting any RW.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import direct_functional_f5 as f5
from . import direct_functional_stl as stl
from .core import Observation, ln_effect, native_effect, quick_gelu
from .data import NativeData, Partition, _capture, choose_rows


def _pair_type(ka: int, kb: int) -> str:
    s = tuple(sorted((int(ka), int(kb))))
    return {
        (0, 0): "shared_shared",
        (1, 1): "intra_cars",
        (2, 2): "intra_mnist",
        (1, 2): "cross_private",
        (0, 1): "shared_cars",
        (0, 2): "shared_mnist",
    }[s]


def _pair_type_counts(pairs: list[tuple[int, int]], kinds: np.ndarray) -> dict[str, int]:
    counts: dict[str, int] = {}
    for i, j in pairs:
        t = _pair_type(int(kinds[i]), int(kinds[j]))
        counts[t] = counts.get(t, 0) + 1
    return counts


def _union_mask_key(m0: np.ndarray, m1: np.ndarray) -> tuple[bool, bool]:
    return (bool(m0[0] or m1[0]), bool(m0[1] or m1[1]))


def _concat_partitions(parts: list[Partition]) -> Partition:
    return Partition(
        h=torch.cat([p.h for p in parts], dim=0),
        full=torch.cat([p.full for p in parts], dim=0),
        env=np.concatenate([p.env for p in parts], axis=0),
        image=np.concatenate([p.image for p in parts], axis=0),
        active=None,
    )


@torch.no_grad()
def screen_active_gpu(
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
    img_chunk: int = 16,
    atom_chunk: int = 128,
) -> np.ndarray:
    """Exact full-vector post-LN activation screening using GPU-resident partitions."""
    n_rows, _, d = gh.shape
    k = r.shape[0]
    out = np.zeros((n_rows, k), dtype=bool)
    lw_f, lb_f = lw.float(), lb.float()
    for i0 in range(0, n_rows, img_chunk):
        i1 = min(i0 + img_chunk, n_rows)
        h = gh[i0:i1].float()
        full = gfull[i0:i1].float()
        env_c = env[i0:i1]
        base = F.layer_norm(full, (d,), lw_f, lb_f, leps)
        for j0 in range(0, k, atom_chunk):
            j1 = min(j0 + atom_chunk, k)
            allowed = membership[env_c, j0:j1]
            if not allowed.any():
                continue
            gate = quick_gelu(F.linear(h, r[j0:j1], b[j0:j1]))  # [Ic, T, Ac]
            eff = gate.transpose(1, 2)[..., None] * w[None, j0:j1, None, :]
            bg = full[:, None] - eff
            dm = base[:, None] - F.layer_norm(bg, (d,), lw_f, lb_f, leps)
            norms = dm.flatten(-2).norm(dim=-1).cpu().numpy()
            out[i0:i1, j0:j1] = (norms >= threshold) & allowed
    return out


@torch.no_grad()
def compute_per_atom_energies(
    gh: torch.Tensor,
    gfull: torch.Tensor,
    env: torch.Tensor,
    r: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    membership: np.ndarray,
    lw: torch.Tensor,
    lb: torch.Tensor,
    leps: float,
    atom_chunk: int = 32,
) -> np.ndarray:
    """Compute exact per-atom post-LN intervention energy [K, 2] on a GPU-resident bank."""
    n_rows, _, d = gh.shape
    k = r.shape[0]
    lw_f, lb_f = lw.float(), lb.float()
    ln_full = F.layer_norm(gfull.float(), (d,), lw_f, lb_f, leps)
    env_t = torch.as_tensor(env, dtype=torch.long, device=gh.device)
    e_masks = [env_t == 0, env_t == 1]
    out = np.zeros((k, 2), dtype=np.float64)
    # Process image slices if large so peak VRAM stays low
    img_chunk = 32 if n_rows > 64 else n_rows
    for i0 in range(0, n_rows, img_chunk):
        i1 = min(i0 + img_chunk, n_rows)
        h_c = gh[i0:i1].float()
        f_c = gfull[i0:i1].float()
        ln_c = ln_full[i0:i1]
        ec = env[i0:i1]
        m0 = torch.as_tensor(ec == 0, device=gh.device)
        m1 = torch.as_tensor(ec == 1, device=gh.device)
        for j0 in range(0, k, atom_chunk):
            j1 = min(j0 + atom_chunk, k)
            allowed = torch.as_tensor(membership[ec, j0:j1], dtype=torch.float32, device=gh.device)
            if float(allowed.sum().item()) == 0.0:
                continue
            gate = quick_gelu(F.linear(h_c, r[j0:j1], b[j0:j1])).transpose(1, 2)  # [Ic, Ac, T]
            gate = gate * allowed[:, :, None]
            eff = gate[..., None] * w[None, j0:j1, None, :]
            dm = ln_c[:, None] - F.layer_norm(f_c[:, None] - eff, (d,), lw_f, lb_f, leps)
            if bool(m0.any()):
                out[j0:j1, 0] += dm[m0].square().sum(dim=(0, 2, 3)).double().cpu().numpy()
            if bool(m1.any()):
                out[j0:j1, 1] += dm[m1].square().sum(dim=(0, 2, 3)).double().cpu().numpy()
    del e_masks
    return out


def build_full_b10_native_data(args, ref_splits: dict, device: torch.device) -> NativeData:
    """Load ALL 5,504 B10 atoms and reconstruct EXACT physical image records from F5 splits.json."""
    from ..common.model_io import get_vision_encoder_layers, load_frozen_base_bundle, load_hf_task_splits
    from ..config import native_mlp_default_config
    from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    if args.dictionary_ckpt:
        cfg.stage2.dictionary_ckpt = str(args.dictionary_ckpt)
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    ref_prov = ref_splits["provenance"]
    tasks = tuple(ref_prov["tasks"])
    if tasks != ("cars", "mnist"):
        raise RuntimeError(f"Expected ('cars', 'mnist'), got {tasks}")
    if Path(str(ckpt)).resolve() != Path(ref_prov["dictionary_ckpt"]).resolve():
        raise RuntimeError(f"Dictionary checkpoint mismatch: {ckpt} vs {ref_prov['dictionary_ckpt']}")
    if int(args.layer) != int(ref_prov["layer"]):
        raise RuntimeError(f"Layer mismatch: {args.layer} vs {ref_prov['layer']}")

    print(f"[capture] Stage-1 checkpoint: {ckpt} (layer={args.layer}, ALL B10 atoms)", flush=True)
    bundle = load_frozen_base_bundle(cfg, list(tasks), device=device)
    vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location=device)
    dictionary = dictionary.to(device=device, dtype=torch.float32).requires_grad_(False).eval()

    l = dictionary.layers[args.layer - 1]
    masks_all = np.stack([l.mask_matrix[l.task_id(t)].detach().bool().cpu().numpy() for t in tasks])
    g_shared = np.flatnonzero(masks_all.all(0))
    g_cars = np.flatnonzero(masks_all[0] & ~masks_all[1])
    g_mnist = np.flatnonzero(masks_all[1] & ~masks_all[0])
    chosen = [g_shared, g_cars, g_mnist]
    atoms = np.concatenate(chosen).astype(np.int64)
    kind = np.concatenate([np.full(len(a), k, dtype=np.int64) for k, a in enumerate(chosen)])
    print(
        f"[dictionary] total={len(atoms)} (shared={len(g_shared)}, cars_priv={len(g_cars)}, mnist_priv={len(g_mnist)})",
        flush=True,
    )
    if len(atoms) != 5504:
        raise RuntimeError(f"Expected 5,504 B10 atoms, got {len(atoms)}")
    if len(np.unique(atoms)) != len(atoms):
        raise RuntimeError("Duplicate global atom IDs in Stage-1 dictionary")

    ix = torch.from_numpy(atoms).to(device)
    r, b, w = (v.detach().index_select(0, ix).float().contiguous() for v in (l.r, l.b1, l.w))
    b = b.reshape(-1)
    probe_ln = get_vision_encoder_layers(vision)[args.layer].layer_norm1
    lw = probe_ln.weight.detach().float().clone()
    lb = probe_ln.bias.detach().float().clone()
    leps = float(probe_ln.eps)

    ds_map = {}
    for task in tasks:
        tr_ds, te_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        ds_map[task] = {"train": tr_ds, "test": te_ds}

    ref_recs = ref_prov["physical_image_records"]
    split_order = ("train", "val_ctx", "val_qry", "test_ctx", "test_qry")
    pixels = {}
    image_records = {}
    raw_ids = {}
    offset = 0
    for split in split_order:
        recs = ref_recs[split]
        # Verify expected task ordering (all cars then all mnist, matching F5 capture)
        image_records[split] = [(str(t), str(sp), int(i)) for t, sp, i in recs]
        pixels[split] = torch.stack([ds_map[t][sp][int(i)][0] for t, sp, i in image_records[split]], dim=0)
        raw_ids[split] = np.arange(offset, offset + len(recs), dtype=np.int64)
        offset += len(recs)
    # Verify exact match to F5 reference provenance
    if json.loads(json.dumps(image_records)) != ref_recs:
        raise RuntimeError("Reconstructed physical_image_records differ from reference splits.json")
    records_flat = [tuple(v) for rows in image_records.values() for v in rows]
    assert len(records_flat) == len(set(records_flat)), "raw physical-image split overlap"

    captures = {s: [] for s in split_order}
    physical_oracle = []
    threshold = float(ref_splits["threshold"])
    for env_id, task in enumerate(tasks):
        with dictionary.bind_to_vision_model(vision, task) as expert:
            expert.eval()
            ln_e = get_vision_encoder_layers(expert)[args.layer].layer_norm1
            if not (
                torch.equal(ln_e.weight.float(), lw)
                and torch.equal(ln_e.bias.float(), lb)
                and float(ln_e.eps) == leps
            ):
                raise RuntimeError("probe LN differs across experts")
            for split in split_order:
                px = pixels[split]
                print(f"[capture] {task} / {split}: {len(px)} physical pictures", flush=True)
                captures[split].append(
                    _capture(expert, px, device, args.layer - 1, get_vision_encoder_layers, args.capture_batch)
                )
            # Physical zero-write forward ablation oracle (1 shared + 1 private atom per expert)
            h0, full0 = captures["train"][-1]
            for g in (0, env_id + 1):
                cands = np.flatnonzero(kind == g)
                pos = int(cands[0])
                gid = int(atoms[pos])
                mags = []
                for hs, bs in zip(h0.split(16), full0.split(16)):
                    hs, bs = hs.to(device), bs.to(device)
                    e = native_effect(hs, r[pos : pos + 1].expand(len(hs), -1), b[pos : pos + 1].expand(len(hs)), w[pos : pos + 1].expand(len(hs), -1))
                    dm = F.layer_norm(bs, (bs.shape[-1],), lw, lb, leps) - F.layer_norm(bs - e, (bs.shape[-1],), lw, lb, leps)
                    mags.extend(dm.flatten(1).norm(dim=1).cpu().tolist())
                mags_a = np.asarray(mags)
                elig = np.flatnonzero(mags_a >= threshold)
                if len(elig):
                    ordered = elig[np.argsort(mags_a[elig])]
                    take = ordered[np.linspace(0, len(ordered) - 1, min(4, len(ordered))).round().astype(int)]
                else:
                    take = np.arange(min(4, len(h0)), dtype=np.int64)
                saved = l.w[gid].detach().clone()
                try:
                    with torch.no_grad():
                        l.w[gid].zero_()
                    h_wo, full_wo = _capture(
                        expert, pixels["train"][take], device, args.layer - 1, get_vision_encoder_layers, args.capture_batch
                    )
                finally:
                    with torch.no_grad():
                        l.w[gid].copy_(saved)
                ht, bt = h0[take].to(device), full0[take].to(device)
                e = native_effect(ht, r[pos : pos + 1].expand(len(take), -1), b[pos : pos + 1].expand(len(take)), w[pos : pos + 1].expand(len(take), -1))
                expected = F.layer_norm(bt, (bt.shape[-1],), lw, lb, leps) - F.layer_norm(bt - e, (bt.shape[-1],), lw, lb, leps)
                actual = F.layer_norm(bt, (bt.shape[-1],), lw, lb, leps) - F.layer_norm(full_wo.to(device), (bt.shape[-1],), lw, lb, leps)
                en = expected.flatten(1).square().sum(1)
                ok = en >= threshold ** 2
                m = {
                    "environment": task,
                    "atom_id": gid,
                    "n_images": int(len(take)),
                    "active_count": int(ok.sum().item()),
                    "input_max_abs_error": float((h0[take] - h_wo).abs().max().item()),
                    "delta_max_abs_error": float((actual - expected).abs().max().item()),
                    "active_max_relative_squared_error": float(((actual - expected).flatten(1).square().sum(1)[ok] / en[ok]).max().item()) if bool(ok.any()) else None,
                }
                physical_oracle.append(m)
                if m["input_max_abs_error"] > 1e-4 or m["delta_max_abs_error"] > 2e-3 or (
                    m["active_max_relative_squared_error"] is not None and m["active_max_relative_squared_error"] > 1e-3
                ):
                    raise RuntimeError(f"Physical zero-write forward oracle failed: {m}")

    parts = {}
    for split in split_order:
        parts[split] = Partition(
            torch.cat([v[0] for v in captures[split]], dim=0),
            torch.cat([v[1] for v in captures[split]], dim=0),
            np.repeat(np.arange(2), len(raw_ids[split])),
            np.tile(raw_ids[split], 2),
        )
        if tuple(parts[split].h.shape[-2:]) != (197, 768):
            raise RuntimeError("CLIP ViT-B/16 197x768 contract violated")

    del pixels, captures, vision, dictionary, bundle, ds_map
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return NativeData(
        parts=parts,
        r=r,
        b=b,
        w=w,
        membership=masks_all[:, atoms],
        atom_ids=atoms,
        kind=kind,
        ln_weight=lw,
        ln_bias=lb,
        ln_eps=leps,
        threshold=threshold,
        provenance={
            "dictionary_ckpt": str(ckpt),
            "layer": int(args.layer),
            "tasks": list(tasks),
            "physical_image_records": image_records,
            "physical_forward_ablation_oracle": physical_oracle,
            "reference_splits_source": str(args.reference_splits),
        },
    )


@torch.no_grad()
def encode_all_frozen_on_shared_plan(
    encoders: dict[str, tuple[str, nn.Module]],
    data: NativeData,
    part_name: str,
    gh: torch.Tensor,
    gfull: torch.Tensor,
    max_context: int,
    seed: int,
    batch_size: int = 32,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Feed the EXACT SAME real active (atom, rows) from coord_bank to every frozen Encoder.

    - Encodes all atoms with active_image_count >= 1 using m = min(max_context, c_act)
      distinct genuinely active physical images (zero padding, zero repeated images).
    - Groups atoms by m solely for vectorized attention; restores exact atom index order.
    - Also computes 2-view repeatability on atoms with c_act >= 4 (two disjoint halves
      of length min(max_context // 2, c_act // 2)).
    """
    p = data.parts[part_name]
    k = len(data.r)
    dev = data.device
    lw_f, lb_f = data.ln_weight.float(), data.ln_bias.float()
    d = data.r.shape[-1]

    counts = np.asarray([len(np.unique(p.image[np.flatnonzero(p.active[:, a])])) for a in range(k)], dtype=np.int64)
    rng = np.random.default_rng(seed)

    # Build ONE shared view plan keyed by exact length m
    groups: dict[int, list[tuple[int, np.ndarray]]] = {}
    for a in range(k):
        if counts[a] >= 1:
            m = int(min(max_context, counts[a]))
            rows = choose_rows(p, a, m, rng)
            assert len(np.unique(p.image[rows])) == m
            groups.setdefault(m, []).append((a, rows))

    coords = {name: torch.zeros((k, 64), dtype=torch.float32) for name in encoders}
    for _, enc in encoders.values():
        enc.eval()

    def _run_batch(atom_arr: np.ndarray, row_mat: np.ndarray) -> dict[str, torch.Tensor]:
        n_b, c_b = row_mat.shape
        rid = torch.as_tensor(row_mat.reshape(-1), dtype=torch.long, device=dev)
        aid = torch.as_tensor(np.repeat(atom_arr, c_b), dtype=torch.long, device=dev)
        if not data.membership[p.env[row_mat.reshape(-1)], np.repeat(atom_arr, c_b)].all():
            raise RuntimeError("Attempted coordinate encoding on non-member atom")
        if not p.active[row_mat.reshape(-1), np.repeat(atom_arr, c_b)].all():
            raise RuntimeError("Attempted coordinate encoding on silent image")
        h = gh.index_select(0, rid).float()
        full = gfull.index_select(0, rid).float()
        eff = native_effect(h, data.r[aid], data.b[aid], data.w[aid])
        bg = full - eff
        before = F.layer_norm(bg, (d,), lw_f, lb_f, data.ln_eps)
        after = F.layer_norm(full, (d,), lw_f, lb_f, data.ln_eps)
        delta = after - before
        shape = (n_b, c_b, h.shape[1], d)
        obs_f5 = Observation(h.reshape(shape), bg.reshape(shape), delta.reshape(shape))
        pair_stl = stl.InterventionPair(h.reshape(shape), before.reshape(shape), after.reshape(shape))
        out_b = {}
        for name, (kind_enc, enc) in encoders.items():
            z = enc(obs_f5) if kind_enc == "f5" else enc(pair_stl)
            if not torch.isfinite(z).all():
                raise RuntimeError(f"Non-finite coordinate from {name}")
            if not torch.allclose(z.norm(dim=-1), torch.ones_like(z[:, 0]), atol=1e-4):
                raise RuntimeError(f"Non-unit coordinate from {name}")
            out_b[name] = z.cpu()
        return out_b

    t0 = time.time()
    n_enc = int((counts >= 1).sum())
    done = 0
    for m, items in sorted(groups.items()):
        # Choose batch size so batch * m stays memory-bounded
        bsz = max(2, min(batch_size, max(2, 512 // m)))
        for s in range(0, len(items), bsz):
            sub = items[s : s + bsz]
            a_arr = np.asarray([x[0] for x in sub], dtype=np.int64)
            r_mat = np.stack([x[1] for x in sub], axis=0)
            res = _run_batch(a_arr, r_mat)
            for name, zc in res.items():
                coords[name][a_arr] = zc
            done += len(sub)
        if m in (1, 4, 8, 16) or done == n_enc:
            print(f"  [encode] m={m:2d}: {len(items):4d} atoms (progress {done}/{n_enc}, {time.time()-t0:.1f}s)", flush=True)

    # 2-view repeatability check on up to 512 atoms with c_act >= 4 (matched disjoint views)
    rep_pool = np.flatnonzero(counts >= 4)
    rng_r = np.random.default_rng(seed + 17)
    rep_atoms = np.sort(rng_r.choice(rep_pool, min(512, len(rep_pool)), replace=False)) if len(rep_pool) >= 8 else np.array([], dtype=np.int64)
    rep_stats = {}
    if len(rep_atoms) >= 8:
        v_groups: dict[int, list[tuple[int, np.ndarray]]] = {}
        for pos_i, a in enumerate(rep_atoms):
            c_v = int(min(max_context // 2, counts[a] // 2))
            rows = choose_rows(p, int(a), 2 * c_v, rng_r)
            v_groups.setdefault(c_v, []).append((pos_i, int(a), rows))
        va = {name: torch.zeros((len(rep_atoms), 64)) for name in encoders}
        vb = {name: torch.zeros((len(rep_atoms), 64)) for name in encoders}
        for c_v, items in sorted(v_groups.items()):
            bsz = max(2, min(batch_size, max(2, 512 // c_v)))
            for s in range(0, len(items), bsz):
                sub = items[s : s + bsz]
                p_idx = np.asarray([x[0] for x in sub], dtype=np.int64)
                a_arr = np.asarray([x[1] for x in sub], dtype=np.int64)
                r_mat = np.stack([x[2] for x in sub], axis=0)
                ra = _run_batch(a_arr, r_mat[:, :c_v])
                rb = _run_batch(a_arr, r_mat[:, c_v:])
                for name in encoders:
                    va[name][p_idx] = ra[name]
                    vb[name][p_idx] = rb[name]
        for name in encoders:
            a_t, b_t = va[name].to(dev), vb[name].to(dev)
            z_t = coords[name][rep_atoms].to(dev)
            vd = stl.view_diagnostics(a_t, b_t, z_t)
            rep_stats[name] = {
                "n_atoms": int(vd["n"]),
                "view_cos": round(float(vd["view_cos"]), 5),
                "strict_same_atom_top1": round(float(vd["strict_same_atom_top1"]), 5),
                "centered_pr": round(float(vd["centered_pr"]), 3),
                "coord_cos_median": vd["coord_cos"]["median"],
            }

    # Global participation rank & cosine stats across ALL >=2-active atoms
    idx2 = np.flatnonzero(counts >= 2)
    global_stats = {}
    for name in encoders:
        z2 = coords[name][idx2].float()
        sim = (z2 @ z2.T).numpy()
        # Sample spectrum on exact covariance X^T X (64x64, exact & instant!)
        x = (z2 - z2.mean(dim=0, keepdim=True)).double().numpy()
        cov = x.T @ x
        ev = np.linalg.eigvalsh(cov)[::-1].clip(0.0)
        ev_n = ev / max(float(ev.sum()), 1e-30)
        pr = float(1.0 / max(float(ev_n @ ev_n), 1e-30))
        top6 = float(ev_n[:6].sum())
        tri = sim[np.triu_indices(len(idx2), 1)]
        global_stats[name] = {
            "n_atoms_ge2": int(len(idx2)),
            "centered_pr_64d": round(pr, 3),
            "top6_energy": round(top6, 4),
            "cos_mean": round(float(tri.mean()), 5),
            "cos_median": round(float(np.median(tri)), 5),
            "cos_q90": round(float(np.quantile(tri, 0.90)), 5),
            "cos_q99": round(float(np.quantile(tri, 0.99)), 5),
            "cos_max": round(float(tri.max()), 5),
            "pairs_cos_gt_0_9": int((tri > 0.9).sum()),
            "repeatability_ge4_subset": rep_stats.get(name, {}),
        }

    meta = {
        "coord_bank_rows": int(len(p.env)),
        "coord_bank_unique_physical_images": int(len(np.unique(p.image))),
        "active_count_histogram": {
            "0": int((counts == 0).sum()),
            "1": int((counts == 1).sum()),
            "2_to_3": int(((counts >= 2) & (counts <= 3)).sum()),
            "4_to_7": int(((counts >= 4) & (counts <= 7)).sum()),
            "8_to_15": int(((counts >= 8) & (counts <= 15)).sum()),
            "16_plus": int((counts >= 16).sum()),
        },
        "global_encoder_stats": global_stats,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return coords, meta


def greedy_disjoint_top_pairs(
    sim: np.ndarray,
    pool_idx: np.ndarray,
    n_pairs: int,
    *,
    cross_only_kinds: np.ndarray | None = None,
) -> list[tuple[int, int, float]]:
    """Select EXACTLY `n_pairs` disjoint pairs (global_i < global_j) in descending score order.

    Returns list of (i, j, score) using indices into `sim` (same index space as data.atom_ids).
    Because pairs are chosen greedily in strictly descending order, prefixes [:50], [:150], [:300]
    are automatically nested Top-50 ⊂ Top-150 ⊂ Top-300 disjoint matchings!
    """
    sub_sim = sim[np.ix_(pool_idx, pool_idx)].astype(np.float64, copy=False)
    np_n = len(pool_idx)
    if n_pairs > np_n // 2:
        raise ValueError(f"Requested {n_pairs} disjoint pairs from pool of size {np_n}")
    if cross_only_kinds is not None:
        k_sub = cross_only_kinds[pool_idx]
        c_idx = np.flatnonzero(k_sub == 1)
        m_idx = np.flatnonzero(k_sub == 2)
        if n_pairs > min(len(c_idx), len(m_idx)):
            raise ValueError(f"Requested {n_pairs} cross-private pairs, max={min(len(c_idx), len(m_idx))}")
        vals = sub_sim[np.ix_(c_idx, m_idx)].ravel()
        # Sort descending using deterministic mergesort on (-vals)
        order = np.argsort(-vals, kind="mergesort")
        nm = len(m_idx)
        used = np.zeros(np_n, dtype=bool)
        out: list[tuple[int, int, float]] = []
        for idx in order:
            ri = int(idx // nm)
            ci = int(idx % nm)
            li = int(c_idx[ri])
            lj = int(m_idx[ci])
            if used[li] or used[lj]:
                continue
            used[li] = True
            used[lj] = True
            gi, gj = int(pool_idx[li]), int(pool_idx[lj])
            if gi > gj:
                gi, gj = gj, gi
            out.append((gi, gj, float(vals[idx])))
            if len(out) == n_pairs:
                return out
        raise RuntimeError("Failed to fill requested cross-private pairs")

    # Fast exact top-K scan on upper triangle: find threshold so we only sort top candidate edges
    iu, ju = np.triu_indices(np_n, 1)
    vals = sub_sim[iu, ju]
    # Keep up to max(200_000, 100 * n_pairs) highest edges first; widen only if needed
    cap = min(len(vals), max(250_000, 200 * n_pairs))
    while True:
        if cap < len(vals):
            part = np.argpartition(-vals, cap - 1)[:cap]
            order = part[np.argsort(-vals[part], kind="mergesort")]
        else:
            order = np.argsort(-vals, kind="mergesort")
        used = np.zeros(np_n, dtype=bool)
        out = []
        for idx in order:
            li = int(iu[idx])
            lj = int(ju[idx])
            if used[li] or used[lj]:
                continue
            used[li] = True
            used[lj] = True
            gi, gj = int(pool_idx[li]), int(pool_idx[lj])
            if gi > gj:
                gi, gj = gj, gi
            out.append((gi, gj, float(vals[idx])))
            if len(out) == n_pairs:
                return out
        if cap >= len(vals):
            raise RuntimeError("Exhausted all pairs before filling greedy disjoint matching")
        cap = min(len(vals), cap * 4)


def sample_energy_matched_random_pairs(
    target_pairs: list[tuple[int, int]],
    pool_idx: np.ndarray,
    log_energy: np.ndarray,
    kinds: np.ndarray,
    *,
    match_kind: bool,
    seed: int,
    band_k: int = 24,
) -> list[tuple[int, int]]:
    """Construct disjoint random pairs matching target training endpoint log-energies (and optionally kind).

    Strictly preserves prefix ordering (so Top-50/150/300 random prefixes match the
    exact energy profile of the corresponding target Top-50/150/300 prefix!).
    Never peeks at eval_bank!
    """
    rng = np.random.default_rng(seed)
    avail = np.asarray(pool_idx, dtype=np.int64).tolist()
    avail_set = set(avail)
    by_kind: dict[int, set[int]] = {0: set(), 1: set(), 2: set()}
    for u in avail:
        by_kind[int(kinds[u])].add(int(u))

    def _pick_close(target_le: float, target_kind: int | None, forbid: set[int]) -> int:
        cands = by_kind[target_kind] if target_kind is not None else avail_set
        arr = np.asarray([u for u in cands if u not in forbid], dtype=np.int64)
        if len(arr) == 0:
            raise RuntimeError(f"No available atoms for energy-matched pick (kind={target_kind})")
        diffs = np.abs(log_energy[arr] - target_le)
        k_use = min(band_k, len(arr))
        if k_use < len(arr):
            top = np.argpartition(diffs, k_use - 1)[:k_use]
            pick = int(arr[int(rng.choice(top))])
        else:
            pick = int(rng.choice(arr))
        return pick

    out: list[tuple[int, int]] = []
    for i, j in target_pairs:
        # Randomize which endpoint is picked first
        if rng.random() < 0.5:
            ea, eb = int(i), int(j)
        else:
            ea, eb = int(j), int(i)
        ka = int(kinds[ea]) if match_kind else None
        kb = int(kinds[eb]) if match_kind else None
        u = _pick_close(float(log_energy[ea]), ka, set())
        # Avoid exact original pair (i, j) whenever possible
        forbid_v = {u}
        target_len = len(by_kind[kb]) if kb is not None else len(avail_set)
        if u == ea and target_len > 2:
            forbid_v.add(eb)
        elif u == eb and target_len > 2:
            forbid_v.add(ea)
        v = _pick_close(float(log_energy[eb]), kb, forbid_v)
        avail_set.remove(u)
        avail_set.remove(v)
        by_kind[int(kinds[u])].remove(u)
        by_kind[int(kinds[v])].remove(v)
        a, b = (u, v) if u < v else (v, u)
        out.append((a, b))
    return out


def _fit_union_mask_bucket(
    h_sub: torch.Tensor,
    full_sub: torch.Tensor,
    env_sub: torch.Tensor,
    r_t: torch.Tensor,
    b_t: torch.Tensor,
    w_t: torch.Tensor,
    mask_t: torch.Tensor,
    pairs: list[tuple[int, int]],
    active_envs: tuple[int, ...],
    lw: torch.Tensor,
    lb: torch.Tensor,
    leps: float,
    *,
    steps: int = 400,
    lr: float = 1e-3,
    chunk_size: int = 16,
    seed: int = 4042,
    log_prefix: str = "",
) -> dict:
    """Fast EXACT rank-1 post-LN optimizer for pairs sharing the same union expert mask.

    Runs strictly on `active_envs` (so intra-Cars/intra-MNIST slots touch half the
    tokens, 2x faster & half VRAM, and are never penalized on experts where they are
    masked off!). For active_envs == (0, 1) this is algebraically identical to
    f5._fit_student_groups_rank1 (using per-pair active-env energy normalization so
    every pair receives well-scaled Adam updates independent of giant-atom scale).
    """
    dev = h_sub.device
    s_n, t_n, d = h_sub.shape
    nt = s_n * t_n
    inv_d = 1.0 / float(d)
    n_g = len(pairs)
    lw_f, lb_f = lw.float(), lb.float()
    h_f = h_sub.float().reshape(nt, d)
    full_f = full_sub.float().reshape(nt, d)
    env_l = env_sub.long()
    ln_full_f = F.layer_norm(full_sub.float(), (d,), lw_f, lb_f, leps).reshape(nt, d)
    env_tok_masks = {e: (env_l == e).repeat_interleave(t_n) for e in active_envs}

    r_out = torch.empty((n_g, d), device=dev, dtype=torch.float32)
    b_out = torch.empty((n_g,), device=dev, dtype=torch.float32)
    w_out = torch.empty((n_g, d), device=dev, dtype=torch.float32)
    loss_starts = np.zeros(n_g, dtype=np.float64)
    loss_lasts = np.zeros(n_g, dtype=np.float64)

    t0 = time.time()
    n_chunks = math.ceil(n_g / chunk_size)
    for ci, c0 in enumerate(range(0, n_g, chunk_size)):
        c1 = min(c0 + chunk_size, n_g)
        sub = pairs[c0:c1]
        mc = len(sub)
        ia = torch.tensor([p[0] for p in sub], dtype=torch.long, device=dev)
        ib = torch.tensor([p[1] for p in sub], dtype=torch.long, device=dev)

        with torch.no_grad():
            ga = quick_gelu(torch.matmul(h_f, r_t[ia].T).T + b_t[ia, None])  # [mc, nt]
            gb = quick_gelu(torch.matmul(h_f, r_t[ib].T).T + b_t[ib, None])  # [mc, nt]
            ma = mask_t[env_l][:, ia].T.float().repeat_interleave(t_n, dim=1)  # [mc, nt]
            mb = mask_t[env_l][:, ib].T.float().repeat_interleave(t_n, dim=1)  # [mc, nt]
            ga = ga * ma
            gb = gb * mb
            pair_t = ga[:, :, None] * w_t[ia, None, :] + gb[:, :, None] * w_t[ib, None, :]
            bg_m = full_f[None] - pair_t
            d_tgt_m = ln_full_f[None] - F.layer_norm(bg_m, (d,), lw_f, lb_f, leps)
            mu_b = bg_m.mean(dim=-1, keepdim=True)
            c_m = bg_m - mu_b
            vb = c_m.square().mean(dim=-1) + leps
            sb = torch.rsqrt(vb).double()
            vb_64 = vb.double()
            u1_m = lw_f[None, None, :] * c_m
            g11 = u1_m.square().sum(dim=-1).double()
            p1 = (u1_m * d_tgt_m).sum(dim=-1).double()
            dtgt_sq = d_tgt_m.square().sum(dim=-1).double()
            del bg_m, ma, mb, ga, gb

            # Own-pair per-env weighting (balanced across active environments with positive energy)
            env_w = torch.zeros((mc, nt), device=dev, dtype=torch.float64)
            for mi in range(mc):
                e_en = {e: float(dtgt_sq[mi, env_tok_masks[e]].sum().item()) for e in active_envs}
                pos_es = [e for e in active_envs if e_en[e] > 1e-12]
                if pos_es:
                    inv_p = 1.0 / float(len(pos_es))
                    for e in pos_es:
                        env_w[mi, env_tok_masks[e]] = inv_p / e_en[e]
                else:
                    env_w[mi] = 1.0 / float(nt)

            r_init = 0.5 * (r_t[ia] + r_t[ib])
            b_init = 0.5 * (b_t[ia] + b_t[ib])
            g_init = quick_gelu(torch.matmul(h_f[None], r_init[:, :, None]).squeeze(-1) + b_init[:, None])
            w_init = torch.einsum("mn,mnd->md", g_init, pair_t) / g_init.square().sum(dim=1)[:, None].clamp_min(1e-12)
            del pair_t, g_init

        r_s = nn.Parameter(r_init.clone())
        b_s = nn.Parameter(b_init.clone())
        w_s = nn.Parameter(w_init.clone())
        opt = torch.optim.Adam([r_s, b_s, w_s], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

        for step_i in range(steps):
            opt.zero_grad(set_to_none=True)
            a_s = quick_gelu(torch.matmul(h_f, r_s.T).T + b_s[:, None])
            wc = w_s - w_s.mean(dim=-1, keepdim=True)
            vc = lw_f[None, :] * wc
            c_dot_w = torch.bmm(c_m, wc[:, :, None]).squeeze(-1)
            g12 = torch.bmm(u1_m, vc[:, :, None]).squeeze(-1)
            p2 = torch.bmm(d_tgt_m, vc[:, :, None]).squeeze(-1)

            a_64 = a_s.double()
            wc_sq_64 = wc.square().sum(dim=-1).double()[:, None]
            g22_64 = vc.square().sum(dim=-1).double()[:, None]
            delta_var = inv_d * (2.0 * a_64 * c_dot_w.double() + a_64.square() * wc_sq_64)
            vb_new = (vb_64 + delta_var).clamp_min(leps * 0.01)
            s_new = torch.rsqrt(vb_new)
            ds = -delta_var * (sb * s_new).square() / (sb + s_new)
            sa = s_new * a_64
            db_sq_tok = ds.square() * g11 + 2.0 * ds * sa * g12.double() + sa.square() * g22_64
            dot_tok = ds * p1 + sa * p2.double()
            tok_err = (db_sq_tok - 2.0 * dot_tok + dtgt_sq).clamp_min(0.0)
            per_g_loss = (tok_err * env_w).sum(dim=1)
            if step_i == 0:
                loss_starts[c0:c1] = per_g_loss.detach().cpu().numpy()
            if step_i == steps - 1:
                loss_lasts[c0:c1] = per_g_loss.detach().cpu().numpy()
            per_g_loss.sum().backward()
            gn_sq = r_s.grad.square().sum(dim=-1) + b_s.grad.square() + w_s.grad.square().sum(dim=-1)
            gs = (5.0 / (gn_sq.sqrt() + 1e-6)).clamp_max(1.0)
            r_s.grad.mul_(gs[:, None])
            b_s.grad.mul_(gs)
            w_s.grad.mul_(gs[:, None])
            opt.step()
            sched.step()

        r_out[c0:c1] = r_s.detach()
        b_out[c0:c1] = b_s.detach()
        w_out[c0:c1] = w_s.detach()
        del c_m, u1_m, d_tgt_m, vb_64, sb, g11, p1, dtgt_sq, env_w
        if log_prefix and ((ci + 1) % 25 == 0 or (ci + 1) == n_chunks):
            print(f"  [fit:{log_prefix}] chunk {ci+1}/{n_chunks} ({c1}/{n_g} pairs, {time.time()-t0:.1f}s)", flush=True)

    return {"r": r_out, "b": b_out, "w": w_out, "loss_start": loss_starts, "loss_last": loss_lasts}


def fit_union_mask_rank1_students(
    h_tr: torch.Tensor,
    full_tr: torch.Tensor,
    env_tr: torch.Tensor,
    r_t: torch.Tensor,
    b_t: torch.Tensor,
    w_t: torch.Tensor,
    membership: np.ndarray,
    unique_pairs: list[tuple[int, int]],
    lw: torch.Tensor,
    lb: torch.Tensor,
    leps: float,
    *,
    steps: int = 400,
    lr: float = 1e-3,
    chunk_size: int = 16,
    seed: int = 4042,
) -> dict:
    """Bucket pairs by union expert mask ([1,0], [0,1], [1,1]) and fit each unique pair ONCE."""
    dev = h_tr.device
    d = h_tr.shape[-1]
    n_p = len(unique_pairs)
    mask_t = torch.as_tensor(membership, dtype=torch.bool, device=dev)
    r_all = torch.empty((n_p, d), device=dev, dtype=torch.float32)
    b_all = torch.empty((n_p,), device=dev, dtype=torch.float32)
    w_all = torch.empty((n_p, d), device=dev, dtype=torch.float32)
    s_mask = np.zeros((2, n_p), dtype=bool)
    l_start = np.zeros(n_p, dtype=np.float64)
    l_last = np.zeros(n_p, dtype=np.float64)

    buckets: dict[tuple[bool, bool], list[tuple[int, tuple[int, int]]]] = {
        (True, False): [],
        (False, True): [],
        (True, True): [],
    }
    for idx, (i, j) in enumerate(unique_pairs):
        mk = _union_mask_key(membership[:, i], membership[:, j])
        s_mask[0, idx], s_mask[1, idx] = mk
        buckets[mk].append((idx, (i, j)))

    for mk, active_envs, label, csz in (
        ((True, False), (0,), "cars_only", chunk_size * 2),
        ((False, True), (1,), "mnist_only", chunk_size * 2),
        ((True, True), (0, 1), "both_envs", chunk_size),
    ):
        items = buckets[mk]
        if not items:
            continue
        pos = torch.as_tensor([x[0] for x in items], dtype=torch.long, device=dev)
        p_list = [x[1] for x in items]
        row_sel = (env_tr == active_envs[0]) if len(active_envs) == 1 else torch.ones_like(env_tr, dtype=torch.bool)
        print(f"[fit] bucket={label}: {len(items)} unique pairs (rows={int(row_sel.sum().item())}, chunk={csz})", flush=True)
        res = _fit_union_mask_bucket(
            h_tr[row_sel], full_tr[row_sel], env_tr[row_sel],
            r_t.float(), b_t.float(), w_t.float(), mask_t, p_list, active_envs,
            lw, lb, leps, steps=steps, lr=lr, chunk_size=csz, seed=seed, log_prefix=label,
        )
        r_all[pos] = res["r"]
        b_all[pos] = res["b"]
        w_all[pos] = res["w"]
        p_np = np.asarray([x[0] for x in items], dtype=np.int64)
        l_start[p_np] = res["loss_start"]
        l_last[p_np] = res["loss_last"]

    return {"r": r_all, "b": b_all, "w": w_all, "student_mask": s_mask, "loss_start": l_start, "loss_last": l_last}


@torch.no_grad()
def eval_unique_pairs_blind(
    h_ev: torch.Tensor,
    full_ev: torch.Tensor,
    env_ev: torch.Tensor,
    r_t: torch.Tensor,
    b_t: torch.Tensor,
    w_t: torch.Tensor,
    membership: np.ndarray,
    unique_pairs: list[tuple[int, int]],
    fit: dict,
    lw: torch.Tensor,
    lb: torch.Tensor,
    leps: float,
    chunk_size: int = 24,
) -> dict:
    """Blindly evaluate every fitted unique pair on eval_bank (err_sq [P, 2], tgt_sq [P, 2])."""
    dev = h_ev.device
    _, _, d = h_ev.shape
    lw_f, lb_f = lw.float(), lb.float()
    env_l = env_ev.long()
    m0 = env_l == 0
    m1 = env_l == 1
    ln_full = F.layer_norm(full_ev.float(), (d,), lw_f, lb_f, leps)
    mask_t = torch.as_tensor(membership, dtype=torch.bool, device=dev)
    smask = fit["student_mask"]
    n_p = len(unique_pairs)
    err_env = np.zeros((n_p, 2), dtype=np.float64)
    tgt_env = np.zeros((n_p, 2), dtype=np.float64)

    for c0 in range(0, n_p, chunk_size):
        c1 = min(c0 + chunk_size, n_p)
        sub = unique_pairs[c0:c1]
        mc = len(sub)
        ia = torch.tensor([p[0] for p in sub], dtype=torch.long, device=dev)
        ib = torch.tensor([p[1] for p in sub], dtype=torch.long, device=dev)
        ga = quick_gelu(torch.einsum("std,md->mst", h_ev.float(), r_t[ia]) + b_t[ia, None, None])
        gb = quick_gelu(torch.einsum("std,md->mst", h_ev.float(), r_t[ib]) + b_t[ib, None, None])
        ga = ga * mask_t[env_l][:, ia].T.float()[:, :, None]
        gb = gb * mask_t[env_l][:, ib].T.float()[:, :, None]
        pt = ga[..., None] * w_t[ia, None, None, :] + gb[..., None] * w_t[ib, None, None, :]
        bg = full_ev.float()[None] - pt
        d_tgt = ln_full[None] - F.layer_norm(bg, (d,), lw_f, lb_f, leps)

        gs = quick_gelu(torch.einsum("std,md->mst", h_ev.float(), fit["r"][c0:c1]) + fit["b"][c0:c1, None, None])
        s_m = torch.as_tensor(smask[:, c0:c1], dtype=torch.float32, device=dev)
        gs = gs * s_m[env_l].T[:, :, None]
        es = gs[..., None] * fit["w"][c0:c1, None, None, :]
        d_hat = ln_effect(bg, es, lw_f, lb_f, leps)
        sq = (d_hat - d_tgt).square()
        err_env[c0:c1, 0] = sq[:, m0].sum(dim=(1, 2, 3)).double().cpu().numpy()
        err_env[c0:c1, 1] = sq[:, m1].sum(dim=(1, 2, 3)).double().cpu().numpy()
        tsq = d_tgt.square()
        tgt_env[c0:c1, 0] = tsq[:, m0].sum(dim=(1, 2, 3)).double().cpu().numpy()
        tgt_env[c0:c1, 1] = tsq[:, m1].sum(dim=(1, 2, 3)).double().cpu().numpy()
    return {"err_env": err_env, "tgt_env": tgt_env}


def summarize_pair_set(
    pairs: list[tuple[int, int]],
    p2idx: dict[tuple[int, int], int],
    scores: list[float] | None,
    ev_pair: dict,
    e_tr: np.ndarray,
    e_ev: np.ndarray,
    kinds: np.ndarray,
    threshold: float,
) -> dict:
    """Compute energy parity, own-energy error, smaller-atom error, low-loss discovery, and type breakdown."""
    idxs = np.asarray([p2idx[p] for p in pairs], dtype=np.int64)
    ia = np.asarray([p[0] for p in pairs], dtype=np.int64)
    ib = np.asarray([p[1] for p in pairs], dtype=np.int64)
    err2 = ev_pair["err_env"][idxs]  # [M, 2]
    tgt2 = ev_pair["tgt_env"][idxs]  # [M, 2]
    err_sum = err2.sum(axis=1)
    tgt_sum = tgt2.sum(axis=1)
    act_sq = float(threshold ** 2)

    # Training-only energy parity diagnostics
    ea_tr = e_tr[ia]
    eb_tr = e_tr[ib]
    esum_tr = np.maximum(ea_tr + eb_tr, 1e-12)
    emin_tr = np.maximum(np.minimum(ea_tr, eb_tr), 1e-12)
    emax_tr = np.maximum(np.maximum(ea_tr, eb_tr), 1e-12)
    log_sum = np.log10(esum_tr)
    log_ratio = np.log10(emax_tr / emin_tr)

    # Pairwise blind own-energy error
    valid_own = tgt_sum >= act_sq
    own_rel = err_sum[valid_own] / tgt_sum[valid_own]
    # Smaller-atom relative error: catches asymmetric giant+tiny "sacrifice" merges
    emin_ev = np.minimum(e_ev[ia], e_ev[ib])
    valid_min = emin_ev >= act_sq
    min_rel = err_sum[valid_min] / emin_ev[valid_min]

    env_rels = [
        float(err2[:, 0].sum() / max(float(tgt2[:, 0].sum()), 1e-12)),
        float(err2[:, 1].sum() / max(float(tgt2[:, 1].sum()), 1e-12)),
    ]

    by_type = {}
    for p, ei, ti, ai, bi in zip(pairs, err_sum, tgt_sum, ia, ib):
        pt = _pair_type(int(kinds[ai]), int(kinds[bi]))
        rec = by_type.setdefault(pt, {"count": 0, "err": 0.0, "tgt": 0.0, "own_rels": [], "min_rels": []})
        rec["count"] += 1
        rec["err"] += float(ei)
        rec["tgt"] += float(ti)
        if ti >= act_sq:
            rec["own_rels"].append(float(ei / ti))
        emv = float(min(e_ev[ai], e_ev[bi]))
        if emv >= act_sq:
            rec["min_rels"].append(float(ei / emv))
    by_type_out = {}
    for pt, rec in sorted(by_type.items()):
        or_a = np.asarray(rec["own_rels"], dtype=np.float64)
        mr_a = np.asarray(rec["min_rels"], dtype=np.float64)
        by_type_out[pt] = {
            "count": int(rec["count"]),
            "agg_own_rel_err": round(rec["err"] / max(rec["tgt"], 1e-12), 5),
            "median_own_rel_err": round(float(np.median(or_a)), 5) if len(or_a) else None,
            "n_own_lt_0_10": int((or_a < 0.10).sum()),
            "n_own_lt_0_25": int((or_a < 0.25).sum()),
            "n_min_atom_lt_0_25": int((mr_a < 0.25).sum()),
        }

    out = {
        "n_pairs": int(len(pairs)),
        "type_counts": _pair_type_counts(pairs, kinds),
        "train_energy_parity": {
            "log10_sum_mean": round(float(log_sum.mean()), 4),
            "log10_sum_q10_q50_q90": [round(float(x), 4) for x in np.quantile(log_sum, [0.1, 0.5, 0.9])],
            "log10_ratio_mean": round(float(log_ratio.mean()), 4),
            "log10_ratio_q50_q90": [round(float(x), 4) for x in np.quantile(log_ratio, [0.5, 0.9])],
        },
        "agg_own_rel_err": round(float(err_sum.sum() / max(float(tgt_sum.sum()), 1e-12)), 5),
        "macro_env_rel_err": round(float(np.mean(env_rels)), 5),
        "cars_rel_err": round(env_rels[0], 5),
        "mnist_rel_err": round(env_rels[1], 5),
        "blind_teacher_energy_sum": round(float(tgt_sum.sum()), 2),
        "n_valid_own": int(valid_own.sum()),
        "own_rel_err_mean": round(float(own_rel.mean()), 5) if len(own_rel) else None,
        "own_rel_err_median": round(float(np.median(own_rel)), 5) if len(own_rel) else None,
        "own_rel_err_q10_q25_q75": [round(float(x), 5) for x in np.quantile(own_rel, [0.1, 0.25, 0.75])] if len(own_rel) else None,
        "low_loss_counts_own": {
            "lt_0_05": int((own_rel < 0.05).sum()),
            "lt_0_10": int((own_rel < 0.10).sum()),
            "lt_0_25": int((own_rel < 0.25).sum()),
            "lt_0_50": int((own_rel < 0.50).sum()),
        },
        "n_valid_both_atoms": int(valid_min.sum()),
        "smaller_atom_rel_err_median": round(float(np.median(min_rel)), 5) if len(min_rel) else None,
        "low_loss_counts_smaller_atom": {
            "lt_0_10": int((min_rel < 0.10).sum()),
            "lt_0_25": int((min_rel < 0.25).sum()),
            "lt_0_50": int((min_rel < 0.50).sum()),
        },
        "by_pair_type": by_type_out,
    }
    if scores is not None and len(scores):
        sa = np.asarray(scores, dtype=np.float64)
        out["score_min_med_max"] = [round(float(sa.min()), 4), round(float(np.median(sa)), 4), round(float(sa.max()), 4)]
    return out


@torch.no_grad()
def eval_full_b10_partial_replacement(
    tail: f5.ExpertTailEvaluator,
    h_ev: torch.Tensor,
    full_ev: torch.Tensor,
    env_ev: torch.Tensor,
    img_ids_ev: np.ndarray,
    r_t: torch.Tensor,
    b_t: torch.Tensor,
    w_t: torch.Tensor,
    membership: np.ndarray,
    pairs: list[tuple[int, int]],
    p2idx: dict[tuple[int, int], int],
    fit: dict,
    lw: torch.Tensor,
    lb: torch.Tensor,
    leps: float,
    teacher_logits: dict[int, torch.Tensor],
    base_full_b10_energy: dict[int, float],
) -> dict:
    """Replace ONLY the 2M paired atoms inside the FULL 5,504-atom B10 layer by M union-masked students."""
    d = h_ev.shape[-1]
    dev = h_ev.device
    lw_f, lb_f = lw.float(), lb.float()
    env_l = env_ev.long()
    mask_t = torch.as_tensor(membership, dtype=torch.bool, device=dev)
    smask = fit["student_mask"]

    pool_t = torch.zeros_like(full_ev, dtype=torch.float32)
    pool_s = torch.zeros_like(full_ev, dtype=torch.float32)
    for c0 in range(0, len(pairs), 32):
        sub = pairs[c0 : c0 + 32]
        ia = torch.tensor([p[0] for p in sub], dtype=torch.long, device=dev)
        ib = torch.tensor([p[1] for p in sub], dtype=torch.long, device=dev)
        sidx = torch.tensor([p2idx[p] for p in sub], dtype=torch.long, device=dev)
        ga = quick_gelu(torch.einsum("std,md->mst", h_ev.float(), r_t[ia]) + b_t[ia, None, None])
        gb = quick_gelu(torch.einsum("std,md->mst", h_ev.float(), r_t[ib]) + b_t[ib, None, None])
        ga = ga * mask_t[env_l][:, ia].T.float()[:, :, None]
        gb = gb * mask_t[env_l][:, ib].T.float()[:, :, None]
        pool_t += torch.einsum("mst,md->std", ga, w_t[ia]) + torch.einsum("mst,md->std", gb, w_t[ib])

        gs = quick_gelu(torch.einsum("std,md->mst", h_ev.float(), fit["r"][sidx]) + fit["b"][sidx, None, None])
        s_m = torch.as_tensor(smask[:, [p2idx[p] for p in sub]], dtype=torch.float32, device=dev)
        gs = gs * s_m[env_l].T[:, :, None]
        pool_s += torch.einsum("mst,md->std", gs, fit["w"][sidx])

    bg = full_ev.float() - pool_t
    new_full = bg + pool_s
    ln_full = F.layer_norm(full_ev.float(), (d,), lw_f, lb_f, leps)
    ln_bg = F.layer_norm(bg, (d,), lw_f, lb_f, leps)
    ln_new = F.layer_norm(new_full, (d,), lw_f, lb_f, leps)
    d_true = ln_full - ln_bg
    d_hat = ln_new - ln_bg

    by_env = {}
    for e in (0, 1):
        m = env_l == e
        rows_e = np.flatnonzero(m.cpu().numpy())
        num = float((d_hat[m] - d_true[m]).square().sum().item())
        den = float(d_true[m].square().sum().item())
        rel_sub = num / max(den, 1e-12)
        rel_full = num / max(base_full_b10_energy[e], 1e-12)
        logits_s = tail.logits_from_b10(e, new_full[m])
        logits_t = teacher_logits[e]
        y_true = torch.tensor([tail.test_qry_labels[int(img_ids_ev[r])] for r in rows_e], dtype=torch.long, device=logits_s.device)
        acc_s = float((logits_s.argmax(dim=-1) == y_true).float().mean().item())
        acc_t = float((logits_t.argmax(dim=-1) == y_true).float().mean().item())
        agree = float((logits_s.argmax(dim=-1) == logits_t.argmax(dim=-1)).float().mean().item())
        kl = float(F.kl_div(F.log_softmax(logits_s, dim=-1), F.softmax(logits_t, dim=-1), reduction="batchmean").item())
        by_env[str(e)] = {
            "task": tail.tasks[e],
            "subpool_joint_rel_err": round(rel_sub, 6),
            "full_b10_ln_perturb_rel": round(rel_full, 6),
            "top1_acc": round(acc_s, 6),
            "teacher_top1_acc": round(acc_t, 6),
            "acc_drop": round(acc_s - acc_t, 6),
            "teacher_agreement": round(agree, 6),
            "kl_to_teacher": round(kl, 6),
        }
    return {
        "n_pairs_replaced": int(len(pairs)),
        "b10_total_after": int(len(r_t) - len(pairs)),
        "subpool_macro_env_rel_err": round(float(np.mean([by_env["0"]["subpool_joint_rel_err"], by_env["1"]["subpool_joint_rel_err"]])), 6),
        "full_b10_ln_perturb_macro": round(float(np.mean([by_env["0"]["full_b10_ln_perturb_rel"], by_env["1"]["full_b10_ln_perturb_rel"]])), 6),
        "by_environment": by_env,
    }


def _aggregate_seed_summaries(list_of_summaries: list[dict]) -> dict:
    """Mean ± std across random-control seeds."""
    def _ms(vals):
        v = [float(x) for x in vals if x is not None]
        if not v:
            return None
        return {"mean": round(float(np.mean(v)), 5), "std": round(float(np.std(v)), 5), "values": [round(x, 5) for x in v]}
    return {
        "n_seeds": int(len(list_of_summaries)),
        "agg_own_rel_err": _ms([s["agg_own_rel_err"] for s in list_of_summaries]),
        "macro_env_rel_err": _ms([s["macro_env_rel_err"] for s in list_of_summaries]),
        "own_rel_err_median": _ms([s["own_rel_err_median"] for s in list_of_summaries]),
        "own_rel_err_mean": _ms([s["own_rel_err_mean"] for s in list_of_summaries]),
        "smaller_atom_rel_err_median": _ms([s["smaller_atom_rel_err_median"] for s in list_of_summaries]),
        "low_loss_own_lt_0_10": _ms([s["low_loss_counts_own"]["lt_0_10"] for s in list_of_summaries]),
        "low_loss_own_lt_0_25": _ms([s["low_loss_counts_own"]["lt_0_25"] for s in list_of_summaries]),
        "low_loss_own_lt_0_50": _ms([s["low_loss_counts_own"]["lt_0_50"] for s in list_of_summaries]),
        "low_loss_min_atom_lt_0_25": _ms([s["low_loss_counts_smaller_atom"]["lt_0_25"] for s in list_of_summaries]),
        "train_log10_sum_mean": _ms([s["train_energy_parity"]["log10_sum_mean"] for s in list_of_summaries]),
        "train_log10_ratio_mean": _ms([s["train_energy_parity"]["log10_ratio_mean"] for s in list_of_summaries]),
        "per_seed": list_of_summaries,
    }


def run_selftest() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, t = 768, 197

    # 1. Both F5 and STL encoders accept variable active-image context C in {1, 4, 16}
    f5_enc = f5.DirectFunctionEncoder(d_model=d, tokens=t).to(dev).eval()
    stl_enc = stl.NativeTransformEncoder(d_model=d, tokens=t).to(dev).eval()
    for c in (1, 4, 16):
        h = torch.randn(2, c, t, d, device=dev)
        bg = torch.randn(2, c, t, d, device=dev)
        dl = torch.randn(2, c, t, d, device=dev) * 0.05
        zf = f5_enc(Observation(h, bg, dl))
        zs = stl_enc(stl.InterventionPair(h, bg, bg + dl))
        assert zf.shape == (2, 64) and zs.shape == (2, 64)
        assert torch.allclose(zf.norm(dim=-1), torch.ones(2, device=dev), atol=1e-5)
        assert torch.allclose(zs.norm(dim=-1), torch.ones(2, device=dev), atol=1e-5)
        # Zero-delta sentinel
        assert float(f5_enc(Observation(h, bg, torch.zeros_like(h))).abs().max().item()) == 0.0
        assert float(stl_enc(stl.InterventionPair(h, bg, bg)).abs().max().item()) == 0.0

    # 2. Union-mask fast optimizer matches explicit F.layer_norm for BOTH [1,0] and [1,1]
    torch.manual_seed(11)
    sd = 32
    hs = torch.randn(12, 10, sd, device=dev)
    fs = torch.randn(12, 10, sd, device=dev)
    es = torch.tensor([0] * 6 + [1] * 6, device=dev)
    lw = torch.randn(sd, device=dev) * 0.15 + 1.0
    lb = torch.randn(sd, device=dev) * 0.1
    rt = F.normalize(torch.randn(5, sd, device=dev), dim=-1) * 0.4
    bt = torch.randn(5, device=dev) * 0.1
    wt = F.normalize(torch.randn(5, sd, device=dev), dim=-1) * 0.3
    # 0,1 = cars-only; 2 = mnist-only; 3,4 = shared
    msk = np.array([
        [True, True, False, True, True],
        [False, False, True, True, True],
    ])
    pairs_t = [(0, 1), (0, 2), (3, 4)]
    fit = fit_union_mask_rank1_students(hs, fs, es, rt, bt, wt, msk, pairs_t, lw, lb, 1e-5, steps=30, lr=1e-3, chunk_size=2, seed=5)
    assert fit["student_mask"].tolist() == [[True, True, True], [False, True, True]]
    ev_t = eval_unique_pairs_blind(hs, fs, es, rt, bt, wt, msk, pairs_t, fit, lw, lb, 1e-5)
    # Explicit reference on cars-only pair (0, 1): env 1 MUST have exact zero error & zero tgt
    assert ev_t["err_env"][0, 1] == 0.0 and ev_t["tgt_env"][0, 1] == 0.0
    # Verify exact match of fast [1,1] step-0/last loss against explicit F.layer_norm on pair (0, 2)
    with torch.no_grad():
        g0 = quick_gelu(torch.einsum("std,d->st", hs, rt[0]) + bt[0]) * (es == 0).float()[:, None]
        g2 = quick_gelu(torch.einsum("std,d->st", hs, rt[2]) + bt[2]) * (es == 1).float()[:, None]
        pt = g0[..., None] * wt[0] + g2[..., None] * wt[2]
        bg = fs - pt
        ln_f = F.layer_norm(fs, (sd,), lw, lb, 1e-5)
        dt = ln_f - F.layer_norm(bg, (sd,), lw, lb, 1e-5)
        gs = quick_gelu(torch.einsum("std,d->st", hs, fit["r"][1]) + fit["b"][1])
        dh = ln_effect(bg, gs[..., None] * fit["w"][1], lw, lb, 1e-5)
        exp_e0 = float((dh[es == 0] - dt[es == 0]).square().sum().item())
        exp_e1 = float((dh[es == 1] - dt[es == 1]).square().sum().item())
    assert abs(ev_t["err_env"][1, 0] - exp_e0) < 1e-4 and abs(ev_t["err_env"][1, 1] - exp_e1) < 1e-4

    # 3. Synthetic 200-atom pool with 5 hidden homologous twins + greedy disjoint + energy-matched random
    rng = np.random.default_rng(19)
    n_syn = 200
    rs = F.normalize(torch.randn(n_syn, sd, device=dev), dim=-1) * 0.5
    bs = torch.randn(n_syn, device=dev) * 0.1 - 0.2
    scales = np.exp(rng.normal(scale=1.0, size=n_syn))
    ws = F.normalize(torch.randn(n_syn, sd, device=dev), dim=-1) * torch.tensor(scales, dtype=torch.float32, device=dev)[:, None]
    zs = F.normalize(torch.randn(n_syn, 64, device=dev), dim=-1)
    # Plant 5 exact twins at (0,10), (1,11), (2,12), (3,13), (4,14)
    twin_pairs = []
    for k_i in range(5):
        a, b = k_i, k_i + 10
        rs[b], bs[b], ws[b], zs[b] = rs[a].clone(), bs[a].clone(), ws[a].clone(), zs[a].clone()
        twin_pairs.append((a, b))
    sim_syn = (zs @ zs.T).cpu().numpy()
    syn_pool = np.arange(n_syn, dtype=np.int64)
    top5 = greedy_disjoint_top_pairs(sim_syn, syn_pool, 5)
    top5_pairs = [(i, j) for i, j, _ in top5]
    assert set(top5_pairs) == set(twin_pairs), f"Failed to recover 5 hidden twins: {top5_pairs}"
    msk_syn = np.ones((2, n_syn), dtype=bool)
    e_syn = compute_per_atom_energies(hs, fs, es.cpu().numpy(), rs, bs, ws, msk_syn, lw, lb, 1e-5).sum(axis=1)
    le_syn = np.log10(np.maximum(e_syn, 1e-12))
    kinds_syn = np.zeros(n_syn, dtype=np.int64)
    rand5 = sample_energy_matched_random_pairs(top5_pairs, syn_pool, le_syn, kinds_syn, match_kind=False, seed=3, band_k=16)
    assert len(set(u for p in rand5 for u in p)) == 10
    all_p = sorted(set(top5_pairs) | set(rand5))
    fit_s = fit_union_mask_rank1_students(hs, fs, es, rs, bs, ws, msk_syn, all_p, lw, lb, 1e-5, steps=200, lr=1e-3, seed=1)
    ev_s = eval_unique_pairs_blind(hs, fs, es, rs, bs, ws, msk_syn, all_p, fit_s, lw, lb, 1e-5)
    p2i = {p: idx for idx, p in enumerate(all_p)}
    s_top = summarize_pair_set(top5_pairs, p2i, [s for _, _, s in top5], ev_s, e_syn, e_syn, kinds_syn, 0.01)
    s_rnd = summarize_pair_set(rand5, p2i, None, ev_s, e_syn, e_syn, kinds_syn, 0.01)
    assert s_top["agg_own_rel_err"] < 0.01 and s_rnd["agg_own_rel_err"] > 0.30
    le_diff = abs(s_top["train_energy_parity"]["log10_sum_mean"] - s_rnd["train_energy_parity"]["log10_sum_mean"])
    assert le_diff < 0.25, f"Energy matching drift too high: {le_diff}"

    print(json.dumps({
        "status": "PASS",
        "device": str(dev),
        "var_context_encoders_ok": True,
        "union_mask_explicit_ln_err": [abs(ev_t["err_env"][1, 0] - exp_e0), abs(ev_t["err_env"][1, 1] - exp_e1)],
        "syn_top5_twins_recovered": True,
        "syn_top5_rel_err": s_top["agg_own_rel_err"],
        "syn_rand5_rel_err": s_rnd["agg_own_rel_err"],
        "syn_log10_energy_diff": round(le_diff, 4),
    }, indent=2, allow_nan=False), flush=True)


def run_audit(args) -> Path:
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t_all = time.time()
    device = torch.device(args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    f5._save_json(out / "config.json", vars(args))

    ref_splits = json.loads(Path(args.reference_splits).read_text())
    f5_train_gids = set(int(x) for x in ref_splits["splits_global_ids"]["train"])
    f5_val_gids = set(int(x) for x in ref_splits["splits_global_ids"]["val"])
    f5_unseen_gids = set(int(x) for x in ref_splits["splits_global_ids"]["unseen"])

    # 1. Load ALL 5,504 B10 atoms & EXACT physical images
    data = build_full_b10_native_data(args, ref_splits, device)
    tail = f5.ExpertTailEvaluator(args, data, device)
    print(f"[tail_oracle] verified: {tail.oracle}", flush=True)

    # Split train exactly as F5/STL did (train_ctx = 128 Cars + 128 MNIST, 256 physical images)
    tr_ctx, tr_qry = f5._split_partition_by_physical_image(data.parts["train"], frac_a=2.0 / 3.0, seed=args.seed + 1)
    data.parts["train_ctx"] = tr_ctx
    data.parts["train_qry"] = tr_qry

    # 2. Construct STRICTLY DISJOINT 3-way banks
    #    coord_bank = val_ctx U val_qry U test_ctx (384 unique held-out physical images, 768 rows)
    coord_part = _concat_partitions([data.parts["val_ctx"], data.parts["val_qry"], data.parts["test_ctx"]])
    data.parts["coord_bank"] = coord_part

    records = [r for rs in data.provenance["physical_image_records"].values() for r in rs]
    image_env = np.asarray([data.provenance["tasks"].index(r[0]) for r in records])
    rng_bank = np.random.default_rng(args.seed + 802)

    def _in_domain_rows(part: Partition, per_env: int | None) -> np.ndarray:
        rr = []
        for e in (0, 1):
            cands = np.flatnonzero((part.env == e) & (image_env[part.image] == e))
            if per_env is None or per_env >= len(cands):
                rr.extend(cands.tolist())
            else:
                rr.extend(rng_bank.choice(cands, per_env, replace=False).tolist())
        return np.sort(np.asarray(rr, dtype=np.int64))

    fit_rows = _in_domain_rows(tr_ctx, args.fit_images)
    eval_rows = _in_domain_rows(data.parts["test_qry"], args.eval_images)

    s_coord = set(coord_part.image.tolist())
    s_fit = set(tr_ctx.image[fit_rows].tolist())
    s_eval = set(data.parts["test_qry"].image[eval_rows].tolist())
    assert not (s_coord & s_fit), "coord_bank overlaps fit_bank"
    assert not (s_coord & s_eval), "coord_bank overlaps eval_bank"
    assert not (s_fit & s_eval), "fit_bank overlaps eval_bank"
    print(
        f"[banks] disjoint physical images | coord={len(s_coord)} ({len(coord_part.env)} rows) "
        f"| fit={len(s_fit)} ({len(fit_rows)} rows) | eval={len(s_eval)} ({len(eval_rows)} rows)",
        flush=True,
    )

    # Keep all 3 banks GPU-resident for fast screening/encoding/fitting/eval
    gh_coord, gf_coord = coord_part.h.to(device), coord_part.full.to(device)
    ix_fit = torch.from_numpy(fit_rows)
    h_fit, f_fit = tr_ctx.h.index_select(0, ix_fit).to(device), tr_ctx.full.index_select(0, ix_fit).to(device)
    env_fit_np = tr_ctx.env[fit_rows]
    env_fit = torch.as_tensor(env_fit_np, dtype=torch.long, device=device)

    ix_eval = torch.from_numpy(eval_rows)
    h_ev, f_ev = data.parts["test_qry"].h.index_select(0, ix_eval).to(device), data.parts["test_qry"].full.index_select(0, ix_eval).to(device)
    env_ev_np = data.parts["test_qry"].env[eval_rows]
    env_ev = torch.as_tensor(env_ev_np, dtype=torch.long, device=device)
    img_ev = data.parts["test_qry"].image[eval_rows]

    # 3. Screen real post-LN activation on coord_bank & compute exact fit/eval per-atom energies
    t_scr = time.time()
    print("[screen] GPU screening ALL 5,504 atoms on coord_bank (768 rows)...", flush=True)
    coord_part.active = screen_active_gpu(
        gh_coord, gf_coord, coord_part.env, data.r, data.b, data.w,
        data.membership, data.ln_weight, data.ln_bias, data.ln_eps, data.threshold,
        img_chunk=16, atom_chunk=128,
    )
    print(f"[screen] coord_bank done in {time.time()-t_scr:.1f}s", flush=True)

    print("[energy] computing exact post-LN per-atom energies on fit_bank & eval_bank...", flush=True)
    e_fit_2 = compute_per_atom_energies(h_fit, f_fit, env_fit_np, data.r, data.b, data.w, data.membership, data.ln_weight, data.ln_bias, data.ln_eps)
    e_ev_2 = compute_per_atom_energies(h_ev, f_ev, env_ev_np, data.r, data.b, data.w, data.membership, data.ln_weight, data.ln_bias, data.ln_eps)
    e_fit = e_fit_2.sum(axis=1)
    e_ev = e_ev_2.sum(axis=1)
    log_e_fit = np.log10(np.maximum(e_fit, 1e-12))

    # Active-support funnel across ALL 5,504 B10 atoms
    coord_counts = np.asarray([len(np.unique(coord_part.image[np.flatnonzero(coord_part.active[:, a])])) for a in range(len(data.r))], dtype=np.int64)
    act_sq = float(data.threshold ** 2)
    elig_mask = (coord_counts >= 2) & (e_fit > 1e-6)
    pool_global = np.flatnonzero(elig_mask)
    is_f5_train = np.asarray([int(g) in f5_train_gids for g in data.atom_ids], dtype=bool)
    pool_unseen = np.flatnonzero(elig_mask & (~is_f5_train))
    pool_cars = np.flatnonzero(elig_mask & (data.kind == 1))
    pool_mnist = np.flatnonzero(elig_mask & (data.kind == 2))
    funnel = {
        "total_b10_atoms": int(len(data.r)),
        "coord_active_ge1": int((coord_counts >= 1).sum()),
        "coord_active_ge2": int((coord_counts >= 2).sum()),
        "coord_active_ge4": int((coord_counts >= 4).sum()),
        "fit_energy_gt_1e_6": int((e_fit > 1e-6).sum()),
        "fit_energy_ge_thresh_sq": int((e_fit >= act_sq).sum()),
        "eligible_global_pool": int(len(pool_global)),
        "eligible_by_kind": {
            "shared": int((elig_mask & (data.kind == 0)).sum()),
            "cars_priv": int((elig_mask & (data.kind == 1)).sum()),
            "mnist_priv": int((elig_mask & (data.kind == 2)).sum()),
        },
        "eligible_unseen_outside_f5_train": int(len(pool_unseen)),
        "eligible_in_f5_train": int((elig_mask & is_f5_train).sum()),
        "eligible_in_f5_val": int((elig_mask & np.asarray([int(g) in f5_val_gids for g in data.atom_ids])).sum()),
        "eligible_in_f5_unseen": int((elig_mask & np.asarray([int(g) in f5_unseen_gids for g in data.atom_ids])).sum()),
        "eligible_outside_2048_subsample": int((elig_mask & np.asarray([int(g) not in (f5_train_gids | f5_val_gids | f5_unseen_gids) for g in data.atom_ids])).sum()),
        "fit_energy_quantiles_eligible": [round(float(x), 4) for x in np.quantile(e_fit[pool_global], [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0])],
    }
    print(f"[funnel] {json.dumps(funnel)}", flush=True)
    if len(pool_global) < 3000:
        raise RuntimeError(f"Only {len(pool_global)} eligible atoms (<3000); check fit_bank size / threshold")

    # 4. Load coordinates (either reuse verified cache or extract from 4 frozen Encoders)
    if args.reuse_coords:
        cached = torch.load(args.reuse_coords, map_location="cpu", weights_only=False)
        if list(cached["atom_ids"]) != data.atom_ids.tolist():
            raise RuntimeError("--reuse-coords atom_ids mismatch")
        if list(cached["coord_active_counts"]) != coord_counts.tolist():
            raise RuntimeError("--reuse-coords coord_active_counts mismatch")
        coords = {k: v.detach().cpu().float() for k, v in cached["coords"].items()}
        encode_meta = dict(cached["encode_meta"])
        encode_meta["reused_from"] = str(args.reuse_coords)
        print(f"[encode] reused verified cached coordinates from {args.reuse_coords} ({list(coords.keys())})", flush=True)
        del gh_coord, gf_coord
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        f5_dir = Path(args.f5_source)
        stl_dir = Path(args.stl_source)
        f5_cfg = json.loads((f5_dir / "config.json").read_text())
        stl_cfg = json.loads((stl_dir / "config.json").read_text())

        def _make_f5():
            return f5.DirectFunctionEncoder(
                d_model=768, tokens=197, key_dim=f5_cfg["key_dim"], n_queries=f5_cfg["n_queries"],
                set_width=f5_cfg["set_width"], sphere_dim=64, set_heads=8, delta_gain=f5_cfg["delta_gain"],
            ).to(device)

        def _make_stl():
            return stl.NativeTransformEncoder(
                d_model=768, tokens=197, key_dim=stl_cfg["key_dim"], n_queries=stl_cfg["n_queries"],
                set_width=stl_cfg["set_width"], sphere_dim=64, delta_gain=stl_cfg["delta_gain"],
            ).to(device)

        encoders: dict[str, tuple[str, nn.Module]] = {}
        for name, kind_e, builder, ckpt_path in (
            ("F5_trained", "f5", _make_f5, f5_dir / "best_trained.pt"),
            ("F5_step0", "f5", _make_f5, f5_dir / "untrained_step0_encoder.pt"),
            ("STL_step0", "stl", _make_stl, stl_dir / "step0_encoder.pt"),
            ("STL_trained", "stl", _make_stl, stl_dir / "last_encoder.pt"),
        ):
            enc = builder()
            sd_obj = torch.load(ckpt_path, map_location=device, weights_only=True)
            enc.load_state_dict(sd_obj["state_dict"], strict=True)
            enc.eval()
            encoders[name] = (kind_e, enc)
            print(f"[load] {name} <- {ckpt_path} (strict=True OK)", flush=True)

        print(f"[encode] extracting full 5,504 coords (max_context={args.max_context}) for 4 frozen Encoders...", flush=True)
        coords, encode_meta = encode_all_frozen_on_shared_plan(
            encoders, data, "coord_bank", gh_coord, gf_coord,
            max_context=args.max_context, seed=args.seed + 111, batch_size=args.eval_batch,
        )
        del gh_coord, gf_coord
        if device.type == "cuda":
            torch.cuda.empty_cache()

    f5._save_pt(out / "full_b10_coordinates.pt", {
        "atom_ids": data.atom_ids.tolist(),
        "kind": data.kind.tolist(),
        "coord_active_counts": coord_counts.tolist(),
        "fit_energy": e_fit.tolist(),
        "eligible_mask": elig_mask.tolist(),
        "coords": coords,
        "encode_meta": encode_meta,
    })

    # Compute parameter-space reference similarity matrix (STRICTLY non-Encoder reference!)
    rn = F.normalize(data.r.detach().float(), dim=-1).cpu().numpy()
    wn = F.normalize(data.w.detach().float(), dim=-1).cpu().numpy()
    sim_param_ref = 0.5 * (rn @ rn.T + wn @ wn.T)

    # 6. Full-spectrum Greedy Disjoint Neighbor Search (1..2,532) + Unseen Top-150 + Intra-Cars/MNIST Top-100
    print("[search] extracting Global Top-2532 (5504->2972), Unseen Top-150, Intra-Cars Top-100, Intra-MNIST Top-100...", flush=True)
    sim_mats = {name: (coords[name].float() @ coords[name].float().T).numpy() for name in coords}
    sim_mats["Native_ParamCos_Ref"] = sim_param_ref

    pair_sets: dict[str, dict] = {}
    def _reg(key: str, triples: list[tuple[int, int, float]] | None, pairs_only: list[tuple[int, int]], *, pool_tag: str, arm_class: str, parent: str | None = None):
        pair_sets[key] = {
            "pairs": pairs_only,
            "scores": [float(x[2]) for x in triples] if triples is not None else None,
            "pool_tag": pool_tag,
            "arm_class": arm_class,
            "parent": parent,
        }

    all_arm_names = ["F5_trained", "F5_step0", "STL_step0", "STL_trained", "Native_ParamCos_Ref"]
    for aname in all_arm_names:
        acls = "reference_non_encoder" if aname == "Native_ParamCos_Ref" else "frozen_encoder"
        g2532 = greedy_disjoint_top_pairs(sim_mats[aname], pool_global, 2532)
        u150 = greedy_disjoint_top_pairs(sim_mats[aname], pool_unseen, 150)
        ic100 = greedy_disjoint_top_pairs(sim_mats[aname], pool_cars, 100)
        im100 = greedy_disjoint_top_pairs(sim_mats[aname], pool_mnist, 100)
        _reg(f"{aname}__global2532", g2532, [(i, j) for i, j, _ in g2532], pool_tag="global2532", arm_class=acls)
        _reg(f"{aname}__unseen150", u150, [(i, j) for i, j, _ in u150], pool_tag="unseen", arm_class=acls)
        _reg(f"{aname}__intra_cars100", ic100, [(i, j) for i, j, _ in ic100], pool_tag="intra_cars", arm_class=acls)
        _reg(f"{aname}__intra_mnist100", im100, [(i, j) for i, j, _ in im100], pool_tag="intra_mnist", arm_class=acls)
        print(
            f"  [{aname:19s}] g2432 cos=[{g2532[2431][2]:.3f},{g2532[0][2]:.3f}] "
            f"types2432={_pair_type_counts([(i,j) for i,j,_ in g2532[:2432]], data.kind)} "
            f"| post100 cos=[{g2532[2531][2]:.3f},{g2532[2432][2]:.3f}]",
            flush=True,
        )

    # Lean, high-power endpoint-energy-matched random disjoint controls (strictly on fit_bank log_e_fit!)
    rand_control_map: dict[str, list[str]] = {}
    for anchor_i, aname in enumerate(("F5_trained", "STL_step0")):
        n_seeds_g = 2 if aname == "F5_trained" else 1
        for mode, match_k in (("rand_energy", False), ("rand_energy_kind", True)):
            rkeys = []
            for sd_i in range(n_seeds_g):
                rk = f"{mode}_match_{aname}__global300__s{sd_i}"
                rp = sample_energy_matched_random_pairs(
                    pair_sets[f"{aname}__global2532"]["pairs"][:300],
                    pool_global, log_e_fit, data.kind,
                    match_kind=match_k, seed=args.seed + 5000 + anchor_i * 100 + (50 if match_k else 0) + sd_i,
                    band_k=16 if match_k else 24,
                )
                _reg(rk, None, rp, pool_tag="global300", arm_class=mode, parent=f"{aname}__global2532")
                rkeys.append(rk)
            rand_control_map[f"{aname}__global300__{mode}"] = rkeys

        rk_u = f"rand_energy_match_{aname}__unseen150__s0"
        rp_u = sample_energy_matched_random_pairs(
            pair_sets[f"{aname}__unseen150"]["pairs"],
            pool_unseen, log_e_fit, data.kind,
            match_kind=False, seed=args.seed + 6000 + anchor_i * 100, band_k=24,
        )
        _reg(rk_u, None, rp_u, pool_tag="unseen", arm_class="rand_energy", parent=f"{aname}__unseen150")
        rand_control_map[f"{aname}__unseen150__rand_energy"] = [rk_u]

    # Intra-expert energy-matched random controls (2 seeds each anchored to F5_trained)
    for pool_tag, pool_arr, src_key, base_sd in (
        ("intra_cars", pool_cars, "F5_trained__intra_cars100", 7100),
        ("intra_mnist", pool_mnist, "F5_trained__intra_mnist100", 7200),
    ):
        rkeys = []
        for sd_i in range(2):
            rk = f"rand_energy_match_{src_key}__s{sd_i}"
            rp = sample_energy_matched_random_pairs(
                pair_sets[src_key]["pairs"], pool_arr, log_e_fit, data.kind,
                match_kind=True, seed=args.seed + base_sd + sd_i, band_k=16,
            )
            _reg(rk, None, rp, pool_tag=pool_tag, arm_class="rand_energy_kind", parent=src_key)
            rkeys.append(rk)
        rand_control_map[f"{src_key}__rand_energy"] = rkeys

    # Known cross-expert twin lookup (5388/2931, 2532/5059, 833/3732)
    gid2local = {int(g): i for i, g in enumerate(data.atom_ids)}
    known_twins_g = [(5388, 2931), (2532, 5059), (833, 3732)]
    known_twin_pairs = []
    known_twin_info = []
    for ga, gb in known_twins_g:
        if ga in gid2local and gb in gid2local:
            ia, ib = gid2local[ga], gid2local[gb]
            pair_loc = (ia, ib) if ia < ib else (ib, ia)
            known_twin_pairs.append(pair_loc)
            info = {
                "global_ids": [ga, gb],
                "eligible_in_full_pool": bool(elig_mask[ia] and elig_mask[ib]),
                "coord_active_counts": [int(coord_counts[ia]), int(coord_counts[ib])],
                "fit_energy": [round(float(e_fit[ia]), 4), round(float(e_fit[ib]), 4)],
                "cos_by_arm": {an: round(float(sim_mats[an][ia, ib]), 5) for an in all_arm_names},
                "global_1nn_rank_of_partner": {},
            }
            for an in all_arm_names:
                row = sim_mats[an][ia]
                r_ab = int((row > row[ib]).sum())
                row_b = sim_mats[an][ib]
                r_ba = int((row_b > row_b[ia]).sum())
                info["global_1nn_rank_of_partner"][an] = [r_ab, r_ba]
            known_twin_info.append(info)

    # Save complete pairing plan BEFORE fitting ANY native RW student!
    plan_dump = {
        "grouping_before_fit": True,
        "funnel": funnel,
        "rand_control_map": rand_control_map,
        "known_twins_lookup": known_twin_info,
        "pair_sets_global_ids": {
            k: {
                "arm_class": v["arm_class"],
                "pool_tag": v["pool_tag"],
                "parent": v["parent"],
                "global_pairs": [[int(data.atom_ids[i]), int(data.atom_ids[j])] for i, j in v["pairs"]],
                "scores": v["scores"],
            }
            for k, v in pair_sets.items()
        },
    }
    f5._save_json(out / "full_b10_pairing_plan.json", plan_dump)

    # 7. Deduplicate all pairs across all arms/controls/twins and FIT ONCE on fit_bank
    unique_pairs = sorted({p for v in pair_sets.values() for p in v["pairs"]} | set(known_twin_pairs))
    p2idx = {p: idx for idx, p in enumerate(unique_pairs)}
    print(f"[distill] deduplicated total unique pairs to fit ONCE on fit_bank: {len(unique_pairs)}", flush=True)
    if len(unique_pairs) > 7500:
        raise RuntimeError(f"Unique pairs {len(unique_pairs)} exceeded 7,500 budget cap")

    t_fit = time.time()
    fit = fit_union_mask_rank1_students(
        h_fit, f_fit, env_fit, data.r, data.b, data.w, data.membership,
        unique_pairs, data.ln_weight, data.ln_bias, data.ln_eps,
        steps=args.fit_steps, lr=args.fit_lr, chunk_size=args.fit_chunk, seed=args.seed,
    )
    fit_elapsed = time.time() - t_fit
    print(f"[distill] all {len(unique_pairs)} unique pairs fitted in {fit_elapsed:.1f}s", flush=True)

    # 8. Blind evaluation on eval_bank (test_qry)
    print("[eval] blind pairwise post-LN evaluation on eval_bank...", flush=True)
    ev_pair = eval_unique_pairs_blind(
        h_ev, f_ev, env_ev, data.r, data.b, data.w, data.membership,
        unique_pairs, fit, data.ln_weight, data.ln_bias, data.ln_eps, chunk_size=32,
    )

    # Compute teacher logits & base full-B10 LN energy once for simultaneous partial replacement
    teacher_logits = {e: tail.logits_from_b10(e, f_ev[env_ev == e]) for e in (0, 1)}
    ln_f_ev = F.layer_norm(f_ev.float(), (f_ev.shape[-1],), data.ln_weight.float(), data.ln_bias.float(), data.ln_eps)
    base_full_b10_energy = {e: float(ln_f_ev[env_ev == e].square().sum().item()) for e in (0, 1)}

    # Summarize all pair sets: cumulative tiers + marginal rank slices + unseen-both hard tail
    summaries: dict[str, dict] = {}
    hard_tail_unseen_both: dict[str, dict] = {}
    for key, v in pair_sets.items():
        pt = v["pool_tag"]
        sc = v["scores"]
        if pt == "global2532":
            d_out = {}
            for m in (50, 150, 300, 600, 1500, 2000, 2432, 2532):
                d_out[f"top{m}"] = summarize_pair_set(
                    v["pairs"][:m], p2idx, sc[:m] if sc is not None else None,
                    ev_pair, e_fit, e_ev, data.kind, data.threshold,
                )
            for sl_name, a0, a1 in (
                ("slice_1_300", 0, 300),
                ("slice_301_1500", 300, 1500),
                ("slice_1501_2000", 1500, 2000),
                ("slice_2001_2432", 2000, 2432),
                ("slice_2433_2532", 2432, 2532),
            ):
                d_out[sl_name] = summarize_pair_set(
                    v["pairs"][a0:a1], p2idx, sc[a0:a1] if sc is not None else None,
                    ev_pair, e_fit, e_ev, data.kind, data.threshold,
                )
            summaries[key] = d_out
            # Separate unseen-both pairs inside hard homology tail 2001..2432 (and 1..2432)
            tail_pairs = v["pairs"][2000:2432]
            tail_sc = sc[2000:2432] if sc is not None else None
            ub_idx = [k_i for k_i, (i, j) in enumerate(tail_pairs) if (not is_f5_train[i]) and (not is_f5_train[j])]
            ub_pairs = [tail_pairs[k_i] for k_i in ub_idx]
            ub_scores = [tail_sc[k_i] for k_i in ub_idx] if tail_sc is not None else None
            if ub_pairs:
                s_ub = summarize_pair_set(ub_pairs, p2idx, ub_scores, ev_pair, e_fit, e_ev, data.kind, data.threshold)
                s_ub["param_cos_gt_0_95"] = int(sum(float(sim_param_ref[i, j]) > 0.95 for i, j in ub_pairs))
                hard_tail_unseen_both[key] = s_ub
        elif pt == "global300":
            summaries[key] = {
                f"top{m}": summarize_pair_set(
                    v["pairs"][:m], p2idx, sc[:m] if sc is not None else None,
                    ev_pair, e_fit, e_ev, data.kind, data.threshold,
                )
                for m in (50, 150, 300)
            }
        elif pt == "unseen":
            summaries[key] = {
                f"top{m}": summarize_pair_set(
                    v["pairs"][:m], p2idx, sc[:m] if sc is not None else None,
                    ev_pair, e_fit, e_ev, data.kind, data.threshold,
                )
                for m in (50, 150)
            }
        else:  # intra_cars / intra_mnist
            summaries[key] = {
                f"top{m}": summarize_pair_set(
                    v["pairs"][:m], p2idx, sc[:m] if sc is not None else None,
                    ev_pair, e_fit, e_ev, data.kind, data.threshold,
                )
                for m in (50, 100)
            }

    # Aggregate random controls cleanly
    rand_aggregated: dict[str, dict] = {}
    for map_key, rkeys in rand_control_map.items():
        pt = pair_sets[rkeys[0]]["pool_tag"]
        tiers = (50, 150, 300) if pt == "global300" else ((50, 150) if pt == "unseen" else (50, 100))
        rand_aggregated[map_key] = {
            f"top{m}": _aggregate_seed_summaries([summaries[rk][f"top{m}"] for rk in rkeys])
            for m in tiers
        }

    # Full-5,504-B10 simultaneous partial replacement + end-to-end CLIP ViT-B/16 tail eval
    print("[eval] full-5,504-B10 simultaneous replacement (up to 5504->3072/2972) + CLIP ViT-B/16 tail eval...", flush=True)
    full_b10_replace = {}
    for an in all_arm_names:
        rk = f"{an}__global2532"
        full_b10_replace[rk] = {}
        for m in (300, 1500, 2000, 2432, 2532):
            full_b10_replace[rk][f"top{m}"] = eval_full_b10_partial_replacement(
                tail, h_ev, f_ev, env_ev, img_ev, data.r, data.b, data.w, data.membership,
                pair_sets[rk]["pairs"][:m], p2idx, fit, data.ln_weight, data.ln_bias, data.ln_eps,
                teacher_logits, base_full_b10_energy,
            )
    for rk in (
        "rand_energy_match_F5_trained__global300__s0",
        "rand_energy_kind_match_F5_trained__global300__s0",
        "rand_energy_match_STL_step0__global300__s0",
        "rand_energy_kind_match_STL_step0__global300__s0",
    ):
        full_b10_replace[rk] = {
            "top300": eval_full_b10_partial_replacement(
                tail, h_ev, f_ev, env_ev, img_ev, data.r, data.b, data.w, data.membership,
                pair_sets[rk]["pairs"][:300], p2idx, fit, data.ln_weight, data.ln_bias, data.ln_eps,
                teacher_logits, base_full_b10_energy,
            )
        }

    # Known twins RW errors
    for info, pair_loc in zip(known_twin_info, known_twin_pairs):
        pi = p2idx[pair_loc]
        es = float(ev_pair["err_env"][pi].sum())
        ts = float(ev_pair["tgt_env"][pi].sum())
        em = float(min(e_ev[pair_loc[0]], e_ev[pair_loc[1]]))
        info["blind_own_rel_err"] = round(es / max(ts, 1e-12), 6)
        info["blind_smaller_atom_rel_err"] = round(es / max(em, 1e-12), 6) if em >= act_sq else None

    # Concrete inspection: top-15 highest-cosine, top-15 lowest-error, and top-10 post-cliff pairs
    top_inspections = {}
    for aname in all_arm_names:
        key = f"{aname}__global2532"
        plist = pair_sets[key]["pairs"]
        slist = pair_sets[key]["scores"]
        rows_i = []
        for (i, j), sc in zip(plist, slist):
            pi = p2idx[(i, j)]
            es = float(ev_pair["err_env"][pi].sum())
            ts = float(ev_pair["tgt_env"][pi].sum())
            em = float(min(e_ev[i], e_ev[j]))
            rows_i.append({
                "global_ids": [int(data.atom_ids[i]), int(data.atom_ids[j])],
                "pair_type": _pair_type(int(data.kind[i]), int(data.kind[j])),
                "score": round(float(sc), 5),
                "param_cos": round(float(sim_param_ref[i, j]), 5),
                "fit_e": [round(float(e_fit[i]), 3), round(float(e_fit[j]), 3)],
                "blind_own_rel_err": round(es / max(ts, 1e-12), 5) if ts >= act_sq else None,
                "blind_smaller_atom_rel_err": round(es / max(em, 1e-12), 5) if em >= act_sq else None,
            })
        top_inspections[aname] = {
            "top15_by_score": rows_i[:15],
            "hard_tail_2422_2432": rows_i[2422:2432],
            "post_cliff_2432_2442": rows_i[2432:2442],
        }

    # Print crisp summary tables
    print("\n=== FULL 5,504 B10 SPECTRUM: TOP-300 / TOP-2432 (5504->3072) / POST-CLIFF 2433..2532 ===", flush=True)
    for tier in ("top300", "top2000", "top2432", "slice_2001_2432", "slice_2433_2532"):
        print(f"\n--- {tier} ---", flush=True)
        for an in all_arm_names:
            sm = summaries[f"{an}__global2532"][tier]
            print(
                f"  {an:19s} | agg={sm['agg_own_rel_err']:.5f} med={sm['own_rel_err_median']:.5f} "
                f"(<0.10={sm['low_loss_counts_own']['lt_0_10']:4d}, <0.25={sm['low_loss_counts_own']['lt_0_25']:4d}, "
                f"min<0.25={sm['low_loss_counts_smaller_atom']['lt_0_25']:4d})",
                flush=True,
            )
    print("\n--- Energy-Matched Random Controls @ Global Top-300 ---", flush=True)
    for mk in ("F5_trained__global300__rand_energy", "F5_trained__global300__rand_energy_kind",
               "STL_step0__global300__rand_energy", "STL_step0__global300__rand_energy_kind"):
        rm = rand_aggregated[mk]["top300"]
        print(
            f"  {mk:40s} | agg={rm['agg_own_rel_err']['mean']:.5f} med={rm['own_rel_err_median']['mean']:.5f} "
            f"(<0.25={rm['low_loss_own_lt_0_25']['mean']:.1f}, min<0.25={rm['low_loss_min_atom_lt_0_25']['mean']:.1f})",
            flush=True,
        )
    print("\n--- Intra-Expert Top-100 (NO cross-expert twins!) ---", flush=True)
    for pt in ("intra_cars", "intra_mnist"):
        for an in all_arm_names:
            sm = summaries[f"{an}__{pt}100"]["top100"]
            print(f"  {pt:11s} {an:19s} | agg={sm['agg_own_rel_err']:.5f} med={sm['own_rel_err_median']:.5f} (<0.25={sm['low_loss_counts_own']['lt_0_25']:3d})", flush=True)
        rm = rand_aggregated[f"F5_trained__{pt}100__rand_energy"]["top100"]
        print(f"  {pt:11s} {'RandE_F5':19s} | agg={rm['agg_own_rel_err']['mean']:.5f} med={rm['own_rel_err_median']['mean']:.5f} (<0.25={rm['low_loss_own_lt_0_25']['mean']:.1f})", flush=True)

    report = {
        "experiment": "full_b10_neighbor_distill_seed4042",
        "elapsed_total_s": round(time.time() - t_all, 2),
        "fit_elapsed_s": round(fit_elapsed, 2),
        "n_unique_pairs_fitted": int(len(unique_pairs)),
        "funnel": funnel,
        "physical_forward_ablation_oracle": data.provenance["physical_forward_ablation_oracle"],
        "clip_tail_oracle": tail.oracle,
        "encode_meta": encode_meta,
        "known_twins_full_5504": known_twin_info,
        "summaries_by_arm_and_tier": summaries,
        "hard_tail_2001_2432_unseen_both": hard_tail_unseen_both,
        "energy_matched_random_aggregated": rand_aggregated,
        "full_b10_partial_replacement": full_b10_replace,
        "top_pair_inspections": top_inspections,
        "caveats": [
            "Native_ParamCos_Ref is a non-Encoder Stage-1 parameter-space reference, segregated from frozen Encoders.",
            "F5_trained and STL_trained saw the 1,536-atom F5 training split; check __unseen150 and hard_tail_2001_2432_unseen_both for strictly unseen-atom comparisons.",
            "smaller_atom_rel_err detects giant+tiny asymmetric merges where low agg_own_rel_err simply sacrifices the smaller atom.",
        ],
    }
    f5._save_json(out / "full_b10_neighbor_distill_report.json", report)
    print(f"\n[DONE] saved report to {out / 'full_b10_neighbor_distill_report.json'} ({time.time()-t_all:.1f}s)", flush=True)
    return out


def _default_work_dir() -> str:
    remote_wd = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote_wd.exists():
        return str(remote_wd)
    return str(Path(__file__).resolve().parents[1] / "outputs" / "native_mlp")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    r.add_argument("--output", required=True)
    r.add_argument("--work-dir", default=_default_work_dir())
    r.add_argument("--dictionary-ckpt", default=None)
    r.add_argument("--layer", type=int, default=10)
    r.add_argument("--seed", type=int, default=4042)
    r.add_argument("--reference-splits", default=None)
    r.add_argument("--f5-source", default=None)
    r.add_argument("--stl-source", default=None)
    r.add_argument("--reuse-coords", default=None, help="optional cached full_b10_coordinates.pt (verified against atom_ids & counts)")
    r.add_argument("--max-context", type=int, default=16)
    r.add_argument("--fit-images", type=int, default=32, help="per expert from train_ctx (matched to fusion-f5)")
    r.add_argument("--eval-images", type=int, default=64, help="per expert from test_qry")
    r.add_argument("--fit-steps", type=int, default=400)
    r.add_argument("--fit-lr", type=float, default=1e-3)
    r.add_argument("--fit-chunk", type=int, default=48)
    r.add_argument("--eval-batch", type=int, default=32)
    r.add_argument("--capture-batch", type=int, default=1)
    args = p.parse_args()
    if args.command == "selftest":
        run_selftest()
    else:
        f5_dir = Path(args.work_dir) / "functional_f1" / "f5_rel_align_seed4042"
        stl_dir = Path(args.work_dir) / "functional_f1" / "native_stl_clean_seed4042"
        if args.reference_splits is None:
            args.reference_splits = str(f5_dir / "splits.json")
        if args.f5_source is None:
            args.f5_source = str(f5_dir)
        if args.stl_source is None:
            args.stl_source = str(stl_dir)
        run_audit(args)


if __name__ == "__main__":
    main()
