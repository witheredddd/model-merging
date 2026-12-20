"""Native data adapter. Training never reads legacy Stage-2 pools or encoders.

Each frozen expert sees the SAME task-balanced probe pictures. Expert identity
means computational environment, NOT the image's dataset label. IDs and
membership stay strictly in this teacher/sampling module.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .core import Observation, quick_gelu, native_effect, ln_effect


@dataclass
class Partition:
    h: torch.Tensor          # CPU, FP32 [N,T,D]
    full: torch.Tensor       # actual post-B10 residual, CPU FP32
    env: np.ndarray          # [N], expert environment (teacher only)
    image: np.ndarray        # [N], original picture identity, shared across environments
    active: np.ndarray | None = None  # [N,K], actual intervention threshold


@dataclass
class NativeData:
    parts: dict[str, Partition]
    r: torch.Tensor          # [K,D] frozen selected native atoms
    b: torch.Tensor
    w: torch.Tensor
    membership: np.ndarray   # [E,K] from Stage-1 dictionary
    atom_ids: np.ndarray     # original global atom IDs
    kind: np.ndarray         # 0 shared, 1 Cars only, 2 MNIST only
    ln_weight: torch.Tensor
    ln_bias: torch.Tensor
    ln_eps: float
    threshold: float
    provenance: dict

    @property
    def device(self):
        return self.r.device

    @torch.no_grad()
    def observe(self, part, atoms, rows):
        """One true native ablation per (physical image, expert, atom).
        atoms [B], rows [B,C]; outputs all tokens. No fallbacks, no fake activations.
        """
        p = self.parts[part]
        atoms, rows = np.asarray(atoms, dtype=np.int64), np.asarray(rows, dtype=np.int64)
        if rows.ndim != 2 or len(rows) != len(atoms):
            raise ValueError("expected aligned atom / image rows")
        n, c = rows.shape
        rid = rows.reshape(-1)
        aid = np.repeat(atoms, c)
        if not self.membership[p.env[rid], aid].all():
            raise ValueError("attempted native ablation of a non-member atom")
        idx = torch.from_numpy(rid)
        a = torch.from_numpy(aid).to(self.device)
        h = p.h.index_select(0, idx).to(self.device)
        full = p.full.index_select(0, idx).to(self.device)
        eff = native_effect(h, self.r[a], self.b[a], self.w[a])
        bg = full - eff
        d = (F.layer_norm(full, (full.shape[-1],), self.ln_weight, self.ln_bias, self.ln_eps)
             - F.layer_norm(bg, (bg.shape[-1],), self.ln_weight, self.ln_bias, self.ln_eps))
        return Observation(h, bg, d).reshape(n, c)

    @torch.no_grad()
    def donor_delta(self, donor_atoms, query: Observation):
        """Counterfactual native replacement, UNMASKED, on target's exact background.
        This is a downstream diagnostic only; it is NOT a teacher observed activation.
        """
        ix = torch.as_tensor(donor_atoms, dtype=torch.long, device=self.device)
        r, b, w = self.r[ix], self.b[ix], self.w[ix]
        a = quick_gelu(torch.einsum("bqtd,bd->bqt", query.h, r) + b[:, None, None])
        return ln_effect(query.background, a[..., None]*w[:, None, None, :],
                         self.ln_weight, self.ln_bias, self.ln_eps)


@torch.no_grad()
def screen_active(data: NativeData, partition: str, img_chunk=4, atom_chunk=32):
    """Exact full-vector LN differences. Norm used ONLY to select real active samples."""
    p = data.parts[partition]
    N, K, D = len(p.h), len(data.r), data.r.shape[-1]
    out = np.zeros((N, K), dtype=bool)
    dev = data.device
    for i in range(0, N, img_chunk):
        h, full = p.h[i:i+img_chunk].to(dev), p.full[i:i+img_chunk].to(dev)
        env = p.env[i:i+len(h)]
        base = F.layer_norm(full, (D,), data.ln_weight, data.ln_bias, data.ln_eps)
        # Do not compute non-member columns if none of these states can contain them.
        for j in range(0, K, atom_chunk):
            end = min(j+atom_chunk, K)
            allowed = data.membership[env, j:end]
            if not allowed.any():
                continue
            gate = quick_gelu(F.linear(h, data.r[j:end], data.b[j:end]))
            eff = gate.transpose(1, 2)[..., None] * data.w[None, j:end, None]
            bg = full[:, None] - eff
            dm = base[:, None] - F.layer_norm(bg, (D,), data.ln_weight, data.ln_bias, data.ln_eps)
            norms = dm.flatten(-2).norm(dim=-1)
            out[i:i+len(h), j:end] = (norms >= data.threshold).cpu().numpy() & allowed
    p.active = out
    return out


def active_image_count(p: Partition, atom):
    return len(np.unique(p.image[np.flatnonzero(p.active[:, atom])]))


def choose_rows(p: Partition, atom, count, rng, exclude=(), include=None):
    """Uniform random active observations, at most one per ORIGINAL picture."""
    rows = np.flatnonzero(p.active[:, atom])
    blocked = set(int(x) for x in exclude)
    picked = []
    if include is not None:
        include = int(include)
        if not p.active[include, atom] or int(p.image[include]) in blocked:
            raise ValueError("invalid shared query anchor")
        picked.append(include)
        blocked.add(int(p.image[include]))
    for row in rng.permutation(rows):
        if len(picked) >= count:
            break
        key = int(p.image[row])
        if key not in blocked:
            picked.append(int(row))
            blocked.add(key)
    if len(picked) != count:
        raise ValueError(f"insufficient distinct active images: atom={atom}, need={count}, got={len(picked)}")
    return np.asarray(picked, dtype=np.int64)


def atom_splits(data, min_train, seed):
    """Eligibility and atom split depend exclusively on train observations."""
    rng = np.random.default_rng(seed)
    tr, va, unseen = [], [], []
    counts = {}
    for kind in (0, 1, 2):
        pool = np.flatnonzero(data.kind == kind)
        good = np.asarray([a for a in pool if active_image_count(data.parts["train"], a) >= min_train],
                          dtype=np.int64)
        counts[str(kind)] = {"candidate": len(pool), "eligible_train": len(good)}
        if len(good) < 3:
            raise RuntimeError(f"kind {kind}: {len(good)} eligible atoms; collect additional probes")
        order = rng.permutation(good)
        nv = max(1, int(round(0.125*len(good))))
        nt = max(1, int(round(0.125*len(good))))
        va.extend(order[:nv]); unseen.extend(order[nv:nv+nt]); tr.extend(order[nv+nt:])
    result = {k: rng.permutation(np.asarray(v, dtype=np.int64))
              for k, v in (("train", tr), ("val", va), ("unseen", unseen))}
    assert not (set(result["train"]) & set(result["val"]))
    assert not (set(result["train"]) & set(result["unseen"]))
    assert not (set(result["val"]) & set(result["unseen"]))
    return result, counts


def train_episode(data, atoms, ctx, qry, rng):
    """Two independent active contexts and a third active query.
    Common co-active query states are selected when they exist, to give the
    decoder a real reason to use z on equal H inputs. All atoms still get visited.
    """
    p = data.parts["train"]
    atoms = np.asarray(atoms, dtype=np.int64)
    anchors = np.full(len(atoms), -1, dtype=np.int64)
    remaining = list(range(len(atoms)))
    while remaining:
        # Sample a common genuinely active state for as many remaining atoms as possible,
        # with randomized choice amongst the best supported states.
        counts = p.active[:, atoms[remaining]].sum(1)
        best = np.flatnonzero(counts == counts.max())
        row = int(rng.choice(best))
        assigned = [i for i in remaining if p.active[row, atoms[i]]]
        if not assigned:
            raise RuntimeError("training atom with no actual activation")
        anchors[assigned] = row
        assigned = set(assigned)
        remaining = [i for i in remaining if i not in assigned]
    a, b, q = [], [], []
    for atom, anchor in zip(atoms, anchors):
        sel = choose_rows(p, int(atom), qry+2*ctx, rng, include=anchor)
        q.append(sel[:qry]); a.append(sel[qry:qry+ctx]); b.append(sel[qry+ctx:])
        assert len(np.unique(p.image[sel])) == len(sel)
    return (data.observe("train", atoms, np.stack(a)),
            data.observe("train", atoms, np.stack(b)),
            data.observe("train", atoms, np.stack(q)))


def eval_plan(data, atoms, prefix, ctx, qry, seed):
    """Held-out context and held-out query are globally disjoint image partitions."""
    rng = np.random.default_rng(seed)
    pc, pq = data.parts[prefix+"_ctx"], data.parts[prefix+"_qry"]
    if set(pc.image) & set(pq.image):
        raise RuntimeError("context/query physical-image overlap")
    ids, a, b, q, skipped = [], [], [], [], []
    for atom in np.asarray(atoms):
        if active_image_count(pc, atom) < 2*ctx or active_image_count(pq, atom) < qry:
            skipped.append(int(atom))
            continue
        c = choose_rows(pc, atom, 2*ctx, rng)
        ids.append(atom); a.append(c[:ctx]); b.append(c[ctx:])
        q.append(choose_rows(pq, atom, qry, rng))
    return {"atoms": np.asarray(ids, dtype=np.int64), "a": a, "b": b, "q": q,
            "requested": len(atoms), "skipped_atoms": skipped}


@torch.no_grad()
def _capture(vision, pixels, device, layer_index, layers_fn, batch_size):
    layers = layers_fn(vision)
    hs, bs, buf = [], [], {}
    def capture_h(_m, _i, out):
        buf["h"] = out.detach()
    def capture_b(_m, _i, out):
        z = out[0] if isinstance(out, (tuple, list)) else out
        if not isinstance(z, torch.Tensor):
            raise TypeError("unexpected ViT layer output")
        buf["b"] = z.detach()
    hooks = [layers[layer_index].layer_norm2.register_forward_hook(capture_h),
             layers[layer_index].register_forward_hook(capture_b)]
    try:
        for chunk in pixels.split(batch_size):
            buf.clear()
            with torch.autocast(device_type=device.type, enabled=False):
                vision(pixel_values=chunk.to(device=device, dtype=torch.float32))
            h, b = buf["h"], buf["b"]
            if h.dtype != torch.float32 or b.dtype != torch.float32:
                raise RuntimeError("native capture did not execute in FP32")
            hs.append(h.cpu()); bs.append(b.cpu())
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat(hs), torch.cat(bs)


def build_native_data(args, device):
    """Only imports stable native_mlp checkpoint/data interfaces, NOT old Stage-2 code."""
    from ..common.model_io import load_frozen_base_bundle, load_hf_task_splits, get_vision_encoder_layers
    from ..config import native_mlp_default_config
    from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    if args.dictionary_ckpt:
        cfg.stage2.dictionary_ckpt = str(args.dictionary_ckpt)
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    tasks = ("cars", "mnist")
    print(f"[capture] Stage-1 checkpoint: {ckpt}", flush=True)
    bundle = load_frozen_base_bundle(cfg, list(tasks), device=device)
    vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location=device)
    dictionary = dictionary.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    l = dictionary.layers[args.layer-1]
    masks_all = np.stack([l.mask_matrix[l.task_id(t)].detach().bool().cpu().numpy()
                          for t in tasks])
    rng = np.random.default_rng(args.seed)
    groups = [np.flatnonzero(masks_all.all(0)),
              np.flatnonzero(masks_all[0] & ~masks_all[1]),
              np.flatnonzero(masks_all[1] & ~masks_all[0])]
    caps = [args.max_shared, args.max_private, args.max_private]
    chosen = [rng.choice(g, min(len(g), cap) if cap else len(g), replace=False)
              for g, cap in zip(groups, caps)]
    atoms = np.concatenate(chosen).astype(np.int64)
    if len(atoms) == 0:
        raise RuntimeError("no native atoms selected")
    kind = np.concatenate([np.full(len(a), k, dtype=np.int64) for k,a in enumerate(chosen)])
    ix = torch.from_numpy(atoms).to(device)
    r, b, w = (v.detach().index_select(0, ix).float().contiguous()
                for v in (l.r, l.b1, l.w))
    b = b.reshape(-1)
    probe_ln = get_vision_encoder_layers(vision)[args.layer].layer_norm1
    lw = probe_ln.weight.detach().float().clone()
    lb = probe_ln.bias.detach().float().clone()
    leps = float(probe_ln.eps)
    # Every raw picture is evaluated in BOTH frozen expert environments.
    # Distinct global physical-image IDs are assigned before duplicating environments.
    pixels = {s: [] for s in ("train", "val_ctx", "val_qry", "test_ctx", "test_qry")}
    image_records = {s: [] for s in pixels}
    for task in tasks:
        train_ds, test_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        sizes = (args.train_images, args.val_images, args.val_images)
        train_idx = rng.choice(len(train_ds), sum(sizes), replace=False)
        test_idx = rng.choice(len(test_ds), 2*args.test_images, replace=False)
        indices = dict(zip(("train","val_ctx","val_qry"), np.split(train_idx, np.cumsum(sizes)[:-1])))
        indices.update({"test_ctx":test_idx[:args.test_images],
                        "test_qry":test_idx[args.test_images:]})
        for split, ids in indices.items():
            ds = test_ds if split.startswith("test") else train_ds
            pixels[split].append(torch.stack([ds[int(i)][0] for i in ids]))
            image_records[split].extend([(task, "test" if split.startswith("test") else "train", int(i))
                                         for i in ids])
    records_flat = [tuple(v) for rows in image_records.values() for v in rows]
    assert len(records_flat) == len(set(records_flat)), "raw physical-image split overlap"
    raw_ids, offset = {}, 0
    for s in pixels:
        pixels[s] = torch.cat(pixels[s], 0)
        raw_ids[s] = np.arange(offset, offset+len(pixels[s]), dtype=np.int64)
        offset += len(pixels[s])

    captures = {s: [] for s in pixels}
    physical_oracle = []
    for env_id, task in enumerate(tasks):
        with dictionary.bind_to_vision_model(vision, task) as expert:
            expert.eval()
            ln_e = get_vision_encoder_layers(expert)[args.layer].layer_norm1
            if not (torch.equal(ln_e.weight.float(), lw) and torch.equal(ln_e.bias.float(), lb)
                    and float(ln_e.eps) == leps):
                raise RuntimeError("probe LN differs across experts; choose a common observation instrument")
            for split, px in pixels.items():
                print(f"[capture] {task} / {split}: {len(px)} physical pictures", flush=True)
                captures[split].append(_capture(expert, px, device, args.layer-1,
                        get_vision_encoder_layers, args.capture_batch))
            # Independent physical ablation: in the temporary in-memory dictionary,
            # zero ONE WRITE row and actually forward the same pixels again.
            # This is NOT the same subtraction formula evaluated twice.
            # Always restore that row; never write a dictionary checkpoint.
            h0, full0 = captures["train"][-1]
            for g in (0,env_id+1):
                candidates=np.flatnonzero(kind==g)
                if not len(candidates):
                    continue
                pos=int(candidates[0]); gid=int(atoms[pos])
                # Select real active probes for this interface contract (not training
                # feature statistics). Include different strengths of nonzero effect.
                magnitudes=[]
                for hs,bs in zip(h0.split(16),full0.split(16)):
                    hs,bs=hs.to(device),bs.to(device)
                    e=native_effect(hs,r[pos:pos+1].expand(len(hs),-1),
                                    b[pos:pos+1].expand(len(hs)),w[pos:pos+1].expand(len(hs),-1))
                    dm=F.layer_norm(bs,(bs.shape[-1],),lw,lb,leps)-F.layer_norm(bs-e,(bs.shape[-1],),lw,lb,leps)
                    magnitudes.extend(dm.flatten(1).norm(dim=1).cpu().tolist())
                magnitudes=np.asarray(magnitudes)
                eligible=np.flatnonzero(magnitudes>=args.active_threshold)
                if len(eligible):
                    ordered=eligible[np.argsort(magnitudes[eligible])]
                    take=ordered[np.linspace(0,len(ordered)-1,min(4,len(ordered))).round().astype(int)]
                else:
                    take=np.arange(min(4,len(h0)),dtype=np.int64)
                saved=l.w[gid].detach().clone()
                try:
                    with torch.no_grad():
                        l.w[gid].zero_()
                    h_without, full_without = _capture(expert,pixels["train"][take],device,
                                args.layer-1,get_vision_encoder_layers,args.capture_batch)
                finally:
                    with torch.no_grad():
                        l.w[gid].copy_(saved)
                ht=h0[take].to(device); bt=full0[take].to(device)
                e=native_effect(ht,r[pos:pos+1].expand(len(take),-1),
                                b[pos:pos+1].expand(len(take)),w[pos:pos+1].expand(len(take),-1))
                expected=F.layer_norm(bt,(bt.shape[-1],),lw,lb,leps)-F.layer_norm(bt-e,(bt.shape[-1],),lw,lb,leps)
                actual=F.layer_norm(bt,(bt.shape[-1],),lw,lb,leps)-F.layer_norm(full_without.to(device),(bt.shape[-1],),lw,lb,leps)
                en=expected.flatten(1).square().sum(1)
                ok=en>=args.active_threshold**2
                m={"environment":task,"atom_id":gid,"n_images":len(take),
                   "active_count":int(ok.sum()),
                   "input_max_abs_error":float((h0[take]-h_without).abs().max()),
                   "delta_max_abs_error":float((actual-expected).abs().max()),
                   "active_max_relative_squared_error":float(((actual-expected).flatten(1).square().sum(1)[ok]/en[ok]).max()) if bool(ok.any()) else None}
                physical_oracle.append(m)
                if m["input_max_abs_error"]>1e-4 or m["delta_max_abs_error"]>2e-3 or (
                    m["active_max_relative_squared_error"] is not None and m["active_max_relative_squared_error"]>1e-3):
                    raise RuntimeError(f"actual zero-write forward disagrees with cached intervention: {m}")
    if not any(m["active_count"] for m in physical_oracle):
        raise RuntimeError("physical ablation oracle found no genuinely active probe; expand training pictures")
    parts = {}
    for split in captures:
        parts[split] = Partition(torch.cat([v[0] for v in captures[split]]),
                                 torch.cat([v[1] for v in captures[split]]),
                                 np.repeat(np.arange(2), len(raw_ids[split])),
                                 np.tile(raw_ids[split], 2))
        if tuple(parts[split].h.shape[-2:]) != (197, 768):
            raise RuntimeError("CLIP ViT-B/16 all-token contract violated")
    data = NativeData(parts, r, b, w, masks_all[:, atoms], atoms, kind, lw, lb, leps,
                      args.active_threshold, {"dictionary_ckpt": str(ckpt),
                          "layer": args.layer, "tasks": list(tasks),
                          "physical_image_records": image_records, "physical_forward_ablation_oracle": physical_oracle,
                          "base_repository_reference": "ce16383f5ebcbbaff87800111c251cc40215ac3c"})
    del pixels, captures, vision, dictionary, bundle
    if device.type == "cuda":
        torch.cuda.empty_cache()
    # Only train/val used before selecting the best checkpoint.
    for split in ("train", "val_ctx", "val_qry"):
        print(f"[screen] exact native activation: {split}", flush=True)
        screen_active(data, split, args.screen_images, args.screen_atoms)
    return data
