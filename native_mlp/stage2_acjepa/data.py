"""Frozen-CLIP teacher forcing: cache actual before/after block representations.

Legacy cache files are never reused. The only reused legacy helpers are
native-dictionary combination sampling and content fingerprints.
"""
from __future__ import annotations

import numpy as np
import torch

from ..common.model_io import get_vision_encoder_layers, load_hf_task_splits
from ..common.native_ops import atomic_torch_save, stream_mlp_inputs
from ..config import parse_layer_labels
from ..stage2_jepa.data import (
    _artifact_fingerprint, _hash_binary_support_only,
    _hash_weighted_combination, _sample_initial_weighted_combination,
)


def _hidden(out):
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unexpected CLIP block output {type(out)}")


@torch.no_grad()
def read_states(bundle, dictionary, pixels, rows, action_layer, obs_layer):
    """Read actual pre-MLP input and block output of the same current model."""
    states = {}
    with dictionary.bind_weighted_reference_skeleton(bundle.base_vision, rows) as model:
        def save_source(_m, _i, out):
            states["source"] = _hidden(out).detach().float().squeeze(0)
        def save_observation(_m, _i, out):
            states["observation"] = _hidden(out).detach().float().squeeze(0)
        _layers = get_vision_encoder_layers(model)
        h1 = _layers[action_layer].layer_norm2.register_forward_hook(save_source)
        h2 = _layers[obs_layer].register_forward_hook(save_observation)
        try:
            model(pixel_values=pixels)
        finally:
            h1.remove()
            h2.remove()
    if states["source"].shape != states["observation"].shape:
        raise RuntimeError("Unexpected source/observation token shape mismatch")
    return states["source"], states["observation"]


def _sample_observation(action_layer, step, L, rng):
    # Same loss and same predictor at all horizons. Cycle local, downstream,
    # and last-block observations; they are not encoder IDs.
    if step % 3 == 0 or action_layer == L - 1:
        return action_layer
    if step % 3 == 1:
        return int(rng.integers(action_layer + 1, L))
    return L - 1


@torch.no_grad()
def generate_split(cfg, dictionary, bundle, pool, active, heldout, num,
                   seed, validation, forbidden, device):
    rng = np.random.default_rng(seed)
    ids_all = {ell: dictionary.layers[ell].mask_matrix.any(dim=0).nonzero(
        as_tuple=True)[0].tolist() for ell in active}
    records, support, weighted = [], set(), set()
    for trajectory in range(num):
        task, image_id = pool[int(rng.integers(len(pool)))]
        pixels = image_id[None].to(device=device, dtype=torch.float32)
        gamma = float(rng.uniform(cfg.stage2.gamma_min, cfg.stage2.gamma_max))
        _, rows, _ = _sample_initial_weighted_combination(
            dictionary, active, active[0], rng, cfg.stage2.removal_min_k,
            cfg.stage2.removal_max_k, cfg.stage2.gamma_min, cfg.stage2.gamma_max, device,
        )
        for step in range(cfg.stage2.rollout_group_steps):
            sh, wh = _hash_binary_support_only(rows), _hash_weighted_combination(rows)
            if sh in forbidden:
                break
            possible = {}
            for ell in active:
                n_selected = int((rows[ell]>0).sum())
                if n_selected >= dictionary.layers[ell].native_width:
                    continue
                inactive = set((rows[ell] == 0).nonzero(as_tuple=True)[0].tolist())
                pool_l = [i for i in ids_all[ell] if i in inactive
                          and (validation or i not in heldout[ell])]
                if pool_l:
                    possible[ell] = pool_l
            if not possible:
                break
            ell = int(rng.choice(list(possible)))
            obs = _sample_observation(ell, trajectory+step, cfg.num_layers, rng)
            available = possible[ell]
            n = min(cfg.stage2.candidates_per_context, len(available))
            must = [i for i in available if i in heldout[ell]]
            chosen = rng.choice(must, size=min(len(must), (n+1)//2), replace=False).tolist() if must else []
            rest = [i for i in available if i not in set(chosen)]
            chosen += rng.choice(rest, size=n-len(chosen), replace=False).tolist()

            source, before = read_states(bundle, dictionary, pixels, rows, ell, obs)
            deltas = []
            for uid in chosen:
                changed = dict(rows)
                changed[ell] = rows[ell].clone()
                changed[ell][uid] = gamma
                _, after = read_states(bundle, dictionary, pixels, changed, ell, obs)
                # Compute the real intervention difference in float32 BEFORE
                # caching. No target-side learned projection can collapse.
                deltas.append((after-before).cpu())
            records.append({
                "trajectory": trajectory, "prefix": step,
                "action_layer": ell, "observation_layer": obs,
                "candidate_ids": torch.tensor(chosen, dtype=torch.long),
                "candidate_heldout": torch.tensor([i in heldout[ell] for i in chosen]),
                "gamma": gamma, "source": source.cpu(), "before": before.cpu(),
                "delta": torch.stack(deltas), "support_hash": sh, "weighted_hash": wh,
            })
            support.add(sh)
            weighted.add(wh)
            rows[ell][int(rng.choice(chosen))] = gamma
        if (trajectory + 1) % max(1, num // 8) == 0 or trajectory + 1 == num:
            split_name = "val" if validation else "train"
            print(f"[acjepa-cache] {split_name} traj {trajectory + 1}/{num} contexts={len(records)}", flush=True)
    return records, support, weighted


@torch.no_grad()
def load_or_build(cfg, dictionary, bundle, device):
    active = list(parse_layer_labels(cfg.stage2.active_layers, cfg.num_layers))
    c = cfg.stage2
    if not active or not 0 < c.gamma_min <= c.gamma_max or c.rollout_group_steps < 1:
        raise ValueError("Invalid active layers, strength range, or prefix count")
    if c.train_trajectories < 1 or c.val_unseen_trajectories < 1 or c.candidates_per_context < 2:
        raise ValueError("Need nonempty train/val and at least two candidates per context")
    meta = {
        "architecture": "frozen_clip_state_acjepa_v1",
        "dictionary": _artifact_fingerprint(dictionary.state_dict()),
        "base": _artifact_fingerprint(bundle.base_vision.state_dict()),
        "processor": bundle.image_processor.to_dict(),
        "tasks": list(dictionary.registered_tasks), "active": active,
        "datasets": {t: cfg.registry.hf_dataset_ids[t] for t in dictionary.registered_tasks},
        "ref": c.ref_images_total, "seed": c.seed,
        "n_train": c.train_trajectories, "n_val": c.val_unseen_trajectories,
        "steps": c.rollout_group_steps, "candidates": c.candidates_per_context,
        "gamma": [c.gamma_min,c.gamma_max], "heldout": c.heldout_primitive_fraction,
        "removal": [c.removal_min_k,c.removal_max_k],
        "num_tokens": cfg.num_tokens, "d_model": cfg.d_model,
    }
    cache = cfg.work_path / "stage2_acjepa_caches" / (
        "acjepa_" + _artifact_fingerprint(meta)[:20] + ".pt"
    )
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        if payload.get("meta") == meta:
            print(f"[acjepa-cache] loaded existing cache: {cache}", flush=True)
            return payload

    print(f"[acjepa-cache] building cache: {cache} (train_traj={c.train_trajectories}, val_traj={c.val_unseen_trajectories}, steps={c.rollout_group_steps}, cand={c.candidates_per_context}, ref={c.ref_images_total})", flush=True)
    rng = np.random.default_rng(c.seed)
    tasks = list(dictionary.registered_tasks)
    train_pool, val_pool, refs = [], [], {}
    nr, remainder = divmod(c.ref_images_total, len(tasks))
    for pos, task in enumerate(tasks):
        ds, _, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        ids = rng.permutation(len(ds)).tolist()
        nv = min(max(c.val_unseen_trajectories * 3, 16), len(ids)//3)
        nt = min(max(c.train_trajectories * 3, 32), len(ids)-nv)
        vi, ti = ids[:nv], ids[nv:nv+nt]
        ri = ti[:min(len(ti),nr+int(pos<remainder))]
        if ri:
            refs[task] = torch.stack([ds[i][0].float() for i in ri])
        train_pool.extend((task, ds[i][0].float()) for i in ti)
        val_pool.extend((task, ds[i][0].float()) for i in vi)
    if not refs or not train_pool or not val_pool:
        raise RuntimeError("Cannot construct disjoint image pools and reference states")
    lists = {ell: [] for ell in active}
    for task, pixels in refs.items():
        with dictionary.bind_to_vision_model(bundle.base_vision, task) as model:
            stream_mlp_inputs(
                model, pixels.to(device=device, dtype=torch.float32),
                lambda ell,h: lists[ell].append(h.detach().float().cpu()) if ell in lists else None,
            )
    reference = {ell: torch.cat(parts, dim=0) for ell,parts in lists.items()}
    heldout = {}
    for ell in active:
        available = dictionary.layers[ell].mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].cpu().numpy()
        n = min(max(0,int(round(len(available)*c.heldout_primitive_fraction))), max(0,len(available)-1))
        heldout[ell] = set(map(int,rng.choice(available,size=n,replace=False)))

    train, ts, tw = generate_split(cfg,dictionary,bundle,train_pool,active,heldout,
                                    c.train_trajectories,c.seed+11,False,set(),device)
    val, vs, vw = generate_split(cfg,dictionary,bundle,val_pool,active,heldout,
                                  c.val_unseen_trajectories,c.seed+29,True,ts,device)
    if not train or not val:
        raise RuntimeError("Empty rollout split")
    if ts & vs or tw & vw:
        raise RuntimeError("Combination leakage")
    if any(bool(r["candidate_heldout"].any()) for r in train):
        raise RuntimeError("Held-out action appeared in training")
    # One global train-only scale; no per-sample amplitude normalization.
    scale = sum(float(r["delta"].abs().sum(dtype=torch.float64)) for r in train) / sum(
        r["delta"].numel() for r in train)
    if not scale > 0:
        raise RuntimeError("Every teacher intervention is exactly zero")
    payload = {"meta":meta,"cache_path":str(cache),"active_layers":active,
               "reference":reference,"train":train,"val":val,"scale":scale,
               "isolation":{"disjoint_image_pools":True,"support_overlap":0,
                            "weighted_overlap":0,"heldout_candidates_in_train":0,
                            "heldout_action_counts":{str(k):len(v) for k,v in heldout.items()}}}
    atomic_torch_save(cache,payload)
    return payload
