"""Real single- and multi-primitive 2-layer counterfactual subgraph dataset builder."""
from __future__ import annotations

import numpy as np
import torch
from ..common.model_io import load_hf_task_splits
from ..common.native_ops import atomic_torch_save
from ..config import parse_layer_labels
from ..stage2_jepa.data import (
    _artifact_fingerprint,
    _hash_binary_support_only,
    _hash_weighted_combination,
    _sample_initial_weighted_combination,
)
from .data import bind_nodes, capture_inputs, native_arrays, sample_nodes
from .model import raw_edge_strength

SCHEMA = 'native_rw_subgraph_ac_v1'


def _build_actions(chosen, rng, g_min, g_max, k_actions=8):
    """Build 4 single-primitive + 4 multi-primitive (|S|=2,2,3,4) joint actions."""
    n = len(chosen)
    templates = [
        [0], [1], [2], [3],
        [0, 1], [2, 3],
        [0, 2, 4],
        [1, 3, 4, 5],
    ]
    actions = []
    seen = set()
    for tpl in templates:
        if len(actions) >= k_actions:
            break
        if max(tpl) < n:
            ids = tuple(chosen[i] for i in tpl)
            if ids not in seen:
                seen.add(ids)
                actions.append(list(ids))
    # Fallback for tiny synthetic dictionaries with < 6 inactive candidates.
    for size in (1, 2, 3, 4):
        if len(actions) >= k_actions or size > n:
            continue
        for start in range(n):
            if len(actions) >= k_actions:
                break
            ids = tuple(chosen[(start + j) % n] for j in range(size))
            if len(set(ids)) == size and frozenset(ids) not in {frozenset(a) for a in actions}:
                actions.append(list(ids))
    gammas = [[float(rng.uniform(g_min, g_max)) for _ in a] for a in actions]
    return actions, gammas


def _sample_bg(
    dictionary, active, ell, obs1, obs2, chosen_t, v1_t, v1_set, w1, v2_t, v2_set, w2,
    reserve_slots, rng, c, device, forbidden, max_tries=16,
):
    nw_ell = dictionary.layers[ell].native_width
    nw_1 = dictionary.layers[obs1].native_width
    nw_2 = dictionary.layers[obs2].native_width if obs2 is not None else None
    for _ in range(max_tries):
        _, rows_c, _ = _sample_initial_weighted_combination(
            dictionary, active, ell, rng,
            c.removal_min_k, c.removal_max_k, c.gamma_min, c.gamma_max, device,
        )
        # Ensure all candidate atoms are inactive and leave room for max |S|.
        row_l = rows_c[ell].clone()
        row_l[chosen_t] = 0.0
        act_l = (row_l > 0).nonzero(as_tuple=True)[0]
        max_bg_l = max(1, nw_ell - reserve_slots)
        if len(act_l) > max_bg_l:
            drop = rng.choice(act_l.cpu().numpy(), size=len(act_l) - max_bg_l, replace=False)
            row_l[torch.as_tensor(drop, dtype=torch.long, device=device)] = 0.0
        rows_c[ell] = row_l

        # Lock fixed receiver pools and weights.
        for obs, vt, vset, wt, nw in [(obs1, v1_t, v1_set, w1, nw_1)] + (
            [(obs2, v2_t, v2_set, w2, nw_2)] if obs2 is not None else []
        ):
            ro = rows_c[obs].clone()
            ro[vt] = wt
            act_o = (ro > 0).nonzero(as_tuple=True)[0]
            excess = len(act_o) - nw
            if excess > 0:
                droppable = [int(i) for i in act_o.cpu().tolist() if int(i) not in vset]
                if len(droppable) < excess:
                    break
                drop = rng.choice(droppable, size=excess, replace=False)
                ro[torch.as_tensor(drop, dtype=torch.long, device=device)] = 0.0
            rows_c[obs] = ro
        else:
            sh = _hash_binary_support_only(rows_c)
            if sh not in forbidden:
                return rows_c, sh, _hash_weighted_combination(rows_c)
    return None, None, None


@torch.no_grad()
def _generate_split(
    cfg, dictionary, bundle, pool, active, heldout, n_trajectories,
    seed, validation, forbidden, device, target_nodes,
    contexts_per_group=4, replicate_contexts_per_group=0, split_label=None,
):
    c = cfg.stage2
    total_ctx = contexts_per_group + replicate_contexts_per_group
    label = split_label or ('val' if validation else 'train')
    rng = np.random.default_rng(seed)
    known = {ell: dictionary.layers[ell].mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].tolist()
             for ell in active}
    max_layer = max(active)
    records, supports, weighted = [], set(), set()
    total_forwards = 0

    for traj in range(n_trajectories):
        _, rows_anchor, _ = _sample_initial_weighted_combination(
            dictionary, active, active[0], rng,
            c.removal_min_k, c.removal_max_k, c.gamma_min, c.gamma_max, device,
        )
        for step in range(c.rollout_group_steps):
            if _hash_binary_support_only(rows_anchor) in forbidden:
                break
            elig_ell = []
            for ell in active:
                if ell + 1 > max_layer or (ell + 1) not in active:
                    continue
                en_l = rows_anchor[ell] > 0
                inact_l = [i for i in known[ell] if (not bool(en_l[i])) and (validation or i not in heldout[ell])]
                en_1 = (rows_anchor[ell + 1] > 0).nonzero(as_tuple=True)[0].tolist()
                rec_1 = [i for i in en_1 if validation or i not in heldout[ell + 1]]
                if len(inact_l) >= 2 and len(rec_1) >= 2:
                    elig_ell.append((ell, inact_l, rec_1))
            if not elig_ell:
                break
            ell, inact_l, rec_1 = elig_ell[int(rng.integers(len(elig_ell)))]
            obs1 = ell + 1
            obs2 = ell + 2 if (ell + 2) in active else None
            rec_2 = None
            if obs2 is not None:
                en_2 = (rows_anchor[obs2] > 0).nonzero(as_tuple=True)[0].tolist()
                rec_2 = [i for i in en_2 if validation or i not in heldout[obs2]]
                if len(rec_2) < 2:
                    obs2, rec_2 = None, None

            chosen = sample_nodes(rng, inact_l, min(6, len(inact_l)), heldout[ell], validation)
            actions, gammas = _build_actions(chosen, rng, c.gamma_min, c.gamma_max, k_actions=8)
            reserve_slots = max(len(a) for a in actions)
            chosen_t = torch.as_tensor(chosen, dtype=torch.long, device=device)

            v1 = sample_nodes(rng, rec_1, target_nodes)
            v1_t = torch.as_tensor(v1, dtype=torch.long, device=device)
            v1_set = set(v1)
            r1, b1, w1 = native_arrays(dictionary, obs1, v1)
            wt1 = rows_anchor[obs1][v1_t].float().clone()

            if obs2 is not None:
                v2 = sample_nodes(rng, rec_2, target_nodes)
                v2_t = torch.as_tensor(v2, dtype=torch.long, device=device)
                v2_set = set(v2)
                r2, b2, w2 = native_arrays(dictionary, obs2, v2)
                wt2 = rows_anchor[obs2][v2_t].float().clone()
                hook_layers = [obs1, obs2]
            else:
                v2 = v2_t = v2_set = r2 = b2 = w2 = wt2 = None
                hook_layers = [obs1]

            img_idx = rng.choice(len(pool), size=total_ctx, replace=(len(pool) < total_ctx)).tolist()
            e1_list, e2_list = [], []
            g_sup, g_wt = [], []
            bg_ids_first, bg_wts_first = {}, {}
            for ci, ii in enumerate(img_idx):
                rows_c, sh, wh = _sample_bg(
                    dictionary, active, ell, obs1, obs2, chosen_t,
                    v1_t, v1_set, wt1, v2_t, v2_set, wt2,
                    reserve_slots, rng, c, device, forbidden,
                )
                if rows_c is None:
                    continue
                if not bg_ids_first:
                    for bl in range(max(min(active), ell - 1), min(max_layer, ell + 1) + 1):
                        act_b = (rows_c[bl] > 0).nonzero(as_tuple=True)[0].cpu().tolist()
                        if not validation:
                            act_b = [i for i in act_b if i not in heldout[bl]]
                        bg_ids_first[bl] = torch.tensor(act_b, dtype=torch.long)
                        bg_wts_first[bl] = rows_c[bl][bg_ids_first[bl].to(device)].detach().cpu().float()
                pixels = pool[ii][1][None].to(device=device, dtype=torch.float32)
                with bind_nodes(bundle.base_vision, dictionary, rows=rows_c) as m:
                    h_bef = capture_inputs(m, pixels, hook_layers)
                total_forwards += 1
                a_e1, a_e2 = [], []
                for act_ids, act_gs in zip(actions, gammas):
                    changed = dict(rows_c)
                    rl = rows_c[ell].clone()
                    for aid, gs in zip(act_ids, act_gs):
                        rl[aid] = gs
                    changed[ell] = rl
                    with bind_nodes(bundle.base_vision, dictionary, rows=changed) as m:
                        h_aft = capture_inputs(m, pixels, hook_layers)
                    total_forwards += 1
                    a_e1.append(raw_edge_strength(h_bef[obs1].squeeze(0), h_aft[obs1].squeeze(0), r1, b1, w1, wt1).cpu().float())
                    if obs2 is not None:
                        a_e2.append(raw_edge_strength(h_bef[obs2].squeeze(0), h_aft[obs2].squeeze(0), r2, b2, w2, wt2).cpu().float())
                e1_list.append(torch.stack(a_e1))
                if obs2 is not None:
                    e2_list.append(torch.stack(a_e2))
                g_sup.append(sh)
                g_wt.append(wh)

            if len(e1_list) < contexts_per_group:
                continue
            rec = {
                'trajectory': traj, 'prefix': step,
                'source_layer': ell, 'obs1_layer': obs1, 'obs2_layer': obs2,
                'action_ids': actions, 'action_gammas': gammas,
                'action_heldout': torch.tensor([any(i in heldout[ell] for i in a) for a in actions], dtype=torch.bool),
                'v1_ids': torch.tensor(v1, dtype=torch.long),
                'v1_weights': wt1.detach().cpu().float(),
                'v2_ids': torch.tensor(v2, dtype=torch.long) if v2 is not None else None,
                'v2_weights': wt2.detach().cpu().float() if wt2 is not None else None,
                'bg_active_ids': bg_ids_first,
                'bg_active_weights': bg_wts_first,
                'edge_strength_1': torch.stack(e1_list[:contexts_per_group]),
                'edge_strength_2': torch.stack(e2_list[:contexts_per_group]) if obs2 is not None else None,
                'support_hashes': g_sup[:contexts_per_group],
                'weighted_hashes': g_wt[:contexts_per_group],
            }
            if replicate_contexts_per_group > 0 and len(e1_list) == total_ctx:
                rec['rep_edge_strength_1'] = torch.stack(e1_list[contexts_per_group:])
                rec['rep_edge_strength_2'] = torch.stack(e2_list[contexts_per_group:]) if obs2 is not None else None
            records.append(rec)
            supports.update(g_sup)
            weighted.update(g_wt)
            # Advance rollout anchor with one chosen candidate.
            adv = actions[int(rng.integers(len(actions)))]
            if int((rows_anchor[ell] > 0).sum()) + len(adv) <= dictionary.layers[ell].native_width:
                for aid in adv:
                    rows_anchor[ell][aid] = float(rng.uniform(c.gamma_min, c.gamma_max))

        if (traj + 1) % 12 == 0 or traj + 1 == n_trajectories:
            print(f'[subgraph cache] {label} {traj + 1}/{n_trajectories} traj, {len(records)} groups, {total_forwards} forwards', flush=True)
    return records, supports, weighted


@torch.no_grad()
def load_or_build_subgraph_ac(
    cfg, dictionary, bundle, device, target_nodes=128, eval_target_nodes=256,
    contexts_per_group=4, eval_replicate_contexts=4,
):
    c = cfg.stage2
    active = list(parse_layer_labels(c.active_layers, cfg.num_layers))
    meta = {
        'schema': SCHEMA,
        'dictionary': _artifact_fingerprint(dictionary.state_dict()),
        'base': _artifact_fingerprint(bundle.base_vision.state_dict()),
        'processor': bundle.image_processor.to_dict(),
        'tasks': list(dictionary.registered_tasks),
        'datasets': {t: cfg.registry.hf_dataset_ids[t] for t in dictionary.registered_tasks},
        'active': active, 'ref': c.ref_images_total, 'seed': c.seed,
        'train': c.train_trajectories, 'val': c.val_unseen_trajectories,
        'steps': c.rollout_group_steps, 'target_nodes': target_nodes,
        'eval_target_nodes': eval_target_nodes, 'contexts_per_group': contexts_per_group,
        'eval_replicate_contexts': eval_replicate_contexts,
        'gamma': [c.gamma_min, c.gamma_max], 'heldout': c.heldout_primitive_fraction,
        'removal': [c.removal_min_k, c.removal_max_k],
        'num_tokens': cfg.num_tokens, 'd_model': cfg.d_model,
    }
    path = cfg.work_path / 'stage2_graphjepa_caches' / ('subgraph_ac_' + _artifact_fingerprint(meta)[:20] + '.pt')
    if path.exists():
        ds = torch.load(path, map_location='cpu', weights_only=False)
        if ds.get('meta') == meta:
            print(f'[subgraph cache] hit {path}', flush=True)
            return ds
    print(f'[subgraph cache] building {path}', flush=True)
    rng = np.random.default_rng(c.seed)
    train_pool, val_pool, refs = [], [], {}
    tasks = list(dictionary.registered_tasks)
    nr, rem = divmod(c.ref_images_total, len(tasks))
    for pos, task in enumerate(tasks):
        ds_task, _, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        ids = rng.permutation(len(ds_task)).tolist()
        nv = min(max(c.val_unseen_trajectories * 3, 16), len(ids) // 3)
        nt = min(max(c.train_trajectories * 3, 32), len(ids) - nv)
        vi, ti = ids[:nv], ids[nv:nv + nt]
        ri = ti[:min(len(ti), nr + int(pos < rem))]
        if ri:
            refs[task] = torch.stack([ds_task[i][0].float() for i in ri])
        train_pool.extend((task, ds_task[i][0].float()) for i in ti)
        val_pool.extend((task, ds_task[i][0].float()) for i in vi)
    lists = {ell: [] for ell in active}
    for task, pixels in refs.items():
        with bind_nodes(bundle.base_vision, dictionary, task=task) as model:
            for chunk in pixels.split(8):
                states = capture_inputs(model, chunk.to(device=device, dtype=torch.float32), active)
                for ell in active:
                    lists[ell].append(states[ell].cpu())
    reference = {ell: torch.cat(parts) for ell, parts in lists.items()}
    heldout = {}
    for ell in active:
        ids = dictionary.layers[ell].mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].cpu().numpy()
        n = min(max(0, int(round(len(ids) * c.heldout_primitive_fraction))), max(0, len(ids) - 2))
        heldout[ell] = set(map(int, rng.choice(ids, size=n, replace=False)))
    train, ts, tw = _generate_split(
        cfg, dictionary, bundle, train_pool, active, heldout, c.train_trajectories,
        c.seed + 11, False, set(), device, target_nodes,
        contexts_per_group=contexts_per_group, replicate_contexts_per_group=0, split_label='train_ac',
    )
    val, vs, vw = _generate_split(
        cfg, dictionary, bundle, val_pool, active, heldout, c.val_unseen_trajectories,
        c.seed + 29, True, ts, device, eval_target_nodes,
        contexts_per_group=contexts_per_group, replicate_contexts_per_group=eval_replicate_contexts, split_label='val_ac',
    )
    if not train or not val or ts & vs or tw & vw:
        raise RuntimeError('Empty or overlapping subgraph AC split')
    if any(bool(r['action_heldout'].any()) for r in train):
        raise RuntimeError('Held-out node in direct training action')
    ds = {
        'meta': meta, 'cache_path': str(path), 'active_layers': active,
        'reference': reference, 'train': train, 'val': val,
        'isolation': {
            'disjoint_image_pools': True,
            'support_overlap': 0,
            'weighted_overlap': 0,
            'heldout_sources_in_train': 0,
            'heldout_ids': {ell: sorted(ids) for ell, ids in heldout.items()},
            'contexts_per_group': contexts_per_group,
            'eval_replicate_contexts': eval_replicate_contexts,
        },
    }
    atomic_torch_save(path, ds)
    return ds
