"""Frozen native teacher for cross-context stable primitive-to-primitive edges.

Fixes each primitive group (U, V, gamma, receiver_weights) and measures real
interventions across M distinct (image, rest-of-background) contexts so static
encoding can target cross-context invariant connections T* instead of single-image
dynamic noise. Evaluation splits also measure an independent replicate Set B.
"""
from __future__ import annotations
from contextlib import contextmanager
import numpy as np
import torch
from ..config import parse_layer_labels
from ..common.model_io import load_hf_task_splits
from ..common.native_ops import atomic_torch_save
from ..stage1_dictionary.dictionary import _BoundWeightedMLP, _BoundDictionaryMLP
from ..stage2_jepa.data import (_artifact_fingerprint, _hash_binary_support_only,
                                _hash_weighted_combination, _sample_initial_weighted_combination)
from .model import raw_edge_strength

SCHEMA = 'native_rw_stable_specific_gap_v3'


def encoder_layers(model):
    for v in (model, getattr(model, 'vision_model', None)):
        if v is not None and hasattr(v, 'encoder') and hasattr(v.encoder, 'layers'):
            return v.encoder.layers
    raise AttributeError('Cannot find CLIP vision encoder layers')


@contextmanager
def bind_nodes(model, dictionary, *, rows=None, task=None):
    """Same native dictionary proxies; compatible with wrapped/unwrapped CLIP."""
    layers = encoder_layers(model)
    indices = list(rows) if rows is not None else range(len(layers))
    originals = {i: layers[i].mlp for i in indices}
    try:
        for i in indices:
            layers[i].mlp = (_BoundWeightedMLP(dictionary.layers[i], rows[i]) if rows is not None
                             else _BoundDictionaryMLP(dictionary.layers[i], task))
        yield model
    finally:
        for i, m in originals.items():
            layers[i].mlp = m


@torch.no_grad()
def capture_inputs(model, pixels, indices):
    """Actual post-LN2 inputs, never outputs of the block or a cached approximation."""
    out, handles = {}, []
    layers = encoder_layers(model)

    def hook_for(i):
        def save(_module, _args, h):
            out[i] = h.detach().float().clone()
        return save

    try:
        for i in indices:
            handles.append(layers[i].layer_norm2.register_forward_hook(hook_for(i)))
        model(pixel_values=pixels)
    finally:
        for handle in handles:
            handle.remove()
    if set(out) != set(indices):
        raise RuntimeError('Missing native MLP input hook')
    return out


def native_arrays(dictionary, ell, ids):
    layer = dictionary.layers[ell]
    ids = torch.as_tensor(ids, dtype=torch.long, device=layer.r.device)
    return (layer.r.detach().index_select(0, ids), layer.b1.detach().index_select(0, ids),
            layer.w.detach().index_select(0, ids))


def sample_nodes(rng, pool, n, heldout=frozenset(), prefer_heldout=False):
    pool = sorted(set(pool))
    n = min(n, len(pool)) if n else len(pool)
    first = [i for i in pool if i in heldout] if prefer_heldout else []
    chosen = rng.choice(first, size=min(len(first), (n + 1) // 2), replace=False).tolist() if first else []
    rest = [i for i in pool if i not in set(chosen)]
    chosen += rng.choice(rest, size=n - len(chosen), replace=False).tolist()
    rng.shuffle(chosen)
    return chosen


def _sample_context_background_for_group(
    dictionary, active, ell, obs, chosen_u_t, target_v_t, target_v_set,
    fixed_receiver_weight, rng, c, device, forbidden, max_tries=12,
):
    """Sample a fresh weighted background preserving inactive U and fixed-weight V."""
    nw_ell = dictionary.layers[ell].native_width
    nw_obs = dictionary.layers[obs].native_width
    for _ in range(max_tries):
        _, rows_c, _ = _sample_initial_weighted_combination(
            dictionary, active, ell, rng,
            c.removal_min_k, c.removal_max_k, c.gamma_min, c.gamma_max, device)
        row_ell = rows_c[ell].clone()
        row_ell[chosen_u_t] = 0.0
        active_ell = (row_ell > 0).nonzero(as_tuple=True)[0]
        if len(active_ell) >= nw_ell:
            drop_n = len(active_ell) - nw_ell + 1
            drop_idx = rng.choice(active_ell.cpu().numpy(), size=drop_n, replace=False)
            row_ell[torch.as_tensor(drop_idx, dtype=torch.long, device=device)] = 0.0
        rows_c[ell] = row_ell

        row_obs = rows_c[obs].clone()
        row_obs[target_v_t] = fixed_receiver_weight
        active_obs = (row_obs > 0).nonzero(as_tuple=True)[0]
        excess = len(active_obs) - nw_obs
        if excess > 0:
            droppable = [int(i) for i in active_obs.cpu().tolist() if int(i) not in target_v_set]
            if len(droppable) < excess:
                continue
            drop_idx = rng.choice(droppable, size=excess, replace=False)
            row_obs[torch.as_tensor(drop_idx, dtype=torch.long, device=device)] = 0.0
        rows_c[obs] = row_obs

        assert not bool((rows_c[ell][chosen_u_t] > 0).any())
        assert torch.equal(rows_c[obs][target_v_t], fixed_receiver_weight)
        assert int((rows_c[ell] > 0).sum().item()) < nw_ell
        assert int((rows_c[obs] > 0).sum().item()) <= nw_obs

        sh = _hash_binary_support_only(rows_c)
        if sh not in forbidden:
            return rows_c, sh, _hash_weighted_combination(rows_c)
    return None, None, None


@torch.no_grad()
def generate_split(cfg, dictionary, bundle, pool, active, heldout, n_trajectories,
                   seed, validation, forbidden, device, target_nodes,
                   contexts_per_group=4, replicate_contexts_per_group=0,
                   allowed_gaps=(1,), split_label=None):
    c = cfg.stage2
    gap_set = {int(g) for g in allowed_gaps}
    if not gap_set or any(g <= 0 for g in gap_set):
        raise ValueError('allowed_gaps must be a nonempty sequence of positive integers')
    if contexts_per_group < 1 or replicate_contexts_per_group < 0:
        raise ValueError('Need contexts_per_group >= 1 and replicate_contexts_per_group >= 0')
    total_ctx = contexts_per_group + replicate_contexts_per_group
    label = split_label or ('val' if validation else 'train')
    rng = np.random.default_rng(seed)
    known = {ell: dictionary.layers[ell].mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].tolist()
             for ell in active}
    records, supports, weighted = [], set(), set()
    total_measured_contexts = 0

    for trajectory in range(n_trajectories):
        _, rows_anchor, _ = _sample_initial_weighted_combination(
            dictionary, active, active[0], rng,
            c.removal_min_k, c.removal_max_k, c.gamma_min, c.gamma_max, device)
        gamma = float(rng.uniform(c.gamma_min, c.gamma_max))

        for step in range(c.rollout_group_steps):
            sh_a = _hash_binary_support_only(rows_anchor)
            if sh_a in forbidden:
                break
            sources, receivers = {}, {}
            for ell in active:
                enabled = rows_anchor[ell] > 0
                selected = enabled.nonzero(as_tuple=True)[0].tolist()
                inactive = set((~enabled).nonzero(as_tuple=True)[0].tolist())
                if int(enabled.sum()) < dictionary.layers[ell].native_width:
                    ids = [i for i in known[ell] if i in inactive and (validation or i not in heldout[ell])]
                    if ids:
                        sources[ell] = ids
                rec = [i for i in selected if validation or i not in heldout[ell]]
                if len(rec) >= 2:
                    receivers[ell] = rec
            possible_pairs = [
                (i, j)
                for i in sorted(sources)
                for j in sorted(receivers)
                if j > i and (j - i) in gap_set
            ]
            if not possible_pairs:
                break
            ell, obs = possible_pairs[int(rng.integers(len(possible_pairs)))]
            chosen = sample_nodes(rng, sources[ell], c.candidates_per_context, heldout[ell], validation)
            target = sample_nodes(rng, receivers[obs], target_nodes)
            chosen_t = torch.as_tensor(chosen, dtype=torch.long, device=device)
            target_t = torch.as_tensor(target, dtype=torch.long, device=device)
            target_set = set(target)
            r_v, b_v, w_v = native_arrays(dictionary, obs, target)
            fixed_weight = rows_anchor[obs][target_t].float().clone()
            assert bool((fixed_weight > 0).all())

            replace_img = len(pool) < total_ctx
            img_indices = rng.choice(len(pool), size=total_ctx, replace=replace_img).tolist()

            all_edges = []
            group_supports, group_weighted = [], []
            for img_idx in img_indices:
                rows_m, sh_m, wh_m = _sample_context_background_for_group(
                    dictionary, active, ell, obs, chosen_t, target_t, target_set,
                    fixed_weight, rng, c, device, forbidden)
                if rows_m is None:
                    break
                _, image = pool[int(img_idx)]
                pixels = image[None].to(device=device, dtype=torch.float32)
                with bind_nodes(bundle.base_vision, dictionary, rows=rows_m) as model:
                    before = capture_inputs(model, pixels, [ell, obs])
                h_v = before[obs][0]
                if h_v.shape != (cfg.num_tokens, cfg.d_model):
                    raise ValueError('Expected full, aligned CLIP token matrices')
                edges_m = []
                for uid in chosen:
                    changed = dict(rows_m)
                    changed[ell] = rows_m[ell].clone()
                    changed[ell][uid] = gamma
                    with bind_nodes(bundle.base_vision, dictionary, rows=changed) as model:
                        after = capture_inputs(model, pixels, [obs])[obs][0]
                    edges_m.append(raw_edge_strength(h_v, after, r_v, b_v, w_v, fixed_weight).cpu())
                all_edges.append(torch.stack(edges_m))
                group_supports.append(sh_m)
                group_weighted.append(wh_m)

            if len(all_edges) < contexts_per_group:
                continue
            primary_edges = torch.stack(all_edges[:contexts_per_group])
            rec = {
                'trajectory': trajectory, 'prefix': step, 'source_layer': ell, 'target_layer': obs,
                'source_ids': torch.tensor(chosen, dtype=torch.long),
                'target_ids': torch.tensor(target, dtype=torch.long),
                'source_heldout': torch.tensor([i in heldout[ell] for i in chosen], dtype=torch.bool),
                'target_heldout': torch.tensor([i in heldout[obs] for i in target], dtype=torch.bool),
                'gamma': gamma,
                'receiver_weight': fixed_weight.cpu(),
                'edge_strength': primary_edges,
                'support_hashes': group_supports[:contexts_per_group],
                'weighted_hashes': group_weighted[:contexts_per_group],
            }
            if replicate_contexts_per_group > 0 and len(all_edges) == total_ctx:
                rec['replicate_edge_strength'] = torch.stack(all_edges[contexts_per_group:])
                rec['replicate_support_hashes'] = group_supports[contexts_per_group:]
                rec['replicate_weighted_hashes'] = group_weighted[contexts_per_group:]
            records.append(rec)
            supports.update(group_supports)
            weighted.update(group_weighted)
            total_measured_contexts += len(all_edges)
            rows_anchor[ell][int(rng.choice(chosen))] = gamma

        if (trajectory + 1) % 8 == 0 or trajectory + 1 == n_trajectories:
            print(f'[graphjepa cache] {label} {trajectory + 1}/{n_trajectories} trajectories, '
                  f'{len(records)} groups, {total_measured_contexts} forward contexts', flush=True)
    return records, supports, weighted


@torch.no_grad()
def load_or_build(cfg, dictionary, bundle, device, target_nodes, eval_target_nodes,
                  contexts_per_group=4, eval_replicate_contexts=4,
                  train_gaps=(1,), extra_eval_gaps=(2,)):
    c = cfg.stage2
    active = list(parse_layer_labels(c.active_layers, cfg.num_layers))
    train_gaps = tuple(sorted({int(g) for g in train_gaps}))
    extra_eval_gaps = tuple(sorted({int(g) for g in extra_eval_gaps}))
    if not train_gaps or any(g <= 0 for g in train_gaps + extra_eval_gaps):
        raise ValueError('Positive train_gaps required and all gaps must be positive')
    if len(active) < 2 or min(c.train_trajectories, c.val_unseen_trajectories,
                              c.candidates_per_context, c.rollout_group_steps,
                              c.ref_images_total, contexts_per_group) < 1:
        raise ValueError('Need at least two layers and nonempty sampling budgets')
    if not 0 < c.gamma_min <= c.gamma_max or any(n != 0 and n < 2 for n in (target_nodes, eval_target_nodes)):
        raise ValueError('Positive gamma, and >=2 or 0 (=all) receiver nodes required')
    meta = {
        'schema': SCHEMA,
        'dictionary': _artifact_fingerprint(dictionary.state_dict()),
        'base': _artifact_fingerprint(bundle.base_vision.state_dict()),
        'processor': bundle.image_processor.to_dict(),
        'tasks': list(dictionary.registered_tasks),
        'datasets': {t: cfg.registry.hf_dataset_ids[t] for t in dictionary.registered_tasks},
        'active': active, 'ref': c.ref_images_total, 'seed': c.seed,
        'train': c.train_trajectories, 'val': c.val_unseen_trajectories,
        'steps': c.rollout_group_steps, 'candidates': c.candidates_per_context,
        'target_nodes': target_nodes, 'eval_target_nodes': eval_target_nodes,
        'contexts_per_group': contexts_per_group, 'eval_replicate_contexts': eval_replicate_contexts,
        'train_gaps': list(train_gaps), 'extra_eval_gaps': list(extra_eval_gaps),
        'gamma': [c.gamma_min, c.gamma_max], 'heldout': c.heldout_primitive_fraction,
        'removal': [c.removal_min_k, c.removal_max_k],
        'num_tokens': cfg.num_tokens, 'd_model': cfg.d_model,
    }
    path = cfg.work_path / 'stage2_graphjepa_caches' / ('graphjepa_' + _artifact_fingerprint(meta)[:20] + '.pt')
    if path.exists():
        ds = torch.load(path, map_location='cpu', weights_only=False)
        if ds.get('meta') == meta:
            print(f'[graphjepa cache] hit {path}', flush=True)
            return ds
    print(f'[graphjepa cache] building {path} (M={contexts_per_group}, M_rep={eval_replicate_contexts}, '
          f'train_gaps={train_gaps}, extra_eval_gaps={extra_eval_gaps})', flush=True)
    rng = np.random.default_rng(c.seed)
    train_pool, val_pool, refs = [], [], {}
    tasks = list(dictionary.registered_tasks)
    nr, remainder = divmod(c.ref_images_total, len(tasks))
    for pos, task in enumerate(tasks):
        ds_task, _, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        ids = rng.permutation(len(ds_task)).tolist()
        nv = min(max(c.val_unseen_trajectories * 3, 16), len(ids) // 3)
        nt = min(max(c.train_trajectories * 3, 32), len(ids) - nv)
        vi, ti = ids[:nv], ids[nv:nv + nt]
        ri = ti[:min(len(ti), nr + int(pos < remainder))]
        if ri:
            refs[task] = torch.stack([ds_task[i][0].float() for i in ri])
        train_pool.extend((task, ds_task[i][0].float()) for i in ti)
        val_pool.extend((task, ds_task[i][0].float()) for i in vi)
    if not refs or not train_pool or not val_pool:
        raise RuntimeError('Empty disjoint image pools')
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
    train, ts, tw = generate_split(
        cfg, dictionary, bundle, train_pool, active, heldout, c.train_trajectories,
        c.seed + 11, False, set(), device, target_nodes,
        contexts_per_group=contexts_per_group, replicate_contexts_per_group=0,
        allowed_gaps=train_gaps, split_label='train_gap' + '_'.join(map(str, train_gaps)))
    val, vs, vw = generate_split(
        cfg, dictionary, bundle, val_pool, active, heldout, c.val_unseen_trajectories,
        c.seed + 29, True, ts, device, eval_target_nodes,
        contexts_per_group=contexts_per_group, replicate_contexts_per_group=eval_replicate_contexts,
        allowed_gaps=train_gaps, split_label='val_gap' + '_'.join(map(str, train_gaps)))
    if not train or not val or ts & vs or tw & vw:
        raise RuntimeError('Empty or overlapping primary graph rollout split')
    if any(bool(r['source_heldout'].any() or r['target_heldout'].any()) for r in train):
        raise RuntimeError('Held-out node in direct training supervision')
    extra_val = {}
    extra_overlap = {}
    max_span = max(active) - min(active)
    n_extra_traj = min(c.val_unseen_trajectories, max(2, c.val_unseen_trajectories // 3))
    for g in extra_eval_gaps:
        if max_span < g:
            continue
        recs_g, s_g, w_g = generate_split(
            cfg, dictionary, bundle, val_pool, active, heldout, n_extra_traj,
            c.seed + 100 + g, True, ts, device, eval_target_nodes,
            contexts_per_group=contexts_per_group, replicate_contexts_per_group=eval_replicate_contexts,
            allowed_gaps=(g,), split_label=f'extra_val_gap{g}')
        if s_g & ts or w_g & tw:
            raise RuntimeError(f'Extra eval gap_{g} overlaps training supports or weights')
        if recs_g:
            extra_val[f'gap_{g}'] = recs_g
            extra_overlap[f'gap_{g}'] = {'support_overlap': len(s_g & ts), 'weighted_overlap': len(w_g & tw)}
    ds = {
        'meta': meta, 'cache_path': str(path), 'active_layers': active,
        'reference': reference, 'train': train, 'val': val, 'extra_val': extra_val,
        'isolation': {
            'disjoint_image_pools': True,
            'support_overlap': 0,
            'weighted_overlap': 0,
            'extra_val_overlap': extra_overlap,
            'heldout_sources_in_train': 0,
            'heldout_receivers_in_train': 0,
            'heldout_can_exist_in_frozen_background': True,
            'heldout_ids': {ell: sorted(ids) for ell, ids in heldout.items()},
            'receivers_sampled_before_intervention': True,
            'fixed_group_U_V_gamma_weights_across_contexts': True,
            'contexts_per_group': contexts_per_group,
            'eval_replicate_contexts': eval_replicate_contexts,
            'train_gaps': list(train_gaps),
            'extra_eval_gaps': list(extra_eval_gaps),
        },
    }
    atomic_torch_save(path, ds)
    return ds
