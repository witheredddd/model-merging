"""Frozen native teacher for real directed primitive-to-primitive edges (gap-filtered).

Cache ONLY pre-intervention node states and scalar measured edge strengths;
no post-intervention information enters the predictor. A target pool is sampled
from enabled downstream atoms *before* the counterfactual forward. All 197 tokens
are used to measure each edge, with no artificial queries or feature clusters.
"""
from __future__ import annotations
from contextlib import contextmanager
import numpy as np
import torch
from torch.nn import functional as F
from ..config import parse_layer_labels
from ..common.model_io import load_hf_task_splits
from ..common.native_ops import atomic_torch_save, quick_gelu_exact
from ..stage1_dictionary.dictionary import _BoundWeightedMLP, _BoundDictionaryMLP
from ..stage2_jepa.data import (_artifact_fingerprint, _hash_binary_support_only,
                                _hash_weighted_combination, _sample_initial_weighted_combination)
from .model import raw_edge_strength

SCHEMA = 'native_rw_specific_gap_v2'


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


@torch.no_grad()
def generate_split(cfg, dictionary, bundle, pool, active, heldout, n_trajectories,
                   seed, validation, forbidden, device, target_nodes,
                   allowed_gaps=(1,), split_label=None):
    c = cfg.stage2
    gap_set = {int(g) for g in allowed_gaps}
    if not gap_set or any(g <= 0 for g in gap_set):
        raise ValueError('allowed_gaps must be a nonempty sequence of positive integers')
    label = split_label or ('val' if validation else 'train')
    rng = np.random.default_rng(seed)
    known = {ell: dictionary.layers[ell].mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].tolist()
             for ell in active}
    records, supports, weighted = [], set(), set()
    for trajectory in range(n_trajectories):
        _, image = pool[int(rng.integers(len(pool)))]
        pixels = image[None].to(device=device, dtype=torch.float32)
        gamma = float(rng.uniform(c.gamma_min, c.gamma_max))
        _, rows, _ = _sample_initial_weighted_combination(
            dictionary, active, active[0], rng,
            c.removal_min_k, c.removal_max_k, c.gamma_min, c.gamma_max, device)
        for step in range(c.rollout_group_steps):
            sh, wh = _hash_binary_support_only(rows), _hash_weighted_combination(rows)
            if sh in forbidden:
                break
            sources, receivers = {}, {}
            for ell in active:
                enabled = rows[ell] > 0
                selected = enabled.nonzero(as_tuple=True)[0].tolist()
                inactive = set((~enabled).nonzero(as_tuple=True)[0].tolist())
                if int(enabled.sum()) < dictionary.layers[ell].native_width:
                    ids = [i for i in known[ell] if i in inactive and (validation or i not in heldout[ell])]
                    if ids:
                        sources[ell] = ids
                # Held-out atoms are never explicitly encoded as train sources OR receivers.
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
            # Sample receiver identities BEFORE *any* intervened outcome is seen.
            target = sample_nodes(rng, receivers[obs], target_nodes)
            r_u, b_u, _ = native_arrays(dictionary, ell, chosen)
            r_v, b_v, w_v = native_arrays(dictionary, obs, target)
            weight = rows[obs][torch.as_tensor(target, device=device)].float()
            with bind_nodes(bundle.base_vision, dictionary, rows=rows) as model:
                before = capture_inputs(model, pixels, [ell, obs])
            h_src, h_v = before[ell][0], before[obs][0]
            if h_src.shape != (cfg.num_tokens, cfg.d_model) or h_v.shape != h_src.shape:
                raise ValueError('Expected full, aligned CLIP token matrices')
            source_act = quick_gelu_exact(F.linear(h_src, r_u, b_u)).T.contiguous()
            receiver_pre = F.linear(h_v, r_v, b_v).T.contiguous()
            edges = []
            for uid in chosen:
                changed = dict(rows)
                changed[ell] = rows[ell].clone()
                changed[ell][uid] = gamma
                with bind_nodes(bundle.base_vision, dictionary, rows=changed) as model:
                    after = capture_inputs(model, pixels, [obs])[obs][0]
                edges.append(raw_edge_strength(h_v, after, r_v, b_v, w_v, weight).cpu())
            # Cache actual support and strengths for provenance/replay, not task/layer ID features.
            background = {}
            for l, row in rows.items():
                ids = (row > 0).nonzero(as_tuple=True)[0]
                background[l] = {'dict_ids': ids.cpu().int(), 'weights': row[ids].cpu().float()}
            records.append({
                'trajectory': trajectory, 'prefix': step, 'source_layer': ell, 'target_layer': obs,
                'source_ids': torch.tensor(chosen, dtype=torch.long),
                'target_ids': torch.tensor(target, dtype=torch.long),
                'source_heldout': torch.tensor([i in heldout[ell] for i in chosen], dtype=torch.bool),
                'target_heldout': torch.tensor([i in heldout[obs] for i in target], dtype=torch.bool),
                'gamma': gamma, 'source_activation': source_act.cpu(), 'receiver_pre': receiver_pre.cpu(),
                'receiver_weight': weight.cpu(), 'edge_strength': torch.stack(edges),
                'background': background, 'support_hash': sh, 'weighted_hash': wh,
            })
            supports.add(sh)
            weighted.add(wh)
            rows[ell][int(rng.choice(chosen))] = gamma
        if (trajectory + 1) % 8 == 0 or trajectory + 1 == n_trajectories:
            print(f'[graphjepa cache] {label} {trajectory + 1}/{n_trajectories} trajectories, {len(records)} contexts', flush=True)
    return records, supports, weighted


@torch.no_grad()
def load_or_build(cfg, dictionary, bundle, device, target_nodes, eval_target_nodes,
                  train_gaps=(1,), extra_eval_gaps=(2,)):
    c = cfg.stage2
    active = list(parse_layer_labels(c.active_layers, cfg.num_layers))
    train_gaps = tuple(sorted({int(g) for g in train_gaps}))
    extra_eval_gaps = tuple(sorted({int(g) for g in extra_eval_gaps}))
    if not train_gaps or any(g <= 0 for g in train_gaps + extra_eval_gaps):
        raise ValueError('Positive train_gaps required and all gaps must be positive')
    if len(active) < 2 or min(c.train_trajectories, c.val_unseen_trajectories,
                              c.candidates_per_context, c.rollout_group_steps, c.ref_images_total) < 1:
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
    print(f'[graphjepa cache] building {path} (train_gaps={train_gaps}, extra_eval_gaps={extra_eval_gaps})', flush=True)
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
        allowed_gaps=train_gaps, split_label='train_gap' + '_'.join(map(str, train_gaps)))
    val, vs, vw = generate_split(
        cfg, dictionary, bundle, val_pool, active, heldout, c.val_unseen_trajectories,
        c.seed + 29, True, ts, device, eval_target_nodes,
        allowed_gaps=train_gaps, split_label='val_gap' + '_'.join(map(str, train_gaps)))
    if not train or not val or ts & vs or tw & vw:
        raise RuntimeError('Empty or overlapping primary graph rollout split')
    if any(bool(r['source_heldout'].any() or r['target_heldout'].any()) for r in train):
        raise RuntimeError('Held-out node in direct training supervision')
    extra_val = {}
    extra_overlap = {}
    max_span = max(active) - min(active)
    for g in extra_eval_gaps:
        if max_span < g:
            continue
        recs_g, s_g, w_g = generate_split(
            cfg, dictionary, bundle, val_pool, active, heldout, c.val_unseen_trajectories,
            c.seed + 100 + g, True, ts, device, eval_target_nodes,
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
            'train_gaps': list(train_gaps),
            'extra_eval_gaps': list(extra_eval_gaps),
        },
    }
    atomic_torch_save(path, ds)
    return ds
