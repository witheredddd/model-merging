"""Read real atom regions & bind executable union-gated capability regions to native RW."""
from contextlib import contextmanager
import torch
from .data import bind_nodes
from .geometry import lorentz_distance, project_role_subspace
from .model import distance, lorentz_antipode


def _role_tensor(entry, role, curvature=1.0):
    if role == 'full':
        return entry['coords']
    if role == 'write':
        if 'write_coords' in entry:
            return entry['write_coords']
        return project_role_subspace(entry['coords'], 'write', curvature=curvature)
    if role == 'read':
        if 'read_coords' in entry:
            return entry['read_coords']
        return project_role_subspace(entry['coords'], 'read', curvature=curvature)
    raise ValueError(f'Unknown role tensor key: {role!r}')


@torch.no_grad()
def region(path, layer, dict_id, *, radius=None, top_k=None, same_layer=False,
           role='write', antipodal=False):
    if radius is None and top_k is None:
        raise ValueError('Specify a geometric radius and/or an explicit retrieval budget')
    if radius is not None and radius <= 0 or top_k is not None and top_k < 1:
        raise ValueError('Radius and retrieval budget must be positive')
    if role not in ('full', 'write', 'read', 'write_to_read'):
        raise ValueError(f"role must be one of 'full', 'write', 'read', 'write_to_read', got {role!r}")
    data = torch.load(path, map_location='cpu', weights_only=False)
    if data['format'] != 'native_rw_graphjepa_coords_v1':
        raise ValueError('Incompatible coordinate bank')
    bank, curvature = data['bank'], data['curvature']
    entry = bank[layer]
    match = entry['dict_ids'] == dict_id
    if int(match.sum()) != 1:
        raise KeyError('Unknown original layer/dictionary ID')
    if role == 'full':
        query_role = target_role = 'full'
    else:
        query_role = 'read' if role == 'read' else 'write'
        target_role = 'write' if role == 'write' else 'read'
    center = _role_tensor(entry, query_role, curvature=curvature)[match]
    found = []
    for l, v in bank.items():
        if same_layer and l != layer:
            continue
        tgt = _role_tensor(v, target_role, curvature=curvature)
        d_pos = distance(center, tgt, curvature)[0]
        if antipodal:
            d_neg = distance(center, lorentz_antipode(tgt), curvature)[0]
            d = torch.minimum(d_pos, d_neg)
            branches = ['+1' if float(dp) <= float(dn) else '-1' for dp, dn in zip(d_pos, d_neg)]
        else:
            d = d_pos
            branches = None
        valid = torch.ones_like(d, dtype=torch.bool) if radius is None else d <= radius
        if l == layer:
            valid &= v['dict_ids'] != dict_id
        for idx in torch.nonzero(valid, as_tuple=True)[0].tolist():
            item = {
                'layer': f'B{l + 1}',
                'dict_id': int(v['dict_ids'][idx]),
                'distance': float(d[idx]),
            }
            if antipodal:
                item['sign_branch'] = branches[idx]
            found.append(item)
    found.sort(key=lambda x: (x['distance'], x['layer'], x['dict_id']))
    return found if top_k is None else found[:top_k]


def region_gate_weights(z_center, coords, radius=0.45, tau=0.10, cutoff_multiplier=1.5,
                        curvature=1.0, smooth_cutoff=False):
    """Smooth local Lorentz gate g_u(z) = sigmoid((radius - d_L(z, mu_u)) / tau) * 1[d <= r_cut]."""
    zc = z_center.reshape(1, -1).to(device=coords.device, dtype=coords.dtype)
    d = lorentz_distance(zc, coords, curvature=curvature)
    r_cut = float(radius) * float(cutoff_multiplier)
    g = torch.sigmoid((float(radius) - d) / max(float(tau), 1e-4))
    if smooth_cutoff:
        taper = (1.0 - (d / max(r_cut, 1e-6)).clamp(0.0, 1.0).square())
        g = g * taper
    return torch.where(d <= r_cut, g, torch.zeros_like(g))


@torch.no_grad()
def calibrate_region_radius(coords_bank, target_quantile=0.005, sample_anchors=32,
                            curvature=1.0, tau_ratio=0.20, cutoff_multiplier=1.35):
    """Sample pairwise Lorentz distances to pick a genuinely local radius & sharp tau."""
    dists = []
    layers = sorted(coords_bank.keys())
    per_l = max(1, sample_anchors // max(len(layers), 1))
    for ell in layers:
        c = coords_bank[ell]['coords'].float()
        if c.shape[0] < 4:
            continue
        step = max(1, c.shape[0] // per_l)
        anc = c[::step][:per_l]
        d = lorentz_distance(anc[:, None, :], c[None, :, :], curvature=curvature).reshape(-1)
        d = d[d > 1e-5]
        if d.numel() > 0:
            dists.append(d.cpu())
    if not dists:
        return {'radius': 0.25, 'tau': 0.05, 'cutoff_multiplier': float(cutoff_multiplier), 'quantile': float(target_quantile)}
    all_d = torch.cat(dists)
    q = float(torch.quantile(all_d, float(target_quantile)))
    r = max(q, 1e-3)
    return {
        'radius': r,
        'tau': max(r * float(tau_ratio), 1e-3),
        'cutoff_multiplier': float(cutoff_multiplier),
        'quantile': float(target_quantile),
        'median_dist': float(torch.quantile(all_d, 0.5)),
        'p90_dist': float(torch.quantile(all_d, 0.9)),
    }


@torch.no_grad()
def audit_region_locality(coords_bank, anchor_specs, curvature=1.0):
    """Measure active counts, core counts, gate mass, effective participation, and union span."""
    total_atoms = sum(int(v['coords'].shape[0]) for v in coords_bank.values())
    if not anchor_specs or total_atoms == 0:
        return {'total_atoms': total_atoms, 'num_anchors': 0}
    stats = []
    union_gates = {ell: torch.zeros(int(v['coords'].shape[0]), dtype=torch.float32) for ell, v in coords_bank.items()}
    for spec in anchor_specs:
        g_parts = []
        allowed = spec.get('layers')
        for ell, v in coords_bank.items():
            if allowed is not None and ell not in allowed:
                continue
            g = region_gate_weights(
                spec['z'], v['coords'],
                radius=spec.get('radius', 0.25),
                tau=spec.get('tau', 0.05),
                cutoff_multiplier=spec.get('cutoff_multiplier', 1.35),
                curvature=curvature,
                smooth_cutoff=spec.get('smooth_cutoff', True),
            ).float().cpu()
            union_gates[ell] = torch.maximum(union_gates[ell], float(spec.get('alpha', 1.0)) * g)
            g_parts.append(g)
        g_all = torch.cat(g_parts) if g_parts else torch.zeros(1)
        mass = float(g_all.sum())
        sq = float(g_all.square().sum())
        k64 = min(64, g_all.numel())
        top64 = float(torch.topk(g_all, k64).values.sum()) if k64 > 0 else 0.0
        stats.append({
            'active_gt_1e3': int((g_all > 1e-3).sum().item()),
            'active_fraction_of_dict': float((g_all > 1e-3).sum().item()) / float(total_atoms),
            'core_gt_0p5': int((g_all > 0.5).sum().item()),
            'mid_gt_0p1': int((g_all > 0.1).sum().item()),
            'total_gate_mass': mass,
            'effective_participation_atoms': (mass * mass / max(sq, 1e-12)) if mass > 0 else 0.0,
            'top64_mass_share': (top64 / max(mass, 1e-12)) if mass > 0 else 0.0,
        })
    u_active = sum(int((g > 1e-3).sum().item()) for g in union_gates.values())
    n = float(len(stats))
    return {
        'total_atoms': total_atoms,
        'num_anchors': len(stats),
        'mean_active_gt_1e3': sum(s['active_gt_1e3'] for s in stats) / n,
        'mean_active_fraction_of_dict': sum(s['active_fraction_of_dict'] for s in stats) / n,
        'mean_core_gt_0p5': sum(s['core_gt_0p5'] for s in stats) / n,
        'mean_mid_gt_0p1': sum(s['mid_gt_0p1'] for s in stats) / n,
        'mean_total_gate_mass': sum(s['total_gate_mass'] for s in stats) / n,
        'mean_effective_participation_atoms': sum(s['effective_participation_atoms'] for s in stats) / n,
        'mean_top64_mass_share': sum(s['top64_mass_share'] for s in stats) / n,
        'union_active_gt_1e3': u_active,
        'union_active_fraction': float(u_active) / float(total_atoms),
    }


def combine_capability_regions_union(coords_bank, region_specs, curvature=1.0):
    """Union-gated primitive weights G_u(S) = max_j { alpha_j * g_u(z_j) } per layer."""
    out = {}
    for ell, entry in coords_bank.items():
        ids = entry['dict_ids']
        coords = entry['coords']
        g_max = torch.zeros(len(ids), device=coords.device, dtype=coords.dtype)
        for spec in region_specs:
            allowed_layers = spec.get('layers')
            if allowed_layers is not None and ell not in allowed_layers:
                continue
            alpha = float(spec.get('alpha', 1.0))
            if alpha <= 0:
                continue
            g = region_gate_weights(
                spec['z'], coords,
                radius=spec.get('radius', 0.45),
                tau=spec.get('tau', 0.10),
                cutoff_multiplier=spec.get('cutoff_multiplier', 1.5),
                curvature=curvature,
                smooth_cutoff=spec.get('smooth_cutoff', False),
            )
            g_max = torch.maximum(g_max, alpha * g)
        out[ell] = (ids, g_max)
    return out


@contextmanager
def bind_capability_regions(model, dictionary, coords_bank, region_specs, base_rows=None, curvature=1.0):
    """Bind union-gated capability regions T_S(h) directly onto frozen CLIP native RW MLPs."""
    union_gates = combine_capability_regions_union(coords_bank, region_specs, curvature=curvature)
    device = next(dictionary.parameters()).device
    rows = {}
    for ell, layer in enumerate(dictionary.layers):
        row = base_rows[ell].clone().to(device) if (base_rows is not None and ell in base_rows) else torch.zeros(layer.capacity, device=device, dtype=torch.float32)
        if ell in union_gates:
            ids, g = union_gates[ell]
            ids_d = ids.to(device=device, dtype=torch.long)
            g_d = g.to(device=device, dtype=torch.float32)
            row[ids_d] = torch.maximum(row[ids_d], g_d)
        rows[ell] = row
    with bind_nodes(model, dictionary, rows=rows) as bound:
        yield bound, rows
