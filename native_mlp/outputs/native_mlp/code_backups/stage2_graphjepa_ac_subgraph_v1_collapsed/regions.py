"""Read real atom regions & bind executable union-gated capability regions to native RW."""
from contextlib import contextmanager
import torch
from .data import bind_nodes
from .geometry import lorentz_distance
from .model import distance, lorentz_antipode


def _role_tensor(entry, role):
    if role == 'write':
        return entry['write_coords'] if 'write_coords' in entry else entry['coords']
    if role == 'read':
        if 'read_coords' not in entry:
            raise ValueError('Coordinate bank does not contain read_coords')
        return entry['read_coords']
    raise ValueError(f'Unknown role tensor key: {role!r}')


@torch.no_grad()
def region(path, layer, dict_id, *, radius=None, top_k=None, same_layer=False,
           role='write', antipodal=False):
    if radius is None and top_k is None:
        raise ValueError('Specify a geometric radius and/or an explicit retrieval budget')
    if radius is not None and radius <= 0 or top_k is not None and top_k < 1:
        raise ValueError('Radius and retrieval budget must be positive')
    if role not in ('write', 'read', 'write_to_read'):
        raise ValueError(f"role must be one of 'write', 'read', 'write_to_read', got {role!r}")
    data = torch.load(path, map_location='cpu', weights_only=False)
    if data['format'] != 'native_rw_graphjepa_coords_v1':
        raise ValueError('Incompatible coordinate bank')
    bank, curvature = data['bank'], data['curvature']
    entry = bank[layer]
    match = entry['dict_ids'] == dict_id
    if int(match.sum()) != 1:
        raise KeyError('Unknown original layer/dictionary ID')
    query_role = 'read' if role == 'read' else 'write'
    target_role = 'write' if role == 'write' else 'read'
    center = _role_tensor(entry, query_role)[match]
    found = []
    for l, v in bank.items():
        if same_layer and l != layer:
            continue
        tgt = _role_tensor(v, target_role)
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


def region_gate_weights(z_center, coords, radius=1.2, tau=0.25, cutoff_multiplier=1.5, curvature=1.0):
    """Smooth local Lorentz gate g_u(z) = sigmoid((radius - d_L(z, mu_u)) / tau) * 1[d <= r_cut]."""
    zc = z_center.reshape(1, -1).to(device=coords.device, dtype=coords.dtype)
    d = lorentz_distance(zc, coords, curvature=curvature)
    r_cut = float(radius) * float(cutoff_multiplier)
    g = torch.sigmoid((float(radius) - d) / max(float(tau), 1e-4))
    return torch.where(d <= r_cut, g, torch.zeros_like(g))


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
                radius=spec.get('radius', 1.2),
                tau=spec.get('tau', 0.25),
                cutoff_multiplier=spec.get('cutoff_multiplier', 1.5),
                curvature=curvature,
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
