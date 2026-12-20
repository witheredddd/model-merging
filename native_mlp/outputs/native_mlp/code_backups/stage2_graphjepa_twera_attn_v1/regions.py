"""Read real atom regions from the saved dual-role coordinate bank, within/across layers."""
import torch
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
