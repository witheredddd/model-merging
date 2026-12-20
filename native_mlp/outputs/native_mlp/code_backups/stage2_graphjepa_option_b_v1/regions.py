"""Read real atom regions from the saved coordinate bank, within/across layers."""
import torch
from .model import distance


@torch.no_grad()
def region(path, layer, dict_id, *, radius=None, top_k=None, same_layer=False):
    if radius is None and top_k is None:
        raise ValueError('Specify a geometric radius and/or an explicit retrieval budget')
    if radius is not None and radius<=0 or top_k is not None and top_k<1:
        raise ValueError('Radius and retrieval budget must be positive')
    data = torch.load(path,map_location='cpu',weights_only=False)
    if data['format']!='native_rw_graphjepa_coords_v1': raise ValueError('Incompatible coordinate bank')
    bank,curvature = data['bank'],data['curvature']
    entry = bank[layer]; match = entry['dict_ids']==dict_id
    if int(match.sum())!=1: raise KeyError('Unknown original layer/dictionary ID')
    center = entry['coords'][match]
    found = []
    for l,v in bank.items():
        if same_layer and l!=layer: continue
        d = distance(center,v['coords'],curvature)[0]
        valid = torch.ones_like(d,dtype=torch.bool) if radius is None else d<=radius
        if l==layer: valid &= v['dict_ids']!=dict_id
        found.extend({'layer':f'B{l+1}','dict_id':int(i),'distance':float(dd)}
                     for i,dd in zip(v['dict_ids'][valid],d[valid]))
    found.sort(key=lambda x:(x['distance'],x['layer'],x['dict_id']))
    return found if top_k is None else found[:top_k]
