"""Unpruned weighted directed subgraph sampler, RWSE, and Directed Edge-GAT Lorentz encoder."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..common.native_ops import quick_gelu_exact
from .geometry import lorentz_log_origin, smooth_exp


def _as_sorted_dict_to_local(dict_ids_tensor):
    return {int(d): i for i, d in enumerate(dict_ids_tensor.tolist())}


def compute_directed_rwse(adj_w, mask):
    """Vectorized 10-dim Directed RWSE on [B, N, N] nonnegative lift weights."""
    B, N, _ = adj_w.shape
    m = mask.float()
    w = adj_w * m[:, :, None] * m[:, None, :]
    eye = torch.eye(N, device=w.device, dtype=w.dtype)[None]
    out_sum = w.sum(dim=-1, keepdim=True)
    in_sum = w.sum(dim=-2, keepdim=True).transpose(-1, -2)
    P_out = w / out_sum.clamp_min(1e-12)
    P_in = w.transpose(-1, -2) / in_sum.clamp_min(1e-12)
    P_out2 = torch.bmm(P_out, P_out)
    P_in2 = torch.bmm(P_in, P_in)
    # 1-hop & 2-hop reach mass and concentration (inverse participation)
    o1_mass = out_sum.squeeze(-1).clamp_min(0.0).log1p()
    i1_mass = in_sum.squeeze(-1).clamp_min(0.0).log1p()
    o1_conc = P_out.square().sum(dim=-1)
    i1_conc = P_in.square().sum(dim=-1)
    o2_mass = P_out2.sum(dim=-1)
    i2_mass = P_in2.sum(dim=-1)
    o2_conc = P_out2.square().sum(dim=-1)
    i2_conc = P_in2.square().sum(dim=-1)
    co_child = (torch.bmm(P_out, P_out.transpose(-1, -2)) * (1.0 - eye)).sum(dim=-1).clamp_min(0.0).log1p()
    co_parent = (torch.bmm(P_in, P_in.transpose(-1, -2)) * (1.0 - eye)).sum(dim=-1).clamp_min(0.0).log1p()
    rwse = torch.stack([o1_mass, o1_conc, i1_mass, i1_conc, o2_mass, o2_conc, i2_mass, i2_conc, co_child, co_parent], dim=-1)
    return rwse * m[..., None]


class SubgraphSampler:
    """Importance-samples unpruned Res+Attn directed subgraphs with strict heldout & node isolation."""

    def __init__(self, graph_payload, dictionary, reference, max_nodes=48, device='cpu'):
        if 'edges_dense' not in graph_payload:
            raise ValueError('Stage 2B requires an unpruned dense graph (--save-dense)')
        self.device = torch.device(device)
        self.max_nodes = int(max_nodes)
        self.active_layers = list(graph_payload['active_layers'])
        self.nodes = {}
        self.dict_to_local = {}
        self.edges_packed = {}
        self.lift_exp_np = {}
        self.log_lift_np = {}
        self.layer_offset = {}
        self.heldout_mask = {}
        self.heldout_np = {}
        self.p_bar = {}
        self.p_bar_np = {}
        self._rec_cache = {}
        self.max_ref = 0
        self.num_tokens = 0

        ref_act_parts = []
        role_z_parts = []
        offset = 1  # row 0 is zero padding
        for ell in self.active_layers:
            nd = graph_payload['nodes'][ell]
            ids = nd['dict_ids'].to(torch.long).cpu()
            self.nodes[ell] = ids
            self.dict_to_local[ell] = _as_sorted_dict_to_local(ids)
            hm = nd['heldout_mask'].to(torch.bool).cpu()
            self.heldout_mask[ell] = hm
            self.heldout_np[ell] = hm.numpy()
            self.layer_offset[ell] = offset
            offset += int(ids.shape[0])
            role_z_parts.append(nd['role_features_z'].to(torch.float32).cpu())
            # Precompute full 197-token unit-RMS signed reference activations [N_ell, M_ref, T]
            layer = dictionary.layers[ell]
            r = layer.r.detach().float().cpu().index_select(0, ids)
            b = layer.b1.detach().float().cpu().index_select(0, ids)
            h = reference[ell].float().cpu()  # [M_ref, T, D]
            self.max_ref = max(self.max_ref, int(h.shape[0]))
            self.num_tokens = int(h.shape[1])
            act = quick_gelu_exact(torch.einsum('mtd,kd->kmt', h, r) + b[:, None, None])
            rms = act.square().mean(dim=(1, 2), keepdim=True).add(1e-12).sqrt()
            ref_act_parts.append((act / rms).to(torch.float16).contiguous())

        total_atoms = offset - 1
        self.flat_ref_act = torch.zeros(total_atoms + 1, self.max_ref, self.num_tokens, dtype=torch.float16)
        self.flat_role_z = torch.zeros(total_atoms + 1, 64, dtype=torch.float32)
        for ell, ra, rz in zip(self.active_layers, ref_act_parts, role_z_parts):
            s = self.layer_offset[ell]
            e = s + int(ra.shape[0])
            self.flat_ref_act[s:e, :ra.shape[1]] = ra
            self.flat_role_z[s:e] = rz
        self.flat_ref_act = self.flat_ref_act.to(self.device).contiguous()
        self.flat_role_z = self.flat_role_z.to(self.device).contiguous()

        for pk, ed in graph_payload['edges_dense'].items():
            u_str, v_str = pk.split('->')
            u_ell = int(u_str[1:]) - 1
            v_ell = int(v_str[1:]) - 1
            ll_f = ed['log_lift'].float()
            self.log_lift_np[(u_ell, v_ell)] = ll_f.cpu().numpy()
            self.lift_exp_np[(u_ell, v_ell)] = ll_f.clamp(-6.0, 4.0).exp().cpu().numpy()
            packed = torch.stack([
                ll_f.clamp(-6.0, 6.0),
                ed['log_twera'].float().clamp(-12.0, 6.0),
                ed['signed_consistency'].float(),
                ed['vw_ln2'].float().asinh(),
            ], dim=-1).to(dtype=torch.float16, device=self.device).contiguous()
            self.edges_packed[(u_ell, v_ell)] = packed
            pb = ed['target_p_bar'].float().cpu()
            self.p_bar[v_ell] = pb
            self.p_bar_np[v_ell] = pb.numpy()

    def _to_local_list(self, ell, dict_ids, allowed_only=False):
        d2l = self.dict_to_local[ell]
        ho = self.heldout_mask[ell]
        out = []
        for d in dict_ids:
            di = int(d)
            if di in d2l:
                li = d2l[di]
                if allowed_only and bool(ho[li]):
                    continue
                out.append(li)
        return out

    def _importance_pick(self, scores_np, pool_local, top_k, tail_k, rng):
        if not pool_local or (top_k + tail_k) <= 0:
            return []
        pool_arr = np.asarray(pool_local, dtype=np.int64)
        sc = np.maximum(scores_np[pool_arr], 0.0).astype(np.float64, copy=False)
        order = np.argsort(-sc, kind='mergesort')
        n_top = min(top_k, len(pool_arr))
        picked = list(pool_arr[order[:n_top]])
        rem = order[n_top:]
        if tail_k > 0 and len(rem) > 0:
            n_tail = min(tail_k, len(rem))
            probs = sc[rem]
            s = float(probs.sum())
            probs = (probs / s) if s > 1e-12 else np.full(len(rem), 1.0 / len(rem))
            if hasattr(rng, 'choice'):
                chosen = rng.choice(len(rem), size=n_tail, replace=False, p=probs)
            else:
                chosen = torch.multinomial(torch.from_numpy(probs), n_tail, replacement=False).numpy()
            picked.extend(pool_arr[rem[chosen]])
        return [int(x) for x in picked]

    def _assemble_subgraph(self, node_specs, base_ell, device):
        """Lightweight CPU NumPy packer; actual GPU edge/node gather happens batched in collate_subgraphs."""
        node_specs = node_specs[:self.max_nodes]
        n = len(node_specs)
        N = self.max_nodes
        gids = np.zeros(N, dtype=np.int64)
        meta_np = np.zeros((N, 6), dtype=np.float32)
        mask_np = np.zeros(N, dtype=bool)
        raw_w = np.zeros(N, dtype=np.float32)

        has_focal = any(bool(s[2]) for s in node_specs)
        by_ell = {}
        for i, (ell, li, is_foc, wt) in enumerate(node_specs):
            wf = float(wt)
            gids[i] = self.layer_offset[ell] + int(li)
            mask_np[i] = True
            raw_w[i] = abs(wf) if (is_foc or not has_focal) else 0.0
            meta_np[i, 0] = (float(ell) - float(base_ell)) / 2.0
            meta_np[i, 1] = 1.0 if is_foc else 0.0
            meta_np[i, 3] = math.log1p(abs(wf))
            meta_np[i, 4] = 1.0 if wf > 1e-12 else (-1.0 if wf < -1e-12 else 0.0)
            by_ell.setdefault(ell, []).append((i, int(li)))

        if n > 0:
            w_sum = float(raw_w.sum())
            if w_sum > 1e-12:
                omega_np = raw_w / (w_sum + 1e-8)
            else:
                fb = np.zeros(N, dtype=np.float32)
                for i, (_, _, is_foc, _) in enumerate(node_specs):
                    fb[i] = 1.0 if (is_foc or not has_focal) else 0.0
                omega_np = fb / max(float(fb.sum()), 1e-8)
        else:
            omega_np = raw_w
        meta_np[:, 2] = omega_np

        edge_blocks = []
        for ei, src_items in by_ell.items():
            ej = ei + 1
            if ej not in by_ell or (ei, ej) not in self.edges_packed:
                continue
            dst_items = by_ell[ej]
            sp = np.array([p[0] for p in src_items], dtype=np.int64)
            sl = np.array([p[1] for p in src_items], dtype=np.int64)
            dp = np.array([p[0] for p in dst_items], dtype=np.int64)
            dl = np.array([p[1] for p in dst_items], dtype=np.int64)
            edge_blocks.append((ei, ej, sp, sl, dp, dl))
            meta_np[sp, 5] = 1.0
            meta_np[dp, 5] = 1.0

        return {
            'gids': torch.from_numpy(gids),
            'node_meta': torch.from_numpy(meta_np),
            'node_mask': torch.from_numpy(mask_np),
            'focal_w': torch.from_numpy(omega_np),
            'edge_blocks': edge_blocks,
            'node_keys': [(s[0], s[1]) for s in node_specs],
            '_sampler': self,
            '_target_dev': torch.device(device),
        }

    def _prep_rec(self, rec, allow_only):
        key = (id(rec), bool(allow_only))
        cached = self._rec_cache.get(key)
        if cached is not None:
            return cached
        ell = rec['source_layer']
        obs1 = rec['obs1_layer']
        obs2 = rec['obs2_layer']

        pb1 = self.p_bar_np.get(obs1)
        d2l1 = self.dict_to_local[obs1]
        ho1 = self.heldout_np[obs1]
        v1_entries = []
        for j, d in enumerate(rec['v1_ids'].tolist()):
            di = int(d)
            if di not in d2l1:
                continue
            li = d2l1[di]
            if allow_only and bool(ho1[li]):
                continue
            denom = (float(pb1[li]) if pb1 is not None else 1.0) + 1e-6
            v1_entries.append((j, li, denom))
        v1_set_global = frozenset((obs1, li) for _, li, _ in v1_entries)

        v2_entries = []
        if obs2 is not None and rec.get('v2_ids') is not None:
            pb2 = self.p_bar_np.get(obs2)
            d2l2 = self.dict_to_local[obs2]
            ho2 = self.heldout_np[obs2]
            for j, d in enumerate(rec['v2_ids'].tolist()):
                di = int(d)
                if di not in d2l2:
                    continue
                li = d2l2[di]
                if allow_only and bool(ho2[li]):
                    continue
                denom = (float(pb2[li]) if pb2 is not None else 1.0) + 1e-6
                v2_entries.append((j, li, denom))

        act_local_list = [self._to_local_list(ell, a, allowed_only=allow_only) for a in rec['action_ids']]
        all_cand_local = frozenset(li for a in rec['action_ids'] for li in self._to_local_list(ell, a, allowed_only=False))

        bg_filtered = {}
        bg_ids = rec['bg_active_ids']
        bg_wts = rec['bg_active_weights']
        for bl in (ell - 1, ell, obs1):
            if bl not in bg_ids:
                continue
            d2l = self.dict_to_local[bl]
            ho = self.heldout_np[bl]
            pool, wmap = [], {}
            for d, wt in zip(bg_ids[bl].tolist(), bg_wts[bl].tolist()):
                di = int(d)
                if di not in d2l:
                    continue
                li = d2l[di]
                if allow_only and bool(ho[li]):
                    continue
                pool.append(li)
                wmap[li] = float(wt)
            bg_filtered[bl] = (pool, wmap)

        cached = {
            'v1_entries': v1_entries,
            'v1_set_global': v1_set_global,
            'v2_entries': v2_entries,
            'act_local_list': act_local_list,
            'all_cand_local': all_cand_local,
            'bg_filtered': bg_filtered,
        }
        if len(self._rec_cache) < 2048:
            self._rec_cache[key] = cached
        return cached

    def sample_context_action_target(self, rec, action_idx, rng, device, training=True, use_replicate=False):
        ell = rec['source_layer']
        obs1 = rec['obs1_layer']
        obs2 = rec['obs2_layer']
        allow_only = bool(training)
        prep = self._prep_rec(rec, allow_only)

        v1_set_global = prep['v1_set_global']
        act_gammas = rec['action_gammas'][action_idx]
        act_local = prep['act_local_list'][action_idx]
        act_set = {(ell, li) for li in act_local}
        all_cand_local = prep['all_cand_local']

        bg_f = prep['bg_filtered']
        def _bg_pool(bl, exclude=frozenset()):
            item = bg_f.get(bl)
            if item is None:
                return [], {}
            pool, wmap = item
            if not exclude:
                return pool, wmap
            return [li for li in pool if (bl, li) not in exclude], wmap

        # 1. Context Subgraph G_C (strictly disjoint from V1, V2, and action S)
        c_specs = []
        p_prev, w_prev = _bg_pool(ell - 1)
        p_cur, w_cur = _bg_pool(ell, exclude=act_set)
        p_nxt, w_nxt = _bg_pool(obs1, exclude=v1_set_global)
        if p_prev:
            pick = p_prev[:16] if len(p_prev) <= 16 else [p_prev[int(i)] for i in rng.choice(len(p_prev), 16, replace=False)]
            c_specs.extend((ell - 1, li, False, w_prev[li]) for li in pick)
        if p_cur:
            pick = p_cur[:16] if len(p_cur) <= 16 else [p_cur[int(i)] for i in rng.choice(len(p_cur), 16, replace=False)]
            c_specs.extend((ell, li, False, w_cur[li]) for li in pick)
        if p_nxt:
            pick = p_nxt[:16] if len(p_nxt) <= 16 else [p_nxt[int(i)] for i in rng.choice(len(p_nxt), 16, replace=False)]
            c_specs.extend((obs1, li, False, w_nxt[li]) for li in pick)
        c_keys = {(s[0], s[1]) for s in c_specs}

        # 2. Action Subgraph G_S (focal S + gamma-weighted parents/children NOT in V1, V2)
        s_specs = [(ell, li, True, float(g)) for li, g in zip(act_local, act_gammas)]
        s_keys = {(s[0], s[1]) for s in s_specs}
        g_arr = np.asarray(act_gammas[:len(act_local)], dtype=np.float32)
        g_arr = g_arr / max(float(g_arr.sum()), 1e-8)
        if (ell - 1, ell) in self.lift_exp_np and p_prev and act_local:
            ll_in = (self.lift_exp_np[(ell - 1, ell)][:, act_local] * g_arr[None, :]).sum(axis=1)
            for li in self._importance_pick(ll_in, p_prev, 12, 8, rng):
                if (ell - 1, li) not in s_keys:
                    s_specs.append((ell - 1, li, False, w_prev[li])); s_keys.add((ell - 1, li))
        if (ell, obs1) in self.lift_exp_np and p_nxt and act_local:
            ll_out = (self.lift_exp_np[(ell, obs1)][act_local, :] * g_arr[:, None]).sum(axis=0)
            for li in self._importance_pick(ll_out, p_nxt, 12, 8, rng):
                if (obs1, li) not in s_keys:
                    s_specs.append((obs1, li, False, w_nxt[li])); s_keys.add((obs1, li))
        rem_cur = [li for li in p_cur if (ell, li) not in s_keys]
        if rem_cur and len(s_specs) < self.max_nodes:
            k_sib = min(self.max_nodes - len(s_specs), 8, len(rem_cur))
            for i in rng.choice(len(rem_cur), k_sib, replace=False):
                li = rem_cur[int(i)]
                s_specs.append((ell, li, False, w_cur[li])); s_keys.add((ell, li))

        # 3. Target Effect Subgraph G_T^{effect} (strictly disjoint from G_C | G_S!)
        forbidden_t = c_keys | s_keys
        e1_src = rec['rep_edge_strength_1'] if (use_replicate and 'rep_edge_strength_1' in rec) else rec['edge_strength_1']
        e1_mean = e1_src[:, action_idx, :].float().mean(dim=0).numpy()  # [N1]
        e1_sum = float(e1_mean.sum()) + 1e-12
        v1_spec_scores = []
        v1_map = {}
        for j, li, denom in prep['v1_entries']:
            if (obs1, li) in forbidden_t:
                continue
            sp = (float(e1_mean[j]) / e1_sum) / denom
            v1_spec_scores.append((li, sp))
            v1_map[li] = sp
        t_specs = []
        if v1_spec_scores:
            pool1 = [p[0] for p in v1_spec_scores]
            sc1 = np.zeros(len(self.nodes[obs1]), dtype=np.float32)
            for li, sp in v1_spec_scores: sc1[li] = sp
            for li in self._importance_pick(sc1, pool1, 24, 0, rng):
                sp = v1_map[li]
                wt_v = max(sp - 1.0, 0.0) + 0.05 * sp
                t_specs.append((obs1, li, True, wt_v))

        if obs2 is not None and rec['edge_strength_2'] is not None:
            e2_src = rec['rep_edge_strength_2'] if (use_replicate and rec.get('rep_edge_strength_2') is not None) else rec['edge_strength_2']
            e2_mean = e2_src[:, action_idx, :].float().mean(dim=0).numpy()
            e2_sum = float(e2_mean.sum()) + 1e-12
            v2_scores, v2_map = [], {}
            for j, li, denom in prep['v2_entries']:
                if (obs2, li) in forbidden_t:
                    continue
                sp = (float(e2_mean[j]) / e2_sum) / denom
                v2_scores.append((li, sp))
                v2_map[li] = sp
            if v2_scores:
                pool2 = [p[0] for p in v2_scores]
                sc2 = np.zeros(len(self.nodes[obs2]), dtype=np.float32)
                for li, sp in v2_scores: sc2[li] = sp
                for li in self._importance_pick(sc2, pool2, 24, 0, rng):
                    sp = v2_map[li]
                    wt_v = max(sp - 1.0, 0.0) + 0.05 * sp
                    t_specs.append((obs2, li, True, wt_v))
        else:
            # Final layer pair (B11->B12): attach disjoint active upstream relays in D_{10}
            t_v1_li = [s[1] for s in t_specs if s[0] == obs1]
            relay_pool = [li for li in p_cur if (ell, li) not in forbidden_t and li not in all_cand_local]
            if relay_pool and t_v1_li and (ell, obs1) in self.lift_exp_np:
                ll_rel = self.lift_exp_np[(ell, obs1)][:, t_v1_li].mean(axis=1)
                for li in self._importance_pick(ll_rel, relay_pool, 16, 0, rng):
                    t_specs.append((ell, li, False, w_cur[li]))

        # Strict node-disjointness assertion
        t_keys = {(s[0], s[1]) for s in t_specs}
        if (c_keys | s_keys) & t_keys:
            raise RuntimeError('Node leakage between (G_C | G_S) and G_T^effect')

        meta = torch.tensor([
            float(sum(act_gammas) / max(len(act_gammas), 1)),
            float(max(act_gammas)) if act_gammas else 0.0,
            math.log1p(len(act_local)),
        ], dtype=torch.float32, device=device)
        return (
            self._assemble_subgraph(c_specs, ell, device),
            self._assemble_subgraph(s_specs, ell, device),
            self._assemble_subgraph(t_specs, obs1, device),
            meta,
        )

    def sample_ego_subgraph(self, ell, local_idx, device, allowed_only=False):
        """Deterministic ego-subgraph centered at node (ell, local_idx) for canonical coordinate export."""
        specs = [(ell, local_idx, True, 1.0)]
        def _pick_top(adj_ell, scores_np, k, exclude_ho):
            if exclude_ho:
                sc = np.where(self.heldout_np[adj_ell], -1e9, scores_np)
            else:
                sc = scores_np
            kk = min(k, len(sc))
            if kk <= 0:
                return []
            if kk < len(sc):
                idxs = np.argpartition(-sc, kk - 1)[:kk]
                idxs = idxs[np.argsort(-sc[idxs])]
            else:
                idxs = np.argsort(-sc)
            return [int(i) for i in idxs if sc[i] > -1e8]

        if (ell - 1, ell) in self.log_lift_np:
            sc_in = self.log_lift_np[(ell - 1, ell)][:, local_idx]
            specs.extend((ell - 1, li, False, 1.0) for li in _pick_top(ell - 1, sc_in, 16, allowed_only))
        if (ell, ell + 1) in self.log_lift_np:
            sc_out = self.log_lift_np[(ell, ell + 1)][local_idx, :]
            specs.extend((ell + 1, li, False, 1.0) for li in _pick_top(ell + 1, sc_out, 16, allowed_only))
        return self._assemble_subgraph(specs, ell, device)


def collate_subgraphs(sg_list):
    if 'ref_act' in sg_list[0]:
        keys = ('ref_act', 'role_z', 'node_meta', 'rwse', 'node_mask', 'focal_w', 'edge_attr', 'edge_mask')
        return {k: torch.stack([s[k] for s in sg_list], dim=0) for k in keys}
    sampler = sg_list[0]['_sampler']
    target_dev = sg_list[0]['_target_dev']
    edge_dev = sampler.device
    B = len(sg_list)
    N = sampler.max_nodes
    M_ref = sampler.max_ref
    T_tok = sampler.num_tokens

    gids = torch.stack([s['gids'] for s in sg_list], dim=0)
    node_meta = torch.stack([s['node_meta'] for s in sg_list], dim=0).to(target_dev)
    node_mask = torch.stack([s['node_mask'] for s in sg_list], dim=0).to(target_dev)
    focal_w = torch.stack([s['focal_w'] for s in sg_list], dim=0).to(target_dev)

    gids_tbl = gids.to(edge_dev).reshape(-1)
    ref_act = sampler.flat_ref_act.index_select(0, gids_tbl).reshape(B, N, M_ref, T_tok).float()
    role_z = sampler.flat_role_z.index_select(0, gids_tbl).reshape(B, N, 64)

    edge_attr = torch.zeros(B, N, N, 4, dtype=torch.float32, device=edge_dev)
    edge_mask = torch.zeros(B, N, N, dtype=torch.bool, device=edge_dev)
    pair_buckets = {}
    for b, sg in enumerate(sg_list):
        for ei, ej, sp, sl, dp, dl in sg['edge_blocks']:
            ns, nd = len(sp), len(dp)
            if ns == 0 or nd == 0:
                continue
            ii = np.repeat(sp, nd)
            jj = np.tile(dp, ns)
            uu = np.repeat(sl, nd)
            vv = np.tile(dl, ns)
            bb = np.full(ns * nd, b, dtype=np.int64)
            pair_buckets.setdefault((ei, ej), []).append((bb, ii, jj, uu, vv))

    for (ei, ej), chunks in pair_buckets.items():
        b_arr = np.concatenate([c[0] for c in chunks])
        i_arr = np.concatenate([c[1] for c in chunks])
        j_arr = np.concatenate([c[2] for c in chunks])
        u_arr = np.concatenate([c[3] for c in chunks])
        v_arr = np.concatenate([c[4] for c in chunks])
        b_t = torch.from_numpy(b_arr).to(edge_dev)
        i_t = torch.from_numpy(i_arr).to(edge_dev)
        j_t = torch.from_numpy(j_arr).to(edge_dev)
        u_t = torch.from_numpy(u_arr).to(edge_dev)
        v_t = torch.from_numpy(v_arr).to(edge_dev)
        vals = sampler.edges_packed[(ei, ej)][u_t, v_t].float()
        edge_attr[b_t, i_t, j_t] = vals
        edge_mask[b_t, i_t, j_t] = True

    adj_w = torch.where(edge_mask, edge_attr[..., 0].clamp(-6.0, 4.0).exp(), torch.zeros_like(edge_attr[..., 0]))
    rwse = compute_directed_rwse(adj_w, node_mask.to(edge_dev))
    return {
        'gids': gids.to(target_dev),
        'node_meta': node_meta,
        'node_mask': node_mask,
        'focal_w': focal_w,
        'ref_act': ref_act.to(target_dev),
        'role_z': role_z.to(target_dev),
        'edge_attr': edge_attr.to(target_dev),
        'edge_mask': edge_mask.to(target_dev),
        'rwse': rwse.to(target_dev),
    }


class DirectedEdgeGATLayer(nn.Module):
    """Multi-head attention over directed edges (i->j and j->i) with continuous edge attributes."""

    def __init__(self, hidden_dim=256, heads=4, edge_dim=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.hd = hidden_dim // heads
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=False)
        self.edge_bias_fwd = nn.Linear(edge_dim, heads, bias=False)
        self.edge_bias_bwd = nn.Linear(edge_dim, heads, bias=False)
        self.edge_val_fwd = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.edge_val_bwd = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, h, node_mask, edge_attr, edge_mask):
        B, N, D = h.shape
        x = self.norm1(h)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(B, N, self.heads, self.hd).transpose(1, 2)
        k = k.reshape(B, N, self.heads, self.hd).transpose(1, 2)
        v = v.reshape(B, N, self.heads, self.hd).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.hd)

        em_f = edge_mask.bool()
        em_b = em_f.transpose(1, 2)
        ea_f = edge_attr
        ea_b = edge_attr.transpose(1, 2)
        eye = torch.eye(N, device=h.device, dtype=torch.bool)[None]

        bias_f = self.edge_bias_fwd(ea_f).permute(0, 3, 1, 2)
        bias_b = self.edge_bias_bwd(ea_b).permute(0, 3, 1, 2)
        logits = logits + torch.where(em_f[:, None], bias_f, torch.zeros_like(bias_f))
        logits = logits + torch.where(em_b[:, None], bias_b, torch.zeros_like(bias_b))

        allowed = (em_f | em_b | eye) & node_mask[:, None, :]
        logits = logits.masked_fill(~allowed[:, None], -1e9)
        attn = logits.softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)

        # Edge-conditioned directed value injection (forward & reverse channels)
        ev_f = self.edge_val_fwd(ea_f) * em_f[..., None].float()
        ev_b = self.edge_val_bwd(ea_b) * em_b[..., None].float()
        out = out + (ev_f.sum(dim=2) + ev_b.sum(dim=2)) / (em_f.sum(dim=2, keepdim=True).float() + em_b.sum(dim=2, keepdim=True).float() + 1.0)

        h = h + self.out_proj(out)
        h = h + self.ffn(self.norm2(h))
        return h * node_mask[..., None].float()


class DirectedGraphJEPAEncoder(nn.Module):
    """Shared graph encoder mapping weighted directed subgraphs into Lorentz-64D."""

    def __init__(self, num_tokens=197, hidden_dim=256, lorentz_dim=64,
                 num_gnn_layers=3, heads=4, curvature=1.0, max_norm=5.5,
                 role_dim=64, edge_dim=4):
        super().__init__()
        self.curvature = float(curvature)
        self.max_norm = float(max_norm)
        self.edge_dim = int(edge_dim)
        self.tok_proj = nn.Linear(num_tokens, hidden_dim, bias=False)
        self.ref_score = nn.Linear(hidden_dim, 1)
        self.role_proj = nn.Sequential(nn.Linear(role_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.struct_proj = nn.Linear(16, hidden_dim)
        self.layers = nn.ModuleList([DirectedEdgeGATLayer(hidden_dim, heads, edge_dim=self.edge_dim) for _ in range(num_gnn_layers)])
        self.to_tangent = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, lorentz_dim))
        nn.init.orthogonal_(self.to_tangent[-1].weight, gain=0.30)
        nn.init.zeros_(self.to_tangent[-1].bias)

    def forward(self, batch, return_nodes=False):
        ra = batch['ref_act']  # [B, N, M_ref, T]
        B, N, M, T = ra.shape
        rt = self.tok_proj(ra)  # [B, N, M, H]
        rw = self.ref_score(rt).softmax(dim=2)
        h_ref = (rw * rt).sum(dim=2)  # [B, N, H]
        h_role = 0.5 * self.role_proj(batch['role_z'])
        h_str = self.struct_proj(torch.cat([batch['rwse'], batch['node_meta']], dim=-1))
        h = (h_ref + h_role + h_str) * batch['node_mask'][..., None].float()

        for layer in self.layers:
            h = layer(h, batch['node_mask'], batch['edge_attr'], batch['edge_mask'])

        u_nodes = self.to_tangent(h) * batch['node_mask'][..., None].float()
        mu = smooth_exp(u_nodes, curvature=self.curvature, max_norm=self.max_norm)
        u_log = lorentz_log_origin(mu, curvature=self.curvature)
        omega = batch['focal_w'] * batch['node_mask'].float()
        omega = omega / omega.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        u_sub = (omega[..., None] * u_log).sum(dim=-2)
        z_sub = smooth_exp(u_sub, curvature=self.curvature, max_norm=self.max_norm)
        if return_nodes:
            return z_sub, mu
        return z_sub
