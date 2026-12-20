"""Unpruned weighted directed subgraph sampler, RWSE, and Directed Edge-GAT Lorentz encoder."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from ..common.native_ops import quick_gelu_exact
from .geometry import lorentz_centroid, smooth_exp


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
        self.edges = {}
        self.ref_act = {}
        self.role_z = {}
        self.heldout_mask = {}
        self.p_bar = {}
        self.max_ref = 0

        for ell in self.active_layers:
            nd = graph_payload['nodes'][ell]
            ids = nd['dict_ids'].to(torch.long).cpu()
            self.nodes[ell] = ids
            self.dict_to_local[ell] = _as_sorted_dict_to_local(ids)
            self.heldout_mask[ell] = nd['heldout_mask'].to(torch.bool).cpu()
            self.role_z[ell] = nd['role_features_z'].to(torch.float32).cpu()
            # Precompute full 197-token unit-RMS signed reference activations [N_ell, M_ref, T]
            layer = dictionary.layers[ell]
            r = layer.r.detach().float().cpu().index_select(0, ids)
            b = layer.b1.detach().float().cpu().index_select(0, ids)
            h = reference[ell].float().cpu()  # [M_ref, T, D]
            self.max_ref = max(self.max_ref, int(h.shape[0]))
            act = quick_gelu_exact(torch.einsum('mtd,kd->kmt', h, r) + b[:, None, None])
            rms = act.square().mean(dim=(1, 2), keepdim=True).add(1e-12).sqrt()
            self.ref_act[ell] = (act / rms).to(torch.float16).contiguous()

        for pk, ed in graph_payload['edges_dense'].items():
            u_str, v_str = pk.split('->')
            u_ell = int(u_str[1:]) - 1
            v_ell = int(v_str[1:]) - 1
            self.edges[(u_ell, v_ell)] = {
                'log_lift': ed['log_lift'].cpu(),
                'log_twera': ed['log_twera'].cpu(),
                'signed_consistency': ed['signed_consistency'].cpu(),
                'vw_ln2': ed['vw_ln2'].cpu(),
            }
            self.p_bar[v_ell] = ed['target_p_bar'].float().cpu()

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

    def _importance_pick(self, scores, pool_local, top_k, tail_k, rng):
        if len(pool_local) == 0 or (top_k + tail_k) <= 0:
            return []
        pool_t = torch.tensor(pool_local, dtype=torch.long)
        sc = scores[pool_t].float().clamp_min(0.0)
        order = torch.argsort(sc, descending=True)
        n_top = min(top_k, len(pool_local))
        picked = order[:n_top].tolist()
        rem = order[n_top:]
        if tail_k > 0 and len(rem) > 0:
            n_tail = min(tail_k, len(rem))
            probs = sc[rem]
            if float(probs.sum()) > 1e-12:
                probs = probs / probs.sum()
            else:
                probs = torch.full((len(rem),), 1.0 / len(rem))
            chosen = rng.choice(len(rem), size=n_tail, replace=False, p=probs.numpy()) if hasattr(rng, 'choice') else torch.multinomial(probs, n_tail, replacement=False).tolist()
            picked.extend(rem[int(c)].item() for c in chosen)
        return [pool_local[i] for i in picked]

    def _assemble_subgraph(self, node_specs, base_ell, device):
        """Pack up to max_nodes [(ell, local_idx, is_focal, weight)] with full unpruned edge attrs."""
        node_specs = node_specs[:self.max_nodes]
        n = len(node_specs)
        N = self.max_nodes
        M_ref = self.max_ref
        T_tok = int(next(iter(self.ref_act.values())).shape[-1])
        ref_t = torch.zeros(N, M_ref, T_tok, dtype=torch.float32)
        role_t = torch.zeros(N, 64, dtype=torch.float32)
        meta_t = torch.zeros(N, 5, dtype=torch.float32)
        mask_t = torch.zeros(N, dtype=torch.bool)
        edge_attr = torch.zeros(N, N, 4, dtype=torch.float32)
        edge_mask = torch.zeros(N, N, dtype=torch.bool)
        adj_w = torch.zeros(N, N, dtype=torch.float32)
        focal_w = torch.zeros(N, dtype=torch.float32)

        for i, (ell, li, is_foc, wt) in enumerate(node_specs):
            ra = self.ref_act[ell][li].float()
            ref_t[i, :ra.shape[0]] = ra
            role_t[i] = self.role_z[ell][li]
            rel_d = (float(ell) - float(base_ell)) / 2.0
            meta_t[i, 0] = rel_d
            meta_t[i, 1] = 1.0 if is_foc else 0.0
            meta_t[i, 2] = float(wt)
            meta_t[i, 3] = math.log1p(max(float(wt), 0.0))
            mask_t[i] = True
            focal_w[i] = 1.0 if is_foc else 0.25

        # Connect all adjacent-layer node pairs vectorized using unpruned Res+Attn dense matrices!
        by_ell = {}
        for i, (ei, li, _, _) in enumerate(node_specs):
            by_ell.setdefault(ei, []).append((i, li))
        for ei, src_items in by_ell.items():
            ej = ei + 1
            if ej not in by_ell or (ei, ej) not in self.edges:
                continue
            dst_items = by_ell[ej]
            src_pos = torch.tensor([p[0] for p in src_items], dtype=torch.long)
            src_loc = torch.tensor([p[1] for p in src_items], dtype=torch.long)
            dst_pos = torch.tensor([p[0] for p in dst_items], dtype=torch.long)
            dst_loc = torch.tensor([p[1] for p in dst_items], dtype=torch.long)
            ed = self.edges[(ei, ej)]
            ll = ed['log_lift'][src_loc][:, dst_loc].float().clamp(-6.0, 6.0)
            lt = ed['log_twera'][src_loc][:, dst_loc].float().clamp(-12.0, 6.0)
            sc = ed['signed_consistency'][src_loc][:, dst_loc].float()
            vw = ed['vw_ln2'][src_loc][:, dst_loc].float().asinh()
            grid_i, grid_j = src_pos[:, None], dst_pos[None, :]
            edge_attr[grid_i, grid_j, 0] = ll
            edge_attr[grid_i, grid_j, 1] = lt
            edge_attr[grid_i, grid_j, 2] = sc
            edge_attr[grid_i, grid_j, 3] = vw
            edge_mask[grid_i, grid_j] = True
            adj_w[grid_i, grid_j] = ll.clamp(-6.0, 4.0).exp()
            meta_t[src_pos, 4] = 1.0
            meta_t[dst_pos, 4] = 1.0

        rwse = compute_directed_rwse(adj_w[None], mask_t[None])[0]
        return {
            'ref_act': ref_t.to(device),
            'role_z': role_t.to(device),
            'node_meta': meta_t.to(device),
            'rwse': rwse.to(device),
            'node_mask': mask_t.to(device),
            'focal_w': focal_w.to(device),
            'edge_attr': edge_attr.to(device),
            'edge_mask': edge_mask.to(device),
            'node_keys': [(s[0], s[1]) for s in node_specs],
        }

    def sample_context_action_target(self, rec, action_idx, rng, device, training=True, use_replicate=False):
        ell = rec['source_layer']
        obs1 = rec['obs1_layer']
        obs2 = rec['obs2_layer']
        allow_only = bool(training)

        v1_local = self._to_local_list(obs1, rec['v1_ids'].tolist(), allowed_only=allow_only)
        v1_set_global = {(obs1, li) for li in v1_local}
        v2_local = self._to_local_list(obs2, rec['v2_ids'].tolist(), allowed_only=allow_only) if obs2 is not None else []
        v2_set_global = {(obs2, li) for li in v2_local}

        # Filter action nodes (never heldout in training)
        act_dict_ids = rec['action_ids'][action_idx]
        act_gammas = rec['action_gammas'][action_idx]
        act_local = self._to_local_list(ell, act_dict_ids, allowed_only=allow_only)
        act_set = {(ell, li) for li in act_local}
        all_cand_local = {li for a in rec['action_ids'] for li in self._to_local_list(ell, a, allowed_only=False)}

        # Map active bg pools
        bg_ids = rec['bg_active_ids']
        bg_wts = rec['bg_active_weights']
        def _bg_pool(bl, exclude=frozenset()):
            if bl not in bg_ids:
                return [], {}
            d2l = self.dict_to_local[bl]
            ho = self.heldout_mask[bl]
            pool, wmap = [], {}
            for d, wt in zip(bg_ids[bl].tolist(), bg_wts[bl].tolist()):
                if int(d) not in d2l:
                    continue
                li = d2l[int(d)]
                if allow_only and bool(ho[li]):
                    continue
                if (bl, li) in exclude:
                    continue
                pool.append(li)
                wmap[li] = float(wt)
            return pool, wmap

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

        # 2. Action Subgraph G_S (focal S + importance-sampled parents/children NOT in V1, V2)
        s_specs = [(ell, li, True, float(g)) for li, g in zip(act_local, act_gammas)]
        s_keys = {(s[0], s[1]) for s in s_specs}
        if (ell - 1, ell) in self.edges and p_prev and act_local:
            ll_in = self.edges[(ell - 1, ell)]['log_lift'][:, act_local].float().exp().mean(dim=1)
            for li in self._importance_pick(ll_in, p_prev, 12, 8, rng):
                if (ell - 1, li) not in s_keys:
                    s_specs.append((ell - 1, li, False, w_prev[li])); s_keys.add((ell - 1, li))
        if (ell, obs1) in self.edges and p_nxt and act_local:
            ll_out = self.edges[(ell, obs1)]['log_lift'][act_local, :].float().exp().mean(dim=0)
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
        e1_mean = e1_src[:, action_idx, :].float().mean(dim=0)  # [N1]
        pb1 = self.p_bar.get(obs1, torch.ones(len(self.nodes[obs1])))
        v1_spec_scores = []
        v1_map = {}
        d2l1 = self.dict_to_local[obs1]
        ho1 = self.heldout_mask[obs1]
        e1_sum = float(e1_mean.sum()) + 1e-12
        for j, d in enumerate(rec['v1_ids'].tolist()):
            if int(d) not in d2l1: continue
            li = d2l1[int(d)]
            if allow_only and bool(ho1[li]): continue
            if (obs1, li) in forbidden_t: continue
            sp = (float(e1_mean[j]) / e1_sum) / (float(pb1[li]) + 1e-6)
            v1_spec_scores.append((li, sp))
            v1_map[li] = sp
        t_specs = []
        if v1_spec_scores:
            pool1 = [p[0] for p in v1_spec_scores]
            sc1 = torch.zeros(len(self.nodes[obs1]))
            for li, sp in v1_spec_scores: sc1[li] = sp
            for li in self._importance_pick(sc1, pool1, 16, 8, rng):
                t_specs.append((obs1, li, True, v1_map[li]))

        if obs2 is not None and rec['edge_strength_2'] is not None:
            e2_src = rec['rep_edge_strength_2'] if (use_replicate and rec.get('rep_edge_strength_2') is not None) else rec['edge_strength_2']
            e2_mean = e2_src[:, action_idx, :].float().mean(dim=0)
            pb2 = self.p_bar.get(obs2, torch.ones(len(self.nodes[obs2])))
            d2l2 = self.dict_to_local[obs2]
            ho2 = self.heldout_mask[obs2]
            e2_sum = float(e2_mean.sum()) + 1e-12
            v2_scores, v2_map = [], {}
            for j, d in enumerate(rec['v2_ids'].tolist()):
                if int(d) not in d2l2: continue
                li = d2l2[int(d)]
                if allow_only and bool(ho2[li]): continue
                if (obs2, li) in forbidden_t: continue
                sp = (float(e2_mean[j]) / e2_sum) / (float(pb2[li]) + 1e-6)
                v2_scores.append((li, sp))
                v2_map[li] = sp
            if v2_scores:
                pool2 = [p[0] for p in v2_scores]
                sc2 = torch.zeros(len(self.nodes[obs2]))
                for li, sp in v2_scores: sc2[li] = sp
                for li in self._importance_pick(sc2, pool2, 16, 8, rng):
                    t_specs.append((obs2, li, True, v2_map[li]))
        else:
            # Final layer pair (B11->B12): attach disjoint active upstream relays in D_{10}
            t_v1_li = [s[1] for s in t_specs if s[0] == obs1]
            relay_pool = [li for li in p_cur if (ell, li) not in forbidden_t and li not in all_cand_local]
            if relay_pool and t_v1_li and (ell, obs1) in self.edges:
                ll_rel = self.edges[(ell, obs1)]['log_lift'][:, t_v1_li].float().exp().mean(dim=1)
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
        def _pick_top(adj_ell, scores, k, exclude_ho):
            ho = self.heldout_mask[adj_ell]
            if exclude_ho:
                scores = scores.masked_fill(ho, -1e9)
            kk = min(k, len(scores))
            vals, idxs = torch.topk(scores, kk)
            return [int(i) for v, i in zip(vals.tolist(), idxs.tolist()) if v > -1e8]

        if (ell - 1, ell) in self.edges:
            sc_in = self.edges[(ell - 1, ell)]['log_lift'][:, local_idx].float()
            specs.extend((ell - 1, li, False, 1.0) for li in _pick_top(ell - 1, sc_in, 16, allowed_only))
        if (ell, ell + 1) in self.edges:
            sc_out = self.edges[(ell, ell + 1)]['log_lift'][local_idx, :].float()
            specs.extend((ell + 1, li, False, 1.0) for li in _pick_top(ell + 1, sc_out, 16, allowed_only))
        return self._assemble_subgraph(specs, ell, device)


def collate_subgraphs(sg_list):
    keys = ('ref_act', 'role_z', 'node_meta', 'rwse', 'node_mask', 'focal_w', 'edge_attr', 'edge_mask')
    return {k: torch.stack([s[k] for s in sg_list], dim=0) for k in keys}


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
                 num_gnn_layers=3, heads=4, curvature=1.0, max_norm=5.5, role_dim=64):
        super().__init__()
        self.curvature = float(curvature)
        self.max_norm = float(max_norm)
        self.tok_proj = nn.Linear(num_tokens, hidden_dim, bias=False)
        self.ref_score = nn.Linear(hidden_dim, 1)
        self.role_proj = nn.Sequential(nn.Linear(role_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.struct_proj = nn.Linear(15, hidden_dim)
        self.layers = nn.ModuleList([DirectedEdgeGATLayer(hidden_dim, heads, edge_dim=4) for _ in range(num_gnn_layers)])
        self.to_tangent = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, lorentz_dim))
        nn.init.xavier_uniform_(self.to_tangent[-1].weight, gain=0.2)
        nn.init.zeros_(self.to_tangent[-1].bias)
        self.pool_score = nn.Linear(hidden_dim, 1)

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

        mu = smooth_exp(self.to_tangent(h), curvature=self.curvature, max_norm=self.max_norm)
        logits = self.pool_score(h).squeeze(-1).masked_fill(~batch['node_mask'], -1e9)
        w_pool = logits.softmax(dim=-1) * batch['focal_w']
        z_sub = lorentz_centroid(mu, weights=w_pool, mask=batch['node_mask'], curvature=self.curvature)
        if return_nodes:
            return z_sub, mu
        return z_sub
