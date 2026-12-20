"""Stage 2B: Orthogonal 32D-In || 32D-Out Procrustes Spectral + Signed Peer & 2-Hop Graph-JEPA (v5).

Places incoming (read-aligned, [0:32]) and outgoing (write-aligned, [32:64]) Procrustes spectral
coordinates in orthogonal subspaces, adds signed collaborative peer bridges (peer_in/peer_out) and
a 2-hop cross-layer forward bridge (hop2_out), uses non-memorizable 11D heldout-free Z-scored
intrinsic features, shell-matched top-4 EMA JEPA targets, compact Dropout(0.20) GNN refinement
with zero-initialized residual heads, and weight_decay=1e-2 + orthogonal rw_proj regularization:
- ZERO masked-edge leakage through role_features_z (cols 11..63 NEVER read; only 0..10 kept).
- Bit-exact 0.0 bipartite masking on (U_mask x V_mask) & heldout isolation BEFORE any reduction.
- Unmasked pair operator caching for fast training.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import random
import re
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision, quick_gelu_exact
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .data import native_arrays
from .encoder import _as_sorted_dict_to_local
from .geometry import (
    lorentz_log_origin,
    lorentz_pairwise_distance,
    lorentz_squared_distance,
    smooth_exp,
    tangent_vicreg_loss,
)
from .model import specific_connection_loss, specific_connection_target
from .regions import audit_region_locality, calibrate_region_radius

INTRINSIC_ROLE_DIMS = 11
BETA_GRID = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def _canonical_qr(X):
    """Sign-canonical thin QR factorization for deterministic Procrustes spectral iteration."""
    Q, R = torch.linalg.qr(X)
    d = R.diagonal()
    s = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
    return Q * s.unsqueeze(0)


class FullVisibleGraphStore:
    """GPU-resident 11D Z-scored intrinsic roles, RW unit vectors & cached dual-subspace spectral/peer ops."""

    def __init__(self, graph_payload, dictionary, reference, device='cpu'):
        del reference
        if 'edges_dense' not in graph_payload:
            raise ValueError('Masked Graph-JEPA requires an unpruned dense graph (--save-dense)')
        self.device = torch.device(device)
        self.active_layers = list(graph_payload['active_layers'])
        self.d_model = int(dictionary.layers[self.active_layers[0]].r.shape[-1])
        self.nodes = {}
        self.dict_to_local = {}
        self.heldout_mask = {}
        self.heldout_np = {}
        self.train_pool_np = {}
        self.role_intrinsic_z = {}
        self.r_unit = {}
        self.w_unit = {}
        self.intrinsic_feat_dim = INTRINSIC_ROLE_DIMS
        self.W_pos = {}
        self.W_neg = {}
        self.W_tw = {}
        self._base_pair_cache = {}

        g = torch.Generator(device='cpu')
        g.manual_seed(2026)
        max_q = min(self.d_model, 128)
        self.P_anchor_full = torch.linalg.qr(torch.randn(self.d_model, max_q, generator=g))[0].to(self.device).contiguous()

        for ell in self.active_layers:
            nd = graph_payload['nodes'][ell]
            ids = nd['dict_ids'].to(torch.long).cpu()
            self.nodes[ell] = ids
            self.dict_to_local[ell] = _as_sorted_dict_to_local(ids)
            hm = nd['heldout_mask'].to(torch.bool).cpu()
            self.heldout_mask[ell] = hm.to(self.device)
            self.heldout_np[ell] = hm.numpy()
            self.train_pool_np[ell] = np.nonzero(~hm.numpy())[0].astype(np.int64)

            # HARD ANTI-LEAKAGE: keep ONLY intrinsic cols 0..10; graph cols 11..63 NEVER read
            rz_raw = nd['role_features_z'].to(torch.float32).cpu()
            rz_in = torch.zeros(int(ids.shape[0]), INTRINSIC_ROLE_DIMS, dtype=torch.float32)
            rz_in[:, :INTRINSIC_ROLE_DIMS] = rz_raw[:, :INTRINSIC_ROLE_DIMS]
            tr_mask = ~hm
            ref_r = rz_in[tr_mask] if bool(tr_mask.any()) else rz_in
            mu_r = ref_r.mean(dim=0, keepdim=True)
            sd_r = ref_r.std(dim=0, keepdim=True).clamp_min(1e-5)
            rz_z = ((rz_in - mu_r) / sd_r).clamp(-8.0, 8.0)
            self.role_intrinsic_z[ell] = rz_z.to(dtype=torch.float32, device=self.device).contiguous()

            layer = dictionary.layers[ell]
            r_raw = layer.r.detach().float().cpu().index_select(0, ids)
            w_raw = layer.w.detach().float().cpu().index_select(0, ids)
            self.r_unit[ell] = F.normalize(r_raw, dim=-1).to(self.device).contiguous()
            self.w_unit[ell] = F.normalize(w_raw, dim=-1).to(self.device).contiguous()

        for pk, ed in graph_payload['edges_dense'].items():
            u_str, v_str = pk.split('->')
            a, b = int(u_str[1:]) - 1, int(v_str[1:]) - 1
            ll = ed['log_lift'].float()
            lt = ed['log_twera'].float()
            sc = ed['signed_consistency'].float()
            excess = (ll.clamp(-6.0, 4.0).exp() - 1.0).clamp_min(0.0)
            self.W_pos[(a, b)] = (excess * sc.clamp_min(0.0)).to(dtype=torch.float16, device=self.device).contiguous()
            self.W_neg[(a, b)] = (excess * (-sc).clamp_min(0.0)).to(dtype=torch.float16, device=self.device).contiguous()
            self.W_tw[(a, b)] = lt.clamp(-12.0, 6.0).exp().to(dtype=torch.float16, device=self.device).contiguous()

    def make_bipartite_mask(self, ell, u_locs, v_locs, rng, *, extra_u_frac=0.0, extra_v_frac=0.0, training=True):
        obs = ell + 1
        n_u = len(self.nodes[ell])
        n_v = len(self.nodes[obs])
        u_mask = np.zeros(n_u, dtype=bool)
        v_mask = np.zeros(n_v, dtype=bool)
        if training:
            u_mask |= self.heldout_np[ell]
            v_mask |= self.heldout_np[obs]
        for ul in u_locs:
            u_mask[int(ul)] = True
        for vl in v_locs:
            v_mask[int(vl)] = True
        if extra_u_frac >= 0.999:
            u_mask[:] = True
        elif extra_u_frac > 0:
            rem_u = np.nonzero(~u_mask)[0]
            if len(rem_u) > 0:
                k = int(round(len(rem_u) * float(extra_u_frac)))
                if k > 0:
                    u_mask[rng.choice(rem_u, size=k, replace=False)] = True
        if extra_v_frac >= 0.999:
            v_mask[:] = True
        elif extra_v_frac > 0:
            rem_v = np.nonzero(~v_mask)[0]
            if len(rem_v) > 0:
                k = int(round(len(rem_v) * float(extra_v_frac)))
                if k > 0:
                    v_mask[rng.choice(rem_v, size=k, replace=False)] = True
        return u_mask, v_mask

    @torch.no_grad()
    def _compute_pair_ops(self, a, b, *, um_np=None, vm_np=None, training=True, q_half=32, n_spec_iter=4):
        is_base = (um_np is None and vm_np is None)
        cache_key = (int(a), int(b), bool(training), int(q_half))
        if is_base and cache_key in self._base_pair_cache:
            return self._base_pair_cache[cache_key]

        dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        wp = self.W_pos[(a, b)].float()
        wn = self.W_neg[(a, b)].float()
        wt = self.W_tw[(a, b)].float()

        # Keep mask applied via torch.where so corrupted masked/heldout values (even inf/99999) become exact 0.0
        keep = torch.ones_like(wp, dtype=torch.bool)
        if training:
            keep &= (~self.heldout_mask[a])[:, None] & (~self.heldout_mask[b])[None, :]
        if um_np is not None and vm_np is not None:
            um_t = torch.from_numpy(um_np).to(self.device)
            vm_t = torch.from_numpy(vm_np).to(self.device)
            keep &= ~(um_t[:, None] & vm_t[None, :])

        z = torch.zeros((), device=self.device, dtype=torch.float32)
        wp = torch.where(keep, wp, z)
        wn = torch.where(keep, wn, z)
        wt = torch.where(keep, wt, z)

        out_deg = torch.stack([wp.sum(dim=1), wn.sum(dim=1), wt.sum(dim=1)], dim=-1).clamp_min(0.0).log1p()
        in_deg = torch.stack([wp.sum(dim=0), wn.sum(dim=0), wt.sum(dim=0)], dim=-1).clamp_min(0.0).log1p()

        kf = keep.float()
        Pr = wt / wt.sum(dim=1, keepdim=True).clamp_min(1e-8)
        col_mean = Pr.sum(dim=0, keepdim=True) / kf.sum(dim=0, keepdim=True).clamp_min(1.0)
        Prc = torch.where(keep, Pr / col_mean.clamp_min(1e-8), z)

        op_s = {
            'out_pos': (wp / wp.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype),
            'in_pos': (wp.T / wp.sum(dim=0, keepdim=True).T.clamp_min(1e-6)).to(dtype),
            'out_neg': (wn / wn.sum(dim=1, keepdim=True).clamp_min(1e-6)).to(dtype),
            'in_neg': (wn.T / wn.sum(dim=0, keepdim=True).T.clamp_min(1e-6)).to(dtype),
            'out_tw': (Prc / Prc.sum(dim=1, keepdim=True).clamp_min(1e-8)).to(dtype),
            'in_tw': (Prc.T / Prc.T.sum(dim=1, keepdim=True).clamp_min(1e-8)).to(dtype),
        }

        # Orthogonal dual-subspace Procrustes alignment on centered log-specificity L_vis
        L = torch.where(keep, (Prc + 1e-3).log(), z)
        rm = L.sum(dim=1, keepdim=True) / kf.sum(dim=1, keepdim=True).clamp_min(1.0)
        cm = L.sum(dim=0, keepdim=True) / kf.sum(dim=0, keepdim=True).clamp_min(1.0)
        gm = L.sum() / kf.sum().clamp_min(1.0)
        M = torch.where(keep, L - rm - cm + gm, z)

        q_eff = min(int(q_half), int(M.shape[0]), int(M.shape[1]), int(self.P_anchor_full.shape[1]) // 2)
        P_in_anc = self.P_anchor_full[:, :q_eff]
        P_out_anc = self.P_anchor_full[:, q_eff:2 * q_eff]
        row_act = (~self.heldout_mask[a]).float().unsqueeze(1) if training else torch.ones(M.shape[0], 1, device=self.device)
        col_act = (~self.heldout_mask[b]).float().unsqueeze(1) if training else torch.ones(M.shape[1], 1, device=self.device)
        Aw = F.normalize(self.w_unit[a] @ P_out_anc, dim=-1) * row_act
        Ar = F.normalize(self.r_unit[b] @ P_in_anc, dim=-1) * col_act
        Vq = _canonical_qr(Ar + 1e-6 * torch.eye(M.shape[1], q_eff, device=self.device) * col_act)

        M_mm = M.to(dtype)
        M_mm_T = M_mm.T.contiguous()
        for _ in range(max(1, int(n_spec_iter))):
            Uq = _canonical_qr(torch.mm(M_mm, Vq.to(dtype)).float())
            Vq = _canonical_qr(torch.mm(M_mm_T, Uq.to(dtype)).float())
        B_sm = Uq.T @ torch.mm(M_mm, Vq.to(dtype)).float()
        us, sv, vhs = torch.linalg.svd(B_sm)
        rt = sv.clamp_min(1e-6).sqrt().unsqueeze(0)
        Us = (Uq @ us) * rt
        Vs = (Vq @ vhs.T) * rt
        C = (Us * row_act).T @ Aw + (Vs * col_act).T @ Ar + 1e-4 * torch.eye(q_eff, device=self.device)
        pc, _, qhc = torch.linalg.svd(C)
        R_al = pc @ qhc
        u_sp = F.normalize(Us @ R_al, dim=-1) * row_act
        v_sp = F.normalize(Vs @ R_al, dim=-1) * col_act

        # Signed collaborative peer bridges (0-diagonal)
        wd = torch.where(keep, wp - wn, z)
        So = F.normalize(wd, dim=1, eps=1e-8).to(dtype)
        Si = F.normalize(wd.T, dim=1, eps=1e-8).to(dtype)
        Suu = torch.mm(So, So.T).float().clamp_min(0.0)
        Suu.fill_diagonal_(0.0)
        Svv = torch.mm(Si, Si.T).float().clamp_min(0.0)
        Svv.fill_diagonal_(0.0)
        u_peer = F.normalize((Suu / Suu.sum(dim=1, keepdim=True).clamp_min(1e-8)) @ u_sp, dim=-1) * row_act
        v_peer = F.normalize((Svv / Svv.sum(dim=1, keepdim=True).clamp_min(1e-8)) @ v_sp, dim=-1) * col_act

        if q_eff < q_half:
            pad = (0, int(q_half) - q_eff)
            u_sp = F.pad(u_sp, pad)
            v_sp = F.pad(v_sp, pad)
            u_peer = F.pad(u_peer, pad)
            v_peer = F.pad(v_peer, pad)

        res = (op_s, out_deg, in_deg, u_sp.contiguous(), v_sp.contiguous(), u_peer.contiguous(), v_peer.contiguous())
        if is_base:
            self._base_pair_cache[cache_key] = res
        return res

    @torch.no_grad()
    def build_window_ops(self, window_layers, *, mask_pair=None, u_mask_np=None, v_mask_np=None,
                         training=True, lorentz_dim=64):
        """Return (ops, win_feats) strictly masked BEFORE any reduction."""
        q_half = int(lorentz_dim) // 2
        wset = set(window_layers)
        pairs = [(m, m + 1) for m in sorted(wset) if (m + 1) in wset and (m, m + 1) in self.W_pos]
        ops = {}
        deg_in = {}
        deg_out = {}
        spec_in = {}
        spec_out = {}
        peer_in = {}
        peer_out = {}

        for a, b in pairs:
            if mask_pair is not None and (a, b) == mask_pair and u_mask_np is not None and v_mask_np is not None:
                op_s, odeg, ideg, u_sp, v_sp, u_pr, v_pr = self._compute_pair_ops(
                    a, b, um_np=u_mask_np, vm_np=v_mask_np, training=training, q_half=q_half,
                )
            else:
                op_s, odeg, ideg, u_sp, v_sp, u_pr, v_pr = self._compute_pair_ops(
                    a, b, um_np=None, vm_np=None, training=training, q_half=q_half,
                )
            ops[(a, b)] = op_s
            deg_out[a] = odeg
            deg_in[b] = ideg
            spec_out[a] = u_sp
            spec_in[b] = v_sp
            peer_out[a] = u_pr
            peer_in[b] = v_pr

        win_feats = {}
        for m in window_layers:
            n_m = len(self.nodes[m])
            di = deg_in.get(m)
            do = deg_out.get(m)
            if di is None:
                di = torch.zeros(n_m, 3, device=self.device, dtype=torch.float32)
            if do is None:
                do = torch.zeros(n_m, 3, device=self.device, dtype=torch.float32)
            si_m = spec_in.get(m, torch.zeros(n_m, q_half, device=self.device, dtype=torch.float32))
            so_m = spec_out.get(m, torch.zeros(n_m, q_half, device=self.device, dtype=torch.float32))
            pi_m = peer_in.get(m, torch.zeros(n_m, q_half, device=self.device, dtype=torch.float32))
            po_m = peer_out.get(m, torch.zeros(n_m, q_half, device=self.device, dtype=torch.float32))
            if (m, m + 1) in ops and (m + 1) in wset and (m + 1, m + 2) in ops:
                so_next = F.normalize(spec_out[m + 1] + 0.30 * peer_out[m + 1], dim=-1)
                P_tw = ops[(m, m + 1)]['out_tw']
                h2 = F.normalize(torch.mm(P_tw, so_next.to(P_tw.dtype)).float(), dim=-1)
                if training:
                    h2 = h2 * (~self.heldout_mask[m]).float().unsqueeze(1)
            else:
                h2 = torch.zeros(n_m, q_half, device=self.device, dtype=torch.float32)
            win_feats[m] = {
                'deg': torch.cat([di, do], dim=-1),
                'spec_in': si_m,
                'spec_out': so_m,
                'peer_in': pi_m,
                'peer_out': po_m,
                'hop2_out': h2,
            }
        return ops, win_feats


class VisibleLayerGraphEncoder(nn.Module):
    """Compact regularized dual-subspace (32D-in || 32D-out) Procrustes-anchored GNN in Lorentz-64D."""

    def __init__(self, d_model=768, intrinsic_feat_dim=INTRINSIC_ROLE_DIMS, hidden_dim=128,
                 lorentz_dim=64, num_hops=2, curvature=1.0, max_norm=5.5, dropout=0.20,
                 init_anchor=None, num_tokens=None):
        super().__init__()
        del num_tokens
        self.d_model = int(d_model)
        self.intrinsic_feat_dim = int(intrinsic_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.lorentz_dim = int(lorentz_dim)
        self.q_half = self.lorentz_dim // 2
        self.curvature = float(curvature)
        self.max_norm = float(max_norm)
        self.num_hops = int(num_hops)

        self.rw_proj = nn.Linear(self.d_model, self.lorentz_dim, bias=False)
        if init_anchor is not None:
            with torch.no_grad():
                q_copy = min(self.lorentz_dim, int(init_anchor.shape[1]))
                self.rw_proj.weight.zero_()
                self.rw_proj.weight[:q_copy].copy_(init_anchor[:, :q_copy].T.to(self.rw_proj.weight.dtype))
        else:
            nn.init.orthogonal_(self.rw_proj.weight)
        self.rw_drop = nn.Dropout(dropout)

        self.in_mlp = nn.Sequential(
            nn.LayerNorm(self.intrinsic_feat_dim + 2 * self.lorentz_dim),
            nn.Linear(self.intrinsic_feat_dim + 2 * self.lorentz_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(6 + 5 * self.q_half, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.norm1 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_hops)])
        self.msg_mlp = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 7, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(num_hops)
        ])
        self.norm2 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_hops)])
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(num_hops)
        ])
        self.to_tangent = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, lorentz_dim),
        )
        nn.init.zeros_(self.to_tangent[-1].weight)
        nn.init.zeros_(self.to_tangent[-1].bias)
        self.to_radial = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.to_radial[-1].weight)
        nn.init.zeros_(self.to_radial[-1].bias)

        self.shell_radius = nn.Parameter(torch.tensor(1.00))
        self.logit_peer_in = nn.Parameter(torch.tensor(-1.10))
        self.logit_peer_out = nn.Parameter(torch.tensor(-1.10))
        self.raw_c_in = nn.Parameter(torch.tensor(math.log(math.exp(0.92) - 1.0)))
        self.raw_c_out = nn.Parameter(torch.tensor(math.log(math.exp(0.42) - 1.0)))

    def encode_base_layers(self, store, layers):
        """Encode 11D Z-scored intrinsic role features + shared RW projections once per layer."""
        base_layers = {}
        for m in layers:
            r_l = F.normalize(self.rw_proj(store.r_unit[m]), dim=-1)
            w_l = F.normalize(self.rw_proj(store.w_unit[m]), dim=-1)
            h0 = self.in_mlp(torch.cat([store.role_intrinsic_z[m], self.rw_drop(r_l), self.rw_drop(w_l)], dim=-1))
            base_layers[m] = {'h0': h0, 'r_l': r_l, 'w_l': w_l}
        return base_layers

    def encode_window(self, base_layers, window_layers, ops, win_feats):
        """Run 2-hop signed directed message passing strictly over masked window operators."""
        H = {
            m: base_layers[m]['h0'] + 0.5 * self.ctx_proj(torch.cat([
                win_feats[m]['deg'],
                win_feats[m]['spec_in'],
                win_feats[m]['spec_out'],
                win_feats[m]['peer_in'],
                win_feats[m]['peer_out'],
                win_feats[m]['hop2_out'],
            ], dim=-1))
            for m in window_layers
        }
        use_fp16 = bool(ops) and next(iter(ops.values()))['out_pos'].dtype == torch.float16
        for hop in range(self.num_hops):
            X = {m: self.norm1[hop](H[m]) for m in window_layers}
            X_mm = {m: X[m].to(torch.float16) if use_fp16 else X[m] for m in window_layers}
            H_new = {}
            for m in window_layers:
                xm = X[m]
                z0 = torch.zeros_like(xm)
                if (m - 1, m) in ops:
                    op_in = ops[(m - 1, m)]
                    xp = X_mm[m - 1]
                    m_ip = torch.mm(op_in['in_pos'], xp).float()
                    m_in = torch.mm(op_in['in_neg'], xp).float()
                    m_it = torch.mm(op_in['in_tw'], xp).float()
                else:
                    m_ip = m_in = m_it = z0
                if (m, m + 1) in ops:
                    op_out = ops[(m, m + 1)]
                    xn = X_mm[m + 1]
                    m_op = torch.mm(op_out['out_pos'], xn).float()
                    m_on = torch.mm(op_out['out_neg'], xn).float()
                    m_ot = torch.mm(op_out['out_tw'], xn).float()
                else:
                    m_op = m_on = m_ot = z0
                msg = self.msg_mlp[hop](torch.cat([xm, m_ip, m_in, m_it, m_op, m_on, m_ot], dim=-1))
                hm = H[m] + msg
                H_new[m] = hm + self.ffn[hop](self.norm2[hop](hm))
            H = H_new
        return {
            m: {
                'H': H[m] + 0.5 * base_layers[m]['h0'],
                'r_l': base_layers[m]['r_l'],
                'w_l': base_layers[m]['w_l'],
                **win_feats[m],
            }
            for m in window_layers
        }

    def project_nodes(self, state_m, indices=None):
        feat = state_m['H'] if indices is None else state_m['H'].index_select(0, indices)
        si = state_m['spec_in'] if indices is None else state_m['spec_in'].index_select(0, indices)
        so = state_m['spec_out'] if indices is None else state_m['spec_out'].index_select(0, indices)
        pi = state_m['peer_in'] if indices is None else state_m['peer_in'].index_select(0, indices)
        po = state_m['peer_out'] if indices is None else state_m['peer_out'].index_select(0, indices)
        v_in = F.normalize(si + torch.sigmoid(self.logit_peer_in) * pi, dim=-1)
        u_out = F.normalize(so + torch.sigmoid(self.logit_peer_out) * po, dim=-1)
        anchor = torch.cat([F.softplus(self.raw_c_in) * v_in, F.softplus(self.raw_c_out) * u_out], dim=-1)
        raw_tan = anchor + 0.25 * torch.tanh(self.to_tangent(feat))
        rad_mod = 1.0 + 0.12 * torch.tanh(self.to_radial(feat))
        r_shell = self.shell_radius.clamp(0.65, 2.20) * rad_mod
        tan = F.normalize(raw_tan, dim=-1, eps=1e-8) * r_shell
        return smooth_exp(tan, curvature=self.curvature, max_norm=self.max_norm)


def symmetric_specific_connection_loss(scores, strength, row_weight=0.5):
    """Hubness-invariant symmetric KL: source-axis col KL + row_weight * row KL on debiased T_pos."""
    if scores.ndim != 2 or scores.shape != strength.shape[-2:]:
        raise ValueError('Score and native edge shape mismatch')
    tgt = specific_connection_target(strength)
    if not tgt['usable']:
        return None
    s_pos = scores[tgt['valid_rows']][:, tgt['valid_cols']].double()
    T_pos = tgt['T_pos'].double()
    p_bar_pos = tgt['p_bar_pos'].double()

    log_q_col = s_pos.log_softmax(dim=0)
    col_kl = (p_bar_pos * (torch.xlogy(T_pos, T_pos) - T_pos * log_q_col).sum(dim=0)).sum()

    row_mass = T_pos.sum(dim=1, keepdim=True)
    row_ok = row_mass.squeeze(1) > 0
    if bool(row_ok.any()):
        Tr = T_pos[row_ok]
        Q_row = Tr / row_mass[row_ok].clamp_min(1e-12)
        log_q_row = s_pos[row_ok].log_softmax(dim=1)
        row_kl = (torch.xlogy(Q_row, Q_row) - Q_row * log_q_row).sum(dim=1).mean()
    else:
        row_kl = col_kl.new_zeros(())
    return (col_kl + float(row_weight) * row_kl).to(scores.dtype)


def _top_k_jepa_target(tgt, mu_vt, curvature, max_norm, top_k=4):
    """Shell-matched sharp top-k specificity EMA target in Lorentz space."""
    ut_log = lorentz_log_origin(mu_vt, curvature=curvature)
    K_v = int(tgt['T_pos'].shape[0])
    N_p = int(tgt['T_pos'].shape[1])
    k_top = min(int(top_k), N_p)
    wt_raw = (tgt['T_pos'] * float(K_v) - 1.0).clamp_min(0.0) + 0.05 * (tgt['T_pos'] * float(K_v))
    top_vals, top_idx = torch.topk(wt_raw, k=k_top, dim=1)
    wt = torch.zeros_like(wt_raw).scatter_(1, top_idx, top_vals)
    omega = (wt / wt.sum(dim=1, keepdim=True).clamp_min(1e-8)).to(device=mu_vt.device, dtype=ut_log.dtype)
    mean_dir = omega @ ut_log
    mean_rad = omega @ ut_log.norm(dim=-1, keepdim=True)
    u_shell = F.normalize(mean_dir, dim=-1, eps=1e-8) * mean_rad
    return smooth_exp(u_shell, curvature=curvature, max_norm=max_norm)


class MaskedGraphJEPAPredictor(nn.Module):
    """Shell-locked dual-subspace predictor with adaptive peer & 2-hop cross-layer bridges."""

    def __init__(self, lorentz_dim=64, hidden_dim=192, meta_dim=3,
                 curvature=1.0, max_norm=5.5, dropout=0.20, init_tau=1.35):
        super().__init__()
        self.curvature = float(curvature)
        self.max_norm = float(max_norm)
        self.lorentz_dim = int(lorentz_dim)
        self.q_half = self.lorentz_dim // 2

        self.peer_bias = nn.Parameter(torch.tensor(-1.20))
        self.peer_vis_slope = nn.Parameter(torch.tensor(0.85))
        self.raw_pred_in = nn.Parameter(torch.tensor(math.log(math.exp(0.92) - 1.0)))
        self.raw_pred_2hop = nn.Parameter(torch.tensor(math.log(math.exp(0.42) - 1.0)))
        self.pred_shell = nn.Parameter(torch.tensor(1.00))

        self.in_proj = nn.Sequential(
            nn.LayerNorm(3 * lorentz_dim + meta_dim),
            nn.Linear(3 * lorentz_dim + meta_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(2)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, lorentz_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.pred_radial = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.pred_radial.weight)
        nn.init.zeros_(self.pred_radial.bias)
        self.log_tau = nn.Parameter(torch.tensor(math.log(float(init_tau))))

    def temperature(self):
        return self.log_tau.exp().clamp(0.10, 6.0)

    def forward(self, z_vis, state_ell, indices, vis_meta):
        u_sp = state_ell['spec_out'].index_select(0, indices)
        u_pr = state_ell['peer_out'].index_select(0, indices)
        u_h2 = state_ell['hop2_out'].index_select(0, indices)
        w_l = state_ell['w_l'].index_select(0, indices)

        u_vis = lorentz_log_origin(z_vis, curvature=self.curvature)
        vis_frac_col = vis_meta[:, 1:2].to(u_vis.dtype)
        p_u = torch.sigmoid(self.peer_bias + self.peer_vis_slope * (1.0 - vis_frac_col))
        u_32 = F.normalize(u_sp + p_u * u_pr, dim=-1)
        u_base = torch.cat([F.softplus(self.raw_pred_in) * u_32, F.softplus(self.raw_pred_2hop) * u_h2], dim=-1)
        h = self.in_proj(torch.cat([u_vis, u_base, w_l, vis_meta.to(u_vis.dtype)], dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        h_n = self.out_norm(h)
        du = self.out_proj(h_n)
        raw_pred = u_base + 0.25 * torch.tanh(du)
        rad_mod = 1.0 + 0.12 * torch.tanh(self.pred_radial(h_n))
        r_pred = self.pred_shell.clamp(0.65, 2.20) * rad_mod
        tan = F.normalize(raw_pred, dim=-1, eps=1e-8) * r_pred
        return smooth_exp(tan, curvature=self.curvature, max_norm=self.max_norm)

    def score_relations(self, z_hat, mu_v):
        d_uv = lorentz_pairwise_distance(z_hat, mu_v, curvature=self.curvature)
        return -d_uv.square() / self.temperature()


@torch.no_grad()
def _ema_update(target, online, momentum):
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.data.mul_(momentum).add_(po.data, alpha=1.0 - momentum)


@torch.no_grad()
def _tangent_stats(z, curvature):
    u = lorentz_log_origin(z.float(), curvature=curvature)
    rad = u.norm(dim=-1)
    uc = u - u.mean(dim=0, keepdim=True)
    if uc.shape[0] < 2:
        eff_rank = 1.0
    else:
        sv2 = torch.linalg.svdvals(uc.double()).square()
        eff_rank = float(sv2.sum().square() / sv2.square().sum().clamp_min(1e-24))
    return {
        'radius_mean': float(rad.mean()),
        'radius_max': float(rad.max()),
        'radius_std': float(rad.std(unbiased=False)),
        'tangent_eff_rank': eff_rank,
    }


def _score_matrix_metrics(scores_uv, edge_strength, source_heldout=None):
    tgt = specific_connection_target(edge_strength.float())
    if not tgt['usable']:
        return None
    T_pos = tgt['T_pos'].double()
    w_col = tgt['p_bar_pos'].double()
    mu_pos = tgt['mu'][:, tgt['valid_cols']].double()
    K, N_pos = T_pos.shape
    vr, vc = tgt['valid_rows'], tgt['valid_cols']
    sc = scores_uv.detach().cpu().double()[vr][:, vc]

    log_q = sc.log_softmax(dim=0)
    kl = float((w_col * (torch.xlogy(T_pos, T_pos) - T_pos * log_q).sum(dim=0)).sum())
    i_st = float(tgt['i_stable'])
    true_src = T_pos.argmax(dim=0)
    pred_src = log_q.argmax(dim=0)
    src_top1 = float((w_col * (true_src == pred_src).double()).sum())

    k8, k16 = min(8, N_pos), min(16, N_pos)
    pred_ord = torch.argsort(sc, dim=1, descending=True)
    true_top8_sp = torch.topk(T_pos, k8, dim=1).indices
    row_sum_sp = T_pos.sum(dim=1).clamp_min(1e-12)
    row_sum_rw = mu_pos.sum(dim=1).clamp_min(1e-12)

    r8 = r16 = cm8 = cm16 = cm16_rw = ora16 = 0.0
    ho_r8 = ho_r16 = ho_cm16 = 0.0
    ho_n = 0
    ho_flags = source_heldout[vr].tolist() if source_heldout is not None else [False] * K
    ho_src_hit = 0.0; ho_src_w = 0.0
    for i in range(K):
        pl = pred_ord[i].tolist()
        ts = set(true_top8_sp[i].tolist())
        h8 = len(ts.intersection(pl[:k8])) / max(len(ts), 1)
        h16 = len(ts.intersection(pl[:k16])) / max(len(ts), 1)
        m8 = float(T_pos[i, pl[:k8]].sum() / row_sum_sp[i])
        m16 = float(T_pos[i, pl[:k16]].sum() / row_sum_sp[i])
        m16r = float(mu_pos[i, pl[:k16]].sum() / row_sum_rw[i])
        o16 = float(torch.topk(T_pos[i], k16).values.sum() / row_sum_sp[i])
        r8 += h8; r16 += h16; cm8 += m8; cm16 += m16; cm16_rw += m16r; ora16 += o16
        if ho_flags[i]:
            ho_r8 += h8; ho_r16 += h16; ho_cm16 += m16; ho_n += 1
            col_m = (true_src == i)
            if bool(col_m.any()):
                ho_src_hit += float((w_col[col_m] * (pred_src[col_m] == i).double()).sum())
                ho_src_w += float(w_col[col_m].sum())
    return {
        'K': K, 'N_pos': N_pos, 'kl': kl, 'i_stable': i_st,
        'source_top1_acc': src_top1,
        'recall_at_8': r8 / K, 'recall_at_16': r16 / K,
        'captured_mass_at_8': cm8 / K, 'captured_mass_at_16': cm16 / K,
        'raw_captured_mass_at_16': cm16_rw / K, 'oracle_mass_at_16': ora16 / K,
        'ho_n': ho_n, 'ho_r8': ho_r8, 'ho_r16': ho_r16, 'ho_cm16': ho_cm16,
        'ho_src_hit': ho_src_hit, 'ho_src_w': ho_src_w,
    }


def _aggregate_metrics(rows):
    if not rows:
        return {}
    tk = sum(r['K'] for r in rows)
    kl_s = sum(r['kl'] * r['K'] for r in rows)
    ist_s = sum(r['i_stable'] * r['K'] for r in rows)
    ho_n = sum(r['ho_n'] for r in rows)
    ho_sw = sum(r['ho_src_w'] for r in rows)
    return {
        'source_top1_acc': sum(r['source_top1_acc'] * r['K'] for r in rows) / tk,
        'R_stable': 1.0 - (kl_s / max(ist_s, 1e-12)),
        'stable_kl': kl_s / tk, 'i_stable': ist_s / tk,
        'recall_at_8': sum(r['recall_at_8'] * r['K'] for r in rows) / tk,
        'recall_at_16': sum(r['recall_at_16'] * r['K'] for r in rows) / tk,
        'captured_mass_at_8': sum(r['captured_mass_at_8'] * r['K'] for r in rows) / tk,
        'captured_mass_at_16': sum(r['captured_mass_at_16'] * r['K'] for r in rows) / tk,
        'raw_captured_mass_at_16': sum(r['raw_captured_mass_at_16'] * r['K'] for r in rows) / tk,
        'oracle_mass_at_16': sum(r['oracle_mass_at_16'] * r['K'] for r in rows) / tk,
        'heldout_source_top1_acc': (sum(r['ho_src_hit'] for r in rows) / ho_sw) if ho_sw > 0 else None,
        'heldout_recall_at_8': (sum(r['ho_r8'] for r in rows) / ho_n) if ho_n > 0 else None,
        'heldout_recall_at_16': (sum(r['ho_r16'] for r in rows) / ho_n) if ho_n > 0 else None,
        'heldout_captured_mass_at_16': (sum(r['ho_cm16'] for r in rows) / ho_n) if ho_n > 0 else None,
        'eval_sources': tk, 'eval_heldout_sources': ho_n,
    }


def _doubly_norm_log_scores(A_raw):
    A = torch.as_tensor(A_raw, dtype=torch.float64).clamp_min(1e-12)
    pt = A / A.sum(dim=1, keepdim=True)
    Th = pt / pt.sum(dim=0, keepdim=True)
    return Th.clamp_min(1e-30).log()


def _calibrate_beta(log_scores_list, edge_list):
    best_beta, best_kl = 1.0, 1e18
    for beta in BETA_GRID:
        kl_s = 0.0; cnt = 0
        for ls, es in zip(log_scores_list, edge_list):
            tgt = specific_connection_target(es.float())
            if not tgt['usable']:
                continue
            sc = (ls * beta)[tgt['valid_rows']][:, tgt['valid_cols']]
            lq = sc.log_softmax(dim=0)
            Tp, wc = tgt['T_pos'].double(), tgt['p_bar_pos'].double()
            kl_s += float((wc * (torch.xlogy(Tp, Tp) - Tp * lq).sum(dim=0)).sum()) * tgt['K']
            cnt += tgt['K']
        if cnt and kl_s / cnt < best_kl:
            best_kl = kl_s / cnt; best_beta = float(beta)
    return best_beta


def _combined_val_edges(rec):
    if 'replicate_edge_strength' in rec:
        return torch.cat([rec['edge_strength'].float(), rec['replicate_edge_strength'].float()], dim=0)
    return rec['edge_strength'].float()


def _map_record_locals(rec, store, allowed_only=False):
    ell, obs = int(rec['source_layer']), int(rec['target_layer'])
    if obs != ell + 1 or (ell, obs) not in store.W_pos:
        return None
    d2l_u = store.dict_to_local[ell]
    d2l_v = store.dict_to_local[obs]
    ho_u = store.heldout_np[ell]
    ho_v = store.heldout_np[obs]
    uk, ul, vk, vl = [], [], [], []
    for i, d in enumerate(rec['source_ids'].tolist()):
        di = int(d)
        if di in d2l_u and not (allowed_only and ho_u[d2l_u[di]]):
            uk.append(i); ul.append(d2l_u[di])
    for j, d in enumerate(rec['target_ids'].tolist()):
        di = int(d)
        if di in d2l_v and not (allowed_only and ho_v[d2l_v[di]]):
            vk.append(j); vl.append(d2l_v[di])
    if len(ul) < 2 or len(vl) < 2:
        return None
    return ell, uk, ul, vk, vl


@torch.no_grad()
def _compute_baselines(store, dictionary, train_recs, val_recs):
    """Random, Fair Visible-Graph (50% mask & UV-only mask), Native 768D RW, and Full Res+Attn."""
    rng_m = np.random.default_rng(777)

    def _raw_log_scores(rec, mode):
        mapped = _map_record_locals(rec, store, allowed_only=False)
        if mapped is None:
            return None, None
        ell, uk, ul, vk, vl = mapped
        obs = ell + 1
        ul_t = torch.tensor(ul, dtype=torch.long, device=store.device)
        vl_t = torch.tensor(vl, dtype=torch.long, device=store.device)
        if mode == 'full_res_attn':
            A = store.W_tw[(ell, obs)].index_select(0, ul_t).index_select(1, vl_t).float().cpu()
            return _doubly_norm_log_scores(A), (uk, vk)
        if mode == 'rw_768d':
            _, _, wu = native_arrays(dictionary, ell, rec['source_ids'][uk])
            rv, _, _ = native_arrays(dictionary, obs, rec['target_ids'][vk])
            wn = F.normalize(wu.detach().cpu().double(), dim=-1)
            rn = F.normalize(rv.detach().cpu().double(), dim=-1)
            return _doubly_norm_log_scores((wn @ rn.T).square()), (uk, vk)
        if mode in ('fair_visible_50pct', 'fair_visible_uv_only'):
            eu, ev = (0.30, 0.50) if mode == 'fair_visible_50pct' else (0.0, 0.0)
            um, vm = store.make_bipartite_mask(ell, ul, vl, rng_m, extra_u_frac=eu, extra_v_frac=ev, training=False)
            vis_u = torch.from_numpy(np.nonzero(~um)[0]).to(store.device)
            vis_v = torch.from_numpy(np.nonzero(~vm)[0]).to(store.device)
            if vis_u.numel() == 0 or vis_v.numel() == 0:
                return torch.zeros(len(ul), len(vl), dtype=torch.float64), (uk, vk)
            W_diff = store.W_pos[(ell, obs)].float() - store.W_neg[(ell, obs)].float()
            W_tw = store.W_tw[(ell, obs)].float()
            Wu = F.normalize(W_diff.index_select(0, ul_t).index_select(1, vis_v), dim=-1, eps=1e-8)
            Wp = F.normalize(W_diff.index_select(0, vis_u).index_select(1, vis_v), dim=-1, eps=1e-8)
            sim = (Wu @ Wp.T).clamp_min(0.0)
            A_col = (sim @ W_tw.index_select(0, vis_u).index_select(1, vl_t)).cpu()
            return _doubly_norm_log_scores(A_col), (uk, vk)
        raise ValueError(mode)

    out = {'random': {'source_top1_acc': 0.125, 'R_stable': 0.0, 'recall_at_8': 8.0 / 256.0, 'recall_at_16': 16.0 / 256.0}}
    for mode in ('fair_visible_50pct', 'fair_visible_uv_only', 'rw_768d', 'full_res_attn'):
        tr_ls, tr_es = [], []
        for rec in train_recs[:96]:
            ls, keep = _raw_log_scores(rec, mode)
            if ls is not None:
                uk, vk = keep
                tr_ls.append(ls); tr_es.append(rec['edge_strength'][:, uk, :][:, :, vk])
        beta = _calibrate_beta(tr_ls, tr_es)
        r_m4, r_m8 = [], []
        for rec in val_recs:
            ls, keep = _raw_log_scores(rec, mode)
            if ls is None:
                continue
            uk, vk = keep
            ho_u = rec['source_heldout'][uk] if 'source_heldout' in rec else None
            es4 = rec['edge_strength'][:, uk, :][:, :, vk]
            es8 = _combined_val_edges(rec)[:, uk, :][:, :, vk]
            m4 = _score_matrix_metrics(ls * beta, es4, ho_u)
            m8 = _score_matrix_metrics(ls * beta, es8, ho_u)
            if m4: r_m4.append(m4)
            if m8: r_m8.append(m8)
        out[mode] = {'beta': beta, 'M4': _aggregate_metrics(r_m4), 'M8': _aggregate_metrics(r_m8)}
    return out


def _window_layers(store, ell):
    return [m for m in (ell - 1, ell, ell + 1, ell + 2) if m in store.nodes]


@torch.no_grad()
def _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, *,
                     extra_u_frac=0.0, extra_v_frac=0.0, use_m8=False, seed=303):
    encoder.eval(); target_encoder.eval(); predictor.eval()
    rng = np.random.default_rng(seed)
    lorentz_dim = encoder.lorentz_dim
    h_base = encoder.encode_base_layers(store, store.active_layers)
    h_base_t = target_encoder.encode_base_layers(store, store.active_layers)
    ops_t, wf_t = store.build_window_ops(store.active_layers, training=False, lorentz_dim=lorentz_dim)
    H_t = target_encoder.encode_window(h_base_t, store.active_layers, ops_t, wf_t)
    rows = []
    all_zv, all_zh, all_mv = [], [], []
    jepa_dl2 = jepa_sh = comp_t1 = 0.0; comp_n = 0

    for rec in val_recs:
        mapped = _map_record_locals(rec, store, allowed_only=False)
        if mapped is None:
            continue
        ell, uk, ul, vk, vl = mapped
        obs = ell + 1
        es = (_combined_val_edges(rec) if use_m8 else rec['edge_strength'].float())[:, uk, :][:, :, vk]
        ho_u = rec['source_heldout'][uk] if 'source_heldout' in rec else None
        tgt = specific_connection_target(es)
        if not tgt['usable']:
            continue

        um, vm = store.make_bipartite_mask(ell, ul, vl, rng, extra_u_frac=extra_u_frac, extra_v_frac=extra_v_frac, training=False)
        wl = _window_layers(store, ell)
        ops, wf = store.build_window_ops(wl, mask_pair=(ell, obs), u_mask_np=um, v_mask_np=vm, training=False, lorentz_dim=lorentz_dim)
        H = encoder.encode_window(h_base, wl, ops, wf)
        ul_t = torch.tensor(ul, dtype=torch.long, device=store.device)
        vl_t = torch.tensor(vl, dtype=torch.long, device=store.device)
        zv = encoder.project_nodes(H[ell], ul_t)
        mu_v = encoder.project_nodes(H[obs], vl_t)
        vis_frac = float((~vm).mean())
        has_up = 1.0 if (ell - 1) in wl else 0.0
        gm = float(rec.get('gamma', 1.0))
        vis_meta = torch.tensor([[gm, vis_frac, has_up]] * len(ul), dtype=torch.float32, device=store.device)
        zh = predictor(zv, H[ell], ul_t, vis_meta)
        scores = predictor.score_relations(zh, mu_v)
        rm = _score_matrix_metrics(scores, es, ho_u)
        if rm:
            rows.append(rm)

        vc_idx = torch.nonzero(tgt['valid_cols'], as_tuple=True)[0].tolist()
        vr_idx = torch.nonzero(tgt['valid_rows'], as_tuple=True)[0].tolist()
        mu_v_t = target_encoder.project_nodes(H_t[obs], vl_t[vc_idx])
        K_v = len(vr_idx)
        zm = _top_k_jepa_target(tgt, mu_v_t, curvature=curvature, max_norm=encoder.max_norm, top_k=4)
        zh_v = zh[vr_idx]
        pw = lorentz_pairwise_distance(zh_v, zm, curvature=curvature).square()
        jepa_dl2 += float(pw.diag().sum())
        jepa_sh += float(pw[~torch.eye(K_v, dtype=torch.bool, device=pw.device)].mean()) * K_v
        comp_t1 += float((pw.argsort(dim=1)[:, 0] == torch.arange(K_v, device=pw.device)).float().sum())
        comp_n += K_v

        all_zv.append(zv.cpu()); all_zh.append(zh.cpu()); all_mv.append(mu_v[:32].cpu())

    agg = _aggregate_metrics(rows)
    cn = max(comp_n, 1)
    agg.update({
        'jepa_dL2': jepa_dl2 / cn,
        'shuffled_dL2': jepa_sh / cn,
        'comp_8way_top1': comp_t1 / cn,
        'tau': float(predictor.temperature().detach()),
        'z_vis_stats': _tangent_stats(torch.cat(all_zv, dim=0), curvature),
        'z_hat_stats': _tangent_stats(torch.cat(all_zh, dim=0), curvature),
        'mu_v_stats': _tangent_stats(torch.cat(all_mv, dim=0), curvature),
    })
    return agg


@torch.no_grad()
def _export_full_coords(target_encoder, store, curvature):
    target_encoder.eval()
    lorentz_dim = target_encoder.lorentz_dim
    h_base = target_encoder.encode_base_layers(store, store.active_layers)
    ops, wf = store.build_window_ops(store.active_layers, training=False, lorentz_dim=lorentz_dim)
    H = target_encoder.encode_window(h_base, store.active_layers, ops, wf)
    bank, geom = {}, {}
    for ell in store.active_layers:
        coords = target_encoder.project_nodes(H[ell]).cpu()
        ids = store.nodes[ell].cpu()
        bank[ell] = {'dict_ids': ids.to(torch.long), 'coords': coords}
        geom[f'B{ell + 1}'] = {'total_atoms': len(ids), **_tangent_stats(coords, curvature)}
    return bank, geom


@torch.no_grad()
def _eval_coords_functional_neighbors(bank, gap1_ds, curvature):
    mu_nn = mu_rd = sp_nn = sp_rd = 0.0; rows = 0
    for rec in gap1_ds['val']:
        tgt = specific_connection_target(_combined_val_edges(rec))
        if not tgt['usable']:
            continue
        ell = int(rec['source_layer'])
        if ell not in bank:
            continue
        known, coords = bank[ell]['dict_ids'], bank[ell]['coords']
        su = rec['source_ids'][tgt['valid_rows']]
        pos = torch.searchsorted(known, su)
        if not torch.equal(known[pos], su):
            continue
        d = lorentz_pairwise_distance(coords[pos], coords[pos], curvature=curvature)
        d.fill_diagonal_(torch.inf)
        nn_idx = d.argmin(-1)
        K = int(tgt['K']); ak = torch.arange(K)
        mu = tgt['mu']
        fraw = (mu[:, None] - mu[None, :]).square().mean(-1)
        mu_nn += float(fraw[ak, nn_idx].sum()); mu_rd += float(fraw.sum() / (K - 1))
        Tp, wc = tgt['T_pos'], tgt['p_bar_pos']
        fsp = ((Tp[:, None, :] - Tp[None, :, :]).square() * wc[None, None, :]).sum(-1)
        sp_nn += float(fsp[ak, nn_idx].sum()); sp_rd += float(fsp.sum() / (K - 1))
        rows += K
    return {
        'n': rows,
        'mu_nn_over_rand': mu_nn / max(mu_rd, 1e-12),
        'Tstar_nn_over_rand': sp_nn / max(sp_rd, 1e-12),
    }


def _audit_bank_locality(bank, curvature):
    res = {}
    for q in (0.0025, 0.005, 0.01):
        cal = calibrate_region_radius(bank, target_quantile=q, sample_anchors=48, curvature=curvature, tau_ratio=0.20, cutoff_multiplier=1.35)
        anchors = []
        for ell in sorted(bank.keys()):
            c = bank[ell]['coords']
            if c.shape[0] >= 2:
                for idx in (0, c.shape[0] // 2):
                    anchors.append({
                        'z': c[idx], 'alpha': 1.0, 'radius': cal['radius'],
                        'tau': cal['tau'], 'cutoff_multiplier': cal['cutoff_multiplier'],
                        'smooth_cutoff': True,
                    })
        res[f'q_{q}'] = {'calibration': cal, **audit_region_locality(bank, anchors, curvature=curvature)}
    return res


def _save_curves(history, baselines, out_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        ep = [h['epoch'] for h in history]
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
        fig.suptitle(f'Stage 2B Shell-Locked Dual-Subspace InfoNCE Graph-JEPA (v6) — {out_path.stem}', fontsize=13)

        ax = axes[0, 0]
        ax.axhline(0.125, ls=':', color='gray', label='random (12.5%)')
        for bk, col, ls, lab in [
            ('fair_visible_50pct', 'tab:orange', '--', 'Fair Visible 50%'),
            ('fair_visible_uv_only', 'tab:cyan', '--', 'Fair Visible UV-only'),
            ('rw_768d', 'tab:brown', '-.', 'Native 768D RW'),
            ('full_res_attn', 'tab:red', ':', 'Full Res+Attn'),
        ]:
            if bk in baselines:
                ax.axhline(baselines[bk]['M4']['source_top1_acc'], ls=ls, color=col, label=lab)
        ax.plot(ep, [h['val_50']['source_top1_acc'] for h in history], marker='o', ms=3, label='JEPA 50% mask')
        ax.plot(ep, [h['val_uv']['source_top1_acc'] for h in history], marker='s', ms=3, label='JEPA UV-only')
        ax.plot(ep, [h['val_uv']['heldout_source_top1_acc'] or float('nan') for h in history], marker='^', ms=3, ls=':', label='JEPA UV heldout')
        ax.set_title('Source-Axis Top-1 Accuracy (M=4)')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

        ax = axes[0, 1]
        ax.axhline(0.0, ls=':', color='gray', label='random (0.0)')
        for bk, col, ls, lab in [
            ('fair_visible_50pct', 'tab:orange', '--', 'Fair Visible 50%'),
            ('rw_768d', 'tab:brown', '-.', 'Native 768D RW'),
            ('full_res_attn', 'tab:red', ':', 'Full Res+Attn'),
        ]:
            if bk in baselines:
                ax.axhline(baselines[bk]['M4']['R_stable'], ls=ls, color=col, label=lab)
        ax.plot(ep, [h['val_50']['R_stable'] for h in history], marker='o', ms=3, label='JEPA 50% mask')
        ax.plot(ep, [h['val_uv']['R_stable'] for h in history], marker='s', ms=3, label='JEPA UV-only')
        ax.set_title('Source-Specificity R_stable (M=4)')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

        ax = axes[1, 0]
        ax.axhline(8.0 / 256.0, ls=':', color='gray', label='random R@8')
        ax.axhline(16.0 / 256.0, ls=':', color='silver', label='random R@16')
        ax.plot(ep, [h['val_uv']['recall_at_8'] for h in history], marker='o', ms=3, label='UV-only R@8')
        ax.plot(ep, [h['val_uv']['recall_at_16'] for h in history], marker='s', ms=3, label='UV-only R@16')
        ax.plot(ep, [h['val_50']['recall_at_16'] for h in history], marker='^', ms=3, label='50% mask R@16')
        ax.plot(ep, [h['val_uv']['captured_mass_at_16'] for h in history], ls='--', label='UV-only Mass@16')
        ax.set_title('Recall@K & Captured Mass@16')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

        ax = axes[1, 1]
        ax.plot(ep, [h['val_uv']['z_vis_stats']['tangent_eff_rank'] for h in history], marker='o', ms=3, label='z_vis eff rank')
        ax.plot(ep, [h['val_uv']['z_hat_stats']['tangent_eff_rank'] for h in history], marker='s', ms=3, label='z_hat eff rank')
        ax.plot(ep, [h['val_uv']['mu_v_stats']['tangent_eff_rank'] for h in history], marker='^', ms=3, label='mu_v eff rank')
        ax.set_title('Tangent Effective Rank (anti-collapse)')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[masked plot] warning: {exc}', flush=True)


def _selection_score(v50, vuv):
    ho_r16 = vuv['heldout_recall_at_16'] if vuv['heldout_recall_at_16'] is not None else vuv['recall_at_16']
    return (
        0.35 * (0.5 * vuv['source_top1_acc'] + 0.5 * v50['source_top1_acc'])
        + 0.30 * max(0.5 * vuv['R_stable'] + 0.5 * v50['R_stable'], -0.5)
        + 0.20 * (0.5 * vuv['recall_at_16'] + 0.5 * v50['recall_at_16'])
        + 0.15 * float(ho_r16)
    )


def run_masked_subgraph(
    cfg, *, graph_ckpt, gap1_cache_path,
    hidden_dim=128, pred_hidden_dim=192, num_hops=2,
    epochs=20, dict_groups_per_epoch=192, batch_groups=4,
    recv_subsample=128, lr=2e-4, jepa_weight=0.08,
    vicreg_weight=0.02, ema_start=0.980, ema_end=0.996,
    row_weight=0.10, real_passes=1, std_target=0.125, dropout=0.20,
    run_tag='masked_subgraph_v6', export_full=True,
):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_tag):
        raise ValueError('Safe run_tag required')
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage2.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location=device)
    dictionary.requires_grad_(False).eval()

    gap1_ds = torch.load(gap1_cache_path, map_location='cpu', weights_only=False)
    graph_payload = torch.load(graph_ckpt, map_location='cpu', weights_only=False)
    store = FullVisibleGraphStore(graph_payload, dictionary, gap1_ds['reference'], device=device)

    baselines = _compute_baselines(store, dictionary, gap1_ds['train'], gap1_ds['val'])
    print('[baselines]', json.dumps({
        k: ({'M4_top1': round(v['M4']['source_top1_acc'], 4), 'M4_R': round(v['M4']['R_stable'], 4),
             'M4_R8': round(v['M4']['recall_at_8'], 4), 'M4_R16': round(v['M4']['recall_at_16'], 4),
             'M8_top1': round(v['M8']['source_top1_acc'], 4), 'M8_R': round(v['M8']['R_stable'], 4)}
            if 'M4' in v else v)
        for k, v in baselines.items()
    }, ensure_ascii=False), flush=True)

    train_real = []
    for rec in gap1_ds['train']:
        mapped = _map_record_locals(rec, store, allowed_only=True)
        if mapped is not None:
            train_real.append((rec, mapped))
    val_recs = gap1_ds['val']
    src_layers = [ell for ell in store.active_layers if (ell, ell + 1) in store.W_tw and len(store.train_pool_np[ell]) >= 4 and len(store.train_pool_np[ell + 1]) >= 8]

    curvature = float(cfg.stage2.curvature)
    lorentz_dim = int(cfg.stage2.lorentz_dim)
    max_norm = float(cfg.stage2.max_tangent_norm)
    encoder = VisibleLayerGraphEncoder(
        d_model=store.d_model, intrinsic_feat_dim=store.intrinsic_feat_dim,
        hidden_dim=hidden_dim, lorentz_dim=lorentz_dim,
        num_hops=num_hops, curvature=curvature, max_norm=max_norm,
        dropout=dropout, init_anchor=store.P_anchor_full,
    ).to(device)
    target_encoder = deepcopy(encoder).requires_grad_(False).eval()
    predictor = MaskedGraphJEPAPredictor(
        lorentz_dim=lorentz_dim, hidden_dim=pred_hidden_dim, meta_dim=3,
        curvature=curvature, max_norm=max_norm, dropout=dropout, init_tau=1.35,
    ).to(device)

    all_named = list(encoder.named_parameters()) + list(predictor.named_parameters())
    decay_params = [p for n, p in all_named if n != 'log_tau' and p.ndim >= 2]
    nodecay_params = [p for n, p in all_named if n != 'log_tau' and p.ndim < 2]
    opt = torch.optim.AdamW([
        {'params': decay_params, 'lr': lr, 'weight_decay': 1e-2},
        {'params': nodecay_params, 'lr': lr, 'weight_decay': 0.0},
        {'params': [predictor.log_tau], 'lr': lr * 2.0, 'weight_decay': 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)

    n_params = sum(p.numel() for p in decay_params) + sum(p.numel() for p in nodecay_params) + 1
    print(f'[v5 params] total={n_params:,} hidden={hidden_dim} pred_hidden={pred_hidden_dim} hops={num_hops} dropout={dropout}', flush=True)

    rng_py = random.Random(cfg.stage2.seed)
    rng_np = np.random.default_rng(cfg.stage2.seed + 31)
    curve_path = cfg.reports_path / f'stage2_graphjepa_{run_tag}_training_curves.png'

    v50_0 = _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, extra_u_frac=0.30, extra_v_frac=0.50)
    vuv_0 = _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, extra_u_frac=0.0, extra_v_frac=0.0)
    history = [{'epoch': 0, 'val_50': v50_0, 'val_uv': vuv_0}]
    print(json.dumps(history[0], ensure_ascii=False), flush=True)

    best_score = _selection_score(v50_0, vuv_0)
    best_epoch = 0
    best_state = {
        'encoder': {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
        'target_encoder': {k: v.detach().cpu().clone() for k, v in target_encoder.state_dict().items()},
        'predictor': {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()},
    }

    # Precompute base training-isolated unmasked ops for EMA target encoder (cached once!)
    ops_t_all, wf_t_all = store.build_window_ops(store.active_layers, training=True, lorentz_dim=lorentz_dim)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        encoder.train(); predictor.train(); target_encoder.eval()
        m_ema = ema_start + (ema_end - ema_start) * ((epoch - 1) / max(epochs - 1, 1))

        tasks = [('real', item) for item in train_real] * max(1, int(real_passes))
        if dict_groups_per_epoch > 0 and src_layers:
            offset = int(rng_np.integers(len(src_layers)))
            for i_d in range(dict_groups_per_epoch):
                tasks.append(('dict', int(src_layers[(offset + i_d) % len(src_layers)])))
        rng_py.shuffle(tasks)

        sum_spec = sum_jepa = sum_vic = 0.0
        n_steps = 0
        for s0 in range(0, len(tasks), batch_groups):
            grp_batch = tasks[s0:s0 + batch_groups]
            opt.zero_grad(set_to_none=True)

            needed_layers = set()
            prepared = []
            for kind, payload in grp_batch:
                if kind == 'real':
                    rec, (ell, uk, ul_all, vk, vl_all) = payload
                    es_sub = rec['edge_strength'].float()[:, uk, :][:, :, vk]
                    ul, vl = ul_all, vl_all
                    gm = float(rec.get('gamma', 1.0))
                else:
                    ell = int(payload)
                    up, vp = store.train_pool_np[ell], store.train_pool_np[ell + 1]
                    ul = rng_np.choice(up, size=min(8, len(up)), replace=False).tolist()
                    vl = rng_np.choice(vp, size=min(int(recv_subsample), len(vp)), replace=False).tolist()
                    ul_t = torch.tensor(ul, dtype=torch.long, device=device)
                    vl_t = torch.tensor(vl, dtype=torch.long, device=device)
                    es_sub = store.W_tw[(ell, ell + 1)].index_select(0, ul_t).index_select(1, vl_t).float().cpu()[None]
                    gm = 1.0
                tgt = specific_connection_target(es_sub)
                if not tgt['usable']:
                    continue
                wl = _window_layers(store, ell)
                needed_layers.update(wl)
                prepared.append((ell, ul, vl, es_sub, tgt, gm, wl))
            if not prepared:
                continue

            h_base = encoder.encode_base_layers(store, sorted(needed_layers))
            with torch.no_grad():
                h_base_t = target_encoder.encode_base_layers(store, store.active_layers)
                H_t = target_encoder.encode_window(h_base_t, store.active_layers, ops_t_all, wf_t_all)

            spec_losses, zh_valid_list, zm_valid_list = [], [], []
            zv_list, zh_list, mv_list = [], [], []
            for ell, ul, vl, es_sub, tgt, gm, wl in prepared:
                obs = ell + 1
                r_m = float(rng_np.random())
                if r_m < 0.45:
                    um, vm = store.make_bipartite_mask(ell, ul, vl, rng_np, extra_u_frac=0.0, extra_v_frac=0.0, training=True)
                elif r_m < 0.90:
                    eu = float(rng_np.uniform(0.20, 0.35))
                    ev = float(rng_np.uniform(0.35, 0.55))
                    um, vm = store.make_bipartite_mask(ell, ul, vl, rng_np, extra_u_frac=eu, extra_v_frac=ev, training=True)
                else:
                    um, vm = store.make_bipartite_mask(ell, ul, vl, rng_np, extra_u_frac=0.45, extra_v_frac=0.70, training=True)
                ops, wf = store.build_window_ops(wl, mask_pair=(ell, obs), u_mask_np=um, v_mask_np=vm, training=True, lorentz_dim=lorentz_dim)
                vis_frac = float((~vm).mean())

                H = encoder.encode_window(h_base, wl, ops, wf)
                ul_t = torch.tensor(ul, dtype=torch.long, device=device)
                vl_t = torch.tensor(vl, dtype=torch.long, device=device)
                zv = encoder.project_nodes(H[ell], ul_t)
                mu_v = encoder.project_nodes(H[obs], vl_t)
                has_up = 1.0 if (ell - 1) in wl else 0.0
                vis_meta = torch.tensor([[gm, vis_frac, has_up]] * len(ul), dtype=torch.float32, device=device)
                zh = predictor(zv, H[ell], ul_t, vis_meta)
                scores = predictor.score_relations(zh, mu_v)
                spec_losses.append(symmetric_specific_connection_loss(scores, es_sub.to(device), row_weight=row_weight))

                with torch.no_grad():
                    vc_idx = torch.nonzero(tgt['valid_cols'], as_tuple=True)[0].tolist()
                    vr_idx = torch.nonzero(tgt['valid_rows'], as_tuple=True)[0].tolist()
                    mu_vt = target_encoder.project_nodes(H_t[obs], vl_t[vc_idx])
                    zm = _top_k_jepa_target(tgt, mu_vt, curvature=curvature, max_norm=max_norm, top_k=4)
                zh_valid_list.append(zh[vr_idx])
                zm_valid_list.append(zm)
                zv_list.append(zv); zh_list.append(zh); mv_list.append(mu_v[:32])

            zv_all = torch.cat(zv_list, dim=0)
            zh_all = torch.cat(zh_list, dim=0)
            mv_all = torch.cat(mv_list, dim=0)
            spec_loss = torch.stack(spec_losses).mean()
            ZH_b = torch.cat(zh_valid_list, dim=0)
            ZM_b = torch.cat(zm_valid_list, dim=0)
            d2_nce = lorentz_pairwise_distance(ZH_b, ZM_b, curvature=curvature).square()
            lbl_nce = torch.arange(ZH_b.shape[0], device=device)
            jepa_loss = 0.5 * (
                F.cross_entropy(-d2_nce / 0.80, lbl_nce)
                + F.cross_entropy(-d2_nce.T / 0.80, lbl_nce)
            )
            vic_loss = (
                tangent_vicreg_loss(zv_all, curvature=curvature, std_target=std_target, group_size=1, cov_scale=0.10, center_scale=0.25)['loss']
                + tangent_vicreg_loss(zh_all, curvature=curvature, std_target=std_target, group_size=1, cov_scale=0.10, center_scale=0.25)['loss']
                + tangent_vicreg_loss(mv_all, curvature=curvature, std_target=std_target, group_size=1, cov_scale=0.10, center_scale=0.25)['loss']
            ) / 3.0
            W_rw = encoder.rw_proj.weight
            eye_l = torch.eye(W_rw.shape[0], device=W_rw.device, dtype=W_rw.dtype)
            orth_loss = (W_rw @ W_rw.T - eye_l).square().mean()
            loss = spec_loss + float(jepa_weight) * jepa_loss + float(vicreg_weight) * vic_loss + 0.02 * orth_loss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite Dual-Subspace Graph-JEPA loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 2.0, error_if_nonfinite=True)
            opt.step()
            _ema_update(target_encoder, encoder, m_ema)
            sum_spec += float(spec_loss.detach())
            sum_jepa += float(jepa_loss.detach())
            sum_vic += float(vic_loss.detach())
            n_steps += 1

        sched.step()
        v50 = _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, extra_u_frac=0.30, extra_v_frac=0.50)
        vuv = _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, extra_u_frac=0.0, extra_v_frac=0.0)
        entry = {
            'epoch': epoch, 'elapsed_sec': round(time.time() - t0, 2),
            'ema_m': round(m_ema, 5),
            'train_spec_kl': sum_spec / max(n_steps, 1),
            'train_jepa_dL2': sum_jepa / max(n_steps, 1),
            'train_vicreg': sum_vic / max(n_steps, 1),
            'val_50': v50, 'val_uv': vuv,
        }
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        _save_curves(history, baselines, curve_path)

        score = _selection_score(v50, vuv)
        if math.isfinite(score) and score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {
                'encoder': {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                'target_encoder': {k: v.detach().cpu().clone() for k, v in target_encoder.state_dict().items()},
                'predictor': {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()},
            }

    last_state = {
        'epoch': epochs,
        'encoder': {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
        'target_encoder': {k: v.detach().cpu().clone() for k, v in target_encoder.state_dict().items()},
        'predictor': {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()},
        'optimizer': opt.state_dict(),
    }

    tasks_slug = '_'.join(dictionary.registered_tasks)
    layers_slug = '_'.join(f'B{i + 1}' for i in store.active_layers)
    stem = f'stage2_graphjepa_{tasks_slug}_{layers_slug}_{run_tag}'
    ckpt_path = cfg.checkpoints_path / f'{stem}.pt'
    coords_best_path = cfg.checkpoints_path / f'{stem}_coords.pt'
    coords_last_path = cfg.checkpoints_path / f'{stem}_last_coords.pt'
    report_path = cfg.reports_path / f'{stem}.json'

    atomic_torch_save(ckpt_path, {
        'format': 'native_rw_shell_locked_infonce_masked_graphjepa_v6',
        'state_dict': best_state, 'last_state': last_state,
        'best_epoch': best_epoch, 'last_epoch': epochs,
        'graph_ckpt': str(graph_ckpt), 'gap1_cache': str(gap1_cache_path),
        'config': {
            'd_model': store.d_model,
            'hidden_dim': hidden_dim, 'pred_hidden_dim': pred_hidden_dim,
            'lorentz_dim': lorentz_dim, 'num_hops': num_hops,
            'dropout': dropout,
            'intrinsic_role_dims': INTRINSIC_ROLE_DIMS,
            'intrinsic_feat_dim': store.intrinsic_feat_dim,
            'row_weight': row_weight,
            'real_passes': real_passes, 'std_target': std_target,
            'curvature': curvature, 'max_norm': max_norm,
            'jepa_weight': jepa_weight, 'vicreg_weight': vicreg_weight,
            'dict_groups_per_epoch': dict_groups_per_epoch,
            'recv_subsample': recv_subsample, 'num_tokens': cfg.num_tokens,
        },
    })

    def _export_and_audit(state_dict, out_coords_path, label):
        encoder.load_state_dict(state_dict['encoder'])
        target_encoder.load_state_dict(state_dict['target_encoder'])
        predictor.load_state_dict(state_dict['predictor'])
        evals = {
            'mask50_M4': _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, extra_u_frac=0.30, extra_v_frac=0.50, use_m8=False),
            'mask50_M8': _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, extra_u_frac=0.30, extra_v_frac=0.50, use_m8=True),
            'uv_only_M4': _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, extra_u_frac=0.0, extra_v_frac=0.0, use_m8=False),
            'uv_only_M8': _evaluate_regime(encoder, target_encoder, predictor, store, val_recs, curvature, extra_u_frac=0.0, extra_v_frac=0.0, use_m8=True),
        }
        # Also evaluate unmasked Lorentz-64D compression of full native graph
        encoder.eval(); predictor.eval()
        h_b = encoder.encode_base_layers(store, store.active_layers)
        ops_f, wf_f = store.build_window_ops(store.active_layers, training=False, lorentz_dim=lorentz_dim)
        H_f = encoder.encode_window(h_b, store.active_layers, ops_f, wf_f)
        rm4_u, rm8_u = [], []
        for rec in val_recs:
            mp = _map_record_locals(rec, store, allowed_only=False)
            if mp is None: continue
            ell, uk, ul, vk, vl = mp
            ul_t = torch.tensor(ul, dtype=torch.long, device=device)
            vl_t = torch.tensor(vl, dtype=torch.long, device=device)
            zv = encoder.project_nodes(H_f[ell], ul_t)
            mv = encoder.project_nodes(H_f[ell + 1], vl_t)
            vm = torch.tensor([[float(rec.get('gamma', 1.0)), 1.0, 1.0 if (ell - 1) in H_f else 0.0]] * len(ul), dtype=torch.float32, device=device)
            sc = predictor.score_relations(predictor(zv, H_f[ell], ul_t, vm), mv)
            ho_u = rec['source_heldout'][uk] if 'source_heldout' in rec else None
            r4 = _score_matrix_metrics(sc, rec['edge_strength'][:, uk, :][:, :, vk], ho_u)
            r8 = _score_matrix_metrics(sc, _combined_val_edges(rec)[:, uk, :][:, :, vk], ho_u)
            if r4: rm4_u.append(r4)
            if r8: rm8_u.append(r8)
        evals['unmasked_M4'] = _aggregate_metrics(rm4_u)
        evals['unmasked_M8'] = _aggregate_metrics(rm8_u)

        bank, geom = _export_full_coords(target_encoder, store, curvature)
        nn_rep = _eval_coords_functional_neighbors(bank, gap1_ds, curvature)
        loc_rep = _audit_bank_locality(bank, curvature)
        atomic_torch_save(out_coords_path, {
            'format': 'native_rw_graphjepa_coords_v1',
            'bank': bank, 'curvature': curvature,
            'region_definition': f'Stage 2B Shell-Locked Dual-Subspace InfoNCE Graph-JEPA EMA coords ({label}) in L^64',
            'dictionary_checkpoint': str(ckpt), 'model_checkpoint': str(ckpt_path),
        })
        return {'coordinates': str(out_coords_path), 'evals': evals, 'ego_functional_neighbors': nn_rep, 'region_locality': loc_rep, 'geometry': geom}

    best_bundle = _export_and_audit(best_state, coords_best_path, f'best_ep{best_epoch}')
    last_bundle = _export_and_audit(last_state, coords_last_path, f'last_ep{epochs}') if best_epoch != epochs else best_bundle

    report = {
        'architecture': 'stage2b_shell_locked_dual_subspace_infonce_masked_graphjepa_v6_lorentz64',
        'intrinsic_role_dims_kept': INTRINSIC_ROLE_DIMS,
        'graph_ckpt': str(graph_ckpt), 'gap1_cache': str(gap1_cache_path),
        'checkpoint': str(ckpt_path),
        'coordinates': str(coords_best_path),
        'last_coordinates': str(coords_last_path if best_epoch != epochs else coords_best_path),
        'training_curves_png': str(curve_path),
        'baselines': baselines,
        'best_epoch': best_epoch, 'last_epoch': epochs,
        'best_evals': best_bundle['evals'], 'last_evals': last_bundle['evals'],
        'ego_functional_neighbors': best_bundle['ego_functional_neighbors'],
        'last_ego_functional_neighbors': last_bundle['ego_functional_neighbors'],
        'region_locality': best_bundle['region_locality'],
        'last_region_locality': last_bundle['region_locality'],
        'geometry': best_bundle['geometry'], 'last_geometry': last_bundle['geometry'],
        'split_isolation': {k: v for k, v in gap1_ds['isolation'].items() if k != 'heldout_ids'},
        'epochs': history, 'ec_status': 'not_run',
    }
    _save_curves(history, baselines, curve_path)
    atomic_write_json(report_path, report)
    return {
        'report': str(report_path), 'checkpoint': str(ckpt_path),
        'coordinates': str(coords_best_path), 'last_coordinates': report['last_coordinates'],
        'training_curves_png': str(curve_path),
        'best_epoch': best_epoch, 'last_epoch': epochs,
        'best_evals': best_bundle['evals'],
        'ego_functional_neighbors': best_bundle['ego_functional_neighbors'],
        'last_ego_functional_neighbors': last_bundle['ego_functional_neighbors'],
        'ec_status': 'not_run',
    }
