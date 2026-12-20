"""Stage 2B v7: RW-Driven Directed Hyperbolic Graph-JEPA.

Implements the staged v7 overhaul over a SINGLE persistent Lorentz-64D coordinate
table z_u in L^64 per primitive (format='native_rw_graphjepa_coords_v1'):
  - Knife 1: Asymmetric dual native RW direct pass-through (zero-mean centered w_cent
             and unit r_unit + 11D Z-scored intrinsic features, NO even-GELU collapse,
             NO Task ID, NO Layer ID).
  - Knife 2a: Procrustes-to-learned-RW aligned leak-free 2-step EM-completed visible SVD,
              same-polarity non-negative factored O(N^2 d) collaborative peer propagation,
              coordinate-preserving 2-hop bipartite messages, and fast integer-square
              sharpened directed/signed/visible-RW graph attention over G_visible
              (bit-exact 0.0 masked-edge & heldout isolation BEFORE any reduction;
              intrinsic role cols 0..10 only).
  - Knife 2b: Directed hyperbolic role flow s_{u->v} = -d_L^2(pi_out(z_u), pi_in(z_v)) / tau
              computed strictly from the single persistent coordinate z_u in L^64.
  - Knife 3: Direct masked relation distribution prediction (log p_hat_u(v) = log_softmax_v(s))
             with candidate-aligned specificity readout beta * (log p_hat_u(v) - lse_u).
  - v7.4: Unlocked hyperbolic radii (vs hard shell lock ablation) with soft
          anti-saturation hinge + tangent VICReg.

No Stage 3 EC execution ('ec_status': 'not_run').
"""
from __future__ import annotations

from copy import deepcopy
import math
import random
import re
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .geometry import (
    lorentz_log_origin,
    lorentz_pairwise_distance,
    project_role_subspace,
    smooth_exp,
    tangent_vicreg_loss,
)
from .masked_jepa import (
    INTRINSIC_ROLE_DIMS,
    FullVisibleGraphStore,
    _aggregate_metrics,
    _audit_bank_locality,
    _canonical_qr,
    _combined_val_edges,
    _compute_baselines,
    _eval_coords_functional_neighbors,
    _map_record_locals,
    _score_matrix_metrics,
    _selection_score,
    _tangent_stats,
    _window_layers,
    symmetric_specific_connection_loss,
)
from .model import lorentz_antipode, specific_connection_target


def _inv_softplus(y: float) -> float:
    yf = max(float(y), 1e-6)
    return yf + math.log(-math.expm1(-yf)) if yf < 20.0 else yf


def _adaptive_sq_row_norm(mat: torch.Tensor, thr: float, dtype: torch.dtype) -> torch.Tensor:
    """Fast Tensor-Core friendly sharpening: F.relu(mat - thr_eff)^2 row-normalized.

    Uses adaptive thr_eff = min(thr, 0.35 * row_max) so tiny synthetic selftest matrices
    keep active edges while 4228x4228 real matrices prune dense background tail noise.
    """
    row_max = mat.amax(dim=1, keepdim=True)
    thr_t = mat.new_tensor(float(thr))
    thr_eff = torch.minimum(thr_t, 0.35 * row_max)
    x = F.relu(mat - thr_eff)
    x2 = x * x
    denom = x2.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return (x2 / denom).to(dtype)


def _sign_mask_from_target(T_pos: torch.Tensor, sc_pos: torch.Tensor,
                           lift_thr: float = 1.5, sc_thr: float = 0.35) -> torch.Tensor:
    """Pitfall D guard: T_pos sums to 1 over K sources, so specificity lift is K * T_pos."""
    K = float(T_pos.shape[0])
    return (K * T_pos > float(lift_thr)) & (sc_pos.abs() > float(sc_thr))


def _binary_auroc(logits: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Rank-based AUROC in float64 with no external sklearn dependency."""
    y = labels.detach().reshape(-1).bool().cpu()
    s = logits.detach().reshape(-1).double().cpu()
    n_pos = int(y.sum().item())
    n_neg = int((~y).sum().item())
    if n_pos == 0 or n_neg == 0:
        return None
    order = torch.argsort(s, stable=True)
    ranks = torch.empty_like(s)
    ranks[order] = torch.arange(1, s.numel() + 1, dtype=torch.float64)
    pos_rank_sum = float(ranks[y].sum().item())
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def _top_k_jepa_target_v7(tgt, mu_vt, curvature, max_norm, top_k=4):
    """Sharp top-k specificity EMA target in Lorentz space (no hard shell lock)."""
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


def _fit_width(x: torch.Tensor, target_w: int) -> torch.Tensor:
    """Slice or zero-pad trailing dimension of x to target_w."""
    w = int(x.shape[-1])
    if w == target_w:
        return x
    if w > target_w:
        return x[..., :target_w]
    return F.pad(x, (0, target_w - w))


class V7GraphOperatorStore:
    """Wraps FullVisibleGraphStore with RW-aligned EM-SVD & factored peer operators."""

    def __init__(self, graph_payload, dictionary, reference, device='cpu', lorentz_dim=64):
        self.base = FullVisibleGraphStore(graph_payload, dictionary, reference, device=device)
        self.device = self.base.device
        self.mm_dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.active_layers = self.base.active_layers
        self.d_model = self.base.d_model
        self.nodes = self.base.nodes
        self.dict_to_local = self.base.dict_to_local
        self.heldout_mask = self.base.heldout_mask
        self.heldout_np = self.base.heldout_np
        self.train_pool_np = self.base.train_pool_np
        self.role_intrinsic_z = self.base.role_intrinsic_z
        self.intrinsic_feat_dim = INTRINSIC_ROLE_DIMS
        self.r_unit = self.base.r_unit
        self.w_unit = self.base.w_unit
        self.W_pos = self.base.W_pos
        self.W_neg = self.base.W_neg
        self.W_tw = self.base.W_tw

        # Parameter-free LN centering of write vectors
        self.w_cent = {}
        for m in self.active_layers:
            wc = self.w_unit[m] - self.w_unit[m].mean(dim=-1, keepdim=True)
            self.w_cent[m] = F.normalize(wc, dim=-1).contiguous()

        # Role-matched spectral width (default 32D matching Lorentz-64D half-space)
        self.q_spec = min(32, max(2, int(lorentz_dim) // 2))
        g = torch.Generator(device='cpu')
        g.manual_seed(2027)
        max_q = min(self.d_model, max(4, 2 * self.q_spec))
        self.P_anchor_256 = torch.linalg.qr(
            torch.randn(self.d_model, max_q, generator=g)
        )[0].to(self.device).contiguous()
        self.q_spec = min(self.q_spec, max(2, max_q // 2))

        # Precompute cross-layer 768D RW cosine^2 & signed_consistency; keep VW_dense on CPU to save VRAM
        self.RW_cos2 = {}
        self.SC_dense = {}
        self.VW_dense = {}
        for pk, ed in graph_payload['edges_dense'].items():
            u_str, v_str = pk.split('->')
            a, b = int(u_str[1:]) - 1, int(v_str[1:]) - 1
            self.SC_dense[(a, b)] = ed['signed_consistency'].to(dtype=self.mm_dtype, device=self.device).contiguous()
            if 'vw_ln2' in ed:
                self.VW_dense[(a, b)] = ed['vw_ln2'].to(dtype=torch.float16, device='cpu').contiguous()
            self.RW_cos2[(a, b)] = (self.w_cent[a] @ self.r_unit[b].T).square().to(self.mm_dtype).contiguous()

        # Precompute intra-layer RW peer operators (strictly heldout-isolated for training)
        self.intra_rw_tr = self._build_intra_rw(training=True)
        self.intra_rw_ev = self._build_intra_rw(training=False)

        self._pair_cache = {}
        self._cache_mode = None

    def clear_pair_cache(self):
        self._pair_cache.clear()
        self._cache_mode = None

    @torch.no_grad()
    def _build_intra_rw(self, training=True):
        pu, pv = {}, {}
        z = torch.zeros((), device=self.device, dtype=torch.float32)
        for m in self.active_layers:
            su = (self.w_cent[m] @ self.w_cent[m].T).square().float()
            sv = (self.r_unit[m] @ self.r_unit[m].T).square().float()
            su.fill_diagonal_(0.0)
            sv.fill_diagonal_(0.0)
            if training:
                ok = ~self.heldout_mask[m]
                m2 = ok[:, None] & ok[None, :]
                su = torch.where(m2, su, z)
                sv = torch.where(m2, sv, z)
            pu[m] = _adaptive_sq_row_norm(su, thr=0.010, dtype=self.mm_dtype)
            pv[m] = _adaptive_sq_row_norm(sv, thr=0.010, dtype=self.mm_dtype)
        return pu, pv

    def make_bipartite_mask(self, ell, u_locs, v_locs, rng, *,
                            extra_u_frac=0.0, extra_v_frac=0.0, training=True):
        return self.base.make_bipartite_mask(
            ell, u_locs, v_locs, rng,
            extra_u_frac=extra_u_frac, extra_v_frac=extra_v_frac, training=training,
        )

    @torch.no_grad()
    def build_pair_ops(self, a, b, *, um_np=None, vm_np=None, um_t=None, vm_t=None,
                       anchor_out=None, anchor_in=None, q_half=32,
                       training=True, include_svd=True, n_spec_iter=3, em_steps=2):
        """Build strictly masked, RW-aligned EM-SVD & factored peer directed pair operators."""
        is_base = (um_np is None and vm_np is None and um_t is None and vm_t is None)
        mode_key = (bool(training), bool(include_svd), int(q_half), anchor_out is not None and anchor_in is not None)
        if self._cache_mode is not None and self._cache_mode != mode_key:
            self._pair_cache.clear()
        self._cache_mode = mode_key

        ck = (int(a), int(b), mode_key)
        if is_base and ck in self._pair_cache:
            return self._pair_cache[ck]

        dtype = self.mm_dtype
        wp = self.W_pos[(a, b)].float()
        wn = self.W_neg[(a, b)].float()
        wt = self.W_tw[(a, b)].float()
        rw2 = self.RW_cos2[(a, b)].float()

        # Bit-exact mask BEFORE any reduction
        keep = torch.ones_like(wp, dtype=torch.bool)
        if training:
            keep &= (~self.heldout_mask[a])[:, None] & (~self.heldout_mask[b])[None, :]
        mu_a = mv_b = None
        if um_t is not None and vm_t is not None:
            umd = um_t.to(self.device, dtype=torch.bool)
            vmd = vm_t.to(self.device, dtype=torch.bool)
            keep &= ~(umd[:, None] & vmd[None, :])
            mu_a, mv_b = umd.float().unsqueeze(1), vmd.float().unsqueeze(1)
        elif um_np is not None and vm_np is not None:
            umd = torch.from_numpy(um_np).to(self.device, dtype=torch.bool)
            vmd = torch.from_numpy(vm_np).to(self.device, dtype=torch.bool)
            keep &= ~(umd[:, None] & vmd[None, :])
            mu_a, mv_b = umd.float().unsqueeze(1), vmd.float().unsqueeze(1)

        z = torch.zeros((), device=self.device, dtype=torch.float32)
        wp = torch.where(keep, wp, z)
        wn = torch.where(keep, wn, z)
        wt = torch.where(keep, wt, z)
        rw2 = torch.where(keep, rw2, z)

        kf = keep.float()
        Pr = wt / wt.sum(dim=1, keepdim=True).clamp_min(1e-8)
        col_mean = Pr.sum(dim=0, keepdim=True) / kf.sum(dim=0, keepdim=True).clamp_min(1.0)
        Prc = torch.where(keep, Pr / col_mean.clamp_min(1e-8), z)

        vis_out_deg = torch.stack([
            wp.sum(dim=1).clamp_min(0.0).log1p(),
            wn.sum(dim=1).clamp_min(0.0).log1p(),
            wt.sum(dim=1).clamp_min(0.0).log1p(),
            kf.mean(dim=1),
        ], dim=-1)
        vis_in_deg = torch.stack([
            wp.sum(dim=0).clamp_min(0.0).log1p(),
            wn.sum(dim=0).clamp_min(0.0).log1p(),
            wt.sum(dim=0).clamp_min(0.0).log1p(),
            kf.mean(dim=0),
        ], dim=-1)

        op = {
            'out_tw': _adaptive_sq_row_norm(Prc, thr=1.8, dtype=dtype),
            'in_tw': _adaptive_sq_row_norm(Prc.T, thr=1.8, dtype=dtype),
            'out_pos': _adaptive_sq_row_norm(wp, thr=0.5, dtype=dtype),
            'in_pos': _adaptive_sq_row_norm(wp.T, thr=0.5, dtype=dtype),
            'out_neg': _adaptive_sq_row_norm(wn, thr=0.5, dtype=dtype),
            'in_neg': _adaptive_sq_row_norm(wn.T, thr=0.5, dtype=dtype),
            'out_rw': _adaptive_sq_row_norm(rw2, thr=0.007, dtype=dtype),
            'in_rw': _adaptive_sq_row_norm(rw2.T, thr=0.007, dtype=dtype),
            'vis_out_deg': vis_out_deg,
            'vis_in_deg': vis_in_deg,
        }

        spec_res = None
        if include_svd:
            q_target = max(1, int(q_half))
            q_eff = min(q_target, int(wp.shape[0]), int(wp.shape[1]), self.q_spec)
            row_act = (~self.heldout_mask[a]).float().unsqueeze(1) if training else torch.ones(wp.shape[0], 1, device=self.device)
            col_act = (~self.heldout_mask[b]).float().unsqueeze(1) if training else torch.ones(wp.shape[1], 1, device=self.device)

            if anchor_out is not None and anchor_in is not None:
                ao = _fit_width(anchor_out.detach().to(device=self.device, dtype=torch.float32), q_eff)
                ai = _fit_width(anchor_in.detach().to(device=self.device, dtype=torch.float32), q_eff)
                Aw = F.normalize(ao, dim=-1, eps=1e-8) * row_act
                Ar = F.normalize(ai, dim=-1, eps=1e-8) * col_act
            else:
                P_in_anc = self.P_anchor_256[:, :q_eff]
                P_out_anc = self.P_anchor_256[:, q_eff:2 * q_eff]
                Aw = F.normalize(self.w_cent[a] @ P_out_anc, dim=-1, eps=1e-8) * row_act
                Ar = F.normalize(self.r_unit[b] @ P_in_anc, dim=-1, eps=1e-8) * col_act

            L = torch.where(keep, (Prc + 0.25).log(), z)
            rm = L.sum(dim=1, keepdim=True) / kf.sum(dim=1, keepdim=True).clamp_min(1.0)
            cm = L.sum(dim=0, keepdim=True) / kf.sum(dim=0, keepdim=True).clamp_min(1.0)
            gm = L.sum() / kf.sum().clamp_min(1.0)
            M_vis = torch.where(keep, L - rm - cm + gm, z)
            M16 = M_vis.to(dtype).contiguous()

            eye_q = torch.eye(wp.shape[1], q_eff, device=self.device) * col_act
            Vq = _canonical_qr(Ar + 1e-6 * eye_q)
            for _ in range(max(1, int(n_spec_iter))):
                Uq = _canonical_qr(torch.mm(M16, Vq.to(dtype)).float())
                Vq = _canonical_qr(torch.mm(Uq.to(dtype).T, M16).T.float())
            B_sm = Uq.T @ torch.mm(M16, Vq.to(dtype)).float()
            us, sv, vhs = torch.linalg.svd(B_sm)
            rt = sv.clamp_min(1e-6).sqrt().unsqueeze(0)
            Us = (Uq @ us) * rt * row_act
            Vs = (Vq @ vhs.T) * rt * col_act

            # Exact O(N d^2) rank-1 block EM completion (zero dense N x N residual alloc!)
            if not is_base and em_steps > 0 and mu_a is not None and mv_b is not None:
                mu_eff = mu_a * row_act
                mv_eff = mv_b * col_act
                for _ in range(int(em_steps)):
                    Us_m = mu_eff * Us
                    Vs_m = mv_eff * Vs
                    Uq = _canonical_qr(torch.mm(M16, Vq.to(dtype)).float() + Us_m @ (Vs_m.T @ Vq))
                    Vq = _canonical_qr(torch.mm(Uq.to(dtype).T, M16).T.float() + Vs_m @ (Us_m.T @ Uq))
                    B_sm = Uq.T @ (torch.mm(M16, Vq.to(dtype)).float() + Us_m @ (Vs_m.T @ Vq))
                    us, sv, vhs = torch.linalg.svd(B_sm)
                    rt = sv.clamp_min(1e-6).sqrt().unsqueeze(0)
                    Us = (Uq @ us) * rt * row_act
                    Vs = (Vq @ vhs.T) * rt * col_act

            C = (Us * row_act).T @ Aw + (Vs * col_act).T @ Ar + 1e-4 * torch.eye(q_eff, device=self.device)
            pc, _, qhc = torch.linalg.svd(C)
            R_al = pc @ qhc
            u_sp = F.normalize(Us @ R_al, dim=-1, eps=1e-8) * row_act
            v_sp = F.normalize(Vs @ R_al, dim=-1, eps=1e-8) * col_act

            # Same-polarity non-negative factored O(N^2 d) peer bridges (0-diagonal, zero N x N alloc!)
            Sop = F.normalize(wp, dim=1, eps=1e-8).to(dtype)
            Son = F.normalize(wn, dim=1, eps=1e-8).to(dtype)
            Sip = F.normalize(wp.T, dim=1, eps=1e-8).to(dtype)
            Sin = F.normalize(wn.T, dim=1, eps=1e-8).to(dtype)
            du = Sop.float().square().sum(dim=1, keepdim=True) + Son.float().square().sum(dim=1, keepdim=True)
            dv = Sip.float().square().sum(dim=1, keepdim=True) + Sin.float().square().sum(dim=1, keepdim=True)
            Xo = F.normalize(u_sp + 0.25 * Aw, dim=-1, eps=1e-8) * row_act
            Xi = F.normalize(v_sp + 0.25 * Ar, dim=-1, eps=1e-8) * col_act
            Xo_mm = Xo.to(dtype)
            Xi_mm = Xi.to(dtype)
            up_raw = (
                torch.mm(Sop, torch.mm(Sop.T, Xo_mm)).float()
                + torch.mm(Son, torch.mm(Son.T, Xo_mm)).float()
                - du * Xo
            )
            vp_raw = (
                torch.mm(Sip, torch.mm(Sip.T, Xi_mm)).float()
                + torch.mm(Sin, torch.mm(Sin.T, Xi_mm)).float()
                - dv * Xi
            )
            u_peer = F.normalize(up_raw, dim=-1, eps=1e-8) * row_act
            v_peer = F.normalize(vp_raw, dim=-1, eps=1e-8) * col_act

            # Coordinate-preserving 2-hop bipartite messages
            m1_i = F.normalize(torch.mm(op['in_tw'], Xo_mm).float(), dim=-1, eps=1e-8) * col_act
            m1_o = F.normalize(torch.mm(op['out_tw'], Xi_mm).float(), dim=-1, eps=1e-8) * row_act
            msg2_out = F.normalize(torch.mm(op['out_tw'], m1_i.to(dtype)).float(), dim=-1, eps=1e-8) * row_act
            msg2_in = F.normalize(torch.mm(op['in_tw'], m1_o.to(dtype)).float(), dim=-1, eps=1e-8) * col_act

            u_sp = _fit_width(u_sp, self.q_spec)
            v_sp = _fit_width(v_sp, self.q_spec)
            u_peer = _fit_width(u_peer, self.q_spec)
            v_peer = _fit_width(v_peer, self.q_spec)
            msg2_out = _fit_width(msg2_out, self.q_spec)
            msg2_in = _fit_width(msg2_in, self.q_spec)
            spec_res = (
                u_sp.contiguous(), v_sp.contiguous(),
                u_peer.contiguous(), v_peer.contiguous(),
                msg2_out.contiguous(), msg2_in.contiguous(),
            )

        res = (op, spec_res)
        if is_base:
            self._pair_cache[ck] = res
        return res

    @torch.no_grad()
    def build_window_ops(self, window_layers, *, mask_pair=None, um_np=None, vm_np=None,
                         pair_masks=None, anchor_rw=None, q_half=32,
                         training=True, include_svd=True):
        """Return (ops, win_feats) strictly masked BEFORE any reduction."""
        wset = set(window_layers)
        ops = {}
        spec_in, spec_out, peer_in, peer_out, msg2_in, msg2_out, deg_in, deg_out = (
            {}, {}, {}, {}, {}, {}, {}, {}
        )
        for a in sorted(wset):
            b = a + 1
            if b not in wset or (a, b) not in self.W_pos:
                continue
            ao = anchor_rw[a][1] if (anchor_rw is not None and a in anchor_rw) else None
            ai = anchor_rw[b][0] if (anchor_rw is not None and b in anchor_rw) else None
            if pair_masks is not None and (a, b) in pair_masks:
                um_t, vm_t = pair_masks[(a, b)]
                op, sp = self.build_pair_ops(
                    a, b, um_t=um_t, vm_t=vm_t, anchor_out=ao, anchor_in=ai, q_half=q_half,
                    training=training, include_svd=include_svd,
                )
            elif mask_pair is not None and (a, b) == mask_pair and (um_np is not None and vm_np is not None):
                op, sp = self.build_pair_ops(
                    a, b, um_np=um_np, vm_np=vm_np, anchor_out=ao, anchor_in=ai, q_half=q_half,
                    training=training, include_svd=include_svd,
                )
            else:
                op, sp = self.build_pair_ops(
                    a, b, anchor_out=ao, anchor_in=ai, q_half=q_half,
                    training=training, include_svd=include_svd,
                )
            ops[(a, b)] = op
            deg_out[a] = op['vis_out_deg']
            deg_in[b] = op['vis_in_deg']
            if sp is not None:
                u_sp, v_sp, u_pr, v_pr, m2_o, m2_i = sp
                spec_out[a] = u_sp
                spec_in[b] = v_sp
                peer_out[a] = u_pr
                peer_in[b] = v_pr
                msg2_out[a] = m2_o
                msg2_in[b] = m2_i

        win_feats = {}
        for m in window_layers:
            n_m = len(self.nodes[m])
            z_deg = torch.zeros(n_m, 4, device=self.device, dtype=torch.float32)
            z_deg[..., 3] = 1.0
            z_sp = torch.zeros(n_m, self.q_spec, device=self.device, dtype=torch.float32)
            win_feats[m] = {
                'deg_in': deg_in.get(m, z_deg),
                'deg_out': deg_out.get(m, z_deg),
                'spec_in': spec_in.get(m, z_sp),
                'spec_out': spec_out.get(m, z_sp),
                'peer_in': peer_in.get(m, z_sp),
                'peer_out': peer_out.get(m, z_sp),
                'msg2_in': msg2_in.get(m, z_sp),
                'msg2_out': msg2_out.get(m, z_sp),
            }
        return ops, win_feats


class V7DirectedGraphJEPA(nn.Module):
    """RW-Driven Directed Hyperbolic Graph-JEPA with single persistent L^64 coordinates."""

    def __init__(self, d_model=768, intrinsic_feat_dim=INTRINSIC_ROLE_DIMS, q_spec=32,
                 hidden_dim=256, lorentz_dim=64, num_hops=2, curvature=1.0, max_norm=5.5,
                 dropout=0.20, use_graph_attn=True, shell_locked=False,
                 antipodal_signed=False, init_tau=None, init_beta_out=None):
        super().__init__()
        self.d_model = int(d_model)
        self.intrinsic_feat_dim = int(intrinsic_feat_dim)
        self.q_spec = int(q_spec)
        self.hidden_dim = int(hidden_dim)
        self.lorentz_dim = int(lorentz_dim)
        self.q_half = self.lorentz_dim // 2
        self.num_hops = int(num_hops)
        self.curvature = float(curvature)
        self.max_norm = float(max_norm)
        self.use_graph_attn = bool(use_graph_attn)
        self.shell_locked = bool(shell_locked)
        self.antipodal_signed = bool(antipodal_signed)
        if init_tau is None:
            init_tau = 1.35 if self.shell_locked else 2.60
        if init_beta_out is None:
            init_beta_out = 0.45 if self.shell_locked else 0.60

        # Knife 1: Asymmetric dual RW direct pass-through (NO Task ID, NO Layer ID, NO even-GELU collapse)
        in_d = 2 * self.d_model + self.intrinsic_feat_dim
        self.rw_in_mlp = nn.Sequential(
            nn.Linear(in_d, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.rw_out_mlp = nn.Sequential(
            nn.Linear(in_d, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.rw_to_half_in = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.q_half),
        )
        self.rw_to_half_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.q_half),
        )

        # Knife 2a: Directed, Signed + Visible-RW + Intra-layer Peer Graph Attention hops over G_visible
        if self.use_graph_attn:
            self.hop_in = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(hidden_dim * 6),
                    nn.Linear(hidden_dim * 6, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )
                for _ in range(self.num_hops)
            ])
            self.hop_out = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(hidden_dim * 6),
                    nn.Linear(hidden_dim * 6, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )
                for _ in range(self.num_hops)
            ])
            # Visibility-adaptive fusion scalars in shared q_half frame
            self.rw_bias_i = nn.Parameter(torch.tensor(-1.00))
            self.rw_slope_i = nn.Parameter(torch.tensor(2.00))
            self.rw_bias_o = nn.Parameter(torch.tensor(-1.00))
            self.rw_slope_o = nn.Parameter(torch.tensor(2.00))
            self.pr_bias_i = nn.Parameter(torch.tensor(-0.35))
            self.pr_slope_i = nn.Parameter(torch.tensor(1.20))
            self.pr_bias_o = nn.Parameter(torch.tensor(-0.35))
            self.pr_slope_o = nn.Parameter(torch.tensor(1.20))
            self.msg_w_i = nn.Parameter(torch.tensor(0.20))
            self.msg_w_o = nn.Parameter(torch.tensor(0.20))

            delta_in_dim = hidden_dim + 4 * self.q_half + 4
            self.gnn_delta_in = nn.Sequential(
                nn.LayerNorm(delta_in_dim),
                nn.Linear(delta_in_dim, max(64, hidden_dim // 2)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(64, hidden_dim // 2), self.q_half),
            )
            self.gnn_delta_out = nn.Sequential(
                nn.LayerNorm(delta_in_dim),
                nn.Linear(delta_in_dim, max(64, hidden_dim // 2)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(64, hidden_dim // 2), self.q_half),
            )
            nn.init.zeros_(self.gnn_delta_in[-1].weight)
            nn.init.zeros_(self.gnn_delta_in[-1].bias)
            nn.init.zeros_(self.gnn_delta_out[-1].weight)
            nn.init.zeros_(self.gnn_delta_out[-1].bias)

            self.rad_in = nn.Sequential(nn.LayerNorm(hidden_dim + 4), nn.Linear(hidden_dim + 4, 64), nn.GELU(), nn.Linear(64, 1))
            self.rad_out = nn.Sequential(nn.LayerNorm(hidden_dim + 4), nn.Linear(hidden_dim + 4, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.rad_in[-1].weight)
            nn.init.zeros_(self.rad_in[-1].bias)
            nn.init.zeros_(self.rad_out[-1].weight)
            nn.init.zeros_(self.rad_out[-1].bias)

        # Radial parameters: unlocked (v7.4) vs shell-locked ablation
        self.base_r_in = nn.Parameter(torch.tensor(_inv_softplus(2.15)))
        self.base_r_out = nn.Parameter(torch.tensor(_inv_softplus(2.15)))
        self.shell_radius = nn.Parameter(torch.tensor(1.35))
        self.radial_mod_head = nn.Linear(hidden_dim * 2, 1)
        nn.init.zeros_(self.radial_mod_head.weight)
        nn.init.zeros_(self.radial_mod_head.bias)

        # Standalone odd-equivariant signed polarity diagnostic branch (NEVER enters score_relations!)
        self.sign_dim = 16
        self.sign_p_out = nn.Linear(self.d_model, self.sign_dim, bias=False)
        self.sign_p_in = nn.Linear(self.d_model, self.sign_dim, bias=False)
        self.sign_mix_out = nn.Linear(self.sign_dim * 2, self.sign_dim, bias=False)
        self.sign_mix_in = nn.Linear(self.sign_dim * 2, self.sign_dim, bias=False)
        self.sign_bias = nn.Parameter(torch.tensor(0.0))

        # Scoring scalars
        self.log_tau = nn.Parameter(torch.tensor(math.log(float(init_tau))))
        self.raw_beta_out = nn.Parameter(torch.tensor(_inv_softplus(float(init_beta_out))))

    def rw_backbone_parameters(self):
        return (
            list(self.rw_in_mlp.parameters())
            + list(self.rw_out_mlp.parameters())
            + list(self.rw_to_half_in.parameters())
            + list(self.rw_to_half_out.parameters())
        )

    def temperature(self):
        return self.log_tau.exp().clamp(0.10, 6.0)

    def beta_out(self):
        return F.softplus(self.raw_beta_out).clamp(0.10, 6.0)

    def encode_rw_base(self, store, layers):
        """Knife 1: Per-node RW + 11D Z-scored intrinsic features (zero graph edges, zero heldout leak)."""
        base = {}
        for m in layers:
            ru = store.r_unit[m]
            wc = store.w_cent[m]
            iz = store.role_intrinsic_z[m]
            b_in = self.rw_in_mlp(torch.cat([ru, 0.35 * wc, 0.25 * iz], dim=-1))
            b_out = self.rw_out_mlp(torch.cat([wc, 0.35 * ru, 0.25 * iz], dim=-1))
            xi_rw_in = self.rw_to_half_in(b_in)
            xi_rw_out = self.rw_to_half_out(b_out)
            base[m] = (b_in, b_out, xi_rw_in, xi_rw_out)
        return base

    @torch.no_grad()
    def get_rw_anchors(self, store):
        base = self.encode_rw_base(store, store.active_layers)
        return {m: (b[2].detach(), b[3].detach()) for m, b in base.items()}

    def encode_window(self, store, window_layers, ops=None, win_feats=None, base=None, training_peers=True):
        """Encode window layers into single persistent L^64 coordinates & standalone sign vectors."""
        if base is None:
            base = self.encode_rw_base(store, window_layers)
        if ops is None:
            ops = {}
        intra_pu, intra_pv = store.intra_rw_tr if training_peers else store.intra_rw_ev
        dtype = store.mm_dtype

        Bin = {m: base[m][0] for m in window_layers}
        Bout = {m: base[m][1] for m in window_layers}
        Z_coords = {}
        xi_halves = {}

        if not self.use_graph_attn or not ops or win_feats is None:
            for m in window_layers:
                xi_in, xi_out = base[m][2], base[m][3]
                raw_tan = torch.cat([xi_in, xi_out], dim=-1)
                if self.shell_locked:
                    rad_mod = 1.0 + 0.12 * torch.tanh(self.radial_mod_head(torch.cat([Bin[m], Bout[m]], dim=-1)))
                    r_shell = self.shell_radius.clamp(0.65, 2.40) * rad_mod
                    tan = F.normalize(raw_tan, dim=-1, eps=1e-8) * r_shell
                else:
                    tan = raw_tan
                Z_coords[m] = smooth_exp(tan, curvature=self.curvature, max_norm=self.max_norm)
                xi_halves[m] = (xi_in, xi_out)
        else:
            Hin = Bin
            Hout = Bout
            for hop in range(self.num_hops):
                Nin, Nout = {}, {}
                Hi_mm = {m: Hin[m].to(dtype) for m in window_layers}
                Ho_mm = {m: Hout[m].to(dtype) for m in window_layers}
                for m in window_layers:
                    z0 = torch.zeros_like(Hin[m])
                    m_pr = torch.mm(intra_pv[m], Hi_mm[m]).float()
                    if (m - 1, m) in ops:
                        op = ops[(m - 1, m)]
                        up = Ho_mm[m - 1]
                        m_tw = torch.mm(op['in_tw'], up).float()
                        m_pos = torch.mm(op['in_pos'], up).float()
                        m_neg = torch.mm(op['in_neg'], up).float()
                        m_rw = torch.mm(op['in_rw'], up).float()
                    else:
                        m_tw = m_pos = m_neg = m_rw = z0
                    Nin[m] = Hin[m] + self.hop_in[hop](torch.cat([Hin[m], m_pr, m_tw, m_pos, m_neg, m_rw], dim=-1))

                    o_pr = torch.mm(intra_pu[m], Ho_mm[m]).float()
                    if (m, m + 1) in ops:
                        op = ops[(m, m + 1)]
                        dn = Hi_mm[m + 1]
                        o_tw = torch.mm(op['out_tw'], dn).float()
                        o_pos = torch.mm(op['out_pos'], dn).float()
                        o_neg = torch.mm(op['out_neg'], dn).float()
                        o_rw = torch.mm(op['out_rw'], dn).float()
                    else:
                        o_tw = o_pos = o_neg = o_rw = z0
                    Nout[m] = Hout[m] + self.hop_out[hop](torch.cat([Hout[m], o_pr, o_tw, o_pos, o_neg, o_rw], dim=-1))
                Hin, Hout = Nin, Nout

            for m in window_layers:
                wf_m = win_feats[m]
                rw_i = F.normalize(base[m][2], dim=-1, eps=1e-8)
                rw_o = F.normalize(base[m][3], dim=-1, eps=1e-8)
                si = _fit_width(wf_m['spec_in'], self.q_half)
                so = _fit_width(wf_m['spec_out'], self.q_half)
                pi = _fit_width(wf_m['peer_in'], self.q_half)
                po = _fit_width(wf_m['peer_out'], self.q_half)
                mi = _fit_width(wf_m['msg2_in'], self.q_half)
                mo = _fit_width(wf_m['msg2_out'], self.q_half)
                di = wf_m['deg_in']
                do = wf_m['deg_out']

                vis_i = di[:, 3:4]
                vis_o = do[:, 3:4]
                g_rw_i = torch.sigmoid(self.rw_bias_i + self.rw_slope_i * (1.0 - vis_i))
                g_rw_o = torch.sigmoid(self.rw_bias_o + self.rw_slope_o * (1.0 - vis_o))
                g_pr_i = torch.sigmoid(self.pr_bias_i + self.pr_slope_i * (1.0 - vis_i))
                g_pr_o = torch.sigmoid(self.pr_bias_o + self.pr_slope_o * (1.0 - vis_o))

                has_in = (si.norm(dim=-1, keepdim=True) > 1e-6).float()
                has_out = (so.norm(dim=-1, keepdim=True) > 1e-6).float()

                dir_i = F.normalize(
                    si + g_pr_i * pi + g_rw_i * rw_i + self.msg_w_i * mi + (1.0 - has_in) * rw_i,
                    dim=-1, eps=1e-8,
                )
                dir_o = F.normalize(
                    so + g_pr_o * po + g_rw_o * rw_o + self.msg_w_o * mo + (1.0 - has_out) * rw_o,
                    dim=-1, eps=1e-8,
                )
                di_res = 0.18 * torch.tanh(self.gnn_delta_in(torch.cat([Hin[m], rw_i, si, pi, mi, di], dim=-1)))
                do_res = 0.18 * torch.tanh(self.gnn_delta_out(torch.cat([Hout[m], rw_o, so, po, mo, do], dim=-1)))
                xi_in = dir_i + di_res
                xi_out = dir_o + do_res

                if self.shell_locked:
                    raw_tan = torch.cat([xi_in, xi_out], dim=-1)
                    rad_mod = 1.0 + 0.12 * torch.tanh(self.radial_mod_head(torch.cat([Hin[m], Hout[m]], dim=-1)))
                    r_shell = self.shell_radius.clamp(0.65, 2.40) * rad_mod
                    tan = F.normalize(raw_tan, dim=-1, eps=1e-8) * r_shell
                else:
                    ri = F.softplus(self.base_r_in + self.rad_in(torch.cat([Hin[m], di], dim=-1))).clamp(0.45, 4.20)
                    ro = F.softplus(self.base_r_out + self.rad_out(torch.cat([Hout[m], do], dim=-1))).clamp(0.45, 4.20)
                    tan = torch.cat([
                        F.normalize(xi_in, dim=-1, eps=1e-8) * ri,
                        F.normalize(xi_out, dim=-1, eps=1e-8) * ro,
                    ], dim=-1)
                Z_coords[m] = smooth_exp(tan, curvature=self.curvature, max_norm=self.max_norm)
                xi_halves[m] = (xi_in, xi_out)

        # Standalone odd-equivariant signed polarity vectors (diagnostic only; does NOT affect Z_coords!)
        sign_out, sign_in = {}, {}
        for m in window_layers:
            so0 = self.sign_p_out(store.w_cent[m])
            si0 = self.sign_p_in(store.r_unit[m])
            if (m, m + 1) in ops:
                op_o = ops[(m, m + 1)]
                xr = self.sign_p_in(store.r_unit[m + 1]).to(dtype)
                ms_o = torch.mm(op_o['out_pos'], xr).float() - torch.mm(op_o['out_neg'], xr).float()
            else:
                ms_o = torch.zeros_like(so0)
            if (m - 1, m) in ops:
                op_i = ops[(m - 1, m)]
                xw = self.sign_p_out(store.w_cent[m - 1]).to(dtype)
                ms_i = torch.mm(op_i['in_pos'], xw).float() - torch.mm(op_i['in_neg'], xw).float()
            else:
                ms_i = torch.zeros_like(si0)
            sign_out[m] = self.sign_mix_out(torch.cat([so0, ms_o], dim=-1))
            sign_in[m] = self.sign_mix_in(torch.cat([si0, ms_i], dim=-1))

        return Z_coords, {'sign_out': sign_out, 'sign_in': sign_in, 'xi_halves': xi_halves}

    def score_relations(self, z_u, z_v, *, align_specificity=True, return_aux=False):
        """Knife 2b & Knife 3: Directed flow strictly from single persistent coords z_u, z_v in L^64."""
        tau = self.temperature()
        pi_out = project_role_subspace(z_u, 'write', curvature=self.curvature, max_norm=self.max_norm)
        pi_in = project_role_subspace(z_v, 'read', curvature=self.curvature, max_norm=self.max_norm)
        s_pos = -lorentz_pairwise_distance(pi_out, pi_in, curvature=self.curvature).square() / tau
        sign_diff = None
        if self.antipodal_signed:
            s_neg = -lorentz_pairwise_distance(pi_out, lorentz_antipode(pi_in), curvature=self.curvature).square() / tau
            s_raw = torch.logaddexp(s_pos, s_neg)
            sign_diff = s_pos - s_neg
        else:
            s_raw = s_pos
        log_p_row = s_raw.log_softmax(dim=1)
        if align_specificity:
            scores = self.beta_out() * (log_p_row - torch.logsumexp(log_p_row, dim=0, keepdim=True))
        else:
            scores = s_raw
        if return_aux:
            return scores, {'s_raw': s_raw, 'log_p_row': log_p_row, 'sign_logit_geom': sign_diff}
        return scores

    def score_sign_diag(self, aux_out_u, aux_in_v):
        """Standalone odd-equivariant signed polarity logit (diagnostic only)."""
        return (aux_out_u @ aux_in_v.T) / math.sqrt(float(self.sign_dim)) + self.sign_bias


def _knife3_relation_loss(scores, log_p_row, strength, row_weight=0.25):
    """Knife 3 direct masked relation distribution loss (hubness-invariant col KL + row KL)."""
    tgt = specific_connection_target(strength)
    if not tgt['usable']:
        return None
    vr, vc = tgt['valid_rows'], tgt['valid_cols']
    Tp = tgt['T_pos'].to(scores.device).double()
    wc = tgt['p_bar_pos'].to(scores.device).double()

    sc_pos = scores[vr][:, vc].double()
    log_q_col = sc_pos.log_softmax(dim=0)
    kl_col = (wc * (torch.xlogy(Tp, Tp.clamp_min(1e-12)) - Tp * log_q_col).sum(dim=0)).sum()

    lp_pos = log_p_row[vr][:, vc].double()
    lp_norm = lp_pos.log_softmax(dim=1)
    row_mass = Tp.sum(dim=1, keepdim=True)
    row_ok = row_mass.squeeze(1) > 0
    if bool(row_ok.any()):
        Qr = Tp[row_ok] / row_mass[row_ok].clamp_min(1e-12)
        kl_row = (torch.xlogy(Qr, Qr.clamp_min(1e-12)) - Qr * lp_norm[row_ok]).sum(dim=1).mean()
    else:
        kl_row = kl_col.new_zeros(())
    return (kl_col + float(row_weight) * kl_row).to(scores.dtype)


def _soft_radial_hinge(z_coords_list, curvature=1.0, max_r=4.0):
    """Soft anti-saturation hinge without imposing a hard shell or per-layer radii."""
    terms = []
    for z in z_coords_list:
        xi = lorentz_log_origin(z, curvature=curvature)
        q = xi.shape[-1] // 2
        terms.append(F.relu(xi[:, :q].norm(dim=-1) - float(max_r)).square().mean())
        terms.append(F.relu(xi[:, q:].norm(dim=-1) - float(max_r)).square().mean())
    return torch.stack(terms).mean() if terms else torch.zeros(())


@torch.no_grad()
def _ema_update(target, online, momentum):
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.data.mul_(momentum).add_(po.data, alpha=1.0 - momentum)


def _warmstart_rw_backbone(model, store, src_layers, *, steps=500, seed=42, lr=1.5e-3):
    """Leak-free RW-only warm-start on non-heldout train_pool_np (ZERO graph edges, ZERO heldout)."""
    if steps <= 0 or not src_layers:
        return
    rw_params = model.rw_backbone_parameters()
    opt_rw = torch.optim.AdamW(
        rw_params + [model.log_tau, model.raw_beta_out],
        lr=float(lr), weight_decay=1e-2,
    )
    sched_rw = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rw, T_max=max(int(steps), 1), eta_min=float(lr) * 0.08)
    rng_rw = np.random.default_rng(int(seed) + 7)
    model.train()
    for _ in range(int(steps)):
        opt_rw.zero_grad(set_to_none=True)
        base = model.encode_rw_base(store, store.active_layers)
        Z_rw = {
            m: smooth_exp(torch.cat([base[m][2], base[m][3]], dim=-1),
                          curvature=model.curvature, max_norm=model.max_norm)
            for m in store.active_layers
        }
        losses = []
        for ell in src_layers:
            up, vp = store.train_pool_np[ell], store.train_pool_np[ell + 1]
            if len(up) < 2 or len(vp) < 2:
                continue
            ui = torch.from_numpy(rng_rw.choice(up, size=min(128, len(up)), replace=False)).to(store.device)
            vi = torch.from_numpy(rng_rw.choice(vp, size=min(384, len(vp)), replace=False)).to(store.device)
            es_sub = store.W_tw[(ell, ell + 1)].index_select(0, ui).index_select(1, vi).float().cpu()[None]
            sc, aux = model.score_relations(Z_rw[ell][ui], Z_rw[ell + 1][vi], align_specificity=True, return_aux=True)
            kl = _knife3_relation_loss(sc, aux['log_p_row'], es_sub.to(store.device), row_weight=0.25)
            if kl is not None:
                losses.append(kl)
        if losses:
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_rw.step()
        sched_rw.step()
    with torch.no_grad():
        if model.shell_locked:
            model.log_tau.fill_(math.log(1.35))
            model.raw_beta_out.fill_(_inv_softplus(0.45))
        else:
            model.log_tau.fill_(math.log(2.60))
            model.raw_beta_out.fill_(_inv_softplus(0.60))


@torch.no_grad()
def _eval_v7_regime(model, target_model, store, val_recs, *,
                    extra_u_frac=0.0, extra_v_frac=0.0, use_m8=False,
                    unmasked=False, align_specificity=True, seed=303):
    # Evaluate EMA target_model so validation matches exported _export_v7_full_coords!
    ev_model = target_model
    model.eval()
    ev_model.eval()
    store.clear_pair_cache()
    rng = np.random.default_rng(seed)
    curvature = ev_model.curvature
    base = ev_model.encode_rw_base(store, store.active_layers)
    anchor_rw = {m: (b[2].detach(), b[3].detach()) for m, b in base.items()}

    ops_all_t, wf_all_t = store.build_window_ops(
        store.active_layers, anchor_rw=anchor_rw, q_half=ev_model.q_half,
        training=False, include_svd=True,
    )
    Z_t_all, aux_all = ev_model.encode_window(
        store, store.active_layers, ops=ops_all_t, win_feats=wf_all_t,
        base=base, training_peers=False,
    )
    Z_all = Z_t_all

    rows = []
    all_zu, all_zv, all_pi_out, all_pi_in = [], [], [], []
    jepa_dl2 = jepa_sh = comp_t1 = 0.0
    comp_n = 0
    s_diag_logits, s_diag_labels = [], []
    s_geom_logits, s_geom_labels = [], []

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

        ul_t = torch.tensor(ul, dtype=torch.long, device=store.device)
        vl_t = torch.tensor(vl, dtype=torch.long, device=store.device)
        if unmasked:
            zu = Z_all[ell].index_select(0, ul_t)
            zv = Z_all[obs].index_select(0, vl_t)
            aux_so = aux_all['sign_out'][ell].index_select(0, ul_t)
            aux_si = aux_all['sign_in'][obs].index_select(0, vl_t)
        elif not ev_model.use_graph_attn:
            wl = [ell, obs]
            Z_w, aux_w = ev_model.encode_window(store, wl, ops={}, win_feats=None, base=base, training_peers=False)
            zu = Z_w[ell].index_select(0, ul_t)
            zv = Z_w[obs].index_select(0, vl_t)
            aux_so = aux_w['sign_out'][ell].index_select(0, ul_t)
            aux_si = aux_w['sign_in'][obs].index_select(0, vl_t)
        else:
            um, vm = store.make_bipartite_mask(ell, ul, vl, rng, extra_u_frac=extra_u_frac,
                                               extra_v_frac=extra_v_frac, training=False)
            wl = _window_layers(store, ell)
            ops, wf = store.build_window_ops(
                wl, mask_pair=(ell, obs), um_np=um, vm_np=vm,
                anchor_rw=anchor_rw, q_half=ev_model.q_half,
                training=False, include_svd=True,
            )
            Z_w, aux_w = ev_model.encode_window(store, wl, ops=ops, win_feats=wf, base=base, training_peers=False)
            zu = Z_w[ell].index_select(0, ul_t)
            zv = Z_w[obs].index_select(0, vl_t)
            aux_so = aux_w['sign_out'][ell].index_select(0, ul_t)
            aux_si = aux_w['sign_in'][obs].index_select(0, vl_t)

        sc, sc_aux = ev_model.score_relations(zu, zv, align_specificity=align_specificity, return_aux=True)
        rm = _score_matrix_metrics(sc, es, ho_u)
        if rm:
            rows.append(rm)

        # Edge sign diagnostic on strong functional edges: (K * T_pos > 1.5) & (|sc| > 0.35)
        if (ell, obs) in store.SC_dense:
            sc_true = store.SC_dense[(ell, obs)].index_select(0, ul_t).index_select(1, vl_t).float()
            vr_t = tgt['valid_rows'].to(store.device)
            vc_t = tgt['valid_cols'].to(store.device)
            sc_pos = sc_true[vr_t][:, vc_t]
            Tp_d = tgt['T_pos'].to(store.device).float()
            smask = _sign_mask_from_target(Tp_d, sc_pos, lift_thr=1.5, sc_thr=0.35)
            if bool(smask.any()):
                y_s = (sc_pos[smask] > 0)
                s_dl = ev_model.score_sign_diag(aux_so, aux_si)[vr_t][:, vc_t][smask]
                s_diag_logits.append(s_dl.cpu())
                s_diag_labels.append(y_s.cpu())
                if sc_aux['sign_logit_geom'] is not None:
                    s_gl = sc_aux['sign_logit_geom'][vr_t][:, vc_t][smask]
                    s_geom_logits.append(s_gl.cpu())
                    s_geom_labels.append(y_s.cpu())

        # Latent JEPA retrieval diagnostic in directed write -> read subspace
        vr_idx = torch.nonzero(tgt['valid_rows'], as_tuple=True)[0].tolist()
        vc_idx = torch.nonzero(tgt['valid_cols'], as_tuple=True)[0].tolist()
        pi_out_v = project_role_subspace(zu[vr_idx], 'write', curvature=curvature, max_norm=ev_model.max_norm)
        pi_in_t = project_role_subspace(Z_t_all[obs].index_select(0, vl_t[vc_idx]), 'read',
                                        curvature=curvature, max_norm=ev_model.max_norm)
        zm = _top_k_jepa_target_v7(tgt, pi_in_t, curvature=curvature, max_norm=ev_model.max_norm, top_k=4)
        pw = lorentz_pairwise_distance(pi_out_v, zm, curvature=curvature).square()
        K_v = len(vr_idx)
        jepa_dl2 += float(pw.diag().sum())
        if K_v > 1:
            jepa_sh += float(pw[~torch.eye(K_v, dtype=torch.bool, device=pw.device)].mean()) * K_v
        comp_t1 += float((pw.argsort(dim=1)[:, 0] == torch.arange(K_v, device=pw.device)).float().sum())
        comp_n += K_v

        all_zu.append(zu.cpu())
        all_zv.append(zv[:32].cpu())
        all_pi_out.append(project_role_subspace(zu, 'write', curvature=curvature, max_norm=ev_model.max_norm).cpu())
        all_pi_in.append(project_role_subspace(zv[:32], 'read', curvature=curvature, max_norm=ev_model.max_norm).cpu())

    agg = _aggregate_metrics(rows)
    cn = max(comp_n, 1)
    sign_diag = {'n_edges': 0, 'acc': None, 'auroc': None, 'geom_acc': None, 'geom_auroc': None}
    if s_diag_logits:
        lg = torch.cat(s_diag_logits)
        lb = torch.cat(s_diag_labels)
        sign_diag['n_edges'] = int(lb.numel())
        sign_diag['acc'] = float(((lg > 0) == lb).float().mean().item())
        sign_diag['auroc'] = _binary_auroc(lg, lb)
    if s_geom_logits:
        lgg = torch.cat(s_geom_logits)
        lbg = torch.cat(s_geom_labels)
        sign_diag['geom_acc'] = float(((lgg > 0) == lbg).float().mean().item())
        sign_diag['geom_auroc'] = _binary_auroc(lgg, lbg)

    agg.update({
        'jepa_dL2': jepa_dl2 / cn,
        'shuffled_dL2': jepa_sh / cn,
        'comp_8way_top1': comp_t1 / cn,
        'tau': float(ev_model.temperature().detach()),
        'beta_out': float(ev_model.beta_out().detach()),
        'sign_diagnostics': sign_diag,
        'z_u_stats': _tangent_stats(torch.cat(all_zu, dim=0), curvature) if all_zu else {},
        'z_v_stats': _tangent_stats(torch.cat(all_zv, dim=0), curvature) if all_zv else {},
        'pi_out_stats': _tangent_stats(torch.cat(all_pi_out, dim=0), curvature) if all_pi_out else {},
        'pi_in_stats': _tangent_stats(torch.cat(all_pi_in, dim=0), curvature) if all_pi_in else {},
    })
    return agg


@torch.no_grad()
def _export_v7_full_coords(target_model, store, curvature):
    """Export single persistent L^64 coordinate bank ('coords' ONLY, shape [N, 65])."""
    target_model.eval()
    store.clear_pair_cache()
    base = target_model.encode_rw_base(store, store.active_layers)
    anchor_rw = {m: (b[2].detach(), b[3].detach()) for m, b in base.items()}
    if target_model.use_graph_attn:
        ops, wf = store.build_window_ops(
            store.active_layers, anchor_rw=anchor_rw, q_half=target_model.q_half,
            training=False, include_svd=True,
        )
    else:
        ops, wf = {}, None
    Z_all, _ = target_model.encode_window(
        store, store.active_layers, ops=ops, win_feats=wf, base=base, training_peers=False,
    )
    bank, geom = {}, {}
    for ell in store.active_layers:
        coords = Z_all[ell].cpu()
        ids = store.nodes[ell].cpu().to(torch.long)
        bank[ell] = {'dict_ids': ids, 'coords': coords}
        pi_in = project_role_subspace(coords, 'read', curvature=curvature, max_norm=target_model.max_norm)
        pi_out = project_role_subspace(coords, 'write', curvature=curvature, max_norm=target_model.max_norm)
        geom[f'B{ell + 1}'] = {
            'total_atoms': len(ids),
            **_tangent_stats(coords, curvature),
            'pi_in_radius_mean': _tangent_stats(pi_in, curvature)['radius_mean'],
            'pi_out_radius_mean': _tangent_stats(pi_out, curvature)['radius_mean'],
        }
    return bank, geom


@torch.no_grad()
def _eval_subspace_functional_neighbors(bank, gap1_ds, curvature, max_norm=5.5):
    full_nn = _eval_coords_functional_neighbors(bank, gap1_ds, curvature)
    out = {'full_64d': full_nn}
    for role in ('write', 'read'):
        sub_bank = {
            ell: {
                'dict_ids': v['dict_ids'],
                'coords': project_role_subspace(v['coords'], role, curvature=curvature, max_norm=max_norm),
            }
            for ell, v in bank.items()
        }
        out[f'{role}_32d'] = _eval_coords_functional_neighbors(sub_bank, gap1_ds, curvature)
    return out


def _native_rw_sign_baseline(store, val_recs):
    hits = total = 0
    logits_all, labels_all = [], []
    for rec in val_recs:
        mapped = _map_record_locals(rec, store, allowed_only=False)
        if mapped is None:
            continue
        ell, uk, ul, vk, vl = mapped
        obs = ell + 1
        if (ell, obs) not in store.VW_dense or (ell, obs) not in store.SC_dense:
            continue
        es = rec['edge_strength'].float()[:, uk, :][:, :, vk]
        tgt = specific_connection_target(es)
        if not tgt['usable']:
            continue
        ul_t = torch.tensor(ul, dtype=torch.long, device=store.device)
        vl_t = torch.tensor(vl, dtype=torch.long, device=store.device)
        ul_c = torch.tensor(ul, dtype=torch.long, device='cpu')
        vl_c = torch.tensor(vl, dtype=torch.long, device='cpu')
        vr_t = tgt['valid_rows'].to(store.device)
        vc_t = tgt['valid_cols'].to(store.device)
        vw = store.VW_dense[(ell, obs)].index_select(0, ul_c).index_select(1, vl_c).to(
            device=store.device, dtype=torch.float32
        )[vr_t][:, vc_t]
        sc = store.SC_dense[(ell, obs)].index_select(0, ul_t).index_select(1, vl_t).float()[vr_t][:, vc_t]
        Tp = tgt['T_pos'].to(store.device).float()
        mk = _sign_mask_from_target(Tp, sc, lift_thr=1.5, sc_thr=0.35)
        if bool(mk.any()):
            lg = vw[mk]
            lb = (sc[mk] > 0)
            hits += int(((lg > 0) == lb).sum().item())
            total += int(lb.numel())
            logits_all.append(lg.cpu())
            labels_all.append(lb.cpu())
    return {
        'n_edges': total,
        'acc': (hits / total) if total > 0 else None,
        'auroc': _binary_auroc(torch.cat(logits_all), torch.cat(labels_all)) if logits_all else None,
    }


def _train_one_epoch_v7(model, target_model, opt, store, train_real, src_layers, *,
                        epoch, epochs, rng_py, rng_np,
                        loss_mode='knife3_rel_dist', align_specificity=True,
                        jepa_weight=0.0, vicreg_weight=0.005, radial_hinge_weight=0.005,
                        sign_weight=0.10, sim_steps=18, dict_window_groups=66,
                        batch_groups=4, ema_start=0.955, ema_end=0.990):
    model.train()
    target_model.eval()
    store.clear_pair_cache()
    device = store.device
    curvature = model.curvature
    max_norm = model.max_norm
    m_ema = ema_start + (ema_end - ema_start) * ((epoch - 1) / max(epochs - 1, 1))

    sum_main = sum_jepa = sum_vic = sum_sign = 0.0
    n_steps = 0

    def _compute_group_losses(zu, zv, aux_so, aux_si, es_sub, tgt, ell, obs, ul_t, vl_t,
                              Z_t_obs=None):
        sc, sc_aux = model.score_relations(zu, zv, align_specificity=align_specificity, return_aux=True)
        if loss_mode == 'legacy_sym_kl_raw':
            main_l = symmetric_specific_connection_loss(sc, es_sub.to(device), row_weight=0.10)
        else:
            main_l = _knife3_relation_loss(sc, sc_aux['log_p_row'], es_sub.to(device), row_weight=0.25)
        if main_l is None:
            return None

        # Auxiliary standalone sign polarity supervision (diagnostic branch ONLY; does NOT leak into Z_coords!)
        sign_l = main_l.new_zeros(())
        if (ell, obs) in store.SC_dense and sign_weight > 0:
            sc_true = store.SC_dense[(ell, obs)].index_select(0, ul_t).index_select(1, vl_t).float()
            vr_t = tgt['valid_rows'].to(device)
            vc_t = tgt['valid_cols'].to(device)
            sc_pos = sc_true[vr_t][:, vc_t]
            Tp_d = tgt['T_pos'].to(device).float()
            smask = _sign_mask_from_target(Tp_d, sc_pos, lift_thr=1.5, sc_thr=0.35)
            if bool(smask.any()):
                y_s = (sc_pos[smask] > 0).float()
                sign_l = F.binary_cross_entropy_with_logits(
                    model.score_sign_diag(aux_so, aux_si)[vr_t][:, vc_t][smask], y_s
                )
                if sc_aux['sign_logit_geom'] is not None:
                    sign_l = sign_l + F.binary_cross_entropy_with_logits(
                        sc_aux['sign_logit_geom'][vr_t][:, vc_t][smask], y_s
                    )

        # Optional EMA latent InfoNCE in directed write -> read subspace
        jepa_l = main_l.new_zeros(())
        if jepa_weight > 0 and Z_t_obs is not None:
            vr_idx = torch.nonzero(tgt['valid_rows'], as_tuple=True)[0].tolist()
            vc_idx = torch.nonzero(tgt['valid_cols'], as_tuple=True)[0].tolist()
            if len(vr_idx) >= 2 and len(vc_idx) >= 2:
                with torch.no_grad():
                    pi_in_t = project_role_subspace(
                        Z_t_obs.index_select(0, vl_t[vc_idx]), 'read',
                        curvature=curvature, max_norm=max_norm,
                    )
                    zm = _top_k_jepa_target_v7(tgt, pi_in_t, curvature=curvature, max_norm=max_norm, top_k=4)
                pi_out_o = project_role_subspace(zu[vr_idx], 'write', curvature=curvature, max_norm=max_norm)
                d2 = lorentz_pairwise_distance(pi_out_o, zm, curvature=curvature).square()
                lbl = torch.arange(d2.shape[0], device=device)
                jepa_l = 0.5 * (F.cross_entropy(-d2 / 0.80, lbl) + F.cross_entropy(-d2.T / 0.80, lbl))

        vic_l = main_l.new_zeros(())
        if vicreg_weight > 0 and not model.shell_locked:
            zv_sub = zv[:64] if zv.shape[0] > 64 else zv
            vic_l = 0.5 * (
                tangent_vicreg_loss(zu, curvature=curvature, std_target=0.25, group_size=1,
                                    cov_scale=0.08, center_scale=0.05)['loss']
                + tangent_vicreg_loss(zv_sub, curvature=curvature, std_target=0.25, group_size=1,
                                      cov_scale=0.08, center_scale=0.05)['loss']
            )
        rad_l = main_l.new_zeros(())
        if radial_hinge_weight > 0 and not model.shell_locked:
            rad_l = _soft_radial_hinge([zu, zv[:64] if zv.shape[0] > 64 else zv],
                                       curvature=curvature, max_r=4.0)
        total = (main_l
                 + float(jepa_weight) * jepa_l
                 + float(vicreg_weight) * vic_l
                 + float(radial_hinge_weight) * rad_l
                 + float(sign_weight) * sign_l)
        return total, float(main_l.detach()), float(jepa_l.detach()), float(vic_l.detach()), float(sign_l.detach())

    # Freeze RW Procrustes anchors per epoch for fast, cache-friendly aligned SVD!
    anchor_rw_ep = model.get_rw_anchors(store)
    anchor_rw_t_ep = target_model.get_rw_anchors(store)

    # Phase A: Fast 11-layer simultaneous masked graph steps
    if sim_steps > 0 and src_layers:
        ops_t_all = wf_t_all = None
        if jepa_weight > 0:
            with torch.no_grad():
                ops_t_all, wf_t_all = store.build_window_ops(
                    store.active_layers, anchor_rw=anchor_rw_t_ep, q_half=target_model.q_half,
                    training=True, include_svd=True,
                )
        for st in range(sim_steps):
            opt.zero_grad(set_to_none=True)
            base = model.encode_rw_base(store, store.active_layers)
            Z_t_all = None
            if jepa_weight > 0 and ops_t_all is not None:
                with torch.no_grad():
                    bt = target_model.encode_rw_base(store, store.active_layers)
                    Z_t_all, _ = target_model.encode_window(
                        store, store.active_layers, ops=ops_t_all, win_feats=wf_t_all,
                        base=bt, training_peers=True,
                    )
            parity = st % 2
            drop_graph = (not model.use_graph_attn) or (float(rng_np.random()) < 0.15)
            u_picks, v_picks = {}, {}
            pair_masks = {}
            for a in src_layers:
                b = a + 1
                up, vp = store.train_pool_np[a], store.train_pool_np[b]
                if not drop_graph and (a % 2) == parity:
                    nu = 128 if (st % 3 == 0) else max(128, int(len(up) * 0.30))
                    nv = 384 if (st % 3 == 0) else max(384, int(len(vp) * 0.50))
                    ui_all = rng_np.choice(up, size=min(nu, len(up)), replace=False)
                    vi_all = rng_np.choice(vp, size=min(nv, len(vp)), replace=False)
                    um_t = torch.zeros(len(store.nodes[a]), dtype=torch.bool, device=device)
                    vm_t = torch.zeros(len(store.nodes[b]), dtype=torch.bool, device=device)
                    um_t[torch.from_numpy(ui_all).to(device)] = True
                    vm_t[torch.from_numpy(vi_all).to(device)] = True
                    pair_masks[(a, b)] = (um_t, vm_t)
                    u_picks[a] = torch.from_numpy(ui_all[:min(128, len(ui_all))]).to(device)
                    v_picks[a] = torch.from_numpy(vi_all[:min(384, len(vi_all))]).to(device)
                elif drop_graph:
                    u_picks[a] = torch.from_numpy(rng_np.choice(up, size=min(128, len(up)), replace=False)).to(device)
                    v_picks[a] = torch.from_numpy(rng_np.choice(vp, size=min(384, len(vp)), replace=False)).to(device)

            if drop_graph:
                ops_s, wf_s = {}, None
            else:
                ops_s, wf_s = store.build_window_ops(
                    store.active_layers, pair_masks=pair_masks,
                    anchor_rw=anchor_rw_ep, q_half=model.q_half,
                    training=True, include_svd=True,
                )
            Z_s, aux_s = model.encode_window(
                store, store.active_layers, ops=ops_s, win_feats=wf_s,
                base=base, training_peers=True,
            )
            loss_list = []
            sm_l = sj_l = sv_l = ss_l = 0.0
            for a, ui in u_picks.items():
                b = a + 1
                vi = v_picks[a]
                es_sub = store.W_tw[(a, b)].index_select(0, ui).index_select(1, vi).float().cpu()[None]
                tgt = specific_connection_target(es_sub)
                if not tgt['usable']:
                    continue
                res = _compute_group_losses(
                    Z_s[a].index_select(0, ui), Z_s[b].index_select(0, vi),
                    aux_s['sign_out'][a].index_select(0, ui), aux_s['sign_in'][b].index_select(0, vi),
                    es_sub, tgt, a, b, ui, vi,
                    Z_t_obs=(Z_t_all[b] if Z_t_all is not None else None),
                )
                if res is not None:
                    loss_list.append(res[0])
                    sm_l += res[1]; sj_l += res[2]; sv_l += res[3]; ss_l += res[4]
            if not loss_list:
                continue
            loss_step = torch.stack(loss_list).mean()
            if not bool(torch.isfinite(loss_step)):
                raise RuntimeError(f'Nonfinite v7 Phase-A loss at epoch {epoch} step {st}')
            loss_step.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
            opt.step()
            _ema_update(target_model, model, m_ema)
            denom = float(len(loss_list))
            sum_main += sm_l / denom; sum_jepa += sj_l / denom
            sum_vic += sv_l / denom; sum_sign += ss_l / denom
            n_steps += 1

    # Phase B: Window-masked pass over all real M=4 groups + dict groups (fresh encode_rw_base per group!)
    tasks = [('real', item) for item in train_real]
    if dict_window_groups > 0 and src_layers:
        off = int(rng_np.integers(len(src_layers)))
        for i_d in range(dict_window_groups):
            tasks.append(('dict', int(src_layers[(off + i_d) % len(src_layers)])))
    rng_py.shuffle(tasks)

    ops_t_all = wf_t_all = None
    if jepa_weight > 0:
        with torch.no_grad():
            ops_t_all, wf_t_all = store.build_window_ops(
                store.active_layers, anchor_rw=anchor_rw_t_ep, q_half=target_model.q_half,
                training=True, include_svd=True,
            )

    for s0 in range(0, len(tasks), batch_groups):
        grp_batch = tasks[s0:s0 + batch_groups]
        opt.zero_grad(set_to_none=True)
        Z_t_all = None
        if jepa_weight > 0 and ops_t_all is not None:
            with torch.no_grad():
                bt = target_model.encode_rw_base(store, store.active_layers)
                Z_t_all, _ = target_model.encode_window(
                    store, store.active_layers, ops=ops_t_all, win_feats=wf_t_all,
                    base=bt, training_peers=True,
                )
        b_len = max(len(grp_batch), 1)
        did_bw = False
        sm_l = sj_l = sv_l = ss_l = 0.0
        n_ok = 0
        for kind, payload in grp_batch:
            if kind == 'real':
                rec, (ell, uk, ul, vk, vl) = payload
                es_sub = rec['edge_strength'].float()[:, uk, :][:, :, vk]
            else:
                ell = int(payload)
                up, vp = store.train_pool_np[ell], store.train_pool_np[ell + 1]
                ul = rng_np.choice(up, size=min(16, len(up)), replace=False).tolist()
                vl = rng_np.choice(vp, size=min(256, len(vp)), replace=False).tolist()
                ul_t0 = torch.tensor(ul, dtype=torch.long, device=device)
                vl_t0 = torch.tensor(vl, dtype=torch.long, device=device)
                es_sub = store.W_tw[(ell, ell + 1)].index_select(0, ul_t0).index_select(1, vl_t0).float().cpu()[None]
            tgt = specific_connection_target(es_sub)
            if not tgt['usable']:
                continue
            obs = ell + 1
            wl = _window_layers(store, ell) if model.use_graph_attn else [ell, obs]
            base = model.encode_rw_base(store, wl)
            if not model.use_graph_attn:
                ops, wf = {}, None
            else:
                rm = float(rng_np.random())
                if rm < 0.45:
                    um, vm = store.make_bipartite_mask(ell, ul, vl, rng_np, extra_u_frac=0.0, extra_v_frac=0.0, training=True)
                elif rm < 0.90:
                    um, vm = store.make_bipartite_mask(
                        ell, ul, vl, rng_np,
                        extra_u_frac=float(rng_np.uniform(0.20, 0.35)),
                        extra_v_frac=float(rng_np.uniform(0.35, 0.55)),
                        training=True,
                    )
                else:
                    um, vm = store.make_bipartite_mask(ell, ul, vl, rng_np, extra_u_frac=0.45, extra_v_frac=0.70, training=True)
                ops, wf = store.build_window_ops(
                    wl, mask_pair=(ell, obs), um_np=um, vm_np=vm,
                    anchor_rw=anchor_rw_ep, q_half=model.q_half,
                    training=True, include_svd=True,
                )
            Z_w, aux_w = model.encode_window(store, wl, ops=ops, win_feats=wf, base=base, training_peers=True)
            ul_t = torch.tensor(ul, dtype=torch.long, device=device)
            vl_t = torch.tensor(vl, dtype=torch.long, device=device)
            res = _compute_group_losses(
                Z_w[ell].index_select(0, ul_t), Z_w[obs].index_select(0, vl_t),
                aux_w['sign_out'][ell].index_select(0, ul_t), aux_w['sign_in'][obs].index_select(0, vl_t),
                es_sub, tgt, ell, obs, ul_t, vl_t,
                Z_t_obs=(Z_t_all[obs] if Z_t_all is not None else None),
            )
            if res is None:
                continue
            loss_i = res[0] / float(b_len)
            if not bool(torch.isfinite(loss_i)):
                raise RuntimeError(f'Nonfinite v7 Phase-B loss at epoch {epoch}')
            loss_i.backward()
            did_bw = True
            sm_l += res[1]; sj_l += res[2]; sv_l += res[3]; ss_l += res[4]
            n_ok += 1
        if did_bw:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
            opt.step()
            _ema_update(target_model, model, m_ema)
            sum_main += sm_l / max(n_ok, 1)
            sum_jepa += sj_l / max(n_ok, 1)
            sum_vic += sv_l / max(n_ok, 1)
            sum_sign += ss_l / max(n_ok, 1)
            n_steps += 1

    denom = max(n_steps, 1)
    return {
        'ema_m': round(m_ema, 5),
        'train_main_loss': sum_main / denom,
        'train_jepa_loss': sum_jepa / denom,
        'train_vicreg': sum_vic / denom,
        'train_sign_bce': sum_sign / denom,
    }


def _save_v7_curves(history, baselines, out_path, title_suffix='v7'):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        ep = [h['epoch'] for h in history]
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
        fig.suptitle(f'Stage 2B RW-Driven Directed Hyperbolic Graph-JEPA ({title_suffix})', fontsize=13)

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
        ax.plot(ep, [h['val_50']['source_top1_acc'] for h in history], marker='o', ms=3, label='v7 50% mask')
        ax.plot(ep, [h['val_uv']['source_top1_acc'] for h in history], marker='s', ms=3, label='v7 UV-only')
        ax.plot(ep, [h['val_uv']['heldout_source_top1_acc'] or float('nan') for h in history], marker='^', ms=3, ls=':', label='v7 UV heldout')
        if 'val_unm' in history[0]:
            ax.plot(ep, [h['val_unm']['source_top1_acc'] for h in history], marker='d', ms=3, ls='-.', label='v7 Unmasked')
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
        ax.plot(ep, [h['val_50']['R_stable'] for h in history], marker='o', ms=3, label='v7 50% mask')
        ax.plot(ep, [h['val_uv']['R_stable'] for h in history], marker='s', ms=3, label='v7 UV-only')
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
        ax.plot(ep, [h['val_uv']['z_u_stats'].get('tangent_eff_rank', 0.0) for h in history], marker='o', ms=3, label='z_u eff rank')
        ax.plot(ep, [h['val_uv']['pi_out_stats'].get('tangent_eff_rank', 0.0) for h in history], marker='s', ms=3, label='pi_out eff rank')
        ax2 = ax.twinx()
        ax2.plot(ep, [h['val_uv']['pi_out_stats'].get('radius_mean', 0.0) for h in history], marker='^', ms=3, ls='--', color='tab:red', label='pi_out r_mean')
        ax2.plot(ep, [h['val_uv']['pi_in_stats'].get('radius_mean', 0.0) for h in history], marker='v', ms=3, ls=':', color='tab:purple', label='pi_in r_mean')
        ax.set_title('Tangent Effective Rank & Hyperbolic Radius')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[v7 plot] warning: {exc}', flush=True)


def run_v7_oracles(cfg, *, graph_ckpt, gap1_cache_path,
                   oracle_steps=400, blind_steps=800, rw_steps=700, run_tag='v7_0_oracles'):
    """v7.0 Official Diagnostic Suite: Dual-Regime Capacity Oracles (labeled!) + Leak-Free RW/Graph."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_tag):
        raise ValueError('Safe run_tag required')
    import json
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage2.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location=device)
    dictionary.requires_grad_(False).eval()

    gap1_ds = torch.load(gap1_cache_path, map_location='cpu', weights_only=False)
    graph_payload = torch.load(graph_ckpt, map_location='cpu', weights_only=False)
    lorentz_dim = int(cfg.stage2.lorentz_dim)
    store = V7GraphOperatorStore(graph_payload, dictionary, gap1_ds['reference'], device=device, lorentz_dim=lorentz_dim)
    val_recs = gap1_ds['val']
    val_mapped = [(r, _map_record_locals(r, store, allowed_only=False)) for r in val_recs]
    val_mapped = [(r, m) for r, m in val_mapped if m is not None]
    train_real = [(r, _map_record_locals(r, store, allowed_only=True)) for r in gap1_ds['train']]
    train_real = [(r, m) for r, m in train_real if m is not None]
    src_layers = [e for e in store.active_layers if (e, e + 1) in store.W_tw]
    all_eval_subgraphs = train_real + val_mapped

    baselines = _compute_baselines(store.base, dictionary, gap1_ds['train'], val_recs)
    baselines['rw_768d_sign_diag'] = _native_rw_sign_baseline(store, val_recs)
    print('[v7.0 baselines ready]', json.dumps({
        k: (round(v['M4']['source_top1_acc'], 4) if isinstance(v, dict) and 'M4' in v else v)
        for k, v in baselines.items()
    }, ensure_ascii=False), flush=True)

    curvature = float(cfg.stage2.curvature)
    max_norm = float(cfg.stage2.max_tangent_norm)

    def _eval_coord_table(coords, log_tau, raw_beta, mode):
        with torch.no_grad():
            rows_m4, rows_m8 = [], []
            s_hits = s_tot = 0
            s_lg, s_lb = [], []
            tau = log_tau.exp().clamp(0.10, 6.0)
            beta = F.softplus(raw_beta).clamp(0.10, 6.0)
            for rec, (ell, uk, ul, vk, vl) in val_mapped:
                obs = ell + 1
                ult = torch.tensor(ul, dtype=torch.long, device=device)
                vlt = torch.tensor(vl, dtype=torch.long, device=device)
                zu = smooth_exp(coords[str(ell)][ult], curvature=curvature, max_norm=max_norm)
                zv = smooth_exp(coords[str(obs)][vlt], curvature=curvature, max_norm=max_norm)
                if mode == 'undirected_64d':
                    s_raw = -lorentz_pairwise_distance(zu, zv, curvature=curvature).square() / tau
                    s_diff = None
                else:
                    uo = project_role_subspace(zu, 'write', curvature=curvature, max_norm=max_norm)
                    vi_p = project_role_subspace(zv, 'read', curvature=curvature, max_norm=max_norm)
                    sp = -lorentz_pairwise_distance(uo, vi_p, curvature=curvature).square() / tau
                    if mode == 'directed_antipodal_signed_32d':
                        sn = -lorentz_pairwise_distance(uo, lorentz_antipode(vi_p), curvature=curvature).square() / tau
                        s_raw = torch.logaddexp(sp, sn)
                        s_diff = sp - sn
                    else:
                        s_raw = sp
                        s_diff = None
                lp = s_raw.log_softmax(dim=1)
                sc = beta * (lp - torch.logsumexp(lp, dim=0, keepdim=True))
                ho_u = rec['source_heldout'][uk] if 'source_heldout' in rec else None
                es4 = rec['edge_strength'][:, uk, :][:, :, vk]
                es8 = _combined_val_edges(rec)[:, uk, :][:, :, vk]
                r4 = _score_matrix_metrics(sc, es4, ho_u)
                r8 = _score_matrix_metrics(sc, es8, ho_u)
                if r4: rows_m4.append(r4)
                if r8: rows_m8.append(r8)
                if s_diff is not None and (ell, obs) in store.SC_dense:
                    tgt4 = specific_connection_target(es4.float())
                    if tgt4['usable']:
                        vr_t = tgt4['valid_rows'].to(device)
                        vc_t = tgt4['valid_cols'].to(device)
                        sc_v = store.SC_dense[(ell, obs)].index_select(0, ult).index_select(1, vlt).float()[vr_t][:, vc_t]
                        Tp_v = tgt4['T_pos'].to(device).float()
                        mk = _sign_mask_from_target(Tp_v, sc_v, lift_thr=1.5, sc_thr=0.35)
                        if bool(mk.any()):
                            lg = s_diff[vr_t][:, vc_t][mk]
                            lb = (sc_v[mk] > 0)
                            s_hits += int(((lg > 0) == lb).sum().item())
                            s_tot += int(lb.numel())
                            s_lg.append(lg.cpu()); s_lb.append(lb.cpu())
            r_ref_k = str(src_layers[len(src_layers) // 2]) if src_layers else str(store.active_layers[0])
            r_mean = float(coords[r_ref_k].norm(dim=-1).mean())
            return {
                'tau': float(tau), 'beta_out': float(beta), 'radius_mean': r_mean,
                'M4': _aggregate_metrics(rows_m4), 'M8': _aggregate_metrics(rows_m8),
                'sign_diagnostics': {
                    'n_edges': s_tot,
                    'acc': (s_hits / s_tot) if s_tot > 0 else None,
                    'auroc': _binary_auroc(torch.cat(s_lg), torch.cat(s_lb)) if s_lg else None,
                },
            }

    def _fit_regime_a_subgraph_oracle(mode):
        """Regime A: Fit directly on the evaluated (ul, vl) subgraphs of W_tw (strictly capacity oracle!)."""
        torch.manual_seed(cfg.stage2.seed)
        coords = nn.ParameterDict({
            str(m): nn.Parameter(torch.randn(len(store.nodes[m]), lorentz_dim, device=device) * 0.25)
            for m in store.active_layers
        })
        log_tau = nn.Parameter(torch.tensor(math.log(0.8), device=device))
        raw_beta = nn.Parameter(torch.tensor(_inv_softplus(1.0), device=device))
        opt = torch.optim.Adam(list(coords.parameters()) + [log_tau, raw_beta], lr=4e-2)
        sub_t = [
            (ell,
             torch.tensor(ul, dtype=torch.long, device=device),
             torch.tensor(vl, dtype=torch.long, device=device))
            for _, (ell, _uk, ul, _vk, vl) in all_eval_subgraphs
        ]
        rng = np.random.default_rng(123)
        for _ in range(int(oracle_steps)):
            opt.zero_grad(set_to_none=True)
            picks = rng.choice(len(sub_t), size=min(24, len(sub_t)), replace=False)
            losses = []
            for idx in picks:
                ell, ui, vi = sub_t[int(idx)]
                obs = ell + 1
                wt_sub = store.W_tw[(ell, obs)].index_select(0, ui).index_select(1, vi).float()
                Pr = wt_sub / wt_sub.sum(1, keepdim=True).clamp_min(1e-12)
                pb = Pr.mean(0)
                Tp = Pr / (wt_sub.shape[0] * pb.clamp_min(1e-12))
                tau = log_tau.exp().clamp(0.10, 6.0)
                beta = F.softplus(raw_beta).clamp(0.10, 6.0)
                zu = smooth_exp(coords[str(ell)][ui], curvature=curvature, max_norm=max_norm)
                zv = smooth_exp(coords[str(obs)][vi], curvature=curvature, max_norm=max_norm)
                if mode == 'undirected_64d':
                    s_raw = -lorentz_pairwise_distance(zu, zv, curvature=curvature).square() / tau
                    s_diff = None
                else:
                    uo = project_role_subspace(zu, 'write', curvature=curvature, max_norm=max_norm)
                    vi_p = project_role_subspace(zv, 'read', curvature=curvature, max_norm=max_norm)
                    sp = -lorentz_pairwise_distance(uo, vi_p, curvature=curvature).square() / tau
                    if mode == 'directed_antipodal_signed_32d':
                        sn = -lorentz_pairwise_distance(uo, lorentz_antipode(vi_p), curvature=curvature).square() / tau
                        s_raw = torch.logaddexp(sp, sn)
                        s_diff = sp - sn
                    else:
                        s_raw = sp
                        s_diff = None
                lp = s_raw.log_softmax(dim=1)
                sc = beta * (lp - torch.logsumexp(lp, dim=0, keepdim=True))
                kl_c = (pb * (torch.xlogy(Tp, Tp.clamp_min(1e-12)) - Tp * sc.log_softmax(0)).sum(0)).sum()
                Qr = Tp / Tp.sum(1, keepdim=True).clamp_min(1e-12)
                kl_r = (torch.xlogy(Qr, Qr.clamp_min(1e-12)) - Qr * lp).sum(1).mean()
                l_tot = kl_c + 0.25 * kl_r
                if s_diff is not None and (ell, obs) in store.SC_dense:
                    sc_t = store.SC_dense[(ell, obs)].index_select(0, ui).index_select(1, vi).float()
                    mk = _sign_mask_from_target(Tp, sc_t, lift_thr=1.5, sc_thr=0.35)
                    if bool(mk.any()):
                        l_tot = l_tot + 0.25 * F.binary_cross_entropy_with_logits(s_diff[mk], (sc_t[mk] > 0).float())
                losses.append(l_tot)
            torch.stack(losses).mean().backward()
            opt.step()
        out = _eval_coord_table(coords, log_tau, raw_beta, mode)
        out.update({
            'is_capacity_oracle': True,
            'fits_evaluated_subgraphs': True,
            'is_generalization_score': False,
            'uses_full_teacher_graph': True,
            'oracle_steps': int(oracle_steps),
        })
        return out

    def _fit_regime_b_blind_all_pairs(mode='directed_32d'):
        """Regime B: Blind all-pairs 196.6M-edge table packing (ZERO knowledge of val groups)."""
        torch.manual_seed(cfg.stage2.seed)
        coords = nn.ParameterDict({
            str(m): nn.Parameter(torch.randn(len(store.nodes[m]), lorentz_dim, device=device) * 0.25)
            for m in store.active_layers
        })
        log_tau = nn.Parameter(torch.tensor(math.log(0.9), device=device))
        raw_beta = nn.Parameter(torch.tensor(_inv_softplus(1.0), device=device))
        opt = torch.optim.Adam(list(coords.parameters()) + [log_tau, raw_beta], lr=4e-2)
        rng = np.random.default_rng(456)
        for _ in range(int(blind_steps)):
            opt.zero_grad(set_to_none=True)
            losses = []
            for ell in src_layers:
                obs = ell + 1
                ui = torch.from_numpy(rng.choice(len(store.nodes[ell]), size=min(256, len(store.nodes[ell])), replace=False)).to(device)
                vi = torch.from_numpy(rng.choice(len(store.nodes[obs]), size=min(512, len(store.nodes[obs])), replace=False)).to(device)
                wt_sub = store.W_tw[(ell, obs)].index_select(0, ui).index_select(1, vi).float()
                Pr = wt_sub / wt_sub.sum(1, keepdim=True).clamp_min(1e-12)
                pb = Pr.mean(0)
                Tp = Pr / (wt_sub.shape[0] * pb.clamp_min(1e-12))
                tau = log_tau.exp().clamp(0.10, 6.0)
                beta = F.softplus(raw_beta).clamp(0.10, 6.0)
                zu = smooth_exp(coords[str(ell)][ui], curvature=curvature, max_norm=max_norm)
                zv = smooth_exp(coords[str(obs)][vi], curvature=curvature, max_norm=max_norm)
                uo = project_role_subspace(zu, 'write', curvature=curvature, max_norm=max_norm)
                vi_p = project_role_subspace(zv, 'read', curvature=curvature, max_norm=max_norm)
                s_raw = -lorentz_pairwise_distance(uo, vi_p, curvature=curvature).square() / tau
                lp = s_raw.log_softmax(dim=1)
                sc = beta * (lp - torch.logsumexp(lp, dim=0, keepdim=True))
                kl_c = (pb * (torch.xlogy(Tp, Tp.clamp_min(1e-12)) - Tp * sc.log_softmax(0)).sum(0)).sum()
                Qr = Tp / Tp.sum(1, keepdim=True).clamp_min(1e-12)
                kl_r = (torch.xlogy(Qr, Qr.clamp_min(1e-12)) - Qr * lp).sum(1).mean()
                losses.append(kl_c + 0.25 * kl_r)
            torch.stack(losses).mean().backward()
            opt.step()
        out = _eval_coord_table(coords, log_tau, raw_beta, mode)
        out.update({
            'is_capacity_oracle': True,
            'fits_evaluated_subgraphs': False,
            'is_generalization_score': False,
            'uses_full_teacher_graph': True,
            'blind_steps': int(blind_steps),
        })
        return out

    o1 = _fit_regime_a_subgraph_oracle('undirected_64d')
    print('[v7.0 Regime A Oracle 1 undirected_64d]', json.dumps({
        'M4_T1': round(o1['M4']['source_top1_acc'], 4), 'M4_R': round(o1['M4']['R_stable'], 4),
        'M4_R16': round(o1['M4']['recall_at_16'], 4), 'r': round(o1['radius_mean'], 2),
    }), flush=True)
    o2a = _fit_regime_a_subgraph_oracle('directed_32d')
    print('[v7.0 Regime A Oracle 2A directed_32d]', json.dumps({
        'M4_T1': round(o2a['M4']['source_top1_acc'], 4), 'M4_R': round(o2a['M4']['R_stable'], 4),
        'M4_R16': round(o2a['M4']['recall_at_16'], 4), 'r': round(o2a['radius_mean'], 2),
    }), flush=True)
    o2b = _fit_regime_a_subgraph_oracle('directed_antipodal_signed_32d')
    print('[v7.0 Regime A Oracle 2B directed_antipodal_signed_32d]', json.dumps({
        'M4_T1': round(o2b['M4']['source_top1_acc'], 4), 'M4_R': round(o2b['M4']['R_stable'], 4),
        'M4_R16': round(o2b['M4']['recall_at_16'], 4), 'sign_acc': o2b['sign_diagnostics']['acc'],
    }), flush=True)

    ob = _fit_regime_b_blind_all_pairs('directed_32d')
    print('[v7.0 Regime B Blind 196.6M all-pairs directed_32d]', json.dumps({
        'M4_T1': round(ob['M4']['source_top1_acc'], 4), 'M4_R': round(ob['M4']['R_stable'], 4),
        'M4_R16': round(ob['M4']['recall_at_16'], 4), 'r': round(ob['radius_mean'], 2),
    }), flush=True)

    # Oracle 3: Leak-free PCA-32 linear baseline + trained RW-only Lorentz-64D (zero graph edges!)
    with torch.no_grad():
        all_rw = []
        for ell in store.active_layers:
            tp = torch.from_numpy(store.train_pool_np[ell]).to(device)
            all_rw.append(store.r_unit[ell].index_select(0, tp))
            all_rw.append(store.w_cent[ell].index_select(0, tp))
        _, _, V_pca = torch.pca_lowrank(torch.cat(all_rw, dim=0), q=min(32, store.d_model), center=False, niter=4)
        pca_rows = []
        for rec, (ell, uk, ul, vk, vl) in val_mapped:
            ult = torch.tensor(ul, device=device); vlt = torch.tensor(vl, device=device)
            uo = smooth_exp(F.normalize(store.w_cent[ell][ult] @ V_pca, dim=-1) * 1.4, curvature=curvature, max_norm=max_norm)
            vi = smooth_exp(F.normalize(store.r_unit[ell + 1][vlt] @ V_pca, dim=-1) * 1.4, curvature=curvature, max_norm=max_norm)
            sp = -lorentz_pairwise_distance(uo, vi, curvature=curvature).square() / 0.8
            sn = -lorentz_pairwise_distance(uo, lorentz_antipode(vi), curvature=curvature).square() / 0.8
            sc = torch.logaddexp(sp, sn).log_softmax(dim=1)
            m4 = _score_matrix_metrics(sc, rec['edge_strength'][:, uk, :][:, :, vk], rec['source_heldout'][uk])
            if m4: pca_rows.append(m4)
        o3_pca = _aggregate_metrics(pca_rows)

    torch.manual_seed(cfg.stage2.seed)
    m_rw = V7DirectedGraphJEPA(
        d_model=store.d_model, intrinsic_feat_dim=store.intrinsic_feat_dim, q_spec=store.q_spec,
        hidden_dim=256, lorentz_dim=lorentz_dim, curvature=curvature, max_norm=max_norm,
        use_graph_attn=False, shell_locked=False, antipodal_signed=False,
    ).to(device)
    _warmstart_rw_backbone(m_rw, store, src_layers, steps=int(rw_steps), seed=cfg.stage2.seed, lr=1.5e-3)
    o3_m4 = _eval_v7_regime(m_rw, m_rw, store, val_recs, unmasked=True, align_specificity=True)
    o3_m8 = _eval_v7_regime(m_rw, m_rw, store, val_recs, use_m8=True, unmasked=True, align_specificity=True)
    print('[v7.0 Oracle 3 rw_only_lorentz64]', json.dumps({
        'pca32_T1': round(o3_pca['source_top1_acc'], 4),
        'asym_mlp_M4_T1': round(o3_m4['source_top1_acc'], 4), 'M4_R': round(o3_m4['R_stable'], 4),
        'M4_R16': round(o3_m4['recall_at_16'], 4), 'hoT1': o3_m4['heldout_source_top1_acc'],
    }), flush=True)

    # Oracle 4: Leak-free warm-started RW + Visible Graph Attention (4 quick epochs)
    torch.manual_seed(cfg.stage2.seed)
    m_g = V7DirectedGraphJEPA(
        d_model=store.d_model, intrinsic_feat_dim=store.intrinsic_feat_dim, q_spec=store.q_spec,
        hidden_dim=256, lorentz_dim=lorentz_dim, curvature=curvature, max_norm=max_norm,
        use_graph_attn=True, shell_locked=False, antipodal_signed=False,
    ).to(device)
    _warmstart_rw_backbone(m_g, store, src_layers, steps=(500 if store.d_model >= 128 else 8), seed=cfg.stage2.seed)
    t_g = deepcopy(m_g).requires_grad_(False).eval()
    rw_p = m_g.rw_backbone_parameters()
    rw_ids = {id(p) for p in rw_p}
    gnn_p = [p for p in m_g.parameters() if id(p) not in rw_ids]
    opt_g = torch.optim.AdamW([
        {'params': rw_p, 'lr': 3.5e-4 * 0.06, 'weight_decay': 1e-2},
        {'params': gnn_p, 'lr': 3.5e-4, 'weight_decay': 1e-2},
    ])
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=4, eta_min=3.5e-5)
    rng_py = random.Random(cfg.stage2.seed)
    rng_np = np.random.default_rng(cfg.stage2.seed + 19)
    for ep in range(1, 5):
        _train_one_epoch_v7(
            m_g, t_g, opt_g, store, train_real, src_layers,
            epoch=ep, epochs=4, rng_py=rng_py, rng_np=rng_np,
            loss_mode='knife3_rel_dist', align_specificity=True, jepa_weight=0.0,
            vicreg_weight=0.005, radial_hinge_weight=0.005,
            sim_steps=18, dict_window_groups=66,
        )
        sched_g.step()
    o4_50 = _eval_v7_regime(m_g, t_g, store, val_recs, extra_u_frac=0.30, extra_v_frac=0.50, align_specificity=True)
    o4_uv = _eval_v7_regime(m_g, t_g, store, val_recs, extra_u_frac=0.0, extra_v_frac=0.0, align_specificity=True)
    o4_unm = _eval_v7_regime(m_g, t_g, store, val_recs, unmasked=True, align_specificity=True)
    print('[v7.0 Oracle 4 rw_plus_visible_graph_attn (4ep)]', json.dumps({
        'mask50_T1': round(o4_50['source_top1_acc'], 4),
        'uv_T1': round(o4_uv['source_top1_acc'], 4), 'uv_R16': round(o4_uv['recall_at_16'], 4),
        'unm_T1': round(o4_unm['source_top1_acc'], 4), 'unm_R16': round(o4_unm['recall_at_16'], 4),
        'hoT1': o4_uv['heldout_source_top1_acc'],
    }), flush=True)

    max_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == 'cuda' else 0.0
    report = {
        'stage': 'v7_0_oracles',
        'graph_ckpt': str(graph_ckpt),
        'gap1_cache': str(gap1_cache_path),
        'max_vram_mb': round(max_vram_mb, 1),
        'baselines': baselines,
        'regime_A_evaluated_subgraph_scoring_capacity': {
            'oracle_1_undirected_64d_full_teacher': o1,
            'oracle_2a_directed_32d_full_teacher': o2a,
            'oracle_2b_directed_antipodal_signed_32d_full_teacher': o2b,
        },
        'regime_B_blind_all_pairs_197M_table_packing': ob,
        'oracle_3_rw_only_lorentz64': {
            'is_capacity_oracle': False,
            'uses_graph_edges': False,
            'pca32_shared_linear_M4': o3_pca,
            'asym_dual_rw_mlp_M4': o3_m4,
            'asym_dual_rw_mlp_M8': o3_m8,
        },
        'oracle_4_rw_plus_visible_graph_quick': {
            'is_capacity_oracle': False,
            'uses_graph_edges': True,
            'epochs': 4,
            'mask50_M4': o4_50,
            'uv_only_M4': o4_uv,
            'unmasked_M4': o4_unm,
        },
        'ec_status': 'not_run',
    }
    report_path = cfg.reports_path / f'stage2_graphjepa_{run_tag}.json'
    atomic_write_json(report_path, report)
    return {'report': str(report_path), 'max_vram_mb': round(max_vram_mb, 1), 'ec_status': 'not_run'}


def run_v7_ablation_and_final(
    cfg, *, graph_ckpt, gap1_cache_path,
    stage='all', ablation_epochs=4, final_epochs=18,
    hidden_dim=256, lr=3.5e-4, sim_steps=18, dict_window_groups=66,
    batch_groups=4, run_tag='masked_subgraph_v7',
    force_use_graph_attn=True, force_shell_locked=False,
    force_loss_mode='knife3_rel_dist', force_jepa_weight=0.0,
    force_align_specificity=True,
):
    """Run controlled v7.1->v7.4 ablations and/or full v7-final training & single-coord export."""
    if stage not in ('ablations', 'final', 'all'):
        raise ValueError(f"stage must be 'ablations', 'final', or 'all', got {stage!r}")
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
    curvature = float(cfg.stage2.curvature)
    lorentz_dim = int(cfg.stage2.lorentz_dim)
    max_norm = float(cfg.stage2.max_tangent_norm)
    store = V7GraphOperatorStore(graph_payload, dictionary, gap1_ds['reference'], device=device, lorentz_dim=lorentz_dim)

    baselines = _compute_baselines(store.base, dictionary, gap1_ds['train'], gap1_ds['val'])
    baselines['rw_768d_sign_diag'] = _native_rw_sign_baseline(store, gap1_ds['val'])
    train_real = [(r, _map_record_locals(r, store, allowed_only=True)) for r in gap1_ds['train']]
    train_real = [(r, m) for r, m in train_real if m is not None]
    val_recs = gap1_ds['val']
    src_layers = [e for e in store.active_layers if (e, e + 1) in store.W_tw and len(store.train_pool_np[e]) >= 4 and len(store.train_pool_np[e + 1]) >= 8]

    def _run_config(name, *, n_epochs, use_graph_attn, shell_locked, loss_mode, jepa_weight, align_specificity, is_final=False):
        torch.manual_seed(cfg.stage2.seed)
        model = V7DirectedGraphJEPA(
            d_model=store.d_model, intrinsic_feat_dim=store.intrinsic_feat_dim, q_spec=store.q_spec,
            hidden_dim=hidden_dim, lorentz_dim=lorentz_dim, num_hops=2,
            curvature=curvature, max_norm=max_norm, dropout=0.20,
            use_graph_attn=use_graph_attn, shell_locked=shell_locked, antipodal_signed=False,
        ).to(device)
        if use_graph_attn:
            ws_steps = 500 if store.d_model >= 128 else 8
            _warmstart_rw_backbone(model, store, src_layers, steps=ws_steps, seed=cfg.stage2.seed)
        target_model = deepcopy(model).requires_grad_(False).eval()
        if use_graph_attn:
            rw_p = model.rw_backbone_parameters()
            rw_ids = {id(p) for p in rw_p}
            gnn_p = [p for p in model.parameters() if id(p) not in rw_ids]
            opt = torch.optim.AdamW([
                {'params': rw_p, 'lr': lr * 0.06, 'weight_decay': 1e-2},
                {'params': gnn_p, 'lr': lr, 'weight_decay': 1e-2},
            ])
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=lr * 0.1)
        rng_py = random.Random(cfg.stage2.seed)
        rng_np = np.random.default_rng(cfg.stage2.seed + 31)

        curve_path = cfg.reports_path / f'stage2_graphjepa_{run_tag}_training_curves.png'
        v50_0 = _eval_v7_regime(model, target_model, store, val_recs, extra_u_frac=0.30, extra_v_frac=0.50, align_specificity=align_specificity)
        vuv_0 = _eval_v7_regime(model, target_model, store, val_recs, extra_u_frac=0.0, extra_v_frac=0.0, align_specificity=align_specificity)
        vun_0 = _eval_v7_regime(model, target_model, store, val_recs, unmasked=True, align_specificity=align_specificity)
        history = [{'epoch': 0, 'val_50': v50_0, 'val_uv': vuv_0, 'val_unm': vun_0}]
        best_score = _selection_score(v50_0, vuv_0)
        best_epoch = 0
        best_state = {
            'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            'target_model': {k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()},
        }
        print(
            f'[{name}] Ep 0 | 50%: T1={v50_0["source_top1_acc"]:.4f} R={v50_0["R_stable"]:+.4f} R16={v50_0["recall_at_16"]:.4f} '
            f'| UV: T1={vuv_0["source_top1_acc"]:.4f} R={vuv_0["R_stable"]:+.4f} R16={vuv_0["recall_at_16"]:.4f} '
            f'| UNM: T1={vun_0["source_top1_acc"]:.4f}',
            flush=True,
        )

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            tr_stats = _train_one_epoch_v7(
                model, target_model, opt, store, train_real, src_layers,
                epoch=epoch, epochs=n_epochs, rng_py=rng_py, rng_np=rng_np,
                loss_mode=loss_mode, align_specificity=align_specificity,
                jepa_weight=jepa_weight,
                vicreg_weight=(0.005 if not shell_locked else 0.0),
                radial_hinge_weight=(0.005 if not shell_locked else 0.0),
                sign_weight=(0.10 if use_graph_attn else 0.05),
                sim_steps=sim_steps, dict_window_groups=dict_window_groups,
                batch_groups=batch_groups,
            )
            sched.step()
            v50 = _eval_v7_regime(model, target_model, store, val_recs, extra_u_frac=0.30, extra_v_frac=0.50, align_specificity=align_specificity)
            vuv = _eval_v7_regime(model, target_model, store, val_recs, extra_u_frac=0.0, extra_v_frac=0.0, align_specificity=align_specificity)
            vun = _eval_v7_regime(model, target_model, store, val_recs, unmasked=True, align_specificity=align_specificity)
            entry = {
                'epoch': epoch, 'elapsed_sec': round(time.time() - t0, 2),
                **tr_stats, 'val_50': v50, 'val_uv': vuv, 'val_unm': vun,
            }
            history.append(entry)
            score = _selection_score(v50, vuv)
            if math.isfinite(score) and score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {
                    'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'target_model': {k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()},
                }
            vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == 'cuda' else 0.0
            print(
                f'[{name}] Ep {epoch:2d}/{n_epochs} ({entry["elapsed_sec"]:.1f}s, vram={vram_mb:.0f}MB) '
                f'| 50%: T1={v50["source_top1_acc"]:.4f} R={v50["R_stable"]:+.4f} R16={v50["recall_at_16"]:.4f} '
                f'| UV: T1={vuv["source_top1_acc"]:.4f} R={vuv["R_stable"]:+.4f} R16={vuv["recall_at_16"]:.4f} hoT1={vuv["heldout_source_top1_acc"] or 0:.4f} '
                f'| UNM: T1={vun["source_top1_acc"]:.4f} R16={vun["recall_at_16"]:.4f} '
                f'| sign={vuv["sign_diagnostics"]["acc"] or 0:.3f} r={vuv["pi_out_stats"].get("radius_mean", 0):.2f} '
                f'rank={vuv["z_u_stats"].get("tangent_eff_rank", 0):.1f}',
                flush=True,
            )
            if is_final:
                _save_v7_curves(history, baselines, curve_path, title_suffix=run_tag)

        last_state = {
            'epoch': n_epochs,
            'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            'target_model': {k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()},
            'optimizer': opt.state_dict(),
        }
        return {
            'name': name,
            'config': {
                'use_graph_attn': use_graph_attn,
                'shell_locked': shell_locked,
                'loss_mode': loss_mode,
                'jepa_weight': jepa_weight,
                'align_specificity': align_specificity,
            },
            'best_epoch': best_epoch,
            'best_score': best_score,
            'best_val_50': history[best_epoch]['val_50'],
            'best_val_uv': history[best_epoch]['val_uv'],
            'best_val_unm': history[best_epoch]['val_unm'],
            'history': history,
            'model': model, 'target_model': target_model,
            'best_state': best_state, 'last_state': last_state,
        }

    ablation_summary = {}
    winner_cfg = {
        'use_graph_attn': force_use_graph_attn,
        'shell_locked': force_shell_locked,
        'loss_mode': force_loss_mode,
        'jepa_weight': force_jepa_weight,
        'align_specificity': force_align_specificity,
    }
    ablation_report_path = cfg.reports_path / 'stage2_graphjepa_v7_ablations.json'

    if stage in ('ablations', 'all'):
        runs = []
        r71 = _run_config('v7_1_rw_directed_shell', n_epochs=ablation_epochs,
                          use_graph_attn=False, shell_locked=True,
                          loss_mode='legacy_sym_kl_raw', jepa_weight=0.0, align_specificity=False)
        runs.append(r71)
        r72 = _run_config('v7_2_plus_signed_graph_attn', n_epochs=ablation_epochs,
                          use_graph_attn=True, shell_locked=True,
                          loss_mode='legacy_sym_kl_raw', jepa_weight=0.0, align_specificity=False)
        runs.append(r72)
        r73a = _run_config('v7_3a_knife3_rel_dist_pure', n_epochs=ablation_epochs,
                           use_graph_attn=True, shell_locked=True,
                           loss_mode='knife3_rel_dist', jepa_weight=0.0, align_specificity=True)
        runs.append(r73a)
        r73b = _run_config('v7_3b_knife3_plus_infonce', n_epochs=ablation_epochs,
                           use_graph_attn=True, shell_locked=True,
                           loss_mode='knife3_rel_dist', jepa_weight=0.08, align_specificity=True)
        runs.append(r73b)
        jw_win = 0.0 if r73a['best_score'] >= r73b['best_score'] else 0.08
        r74 = _run_config('v7_4_unlocked_hyperbolic_radius', n_epochs=ablation_epochs,
                          use_graph_attn=True, shell_locked=False,
                          loss_mode='knife3_rel_dist', jepa_weight=jw_win, align_specificity=True)
        runs.append(r74)

        best_ab = max(runs, key=lambda r: r['best_score'])
        winner_cfg = dict(best_ab['config'])
        ablation_summary = {
            r['name']: {
                'config': r['config'],
                'best_epoch': r['best_epoch'],
                'best_score': r['best_score'],
                'best_val_50': r['best_val_50'],
                'best_val_uv': r['best_val_uv'],
                'best_val_unm': r['best_val_unm'],
            }
            for r in runs
        }
        atomic_write_json(ablation_report_path, {
            'stage': 'v7_ablations',
            'ablation_epochs': ablation_epochs,
            'winner_name': best_ab['name'],
            'winner_config': winner_cfg,
            'baselines': baselines,
            'ablations': ablation_summary,
            'ec_status': 'not_run',
        })
        print(f'[v7 ablations winner] {best_ab["name"]} score={best_ab["best_score"]:.4f} cfg={winner_cfg}', flush=True)
        if stage == 'ablations':
            return {
                'ablation_report': str(ablation_report_path),
                'winner_name': best_ab['name'],
                'winner_config': winner_cfg,
                'ec_status': 'not_run',
            }

    fin = _run_config(f'v7_final_{run_tag}', n_epochs=final_epochs, is_final=True, **winner_cfg)
    model, target_model = fin['model'], fin['target_model']

    tasks_slug = '_'.join(dictionary.registered_tasks)
    layers_slug = '_'.join(f'B{i + 1}' for i in store.active_layers)
    stem = f'stage2_graphjepa_{tasks_slug}_{layers_slug}_{run_tag}'
    ckpt_path = cfg.checkpoints_path / f'{stem}.pt'
    coords_best_path = cfg.checkpoints_path / f'{stem}_coords.pt'
    coords_last_path = cfg.checkpoints_path / f'{stem}_last_coords.pt'
    report_path = cfg.reports_path / f'{stem}.json'
    curve_path = cfg.reports_path / f'stage2_graphjepa_{run_tag}_training_curves.png'

    atomic_torch_save(ckpt_path, {
        'format': 'native_rw_directed_hyperbolic_graphjepa_v7',
        'state_dict': fin['best_state'],
        'last_state': fin['last_state'],
        'best_epoch': fin['best_epoch'],
        'last_epoch': final_epochs,
        'graph_ckpt': str(graph_ckpt),
        'gap1_cache': str(gap1_cache_path),
        'config': {
            'd_model': store.d_model,
            'intrinsic_feat_dim': store.intrinsic_feat_dim,
            'q_spec': store.q_spec,
            'hidden_dim': hidden_dim,
            'lorentz_dim': lorentz_dim,
            'curvature': curvature,
            'max_norm': max_norm,
            **winner_cfg,
        },
    })

    def _export_and_audit(state_dict, out_coords_path, label):
        model.load_state_dict(state_dict['model'])
        target_model.load_state_dict(state_dict['target_model'])
        ap_flag = winner_cfg['align_specificity']
        evals = {
            'mask50_M4': _eval_v7_regime(model, target_model, store, val_recs, extra_u_frac=0.30, extra_v_frac=0.50, use_m8=False, align_specificity=ap_flag),
            'mask50_M8': _eval_v7_regime(model, target_model, store, val_recs, extra_u_frac=0.30, extra_v_frac=0.50, use_m8=True, align_specificity=ap_flag),
            'uv_only_M4': _eval_v7_regime(model, target_model, store, val_recs, extra_u_frac=0.0, extra_v_frac=0.0, use_m8=False, align_specificity=ap_flag),
            'uv_only_M8': _eval_v7_regime(model, target_model, store, val_recs, extra_u_frac=0.0, extra_v_frac=0.0, use_m8=True, align_specificity=ap_flag),
            'unmasked_M4': _eval_v7_regime(model, target_model, store, val_recs, unmasked=True, use_m8=False, align_specificity=ap_flag),
            'unmasked_M8': _eval_v7_regime(model, target_model, store, val_recs, unmasked=True, use_m8=True, align_specificity=ap_flag),
        }
        bank, geom = _export_v7_full_coords(target_model, store, curvature)
        nn_rep = _eval_subspace_functional_neighbors(bank, gap1_ds, curvature, max_norm=max_norm)
        loc_rep = _audit_bank_locality(bank, curvature)
        atomic_torch_save(out_coords_path, {
            'format': 'native_rw_graphjepa_coords_v1',
            'bank': bank, 'curvature': curvature,
            'region_definition': f'Stage 2B v7 RW-Driven Directed Hyperbolic Graph-JEPA single L^64 coords ({label})',
            'dictionary_checkpoint': str(ckpt), 'model_checkpoint': str(ckpt_path),
        })
        return {'coordinates': str(out_coords_path), 'evals': evals, 'ego_functional_neighbors': nn_rep, 'region_locality': loc_rep, 'geometry': geom}

    best_bundle = _export_and_audit(fin['best_state'], coords_best_path, f'best_ep{fin["best_epoch"]}')
    last_bundle = (
        _export_and_audit(fin['last_state'], coords_last_path, f'last_ep{final_epochs}')
        if fin['best_epoch'] != final_epochs else best_bundle
    )

    max_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == 'cuda' else 0.0
    report = {
        'architecture': 'stage2b_v7_rw_driven_directed_hyperbolic_graphjepa_lorentz64',
        'winner_config': winner_cfg,
        'ablation_summary': ablation_summary,
        'intrinsic_role_dims_kept': INTRINSIC_ROLE_DIMS,
        'max_vram_mb': round(max_vram_mb, 1),
        'graph_ckpt': str(graph_ckpt),
        'gap1_cache': str(gap1_cache_path),
        'checkpoint': str(ckpt_path),
        'coordinates': str(coords_best_path),
        'last_coordinates': str(coords_last_path if fin['best_epoch'] != final_epochs else coords_best_path),
        'training_curves_png': str(curve_path),
        'baselines': baselines,
        'best_epoch': fin['best_epoch'],
        'last_epoch': final_epochs,
        'best_evals': best_bundle['evals'],
        'last_evals': last_bundle['evals'],
        'sign_diagnostics': best_bundle['evals']['uv_only_M4']['sign_diagnostics'],
        'ego_functional_neighbors': best_bundle['ego_functional_neighbors'],
        'last_ego_functional_neighbors': last_bundle['ego_functional_neighbors'],
        'region_locality': best_bundle['region_locality'],
        'last_region_locality': last_bundle['region_locality'],
        'geometry': best_bundle['geometry'],
        'last_geometry': last_bundle['geometry'],
        'split_isolation': {k: v for k, v in gap1_ds['isolation'].items() if k != 'heldout_ids'},
        'epochs': fin['history'],
        'ec_status': 'not_run',
    }
    _save_v7_curves(fin['history'], baselines, curve_path, title_suffix=run_tag)
    atomic_write_json(report_path, report)
    return {
        'report': str(report_path),
        'ablation_report': str(ablation_report_path) if ablation_summary else None,
        'checkpoint': str(ckpt_path),
        'coordinates': str(coords_best_path),
        'last_coordinates': report['last_coordinates'],
        'training_curves_png': str(curve_path),
        'winner_config': winner_cfg,
        'max_vram_mb': round(max_vram_mb, 1),
        'best_epoch': fin['best_epoch'],
        'last_epoch': final_epochs,
        'best_evals': best_bundle['evals'],
        'sign_diagnostics': report['sign_diagnostics'],
        'ego_functional_neighbors': best_bundle['ego_functional_neighbors'],
        'ec_status': 'not_run',
    }
