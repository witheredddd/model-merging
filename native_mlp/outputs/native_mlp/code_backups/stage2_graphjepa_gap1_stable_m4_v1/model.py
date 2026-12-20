"""Predict cross-context stable source-axis conditional connectivity in Lorentz space.

Every source query and receiver key corresponds to a real RW primitive. Shared
static Lorentz coordinates are learned from signed full-token RW reference
responses (rw_pure). For a fixed primitive group (U, V, gamma, receiver_weights)
measured across M distinct (image, rest-of-background) contexts:

    p_{uv}^{(c)} = E_{uv}^{(c)} / sum_j E_{uj}^{(c)}
    mu_{uv}      = (1 / M) * sum_{c=1}^M p_{uv}^{(c)}
    p_bar_v      = (1 / K) * sum_u mu_{uv}
    T*_{uv}      = mu_{uv} / sum_i mu_{iv} = mu_{uv} / (K * p_bar_v)
    T_hat_{uv}   = softmax_u(-d_L(q_u, k_v) / tau)
    L_stable     = sum_{v: p_bar_v > 0} p_bar_v * KL(T*_{.,v} || T_hat_{.,v})

Exact information decomposition across contexts (when all K rows are valid):
    I_source = I_stable + I_dynamic

No task IDs, absolute layer IDs, learned query bank, additive energy, value head,
image inputs, or physical receiver-magnitude multiplier.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from ..common.native_ops import quick_gelu_exact, quick_gelu_delta_stable
from ..stage2_jepa.model import lorentz_exp_origin, lorentz_log_origin


def unit_rms(x):
    return x / x.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt()


def smooth_exp(v, curvature, max_norm):
    """Smooth radial bound; avoids hard clipping's zero radial gradient."""
    norm = v.square().sum(dim=-1, keepdim=True).add(1e-12).sqrt()
    bounded = v * (max_norm * (norm / max_norm).tanh() / norm)
    return lorentz_exp_origin(bounded, c=curvature, max_norm=max_norm)


def distance(q, k, curvature=1.0):
    """Accurate Lorentz pairwise distances even when radii become large."""
    qd, kd = q.double(), k.double()
    alpha = curvature * (qd[:, :1] @ kd[:, :1].T - qd[:, 1:] @ kd[:, 1:].T)
    return (alpha.clamp_min(1.0 + 1e-7).acosh() / math.sqrt(curvature)).to(q.dtype)


class PrimitiveEncoder(nn.Module):
    def __init__(self, d_model=768, num_tokens=197, hidden_dim=512,
                 lorentz_dim=64, heads=8, curvature=1., max_norm=5.5):
        super().__init__()
        self.curvature, self.max_norm = curvature, max_norm
        self.num_tokens = num_tokens
        self.read_pattern = nn.Linear(num_tokens, hidden_dim, bias=False)
        self.write_direction = nn.Linear(d_model, hidden_dim, bias=False)
        self.ref_encoder = nn.TransformerEncoderLayer(
            hidden_dim, heads, hidden_dim * 2, dropout=0.,
            activation='gelu', batch_first=True, norm_first=True)
        self.ref_score = nn.Linear(hidden_dim, 1)
        self.to_tangent = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, lorentz_dim))
        nn.init.xavier_uniform_(self.to_tangent[-1].weight, gain=.2)
        nn.init.zeros_(self.to_tangent[-1].bias)

    def forward(self, h_ref, r, b, w):
        if h_ref.ndim != 3 or h_ref.shape[1] != self.num_tokens:
            raise ValueError('All reference tokens must be retained')
        if r.ndim != 2 or r.shape != w.shape or b.shape != (len(r),):
            raise ValueError('Expected actual RW arrays [nodes,D], [nodes], [nodes,D]')
        a = quick_gelu_exact(torch.einsum('mtd,kd->kmt', h_ref, r) + b[:, None, None])
        ar = a.square().mean(dim=(1, 2), keepdim=True).add(1e-12).sqrt()
        ref = self.read_pattern(a / ar) * self.write_direction(unit_rms(w))[:, None, :]
        ref = self.ref_encoder(ref)
        pool = (self.ref_score(ref).softmax(dim=1) * ref).sum(dim=1)
        return smooth_exp(self.to_tangent(pool), self.curvature, self.max_norm)


class ConnectionPredictor(nn.Module):
    """Pure hyperbolic directed query-key scorer without receiver magnitude prior."""
    def __init__(self, lorentz_dim=64, curvature=1., max_norm=5.5, temperature=1.):
        super().__init__()
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        self.curvature, self.max_norm, self.temperature = curvature, max_norm, temperature
        self.source_role = nn.Linear(lorentz_dim + 2, lorentz_dim, bias=False)
        self.receiver_role = nn.Linear(lorentz_dim, lorentz_dim, bias=False)
        nn.init.zeros_(self.source_role.weight)
        nn.init.zeros_(self.receiver_role.weight)

    def forward(self, z_source, z_target, gamma, horizon,
                receiver_weight=None, receiver_write_norm=None):
        del receiver_weight, receiver_write_norm
        ns = len(z_source)
        if float(gamma) <= 0 or float(horizon) <= 0:
            raise ValueError('Edges require a nonzero intervention and a strictly later receiver')
        us = lorentz_log_origin(z_source, c=self.curvature)
        vs = lorentz_log_origin(z_target, c=self.curvature)
        scalars = us.new_tensor([float(gamma), float(horizon)]).expand(ns, 2)
        q = smooth_exp(us + self.source_role(torch.cat([us, scalars], -1)),
                       self.curvature, self.max_norm)
        k = smooth_exp(vs + self.receiver_role(vs),
                       self.curvature, self.max_norm)
        scores = -distance(q, k, self.curvature) / self.temperature
        return {
            'scores': scores,
            'source_probabilities': scores.softmax(dim=0),
            'query': q,
            'key': k,
        }


class GraphJEPA(nn.Module):
    def __init__(self, d_model=768, num_tokens=197, hidden_dim=512,
                 lorentz_dim=64, heads=8, curvature=1., max_norm=5.5, temperature=1.):
        super().__init__()
        self.encoder = PrimitiveEncoder(d_model, num_tokens, hidden_dim, lorentz_dim, heads, curvature, max_norm)
        self.predictor = ConnectionPredictor(lorentz_dim, curvature, max_norm, temperature)


def raw_edge_strength(h_before, h_after, r, b, w, weight):
    """Exact native receiver write-contribution RMS, per receiver."""
    if h_before.shape != h_after.shape or h_before.ndim != 2:
        raise ValueError('Expected aligned actual receiver input matrices')
    pre = F.linear(h_before.float(), r.float(), b.float())
    dz = F.linear((h_after.float() - h_before.float()), r.float())
    _, _, delta = quick_gelu_delta_stable(pre, dz)
    return delta.square().mean(dim=0).sqrt() * w.float().norm(dim=-1) * weight.float().abs()


def connection_target(strength):
    """Row-normalized receiver distribution p_{uv} = E_{uv} / sum_j E_{uj}."""
    if strength.ndim != 2 or not bool(torch.isfinite(strength).all()) or bool((strength < 0).any()):
        raise ValueError('Connection strengths must be finite and nonnegative')
    mass = strength.sum(-1, keepdim=True)
    valid = mass[:, 0] > 0
    p = strength / torch.where(valid[:, None], mass, torch.ones_like(mass))
    return p, valid


def specific_connection_target(strength):
    """Build cross-context stable source-axis conditional target T* in float64.

    Accepts either 2D [K0, N] (single context, M=1) or 3D [M, K0, N].
    Returns exact decomposition I_source = I_stable + I_dynamic.
    """
    if strength.ndim not in (2, 3) or not bool(torch.isfinite(strength).all()) or bool((strength < 0).any()):
        raise ValueError('Connection strengths must be 2D/3D, finite, and nonnegative')
    s64 = strength.detach().double()
    if s64.ndim == 2:
        s64 = s64.unsqueeze(0)
    mass = s64.sum(dim=-1, keepdim=True)
    valid_mc = mass[..., 0] > 0
    ctx_ok = valid_mc.sum(dim=-1) >= 2
    if not bool(ctx_ok.any()):
        return {'valid_rows': valid_mc.any(dim=0), 'usable': False}
    s64 = s64[ctx_ok]
    mass = mass[ctx_ok]
    valid_mc = valid_mc[ctx_ok]
    M_eff = int(s64.shape[0])

    common_rows = valid_mc.all(dim=0)
    if int(common_rows.sum().item()) >= 2:
        valid_rows = common_rows
    else:
        any_rows = valid_mc.any(dim=0)
        if int(any_rows.sum().item()) < 2:
            return {'valid_rows': any_rows, 'usable': False}
        valid_rows = any_rows

    K = int(valid_rows.sum().item())
    p_all = torch.where(valid_mc[..., None], s64 / mass.clamp_min(1e-300), torch.zeros_like(s64))
    p_sub = p_all[:, valid_rows, :]
    vm_sub = valid_mc[:, valid_rows]
    denom = vm_sub.double().sum(dim=0).clamp_min(1.0)[:, None]
    mu = p_sub.sum(dim=0) / denom
    p_bar = mu.mean(dim=0)
    valid_cols = p_bar > 0
    if not bool(valid_cols.any()):
        return {'valid_rows': valid_rows, 'usable': False}
    p_bar_pos = p_bar[valid_cols]
    T_pos = mu[:, valid_cols] / (K * p_bar_pos[None, :])
    i_stable = (p_bar_pos * torch.xlogy(T_pos, K * T_pos).sum(dim=0)).sum()

    i_src_vals = []
    for c in range(M_eff):
        vc = vm_sub[c]
        Kc = int(vc.sum().item())
        if Kc < 2:
            continue
        pc = p_sub[c, vc, :]
        pbc = pc.mean(dim=0)
        cc = pbc > 0
        if not bool(cc.any()):
            continue
        pbc_pos = pbc[cc]
        Tc_pos = pc[:, cc] / (Kc * pbc_pos[None, :])
        i_src_vals.append((pbc_pos * torch.xlogy(Tc_pos, Kc * Tc_pos).sum(dim=0)).sum())
    i_source = torch.stack(i_src_vals).mean() if i_src_vals else i_stable.clone()
    i_dynamic = (i_source - i_stable).clamp_min(0.0)
    return {
        'usable': True,
        'M': M_eff,
        'K': K,
        'valid_rows': valid_rows,
        'valid_cols': valid_cols,
        'p_contexts': p_sub,
        'p': mu,
        'mu': mu,
        'p_bar': p_bar,
        'p_bar_pos': p_bar_pos,
        'T_pos': T_pos,
        'i_stable': i_stable,
        'i_source': i_source,
        'i_dynamic': i_dynamic,
    }


def specific_connection_loss(scores, strength):
    """Single hubness-invariant objective against stable target T*:

        L_stable = sum_{v: p_bar_v > 0} p_bar_v * KL(T*_{.,v} || T_hat_{.,v})
    """
    if scores.ndim != 2 or scores.shape != strength.shape[-2:]:
        raise ValueError('Score and native edge shape mismatch')
    tgt = specific_connection_target(strength)
    if not tgt['usable']:
        return None
    s_pos = scores[tgt['valid_rows']][:, tgt['valid_cols']]
    log_T_hat = s_pos.log_softmax(dim=0)
    T_pos = tgt['T_pos']
    p_bar_pos = tgt['p_bar_pos']
    teacher_term = torch.xlogy(T_pos, T_pos).sum(dim=0).to(log_T_hat.dtype)
    cross_term = -(T_pos.to(log_T_hat.dtype) * log_T_hat).sum(dim=0)
    col_kl = teacher_term + cross_term
    return (p_bar_pos.to(log_T_hat.dtype) * col_kl).sum()


connection_loss = specific_connection_loss
