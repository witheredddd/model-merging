"""Shared-basis 64D dual-role (Read/Write) Lorentz Graph-JEPA with antipodal scoring.

Each real RW primitive u = (r_u, b_u, w_u) keeps a single entity identity and is
mapped via ONE shared linear projection P : R^{d_model} -> R^{lorentz_dim} (bias=False)
into two role coordinates inside the SAME Lorentz-64D space:

    z_u^R = smooth_exp(P * normalize(r_u))
    z_u^W = smooth_exp(P * normalize(w_u))

Because P has no bias, flipping the sign of either r_v or w_u reflects its Lorentz
coordinate through the origin:

    P(-x) = -P(x)  ==>  Exp_o(P(-x)) = iota(Exp_o(P(x)))

where iota(z_0, z_{1:}) = (z_0, -z_{1:}). Because current target edge strengths are
unsigned, the predictor scores directed write-to-read links with exact sign-flip
invariance:

    s_{uv} = log( exp(-d_L(z_u^W, z_v^R) / tau) + exp(-d_L(z_u^W, iota(z_v^R)) / tau) )

trained strictly with the hubness-invariant cross-context stable source-axis KL:

    T*_{uv} = mu_{uv} / sum_i mu_{iv}
    L_stable = sum_{v: p_bar_v > 0} p_bar_v * KL(T*_{.,v} || softmax_u(s_{uv}))

No reference-image Transformer, no separate role matrices, no additive biases,
no extra loss terms, and no physical receiver-magnitude multiplier.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from ..common.native_ops import quick_gelu_delta_stable
from ..stage2_jepa.model import lorentz_exp_origin


def unit_rms(x):
    return x / x.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt()


def smooth_exp(v, curvature, max_norm):
    """Smooth radial bound; odd in v and avoids hard clipping's zero radial gradient."""
    norm = v.square().sum(dim=-1, keepdim=True).add(1e-12).sqrt()
    bounded = v * (max_norm * (norm / max_norm).tanh() / norm)
    return lorentz_exp_origin(bounded, c=curvature, max_norm=max_norm)


def lorentz_antipode(z):
    """Hyperbolic origin reflection iota(z_0, z_{1:}) = (z_0, -z_{1:})."""
    return torch.cat([z[..., :1], -z[..., 1:]], dim=-1)


def distance(q, k, curvature=1.0):
    """Accurate Lorentz pairwise distances even when radii become large."""
    qd, kd = q.double(), k.double()
    alpha = curvature * (qd[:, :1] @ kd[:, :1].T - qd[:, 1:] @ kd[:, 1:].T)
    return (alpha.clamp_min(1.0 + 1e-7).acosh() / math.sqrt(curvature)).to(q.dtype)


class SharedBasisDualRoleEncoder(nn.Module):
    """One shared bias-free linear projection P : R^D -> R^L into one Lorentz space."""
    def __init__(self, d_model=768, lorentz_dim=64, curvature=1., max_norm=5.5):
        super().__init__()
        self.d_model = int(d_model)
        self.lorentz_dim = int(lorentz_dim)
        self.curvature = float(curvature)
        self.max_norm = float(max_norm)
        self.proj = nn.Linear(self.d_model, self.lorentz_dim, bias=False)
        gain = math.sqrt(max(self.d_model / self.lorentz_dim, 1.0))
        nn.init.orthogonal_(self.proj.weight, gain=gain)

    def encode_vector(self, vec):
        if vec.ndim != 2 or vec.shape[-1] != self.d_model:
            raise ValueError(f'Expected [nodes, {self.d_model}], got {tuple(vec.shape)}')
        unit = F.normalize(vec.float(), p=2, dim=-1, eps=1e-12)
        return smooth_exp(self.proj(unit), self.curvature, self.max_norm)

    def encode_read(self, r):
        return self.encode_vector(r)

    def encode_write(self, w):
        return self.encode_vector(w)

    def forward(self, r, w):
        if r.shape != w.shape:
            raise ValueError('Expected matching read and write shapes [nodes, D]')
        return self.encode_read(r), self.encode_write(w)


class AntipodalConnectionPredictor(nn.Module):
    """Sign-invariant directed write-to-read Lorentz association scorer."""
    def __init__(self, curvature=1., temperature=0.2):
        super().__init__()
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        self.curvature = float(curvature)
        self.init_temperature = float(temperature)
        self.log_tau = nn.Parameter(torch.tensor(math.log(self.init_temperature), dtype=torch.float32))

    @property
    def temperature(self):
        return float(self.log_tau.detach().exp().clamp(0.03, 2.0))

    def forward(self, z_source_write, z_target_read, gamma=None, horizon=None):
        del gamma, horizon
        tau = self.log_tau.exp().clamp(0.03, 2.0)
        d_pos = distance(z_source_write, z_target_read, self.curvature)
        d_neg = distance(z_source_write, lorentz_antipode(z_target_read), self.curvature)
        scores = torch.logaddexp(-d_pos / tau, -d_neg / tau)
        return {
            'scores': scores,
            'source_probabilities': scores.softmax(dim=0),
            'tau': tau,
            'd_pos': d_pos,
            'd_neg': d_neg,
        }


class GraphJEPA(nn.Module):
    def __init__(self, d_model=768, lorentz_dim=64, curvature=1., max_norm=5.5,
                 temperature=0.2, num_tokens=None, hidden_dim=None, heads=None):
        super().__init__()
        del num_tokens, hidden_dim, heads
        self.encoder = SharedBasisDualRoleEncoder(d_model, lorentz_dim, curvature, max_norm)
        self.predictor = AntipodalConnectionPredictor(curvature, temperature)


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
