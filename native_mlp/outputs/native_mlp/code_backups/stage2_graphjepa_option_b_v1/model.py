"""Predict directed native-primitive connection distributions, not hidden-state tensors.

Every source query and receiver key corresponds to a real RW primitive. Shared
static Lorentz coordinates are learned from signed full-token RW reference
responses. Known pre-intervention node states condition geometric attention.
No task IDs, absolute layer IDs, learned query bank, additive energy or value head.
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
        a = quick_gelu_exact(torch.einsum('mtd,kd->kmt', h_ref, r) + b[:,None,None])
        ar = a.square().mean(dim=(1,2), keepdim=True).add(1e-12).sqrt()
        # Same RMS-normalized pure-RW convention as the successful ablation.
        ref = self.read_pattern(a / ar) * self.write_direction(unit_rms(w))[:,None,:]
        ref = self.ref_encoder(ref)
        pool = (self.ref_score(ref).softmax(dim=1) * ref).sum(dim=1)
        return smooth_exp(self.to_tangent(pool), self.curvature, self.max_norm)


class ConnectionPredictor(nn.Module):
    """Pure hyperbolic directed query-key predictor with deterministic physical multiplier.

    Inputs to learned role maps are strictly hyperbolic coordinates (z_u, z_v) plus
    intervention strength gamma and relative depth gap horizon. Raw token activations
    and receiver weights NEVER enter the learned role maps (no bypass). Known physical
    output magnitude |beta_v| * ||w_v||_2 enters strictly as a deterministic multiplier:
        p_hat(v|u) proportional to |beta_v| * ||w_v||_2 * exp(-d_L(q_u, k_v) / tau).
    """
    def __init__(self, lorentz_dim=64, curvature=1., max_norm=5.5, temperature=1.):
        super().__init__()
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        self.curvature, self.max_norm, self.temperature = curvature, max_norm, temperature
        self.source_role = nn.Linear(lorentz_dim + 2, lorentz_dim, bias=False)
        self.receiver_role = nn.Linear(lorentz_dim, lorentz_dim, bias=False)
        # Start from actual static geometry, not random role coordinates.
        nn.init.zeros_(self.source_role.weight)
        nn.init.zeros_(self.receiver_role.weight)

    def forward(self, z_source, z_target, receiver_weight, receiver_write_norm, gamma, horizon):
        ns, nt = len(z_source), len(z_target)
        if receiver_weight.shape != (nt,) or not bool((receiver_weight > 0).all()):
            raise ValueError('Receivers must be real enabled nodes with positive weights')
        if receiver_write_norm.shape != (nt,) or not bool((receiver_write_norm > 0).all()):
            raise ValueError('Receiver write norms must be positive')
        if float(gamma) <= 0 or float(horizon) <= 0:
            raise ValueError('Edges require a nonzero intervention and a strictly later receiver')
        us = lorentz_log_origin(z_source, c=self.curvature)
        vs = lorentz_log_origin(z_target, c=self.curvature)
        scalars = us.new_tensor([float(gamma), float(horizon)]).expand(ns, 2)
        q = smooth_exp(us + self.source_role(torch.cat([us, scalars], -1)),
                       self.curvature, self.max_norm)
        k = smooth_exp(vs + self.receiver_role(vs),
                       self.curvature, self.max_norm)
        phys_log = (receiver_weight.detach().abs() * receiver_write_norm.detach()).clamp_min(1e-12).log()
        phys_logits = phys_log[None, :].expand(ns, nt)
        geo_logits = -distance(q, k, self.curvature) / self.temperature
        logits = geo_logits + phys_logits
        return {
            'logits': logits,
            'geo_logits': geo_logits,
            'physical_prior_logits': phys_logits,
            'probabilities': logits.softmax(dim=-1),
            'query': q,
            'key': k,
        }


class GraphJEPA(nn.Module):
    def __init__(self, d_model=768, num_tokens=197, hidden_dim=512,
                 lorentz_dim=64, heads=8, curvature=1., max_norm=5.5, temperature=1.):
        super().__init__()
        self.encoder = PrimitiveEncoder(d_model,num_tokens,hidden_dim,lorentz_dim,heads,curvature,max_norm)
        self.predictor = ConnectionPredictor(lorentz_dim,curvature,max_norm,temperature)


def raw_edge_strength(h_before, h_after, r, b, w, weight):
    """Exact native receiver write-contribution RMS, per receiver.

    e_v = beta_v ||w_v||_2 RMS_t[QuickGELU(r_v h_after+b_v)
                                       -QuickGELU(r_v h_before+b_v)]
    h_before/after are the *actual* post-LN2 downstream MLP inputs.
    Returns [receivers], regardless of hidden channel dimension. Teacher uses
    all tokens, includes the known native selection weight and keeps no gradients.
    The stable QuickGELU difference avoids cancellation at small interventions.
    """
    if h_before.shape != h_after.shape or h_before.ndim != 2:
        raise ValueError('Expected aligned actual receiver input matrices')
    pre = F.linear(h_before.float(),r.float(),b.float())
    dz = F.linear((h_after.float()-h_before.float()),r.float())
    _,_,delta = quick_gelu_delta_stable(pre,dz)
    return delta.square().mean(dim=0).sqrt() * w.float().norm(dim=-1) * weight.float().abs()


def connection_target(strength):
    if strength.ndim != 2 or not bool(torch.isfinite(strength).all()) or bool((strength < 0).any()):
        raise ValueError('Connection strengths must be finite and nonnegative')
    mass = strength.sum(-1,keepdim=True)
    valid = mass[:,0] > 0
    # All-zero action has no connection distribution; never fabricate a label.
    p = strength / torch.where(valid[:,None],mass,torch.ones_like(mass))
    return p, valid


def connection_loss(logits,strength):
    """One objective: KL(P_teacher || P_prediction) on real receiver nodes."""
    p,valid = connection_target(strength)
    if logits.shape != strength.shape:
        raise ValueError('Logit and native edge shape mismatch')
    log_pred = logits.log_softmax(-1)
    kl = (torch.xlogy(p,p) - p*log_pred).sum(-1)
    return kl[valid].mean() if bool(valid.any()) else None
