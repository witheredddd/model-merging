"""One learned function per atom. No parameter input, pairwise repulsion or orthogonality."""
from __future__ import annotations

import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    # Native OpenAI CLIP MLP activation (including the negative lobe).
    return x * torch.sigmoid(1.702 * x)


def ln_effect(background, effect, weight, bias, eps):
    """Exact observation at the next block's frozen LayerNorm."""
    dtype = torch.float64 if background.dtype == torch.float64 else torch.float32
    b, e = background.to(dtype), effect.to(dtype)
    weight, bias = weight.to(dtype), bias.to(dtype)
    return (F.layer_norm(b + e, (b.shape[-1],), weight, bias, eps)
            - F.layer_norm(b, (b.shape[-1],), weight, bias, eps))


def native_effect(h, r, b, w):
    """h: [N,T,D], r/w:[N,D], b:[N]. No task mask here."""
    g = quick_gelu(torch.einsum("ntd,nd->nt", h, r) + b[:, None])
    return g[..., None] * w[:, None, :]


@dataclass
class Observation:
    h: torch.Tensor
    background: torch.Tensor
    delta: torch.Tensor

    def reshape(self, *leading):
        tail = self.h.shape[-2:]
        return Observation(*(x.reshape(*leading, *tail)
                             for x in (self.h, self.background, self.delta)))

    def __getitem__(self, idx):
        return Observation(self.h[idx], self.background[idx], self.delta[idx])


class AttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        y = self.norm(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.ff(x)


class AttentivePool(nn.Module):
    """One learned query; never produces multiple function slots."""
    def __init__(self, width, heads):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, x):
        y = self.norm(x)
        q = self.seed.expand(x.shape[0], -1, -1)
        return self.attn(q, y, x, need_weights=False)[0][:, 0]


class FunctionEncoder(nn.Module):
    """[B,C,T,D] paired real observations -> [B,64], never reads RW or IDs.

    All tokens are processed. Delta is the query of the contextual attention,
    not a reconstructed gate, a rank-1 proxy, a mean or a hand-engineered descriptor.
    Delta gain is only a fixed, invertible numerical input rescaling.
    """
    def __init__(self, d_model=768, tokens=197, width=128, sphere_dim=64,
                 heads=4, delta_gain=32.0):
        super().__init__()
        self.tokens, self.d_model = tokens, d_model
        self.sphere_dim, self.delta_gain = sphere_dim, float(delta_gain)
        self.delta_token = nn.Linear(d_model, width)
        self.h_token = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, width))
        self.b_token = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, width))
        self.position = nn.Parameter(torch.randn(1, tokens, width) * 0.01)
        self.context_fuse = nn.Linear(3 * width, width)
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.token_block = AttentionBlock(width, heads)
        self.image_pool = AttentivePool(width, heads)
        self.set_block = AttentionBlock(width, heads)
        self.set_pool = AttentivePool(width, heads)
        self.project = nn.Linear(width, sphere_dim)

    def forward(self, obs: Observation):
        if obs.delta.ndim != 4 or obs.delta.shape != obs.h.shape or obs.h.shape != obs.background.shape:
            raise ValueError("expected matched [B,C,T,D] observation tensors")
        b, c, t, d = obs.delta.shape
        if (t, d) != (self.tokens, self.d_model):
            raise ValueError(f"expected all {self.tokens} tokens of width {self.d_model}")
        delta = obs.delta.reshape(b*c, t, d).float()
        h = obs.h.reshape(b*c, t, d).float()
        bg = obs.background.reshape(b*c, t, d).float()
        q = self.delta_token(delta * self.delta_gain) + self.position
        bank = self.context_fuse(torch.cat((q, self.h_token(h), self.b_token(bg)), -1))
        bank = self.context_norm(bank)
        # Query depends on the actual change. No background-only bypass to z.
        q = q + self.cross(self.query_norm(q), bank, bank, need_weights=False)[0]
        e = self.image_pool(self.token_block(q)).reshape(b, c, -1)
        z = self.project(self.set_pool(self.set_block(e)))
        return F.normalize(z.float(), p=2, dim=-1, eps=1e-8)


class NativeObserver(nn.Module):
    """Shared differentiable observation decoder, not a parameter regression task.

    Only z controls the synthesized native atom; H is the read input and the
    target-specific ablated state is used ONLY by the exact frozen LN observation.
    No learned branch sees the ablated background or the teacher query delta.
    """
    def __init__(self, ln_weight, ln_bias, ln_eps, sphere_dim=64, width=256):
        super().__init__()
        d = int(ln_weight.numel())
        self.d_model, self.sphere_dim, self.ln_eps = d, sphere_dim, float(ln_eps)
        self.register_buffer("ln_weight", ln_weight.detach().float().clone())
        self.register_buffer("ln_bias", ln_bias.detach().float().clone())
        self.net = nn.Sequential(nn.Linear(sphere_dim, width), nn.GELU(),
                                 nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
        self.r = nn.Linear(width, d)
        self.w = nn.Linear(width, d)
        self.b = nn.Linear(width, 1)
        # Units of these heads are fixed parametrization scales, not bounds,
        # estimated teacher descriptors, or post-LN amplitude corrections.
        self.head_scale = 0.8 / math.sqrt(d)
        nn.init.zeros_(self.r.bias)
        nn.init.zeros_(self.w.bias)
        nn.init.zeros_(self.b.weight)
        nn.init.constant_(self.b.bias, -0.4)

    def params_from_z(self, z):
        u = self.net(z * math.sqrt(self.sphere_dim))
        return self.r(u) * self.head_scale, self.b(u).squeeze(-1), self.w(u) * self.head_scale

    def forward(self, z, h, background):
        # [B,Q,T,D], exactly one decoder atom per function, reused on all Q.
        if h.ndim != 4 or background.shape != h.shape or h.shape[0] != z.shape[0]:
            raise ValueError("mismatched query batch")
        r, b, w = self.params_from_z(z)
        with torch.autocast(device_type=h.device.type, enabled=False):
            h, r, b, w = h.float(), r.float(), b.float(), w.float()
            a = quick_gelu(torch.einsum("bqtd,bd->bqt", h, r) + b[:, None, None])
            e = a[..., None] * w[:, None, None, :]
            return ln_effect(background.float(), e, self.ln_weight, self.ln_bias, self.ln_eps)


class FunctionalModel(nn.Module):
    def __init__(self, ln_weight, ln_bias, ln_eps, *, tokens=197, width=128,
                 sphere_dim=64, decoder_width=256, heads=4, delta_gain=32.0):
        super().__init__()
        self.encoder = FunctionEncoder(int(ln_weight.numel()), tokens, width, sphere_dim,
                                       heads, delta_gain)
        self.observer = NativeObserver(ln_weight, ln_bias, ln_eps, sphere_dim, decoder_width)


def prediction_loss(pred, target, min_energy=1e-12):
    """Full per-image signed change supervision; no loss between distinct z's.

    Only real active queries are accepted by the episode sampler. This additional
    mask protects numerical edge cases; callers must report their count.
    """
    p, y = pred.float().flatten(-2), target.float().flatten(-2)
    energy = y.square().sum(-1)
    ok = energy > min_energy
    if not bool(ok.any()):
        raise ValueError("prediction batch has no nonzero functional targets")
    relative = ((p-y).square().sum(-1)[ok] / energy[ok]).mean()
    direction = (1-F.cosine_similarity(p[ok], y[ok], dim=-1, eps=1e-8)).mean()
    # Actual functional amplitude, not a post-LN correction. The log norm gives
    # a usable gradient when a physically tiny predicted effect has the right direction.
    log_ratio = 0.5 * (p[ok].square().sum(-1).clamp_min(1e-12).log() - energy[ok].log())
    amplitude = F.smooth_l1_loss(log_ratio, torch.zeros_like(log_ratio))
    return relative + direction + 0.25 * amplitude


def train_objective(model: FunctionalModel, ca: Observation, cb: Observation,
                    query: Observation, consistency_weight=0.05):
    # Independent image sets of the very same atom; no cross-atom labels.
    za, zb = model.encoder(ca), model.encoder(cb)
    pa = model.observer(za, query.h, query.background)
    pb = model.observer(zb, query.h, query.background)
    l_pred = 0.5 * (prediction_loss(pa, query.delta) + prediction_loss(pb, query.delta))
    l_same = (1 - (za*zb).sum(-1)).mean()
    return l_pred + consistency_weight*l_same, {
        "prediction": l_pred.detach(), "same_view_loss": l_same.detach().clamp_min(0),
        "same_view_cos": (za*zb).sum(-1).mean().detach(),
    }


@torch.no_grad()
def metrics(pred, target):
    """Per-atom metrics over full query vectors. Relative=1 is the zero baseline."""
    p, y = pred.float().flatten(1), target.float().flatten(1)
    e = y.square().sum(-1)
    if bool((e <= 1e-12).any()):
        raise ValueError("zero target in metric; invalid active-query episode")
    cos = F.cosine_similarity(p, y, dim=-1, eps=1e-8)
    return {
        "rel": (p-y).square().sum(-1) / e,
        "cos": cos,
        "optimal_positive_scale_rel": 1-cos.clamp_min(0).square(),
        "energy_ratio": p.square().sum(-1) / e,
    }
