"""Lorentz-64D manifold operations, closed-form centroid, and LeJEPA tangent SIGReg."""
from __future__ import annotations

import math
import torch
from ..stage2_jepa.model import (
    lorentz_exp_origin,
    lorentz_inner,
    lorentz_log_origin as _lorentz_log_origin,
)


def smooth_exp(v: torch.Tensor, curvature: float = 1.0, max_norm: float = 5.5) -> torch.Tensor:
    norm = v.square().sum(dim=-1, keepdim=True).add(1e-12).sqrt()
    bounded = v * (max_norm * (norm / max_norm).tanh() / norm)
    return lorentz_exp_origin(bounded, c=curvature, max_norm=max_norm)


def lorentz_log_origin(z: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    return _lorentz_log_origin(z, c=curvature, eps=eps)


def lorentz_distance(x: torch.Tensor, y: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Elementwise or broadcast Lorentz geodesic distance (float64 safe)."""
    xd, yd = x.double(), y.double()
    alpha = -curvature * lorentz_inner(xd, yd)
    return (alpha.clamp_min(1.0 + 1e-7).acosh() / math.sqrt(curvature)).to(x.dtype)


def lorentz_squared_distance(x: torch.Tensor, y: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    return lorentz_distance(x, y, curvature=curvature).square()


def lorentz_pairwise_distance(x: torch.Tensor, y: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Pairwise [N, M] Lorentz geodesic distance between x [N, L+1] and y [M, L+1]."""
    xd, yd = x.double(), y.double()
    alpha = curvature * (xd[:, :1] @ yd[:, :1].T - xd[:, 1:] @ yd[:, 1:].T)
    return (alpha.clamp_min(1.0 + 1e-7).acosh() / math.sqrt(curvature)).to(x.dtype)


def lorentz_centroid(
    z: torch.Tensor,
    weights: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    curvature: float = 1.0,
) -> torch.Tensor:
    """Closed-form Lorentz/hyperboloid centroid over dim -2 of z [..., N, L+1]."""
    if weights is None:
        w = torch.ones(z.shape[:-1], device=z.device, dtype=torch.float64)
    else:
        w = weights.double().clamp_min(0.0)
    if mask is not None:
        w = torch.where(mask.bool(), w, torch.zeros_like(w))
    w_sum = w.sum(dim=-1, keepdim=True)
    if bool((w_sum <= 1e-12).any()):
        # Safe fallback to origin for fully masked entries.
        safe_mask = (w_sum <= 1e-12).squeeze(-1)
        w = w / w_sum.clamp_min(1e-12)
        m = (w[..., None] * z.double()).sum(dim=-2)
        origin = torch.zeros_like(m)
        origin[..., 0] = 1.0 / math.sqrt(curvature)
        m = torch.where(safe_mask[..., None], origin, m)
    else:
        w = w / w_sum
        m = (w[..., None] * z.double()).sum(dim=-2)
    neg_sq = (-curvature * lorentz_inner(m, m)).clamp_min(1.0 + 1e-7)
    return (m / neg_sq.sqrt()[..., None]).to(z.dtype)


def tangent_sigreg_loss(
    z: torch.Tensor,
    curvature: float = 1.0,
    target_std: float = 0.45,
    num_slices: int = 128,
    num_freqs: int = 16,
) -> torch.Tensor:
    """LeJEPA Epps-Pulley Sketched Isotropic Gaussian Regularizer on Log_o(z) / target_std."""
    u = lorentz_log_origin(z, curvature=curvature).float() / float(target_std)
    if u.ndim != 2 or u.shape[0] < 2:
        return u.new_zeros(())
    d = u.shape[-1]
    dirs = torch.randn(d, num_slices, device=u.device, dtype=u.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-12)
    s = u @ dirs  # [B, S]
    t = torch.linspace(0.2, 3.0, num_freqs, device=u.device, dtype=u.dtype)
    target_cf = (-0.5 * t.square()).exp()  # [F]
    phase = s[..., None] * t[None, None, :]  # [B, S, F]
    re_err = (phase.cos().mean(dim=0) - target_cf[None, :]).square()
    im_err = phase.sin().mean(dim=0).square()
    return ((re_err + im_err) * target_cf[None, :]).mean()
