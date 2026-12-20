"""Lorentz-64D manifold operations, closed-form centroid, tangent VICReg & SIGReg."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F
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


def project_role_subspace(
    z: torch.Tensor,
    role: str,
    curvature: float = 1.0,
    max_norm: float = 5.5,
) -> torch.Tensor:
    """Project a single persistent Lorentz coordinate z in L^L onto its directed role subspace.

    - role == 'full': returns z unchanged.
    - role == 'read': pi_in(z) lifts tangent slice xi[..., :L//2] zero-padded to L^L.
    - role == 'write': pi_out(z) lifts tangent slice xi[..., L//2:] zero-padded to L^L.
    """
    if role == 'full':
        return z
    xi = lorentz_log_origin(z, curvature=curvature)
    l_dim = xi.shape[-1]
    q = l_dim // 2
    if role == 'read':
        sub = xi[..., :q]
    elif role == 'write':
        sub = xi[..., q:]
    else:
        raise ValueError(f"Unknown role subspace: {role!r}; expected 'full', 'read', or 'write'")
    sub_pad = F.pad(sub, (0, l_dim - sub.shape[-1]))
    return lorentz_exp_origin(sub_pad, c=curvature, max_norm=max_norm)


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


def _vicreg_var_cov(
    x: torch.Tensor,
    target_std: float,
    cov_scale: float = 0.08,
    center_scale: float = 0.25,
    eps: float = 1e-4,
):
    u = x / max(float(target_std), 1e-3)
    um = u.mean(dim=0, keepdim=True)
    center_loss = um.square().mean()
    uc = u - um
    std = (uc.square().mean(dim=0) + float(eps)).sqrt()
    var_loss = F.relu(1.0 - std).mean()
    n = max(u.shape[0] - 1, 1)
    cov = (uc.T @ uc) / float(n)
    off = cov - torch.diag(cov.diag())
    cov_loss = off.square().sum() / float(u.shape[-1])
    return var_loss, float(cov_scale) * cov_loss, float(center_scale) * center_loss


def tangent_vicreg_loss(
    z: torch.Tensor,
    curvature: float = 1.0,
    std_target: float = 0.20,
    within_std_target: float = 0.08,
    group_size: int = 8,
    cov_scale: float = 0.08,
    center_scale: float = 0.25,
    eps: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Unit-rescaled VICReg variance + covariance + origin centering in Lorentz tangent space.

    Rescales X by 1/std_target before computing Cov so off-diagonal correlation
    penalties stay strong at any hyperbolic target scale (preventing rank-1 radial drift).
    When batch size is a multiple of group_size (>= 2 groups), also applies a pooled
    within-context-centered variance/covariance term.
    """
    x = lorentz_log_origin(z, curvature=curvature).float()
    if x.ndim != 2 or x.shape[0] < 2:
        zero = x.new_zeros(())
        return {'loss': zero, 'var_loss': zero, 'cov_loss': zero, 'center_loss': zero}
    g_var, g_cov, g_cen = _vicreg_var_cov(
        x, std_target, cov_scale=cov_scale, center_scale=center_scale, eps=eps
    )
    if group_size > 1 and x.shape[0] >= 2 * group_size and x.shape[0] % group_size == 0:
        xg = x.reshape(-1, int(group_size), x.shape[-1])
        xw = (xg - xg.mean(dim=1, keepdim=True)).reshape(-1, x.shape[-1])
        w_var, w_cov, _ = _vicreg_var_cov(
            xw, within_std_target, cov_scale=cov_scale, center_scale=0.0, eps=eps
        )
        var_total = g_var + 0.5 * w_var
        cov_total = g_cov + 0.5 * w_cov
    else:
        var_total, cov_total = g_var, g_cov
    return {
        'loss': var_total + cov_total + g_cen,
        'var_loss': var_total,
        'cov_loss': cov_total,
        'center_loss': g_cen,
    }
