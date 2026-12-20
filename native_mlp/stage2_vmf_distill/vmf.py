"""Overflow-free differentiable vMF on S^{d-1} and circular Spherical Sliced-Wasserstein (SSW).

Supports the V1 Spherical Neural Process:
- Overflow-free differentiable log C_d(kappa) and mean resultant length A_d(kappa)
- Exact analytic vMF-to-vMF KL divergence D_KL(vMF(mu_p, kappa_p) || vMF(mu_q, kappa_q))
- Differentiable reparameterized vMF sampler (Ulrich-Wood + 32-node Gauss-Legendre implicit
  reparameterization for d w / d kappa + singularity-free tangent projection)
- Symmetric circular Spherical Sliced-Wasserstein (SSW) distance using midpoint median

References:
- De Cao & Aziz (UAI 2018), Hyperspherical Variational Auto-Encoders (s-vae-pytorch)
- Kirchhof et al. (ICML 2023), Probabilistic Contrastive Learning
- Bonet et al. (ICLR 2023), Spherical Sliced-Wasserstein
"""
from __future__ import annotations

import math
from typing import Optional, Tuple
import numpy as np
from scipy.special import ive as scipy_ive
import torch
from torch.nn import functional as F


# Precompute 32-point Gauss-Legendre nodes & weights mapped to [0, 1] in FP64
_gl_x, _gl_w = np.polynomial.legendre.leggauss(32)
_GL32_NODES_NP = (0.5 * (_gl_x + 1.0)).astype(np.float64)
_GL32_WEIGHTS_NP = (0.5 * _gl_w).astype(np.float64)


def log_vmf_uniform_normalizer(dim: int) -> float:
    """Log surface-area reciprocal: log(1 / |S^{dim-1}|) = lgamma(d/2) - log(2) - (d/2)*log(pi)."""
    hd = 0.5 * float(dim)
    return math.lgamma(hd) - math.log(2.0) - hd * math.log(math.pi)


def vmf_mean_resultant_length(kappa: torch.Tensor, dim: int) -> torch.Tensor:
    """Exact A_d(kappa) = I_{d/2}(kappa) / I_{d/2 - 1}(kappa) using exponentially scaled ive."""
    d_f = float(dim)
    nu = 0.5 * d_f - 1.0
    k_cpu = kappa.detach().to(device='cpu', dtype=torch.float64).clamp_min(0.0).numpy()
    small = k_cpu <= 1e-4
    k_safe = np.where(small, 1.0, k_cpu)
    num = scipy_ive(nu + 1.0, k_safe)
    den = np.maximum(scipy_ive(nu, k_safe), 1e-300)
    series = (k_cpu / d_f) * (1.0 - (k_cpu * k_cpu) / (d_f * (d_f + 2.0)))
    ratio = np.where(small, series, num / den)
    return torch.from_numpy(ratio).to(device=kappa.device, dtype=kappa.dtype)


class _VMFMeanLengthFn(torch.autograd.Function):
    """Exact differentiable A_d(kappa) with analytic Bessel Riccati derivative."""

    @staticmethod
    def forward(ctx, kappa: torch.Tensor, dim: int) -> torch.Tensor:
        d_f = float(dim)
        nu = 0.5 * d_f - 1.0
        k_np = kappa.detach().to(device='cpu', dtype=torch.float64).clamp_min(0.0).numpy()
        small = k_np <= 1e-4
        k_safe = np.where(small, 1.0, k_np)
        num = scipy_ive(nu + 1.0, k_safe)
        den = np.maximum(scipy_ive(nu, k_safe), 1e-300)
        series = (k_np / d_f) * (1.0 - (k_np * k_np) / (d_f * (d_f + 2.0)))
        a_d = np.where(small, series, num / den)

        # d/dkappa A_d(kappa) = 1 - A_d(kappa)^2 - (d - 1)/kappa * A_d(kappa)
        da_small = (1.0 / d_f) - (3.0 * k_np * k_np) / (d_f * d_f * (d_f + 2.0))
        da_gen = 1.0 - a_d * a_d - ((d_f - 1.0) / k_safe) * a_d
        da_dk = np.where(small, da_small, da_gen)
        da_dk = np.maximum(da_dk, 0.0)

        ctx.save_for_backward(torch.from_numpy(da_dk))
        return torch.from_numpy(a_d).to(device=kappa.device, dtype=kappa.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (da_cpu,) = ctx.saved_tensors
        grad_k = grad_output * da_cpu.to(device=grad_output.device, dtype=grad_output.dtype)
        return grad_k, None


def vmf_mean_resultant_length_diff(kappa: torch.Tensor, dim: int) -> torch.Tensor:
    """Overflow-free differentiable A_d(kappa) on S^{dim-1}."""
    if kappa.dtype in (torch.float16, torch.bfloat16):
        return _VMFMeanLengthFn.apply(kappa.float(), int(dim))
    return _VMFMeanLengthFn.apply(kappa, int(dim))


class _LogVMFNormalizerFn(torch.autograd.Function):
    """Exact differentiable log C_d(kappa) computed in FP64 via scipy.special.ive (overflow-free)."""

    @staticmethod
    def forward(ctx, kappa: torch.Tensor, dim: int) -> torch.Tensor:
        d_f = float(dim)
        nu = 0.5 * d_f - 1.0
        log_c0 = log_vmf_uniform_normalizer(dim)
        k_np = kappa.detach().to(device='cpu', dtype=torch.float64).clamp_min(0.0).numpy()
        small = k_np <= 1e-4
        k_safe = np.where(small, 1.0, k_np)

        ive_nu = np.maximum(scipy_ive(nu, k_safe), 1e-300)
        ive_nu1 = scipy_ive(nu + 1.0, k_safe)

        # Since I_nu(k) = ive(nu, k) * exp(k), log C_d(k) = nu*log(k) - (d/2)*log(2*pi) - k - log(ive(nu, k))
        log_c_gen = nu * np.log(k_safe) - 0.5 * d_f * math.log(2.0 * math.pi) - k_safe - np.log(ive_nu)
        log_c_small = log_c0 - (k_np * k_np) / (2.0 * d_f) + (k_np ** 4) / (4.0 * d_f * d_f * (d_f + 2.0))
        out_np = np.where(small, log_c_small, log_c_gen)

        a_series = (k_np / d_f) * (1.0 - (k_np * k_np) / (d_f * (d_f + 2.0)))
        a_d = np.where(small, a_series, ive_nu1 / ive_nu)
        ctx.save_for_backward(torch.from_numpy(a_d))
        return torch.from_numpy(out_np).to(device=kappa.device, dtype=kappa.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (a_d_cpu,) = ctx.saved_tensors
        # d/dkappa log C_d(kappa) = -A_d(kappa)
        grad_k = -grad_output * a_d_cpu.to(device=grad_output.device, dtype=grad_output.dtype)
        return grad_k, None


def log_vmf_normalizer(kappa: torch.Tensor, dim: int) -> torch.Tensor:
    """Overflow-free differentiable log C_d(kappa) on S^{dim-1}."""
    if kappa.dtype in (torch.float16, torch.bfloat16):
        return _LogVMFNormalizerFn.apply(kappa.float(), int(dim))
    return _LogVMFNormalizerFn.apply(kappa, int(dim))


def vmf_log_prob(u: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """Exact log q(u | mu, kappa) = log C_d(kappa) + kappa * <mu, u> in FP32/FP64."""
    work_dt = (
        torch.float64
        if (u.dtype == torch.float64 or mu.dtype == torch.float64 or kappa.dtype == torch.float64)
        else torch.float32
    )
    u_n = F.normalize(u.to(work_dt), p=2, dim=-1, eps=1e-12)
    mu_n = F.normalize(mu.to(work_dt), p=2, dim=-1, eps=1e-12)
    k = kappa.to(work_dt).clamp_min(0.0)
    dim = int(u_n.shape[-1])
    log_c = log_vmf_normalizer(k, dim)
    dot = (u_n * mu_n).sum(dim=-1)
    return log_c + k * dot


def vmf_kl_divergence(
    mu_p: torch.Tensor,
    kappa_p: torch.Tensor,
    mu_q: torch.Tensor,
    kappa_q: torch.Tensor,
) -> torch.Tensor:
    """Exact analytic KL(vMF(mu_p, kappa_p) || vMF(mu_q, kappa_q)) on S^{d-1}.

        D_KL(p || q) = log C_d(k_p) - log C_d(k_q) + A_d(k_p) * (k_p - k_q * <mu_p, mu_q>)

    Differentiable in all four arguments (mu_p, kappa_p, mu_q, kappa_q).
    """
    work_dt = (
        torch.float64
        if any(t.dtype == torch.float64 for t in (mu_p, kappa_p, mu_q, kappa_q))
        else torch.float32
    )
    mp = F.normalize(mu_p.to(work_dt), p=2, dim=-1, eps=1e-12)
    mq = F.normalize(mu_q.to(work_dt), p=2, dim=-1, eps=1e-12)
    kp = kappa_p.to(work_dt).clamp_min(0.0)
    kq = kappa_q.to(work_dt).clamp_min(0.0)
    dim = int(mp.shape[-1])

    log_cp = log_vmf_normalizer(kp, dim)
    log_cq = log_vmf_normalizer(kq, dim)
    ap = vmf_mean_resultant_length_diff(kp, dim)
    dot = (mp * mq).sum(dim=-1)
    kl = log_cp - log_cq + ap * (kp - kq * dot)
    return kl.clamp_min(0.0)


@torch.no_grad()
def _sample_ulrich_wood_w(
    k64: torch.Tensor,
    dim: int,
    n_samples: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample radial coordinate w in (-1, 1) of shape [N, M] in FP64 via Ulrich-Wood rejection."""
    device = k64.device
    N = int(k64.shape[0])
    M = int(n_samples)
    m_f = float(dim - 1)
    alpha = 0.5 * m_f
    alpha_t = torch.tensor(alpha, device=device, dtype=torch.float64)

    b = m_f / (2.0 * k64 + torch.sqrt(4.0 * k64 * k64 + m_f * m_f))
    b = torch.where(k64 <= 1e-7, torch.ones_like(b), b)
    x0 = (1.0 - b) / (1.0 + b)
    c = k64 * x0 + m_f * torch.log((1.0 - x0 * x0).clamp_min(1e-300))

    w_out = torch.empty((N, M), device=device, dtype=torch.float64)
    uniform_mask = k64 <= 1e-7
    done = uniform_mask.unsqueeze(1).expand(N, M).clone()
    if bool(uniform_mask.any()):
        n_u = int(uniform_mask.sum().item()) * M
        g1 = torch._standard_gamma(alpha_t.expand(n_u), generator=generator)
        g2 = torch._standard_gamma(alpha_t.expand(n_u), generator=generator)
        z = g1 / (g1 + g2).clamp_min(1e-300)
        w_out[uniform_mask] = (1.0 - 2.0 * z).reshape(-1, M).clamp(-1.0 + 1e-12, 1.0 - 1e-12)

    max_iters = 256
    for _ in range(max_iters):
        if bool(done.all()):
            break
        need_rows, need_cols = torch.nonzero(~done, as_tuple=True)
        n_need = int(need_rows.numel())
        g1 = torch._standard_gamma(alpha_t.expand(n_need), generator=generator)
        g2 = torch._standard_gamma(alpha_t.expand(n_need), generator=generator)
        z = g1 / (g1 + g2).clamp_min(1e-300)
        b_r = b[need_rows]
        k_r = k64[need_rows]
        c_r = c[need_rows]
        w_cand = (1.0 - (1.0 + b_r) * z) / (1.0 - (1.0 - b_r) * z).clamp_min(1e-300)
        w_cand = w_cand.clamp(-1.0 + 1e-12, 1.0 - 1e-12)
        u_unif = torch.rand(n_need, device=device, dtype=torch.float64, generator=generator).clamp_min(1e-300)
        lhs = k_r * w_cand + m_f * torch.log((1.0 - x0[need_rows] * w_cand).clamp_min(1e-300)) - c_r
        acc = lhs >= torch.log(u_unif)
        if bool(acc.any()):
            ar = need_rows[acc]
            ac = need_cols[acc]
            w_out[ar, ac] = w_cand[acc]
            done[ar, ac] = True

    if not bool(done.all()):
        nr, nc = torch.nonzero(~done, as_tuple=True)
        w_out[nr, nc] = (1.0 - (1.0 / k64[nr].clamp_min(1.0))).clamp(-1.0 + 1e-12, 1.0 - 1e-12)
    return w_out


def _gl32_dw_dkappa(w64: torch.Tensor, k64: torch.Tensor, dim: int) -> torch.Tensor:
    """Overflow-free 32-node Gauss-Legendre implicit reparameterization derivative dw/dkappa in FP64.

    For p(w | k) proportional to exp(g(w)) with g(w) = (alpha - 1) log(1 - w^2) + k w, alpha = (d-1)/2:
        dw/dk = - int_{-1}^{w} (t - A_d(k)) exp(g(t) - g(w)) dt   (for w <= mode t*)
              = + int_{w}^{1}  (t - A_d(k)) exp(g(t) - g(w)) dt   (for w >  mode t*)
    Using the upper tail for w > t* guarantees g(t) - g(w) <= 0 everywhere (zero overflow at all k).
    """
    device = w64.device
    am1 = 0.5 * float(dim - 3)
    k_col = k64[:, None]  # [N, 1]
    a_d = vmf_mean_resultant_length(k64, dim)[:, None]  # [N, 1]

    # Exact mode t* and local Gaussian scale sigma_k
    k_safe = k_col.clamp_min(1e-12)
    t_star = k_safe / (am1 + torch.sqrt(am1 * am1 + k_safe * k_safe))
    sigma_k = (1.0 - t_star * t_star) / torch.sqrt(2.0 * max(am1, 0.5) * (1.0 + t_star * t_star))

    nodes = torch.from_numpy(_GL32_NODES_NP).to(device=device, dtype=torch.float64)    # [32]
    weights = torch.from_numpy(_GL32_WEIGHTS_NP).to(device=device, dtype=torch.float64)  # [32]

    g_w = am1 * torch.log((1.0 - w64 * w64).clamp_min(1e-300)) + k_col * w64  # [N, M]
    left_mask = w64 <= t_star

    # Left interval [a, w], a = max(-1 + eps, w - 12 * sigma_k)
    a_lo = torch.clamp(w64 - 12.0 * sigma_k, min=-1.0 + 1e-12)
    span_l = (w64 - a_lo).clamp_min(0.0)  # [N, M]
    t_l = a_lo.unsqueeze(-1) + span_l.unsqueeze(-1) * nodes  # [N, M, 32]
    g_l = am1 * torch.log((1.0 - t_l * t_l).clamp_min(1e-300)) + k_col.unsqueeze(-1) * t_l
    integrand_l = -(t_l - a_d.unsqueeze(-1)) * torch.exp((g_l - g_w.unsqueeze(-1)).clamp(max=0.0))
    dw_left = span_l * torch.sum(integrand_l * weights, dim=-1)

    # Right interval [w, b], b = min(1 - eps, w + 12 * sigma_k)
    b_hi = torch.clamp(w64 + 12.0 * sigma_k, max=1.0 - 1e-12)
    span_r = (b_hi - w64).clamp_min(0.0)
    t_r = w64.unsqueeze(-1) + span_r.unsqueeze(-1) * nodes
    g_r = am1 * torch.log((1.0 - t_r * t_r).clamp_min(1e-300)) + k_col.unsqueeze(-1) * t_r
    integrand_r = (t_r - a_d.unsqueeze(-1)) * torch.exp((g_r - g_w.unsqueeze(-1)).clamp(max=0.0))
    dw_right = span_r * torch.sum(integrand_r * weights, dim=-1)

    dw_dk = torch.where(left_mask, dw_left, dw_right)
    # Small-kappa exact analytic limit: dw/dk = (1 - w^2) / (d - 1)
    small = (k_col <= 1e-6).expand_as(w64)
    dw_small = (1.0 - w64 * w64) / float(max(dim - 1, 1))
    dw_dk = torch.where(small, dw_small, dw_dk)
    return dw_dk.clamp_min(0.0)


class _VMFRadialSampleFn(torch.autograd.Function):
    """Reparameterized Ulrich-Wood radial sample w(kappa) with GL32 implicit gradient."""

    @staticmethod
    def forward(
        ctx,
        kappa: torch.Tensor,
        dim: int,
        n_samples: int,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        k64 = kappa.detach().double().clamp_min(0.0)
        w64 = _sample_ulrich_wood_w(k64, int(dim), int(n_samples), generator=generator)
        ctx.save_for_backward(w64, k64)
        ctx.dim = int(dim)
        ctx.orig_dtype = kappa.dtype
        return w64.to(dtype=kappa.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        w64, k64 = ctx.saved_tensors
        dw_dk = _gl32_dw_dkappa(w64, k64, ctx.dim)
        grad_k64 = (grad_output.double() * dw_dk).sum(dim=-1)
        return grad_k64.to(dtype=ctx.orig_dtype), None, None, None


def vmf_rsample(
    mu: torch.Tensor,
    kappa: torch.Tensor,
    n_samples: int = 2,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Differentiable reparameterized sampler for vMF(mu, kappa) on S^{d-1}.

    Args:
        mu:    [N, d] mean direction (normalized internally with gradients)
        kappa: [N]    concentration >= 0
        n_samples: M Monte Carlo samples per distribution
    Returns:
        samples: [N, M, d] unit vectors on S^{d-1}, differentiable wrt both mu and kappa
    """
    work_dt = torch.float64 if (mu.dtype == torch.float64 or kappa.dtype == torch.float64) else torch.float32
    mu_n = F.normalize(mu.to(work_dt), p=2, dim=-1, eps=1e-12)
    k = kappa.to(work_dt).clamp_min(0.0)
    N, d = int(mu_n.shape[0]), int(mu_n.shape[1])
    M = int(n_samples)

    # Radial coordinate w [N, M] with implicit reparameterization gradient wrt kappa
    w = _VMFRadialSampleFn.apply(k, d, M, generator)  # [N, M]

    # Singularity-free, chart-free tangent projection orthogonal to mu
    eps = torch.randn((N, M, d), device=mu_n.device, dtype=work_dt, generator=generator)
    proj_mu = (eps * mu_n.unsqueeze(1)).sum(dim=-1, keepdim=True)
    eps_perp = eps - proj_mu * mu_n.unsqueeze(1)
    v_perp = F.normalize(eps_perp, p=2, dim=-1, eps=1e-12)

    w_u = w.unsqueeze(-1)
    rad = torch.sqrt((1.0 - w_u * w_u).clamp_min(1e-12))
    z = w_u * mu_n.unsqueeze(1) + rad * v_perp
    return F.normalize(z, p=2, dim=-1, eps=1e-12)


def _householder_apply(e1_vecs: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Reflect vectors `e1_vecs` [..., M, d] so that e_1 = (1, 0, ..., 0) maps to unit `mu` [..., d]."""
    e1 = torch.zeros_like(mu)
    e1[..., 0] = 1.0
    u = e1 - mu
    u_norm = u.norm(dim=-1, keepdim=True)
    u_unit = torch.where(u_norm > 1e-7, u / u_norm.clamp_min(1e-7), torch.zeros_like(u))
    proj = torch.einsum('...md,...d->...m', e1_vecs, u_unit)
    out = e1_vecs - 2.0 * proj.unsqueeze(-1) * u_unit.unsqueeze(-2)
    same = (u_norm <= 1e-7).unsqueeze(-2)
    out = torch.where(same, e1_vecs, out)
    return F.normalize(out, p=2, dim=-1, eps=1e-12)


@torch.no_grad()
def vmf_sample(
    mu: torch.Tensor,
    kappa: torch.Tensor,
    n_samples: int,
    seed: int = 42,
) -> torch.Tensor:
    """Exact no-grad Ulrich-Wood rejection sampler for vMF(mu, kappa) on S^{d-1}."""
    device = mu.device
    mu_f = F.normalize(mu.detach().float(), p=2, dim=-1, eps=1e-12)
    k_f = kappa.detach().float().clamp_min(0.0)
    N, d = int(mu_f.shape[0]), int(mu_f.shape[1])
    M = int(n_samples)
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))

    w_out = _sample_ulrich_wood_w(k_f.double(), d, M, generator=g)
    v = torch.randn((N, M, d - 1), device=device, dtype=torch.float32, generator=g)
    v = F.normalize(v, p=2, dim=-1, eps=1e-12)
    w_f = w_out.float().unsqueeze(-1)
    sqrt_term = torch.sqrt((1.0 - w_f * w_f).clamp_min(0.0))
    x_e1 = torch.cat([w_f, sqrt_term * v], dim=-1)
    samples = _householder_apply(x_e1, mu_f)

    uniform_mask = k_f <= 1e-7
    if bool(uniform_mask.any()):
        u_iso = torch.randn((int(uniform_mask.sum()), M, d), device=device, dtype=torch.float32, generator=g)
        samples[uniform_mask] = F.normalize(u_iso, p=2, dim=-1, eps=1e-12)
    return samples


def _midpoint_median_last(x: torch.Tensor) -> torch.Tensor:
    """Exact symmetric midpoint median along last dim (fixes PyTorch lower-median asymmetry for even M)."""
    M = int(x.shape[-1])
    xs = torch.sort(x, dim=-1).values
    mid = M // 2
    if M % 2 == 1:
        return xs[..., mid:mid + 1]
    return 0.5 * (xs[..., mid - 1:mid] + xs[..., mid:mid + 1])


@torch.no_grad()
def ssw_preproject(
    samples: torch.Tensor,
    n_projections: int = 256,
    seed: int = 2026,
) -> torch.Tensor:
    """Project spherical point clouds [N, M, d] onto L random great circles, returning sorted angles in [0, 1)."""
    N, M, d = int(samples.shape[0]), int(samples.shape[1]), int(samples.shape[2])
    device = samples.device
    g = torch.Generator(device='cpu')
    g.manual_seed(int(seed))
    raw = torch.randn((n_projections, d, 2), generator=g, dtype=torch.float32)
    Q, _ = torch.linalg.qr(raw)
    U_proj = Q[:, :, 0].to(device).contiguous()
    V_proj = Q[:, :, 1].to(device).contiguous()

    out = torch.empty((N, n_projections, M), device=device, dtype=torch.float32)
    chunk = max(1, min(N, 64))
    inv_2pi = 1.0 / (2.0 * math.pi)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        X = samples[s0:s1].float()
        pu = torch.einsum('cmd,ld->clm', X, U_proj)
        pv = torch.einsum('cmd,ld->clm', X, V_proj)
        angles = torch.remainder(torch.atan2(pv, pu) * inv_2pi, 1.0)
        out[s0:s1] = torch.sort(angles, dim=-1).values
    return out


@torch.no_grad()
def ssw_distance_pairs(
    theta_a: torch.Tensor,
    theta_b: torch.Tensor,
) -> torch.Tensor:
    """Exact symmetric circular 1D Wasserstein-1 on S^1 between paired sorted projections [B, L, M]."""
    diff = theta_a - theta_b
    shift = _midpoint_median_last(diff)
    circ = torch.remainder(diff - shift + 0.5, 1.0) - 0.5
    return (2.0 * math.pi) * circ.abs().mean(dim=(-2, -1))


@torch.no_grad()
def ssw_distance_matrix(
    theta_a: torch.Tensor,
    theta_b: torch.Tensor,
    row_chunk: int = 8,
    col_chunk: int = 64,
) -> torch.Tensor:
    """Full symmetric pairwise SSW matrix [Na, Nb] computed cleanly in chunks."""
    Na, Nb = int(theta_a.shape[0]), int(theta_b.shape[0])
    out = torch.empty((Na, Nb), device=theta_a.device, dtype=torch.float32)
    for i0 in range(0, Na, row_chunk):
        i1 = min(Na, i0 + row_chunk)
        ta = theta_a[i0:i1]
        for j0 in range(0, Nb, col_chunk):
            j1 = min(Nb, j0 + col_chunk)
            tb = theta_b[j0:j1]
            diff = ta[:, None, :, :] - tb[None, :, :, :]
            shift = _midpoint_median_last(diff)
            circ = torch.remainder(diff - shift + 0.5, 1.0) - 0.5
            out[i0:i1, j0:j1] = (2.0 * math.pi) * circ.abs().mean(dim=(-2, -1))
    return out


@torch.no_grad()
def analytic_vmf_proxy_matrix(
    mu: torch.Tensor,
    kappa: torch.Tensor,
) -> torch.Tensor:
    """Analytic candidate proxy distance using BOTH mean direction mu and concentration kappa."""
    mu_n = F.normalize(mu.detach().float(), p=2, dim=-1, eps=1e-12)
    d = int(mu_n.shape[-1])
    cos_m = (mu_n @ mu_n.T).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang = torch.acos(cos_m)
    inv_sqrt_k = kappa.detach().float().clamp_min(1e-3).rsqrt()
    spread_diff = math.sqrt(float(max(d - 1, 1))) * (inv_sqrt_k[:, None] - inv_sqrt_k[None, :]).abs()
    return ang + spread_diff


@torch.no_grad()
def two_stage_ssw_neighbors(
    mu: torch.Tensor,
    kappa: torch.Tensor,
    *,
    cand_k: int = 32,
    n_samples: int = 128,
    n_projections: int = 256,
    seed: int = 2026,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-stage retrieval: analytic (mu, kappa) Top-cand_k -> exact circular SSW reranking."""
    N = int(mu.shape[0])
    k_eff = min(int(cand_k), max(N - 1, 1))
    proxy = analytic_vmf_proxy_matrix(mu, kappa)
    proxy.fill_diagonal_(1e9)
    cand_idx = torch.topk(proxy, k=k_eff, dim=1, largest=False).indices

    samples = vmf_sample(mu, kappa, n_samples=n_samples, seed=seed)
    theta = ssw_preproject(samples, n_projections=n_projections, seed=seed + 1)

    cand_ssw = torch.empty((N, k_eff), device=mu.device, dtype=torch.float32)
    chunk = 16
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        ti = theta[i0:i1]
        ci = cand_idx[i0:i1]
        for j_pos in range(k_eff):
            tj = theta.index_select(0, ci[:, j_pos])
            cand_ssw[i0:i1, j_pos] = ssw_distance_pairs(ti, tj)

    order = torch.argsort(cand_ssw, dim=1)
    top_idx = torch.gather(cand_idx, 1, order)
    top_ssw_dists = torch.gather(cand_ssw, 1, order)
    return theta, top_idx, top_ssw_dists


@torch.no_grad()
def audit_candidate_filter_recall(
    mu: torch.Tensor,
    kappa: torch.Tensor,
    theta: torch.Tensor,
    *,
    audit_n: int = 256,
    cand_k: int = 32,
    seed: int = 123,
) -> dict:
    """Compare Two-Stage Top-cand_k analytic candidates vs brute-force SSW (overall & wide low-kappa)."""
    N = int(mu.shape[0])
    n_sub = min(int(audit_n), N)
    rng = np.random.default_rng(seed)
    sub_idx = torch.from_numpy(np.sort(rng.choice(N, size=n_sub, replace=False))).to(mu.device)
    mu_s = mu.index_select(0, sub_idx)
    k_s = kappa.index_select(0, sub_idx)
    th_s = theta.index_select(0, sub_idx)

    proxy = analytic_vmf_proxy_matrix(mu_s, k_s)
    proxy.fill_diagonal_(1e9)
    cand_k_eff = min(int(cand_k), max(n_sub - 1, 1))
    cand_ids = torch.topk(proxy, k=cand_k_eff, dim=1, largest=False).indices.cpu().numpy()

    ssw_full = ssw_distance_matrix(th_s, th_s, row_chunk=8, col_chunk=64)
    ssw_full.fill_diagonal_(1e9)
    true_ord = torch.argsort(ssw_full, dim=1).cpu().numpy()

    k_np = k_s.cpu().numpy()
    q25 = float(np.quantile(k_np, 0.25))
    wide_mask = k_np <= q25

    def _stats(mask_arr):
        idxs = np.nonzero(mask_arr)[0]
        if len(idxs) == 0:
            return {'n': 0}
        out = {'n': int(len(idxs))}
        for topk in (1, 5, 10):
            tk = min(topk, n_sub - 1)
            hits = []
            for i in idxs:
                cset = set(cand_ids[i].tolist())
                tset = set(true_ord[i, :tk].tolist())
                hits.append(len(cset & tset) / float(tk))
            out[f'recall_top{topk}_in_cand{cand_k_eff}'] = float(np.mean(hits))
        return out

    return {
        'audit_subset_n': n_sub,
        'cand_k': cand_k_eff,
        'kappa_q25_wide_threshold': q25,
        'overall': _stats(np.ones(n_sub, dtype=bool)),
        'wide_low_kappa_bottom25pct': _stats(wide_mask),
    }
