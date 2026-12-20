"""Overflow-free differentiable vMF on S^{d-1} and exact circular Spherical Sliced-Wasserstein (SSW).

Mathematical Contract Alignments:
- Exact CDF-based circular 1D Wasserstein-1 on S^1 (fixes legacy median-shift bug).
- Instrumented Ulrich-Wood rejection sampling (`reset_vmf_sampler_stats` / `get_vmf_sampler_stats`,
  `max_iters=1024`, `strict_no_fallback=True` raising instead of silently filling `1 - 1/k`).
- Exact full-matrix symmetric SSW neighbor retrieval (`exact_ssw_neighbors`): NO Gaussian
  `1/sqrt(kappa)` spread proxy used as candidate pre-filter!
- Full-N (1024-candidate) recall audit for the deprecated Gaussian proxy.
- `verify_vmf_moments_and_gradients()`: higher-order moment checks + strict `< 5%` relative-error
  pathwise gradient checks on both `d/dkappa` and `d/dmu`.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.special import ive as scipy_ive
import torch
from torch.nn import functional as F


# Precompute 32-point Gauss-Legendre nodes & weights mapped to [0, 1] in FP64
_gl_x, _gl_w = np.polynomial.legendre.leggauss(32)
_GL32_NODES_NP = (0.5 * (_gl_x + 1.0)).astype(np.float64)
_GL32_WEIGHTS_NP = (0.5 * _gl_w).astype(np.float64)

# Ulrich-Wood rejection sampler telemetry
_VMF_SAMPLER_STATS: Dict[str, int] = {
    'total_calls': 0,
    'total_samples': 0,
    'max_iters_used': 0,
    'fallback_count': 0,
}


def reset_vmf_sampler_stats() -> None:
    _VMF_SAMPLER_STATS['total_calls'] = 0
    _VMF_SAMPLER_STATS['total_samples'] = 0
    _VMF_SAMPLER_STATS['max_iters_used'] = 0
    _VMF_SAMPLER_STATS['fallback_count'] = 0


def get_vmf_sampler_stats() -> Dict[str, int]:
    return dict(_VMF_SAMPLER_STATS)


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
    """Exact analytic KL(vMF(mu_p, kappa_p) || vMF(mu_q, kappa_q)) on S^{d-1}."""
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
    max_iters: int = 1024,
    strict_no_fallback: bool = True,
) -> torch.Tensor:
    """Sample radial coordinate w in (-1, 1) of shape [N, M] in FP64 via Ulrich-Wood rejection.

    Instrumented with `_VMF_SAMPLER_STATS` and raises RuntimeError on any unaccepted sample
    when `strict_no_fallback=True` (no silent approximate fallback).
    """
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

    iters_used = 0
    for it in range(1, int(max_iters) + 1):
        if bool(done.all()):
            break
        iters_used = it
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

    _VMF_SAMPLER_STATS['total_calls'] += 1
    _VMF_SAMPLER_STATS['total_samples'] += N * M
    if iters_used > _VMF_SAMPLER_STATS['max_iters_used']:
        _VMF_SAMPLER_STATS['max_iters_used'] = iters_used

    if not bool(done.all()):
        n_fb = int((~done).sum().item())
        _VMF_SAMPLER_STATS['fallback_count'] += n_fb
        if strict_no_fallback:
            raise RuntimeError(
                f'Ulrich-Wood rejection sampling failed to accept {n_fb}/{N * M} samples '
                f'after max_iters={max_iters} (k_min={float(k64.min()):.3f}, k_max={float(k64.max()):.3f})'
            )
        nr, nc = torch.nonzero(~done, as_tuple=True)
        w_out[nr, nc] = (1.0 - (1.0 / k64[nr].clamp_min(1.0))).clamp(-1.0 + 1e-12, 1.0 - 1e-12)
    return w_out


def _gl32_dw_dkappa(w64: torch.Tensor, k64: torch.Tensor, dim: int) -> torch.Tensor:
    """Overflow-free 32-node Gauss-Legendre implicit reparameterization derivative dw/dkappa in FP64."""
    device = w64.device
    am1 = 0.5 * float(dim - 3)
    k_col = k64[:, None]
    a_d = vmf_mean_resultant_length(k64, dim)[:, None]

    k_safe = k_col.clamp_min(1e-12)
    t_star = k_safe / (am1 + torch.sqrt(am1 * am1 + k_safe * k_safe))
    sigma_k = (1.0 - t_star * t_star) / torch.sqrt(2.0 * max(am1, 0.5) * (1.0 + t_star * t_star))

    nodes = torch.from_numpy(_GL32_NODES_NP).to(device=device, dtype=torch.float64)
    weights = torch.from_numpy(_GL32_WEIGHTS_NP).to(device=device, dtype=torch.float64)

    g_w = am1 * torch.log((1.0 - w64 * w64).clamp_min(1e-300)) + k_col * w64
    left_mask = w64 <= t_star

    a_lo = torch.clamp(w64 - 12.0 * sigma_k, min=-1.0 + 1e-12)
    span_l = (w64 - a_lo).clamp_min(0.0)
    t_l = a_lo.unsqueeze(-1) + span_l.unsqueeze(-1) * nodes
    g_l = am1 * torch.log((1.0 - t_l * t_l).clamp_min(1e-300)) + k_col.unsqueeze(-1) * t_l
    integrand_l = -(t_l - a_d.unsqueeze(-1)) * torch.exp((g_l - g_w.unsqueeze(-1)).clamp(max=0.0))
    dw_left = span_l * torch.sum(integrand_l * weights, dim=-1)

    b_hi = torch.clamp(w64 + 12.0 * sigma_k, max=1.0 - 1e-12)
    span_r = (b_hi - w64).clamp_min(0.0)
    t_r = w64.unsqueeze(-1) + span_r.unsqueeze(-1) * nodes
    g_r = am1 * torch.log((1.0 - t_r * t_r).clamp_min(1e-300)) + k_col.unsqueeze(-1) * t_r
    integrand_r = (t_r - a_d.unsqueeze(-1)) * torch.exp((g_r - g_w.unsqueeze(-1)).clamp(max=0.0))
    dw_right = span_r * torch.sum(integrand_r * weights, dim=-1)

    dw_dk = torch.where(left_mask, dw_left, dw_right)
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
    """Differentiable reparameterized sampler for vMF(mu, kappa) on S^{d-1}."""
    work_dt = torch.float64 if (mu.dtype == torch.float64 or kappa.dtype == torch.float64) else torch.float32
    mu_n = F.normalize(mu.to(work_dt), p=2, dim=-1, eps=1e-12)
    k = kappa.to(work_dt).clamp_min(0.0)
    N, d = int(mu_n.shape[0]), int(mu_n.shape[1])
    M = int(n_samples)

    w = _VMFRadialSampleFn.apply(k, d, M, generator)

    eps = torch.randn((N, M, d), device=mu_n.device, dtype=work_dt, generator=generator)
    proj_mu = (eps * mu_n.unsqueeze(1)).sum(dim=-1, keepdim=True)
    eps_perp = eps - proj_mu * mu_n.unsqueeze(1)
    v_perp = F.normalize(eps_perp, p=2, dim=-1, eps=1e-12)

    w_u = w.unsqueeze(-1)
    rad = torch.sqrt((1.0 - w_u * w_u).clamp_min(1e-12))
    z = w_u * mu_n.unsqueeze(1) + rad * v_perp
    return F.normalize(z, p=2, dim=-1, eps=1e-12)


def _householder_apply(e1_vecs: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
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
    """Project spherical point clouds [N, M, d] onto L random great circles, sorted angles in [0, 1)."""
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


def _legacy_buggy_median_shift_w1(theta_a: torch.Tensor, theta_b: torch.Tensor) -> torch.Tensor:
    """BUGGY e95a7ce implementation kept ONLY for side-by-side counterexample regression reporting."""
    diff = theta_a - theta_b
    shift = _midpoint_median_last(diff)
    circ = torch.remainder(diff - shift + 0.5, 1.0) - 0.5
    return (2.0 * math.pi) * circ.abs().mean(dim=-1)


@torch.no_grad()
def _exact_circular_w1_unit(xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
    """Exact circular 1D Wasserstein-1 distance on S^1 (radians in [0, pi]) for angles in [0, 1)."""
    M = int(xa.shape[-1])
    inv_m = 1.0 / float(M)
    xy = torch.cat([xa, xb], dim=-1)
    steps = torch.cat([
        torch.full_like(xa, inv_m),
        torch.full_like(xb, -inv_m),
    ], dim=-1)
    xy_s, perm = torch.sort(xy, dim=-1)
    st_s = torch.gather(steps, -1, perm)
    h = torch.cumsum(st_s, dim=-1)
    w = torch.cat([
        xy_s[..., 1:] - xy_s[..., :-1],
        xy_s[..., :1] + 1.0 - xy_s[..., -1:],
    ], dim=-1).clamp_min(0.0)

    h_s, h_ord = torch.sort(h, dim=-1)
    w_s = torch.gather(w, -1, h_ord)
    cw = torch.cumsum(w_s, dim=-1)
    cw = cw / cw[..., -1:].clamp_min(1e-12)
    idx_lo = (cw >= 0.5 - 1e-7).to(torch.int64).argmax(dim=-1, keepdim=True)
    idx_hi = (cw > 0.5 + 1e-7).to(torch.int64).argmax(dim=-1, keepdim=True)
    alpha = 0.5 * (torch.gather(h_s, -1, idx_lo) + torch.gather(h_s, -1, idx_hi))
    return (2.0 * math.pi) * (w_s * (h_s - alpha).abs()).sum(dim=-1)


@torch.no_grad()
def ssw_distance_pairs(
    theta_a: torch.Tensor,
    theta_b: torch.Tensor,
) -> torch.Tensor:
    """Exact symmetric circular Spherical Sliced-Wasserstein-1 between paired projections [B, L, M]."""
    w1_per_proj = _exact_circular_w1_unit(theta_a.float(), theta_b.float())
    return w1_per_proj.mean(dim=-1)


@torch.no_grad()
def ssw_distance_matrix(
    theta_a: torch.Tensor,
    theta_b: torch.Tensor,
    row_chunk: int = 4,
    col_chunk: int = 16,
) -> torch.Tensor:
    """Full pairwise exact circular SSW matrix [Na, Nb] computed cleanly in chunks."""
    Na, Nb = int(theta_a.shape[0]), int(theta_b.shape[0])
    out = torch.empty((Na, Nb), device=theta_a.device, dtype=torch.float32)
    for i0 in range(0, Na, row_chunk):
        i1 = min(Na, i0 + row_chunk)
        ta = theta_a[i0:i1].float()
        for j0 in range(0, Nb, col_chunk):
            j1 = min(Nb, j0 + col_chunk)
            tb = theta_b[j0:j1].float()
            w1 = _exact_circular_w1_unit(
                ta[:, None, :, :].expand(-1, j1 - j0, -1, -1),
                tb[None, :, :, :].expand(i1 - i0, -1, -1, -1),
            )
            out[i0:i1, j0:j1] = w1.mean(dim=-1)
    return out


@torch.no_grad()
def exact_ssw_distance_matrix_symmetric(
    theta: torch.Tensor,
    row_chunk: int = 4,
    col_chunk: int = 16,
) -> torch.Tensor:
    """Exact [N, N] symmetric circular SSW matrix computing upper-triangular blocks only."""
    N = int(theta.shape[0])
    out = torch.empty((N, N), device=theta.device, dtype=torch.float32)
    for i0 in range(0, N, row_chunk):
        i1 = min(N, i0 + row_chunk)
        ta = theta[i0:i1].float()
        for j0 in range(i0, N, col_chunk):
            j1 = min(N, j0 + col_chunk)
            tb = theta[j0:j1].float()
            w1 = _exact_circular_w1_unit(
                ta[:, None, :, :].expand(-1, j1 - j0, -1, -1),
                tb[None, :, :, :].expand(i1 - i0, -1, -1, -1),
            )
            blk = w1.mean(dim=-1)
            out[i0:i1, j0:j1] = blk
            if j0 != i0:
                out[j0:j1, i0:i1] = blk.T
            else:
                out[j0:j1, i0:i1] = blk.T
    out = 0.5 * (out + out.T)
    out.fill_diagonal_(0.0)
    return out


@torch.no_grad()
def exact_ssw_neighbors(
    mu: torch.Tensor,
    kappa: torch.Tensor,
    *,
    top_k: int = 32,
    n_samples: int = 128,
    n_projections: int = 256,
    row_chunk: int = 8,
    col_chunk: int = 32,
    seed: int = 2026,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact full-matrix symmetric circular SSW neighbor retrieval (ZERO Gaussian proxy pre-filter)."""
    N = int(mu.shape[0])
    k_eff = min(int(top_k), max(N - 1, 1))
    samples = vmf_sample(mu, kappa, n_samples=n_samples, seed=seed)
    theta = ssw_preproject(samples, n_projections=n_projections, seed=seed + 1)
    # 8 x 32 blocks of 256 x 256 floats (~67 MB per block on 32 GB GPU)
    rc = 8 if (mu.device.type == 'cuda' and n_projections >= 256 and n_samples >= 128) else row_chunk
    D_ssw = exact_ssw_distance_matrix_symmetric(theta, row_chunk=rc, col_chunk=col_chunk)
    D_search = D_ssw.clone()
    D_search.fill_diagonal_(1e9)
    top_dists, top_idx = torch.topk(D_search, k=k_eff, dim=1, largest=False)
    return theta, D_ssw, top_idx, top_dists


@torch.no_grad()
def _deprecated_gaussian_spread_proxy_matrix(
    mu_a: torch.Tensor,
    kappa_a: torch.Tensor,
    mu_b: Optional[torch.Tensor] = None,
    kappa_b: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """DEPRECATED e95a7ce high-kappa Gaussian spread proxy kept ONLY for audit comparison."""
    ma = F.normalize(mu_a.detach().float(), p=2, dim=-1, eps=1e-12)
    mb = ma if mu_b is None else F.normalize(mu_b.detach().float(), p=2, dim=-1, eps=1e-12)
    ka = kappa_a.detach().float().clamp_min(1e-3).rsqrt()
    kb = ka if kappa_b is None else kappa_b.detach().float().clamp_min(1e-3).rsqrt()
    d = int(ma.shape[-1])
    cos_m = (ma @ mb.T).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang = torch.acos(cos_m)
    spread_diff = math.sqrt(float(max(d - 1, 1))) * (ka[:, None] - kb[None, :]).abs()
    return ang + spread_diff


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
    """Audit the deprecated Gaussian proxy against FULL-N (all 1024) exact circular SSW candidates."""
    N = int(mu.shape[0])
    n_sub = min(int(audit_n), N)
    rng = np.random.default_rng(seed)
    sub_idx_np = np.sort(rng.choice(N, size=n_sub, replace=False))
    sub_idx = torch.from_numpy(sub_idx_np).to(mu.device)
    mu_s = mu.index_select(0, sub_idx)
    k_s = kappa.index_select(0, sub_idx)
    th_s = theta.index_select(0, sub_idx)

    # Search against ALL N candidates (NOT inside the 256 subset!)
    proxy_full = _deprecated_gaussian_spread_proxy_matrix(mu_s, k_s, mu, kappa)
    row_ar = torch.arange(n_sub, device=mu.device)
    proxy_full[row_ar, sub_idx] = 1e9
    cand_k_eff = min(int(cand_k), max(N - 1, 1))
    cand_ids = torch.topk(proxy_full, k=cand_k_eff, dim=1, largest=False).indices.cpu().numpy()

    ssw_full = ssw_distance_matrix(th_s, theta, row_chunk=4, col_chunk=16)
    ssw_full[row_ar, sub_idx] = 1e9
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
            tk = min(topk, N - 1)
            hits = []
            for i in idxs:
                cset = set(cand_ids[i].tolist())
                tset = set(true_ord[i, :tk].tolist())
                hits.append(len(cset & tset) / float(tk))
            out[f'recall_top{topk}_in_cand{cand_k_eff}'] = round(float(np.mean(hits)), 4)
        return out

    return {
        'audit_queries_n': n_sub,
        'full_candidate_pool_n': N,
        'cand_k': cand_k_eff,
        'random_baseline_recall': round(float(cand_k_eff) / float(max(N - 1, 1)), 4),
        'kappa_q25_wide_threshold': round(q25, 3),
        'overall': _stats(np.ones(n_sub, dtype=bool)),
        'wide_low_kappa_bottom25pct': _stats(wide_mask),
    }


@torch.no_grad()
def run_circular_w1_counterexample_tests() -> dict:
    """Exact unit tests proving CDF circular W1 fixes e95a7ce bug + monotonicity across angles."""
    g = torch.Generator(device='cpu')
    g.manual_seed(2026)

    def _check(name: str, xa: torch.Tensor, xb: torch.Tensor, expected_rad: float, tol: float) -> dict:
        xa_s = torch.sort(torch.remainder(xa, 1.0), dim=-1).values
        xb_s = torch.sort(torch.remainder(xb, 1.0), dim=-1).values
        exact = float(_exact_circular_w1_unit(xa_s, xb_s).item())
        exact_rev = float(_exact_circular_w1_unit(xb_s, xa_s).item())
        buggy = float(_legacy_buggy_median_shift_w1(xa_s, xb_s).item())
        assert abs(exact - expected_rad) < tol, f'{name} mismatch: got={exact:.6f}, expected={expected_rad:.6f}'
        assert abs(exact - exact_rev) < 1e-5, f'{name} asymmetry: {exact:.6f} vs {exact_rev:.6f}'
        return {
            'expected_rad': round(expected_rad, 6),
            'fixed_exact_w1_rad': round(exact, 6),
            'abs_err_rad': round(abs(exact - expected_rad), 7),
            'sym_err_rad': round(abs(exact - exact_rev), 7),
            'legacy_buggy_w1_rad': round(buggy, 6),
        }

    M_pt = 128
    M_g = 512
    t1 = _check(
        'point_mass_90deg',
        torch.full((M_pt,), 0.10, dtype=torch.float64),
        torch.full((M_pt,), 0.35, dtype=torch.float64),
        0.5 * math.pi, 1e-5,
    )
    t2 = _check(
        'point_mass_180deg',
        torch.full((M_pt,), 0.10, dtype=torch.float64),
        torch.full((M_pt,), 0.60, dtype=torch.float64),
        math.pi, 1e-5,
    )
    t3 = _check(
        'narrow_gaussian_90deg',
        0.15 + 0.003 * torch.randn(M_g, generator=g, dtype=torch.float64),
        0.40 + 0.003 * torch.randn(M_g, generator=g, dtype=torch.float64),
        0.5 * math.pi, 0.015,
    )
    t4 = _check(
        'cross_boundary_narrow_gaussians',
        0.96 + 0.003 * torch.randn(M_g, generator=g, dtype=torch.float64),
        0.05 + 0.003 * torch.randn(M_g, generator=g, dtype=torch.float64),
        0.09 * 2.0 * math.pi, 0.015,
    )

    # Same-distribution vs 30 / 90 / 180 degree monotonicity on S^63 (kappa=140)
    d = 64
    e0 = torch.zeros(d); e0[0] = 1.0
    e30 = torch.zeros(d); e30[0] = math.cos(math.radians(30.0)); e30[1] = math.sin(math.radians(30.0))
    e90 = torch.zeros(d); e90[1] = 1.0
    e180 = torch.zeros(d); e180[0] = -1.0
    mus = torch.stack([e0, e30, e90, e180], dim=0)
    ks = torch.full((4,), 140.0)
    sc1 = vmf_sample(mus, ks, n_samples=128, seed=11)
    sc2 = vmf_sample(mus[:1], ks[:1], n_samples=128, seed=99)
    th1 = ssw_preproject(sc1, n_projections=256, seed=12)
    th2 = ssw_preproject(sc2, n_projections=256, seed=12)
    D_ssw = exact_ssw_distance_matrix_symmetric(th1, row_chunk=4, col_chunk=4)
    d_same = float(ssw_distance_pairs(th1[:1], th2).item())
    d_30 = float(D_ssw[0, 1].item())
    d_90 = float(D_ssw[0, 2].item())
    d_180 = float(D_ssw[0, 3].item())
    diag_max = float(D_ssw.diag().abs().max().item())
    sym_err = float((D_ssw - D_ssw.T).abs().max().item())
    assert diag_max < 1e-6 and sym_err < 1e-6
    assert 0.0 < d_same < 0.35 * d_30 < d_30 < d_90 < d_180, (
        f'SSW monotonicity failed: same={d_same:.4f}, 30={d_30:.4f}, 90={d_90:.4f}, 180={d_180:.4f}'
    )

    return {
        'point_mass_90deg': t1,
        'point_mass_180deg': t2,
        'narrow_gaussian_90deg': t3,
        'cross_boundary_narrow_gaussians': t4,
        'ssw_matrix_diag_max': diag_max,
        'ssw_matrix_sym_err': sym_err,
        'ssw_k140_same_30_90_180': [round(d_same, 4), round(d_30, 4), round(d_90, 4), round(d_180, 4)],
        'monotonic_same_lt_30_lt_90_lt_180': True,
    }


def verify_vmf_moments_and_gradients(
    dim: int = 64,
    kappas: Tuple[float, ...] = (10.0, 40.0, 55.0, 140.0, 500.0),
    n_samples: int = 32768,
    rel_tol_grad: float = 0.05,
    seed: int = 2026,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Verify exact higher-order vMF moments, strict relative-error pathwise grads, and 0 fallbacks."""
    reset_vmf_sampler_stats()
    torch.manual_seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device is None else torch.device(device)
    mu_base = F.normalize(torch.randn(1, dim, dtype=torch.float64, device=dev), dim=-1)
    # Construct unit orthogonal probe c perp mu_base
    c_raw = torch.randn(1, dim, dtype=torch.float64, device=dev)
    c_perp = F.normalize(c_raw - (c_raw * mu_base).sum(-1, keepdim=True) * mu_base, dim=-1)

    rows = []
    k40_zero_grad_demo = None
    for idx, kv in enumerate(kappas):
        k_t = torch.tensor([float(kv)], dtype=torch.float64, device=dev, requires_grad=True)
        mu_t = mu_base.clone().detach().requires_grad_(True)
        g = torch.Generator(device=dev)
        g.manual_seed(seed + 100 + idx)
        z = vmf_rsample(mu_t, k_t, n_samples=n_samples, generator=g)  # [1, M, d]

        k_probe = torch.tensor([float(kv)], dtype=torch.float64, device=dev, requires_grad=True)
        a_exact_t = vmf_mean_resultant_length_diff(k_probe, dim)
        da_exact = float(torch.autograd.grad(a_exact_t.sum(), k_probe)[0].item())
        a_exact = float(a_exact_t.detach().item())

        # Empirical moments (no grad)
        zd = z.detach()[0]  # [M, d]
        mu0 = mu_base[0]
        w = zd @ mu0
        emp_mean_w = float(w.mean().item())
        emp_var_w = float(w.var(unbiased=False).item())
        z_perp = zd - w[:, None] * mu0[None, :]
        emp_tan_energy = float(z_perp.square().sum(dim=-1).mean().item())
        exact_tan_energy = ((dim - 1.0) / float(kv)) * a_exact
        emp_tan_mean_norm = float(z_perp.mean(dim=0).norm().item())
        half = n_samples // 2
        emp_pair_cos = float((zd[:half] * zd[half:2 * half]).sum(dim=-1).mean().item())

        # Strict pathwise gradient relative errors
        w_mean = (z * mu_base.unsqueeze(1)).sum(dim=-1).mean()
        c_proj = (z * c_perp.unsqueeze(1)).sum(dim=-1).mean()
        gk = float(torch.autograd.grad(w_mean, k_t, retain_graph=True)[0].item())
        gm = torch.autograd.grad(c_proj, mu_t)[0].squeeze(0)
        gm_exact = a_exact * c_perp.squeeze(0)

        rel_mean_w = abs(emp_mean_w - a_exact) / max(abs(a_exact), 1e-12)
        rel_var_w = abs(emp_var_w - da_exact) / max(abs(da_exact), 1e-12)
        rel_tan_e = abs(emp_tan_energy - exact_tan_energy) / max(abs(exact_tan_energy), 1e-12)
        abs_pair_err = abs(emp_pair_cos - a_exact * a_exact)
        rel_dk = abs(gk - da_exact) / max(abs(da_exact), 1e-12)
        rel_dmu = float((gm - gm_exact).norm().item() / max(float(gm_exact.norm().item()), 1e-12))

        assert rel_mean_w < 0.025, f'k={kv} mean_w rel_err={rel_mean_w:.4f}'
        assert rel_var_w < 0.08, f'k={kv} var_w rel_err={rel_var_w:.4f}'
        assert rel_tan_e < 0.03, f'k={kv} tan_energy rel_err={rel_tan_e:.4f}'
        assert emp_tan_mean_norm < 0.02, f'k={kv} tan_mean_norm={emp_tan_mean_norm:.4f}'
        assert abs_pair_err < 0.015, f'k={kv} pair_cos abs_err={abs_pair_err:.4f}'
        assert rel_dk < rel_tol_grad, f'k={kv} d/dkappa rel_err={rel_dk:.4f} (got={gk:.6f}, exact={da_exact:.6f})'
        assert rel_dmu < rel_tol_grad, f'k={kv} d/dmu rel_err={rel_dmu:.4f}'

        if abs(kv - 40.0) < 1e-6:
            k40_zero_grad_demo = {
                'exact_A64_prime': round(da_exact, 6),
                'zero_grad_old_abs_err_lt_0015_passes': bool(abs(0.0 - da_exact) < 0.015),
                'zero_grad_new_rel_err_rejected': bool(abs(0.0 - da_exact) / da_exact >= rel_tol_grad),
            }

        rows.append({
            'kappa': float(kv),
            'exact_A': round(a_exact, 5),
            'emp_E_mu_z': round(emp_mean_w, 5),
            'exact_pair_cos_A2': round(a_exact * a_exact, 5),
            'emp_E_z1_z2': round(emp_pair_cos, 5),
            'exact_A_prime': round(da_exact, 6),
            'emp_Var_w': round(emp_var_w, 6),
            'grad_dk': round(gk, 6),
            'rel_err_dk': round(rel_dk, 4),
            'rel_err_dmu': round(rel_dmu, 4),
            'exact_tan_energy': round(exact_tan_energy, 5),
            'emp_tan_energy': round(emp_tan_energy, 5),
            'emp_tan_mean_norm': round(emp_tan_mean_norm, 5),
        })

    stats = get_vmf_sampler_stats()
    assert stats['fallback_count'] == 0, f'Unexpected rejection sampling fallback: {stats}'
    return {
        'device': str(dev),
        'dim': int(dim),
        'n_samples_per_kappa': int(n_samples),
        'rel_tol_grad': float(rel_tol_grad),
        'sampler_stats': stats,
        'k40_old_tolerance_flaw_demo': k40_zero_grad_demo,
        'results': rows,
    }
