import math
from typing import Tuple
import torch
import torch.nn.functional as F


def _sinhc_sq(r_sq: torch.Tensor) -> torch.Tensor:
    """Compute sinh(sqrt(r_sq)) / sqrt(r_sq) safely at r_sq == 0 without sqrt(0) grad."""
    small = r_sq < 1e-6
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
    taylor = 1.0 + r_sq / 6.0 + (r_sq * r_sq) / 120.0
    exact = torch.sinh(r_safe) / r_safe
    return torch.where(small, taylor, exact)


def _coshc_sq(r_sq: torch.Tensor) -> torch.Tensor:
    """Compute cosh(sqrt(r_sq)) safely at r_sq == 0 without sqrt(0) grad."""
    small = r_sq < 1e-6
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
    taylor = 1.0 + 0.5 * r_sq + (r_sq * r_sq) / 24.0
    exact = torch.cosh(r_safe)
    return torch.where(small, taylor, exact)


def _asinh_div_sq(s_sq: torch.Tensor) -> torch.Tensor:
    """Compute asinh(sqrt(s_sq)) / sqrt(s_sq) safely at s_sq == 0."""
    small = s_sq < 1e-6
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(s_sq), s_sq))
    taylor = 1.0 - s_sq / 6.0 + (3.0 * s_sq * s_sq) / 40.0
    exact = torch.arcsinh(r_safe) / r_safe
    return torch.where(small, taylor, exact)


def smooth_bound(u: torch.Tensor, eta_max: float = 0.5) -> torch.Tensor:
    """
    Smooth radial step bound: u * tanh(||u||/eta_max) / (||u||/eta_max).
    Satisfies Bound(0) == 0, D Bound(0) == I, ||Bound(u)|| < eta_max.
    """
    u_sq = (u * u).sum(dim=-1, keepdim=True)
    s_sq = u_sq / (eta_max * eta_max)
    small = s_sq < 1e-6
    s_safe = torch.sqrt(torch.where(small, torch.ones_like(s_sq), s_sq))
    taylor = 1.0 - s_sq / 3.0 + (2.0 / 15.0) * (s_sq * s_sq)
    exact = torch.tanh(s_safe) / s_safe
    scale = torch.where(small, taylor, exact)
    return u * scale


def lorentz_exp_o(v: torch.Tensor) -> torch.Tensor:
    """Map tangent vector v at origin o to spatial coordinates p_s on L_1^d."""
    v_sq = (v * v).sum(dim=-1, keepdim=True)
    return _sinhc_sq(v_sq) * v


def lorentz_log_o(p_s: torch.Tensor) -> torch.Tensor:
    """Map spatial coordinates p_s on L_1^d to tangent vector v at origin o."""
    p_sq = (p_s * p_s).sum(dim=-1, keepdim=True)
    return _asinh_div_sq(p_sq) * p_s


def lorentz_radius(p_s: torch.Tensor) -> torch.Tensor:
    """Geodesic radius asinh(||p_s||_2) (use only for diagnostics / non-differentiable checks)."""
    p_sq = (p_s * p_s).sum(dim=-1)
    return torch.arcsinh(torch.sqrt(p_sq.clamp_min(0.0)))


def lorentz_chi2_quarter(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """
    Compute x = chi^2(p, q) / 4 = sinh^2(d(p, q) / 2) >= 0 on L_1^d.
    Uses hybrid cancellation-free formula:
      - When min(r_p, r_q) >= 0.25: sinh^2((r_p - r_q)/2) + 0.25 * ||p_s|| * ||q_s|| * ||nu_p - nu_q||^2
      - When min(r_p, r_q) < 0.25: 0.25 * max(0, ||p_s - q_s||^2 - ((||p_s||^2 - ||q_s||^2)/(p0+q0))^2)
    """
    rp_sq = (p_s * p_s).sum(dim=-1)
    rq_sq = (q_s * q_s).sum(dim=-1)
    thresh_sq = math.sinh(0.25) ** 2
    both_far = (rp_sq >= thresh_sq) & (rq_sq >= thresh_sq)

    sp_safe = torch.sqrt(torch.where(both_far, rp_sq, torch.ones_like(rp_sq)))
    sq_safe = torch.sqrt(torch.where(both_far, rq_sq, torch.ones_like(rq_sq)))
    r_p = torch.arcsinh(sp_safe)
    r_q = torch.arcsinh(sq_safe)
    nu_p = p_s / sp_safe.unsqueeze(-1)
    nu_q = q_s / sq_safe.unsqueeze(-1)
    nu_diff_sq = ((nu_p - nu_q) ** 2).sum(dim=-1)
    x_far = (torch.sinh(0.5 * (r_p - r_q)) ** 2) + 0.25 * sp_safe * sq_safe * nu_diff_sq

    p0 = torch.sqrt(1.0 + rp_sq)
    q0 = torch.sqrt(1.0 + rq_sq)
    delta_0 = (rp_sq - rq_sq) / (p0 + q0)
    diff_s_sq = ((p_s - q_s) ** 2).sum(dim=-1)
    x_near = 0.25 * (diff_s_sq - delta_0 * delta_0).clamp_min(0.0)

    return torch.where(both_far, x_far, x_near)


def lorentz_dist_sq(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """
    Smooth C^infinity squared geodesic distance d_H(p, q)^2 on L_1^d.
    Avoids computing sqrt(0) at coincidence p == q.
    """
    x = lorentz_chi2_quarter(p_s, q_s)
    small = x < 1e-6
    x_safe = torch.where(small, torch.ones_like(x), x)
    taylor = 4.0 * x * (1.0 - x / 3.0 + (8.0 / 45.0) * x * x)
    exact = 4.0 * (torch.arcsinh(torch.sqrt(x_safe)) ** 2)
    return torch.where(small, taylor, exact)


def lorentz_logmap_to_o(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """Compute PT_{p -> o}(Log_p(q)) in R^d smoothly (including at coincidence p == q)."""
    x = lorentz_chi2_quarter(p_s, q_s)
    small = x < 1e-6
    x_safe = torch.where(small, torch.ones_like(x), x)
    taylor = 1.0 - (2.0 / 3.0) * x + (8.0 / 15.0) * x * x
    exact = torch.arcsinh(torch.sqrt(x_safe)) / torch.sqrt(x_safe * (1.0 + x_safe))
    fac = torch.where(small, taylor, exact).unsqueeze(-1)

    rp_sq = (p_s * p_s).sum(dim=-1, keepdim=True)
    rq_sq = (q_s * q_s).sum(dim=-1, keepdim=True)
    p0 = torch.sqrt(1.0 + rp_sq)
    q0 = torch.sqrt(1.0 + rq_sq)
    q0_minus_p0 = (rq_sq - rp_sq) / (q0 + p0)

    x_exp = x.unsqueeze(-1)
    v_s = fac * ((q_s - p_s) - 2.0 * x_exp * p_s)
    v_0 = fac * (q0_minus_p0 - 2.0 * x_exp * p0)
    return v_s - (v_0 / (p0 + 1.0)) * p_s


def lorentz_exp_from_o_tangent(p_s: torch.Tensor, u_s: torch.Tensor) -> torch.Tensor:
    """Compute spatial coordinate of Exp_p(PT_{o -> p}(u_s)) on L_1^d safely at u_s == 0."""
    p0 = torch.sqrt(1.0 + (p_s * p_s).sum(dim=-1, keepdim=True))
    ip = (p_s * u_s).sum(dim=-1, keepdim=True)
    w_s = u_s + (ip / (p0 + 1.0)) * p_s
    rho_sq = (u_s * u_s).sum(dim=-1, keepdim=True)
    return _coshc_sq(rho_sq) * p_s + _sinhc_sq(rho_sq) * w_s


def lorentz_busemann(p_s: torch.Tensor, xi: torch.Tensor, r_max: float = 20.0) -> torch.Tensor:
    """Cancellation-free and log(0)-free Busemann function B_xi(p) on L_1^d."""
    p_sq = (p_s * p_s).sum(dim=-1)
    sinh1_sq = math.sinh(1.0) ** 2
    is_small = p_sq < sinh1_sq

    p0 = torch.sqrt(1.0 + p_sq)
    dot = (p_s * xi).sum(dim=-1)
    arg_small = (p0 - dot).clamp_min(1e-12)
    b_small = torch.log(arg_small)

    p_sq_safe = torch.where(is_small, torch.ones_like(p_sq), p_sq)
    p_norm = torch.sqrt(p_sq_safe)
    p_hat = p_s / p_norm.unsqueeze(-1)
    r_large = torch.arcsinh(p_norm).clamp(max=r_max)
    diff_sq = ((p_hat - xi) ** 2).sum(dim=-1)
    b_large = -r_large + torch.log1p(0.25 * diff_sq * torch.expm1(2.0 * r_large))

    return torch.where(is_small, b_small, b_large)


def wendland_c2_from_dist_sq(d_sq: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """
    Smooth compactly-supported Wendland C^2 kernel K_rho(d) = (1 - d/rho)_+^4 * (1 + 4*d/rho).
    Safe at d == 0 (since dK/du|_0 == 0, series is 1 - 10 u^2 + O(u^3)) and strictly 0 for d >= rho.
    """
    u_sq = d_sq / (rho * rho)
    small = u_sq < 1e-10
    inside = u_sq < 1.0
    u_safe = torch.sqrt(torch.where(small | (~inside), torch.ones_like(u_sq), u_sq))
    k_exact = ((1.0 - u_safe) ** 4) * (1.0 + 4.0 * u_safe)
    k_small = 1.0 - 10.0 * u_sq
    return torch.where(inside, torch.where(small, k_small, k_exact), torch.zeros_like(u_sq))


def lorentz_hyperplane_signed_dist(z_s: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    """
    Signed geodesic distance to totally geodesic hyperplane through origin o with unit normal xi:
      s_H(z; xi) = arsinh(sinh(r_z) * <z_hat, xi>) = arsinh(<z_s, xi>).
    Strictly odd, smooth C^infinity everywhere including z_s == 0, zero at origin o.
    """
    return torch.arcsinh((z_s * xi).sum(dim=-1))


# --- Exact Analytic Euclidean Counterparts ---

def euc_exp_o(v: torch.Tensor) -> torch.Tensor:
    return v


def euc_log_o(p: torch.Tensor) -> torch.Tensor:
    return p


def euc_dist_sq(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return ((p - q) ** 2).sum(dim=-1)


def euc_logmap_to_o(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return q - p


def euc_exp_from_o_tangent(p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return p + u


def euc_busemann(p: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    return -(p * xi).sum(dim=-1)


def euc_hyperplane_signed_dist(z: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    return (z * xi).sum(dim=-1)
