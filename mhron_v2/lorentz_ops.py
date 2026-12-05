import math
import torch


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
    """Smooth radial step bound: u * tanh(||u||/eta_max) / (||u||/eta_max)."""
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
    """Geodesic radius asinh(||p_s||_2) (non-differentiable diagnostics or bounded r >= 0.20)."""
    p_sq = (p_s * p_s).sum(dim=-1)
    return torch.arcsinh(torch.sqrt(p_sq.clamp_min(0.0)))


def lorentz_smooth_radius(p_s: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Smooth C^infinity geodesic radius vanishing strictly at origin o."""
    p_sq = (p_s * p_s).sum(dim=-1)
    return torch.arcsinh(torch.sqrt(p_sq + eps)) - math.asinh(math.sqrt(eps))


def lorentz_chi2_quarter(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """Cancellation-free x = sinh^2(d(p, q) / 2) >= 0 on L_1^d."""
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
    """Smooth C^infinity squared geodesic distance d_H(p, q)^2 on L_1^d; zero at coincidence."""
    x = lorentz_chi2_quarter(p_s, q_s)
    small = x < 1e-6
    x_safe = torch.where(small, torch.ones_like(x), x)
    taylor = 4.0 * x * (1.0 - x / 3.0 + (8.0 / 45.0) * x * x)
    exact = 4.0 * (torch.arcsinh(torch.sqrt(x_safe)) ** 2)
    return torch.where(small, taylor, exact)


def lorentz_smooth_dist(p_s: torch.Tensor, q_s: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Smooth C^infinity geodesic distance sqrt(d^2 + eps) - sqrt(eps); strictly 0 at p == q."""
    d_sq = lorentz_dist_sq(p_s, q_s)
    return torch.sqrt(d_sq + eps) - math.sqrt(eps)


def lorentz_gromov_prod(p_s: torch.Tensor, q_s: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Common radial prefix similarity (p | q)_o = 0.5 * (r_sm(p) + r_sm(q) - d_sm(p, q))."""
    rp = lorentz_smooth_radius(p_s, eps=eps)
    rq = lorentz_smooth_radius(q_s, eps=eps)
    d = lorentz_smooth_dist(p_s, q_s, eps=eps)
    return 0.5 * (rp + rq - d)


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


def lorentz_shadow_cone_entail(
    src_s: torch.Tensor, dst_s: torch.Tensor, K_cone: float = 0.9, r_min: float = 0.05, eps: float = 1e-8
) -> torch.Tensor:
    """
    Soft directed Shadow Cone inclusion score Ent(src -> dst) = cos(ext(src, dst)) - cos(aper(src)) on L_1^d.
    Positive when dst lies inside the outward shadow cone rooted at src; strictly asymmetric; C^infinity for bounded r >= 0.20.
    """
    u = lorentz_logmap_to_o(src_s, dst_s)
    src_sq = (src_s * src_s).sum(dim=-1, keepdim=True)
    e_x = src_s / torch.sqrt(src_sq + eps)
    u_norm = torch.sqrt((u * u).sum(dim=-1) + eps)
    cos_ext = (u * e_x).sum(dim=-1) / u_norm

    r_x = torch.arcsinh(torch.sqrt(src_sq.squeeze(-1) + eps))
    sinh_eff = torch.sinh(torch.sqrt(r_x * r_x + r_min * r_min))
    sin_aper = r_min / sinh_eff
    cos_aper = torch.sqrt((1.0 - (K_cone * sin_aper) ** 2).clamp_min(1e-8))
    return cos_ext - cos_aper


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
    """Smooth compactly-supported Wendland C^2 kernel K_rho(d) = (1 - d/rho)_+^4 * (1 + 4*d/rho)."""
    u_sq = d_sq / (rho * rho)
    small = u_sq < 1e-10
    inside = u_sq < 1.0
    u_safe = torch.sqrt(torch.where(small | (~inside), torch.ones_like(u_sq), u_sq))
    k_exact = ((1.0 - u_safe) ** 4) * (1.0 + 4.0 * u_safe)
    k_small = 1.0 - 10.0 * u_sq
    return torch.where(inside, torch.where(small, k_small, k_exact), torch.zeros_like(u_sq))


def lorentz_hyperplane_signed_dist(z_s: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    """Signed geodesic distance arsinh(<z_s, xi>); zero at origin o."""
    return torch.arcsinh((z_s * xi).sum(dim=-1))


# --- Exact Matched Euclidean Counterparts ---

def euc_exp_o(v: torch.Tensor) -> torch.Tensor:
    return v


def euc_log_o(p: torch.Tensor) -> torch.Tensor:
    return p


def euc_dist_sq(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return ((p - q) ** 2).sum(dim=-1)


def euc_smooth_dist(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(euc_dist_sq(p, q) + eps) - math.sqrt(eps)


def euc_smooth_radius(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt((p * p).sum(dim=-1) + eps) - math.sqrt(eps)


def euc_gromov_prod(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return 0.5 * (euc_smooth_radius(p, eps=eps) + euc_smooth_radius(q, eps=eps) - euc_smooth_dist(p, q, eps=eps))


def euc_logmap_to_o(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return q - p


def euc_exp_from_o_tangent(p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return p + u


def euc_shadow_cone_entail(
    src: torch.Tensor, dst: torch.Tensor, K_cone: float = 0.9, r_min: float = 0.05, eps: float = 1e-8
) -> torch.Tensor:
    """Matched Euclidean ray-cone soft inclusion score Ent(src -> dst) = cos(ext(src, dst)) - cos(aper(src))."""
    u = dst - src
    src_sq = (src * src).sum(dim=-1, keepdim=True)
    e_x = src / torch.sqrt(src_sq + eps)
    u_norm = torch.sqrt((u * u).sum(dim=-1) + eps)
    cos_ext = (u * e_x).sum(dim=-1) / u_norm

    r_x = torch.sqrt(src_sq.squeeze(-1) + eps)
    sin_aper = r_min / torch.sqrt(r_x * r_x + r_min * r_min)
    cos_aper = torch.sqrt((1.0 - (K_cone * sin_aper) ** 2).clamp_min(1e-8))
    return cos_ext - cos_aper


def euc_busemann(p: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    return -(p * xi).sum(dim=-1)


def euc_hyperplane_signed_dist(z: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
    return (z * xi).sum(dim=-1)
