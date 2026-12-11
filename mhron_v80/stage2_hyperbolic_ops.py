"""
MHRON 8.0 Stage II: Strictly-FP32 Lorentz Manifold L_1^d Generative Geometry Operations.

References faithfully adapted to the Lorentz (Hyperboloid) model L_1^d:
  1. Hyperbolic Wrapped Normal (Nagano et al., ICML 2019; Mathieu et al., NeurIPS 2019 'pvae')
     - Exact parallel transport PT_{o -> mu} & PT_{mu -> o}
     - Exact Exp_mu / cancellation-free Log_mu
     - Exact log-density with exponential-map volume Jacobian -(d-1)*log(sinh(r)/r)
  2. Geometry-Aware Gyroplane / Geodesic Distance Layer (Ganea et al., NeurIPS 2018; Mathieu et al., 'pvae' --dec Geo)
     - Exact Lorentz isometry: d_signed(z, H_{a, r}) = arcsinh(cosh(r)*<z_s, a_hat> - sinh(r)*z_0)
  3. Diagnostic-only geodesic interpolation & local tangent perturbation operators.
"""

import math
import os
import sys
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_V60_DIR = os.path.join(os.path.dirname(_HERE), "mhron_v60")
_V70_DIR = os.path.join(os.path.dirname(_HERE), "mhron_v70")
for _p in (_V60_DIR, _V70_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from mhron60_common import (  # noqa: E402
        _sinhc_sq,
        disable_tf32,
        lorentz_chi2_quarter,
        lorentz_dist_sq,
        lorentz_exp_o,
        lorentz_radius,
    )
    from rw_set_lorentz import pairwise_squared_lorentzian, smooth_tangent_cap  # noqa: E402
    from capability_lorentz_net import lorentz_log_o_single  # noqa: E402
except ModuleNotFoundError as _e:
    if _e.name != "src":
        raise

    def disable_tf32() -> Dict[str, bool]:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            return {"matmul_allow_tf32": False, "cudnn_allow_tf32": False}
        return {"matmul_allow_tf32": False, "cudnn_allow_tf32": False}

    def _sinhc_sq(r_sq: torch.Tensor) -> torch.Tensor:
        small = r_sq < 1e-6
        r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
        taylor = 1.0 + r_sq / 6.0 + (r_sq * r_sq) / 120.0
        exact = torch.sinh(r_safe) / r_safe
        return torch.where(small, taylor, exact)

    def lorentz_exp_o(v: torch.Tensor) -> torch.Tensor:
        v_sq = (v * v).sum(dim=-1, keepdim=True)
        return _sinhc_sq(v_sq) * v

    def lorentz_radius(p_s: torch.Tensor) -> torch.Tensor:
        p_sq = (p_s * p_s).sum(dim=-1)
        return torch.arcsinh(torch.sqrt(p_sq.clamp_min(0.0)))

    def lorentz_chi2_quarter(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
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
        x = lorentz_chi2_quarter(p_s, q_s)
        small = x < 1e-6
        x_safe = torch.where(small, torch.ones_like(x), x)
        taylor = 4.0 * x * (1.0 - x / 3.0 + (8.0 / 45.0) * x * x)
        exact = 4.0 * (torch.arcsinh(torch.sqrt(x_safe)) ** 2)
        return torch.where(small, taylor, exact)

    def lorentz_log_o_single(p_s: torch.Tensor) -> torch.Tensor:
        p = p_s.float()
        r_sq = (p * p).sum(dim=-1, keepdim=True)
        small = r_sq < 1e-6
        r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
        taylor = 1.0 - r_sq / 6.0 + (3.0 / 40.0) * (r_sq * r_sq)
        exact = torch.arcsinh(r_safe) / r_safe
        return p * torch.where(small, taylor, exact)

    def smooth_tangent_cap(v: torch.Tensor, r_max: float = 6.0) -> torch.Tensor:
        v_sq = (v * v).sum(dim=-1, keepdim=True)
        s_sq = v_sq / (r_max * r_max)
        small = s_sq < 1e-6
        s_safe = torch.sqrt(torch.where(small, torch.ones_like(s_sq), s_sq))
        taylor = 1.0 - s_sq / 3.0 + (2.0 / 15.0) * (s_sq * s_sq)
        exact = torch.tanh(s_safe) / s_safe
        return v * torch.where(small, taylor, exact)

    def pairwise_lorentz_chi2_quarter(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
        p, q = p_s.float(), q_s.float()
        rp_sq, rq_sq = (p * p).sum(dim=-1), (q * q).sum(dim=-1)
        dot = torch.matmul(p, q.T)
        thresh_sq = math.sinh(0.25) ** 2
        both_far = (rp_sq[:, None] >= thresh_sq) & (rq_sq[None, :] >= thresh_sq)
        sp, sq = torch.sqrt(rp_sq.clamp_min(1e-12)), torch.sqrt(rq_sq.clamp_min(1e-12))
        r_p, r_q = torch.arcsinh(sp), torch.arcsinh(sq)
        cos_nu = (dot / (sp[:, None] * sq[None, :]).clamp_min(1e-12)).clamp(-1.0, 1.0)
        x_far = (torch.sinh(0.5 * (r_p[:, None] - r_q[None, :])) ** 2) + 0.5 * sp[:, None] * sq[None, :] * (1.0 - cos_nu).clamp_min(0.0)
        p0, q0 = torch.sqrt(1.0 + rp_sq), torch.sqrt(1.0 + rq_sq)
        delta_0 = (rp_sq[:, None] - rq_sq[None, :]) / (p0[:, None] + q0[None, :])
        diff_s_sq = (rp_sq[:, None] + rq_sq[None, :] - 2.0 * dot).clamp_min(0.0)
        x_near = 0.25 * (diff_s_sq - delta_0 * delta_0).clamp_min(0.0)
        return torch.where(both_far, x_far, x_near)

    def pairwise_squared_lorentzian(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
        return 4.0 * pairwise_lorentz_chi2_quarter(p_s, q_s)


def _inv_sinhc_d(d: torch.Tensor) -> torch.Tensor:
    """Compute d / sinh(d) smoothly without 0/0 near d == 0."""
    d_f = d.float()
    d2 = d_f * d_f
    small = d2 < 1e-5
    d_safe = torch.where(small, torch.ones_like(d_f), d_f)
    taylor = 1.0 - d2 / 6.0 + (7.0 / 360.0) * (d2 * d2)
    exact = d_safe / torch.sinh(d_safe)
    return torch.where(small, taylor, exact)


def _log_sinhc_r(r: torch.Tensor) -> torch.Tensor:
    """Compute log(sinh(r) / r) smoothly without log(0) near r == 0 (preserves float64 if passed)."""
    r_f = r.clamp_min(0.0)
    r2 = r_f * r_f
    small = r2 < 1e-4
    r_safe = torch.where(small, torch.ones_like(r_f), r_f)
    taylor = r2 / 6.0 - (r2 * r2) / 180.0
    large = r_safe > 15.0
    ex_mid = torch.log((torch.sinh(r_safe) / r_safe).clamp_min(1e-18))
    ex_large = r_safe - math.log(2.0) - torch.log(r_safe.clamp_min(1.0)) + torch.log1p(-torch.exp(-2.0 * r_safe))
    exact = torch.where(large, ex_large, ex_mid)
    return torch.where(small, taylor, exact)


def spatial_to_ambient(p_s: torch.Tensor) -> torch.Tensor:
    """Convert spatial Lorentz chart p_s [..., d] -> ambient Minkowski coordinates [..., d+1]."""
    p_f = p_s.float()
    p0 = torch.sqrt(1.0 + (p_f * p_f).sum(dim=-1, keepdim=True))
    return torch.cat([p0, p_f], dim=-1)


def lorentz_inner(x: torch.Tensor, y: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    """Minkowski inner product <x, y>_L = -x_0 y_0 + sum_{i>=1} x_i y_i in FP32."""
    xf, yf = x.float(), y.float()
    res = -xf[..., 0] * yf[..., 0] + (xf[..., 1:] * yf[..., 1:]).sum(dim=-1)
    return res.unsqueeze(-1) if keepdim else res


def lorentz_pt_from_origin(v_spatial: torch.Tensor, mu_s: torch.Tensor) -> torch.Tensor:
    """
    Parallel transport v_tilde = (0, v_spatial) in T_o L^d to tangent space T_mu L^d (Nagano et al., 2019).
    Computed in float64 internally to avoid cosh(r) cancellation up to r_max=6, then cast to float32.
    """
    with torch.amp.autocast(device_type=mu_s.device.type, enabled=False):
        vs = v_spatial.double()
        ms = mu_s.double()
        mu0 = torch.sqrt(1.0 + (ms * ms).sum(dim=-1, keepdim=True))
        dot = (ms * vs).sum(dim=-1, keepdim=True)
        u0 = dot
        us = vs + (dot / (mu0 + 1.0)) * ms
        return torch.cat([u0, us], dim=-1).float()


def lorentz_pt_to_origin(u_ambient: torch.Tensor, mu_s: torch.Tensor) -> torch.Tensor:
    """
    Inverse parallel transport u in T_mu L^d back to spatial tangent vector v_spatial in T_o L^d.
    """
    with torch.amp.autocast(device_type=mu_s.device.type, enabled=False):
        u = u_ambient.double()
        ms = mu_s.double()
        mu0 = torch.sqrt(1.0 + (ms * ms).sum(dim=-1, keepdim=True))
        u0 = u[..., :1]
        us = u[..., 1:]
        return (us - (u0 / (mu0 + 1.0)) * ms).float()


def lorentz_exp_at(mu_s: torch.Tensor, u_ambient: torch.Tensor, r_cap: float = 20.0) -> torch.Tensor:
    """
    Exponential map Exp_mu(u) on L_1^d -> spatial coordinates z_s [..., d].
    Exact identity for ||u||_L <= r_cap (only hard-clamps extreme norms > r_cap for overflow safety).
    """
    with torch.amp.autocast(device_type=mu_s.device.type, enabled=False):
        ms = mu_s.double()
        mu0 = torch.sqrt(1.0 + (ms * ms).sum(dim=-1, keepdim=True))
        mu = torch.cat([mu0, ms], dim=-1)
        u = u_ambient.double()
        u_inner_mu = -mu[..., :1] * u[..., :1] + (mu[..., 1:] * u[..., 1:]).sum(dim=-1, keepdim=True)
        u = u + u_inner_mu * mu
        u_norm_sq = (-u[..., :1] * u[..., :1] + (u[..., 1:] * u[..., 1:]).sum(dim=-1, keepdim=True)).clamp_min(0.0)
        if r_cap is not None and r_cap > 0.0:
            r_raw = torch.sqrt(u_norm_sq + 1e-18)
            over = r_raw > float(r_cap)
            if bool(over.any().item()):
                u = torch.where(over, u * (float(r_cap) / r_raw), u)
                u_norm_sq = (-u[..., :1] * u[..., :1] + (u[..., 1:] * u[..., 1:]).sum(dim=-1, keepdim=True)).clamp_min(0.0)
        r = torch.sqrt(u_norm_sq)
        small = u_norm_sq < 1e-10
        r_safe = torch.where(small, torch.ones_like(u_norm_sq), r)
        sinhc = torch.where(small, 1.0 + u_norm_sq / 6.0 + (u_norm_sq * u_norm_sq) / 120.0, torch.sinh(r_safe) / r_safe)
        z_s = torch.cosh(r) * ms + sinhc * u[..., 1:]
        return z_s.float()


def lorentz_log_at(mu_s: torch.Tensor, z_s: torch.Tensor, as_double: bool = False) -> torch.Tensor:
    """
    Cancellation-free logarithmic map Log_mu(z) in T_mu L^d (ambient [..., d+1]) in float64 -> float32.
    """
    with torch.amp.autocast(device_type=mu_s.device.type, enabled=False):
        ms = mu_s.double()
        zs = z_s.double()
        rp_sq = (ms * ms).sum(dim=-1)
        rq_sq = (zs * zs).sum(dim=-1)
        mu0 = torch.sqrt(1.0 + rp_sq).unsqueeze(-1)
        z0 = torch.sqrt(1.0 + rq_sq).unsqueeze(-1)
        mu = torch.cat([mu0, ms], dim=-1)
        z = torch.cat([z0, zs], dim=-1)
        # Cancellation-free chi2_quarter in float64
        thresh_sq = math.sinh(0.25) ** 2
        both_far = (rp_sq >= thresh_sq) & (rq_sq >= thresh_sq)
        sp_safe = torch.sqrt(torch.where(both_far, rp_sq, torch.ones_like(rp_sq)))
        sq_safe = torch.sqrt(torch.where(both_far, rq_sq, torch.ones_like(rq_sq)))
        nu_diff_sq = ((ms / sp_safe.unsqueeze(-1) - zs / sq_safe.unsqueeze(-1)) ** 2).sum(dim=-1)
        x_far = (torch.sinh(0.5 * (torch.arcsinh(sp_safe) - torch.arcsinh(sq_safe))) ** 2) + 0.25 * sp_safe * sq_safe * nu_diff_sq
        delta_0 = (rp_sq - rq_sq) / (mu0.squeeze(-1) + z0.squeeze(-1))
        x_near = 0.25 * (((ms - zs) ** 2).sum(dim=-1) - delta_0 * delta_0).clamp_min(0.0)
        x = torch.where(both_far, x_far, x_near).unsqueeze(-1).clamp_min(0.0)

        d = 2.0 * torch.arcsinh(torch.sqrt(x))
        d2 = d * d
        small = d2 < 1e-8
        d_safe = torch.where(small, torch.ones_like(d), d)
        inv_sinhc = torch.where(small, 1.0 - d2 / 6.0 + (7.0 / 360.0) * d2 * d2, d_safe / torch.sinh(d_safe))
        proj = (z - mu) - (2.0 * x) * mu
        u = inv_sinhc * proj
        u_inner_mu = -mu[..., :1] * u[..., :1] + (mu[..., 1:] * u[..., 1:]).sum(dim=-1, keepdim=True)
        u = u + u_inner_mu * mu
        return u if as_double else u.float()


class LorentzWrappedNormal:
    """
    Wrapped Normal distribution WN(mu_s, std) on L_1^d (Nagano et al., ICML 2019; Mathieu et al., NeurIPS 2019).
    """

    @staticmethod
    def rsample(
        mu_s: torch.Tensor,
        std: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Reparameterized sampling z_s ~ WN(mu_s, diag(std^2)).
        Returns (z_s [..., d], u_ambient [..., d+1], v_spatial [..., d]).
        """
        with torch.amp.autocast(device_type=mu_s.device.type, enabled=False):
            ms = mu_s.float()
            st = std.float().clamp_min(1e-5)
            eps = torch.randn_like(ms) if noise is None else noise.float()
            v_spatial = st * eps
            u_ambient = lorentz_pt_from_origin(v_spatial, ms)
            z_s = lorentz_exp_at(ms, u_ambient)
            return z_s, u_ambient, v_spatial

    @staticmethod
    def log_prob_from_tangent(v_spatial: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Exact log WN(z | mu, std) computed directly from sampled tangent vector v_spatial (noise-free)."""
        with torch.amp.autocast(device_type=v_spatial.device.type, enabled=False):
            vs = v_spatial.double()
            st = std.double().clamp_min(1e-6)
            d = int(vs.shape[-1])
            log_gauss = -0.5 * (
                math.log(2.0 * math.pi) + 2.0 * torch.log(st) + (vs / st).pow(2)
            ).sum(dim=-1)
            r = vs.norm(dim=-1)
            return (log_gauss - float(d - 1) * _log_sinhc_r(r)).float()

    @staticmethod
    def log_prob(z_s: torch.Tensor, mu_s: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Exact log WN(z_s | mu_s, std) evaluated via Log_mu and PT_{mu -> o}."""
        with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
            u = lorentz_log_at(mu_s, z_s)
            v_spatial = lorentz_pt_to_origin(u, mu_s)
            return LorentzWrappedNormal.log_prob_from_tangent(v_spatial, std)

    @staticmethod
    def log_prob_origin(z_s: torch.Tensor, prior_std: float = 1.0) -> torch.Tensor:
        """Exact log WN(z_s | o, prior_std * I) without PT overhead."""
        with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
            zs = z_s.double()
            d = int(zs.shape[-1])
            r_sq = (zs * zs).sum(dim=-1, keepdim=True)
            small = r_sq < 1e-8
            r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
            v0 = zs * torch.where(small, 1.0 - r_sq / 6.0 + (3.0 / 40.0) * (r_sq * r_sq), torch.arcsinh(r_safe) / r_safe)
            pst = max(float(prior_std), 1e-6)
            log_gauss = -0.5 * (
                float(d) * (math.log(2.0 * math.pi) + 2.0 * math.log(pst)) + (v0 * v0).sum(dim=-1) / (pst * pst)
            )
            r0 = v0.norm(dim=-1)
            return (log_gauss - float(d - 1) * _log_sinhc_r(r0)).float()

    @staticmethod
    def kl_mc(
        mu_s: torch.Tensor,
        std: torch.Tensor,
        z_s: torch.Tensor,
        v_spatial: Optional[torch.Tensor] = None,
        prior_std: float = 1.0,
    ) -> torch.Tensor:
        """Unbiased reparameterized MC KL(WN(mu, std) || WN(o, prior_std * I)) per sample [...]."""
        with torch.amp.autocast(device_type=mu_s.device.type, enabled=False):
            if v_spatial is not None:
                lq = LorentzWrappedNormal.log_prob_from_tangent(v_spatial, std)
            else:
                lq = LorentzWrappedNormal.log_prob(z_s, mu_s, std)
            lp = LorentzWrappedNormal.log_prob_origin(z_s, prior_std=prior_std)
            return lq - lp


class LorentzGeodesicLayer(nn.Module):
    """
    Geometry-Aware Hyperplane Geodesic Distance Layer on L_1^d:
    Exact Lorentz isometry of Poincaré VAE `--dec Geo` Gyroplane layer (Mathieu et al., NeurIPS 2019;
    Ganea et al., NeurIPS 2018).

    For hyperplane m with normal direction a_hat_m in R^d, radial offset r_m in R, and scale ||a_m||_2:
      y_m(z) = ||a_m||_2 * arcsinh(cosh(r_m) * <z_s, a_hat_m> - sinh(r_m) * z_0)
    Note that in the small-radius limit (z_0 -> 1, r_m -> 0), y_m(z) -> a_m^T z_s - ||a_m||_2 r_m.
    """

    def __init__(self, in_dim: int, out_features: int, init_radius_std: float = 0.05):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_dim, dtype=torch.float32))
        self.radius = nn.Parameter(torch.empty(self.out_features, dtype=torch.float32))
        self.reset_parameters(init_radius_std=init_radius_std)

    def reset_parameters(self, init_radius_std: float = 0.05) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        nn.init.normal_(self.radius, mean=0.0, std=float(init_radius_std))

    def signed_geodesic_distances(self, z_s: torch.Tensor) -> torch.Tensor:
        """Unscaled signed geodesic distances [..., out_features] to each hyperplane (float64 internal)."""
        with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
            zs = z_s.double()
            z0 = torch.sqrt(1.0 + (zs * zs).sum(dim=-1, keepdim=True))      # [..., 1]
            a_hat = F.normalize(self.weight.double(), dim=-1, eps=1e-12)      # [M, d]
            r = self.radius.double().clamp(-6.0, 6.0)
            proj = torch.matmul(zs, a_hat.T)                                  # [..., M]
            arg = torch.cosh(r) * proj - torch.sinh(r) * z0                   # [..., M]
            return torch.arcsinh(arg).float()

    def forward(self, z_s: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
            dist = self.signed_geodesic_distances(z_s)
            scale = self.weight.float().norm(dim=-1)
            return dist * scale


def lorentz_geodesic_interp(z_a: torch.Tensor, z_b: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """
    Exact Lorentz geodesic interpolation gamma(alpha) from z_a to z_b on L_1^d:
      z_a, z_b: [..., d]
      alphas:   [S] scalar fractions in [0, 1]
    Returns [S, ..., d].
    """
    with torch.amp.autocast(device_type=z_a.device.type, enabled=False):
        za = z_a.double()
        zb = z_b.double()
        u_ab = lorentz_log_at(za, zb, as_double=True)  # [..., d+1] float64
        al = alphas.double().to(za.device).view(-1, *([1] * (za.ndim)))
        za_exp = za.unsqueeze(0).expand(int(alphas.numel()), *za.shape)
        return lorentz_exp_at(za_exp, al * u_ab.unsqueeze(0), r_cap=20.0)


def lorentz_tangent_perturb(z_s: torch.Tensor, dirs_spatial: torch.Tensor, step_norm: float) -> torch.Tensor:
    """
    Diagnostic operator: move z_s along unit tangent direction PT_{o -> z}(dir_hat) by geodesic distance step_norm.
    """
    with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
        zs = z_s.float()
        d_hat = F.normalize(dirs_spatial.float(), dim=-1, eps=1e-8)
        u = lorentz_pt_from_origin(d_hat * float(step_norm), zs)
        return lorentz_exp_at(zs, u, r_cap=20.0)


def run_unit_tests(device: torch.device) -> None:
    print("=== Running MHRON 8.0 Stage II Hyperbolic Ops Unit Tests (5 Checks) ===", flush=True)
    disable_tf32()
    torch.manual_seed(42)
    B, D = 16, 32

    # Test 1: Parallel Transport Orthogonality, Norm Preservation & Exact Inverse
    mu_s = lorentz_exp_o(torch.randn(B, D, device=device) * 0.6)
    v_s = torch.randn(B, D, device=device) * 0.5
    u = lorentz_pt_from_origin(v_s, mu_s)
    mu_amb = spatial_to_ambient(mu_s)
    # Use float64 inner check so float32 storage of large cosh(r) doesn't inflate cancellation artifact
    ortho_raw = (-mu_amb.double()[:, 0] * u.double()[:, 0] + (mu_amb.double()[:, 1:] * u.double()[:, 1:]).sum(dim=-1)).abs()
    ortho_rel = float((ortho_raw / (mu_amb[:, 0].double() * u.double().norm(dim=-1).clamp_min(1.0))).max().item())
    norm_err = float((lorentz_inner(u, u).clamp_min(0.0).sqrt() - v_s.norm(dim=-1)).abs().max().item())
    v_rec = lorentz_pt_to_origin(u, mu_s)
    pt_inv_err = float((v_rec - v_s).abs().max().item())
    assert ortho_rel < 1e-6 and norm_err < 1e-5 and pt_inv_err < 1e-6, (
        f"PT errors: ortho_rel={ortho_rel}, norm={norm_err}, inv={pt_inv_err}"
    )
    print(f"  [Test 1 PASS] PT ortho_rel={ortho_rel:.2e}, norm_err={norm_err:.2e}, inv_err={pt_inv_err:.2e}", flush=True)

    # Test 2: Exp_mu / Log_mu Exact Round-Trip (near & far)
    z_s = lorentz_exp_at(mu_s, u)
    u_rec = lorentz_log_at(mu_s, z_s)
    exp_log_rel = float(((u_rec - u).norm(dim=-1) / u.norm(dim=-1).clamp_min(1.0)).max().item())
    z_rec = lorentz_exp_at(mu_s, u_rec)
    log_exp_rel = float(((z_rec - z_s).norm(dim=-1) / z_s.norm(dim=-1).clamp_min(1.0)).max().item())
    # Coincidence check mu == z
    u_zero = lorentz_log_at(mu_s, mu_s)
    coinc_err = float(u_zero.abs().max().item())
    assert exp_log_rel < 3e-5 and log_exp_rel < 1e-5 and coinc_err < 1e-7, (
        f"Exp/Log rel err={exp_log_rel}, {log_exp_rel}, coinc={coinc_err}"
    )
    print(f"  [Test 2 PASS] Exp/Log rel_err={exp_log_rel:.2e}, z_rec_rel={log_exp_rel:.2e}, coinc={coinc_err:.2e}", flush=True)

    # Test 3: LorentzGeodesicLayer Exact Isometry to Poincare Ball dist2plane (Ganea et al. 2018)
    layer = LorentzGeodesicLayer(D, 12).to(device)
    with torch.no_grad():
        d_lor = layer.signed_geodesic_distances(z_s)  # [B, 12]
        zs_d = z_s.double()
        z0 = torch.sqrt(1.0 + (zs_d * zs_d).sum(dim=-1, keepdim=True))
        x_b = zs_d / (1.0 + z0)                                    # [B, D]
        a_hat = F.normalize(layer.weight.double(), dim=-1)         # [M, D]
        r_m = layer.radius.double().clamp(-6.0, 6.0).unsqueeze(-1) # [M, 1]
        p_b = torch.tanh(0.5 * r_m) * a_hat                        # [M, D]
        xb_e = x_b.unsqueeze(1)                                    # [B, 1, D]
        mp_e = (-p_b).unsqueeze(0)                                 # [1, M, D]
        xb2 = (xb_e * xb_e).sum(dim=-1, keepdim=True)
        mp2 = (mp_e * mp_e).sum(dim=-1, keepdim=True)
        mpxb = (mp_e * xb_e).sum(dim=-1, keepdim=True)
        denom = 1.0 + 2.0 * mpxb + mp2 * xb2
        mob = ((1.0 + 2.0 * mpxb + xb2) * mp_e + (1.0 - mp2) * xb_e) / denom.clamp_min(1e-12)
        mob2 = (mob * mob).sum(dim=-1)                             # [B, M]
        inner = (mob * a_hat.unsqueeze(0)).sum(dim=-1)             # [B, M]
        d_poincare = torch.arcsinh((2.0 * inner / (1.0 - mob2).clamp_min(1e-12))).float()
        iso_err = float((d_lor - d_poincare).abs().max().item())
        assert iso_err < 1e-5, f"Gyroplane isometry mismatch: {iso_err}"
    print(f"  [Test 3 PASS] LorentzGeodesicLayer vs Poincare dist2plane max_abs={iso_err:.2e}", flush=True)

    # Test 4: LorentzWrappedNormal KL & Reparameterized Autograd
    mu_p = nn.Parameter(lorentz_exp_o(torch.randn(B, D, device=device) * 0.4).detach())
    st_p = nn.Parameter(torch.full((B, D), 0.3, device=device))
    z_samp, _, v_samp = LorentzWrappedNormal.rsample(mu_p, st_p)
    kl_vals = LorentzWrappedNormal.kl_mc(mu_p, st_p, z_samp, v_spatial=v_samp, prior_std=1.0)
    kl_vals.mean().backward()
    assert mu_p.grad is not None and st_p.grad is not None
    assert torch.isfinite(mu_p.grad).all() and torch.isfinite(st_p.grad).all()
    # Exact zero KL when q == prior
    z_o, _, v_o = LorentzWrappedNormal.rsample(torch.zeros(B, D, device=device), torch.ones(B, D, device=device))
    kl_zero = float(LorentzWrappedNormal.kl_mc(torch.zeros(B, D, device=device), torch.ones(B, D, device=device), z_o, v_o, prior_std=1.0).abs().max().item())
    # Positive expected KL off-prior
    n_mc = 1024
    mu_off = lorentz_exp_o(torch.randn(1, D, device=device) * 0.8).expand(n_mc, D)
    st_off = torch.full((n_mc, D), 0.25, device=device)
    z_off, _, v_off = LorentzWrappedNormal.rsample(mu_off, st_off)
    kl_off_mean = float(LorentzWrappedNormal.kl_mc(mu_off, st_off, z_off, v_off, prior_std=1.0).mean().item())
    assert kl_zero < 2e-5 and kl_off_mean > 0.5, f"KL check failed: zero={kl_zero}, off={kl_off_mean}"
    print(f"  [Test 4 PASS] WrappedNormal KL(same)={kl_zero:.2e}, KL(off)={kl_off_mean:.2f}, autograd finite", flush=True)

    # Test 5: Geodesic Interpolation & Tangent Perturbation Exact Distances
    z_a = lorentz_exp_o(torch.randn(8, D, device=device) * 0.5)
    z_b = lorentz_exp_o(torch.randn(8, D, device=device) * 0.5)
    alphas = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=device)
    path = lorentz_geodesic_interp(z_a, z_b, alphas)  # [5, 8, D]
    d_ab = lorentz_dist_sq(z_a, z_b).clamp_min(0.0).sqrt()
    d_mid = lorentz_dist_sq(z_a, path[2]).clamp_min(0.0).sqrt()
    end_err = float(max((path[0] - z_a).abs().max().item(), (path[-1] - z_b).abs().max().item()))
    mid_err = float((d_mid - 0.5 * d_ab).abs().max().item())
    z_pert = lorentz_tangent_perturb(z_a, torch.randn(8, D, device=device), step_norm=0.35)
    d_pert = lorentz_dist_sq(z_a, z_pert).clamp_min(0.0).sqrt()
    pert_err = float((d_pert - 0.35).abs().max().item())
    end_rel = float(max(
        ((path[0] - z_a).norm(dim=-1) / z_a.norm(dim=-1).clamp_min(1.0)).max().item(),
        ((path[-1] - z_b).norm(dim=-1) / z_b.norm(dim=-1).clamp_min(1.0)).max().item(),
    ))
    assert end_rel < 2e-5 and mid_err < 3e-5 and pert_err < 1e-5, f"Interp/pert err: end_rel={end_rel}, mid={mid_err}, pert={pert_err}"
    print(f"  [Test 5 PASS] Geodesic interp end_rel={end_rel:.2e}, mid={mid_err:.2e}, pert_step_err={pert_err:.2e}", flush=True)
    print("ALL 5 MHRON 8.0 STAGE II HYPERBOLIC OPS UNIT TESTS PASSED.", flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--unit_test", action="store_true")
    _ = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_unit_tests(dev)
