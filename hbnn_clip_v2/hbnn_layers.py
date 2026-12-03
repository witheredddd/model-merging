import math
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinhc(r_sq: torch.Tensor) -> torch.Tensor:
    """Compute sinh(sqrt(r_sq)) / sqrt(r_sq) safely at r_sq == 0 without sqrt(0) grad."""
    small = r_sq < 1e-6
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
    taylor = 1.0 + r_sq / 6.0 + (r_sq * r_sq) / 120.0
    exact = torch.sinh(r_safe) / r_safe
    return torch.where(small, taylor, exact)


def _asinh_div(c_s_sq: torch.Tensor) -> torch.Tensor:
    """Compute asinh(sqrt(c_s_sq)) / sqrt(c_s_sq) safely at c_s_sq == 0 without sqrt(0) grad."""
    small = c_s_sq < 1e-6
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(c_s_sq), c_s_sq))
    taylor = 1.0 - c_s_sq / 6.0 + (3.0 * c_s_sq * c_s_sq) / 40.0
    exact = torch.arcsinh(r_safe) / r_safe
    return torch.where(small, taylor, exact)


def lorentz_exp_o(v: torch.Tensor, c: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exponential map at origin o in Lorentz hyperboloid L_c^d.
    Input v: [..., d] tangent vector at origin.
    Returns:
      s: [..., d] spatial coordinates of Exp_o^c(v)
      r: [...] geodesic radius sqrt(c) * ||v||_2 (dimensionless)
    """
    v_sq = (v * v).sum(dim=-1, keepdim=True)
    r_sq = c * v_sq
    scale = _sinhc(r_sq)
    s = scale * v
    small = r_sq < 1e-12
    r_safe = torch.sqrt(torch.where(small, torch.zeros_like(r_sq), r_sq) + 1e-30)
    r = torch.where(small, torch.zeros_like(r_sq), r_safe).squeeze(-1)
    return s, r


def lorentz_log_o(s: torch.Tensor, c: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Logarithmic map at origin o from Lorentz spatial coordinates s to tangent vector u.
    Returns:
      u: [..., d] tangent vector at origin
      r: [...] geodesic radius asinh(sqrt(c) * ||s||_2) (dimensionless)
    """
    s_sq = (s * s).sum(dim=-1, keepdim=True)
    c_s_sq = c * s_sq
    scale = _asinh_div(c_s_sq)
    u = scale * s
    small = c_s_sq < 1e-12
    cs_safe = torch.sqrt(torch.where(small, torch.ones_like(c_s_sq), c_s_sq))
    r_exact = torch.arcsinh(cs_safe)
    r_taylor = torch.sqrt(torch.where(small, torch.zeros_like(c_s_sq), c_s_sq) + 1e-30)
    r = torch.where(small, r_taylor, r_exact).squeeze(-1)
    return u, r


def lorentz_busemann(s: torch.Tensor, xi: torch.Tensor, c: float = 1.0, r_max: float = 20.0) -> torch.Tensor:
    """
    Cancellation-free and log(0)-free Busemann function on Lorentz hyperboloid L_c^d.
    s: [..., in_dim] spatial part of Lorentz point y = (sqrt(1/c + ||s||^2), s)
    xi: [out_dim, in_dim] unit ideal boundary directions (||xi_j||_2 == 1)
    Returns B_xi^c(y) of shape [..., out_dim].

    For small radius (r < 1.0):
      B = (1/sqrt(c)) * log(sqrt(1 + c||s||^2) - sqrt(c) <s, xi>)
      Since sqrt(1 + c||s||^2) - sqrt(c)||s|| >= exp(-1) > 0.367, arg is strictly > 0.
    For large radius (r >= 1.0):
      Using cosh(r) - sinh(r) cos(theta) = exp(-r) * (1 + 0.25 * ||s_hat - xi||^2 * expm1(2r)):
      B = (1/sqrt(c)) * (-r + log1p(0.25 * ||s_hat - xi||^2 * expm1(2r)))
      Since arg of log1p is >= 0 (0 at exact parallel s_hat == xi), zero log(0) and zero cancellation!
    """
    sqrt_c = math.sqrt(c)
    s_sq = (s * s).sum(dim=-1, keepdim=True)  # [..., 1]
    c_s_sq = c * s_sq
    # Threshold r = 1.0 <=> c * ||s||^2 = sinh(1.0)^2
    sinh1_sq = math.sinh(1.0) ** 2
    is_small = c_s_sq < sinh1_sq

    # Small branch: strictly no sqrt(0) since 1 + c||s||^2 >= 1
    y0_norm = torch.sqrt(1.0 + c_s_sq)  # [..., 1] = sqrt(c) * y0
    dot = torch.matmul(s, xi.t())  # [..., out_dim]
    arg_small = (y0_norm - sqrt_c * dot).clamp_min(1e-12)
    b_small = torch.log(arg_small) / sqrt_c

    # Large branch: s_norm >= sinh(1.0)/sqrt(c) > 0, safe from sqrt(0)
    s_sq_safe = torch.where(is_small, torch.ones_like(s_sq), s_sq)
    s_norm = torch.sqrt(s_sq_safe)  # [..., 1]
    s_hat = s / s_norm  # [..., in_dim]
    r_large = torch.arcsinh(sqrt_c * s_norm).clamp(max=r_max)  # [..., 1]
    # ||s_hat - xi||^2 = 2 - 2 <s_hat, xi>, computed directly as sum of squares >= 0
    # Using (s_hat - xi)^2 avoids any precision loss near s_hat == xi
    diff = s_hat.unsqueeze(-2) - xi  # [..., out_dim, in_dim]
    diff_sq = (diff * diff).sum(dim=-1)  # [..., out_dim] >= 0
    b_large = (-r_large + torch.log1p(0.25 * diff_sq * torch.expm1(2.0 * r_large))) / sqrt_c

    return torch.where(is_small, b_small, b_large)


class HyperbolicBFCLayer(nn.Module):
    """
    Intrinsic Busemann Fully Connected (BFC) layer on Lorentz model L_c^d (dropout=0, gyrobias=False).
    Input: spatial coordinates s_{l-1} in R^{in_dim} on L_c^{in_dim}
    Output: spatial coordinates s_l in R^{out_dim} on L_c^{out_dim}, plus geodesic radius diagnostics.
    """

    def __init__(self, in_dim: int, out_dim: int, c: float = 1.0, alpha_max: float = 10.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.c = float(c)
        self.alpha_max = float(alpha_max)

        w = torch.randn(out_dim, in_dim)
        w = F.normalize(w, p=2, dim=-1)
        self.weight = nn.Parameter(w)
        # Variance-preserving initial alpha: sqrt(in_dim / out_dim)
        init_alpha = math.sqrt(in_dim / out_dim)
        init_raw_alpha = math.log(math.expm1(init_alpha))
        self.raw_alpha = nn.Parameter(torch.full((out_dim,), init_raw_alpha))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, s_in: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        xi = F.normalize(self.weight, p=2, dim=-1, eps=1e-12)
        alpha = F.softplus(self.raw_alpha).clamp(max=self.alpha_max)
        b_val = lorentz_busemann(s_in, xi, c=self.c)
        preact = -alpha * b_val + self.bias
        s_out = F.silu(preact)

        with torch.no_grad():
            s_norm_sq = (s_out * s_out).sum(dim=-1)
            r_out = torch.arcsinh(math.sqrt(self.c) * torch.sqrt(s_norm_sq.clamp_min(0.0)))
            diag = {
                "r_out": r_out,
                "alpha_max": alpha.max(),
                "alpha_mean": alpha.mean(),
            }
        return s_out, diag


class AnalyticEuclideanFCLayer(nn.Module):
    """
    Exact c -> 0^+ analytic limit of HyperbolicBFCLayer with identical parameterization (xi, alpha, bias).
    lim_{c->0^+} [-alpha B_xi^c(x) + b] = alpha <x, xi> + b.
    """

    def __init__(self, in_dim: int, out_dim: int, alpha_max: float = 10.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha_max = float(alpha_max)

        w = torch.randn(out_dim, in_dim)
        w = F.normalize(w, p=2, dim=-1)
        self.weight = nn.Parameter(w)
        init_alpha = math.sqrt(in_dim / out_dim)
        init_raw_alpha = math.log(math.expm1(init_alpha))
        self.raw_alpha = nn.Parameter(torch.full((out_dim,), init_raw_alpha))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        xi = F.normalize(self.weight, p=2, dim=-1, eps=1e-12)
        alpha = F.softplus(self.raw_alpha).clamp(max=self.alpha_max)
        preact = alpha * torch.matmul(x, xi.t()) + self.bias
        out = F.silu(preact)

        with torch.no_grad():
            r_out = torch.linalg.norm(out, dim=-1)
            diag = {
                "r_out": r_out,
                "alpha_max": alpha.max(),
                "alpha_mean": alpha.mean(),
            }
        return out, diag


class SharedCapabilityNetwork(nn.Module):
    """
    2-layer global shared capability network H_theta:
      Hyperbolic: v (R^16) -> Exp_o -> z (H^16) -> BFC1 -> H^128 -> BFC2 -> H^128 -> Log_o -> u (R^128)
      Euclidean:  v (R^16) -> EucFC1 -> R^128 -> EucFC2 -> R^128 -> u (R^128)
    """

    def __init__(
        self,
        in_dim: int = 16,
        hidden_dim: int = 128,
        out_dim: int = 128,
        geometry: str = "hyperbolic",
        c: float = 1.0,
        alpha_max: float = 10.0,
    ):
        super().__init__()
        assert geometry in ("hyperbolic", "euclidean")
        self.geometry = geometry
        self.c = float(c)
        if geometry == "hyperbolic":
            self.layer1 = HyperbolicBFCLayer(in_dim, hidden_dim, c=c, alpha_max=alpha_max)
            self.layer2 = HyperbolicBFCLayer(hidden_dim, out_dim, c=c, alpha_max=alpha_max)
        else:
            self.layer1 = AnalyticEuclideanFCLayer(in_dim, hidden_dim, alpha_max=alpha_max)
            self.layer2 = AnalyticEuclideanFCLayer(hidden_dim, out_dim, alpha_max=alpha_max)

    def forward(self, v: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.geometry == "hyperbolic":
            s0, r_in = lorentz_exp_o(v, c=self.c)
            s1, d1 = self.layer1(s0)
            s2, d2 = self.layer2(s1)
            u, r_out_log = lorentz_log_o(s2, c=self.c)
            diags = {
                "r_ctrl": r_in.detach(),
                "r_bfc1": d1["r_out"],
                "r_bfc2": d2["r_out"],
                "u_norm": torch.linalg.norm(u.detach(), dim=-1),
                "alpha1_max": d1["alpha_max"],
                "alpha2_max": d2["alpha_max"],
            }
            return u, diags
        else:
            h1, d1 = self.layer1(v)
            u, d2 = self.layer2(h1)
            diags = {
                "r_ctrl": torch.linalg.norm(v.detach(), dim=-1),
                "r_bfc1": d1["r_out"],
                "r_bfc2": d2["r_out"],
                "u_norm": torch.linalg.norm(u.detach(), dim=-1),
                "alpha1_max": d1["alpha_max"],
                "alpha2_max": d2["alpha_max"],
            }
            return u, diags
