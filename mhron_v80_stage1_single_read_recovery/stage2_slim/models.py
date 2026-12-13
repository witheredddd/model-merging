"""Core geometric models for Slim MHRON V8.0: sample-order-invariant functional operator,
even/odd Identity-Polarity encoders in Lorentz-64D / Euclidean-64D, and full-rank 32-slot D_func.
"""
import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

R_SAFE = 12.0


def exp_origin(v: torch.Tensor) -> torch.Tensor:
    """Exponential map from the Lorentz origin o = (1, 0, ..., 0) to H^d (kappa = -1)."""
    r = v.norm(dim=-1, keepdim=True)
    small = r < 1e-4
    r_safe = r.clamp_min(1e-4)
    scale = torch.where(small, 1.0 + r * r / 6.0, r_safe.sinh() / r_safe)
    return torch.cat((r.cosh(), v * scale), dim=-1)


def log_origin(z: torch.Tensor) -> torch.Tensor:
    """Logarithmic map from H^d back to T_o H^d ~= R^d."""
    x0 = z[..., :1].clamp_min(1.0)
    delta = (x0 - 1.0).clamp_min(0.0)
    small = delta < 1e-5
    r_big = torch.acosh((1.0 + delta).clamp_min(1.0 + 1e-5))
    r_small = torch.sqrt((2.0 * delta).clamp_min(0.0)) * (1.0 - delta / 12.0)
    r = torch.where(small, r_small, r_big)
    sinh_r = r.sinh()
    scale = torch.where(r < 1e-4, 1.0 - r * r / 6.0, r / sinh_r.clamp_min(1e-12))
    return z[..., 1:] * scale


def lorentz_inner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return -x[..., :1] * y[..., :1] + (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)


def project_tangent(z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Project ambient R^(d+1) vector u onto T_z H^d."""
    return u + lorentz_inner(z, u) * z


def exp_map(z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exponential map Exp_z(v) on Lorentz hyperboloid H^d (v in T_z H^d)."""
    norm_sq = lorentz_inner(v, v).clamp_min(0.0)
    r = norm_sq.sqrt()
    small = r < 1e-4
    r_safe = r.clamp_min(1e-4)
    scale = torch.where(small, 1.0 + r * r / 6.0, r_safe.sinh() / r_safe)
    out = r.cosh() * z + scale * v
    x0 = (1.0 + out[..., 1:].square().sum(dim=-1, keepdim=True)).sqrt()
    return torch.cat((x0, out[..., 1:]), dim=-1)


def _delta_to_dist_sq(delta: torch.Tensor) -> torch.Tensor:
    delta = delta.clamp_min(0.0)
    big = delta >= 1e-5
    d_big = torch.acosh((1.0 + delta).clamp_min(1.0 + 1e-5))
    return torch.where(big, d_big.square(), 2.0 * delta - (delta * delta) / 3.0)


def lorentz_dist_sq(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cancellation-free hyperboloid distance squared via ||x - y||_L^2 = 2 * delta."""
    diff_sp_sq = (x[..., 1:] - y[..., 1:]).square().sum(dim=-1)
    diff_t_sq = (x[..., 0] - y[..., 0]).square()
    delta = 0.5 * (diff_sp_sq - diff_t_sq)
    return _delta_to_dist_sq(delta)


def lorentz_dist_sq_matrix(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cancellation-free pairwise hyperboloid distance squared matrix."""
    diff_sp_sq = torch.cdist(x[:, 1:], y[:, 1:], p=2.0, compute_mode="donot_use_mm_for_euclid_dist").square()
    diff_t_sq = (x[:, :1] - y[:, :1].T).square()
    delta = 0.5 * (diff_sp_sq - diff_t_sq)
    return _delta_to_dist_sq(delta)


def euclidean_dist_sq(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x - y).square().sum(dim=-1)


def euclidean_dist_sq_matrix(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.cdist(x, y, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").square()


class JumpReLUSTE(torch.autograd.Function):
    """Exact forward hard JumpReLU pre * (pre > tau), annealed soft boundary STE in backward."""

    @staticmethod
    def forward(ctx, pre: torch.Tensor, tau: torch.Tensor, bandwidth: float) -> torch.Tensor:
        on = pre > tau
        ctx.save_for_backward(pre, tau, on)
        ctx.bandwidth = float(bandwidth)
        return pre * on

    @staticmethod
    def backward(ctx, grad_act: torch.Tensor):
        pre, tau, on = ctx.saved_tensors
        bw = max(ctx.bandwidth, 1e-4)
        z = (pre - tau) / bw
        sig = torch.sigmoid(z)
        dens = (sig * (1.0 - sig)) / bw
        grad_pre = grad_act * (on.to(pre.dtype) + 0.05 * pre.abs() * dens + 0.05 * sig * (~on).to(pre.dtype))
        raw_grad_tau = -grad_act * pre * dens
        if tau.shape != pre.shape:
            sum_dims = tuple(i for i in range(pre.ndim) if i < len(tau.shape) and tau.shape[i] == 1 and pre.shape[i] != 1)
            grad_tau = raw_grad_tau.sum(dim=sum_dims, keepdim=True) if sum_dims else raw_grad_tau
        else:
            grad_tau = raw_grad_tau
        return grad_pre, grad_tau, None


class ResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class OperatorTower(nn.Module):
    """Maps unit-RMS-scaled functional operator S_hat [B, 32, 768] + standardized log energy -> dim_out."""

    def __init__(self, n_anchors: int, d_model: int, proj_w: int, hidden: int, out_dim: int, small_init: bool = False):
        super().__init__()
        self.op_scale = math.sqrt(float(n_anchors * d_model))
        self.in_proj = nn.Linear(d_model, proj_w, bias=False)
        self.e_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.stem = nn.Sequential(
            nn.Linear(n_anchors * proj_w + 64, hidden),
            nn.SiLU(),
            ResBlock(hidden),
            ResBlock(hidden),
            nn.LayerNorm(hidden),
        )
        self.out_proj = nn.Linear(hidden, out_dim)
        if small_init:
            nn.init.normal_(self.out_proj.weight, std=0.02)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, s_hat: torch.Tensor, e_norm: torch.Tensor) -> torch.Tensor:
        s_in = s_hat * self.op_scale
        h_s = F.silu(self.in_proj(s_in)).flatten(1)
        h_e = self.e_mlp(e_norm[:, None])
        return self.out_proj(self.stem(torch.cat((h_s, h_e), dim=1)))


class CapabilitySpaceModel(nn.Module):
    """
    Shared Capability Identity & Signed Polarity Encoder + Full-Rank 32-Slot Functional Decoder (D_func).
    Supports geometry='lorentz' (H^64, kappa=-1) or geometry='euclidean' (R^64 capacity-matched control).
    """

    def __init__(
        self,
        geometry: str = "lorentz",
        lat_dim: int = 64,
        pol_dim: int = 64,
        n_anchors: int = 32,
        d_model: int = 768,
        n_slots: int = 32,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        self.geometry = geometry
        self.lat_dim = lat_dim
        self.pol_dim = pol_dim
        self.n_anchors = n_anchors
        self.d_model = d_model
        self.n_slots = n_slots

        self.register_buffer("e_mean", torch.tensor(0.0))
        self.register_buffer("e_std", torch.tensor(1.0))

        # Separate towers for exact even identity & exact odd polarity
        self.psi_id = OperatorTower(n_anchors, d_model, proj_w=192, hidden=768, out_dim=lat_dim, small_init=True)
        self.psi_pol = OperatorTower(n_anchors, d_model, proj_w=96, hidden=512, out_dim=pol_dim, small_init=False)

        # Full-rank 32-slot Functional Decoder D_func(z_G, s_G)
        dec_w = 1024
        self.dec_trunk = nn.Sequential(
            nn.Linear(lat_dim, dec_w),
            nn.SiLU(),
            ResBlock(dec_w),
            ResBlock(dec_w),
            ResBlock(dec_w),
            nn.LayerNorm(dec_w),
        )
        self.rb_head = nn.Linear(dec_w, n_slots * (d_model + 1))
        self.tau_head = nn.Linear(dec_w, n_slots)
        nn.init.constant_(self.tau_head.bias, -0.35)

        # Strictly odd-equivariant rank-768 write pathway
        self.B_pol1 = nn.Linear(pol_dim, 256, bias=False)
        self.B_pol2 = nn.Linear(256, dec_w, bias=False)
        self.gate_head = nn.Linear(dec_w, dec_w)
        self.write_head = nn.Linear(dec_w, n_slots * d_model, bias=False)
        self.log_scale_head = nn.Sequential(
            nn.Linear(lat_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.constant_(self.log_scale_head[-1].bias, -3.5)

    def set_energy_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.e_mean.copy_(mean.detach().to(self.e_mean.device))
        self.e_std.copy_(std.detach().clamp_min(1e-3).to(self.e_std.device))

    def encode_latent(self, s_hat: torch.Tensor, log_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (z_geom, s_pol, tangent_v)."""
        e_norm = (log_e - self.e_mean) / self.e_std.clamp_min(1e-3)
        v_raw = 0.5 * (self.psi_id(s_hat, e_norm) + self.psi_id(-s_hat, e_norm))
        s_pol = torch.tanh(0.5 * (self.psi_pol(s_hat, e_norm) - self.psi_pol(-s_hat, e_norm)))
        if self.geometry == "lorentz":
            norm = v_raw.norm(dim=-1, keepdim=True)
            v_safe = v_raw * (R_SAFE * torch.tanh(norm / R_SAFE)) / norm.clamp_min(1e-12)
            z = exp_origin(v_safe)
            return z, s_pol, v_safe
        return v_raw, s_pol, v_raw

    def manifold_to_tangent(self, z: torch.Tensor) -> torch.Tensor:
        if self.geometry == "lorentz":
            return log_origin(z)
        return z

    def dist_sq(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        if self.geometry == "lorentz":
            return lorentz_dist_sq(z1, z2)
        return euclidean_dist_sq(z1, z2)

    def dist_sq_matrix(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        if self.geometry == "lorentz":
            return lorentz_dist_sq_matrix(z1, z2)
        return euclidean_dist_sq_matrix(z1, z2)

    def decode_slots(
        self, z: torch.Tensor, s_pol: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode (z, s_pol) -> (r_hat [B,32,768], b_hat [B,32], tau_hat [B,32], w_hat [B,32,768])."""
        bsz = z.shape[0]
        t_z = self.manifold_to_tangent(z)  # [B, 64]
        u_even = self.dec_trunk(t_z)      # [B, 1024]

        rb = self.rb_head(u_even).view(bsz, self.n_slots, self.d_model + 1)
        rb_normed = rb / rb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        r_hat = rb_normed[..., : self.d_model]
        b_hat = rb_normed[..., self.d_model]
        tau_hat = self.tau_head(u_even)  # unconstrained real thresholds [B, 32]

        # Strictly odd-equivariant in s_pol: w(-s_pol) == -w(s_pol)
        p_vec = self.B_pol2(torch.tanh(self.B_pol1(s_pol)))  # [B, 1024], strictly odd!
        u_odd = F.silu(self.gate_head(u_even)) * p_vec       # [B, 1024], strictly odd!
        alpha = self.log_scale_head(t_z).clamp(-10.0, 4.0)   # [B, 1]
        w_hat = torch.exp(alpha)[:, None, :] * self.write_head(u_odd).view(bsz, self.n_slots, self.d_model)
        return r_hat, b_hat, tau_hat, w_hat

    def eval_decoded(
        self,
        slots: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        h: torch.Tensor,
        bandwidth: float = 0.05,
        soft_gate: bool = False,
        per_group_tokens: bool = False,
    ) -> torch.Tensor:
        """
        Evaluate decoded JumpReLU slots on hidden states h.
        If per_group_tokens=False: h has shape [N_tok, 768], returns [B, N_tok, 768].
        If per_group_tokens=True: h has shape [B, N_tok, 768], returns [B, N_tok, 768].
        """
        r_hat, b_hat, tau_hat, w_hat = slots
        if per_group_tokens:
            pre = torch.einsum("bnd,bsd->bns", h, r_hat) + b_hat[:, None, :]
        else:
            pre = torch.einsum("nd,bsd->bns", h, r_hat) + b_hat[:, None, :]
        tau_exp = tau_hat[:, None, :]

        if self.training and soft_gate:
            act = pre * torch.sigmoid((pre - tau_exp) / max(bandwidth, 1e-4))
        elif self.training:
            act = JumpReLUSTE.apply(pre, tau_exp, bandwidth)
        else:
            act = pre * (pre > tau_exp)
        return torch.einsum("bns,bsd->bnd", act, w_hat)
