import math
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from lorentz_ops_v3 import (
    euc_dist_sq,
    euc_exp_o,
    euc_log_o,
    euc_radius,
    lorentz_dist_sq,
    lorentz_exp_o,
    lorentz_log_o,
    lorentz_logmap_to_o,
    lorentz_radius,
    smooth_bound,
)


class _JumpReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, theta: torch.Tensor, eps_ste: float):
        mask = (x > theta).to(x.dtype)
        ctx.save_for_backward(x, theta, mask)
        ctx.eps_ste = eps_ste
        return x * mask

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, theta, mask = ctx.saved_tensors
        eps = ctx.eps_ste
        grad_x = grad_out * mask
        in_band = ((x - theta).abs() < (0.5 * eps)).to(x.dtype)
        grad_theta = -(theta / eps) * in_band * grad_out
        return grad_x, grad_theta.sum(dim=0), None


class _HardL0CountFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, theta: torch.Tensor, eps_ste: float):
        ctx.save_for_backward(x, theta)
        ctx.eps_ste = eps_ste
        return (x > theta).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, theta = ctx.saved_tensors
        eps = ctx.eps_ste
        in_band = ((x - theta).abs() < (0.5 * eps)).to(x.dtype)
        grad_x = (1.0 / eps) * in_band * grad_out
        grad_theta = -(1.0 / eps) * in_band * grad_out
        return grad_x, grad_theta.sum(dim=0), None


class PartialParityProjector(nn.Module):
    """
    Shared zero-ID-leakage hyperbolic projector:
      - Compresses odd component B via zero-bias linear map b = W_odd(B)
      - Partial-parity symmetrization over b ONLY: psi(A, b) + psi(A, -b)
      - Radial safety barrier r >= r_safe = asinh(2 * K_cone) + 0.08
    """

    def __init__(
        self,
        dim_A: int = 131,
        dim_B: int = 6144,
        dim_B_comp: int = 256,
        geom_dim: int = 16,
        geometry: str = "lorentz",
        k_cone: float = 0.22,
        r_margin: float = 0.08,
    ):
        super().__init__()
        self.dim_A = dim_A
        self.dim_B = dim_B
        self.dim_B_comp = dim_B_comp
        self.geom_dim = geom_dim
        self.geometry = geometry
        self.k_cone = k_cone
        self.r_safe = (math.asinh(2.0 * k_cone) if geometry == "lorentz" else 2.0 * k_cone) + r_margin

        self.odd_comp = nn.Linear(dim_B, dim_B_comp, bias=False)
        self.psi = nn.Sequential(
            nn.Linear(dim_A + dim_B_comp, 256),
            nn.SiLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.SiLU(),
        )
        self.chi = nn.Sequential(
            nn.Linear(dim_A + 128, 128),
            nn.SiLU(),
            nn.Linear(128, geom_dim),
        )
        self.rad_shift = nn.Sequential(
            nn.Linear(dim_A, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def exp_o(self, v: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_o(v) if self.geometry == "lorentz" else euc_exp_o(v)

    def log_o(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_log_o(p) if self.geometry == "lorentz" else euc_log_o(p)

    def dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def radius(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_radius(p) if self.geometry == "lorentz" else euc_radius(p)

    def forward(self, A_fp: torch.Tensor, B_fp: torch.Tensor) -> torch.Tensor:
        b = self.odd_comp(B_fp)
        h_pos = self.psi(torch.cat([A_fp, b], dim=-1))
        h_neg = self.psi(torch.cat([A_fp, -b], dim=-1))
        h_sym = 0.5 * (h_pos + h_neg)

        v_raw = self.chi(torch.cat([A_fp, h_sym], dim=-1))
        v_norm = torch.sqrt((v_raw * v_raw).sum(dim=-1, keepdim=True) + 1e-12)
        u_dir = v_raw / v_norm
        r = self.r_safe + F.softplus(v_norm + self.rad_shift(A_fp) - 1.5)
        return self.exp_o(r * u_dir)

    @staticmethod
    def func_distance(
        A_a: torch.Tensor,
        B_a: torch.Tensor,
        A_b: torch.Tensor,
        B_b: torch.Tensor,
        alpha_A: float = 0.25,
        alpha_B: float = 1.0,
    ) -> torch.Tensor:
        dA = torch.sqrt(((A_a - A_b) ** 2).sum(dim=-1) + 1e-12)
        n_loc = 4096
        loc_a, loc_b = B_a[..., :n_loc], B_b[..., :n_loc]
        dn_a, dn_b = B_a[..., n_loc:], B_b[..., n_loc:]
        cos_loc = (loc_a * loc_b).sum(dim=-1).abs().clamp(max=1.0)
        cos_dn = (dn_a * dn_b).sum(dim=-1).abs().clamp(max=1.0)
        d_loc = torch.sqrt((2.0 * (1.0 - cos_loc)).clamp_min(0.0) + 1e-12)
        d_dn = torch.sqrt((2.0 * (1.0 - cos_dn)).clamp_min(0.0) + 1e-12)
        return alpha_A * dA + alpha_B * 0.5 * (d_loc + d_dn)


class CausalBallEngine(nn.Module):
    """
    Causal bounded-ball attribution, far-orphan reseed, singularity-free ball-in-cone,
    dual RW ports, and closed-form Lorentz slot dispersion on 16D manifold.
    """

    def __init__(
        self,
        num_layers: int = 8,
        neurons_per_layer: int = 3072,
        u_t1_per_layer: int = 32,
        u_t2_per_layer: int = 16,
        geom_dim: int = 16,
        subphase_dim: int = 4,
        geometry: str = "lorentz",
        k_cone: float = 0.22,
        r_margin: float = 0.08,
        r_root: float = 0.85,
        rho_min: float = 0.08,
    ):
        super().__init__()
        self.L = num_layers
        self.M = neurons_per_layer
        self.P = num_layers * neurons_per_layer
        self.u_t1 = u_t1_per_layer
        self.u_t2 = u_t2_per_layer
        self.U_per_layer = u_t1_per_layer + u_t2_per_layer
        self.U = num_layers * self.U_per_layer
        self.D = geom_dim
        self.subphase_dim = subphase_dim
        self.geometry = geometry
        self.k_cone = k_cone
        self.r_safe = (math.asinh(2.0 * k_cone) if geometry == "lorentz" else 2.0 * k_cone) + r_margin
        self.r_root = r_root
        self.rho_min = rho_min

        birth_slot = []
        tier = []
        layer_tier = (
            [2 if (k % 3 == 2) else 1 for k in range(self.U_per_layer)]
            if (u_t1_per_layer == 32 and u_t2_per_layer == 16)
            else ([1] * u_t1_per_layer + [2] * u_t2_per_layer)
        )
        for l in range(num_layers):
            birth_slot.extend([l] * self.U_per_layer)
            tier.extend(layer_tier)
        self.register_buffer("birth_slot", torch.tensor(birth_slot, dtype=torch.long))
        self.register_buffer("tier", torch.tensor(tier, dtype=torch.long))

        n_slot = []
        for l in range(num_layers):
            n_slot.extend([l] * neurons_per_layer)
        n_slot_t = torch.tensor(n_slot, dtype=torch.long)
        self.register_buffer("neuron_slot", n_slot_t)
        causal_mask = (n_slot_t.unsqueeze(1) >= self.birth_slot.unsqueeze(0)).float()
        self.register_buffer("causal_mask", causal_mask)  # [P, U]

        # Fixed orthonormal subphase projection [16, 4]
        P_ph, _ = torch.linalg.qr(torch.randn(geom_dim, subphase_dim, generator=torch.Generator().manual_seed(7)))
        self.register_buffer("P_subphase", P_ph[:, :subphase_dim].contiguous())

        # Ball parameters: direction at origin, radial logit, bounded radius logit, dual port tangent shifts
        self.u_dir_raw = nn.Parameter(torch.randn(self.U, geom_dim) * 0.5)
        self.u_rad_raw = nn.Parameter(torch.full((self.U,), -1.4))  # r_u ~ r_safe + 0.22 = 0.73 inside root shell
        self.raw_rho = nn.Parameter(torch.full((self.U,), 0.6))
        self.port_delta_R = nn.Parameter(torch.randn(self.U, geom_dim) * 0.02)
        self.port_delta_W = nn.Parameter(torch.randn(self.U, geom_dim) * 0.02)

    def exp_o(self, v: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_o(v) if self.geometry == "lorentz" else euc_exp_o(v)

    def log_o(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_log_o(p) if self.geometry == "lorentz" else euc_log_o(p)

    def dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def get_balls(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_dir = self.u_dir_raw / torch.sqrt((self.u_dir_raw * self.u_dir_raw).sum(dim=-1, keepdim=True) + 1e-12)
        r_u = self.r_safe + F.softplus(self.u_rad_raw)  # [U]
        u_centers = self.exp_o(u_dir * r_u.unsqueeze(-1))  # [U, D]

        denom_r = torch.sinh(r_u) if self.geometry == "lorentz" else r_u
        sinh_safe = math.sinh(self.r_safe) if self.geometry == "lorentz" else self.r_safe
        rho_max = 0.22 + 0.25 * (sinh_safe / denom_r.clamp_min(1e-6))
        rho_u = self.rho_min + (rho_max - self.rho_min).clamp_min(0.01) * torch.sigmoid(self.raw_rho)

        u_tan = self.log_o(u_centers)
        z_R = self.exp_o(u_tan + smooth_bound(self.port_delta_R, eta_max=0.35))
        z_W = self.exp_o(u_tan + smooth_bound(self.port_delta_W, eta_max=0.35))
        return u_centers, r_u, rho_u, z_R, z_W

    def _pairwise_dist_sq_mat(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Exact pairwise squared distance between a:[N,D] and b:[M,D] without 3D/4D intermediates."""
        if self.geometry == "lorentz":
            a0 = torch.sqrt(1.0 + (a * a).sum(dim=-1, keepdim=True))
            b0 = torch.sqrt(1.0 + (b * b).sum(dim=-1, keepdim=True))
            c_minus_1 = (a0 @ b0.t() - a @ b.t() - 1.0).clamp_min(0.0)
            return (2.0 * torch.asinh(torch.sqrt(0.5 * c_minus_1 + 1e-12))) ** 2
        a2 = (a * a).sum(dim=-1, keepdim=True)
        b2 = (b * b).sum(dim=-1, keepdim=True).t()
        return (a2 + b2 - 2.0 * (a @ b.t())).clamp_min(0.0)

    def _pairwise_dist_sq_chunked(
        self, z_pts: torch.Tensor, u_centers: torch.Tensor, chunk_p: int = 4096
    ) -> torch.Tensor:
        """Compute d(z_pts, u_centers)^2 of shape [T, P, U] via GEMM with minimal VRAM."""
        T, P, D = z_pts.shape
        U = u_centers.shape[0]
        return self._pairwise_dist_sq_mat(z_pts.reshape(T * P, D), u_centers).view(T, P, U)

    def forward_assign(
        self,
        z_pts: torch.Tensor,
        act_mask: torch.Tensor,
        eval_mode: bool = False,
        neuron_chunk: int = 4096,
    ) -> dict:
        T, P, _ = z_pts.shape
        u_centers, r_u, rho_u, z_R, z_W = self.get_balls()
        d2 = self._pairwise_dist_sq_chunked(z_pts, u_centers, chunk_p=neuron_chunk)  # [T, P, U]
        raw_k = (1.0 - d2 / (rho_u * rho_u).view(1, 1, self.U)).clamp_min(0.0)
        tilde_a = (raw_k * raw_k) * self.causal_mask.unsqueeze(0) * act_mask.unsqueeze(-1).float()
        if self.U > 4:
            _, top4_idx = torch.topk(tilde_a, k=4, dim=-1)
            top4_mask = torch.zeros_like(tilde_a).scatter_(-1, top4_idx, 1.0)
            tilde_a = tilde_a * top4_mask

        sum_tilde = tilde_a.sum(dim=-1, keepdim=True)
        if eval_mode:
            denom = sum_tilde.clamp_min(1.0)
        else:
            denom = 1.0 + F.softplus(20.0 * (sum_tilde - 1.0)) / 20.0
        a_dense = tilde_a / denom  # [T, P, U]

        nz = torch.nonzero(a_dense > 1e-6, as_tuple=False)
        edge_t = nz[:, 0]
        edge_p = nz[:, 1]
        edge_u = nz[:, 2]
        edge_a = a_dense[edge_t, edge_p, edge_u]

        if edge_a.numel() > 0:
            src_u = u_centers[edge_u]
            dst_z = z_pts[edge_t, edge_p]
            if self.geometry == "lorentz":
                tan_vec = lorentz_logmap_to_o(src_u, dst_z)
            else:
                tan_vec = dst_z - src_u
            edge_subphase = tan_vec @ self.P_subphase  # [N_nnz, 4]
        else:
            edge_subphase = torch.empty((0, self.subphase_dim), dtype=z_pts.dtype, device=z_pts.device)

        orphan_mask = act_mask & (sum_tilde.squeeze(-1) <= 1e-7)
        return {
            "u_centers": u_centers,
            "r_u": r_u,
            "rho_u": rho_u,
            "z_R": z_R,
            "z_W": z_W,
            "d2": d2,
            "tilde_a": tilde_a,
            "a_dense": a_dense,
            "edge_t": edge_t,
            "edge_p": edge_p,
            "edge_u": edge_u,
            "edge_a": edge_a,
            "edge_subphase": edge_subphase,
            "orphan_mask": orphan_mask,
        }

    def compute_orphan_pull_loss(
        self,
        z_pts: torch.Tensor,
        assign: dict,
        active_ball_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pull orphans toward nearest causal ball (StopGrad on active balls); also identify far orphans."""
        orphan_mask = assign["orphan_mask"]
        u_centers = assign["u_centers"]
        rho_u = assign["rho_u"]

        if not bool(orphan_mask.any().item()):
            z0 = z_pts.sum() * 0.0
            return z0, torch.zeros_like(orphan_mask)

        # StopGrad on active ball centers so orphans never drag settled balls
        u_pull = torch.where(active_ball_mask.unsqueeze(-1), u_centers.detach(), u_centers)
        idx_t, idx_p = torch.where(orphan_mask)
        z_orp = z_pts[idx_t, idx_p]  # [N_o, D]
        c_mask = self.causal_mask[idx_p] > 0.5  # [N_o, U]

        d2_orp = self._pairwise_dist_sq_mat(z_orp, u_pull)
        d_orp = torch.sqrt(d2_orp + 1e-12)
        hinge = F.relu(d_orp - 0.9 * rho_u.unsqueeze(0))
        hinge = hinge.masked_fill(~c_mask, 1e6)
        min_hinge = hinge.min(dim=-1).values
        pull_loss = (min_hinge * min_hinge).mean()

        # Far orphan mask: dist to all ACTIVE causal balls > 1.4 * rho_u
        far_mask = torch.zeros_like(orphan_mask)
        if bool(active_ball_mask.any().item()):
            act_causal = c_mask & active_ball_mask.unsqueeze(0)
            has_act = act_causal.any(dim=-1)
            ratio = (d_orp / rho_u.unsqueeze(0)).masked_fill(~act_causal, 1e6).min(dim=-1).values
            is_far = (~has_act) | (ratio > 1.4)
            far_mask[idx_t[is_far], idx_p[is_far]] = True
        else:
            far_mask = orphan_mask
        return pull_loss, far_mask

    @torch.no_grad()
    def reseed_dead_balls(
        self,
        z_pts: torch.Tensor,
        far_orphan_mask: torch.Tensor,
        eta_flat: torch.Tensor,
        dead_ball_mask: torch.Tensor,
        assign: Optional[dict] = None,
    ) -> int:
        """Reset dead balls per layer to energy-weighted Lorentz centroid of far orphans at that layer."""
        u_centers, _, _, _, _ = self.get_balls()
        num_reseeded = 0
        for l in range(self.L):
            dead_u = torch.where(dead_ball_mask & (self.birth_slot == l))[0]
            if dead_u.numel() == 0:
                continue
            slot_p = self.neuron_slot == l
            fo_t, fo_p_rel = torch.where(far_orphan_mask[:, slot_p])
            if fo_t.numel() > 0:
                fo_p = torch.where(slot_p)[0][fo_p_rel]
                w_fo = eta_flat[fo_t, fo_p]
                z_fo = z_pts[fo_t, fo_p]
                order = torch.argsort(w_fo, descending=True)
                k_pick = min(int(dead_u.numel()), int(order.numel()))
                for idx_k in range(k_pick):
                    u_idx = int(dead_u[idx_k].item())
                    seed_idx = order[idx_k]
                    z_seed = z_fo[seed_idx]
                    tan_seed = self.log_o(z_seed)
                    t_norm = tan_seed.norm().clamp_min(1e-8)
                    self.u_dir_raw.data[u_idx] = tan_seed / t_norm
                    r_target = t_norm.clamp(min=self.r_safe + 0.05, max=self.r_root)
                    delta = (r_target - self.r_safe).clamp_min(1e-3)
                    self.u_rad_raw.data[u_idx] = torch.log(torch.expm1(delta))
                    num_reseeded += 1
            elif int((~dead_ball_mask & (self.birth_slot == l)).sum().item()) < 24:
                m_t, m_p_rel = torch.where(eta_flat[:, slot_p] > 0)
                if m_t.numel() == 0:
                    continue
                m_p = torch.where(slot_p)[0][m_p_rel]
                w_l = eta_flat[m_t, m_p].clamp_min(1e-8)
                z_l = z_pts[m_t, m_p]
                act_u = torch.where((~dead_ball_mask) & (self.birth_slot == l))[0]
                if act_u.numel() > 0:
                    min_d2 = self._pairwise_dist_sq_mat(z_l, u_centers[act_u]).min(dim=-1).values
                else:
                    min_d2 = torch.zeros((z_l.shape[0],), dtype=z_l.dtype, device=z_l.device)
                k_pick = min(12, int(dead_u.numel()))
                for idx_k in range(k_pick):
                    u_idx = int(dead_u[idx_k].item())
                    if act_u.numel() > 0 or idx_k > 0:
                        score = min_d2 * torch.sqrt(w_l)
                        seed_idx = int(torch.argmax(score).item())
                    else:
                        seed_idx = int(torch.argmax(w_l).item())
                    z_seed = z_l[seed_idx]
                    tan_seed = self.log_o(z_seed)
                    t_norm = tan_seed.norm().clamp_min(1e-8)
                    self.u_dir_raw.data[u_idx] = tan_seed / t_norm
                    r_target = t_norm.clamp(min=self.r_safe + 0.05, max=1.9)
                    delta = (r_target - self.r_safe).clamp_min(1e-3)
                    self.u_rad_raw.data[u_idx] = torch.log(torch.expm1(delta))
                    self.raw_rho.data[u_idx] = 0.4
                    d2_new = self.dist_sq(z_l, z_seed.unsqueeze(0))
                    min_d2 = d2_new if (act_u.numel() == 0 and idx_k == 0) else torch.minimum(min_d2, d2_new)
                    num_reseeded += 1
        return num_reseeded

    def ball_in_cone_margin_and_loss(
        self,
        u_idx: torch.Tensor,
        v_idx: torch.Tensor,
        u_centers: torch.Tensor,
        rho_u: torch.Tensor,
        m_r: float = 0.05,
        m_ang: float = 0.02,
        m_excl: float = 0.04,
    ) -> Dict[str, torch.Tensor]:
        if u_idx.numel() == 0:
            z0 = u_centers.sum() * 0.0
            return {"loss_cone": z0, "loss_excl": z0, "xi": torch.empty(0), "omega": torch.empty(0)}
        u_s = u_centers[u_idx]
        v_s = u_centers[v_idx]
        rho_p = rho_u[u_idx]
        rho_c = rho_u[v_idx]

        g_vec = lorentz_logmap_to_o(u_s, v_s) if self.geometry == "lorentz" else (v_s - u_s)
        u_snorm = torch.sqrt((u_s * u_s).sum(dim=-1).clamp_min(1e-12))
        e_u = u_s / u_snorm.unsqueeze(-1)
        g_par = (g_vec * e_u).sum(dim=-1)
        g_perp = torch.sqrt(((g_vec - g_par.unsqueeze(-1) * e_u) ** 2).sum(dim=-1).clamp_min(1e-24))
        xi = torch.atan2(g_perp + 1e-8, g_par)

        omega = torch.arcsin((2.0 * self.k_cone / u_snorm).clamp(max=1.0 - 1e-6))
        d_uv = torch.sqrt(self.dist_sq(u_s, v_s) + 1e-12)
        if self.geometry == "lorentz":
            sin_arg = torch.sinh(rho_c) / (torch.sinh(d_uv) + 1e-6)
        else:
            sin_arg = rho_c / (d_uv + 1e-6)
        alpha_ball = torch.arcsin((1.0 - 1e-3) * torch.tanh(sin_arg))

        loss_cone = F.relu(rho_p + rho_c + m_r - d_uv) + F.relu(xi + alpha_ball + m_ang - omega)
        loss_excl = F.relu(m_excl + omega - xi)
        return {
            "loss_cone": loss_cone,
            "loss_excl": loss_excl,
            "xi": xi,
            "omega": omega,
            "alpha_ball": alpha_ball,
            "d_uv": d_uv,
        }

    def compute_slot_dispersion(
        self, z_pts: torch.Tensor, eta_flat: torch.Tensor, act_mask: torch.Tensor
    ) -> torch.Tensor:
        """Closed-form Lorentz/Euclidean weighted centroid & slot dispersion [P]."""
        w = (act_mask.float() * eta_flat).clamp_min(0.0)  # [T, P]
        w_sum = w.sum(dim=0)  # [P]
        if self.geometry == "lorentz":
            z0 = torch.sqrt(1.0 + (z_pts * z_pts).sum(dim=-1, keepdim=True))
            z_full = torch.cat([z0, z_pts], dim=-1)  # [T, P, D+1]
            S_bar = (w.unsqueeze(-1) * z_full).sum(dim=0)  # [P, D+1]
            mink_sq = (S_bar[:, 0] ** 2 - (S_bar[:, 1:] ** 2).sum(dim=-1)).clamp_min(1e-12)
            z_bar_s = S_bar[:, 1:] / torch.sqrt(mink_sq).unsqueeze(-1)
        else:
            z_bar_s = (w.unsqueeze(-1) * z_pts).sum(dim=0) / w_sum.unsqueeze(-1).clamp_min(1e-12)
        d2 = self.dist_sq(z_pts, z_bar_s.unsqueeze(0))  # [T, P]
        disp = (w * d2).sum(dim=0) / (w_sum + 1e-12)
        return torch.where(w_sum > 1e-12, disp, torch.zeros_like(disp))


class TwoTierSharedCLT(nn.Module):
    """
    Two-tier intra-layer StopGrad Matryoshka CLT with unit-norm JumpReLU gates,
    smooth polarity & split-invariant S_{t,u}, and low-rank (r_u=4) shared canonical ball bases.
    """

    def __init__(
        self,
        num_tasks: int = 3,
        num_layers: int = 8,
        u_per_layer: int = 48,
        r_u: int = 32,
        state_dim: int = 64,
        eps_ste: float = 0.1,
    ):
        super().__init__()
        self.T = num_tasks
        self.L = num_layers
        self.U_per_layer = u_per_layer
        self.U = num_layers * u_per_layer
        self.r_u = r_u
        self.state_dim = state_dim
        self.eps_ste = eps_ste

        # Unit-norm JumpReLU encoder per ball
        self.w_enc_raw = nn.Parameter(torch.randn(self.U, 768) * 0.05)
        self.b_enc = nn.Parameter(torch.full((self.U,), 0.12))
        self.log_theta = nn.Parameter(torch.full((self.U,), math.log(0.02)))

        # Hard-Concrete structure gate logits per (T, L, U)
        self.gate_logits = nn.Parameter(torch.full((num_tasks, num_layers, self.U), 2.0))

        # 1st-order homogeneous neuron read/write parameter encoders (bias=False)
        self.e_in_proj = nn.Linear(769, 32, bias=False)
        self.e_out_proj = nn.Linear(768, 32, bias=False)
        # Split-invariant bounded state mapper (takes normalized [e_pos; e_neg])
        self.phi_state = nn.Sequential(
            nn.Linear(64, 64, bias=False),
            nn.Tanh(),
            nn.Linear(64, state_dim, bias=False),
        )

        # Shared canonical ball basis (r_u = 32) + factorized ResGLU gate per (U, L)
        self.register_buffer("flux_scale", torch.ones((num_layers,), dtype=torch.float32))
        self.register_buffer("h_mean", torch.zeros((num_layers, 768), dtype=torch.float32))
        self.d0_bar = nn.Parameter(torch.randn(self.U, num_layers, 768) * 0.005)
        self.V_ball_in = nn.Parameter(torch.randn(self.U, num_layers, 768, r_u) * 0.02)
        self.d_gate = 128
        self.W_gate = nn.Parameter(torch.randn(num_layers, 768, self.d_gate) * (1.0 / math.sqrt(768)))
        self.P_gate = nn.Parameter(torch.randn(self.U, num_layers, self.d_gate, r_u) * (0.01 / math.sqrt(self.d_gate)))
        self.b_gate = nn.Parameter(torch.zeros(self.U, num_layers, r_u))
        self.V_ball_out = nn.Parameter(torch.randn(self.U, num_layers, 768, r_u) * 0.005)
        # Zero-homogeneous task modulator from S_{t,u} -> (alpha [1], gamma [r_u]) per layer
        self.gamma_mod = nn.Sequential(
            nn.Linear(state_dim, 512, bias=False),
            nn.SiLU(),
            nn.Linear(512, num_layers * (1 + r_u), bias=False),
        )

    def encode_pre_layer(self, h_l: torch.Tensor, u_mask: torch.Tensor, layer_idx: int) -> torch.Tensor:
        w_enc = F.normalize(self.w_enc_raw[u_mask], dim=-1)
        h_hat = F.normalize(h_l - self.h_mean[layer_idx], dim=-1, eps=1e-6)
        return F.linear(h_hat, w_enc, self.b_enc[u_mask])

    def encode_ball_act(self, h_u: torch.Tensor, u_idx: int, layer_idx: int) -> torch.Tensor:
        w_u = F.normalize(self.w_enc_raw[u_idx : u_idx + 1], dim=-1)
        h_hat = F.normalize(h_u - self.h_mean[layer_idx], dim=-1, eps=1e-6)
        pre = F.linear(h_hat, w_u, self.b_enc[u_idx : u_idx + 1]).squeeze(-1)
        th = torch.exp(self.log_theta[u_idx])
        return F.relu(pre) * (pre > th).float()

    def get_hard_concrete_gates(self, birth_slot: torch.Tensor, eval_mode: bool = False) -> torch.Tensor:
        """Returns M_{t,l,u} in [0, 1] masked by l >= birth_slot[u]."""
        gamma_hc, zeta_hc, beta_hc = -0.1, 1.1, 2.0 / 3.0
        if eval_mode:
            s = torch.sigmoid(self.gate_logits)
        else:
            u = torch.rand_like(self.gate_logits).clamp(1e-5, 1.0 - 1e-5)
            s = torch.sigmoid((torch.log(u) - torch.log(1.0 - u) + self.gate_logits) / beta_hc)
        s_bar = (s * (zeta_hc - gamma_hc) + gamma_hc).clamp(0.0, 1.0)
        l_idx = torch.arange(self.L, device=birth_slot.device).view(1, self.L, 1)
        c_mask = (l_idx >= birth_slot.view(1, 1, self.U)).float()
        return s_bar * c_mask

    def compute_states(
        self,
        edge_t: torch.Tensor,
        edge_p: torch.Tensor,
        edge_u: torch.Tensor,
        edge_a: torch.Tensor,
        eta_flat: torch.Tensor,
        dR_flat: torch.Tensor,
        dW_out_flat: torch.Tensor,
        f_bar_out: torch.Tensor,
        neuron_slot: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute split-invariant signed state S [T, U, 64], flux [T, U], and avg polarity [T, U].
        """
        device = dR_flat.device
        if edge_a.numel() == 0:
            return (
                torch.zeros((self.T, self.U, self.state_dim), device=device),
                torch.zeros((self.T, self.U), device=device),
                torch.zeros((self.T, self.U), device=device),
            )

        # Project unique neurons ONCE ([T, P, 769] -> [T, P, 32]) using 1st-order homogeneous p_norm
        p_norm = torch.sqrt(
            (dR_flat * dR_flat).sum(dim=-1, keepdim=True)
            + (dW_out_flat * dW_out_flat).sum(dim=-1, keepdim=True)
            + 1e-24
        )
        e_all = (self.e_in_proj(dR_flat) + self.e_out_proj(dW_out_flat)) / p_norm
        e_vec = e_all[edge_t, edge_p]  # [N_nnz, 32], scale-invariant direction
        eta_e = eta_flat[edge_t, edge_p]

        edge_l = neuron_slot[edge_p]
        varsigma_e = torch.empty((edge_a.numel(),), dtype=torch.float32, device=device)
        for l in range(self.L):
            m_l = edge_l == l
            if not bool(m_l.any().item()):
                continue
            f_l_norm = F.normalize(f_bar_out[:, l * 3072 : (l + 1) * 3072].float(), dim=-1)  # [T, 3072, 768]
            d_l_norm = F.normalize(self.d0_bar[:, l], dim=-1)  # [U, 768]
            cos_l = (f_l_norm.reshape(self.T * 3072, 768) @ d_l_norm.t()).view(self.T, 3072, self.U)
            t_l = edge_t[m_l]
            i_l = edge_p[m_l] - l * 3072
            u_l = edge_u[m_l]
            varsigma_e[m_l] = torch.tanh(5.0 * cos_l[t_l, i_l, u_l])  # [-1, 1]

        w_e = edge_a * eta_e  # [N_nnz]
        tu_idx = edge_t * self.U + edge_u
        n_tu = self.T * self.U

        flux_flat = torch.zeros((n_tu,), dtype=torch.float32, device=device)
        flux_flat.index_add_(0, tu_idx, w_e)

        pol_flat = torch.zeros((n_tu,), dtype=torch.float32, device=device)
        pol_flat.index_add_(0, tu_idx, w_e * varsigma_e)

        pos_sum = torch.zeros((n_tu, 32), dtype=torch.float32, device=device)
        neg_sum = torch.zeros((n_tu, 32), dtype=torch.float32, device=device)
        w_pos = (w_e * 0.5 * (1.0 + varsigma_e)).unsqueeze(-1)
        w_neg = (w_e * 0.5 * (1.0 - varsigma_e)).unsqueeze(-1)
        pos_sum.index_add_(0, tu_idx, w_pos * e_vec)
        neg_sum.index_add_(0, tu_idx, w_neg * e_vec)

        denom = flux_flat.unsqueeze(-1).clamp_min(1e-12)
        e_pos_bar = pos_sum / denom
        e_neg_bar = neg_sum / denom
        raw_pair = torch.cat([e_pos_bar, e_neg_bar], dim=-1)  # invariant under neuron split!
        raw_pair_norm = F.normalize(raw_pair, dim=-1, eps=1e-8)
        has_flux = (flux_flat > 1e-12).float().unsqueeze(-1)
        u_layer = torch.arange(self.U, device=device) // self.U_per_layer
        scale_tu = self.flux_scale[u_layer].clamp_min(1e-12).repeat(self.T)
        S_flat = (flux_flat / scale_tu).unsqueeze(-1) * has_flux * self.phi_state(raw_pair_norm)

        flux = flux_flat.view(self.T, self.U)
        polarity = pol_flat.view(self.T, self.U) / flux.clamp_min(1e-12)
        return S_flat.view(self.T, self.U, self.state_dim), flux, polarity

    def forward_activations(
        self,
        h_layers: Sequence[torch.Tensor],
        S: torch.Tensor,
        birth_slot: torch.Tensor,
        tier: torch.Tensor,
        eval_mode: bool = False,
    ) -> dict:
        """
        h_layers: list of L tensors: [B, 16, 768] for slots 0..L-2 and [B, 1, 768] for slot L-1 (B12 CLS).
        Returns:
          - f_by_birth: list of [B, K_l, U_per_layer] JumpReLU activations per birth layer
          - l0_total: scalar STE L0 activation count across tier-1 and tier-2 balls
          - l0_t1, l0_t2: separate tier-1 / tier-2 L0 counts
          - persist_out[l], t1_out[l], t2_out[l]: [T, B, K_l, 768]
          - act_balls_out(l, u_indices): helper closure / precomputed tensor for active balls L_cap-pure
          - co_dir_loss: non-orthogonality penalty across co-active tasks inside the same ball
        """
        theta = torch.exp(self.log_theta)  # [U]
        M_gates = self.get_hard_concrete_gates(birth_slot, eval_mode=eval_mode)  # [T, L, U]

        mods = self.gamma_mod(S).view(self.T, self.U, self.L, 1 + self.r_u)
        alphas = mods[..., 0]  # [T, U, L]
        gammas = mods[..., 1:]  # [T, U, L, r_u]

        f_by_birth: List[torch.Tensor] = []
        l0_t1_sum = S.sum() * 0.0
        l0_t2_sum = S.sum() * 0.0
        revive_sum = S.sum() * 0.0
        for l in range(self.L):
            h_l = h_layers[l]  # [B, K_l, 768]
            u_mask = birth_slot == l
            pre = self.encode_pre_layer(h_l, u_mask, l)  # [B, K_l, U_l]
            th_l = theta[u_mask]
            f_l = _JumpReLUFn.apply(pre, th_l, self.eps_ste)
            c_l = _HardL0CountFn.apply(pre, th_l, self.eps_ste)
            tier_l = tier[u_mask]
            rate_l = c_l.mean(dim=(0, 1))
            l0_t1_sum = l0_t1_sum + F.relu(rate_l[tier_l == 1] - 0.20).sum()
            l0_t2_sum = l0_t2_sum + F.relu(rate_l[tier_l == 2] - 0.12).sum()
            low_fire = (rate_l < 0.08).detach().float()
            revive_sum = revive_sum + (low_fire * F.relu(th_l.detach() + 0.05 - pre.mean(dim=(0, 1))).square()).mean()
            f_by_birth.append(f_l)

        # Build full aligned [B, K_l, U_le_l] and decode low-rank factored sums per layer
        persist_out: List[torch.Tensor] = []
        t1_out: List[torch.Tensor] = []
        t2_out: List[torch.Tensor] = []
        co_dir_loss = S.sum() * 0.0
        n_co_pairs = 0

        for l in range(self.L):
            h_l = h_layers[l]  # [B, K_l, 768]
            B, K_l, _ = h_l.shape
            f_parts = []
            for b_l in range(l + 1):
                fb = f_by_birth[b_l]
                if l == self.L - 1 and b_l < self.L - 1:
                    fb = fb[:, 0:1, :]  # CLS-only projection into B12
                f_parts.append(fb)
            f_le_l = torch.cat(f_parts, dim=-1)  # [B, K_l, U_le_l]

            u_idx = torch.where(birth_slot <= l)[0]
            U_le = int(u_idx.numel())
            c_tu = f_le_l.unsqueeze(0) * M_gates[:, l, u_idx].view(self.T, 1, 1, U_le)  # [T, B, K_l, U_le]
            g_low = (h_l - self.h_mean[l]) @ self.W_gate[l]  # [B, K_l, d_gate]
            g_in = (
                torch.einsum("bka,uar->bkur", g_low, self.P_gate[u_idx, l])
                + self.b_gate[u_idx, l].view(1, 1, U_le, self.r_u)
            )
            proj_in = torch.einsum("bkd,udr->bkur", h_l, self.V_ball_in[u_idx, l]) * (1.0 + torch.tanh(g_in))  # [B, K_l, U_le, r_u]
            g_tu = gammas[:, u_idx, l, :]  # [T, U_le, r_u]
            coef_r = c_tu.unsqueeze(-1) * torch.einsum("bkur,tur->tbkur", proj_in, g_tu)  # [T, B, K_l, U_le, r_u]
            a_tu = c_tu * alphas[:, u_idx, l].view(self.T, 1, 1, U_le)  # [T, B, K_l, U_le]

            is_pers = birth_slot[u_idx] < l
            is_t1 = (birth_slot[u_idx] == l) & (tier[u_idx] == 1)
            is_t2 = (birth_slot[u_idx] == l) & (tier[u_idx] == 2)

            def _decode_subset(mask_sub: torch.Tensor) -> torch.Tensor:
                if not bool(mask_sub.any().item()):
                    return torch.zeros((self.T, B, K_l, 768), dtype=h_l.dtype, device=h_l.device)
                sub_u = u_idx[mask_sub]
                y_dc = torch.einsum("tbku,ud->tbkd", a_tu[..., mask_sub], self.d0_bar[sub_u, l])
                y_rk = torch.einsum("tbkur,udr->tbkd", coef_r[..., mask_sub, :], self.V_ball_out[sub_u, l])
                return y_dc + y_rk

            persist_out.append(_decode_subset(is_pers))
            t1_out.append(_decode_subset(is_t1))
            t2_out.append(_decode_subset(is_t2))

            g_norm = F.normalize(g_tu, dim=-1, eps=1e-8)  # [T, U_le, r_u]
            for t1_i in range(self.T):
                for t2_i in range(t1_i + 1, self.T):
                    cos_ts = (g_norm[t1_i] * g_norm[t2_i]).sum(dim=-1).abs()
                    w_ts = M_gates[t1_i, l, u_idx] * M_gates[t2_i, l, u_idx]
                    co_dir_loss = co_dir_loss + (w_ts * F.relu(0.6 - cos_ts)).mean()
                    n_co_pairs += 1

        if n_co_pairs > 0:
            co_dir_loss = co_dir_loss / float(n_co_pairs)

        return {
            "f_by_birth": f_by_birth,
            "l0_t1": l0_t1_sum,
            "l0_t2": l0_t2_sum,
            "l0_total": l0_t1_sum + l0_t2_sum,
            "revive_loss": revive_sum / float(self.L),
            "M_gates": M_gates,
            "alphas": alphas,
            "gammas": gammas,
            "persist_out": persist_out,
            "t1_out": t1_out,
            "t2_out": t2_out,
            "co_dir_loss": co_dir_loss,
        }

    def decode_single_ball(
        self, h_l: torch.Tensor, f_u: torch.Tensor, M_gates: torch.Tensor, alphas: torch.Tensor, gammas: torch.Tensor, l: int, u_idx: int
    ) -> torch.Tensor:
        """Decode single ball u at layer l -> shape [T, B, K_l, 768] for per-ball purity / ablation."""
        c_t = f_u.unsqueeze(0) * M_gates[:, l, u_idx].view(self.T, 1, 1)  # [T, B, K_l]
        g_low = (h_l - self.h_mean[l]) @ self.W_gate[l]  # [B, K_l, d_gate]
        g_in = (
            torch.einsum("bka,ar->bkr", g_low, self.P_gate[u_idx, l])
            + self.b_gate[u_idx, l].view(1, 1, self.r_u)
        )
        proj_in = torch.einsum("bkd,dr->bkr", h_l, self.V_ball_in[u_idx, l]) * (1.0 + torch.tanh(g_in))  # [B, K_l, r_u]
        coef_r = c_t.unsqueeze(-1) * torch.einsum("bkr,tr->tbkr", proj_in, gammas[:, u_idx, l, :])
        y_dc = c_t.unsqueeze(-1) * (alphas[:, u_idx, l].view(self.T, 1, 1, 1) * self.d0_bar[u_idx, l].view(1, 1, 1, 768))
        y_rk = torch.einsum("tbkr,dr->tbkd", coef_r, self.V_ball_out[u_idx, l])
        return y_dc + y_rk


class FactorizedFullRankDRW(nn.Module):
    """
    Zero-OOM, empirical full-r_{99%,l} rank RW parameter decoder.
    Strict zero-point homogeneity: S_{t,u} == 0 => dR == 0, dW == 0.
    """

    def __init__(
        self,
        V_in_list: Sequence[torch.Tensor],
        V_out_list: Sequence[torch.Tensor],
        num_balls: int = 384,
        state_dim: int = 64,
        subphase_dim: int = 4,
        r_ball: int = 16,
        num_tasks: int = 3,
    ):
        super().__init__()
        self.L = len(V_in_list)
        self.U = num_balls
        self.state_dim = state_dim
        self.r_ball = r_ball
        self.register_buffer("S_ref", torch.zeros((num_tasks, num_balls, state_dim), dtype=torch.float32))

        for l, (vin, vout) in enumerate(zip(V_in_list, V_out_list)):
            self.register_buffer(f"V_in_{l}", vin.float().clone())
            self.register_buffer(f"V_out_{l}", vout.float().clone())
        self.B_r = nn.ParameterList(
            [nn.Parameter(torch.randn(num_balls, v.shape[1], r_ball) * (0.005 / math.sqrt(v.shape[1]))) for v in V_in_list]
        )
        self.B_w = nn.ParameterList(
            [nn.Parameter(torch.randn(num_balls, v.shape[1], r_ball) * (0.005 / math.sqrt(v.shape[1]))) for v in V_out_list]
        )

        # Edge conditioning from (u_norm, subphase, p0_norm + physical slot emb) -> 64D gate on S
        self.u_emb = nn.Embedding(num_balls, 32)
        self.neuron_emb = nn.Embedding(self.L * 3072, 64)
        nn.init.normal_(self.neuron_emb.weight, std=0.05)
        self.cond_net = nn.Sequential(
            nn.Linear(32 + subphase_dim + 64, 256),
            nn.SiLU(),
            nn.Linear(256, state_dim),
        )
        self.p0_proj = nn.Linear(1537, 64, bias=True)
        # Zero-bias bilinear decode to (alpha_r [1], zeta_r [16], alpha_w [1], zeta_w [16])
        self.W_edge = nn.Linear(state_dim, 2 + 2 * r_ball, bias=False)
        self.W_edge.weight.data.mul_(0.1)

    def get_V_in(self, l: int) -> torch.Tensor:
        return getattr(self, f"V_in_{l}")

    def get_V_out(self, l: int) -> torch.Tensor:
        return getattr(self, f"V_out_{l}")

    def forward_decode(
        self,
        S: torch.Tensor,
        edge_t: torch.Tensor,
        edge_p: torch.Tensor,
        edge_u: torch.Tensor,
        edge_a_r: torch.Tensor,
        edge_a_w: torch.Tensor,
        edge_subphase: torch.Tensor,
        R0_tilde: torch.Tensor,
        w0_raw: torch.Tensor,
        neuron_slot: torch.Tensor,
        lambda_u: Optional[torch.Tensor] = None,
        layers_subset: Optional[Sequence[int]] = None,
        edge_a_base: Optional[torch.Tensor] = None,
        act_dR_flat: Optional[torch.Tensor] = None,
        act_dW_out_flat: Optional[torch.Tensor] = None,
        S_ref: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Decode static deltas (dW1 [T,L,3072,768], db1 [T,L,3072], dW2 [T,L,768,3072]).
        Supports full-rank ball-partitioned anchor (when act_dR_flat/act_dW_out_flat provided)
        plus learned low-rank residual adjustment, strictly preserving S=0 => dW=0 and lambda_u linearity.
        """
        T = S.shape[0]
        device = S.device
        if edge_a_r.numel() == 0:
            return (
                torch.zeros((T, self.L, 3072, 768), dtype=torch.float32, device=device),
                torch.zeros((T, self.L, 3072), dtype=torch.float32, device=device),
                torch.zeros((T, self.L, 768, 3072), dtype=torch.float32, device=device),
            )

        has_full_base = act_dR_flat is not None and act_dW_out_flat is not None
        if has_full_base:
            a_base = edge_a_base if edge_a_base is not None else edge_a_r
            tp_all = edge_t * (self.L * 3072) + edge_p
            a_sum = torch.zeros((T * self.L * 3072,), dtype=torch.float32, device=device)
            a_sum.index_add_(0, tp_all, a_base)
            ref_s = S_ref if S_ref is not None else self.S_ref[:T]
            s_gate = (S * ref_s).sum(dim=-1) / (ref_s.square().sum(dim=-1) + 1e-12)  # [T, U]

        subset_set = set(int(l) for l in layers_subset) if layers_subset is not None else None
        edge_slot_all = neuron_slot[edge_p]
        if subset_set is not None:
            sub_mask = torch.zeros((edge_a_r.numel(),), dtype=torch.bool, device=device)
            for l in subset_set:
                sub_mask |= edge_slot_all == l
            if not bool(sub_mask.any().item()):
                return (
                    torch.zeros((T, self.L, 3072, 768), dtype=torch.float32, device=device),
                    torch.zeros((T, self.L, 3072), dtype=torch.float32, device=device),
                    torch.zeros((T, self.L, 768, 3072), dtype=torch.float32, device=device),
                )
            edge_t = edge_t[sub_mask]
            edge_p = edge_p[sub_mask]
            edge_u = edge_u[sub_mask]
            edge_a_r = edge_a_r[sub_mask]
            edge_a_w = edge_a_w[sub_mask]
            edge_subphase = edge_subphase[sub_mask]
            edge_slot = edge_slot_all[sub_mask]
        else:
            edge_slot = edge_slot_all

        # Compute normalized p0 descriptor ONCE over the 24,576 physical neurons (never [N_nnz, 1537])
        r0_flat = R0_tilde.view(self.L * 3072, 769)
        w0_flat = w0_raw.permute(0, 2, 1).contiguous().view(self.L * 3072, 768)
        p0_all = torch.cat([F.normalize(r0_flat, dim=-1), F.normalize(w0_flat, dim=-1)], dim=-1)
        p0_feat_all = self.p0_proj(p0_all)
        p0_feat = p0_feat_all[edge_p] + self.neuron_emb(edge_p)
        u_feat = self.u_emb(edge_u)
        gate_e = self.cond_net(torch.cat([u_feat, edge_subphase, p0_feat], dim=-1))  # [N_sub, 64]

        m_e = gate_e * S[edge_t, edge_u]  # strictly zero if S[edge_t, edge_u] == 0
        e_out = self.W_edge(m_e)  # [N_sub, 34], zero bias
        alpha_r = e_out[:, 0]
        zeta_r = e_out[:, 1 : 1 + self.r_ball]
        alpha_w = e_out[:, 1 + self.r_ball]
        zeta_w = e_out[:, 2 + self.r_ball :]

        lam = lambda_u[edge_u] if lambda_u is not None else 1.0
        wr = edge_a_r * lam
        ww = edge_a_w * lam

        dW1_layers: List[torch.Tensor] = []
        db1_layers: List[torch.Tensor] = []
        dW2_layers: List[torch.Tensor] = []
        for l in range(self.L):
            mask_l = edge_slot == l
            if (subset_set is not None and l not in subset_set) or not bool(mask_l.any().item()):
                dW1_layers.append(torch.zeros((T, 3072, 768), dtype=torch.float32, device=device))
                db1_layers.append(torch.zeros((T, 3072), dtype=torch.float32, device=device))
                dW2_layers.append(torch.zeros((T, 768, 3072), dtype=torch.float32, device=device))
                continue
            t_l = edge_t[mask_l]
            i_l = edge_p[mask_l] - l * 3072
            u_l = edge_u[mask_l]
            ti_l = t_l * 3072 + i_l
            wr_l = wr[mask_l]
            ww_l = ww[mask_l]
            zr_l = zeta_r[mask_l]
            zw_l = zeta_w[mask_l]

            V_in_l = self.get_V_in(l)
            V_out_l = self.get_V_out(l)
            r_sub_in = V_in_l.shape[1]
            r_sub_out = V_out_l.shape[1]

            bar_ar = torch.zeros((T * 3072,), dtype=torch.float32, device=device)
            bar_aw = torch.zeros((T * 3072,), dtype=torch.float32, device=device)
            bar_ar.index_add_(0, ti_l, wr_l * alpha_r[mask_l])
            bar_aw.index_add_(0, ti_l, ww_l * alpha_w[mask_l])

            bar_br = torch.zeros((T * 3072, r_sub_in), dtype=torch.float32, device=device)
            bar_bw = torch.zeros((T * 3072, r_sub_out), dtype=torch.float32, device=device)

            # Group edges by unique ball u_id so we never materialize [N_l, r_sub, 16]
            uniq_u, inv, counts = torch.unique(u_l, sorted=True, return_inverse=True, return_counts=True)
            order = torch.argsort(inv)
            ti_s = ti_l[order]
            wzr_s = wr_l[order].unsqueeze(-1) * zr_l[order]
            wzw_s = ww_l[order].unsqueeze(-1) * zw_l[order]

            uniq_u_list = uniq_u.tolist()
            counts_list = counts.tolist()
            Br_l = self.B_r[l]
            Bw_l = self.B_w[l]
            pos = 0
            for idx_u in range(len(uniq_u_list)):
                cnt = counts_list[idx_u]
                u_id = uniq_u_list[idx_u]
                end = pos + cnt
                ti_chunk = ti_s[pos:end]
                beta_r_chunk = wzr_s[pos:end] @ Br_l[u_id].t()
                beta_w_chunk = wzw_s[pos:end] @ Bw_l[u_id].t()
                bar_br.index_add_(0, ti_chunk, beta_r_chunk)
                bar_bw.index_add_(0, ti_chunk, beta_w_chunk)
                pos = end

            dr_tilde = (
                bar_ar.view(T, 3072, 1) * R0_tilde[l].unsqueeze(0)
                + bar_br.view(T, 3072, r_sub_in) @ V_in_l.t()
            )  # [T, 3072, 769]
            dw_raw = (
                bar_aw.view(T, 3072, 1) * w0_raw[l].t().unsqueeze(0)
                + bar_bw.view(T, 3072, r_sub_out) @ V_out_l.t()
            )  # [T, 3072, 768]

            if has_full_base:
                scale_r = torch.zeros((T * 3072,), dtype=torch.float32, device=device)
                scale_w = torch.zeros((T * 3072,), dtype=torch.float32, device=device)
                denom_l = a_sum[t_l * (self.L * 3072) + edge_p[mask_l]].clamp_min(1e-12)
                sg_l = s_gate[t_l, u_l]
                scale_r.index_add_(0, ti_l, (wr_l / denom_l) * sg_l)
                scale_w.index_add_(0, ti_l, (ww_l / denom_l) * sg_l)
                dr_tilde = dr_tilde + scale_r.view(T, 3072, 1) * act_dR_flat[:, l * 3072 : (l + 1) * 3072]
                dw_raw = dw_raw + scale_w.view(T, 3072, 1) * act_dW_out_flat[:, l * 3072 : (l + 1) * 3072]

            dW1_layers.append(dr_tilde[:, :, :-1])
            db1_layers.append(dr_tilde[:, :, -1])
            dW2_layers.append(dw_raw.permute(0, 2, 1))

        return torch.stack(dW1_layers, dim=1), torch.stack(db1_layers, dim=1), torch.stack(dW2_layers, dim=1)
