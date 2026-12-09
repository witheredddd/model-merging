import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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
)


def entmax15(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Exact closed-form vectorized 1.5-entmax along `dim`:
      argmax_p <p, z> + H_1.5(p), where H_1.5(p) = 2 * (1 - sum p_j^1.5).
    Exact property: when max(z) >= 0 and an entry z_u <= max(z) - 2 (e.g. null slot=0 and s_u <= -2),
    tau* >= max(z) - 2 >= z_u so p_u == 0.0 strictly.
    """
    orig_dtype = z.dtype
    z_f = z.float()
    if dim != -1 and dim != z_f.ndim - 1:
        z_f = z_f.movedim(dim, -1)
        moved = True
    else:
        moved = False

    n = z_f.shape[-1]
    z_max = z_f.max(dim=-1, keepdim=True).values
    z_shift = z_f - z_max  # numerical stability; optimal p is translation-invariant
    z_sorted, _ = torch.sort(z_shift, dim=-1, descending=True)

    k = torch.arange(1, n + 1, device=z_f.device, dtype=torch.float32)
    z_cumsum = torch.cumsum(z_sorted, dim=-1)
    z2_cumsum = torch.cumsum(z_sorted * z_sorted, dim=-1)
    mean_k = z_cumsum / k
    var_k = (z2_cumsum / k - mean_k * mean_k).clamp_min(0.0)
    disc = (4.0 / k - var_k).clamp_min(0.0)
    tau_k = mean_k - torch.sqrt(disc)

    # Support size k*: largest k with 4/k - var_k >= 0 and z_sorted[..., k-1] > tau_k
    support = (4.0 / k - var_k >= -1e-7) & (z_sorted > tau_k)
    support[..., 0] = True
    k_star_idx = support.sum(dim=-1, keepdim=True).clamp(min=1, max=n) - 1
    tau_star = torch.gather(tau_k, -1, k_star_idx)

    out = F.relu((z_shift - tau_star) * 0.5)
    out = out * out
    out = out / out.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if moved:
        out = out.movedim(-1, dim)
    return out.to(orig_dtype)


def safe_unit_dir(v: torch.Tensor, eps_thresh: float = 1e-6) -> torch.Tensor:
    """
    Exact unit-norm direction without shrinkage near zero:
      - ||v|| > eps_thresh => v / ||v||  (exact norm == 1.0)
      - ||v|| <= eps_thresh => deterministic basis e_1 = [1, 0, ..., 0]
    """
    norm = torch.sqrt((v * v).sum(dim=-1, keepdim=True))
    is_nz = norm > eps_thresh
    safe_norm = torch.where(is_nz, norm, torch.ones_like(norm))
    e1 = torch.zeros_like(v)
    e1[..., 0] = 1.0
    return torch.where(is_nz, v / safe_norm, e1)


class ParitySeparatedEncoder(nn.Module):
    """
    Task-agnostic, parity-separated encoder Phi_{t,l,i} -> (z_{t,l,i}, p_{t,l,i}, h_sym):
      - Drops domain energy ratios rho (uses A_fp[:, :, :128], so dim_A=128 is independent of T!)
      - Even coordinate branch: z(A, -B) == z(A, B), strictly inside r in [r_safe, r_max]
      - Odd polarity branch:    p(A, -B) == -p(A, B), zero-bias linear odd map + tanh
    """

    def __init__(
        self,
        dim_A: int = 128,
        dim_B: int = 6144,
        dim_B_comp: int = 256,
        pol_dim: int = 32,
        geom_dim: int = 16,
        geometry: str = "lorentz",
        k_cone: float = 0.22,
        r_margin: float = 0.08,
        r_max: float = 3.5,
        free_geometry: bool = False,
    ):
        super().__init__()
        self.dim_A = dim_A
        self.dim_B = dim_B
        self.dim_B_comp = dim_B_comp
        self.pol_dim = pol_dim
        self.geom_dim = geom_dim
        self.geometry = "euclidean" if geometry in ("none", "random_partition") else geometry
        self.k_cone = k_cone
        self.r_safe = (
            math.asinh(2.0 * k_cone) if self.geometry == "lorentz" else 2.0 * k_cone
        ) + r_margin
        self.free_geometry = free_geometry
        self.r_floor = 0.05 if free_geometry else self.r_safe
        self.r_max = r_max
        assert self.r_max > self.r_safe + 0.5

        # Strictly zero-bias odd compression
        self.odd_comp = nn.Linear(dim_B, dim_B_comp, bias=False)
        self.pol_proj = nn.Linear(dim_B_comp, pol_dim, bias=False)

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
        self.rad_head = nn.Sequential(
            nn.Linear(dim_A + 128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        # Initialize radius head near middle-inner shell (~0.9 - 1.2) or near free center (-0.4)
        nn.init.constant_(self.rad_head[-1].bias, -0.4 if free_geometry else -1.2)

    def exp_o(self, v: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_o(v) if self.geometry == "lorentz" else euc_exp_o(v)

    def log_o(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_log_o(p) if self.geometry == "lorentz" else euc_log_o(p)

    def radius(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_radius(p) if self.geometry == "lorentz" else euc_radius(p)

    def dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def forward(self, A_fp: torch.Tensor, B_fp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        A = A_fp[..., : self.dim_A]
        b = self.odd_comp(B_fp)

        # Even branch: strictly invariant to B -> -B
        h_pos = self.psi(torch.cat([A, b], dim=-1))
        h_neg = self.psi(torch.cat([A, -b], dim=-1))
        h_sym = 0.5 * (h_pos + h_neg)  # [..., 128]

        ah = torch.cat([A, h_sym], dim=-1)
        u_dir = safe_unit_dir(self.chi(ah))
        r_min = self.r_floor if getattr(self, "free_geometry", False) else self.r_safe
        r = r_min + (self.r_max - r_min) * torch.sigmoid(self.rad_head(ah))
        z = self.exp_o(r * u_dir)

        # Odd branch: strictly equivariant p(A, -B) == -p(A, B)
        p_code = torch.tanh(self.pol_proj(b))
        return z, p_code, h_sym


class GlobalHyperbolicRouter(nn.Module):
    """
    Unified single-manifold global capability pool (NO birth_slot, NO tier, NO causal_mask):
      - K_max=128 dynamic buffer pool with active_region_mask
      - Dual-bounded balls: rho_u in [rho_min, rho_max], r_u = r_safe + rho_u + (r_max - r_safe - rho_u)*sigmoid(raw)
        algebraically guaranteeing r_u - rho_u >= r_safe AND r_u <= r_max
      - Radius fixed during continuous Adam steps (updated periodically by validation-gated structural ops)
      - Unified score Entmax_1.5([s_i, 0]) + consistent-candidate STE
      - Geometry-aware controls: geometry in {"lorentz", "euclidean", "none"}
    """

    def __init__(
        self,
        K_max: int = 128,
        K_init: int = 32,
        geom_dim: int = 16,
        h_sym_dim: int = 128,
        geometry: str = "lorentz",
        k_cone: float = 0.22,
        r_margin: float = 0.08,
        r_max: float = 3.5,
        rho_min: float = 0.08,
        rho_max: float = 1.10,
        rho_init: float = 0.42,
        tau: float = 0.08,
        freeze_rho: bool = True,
        free_geometry: bool = False,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean", "none", "random_partition")
        self.K_max = K_max
        self.K_init = K_init
        self.D = geom_dim
        self.geometry = geometry
        self.k_cone = k_cone
        self.r_safe = (
            math.asinh(2.0 * k_cone) if geometry == "lorentz" else 2.0 * k_cone
        ) + r_margin
        self.free_geometry = free_geometry
        self.r_floor = 0.05 if free_geometry else None
        self.r_max = r_max
        self.rho_min = rho_min
        self.rho_max = rho_max
        if not free_geometry:
            assert rho_max < (r_max - self.r_safe - 0.1), "rho_max must leave room inside [r_safe, r_max]"
        self.tau = tau
        self.freeze_rho = freeze_rho

        act_mask = torch.zeros(K_max, dtype=torch.bool)
        act_mask[:K_init] = True
        self.register_buffer("active_region_mask", act_mask)
        self.register_buffer("rand_a_hard", torch.empty(0))
        self.register_buffer("rand_null", torch.empty(0))

        # Region direction, bounded center radius above r_safe+rho_u, and bounded ball radius
        self.u_dir_raw = nn.Parameter(torch.randn(K_max, geom_dim) * 0.5)
        self.u_rad_raw = nn.Parameter(torch.full((K_max,), -1.8))
        init_sig = (rho_init - rho_min) / max(rho_max - rho_min, 1e-6)
        init_sig = min(max(init_sig, 1e-3), 1.0 - 1e-3)
        self.raw_rho = nn.Parameter(
            torch.full((K_max,), math.log(init_sig / (1.0 - init_sig))),
            requires_grad=not freeze_rho,
        )

        # Geometry-free control head (only used when geometry == "none"; starts cleanly above null=0)
        if geometry == "none":
            self.nogeom_head = nn.Linear(h_sym_dim, K_max)
            nn.init.normal_(self.nogeom_head.weight, mean=0.0, std=0.05)
            nn.init.constant_(self.nogeom_head.bias, 1.5)
        else:
            self.nogeom_head = None

    def set_freeze_rho(self, flag: bool) -> None:
        self.freeze_rho = flag
        self.raw_rho.requires_grad_(not flag)

    def exp_o(self, v: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_o(v) if self.geometry == "lorentz" else euc_exp_o(v)

    def log_o(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_log_o(p) if self.geometry == "lorentz" else euc_log_o(p)

    def dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def logmap_to_o(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_logmap_to_o(p, q) if self.geometry == "lorentz" else (q - p)

    def get_balls(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (u_centers [K_max, D], r_u [K_max], rho_u [K_max]) satisfying r_u - rho_u >= r_safe (unless free_geometry) and r_u <= r_max."""
        rho_u = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho)
        if getattr(self, "free_geometry", False):
            r_floor = self.r_floor if self.r_floor is not None else 0.05
            r_u = r_floor + (self.r_max - r_floor) * torch.sigmoid(self.u_rad_raw)
        else:
            r_u = self.r_safe + rho_u + (self.r_max - self.r_safe - rho_u) * torch.sigmoid(self.u_rad_raw)
        u_dir = safe_unit_dir(self.u_dir_raw)
        u_centers = self.exp_o(u_dir * r_u.unsqueeze(-1))
        return u_centers, r_u, rho_u

    def set_region_rho(self, u_idx: int, new_rho: float) -> None:
        """Update bounded radius rho_u during discrete structural adjustment step."""
        val = min(max(new_rho, self.rho_min + 1e-4), self.rho_max - 1e-4)
        p = (val - self.rho_min) / (self.rho_max - self.rho_min)
        with torch.no_grad():
            self.raw_rho.data[u_idx] = math.log(p / (1.0 - p))

    def pairwise_dist_sq(
        self, z_pts: torch.Tensor, u_centers: torch.Tensor, chunk_n: int = 16384
    ) -> torch.Tensor:
        """Cancellation-free chunked pairwise squared geodesic distance [..., K_sel]."""
        orig_shape = z_pts.shape[:-1]
        z_flat = z_pts.reshape(-1, self.D)
        N = z_flat.shape[0]
        K_sel = u_centers.shape[0]
        outs: List[torch.Tensor] = []
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n)
            zc = z_flat[s0:s1]
            outs.append(self.dist_sq(zc.unsqueeze(1), u_centers.unsqueeze(0)))
        return torch.cat(outs, dim=0).view(*orig_shape, K_sel)

    @torch.no_grad()
    def init_centers_global(
        self,
        z_pts: torch.Tensor,
        act_mask: torch.Tensor,
        eta_flat: torch.Tensor,
        radius_quantile: float = 0.85,
        radius_scale: float = 1.35,
    ) -> float:
        """
        Global energy-weighted farthest-point initialization across ALL tasks & layers simultaneously
        (no per-layer buckets, no task labels). Sets uniform initial rho_u based on functional coverage scale.
        """
        idx_t, idx_p = torch.where(act_mask)
        z_all = z_pts[idx_t, idx_p]
        w_all = eta_flat[idx_t, idx_p].clamp_min(1e-8)

        act_u = torch.where(self.active_region_mask)[0]
        k_cnt = int(act_u.numel())
        if z_all.numel() == 0 or k_cnt == 0:
            return float(self.rho_min)

        chosen: List[torch.Tensor] = []
        i0 = int(torch.argmax(w_all).item())
        z0 = z_all[i0]
        chosen.append(z0)
        min_d2 = self.dist_sq(z_all, z0.unsqueeze(0))

        for _ in range(1, k_cnt):
            score = min_d2 * torch.sqrt(w_all)
            ik = int(torch.argmax(score).item())
            zk = z_all[ik]
            chosen.append(zk)
            d2k = self.dist_sq(z_all, zk.unsqueeze(0))
            min_d2 = torch.minimum(min_d2, d2k)

        min_d = torch.sqrt(min_d2.clamp_min(0.0))
        q_dist = float(torch.quantile(min_d, radius_quantile).item())
        rho_target = min(max(radius_scale * q_dist, 0.35), self.rho_max - 0.02)
        p_rho = (rho_target - self.rho_min) / (self.rho_max - self.rho_min)
        p_rho = min(max(p_rho, 1e-3), 1.0 - 1e-3)
        self.raw_rho.data.fill_(math.log(p_rho / (1.0 - p_rho)))
        rho_eff = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho.data[0]).item()

        for k, u_t in enumerate(act_u):
            u_id = int(u_t.item())
            tan = self.log_o(chosen[k])
            t_norm = tan.norm().clamp_min(1e-8)
            self.u_dir_raw.data[u_id] = tan / t_norm
            if getattr(self, "free_geometry", False):
                low = self.r_floor if self.r_floor is not None else 0.05
                high = self.r_max - 0.05
                r_tgt = float(t_norm.clamp(min=low, max=high).item())
                frac = (r_tgt - low) / max(self.r_max - low, 1e-6)
            else:
                low = self.r_safe + rho_eff + 0.02
                high = self.r_max - 0.05
                r_tgt = float(t_norm.clamp(min=low, max=high).item())
                frac = (r_tgt - (self.r_safe + rho_eff)) / max(self.r_max - self.r_safe - rho_eff, 1e-6)
            frac = min(max(frac, 1e-3), 1.0 - 1e-3)
            self.u_rad_raw.data[u_id] = math.log(frac / (1.0 - frac))
        return float(rho_eff)

    @torch.no_grad()
    def init_random_partition(
        self,
        act_mask: torch.Tensor,
        target_null_frac: float = 0.05,
        seed: int = 42,
    ) -> None:
        """
        Fixed equal-capacity random neuron partition baseline:
        randomly assigns each active (t, p) RW neuron to one active region with conservation
        sum_u a_{i,u} + a_{i,null} == 1.0.
        """
        T, P = act_mask.shape
        device = act_mask.device
        act_idx = torch.where(self.active_region_mask)[0]
        K_act = int(act_idx.numel())
        gen = torch.Generator(device="cpu").manual_seed(seed)

        a_hard = torch.zeros((T, P, self.K_max), dtype=torch.float32, device=device)
        a_null = torch.ones((T, P), dtype=torch.float32, device=device)

        ti, pi = torch.where(act_mask)
        n_act = int(ti.numel())
        if n_act > 0 and K_act > 0:
            is_null = torch.rand((n_act,), generator=gen) < target_null_frac
            rand_pos = torch.randint(0, K_act, (n_act,), generator=gen).to(device)
            u_pick = act_idx[rand_pos]
            keep = ~is_null.to(device)
            a_hard[ti[keep], pi[keep], u_pick[keep]] = 1.0
            a_null[ti[keep], pi[keep]] = 0.0

        self.rand_a_hard = a_hard
        self.rand_null = a_null

    def route(
        self,
        z_pts: torch.Tensor,
        h_sym: torch.Tensor,
        act_mask: torch.Tensor,
        mode: str = "ste",
        unconstrained_global: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute unified-score Entmax_1.5 + Softmax proxy + STE routing over active global regions and explicit null slot.
        Returns full [T, P, K_max] tensors (inactive regions strictly zero; a_reg.sum(-1) + a_null == 1).
        """
        assert mode in ("soft", "ste", "hard")
        T, P, _ = z_pts.shape
        device = z_pts.device
        u_centers, r_u, rho_u = self.get_balls()
        act_idx = torch.where(self.active_region_mask)[0]
        K_act = int(act_idx.numel())

        if self.geometry == "random_partition":
            assert self.rand_a_hard.numel() > 0, "Call init_random_partition() first"
            a_r = self.rand_a_hard
            a_n = self.rand_null
            scores_r = torch.where(a_r > 0.5, torch.full_like(a_r, 5.0), torch.full_like(a_r, -5.0))
            return {
                "a_reg": a_r,
                "a_null": a_n,
                "a_hard_reg": a_r,
                "a_hard_null": a_n,
                "a_soft_reg": a_r,
                "a_soft_null": a_n,
                "scores_u": scores_r,
                "d2": torch.zeros_like(a_r),
                "u_centers": u_centers,
                "r_u": r_u,
                "rho_u": rho_u,
                "act_idx": act_idx,
            }

        if self.geometry == "none":
            s_act = self.nogeom_head(h_sym)[..., act_idx]
            d2_act = torch.zeros_like(s_act)
        else:
            d2_act = self.pairwise_dist_sq(z_pts, u_centers[act_idx])  # [T, P, K_act]
            rho_act = rho_u[act_idx].view(1, 1, K_act)
            if unconstrained_global:
                # True global Oracle check without artificial null dropout
                s_act = -(d2_act / (rho_act * rho_act)) / 0.25
            else:
                s_act = (1.0 - d2_act / (rho_act * rho_act)) / self.tau - 2.0

        null_val = -1e4 if unconstrained_global else 0.0
        null_col = torch.full((T, P, 1), null_val, dtype=s_act.dtype, device=device)
        s_full = torch.cat([s_act, null_col], dim=-1)

        a_soft_full = F.softmax(s_full, dim=-1)
        if unconstrained_global:
            a_hard_full = a_soft_full
        else:
            a_hard_full = entmax15(s_full, dim=-1)

        if mode == "soft":
            a_use_full = a_soft_full
        elif mode == "hard":
            a_use_full = a_hard_full
        else:
            a_use_full = a_soft_full + (a_hard_full - a_soft_full).detach()

        # Zero inactive neuron instances explicitly (a_reg=0, a_null=1)
        m_act = act_mask.unsqueeze(-1).float()
        a_use_reg_act = a_use_full[..., :K_act] * m_act
        a_use_null = torch.where(act_mask, a_use_full[..., K_act], torch.ones((T, P), device=device))

        a_hard_reg_act = a_hard_full[..., :K_act] * m_act
        a_hard_null = torch.where(act_mask, a_hard_full[..., K_act], torch.ones((T, P), device=device))

        a_soft_reg_act = a_soft_full[..., :K_act] * m_act
        a_soft_null = torch.where(act_mask, a_soft_full[..., K_act], torch.ones((T, P), device=device))

        def _scatter_full(act_t: torch.Tensor, fill_val: float = 0.0) -> torch.Tensor:
            out = torch.full((T, P, self.K_max), fill_val, dtype=act_t.dtype, device=device)
            out[..., act_idx] = act_t
            return out

        return {
            "a_reg": _scatter_full(a_use_reg_act, 0.0),
            "a_null": a_use_null,
            "a_hard_reg": _scatter_full(a_hard_reg_act, 0.0),
            "a_hard_null": a_hard_null,
            "a_soft_reg": _scatter_full(a_soft_reg_act, 0.0),
            "a_soft_null": a_soft_null,
            "scores_u": _scatter_full(s_act, -1e9),
            "d2": _scatter_full(d2_act, 1e6),
            "u_centers": u_centers,
            "r_u": r_u,
            "rho_u": rho_u,
            "act_idx": act_idx,
        }

    def build_consistent_candidates(
        self,
        a_hard_reg_sub: torch.Tensor,
        scores_u_sub: torch.Tensor,
        k_cand: int = 8,
        mode: str = "ste",
        unconstrained_global: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build consistent candidate set C_i = A_i^hard union TopK_u(s_{i,u}) for sampled neurons [N_s, K_max],
        plus explicit residual slot, and evaluate STE / soft / hard weights on C_i union {null}.
        """
        N_s = a_hard_reg_sub.shape[0]
        device = a_hard_reg_sub.device
        act_mask_u = self.active_region_mask.unsqueeze(0).expand(N_s, -1)
        hard_nz = (a_hard_reg_sub > 1e-8) & act_mask_u
        max_hard = int(hard_nz.sum(dim=-1).max().item()) if N_s > 0 else 0
        K_act = int(self.active_region_mask.sum().item())
        m_cand = min(K_act, max(k_cand, max_hard))

        # Prioritize ALL non-zero hard regions first, then highest unified scores among remaining active regions
        prio = torch.where(
            hard_nz,
            scores_u_sub.detach() + 1e4,
            torch.where(act_mask_u, scores_u_sub.detach(), torch.full_like(scores_u_sub, -1e9)),
        )
        cand_idx = torch.topk(prio, k=m_cand, dim=-1).indices  # [N_s, m_cand]
        cand_scores = torch.gather(scores_u_sub, -1, cand_idx)
        cand_scores = torch.where(self.active_region_mask[cand_idx], cand_scores, torch.full_like(cand_scores, -1e9))

        null_val = -1e4 if unconstrained_global else 0.0
        null_col = torch.full((N_s, 1), null_val, dtype=cand_scores.dtype, device=device)
        cand_s_full = torch.cat([cand_scores, null_col], dim=-1)
        a_soft_full = F.softmax(cand_s_full, dim=-1)
        if unconstrained_global:
            a_hard_full = a_soft_full
        else:
            a_hard_full = entmax15(cand_s_full, dim=-1)

        if mode == "soft":
            a_st_full = a_soft_full
        elif mode == "hard":
            a_st_full = a_hard_full
        else:
            a_st_full = a_soft_full + (a_hard_full - a_soft_full).detach()

        return (
            cand_idx,
            a_st_full[..., :m_cand],
            a_st_full[..., m_cand],
            a_hard_full[..., :m_cand],
        )

    def ball_in_cone_exact(
        self,
        u_idx: torch.Tensor,
        v_idx: torch.Tensor,
        u_centers: torch.Tensor,
        rho_u: torch.Tensor,
        delta: float = 0.05,
        for_train: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        EXACT ball-in-cone inclusion: Xi(u, v) + asin(sinh(rho_v)/sinh(d(u,v))) <= omega(u).
          - NEVER uses tanh or clamping on alpha_v.
          - When for_train=False (audit): reports exact infeasible pairs (d <= rho_v or ratio >= 1) + angle violations.
          - When for_train=True: indexes coincident (d2 < 1e-8), invalid (d <= rho_v + delta), and feasible
            subsets SEPARATELY before calling torch.arcsin so autograd NEVER sees NaN from invalid entries!
            Does NOT force parent-child non-overlap (only requires d(u,v) > rho_v + delta).
        """
        device = u_centers.device
        if u_idx.numel() == 0 or self.geometry in ("none", "random_partition"):
            z0 = u_centers.sum() * 0.0
            empty_b = torch.zeros((0,), dtype=torch.bool, device=device)
            return {
                "loss": z0,
                "n_infeasible": torch.tensor(0, device=device),
                "n_angle_viol": torch.tensor(0, device=device),
                "viol_rate": z0,
                "max_margin_viol": z0,
                "infeas_mask": empty_b,
                "viol_mask": empty_b,
            }

        u_s = u_centers[u_idx]
        v_s = u_centers[v_idx]
        rho_v = rho_u[v_idx]
        d2 = self.dist_sq(u_s, v_s)

        if not for_train:
            d_uv = torch.sqrt(d2.clamp_min(0.0))
            if self.geometry == "lorentz":
                sin_arg = torch.sinh(rho_v) / torch.sinh(d_uv).clamp_min(1e-12)
                u_snorm = torch.sqrt((u_s * u_s).sum(dim=-1).clamp_min(1e-12))
            else:
                sin_arg = rho_v / d_uv.clamp_min(1e-12)
                u_snorm = torch.sqrt((u_s * u_s).sum(dim=-1).clamp_min(1e-12))
            infeas = (d_uv <= rho_v) | (sin_arg >= 1.0 - 1e-6)
            feas = ~infeas
            viol_mask = infeas.clone()
            margins = torch.zeros_like(d_uv)
            if bool(feas.any().item()):
                uf, vf = u_s[feas], v_s[feas]
                g_vec = self.logmap_to_o(uf, vf)
                un = torch.sqrt((uf * uf).sum(dim=-1).clamp_min(1e-12))
                e_u = uf / un.unsqueeze(-1)
                g_par = (g_vec * e_u).sum(dim=-1)
                g_perp = torch.sqrt(((g_vec - g_par.unsqueeze(-1) * e_u) ** 2).sum(dim=-1).clamp_min(0.0))
                xi = torch.atan2(g_perp, g_par)
                omega = torch.arcsin((2.0 * self.k_cone / un).clamp(max=1.0 - 1e-6))
                alpha_v = torch.arcsin(sin_arg[feas])
                m_f = xi + alpha_v - omega
                margins[feas] = m_f
                viol_mask[feas] = m_f > 1e-4
            if bool(infeas.any().item()):
                margins[infeas] = (rho_v[infeas] - d_uv[infeas]).clamp_min(0.01) + 1.0
            n_tot = float(u_idx.numel())
            return {
                "loss": F.relu(margins).mean(),
                "n_infeasible": infeas.sum(),
                "n_angle_viol": viol_mask[feas].sum() if bool(feas.any().item()) else torch.tensor(0, device=device),
                "viol_rate": viol_mask.float().mean(),
                "max_margin_viol": F.relu(margins).max(),
                "infeas_mask": infeas,
                "viol_mask": viol_mask,
            }

        # Training mode: strict index separation before sqrt/asin!
        coinc = d2 < 1e-8
        thresh_sq = (rho_v + delta) * (rho_v + delta)
        infeas = (d2 <= thresh_sq) & (~coinc)
        feas = d2 > thresh_sq

        loss_parts: List[torch.Tensor] = []
        n_edges = float(u_idx.numel())
        n_infeas_cnt = int((coinc | infeas).sum().item())
        n_viol_cnt = 0

        if bool(coinc.any().item()):
            # Push coincident child v radially outward along parent direction u_s
            uc = u_s[coinc].detach()
            vc = v_s[coinc]
            rc_tgt = rho_v[coinc].detach() + delta + 0.05
            u_tan = self.log_o(uc)
            u_dir_c = safe_unit_dir(u_tan)
            tgt_vc = self.exp_o(u_tan + rc_tgt.unsqueeze(-1) * u_dir_c)
            d_to_tgt = torch.sqrt(self.dist_sq(vc, tgt_vc) + 1e-12)
            loss_parts.append(d_to_tgt.sum() / n_edges)

        if bool(infeas.any().item()):
            d_inf = torch.sqrt(d2[infeas])  # safe >= 1e-4
            l_inf = rho_v[infeas] + delta - d_inf
            loss_parts.append(l_inf.sum() / n_edges)

        if bool(feas.any().item()):
            uf, vf = u_s[feas], v_s[feas]
            d_f = torch.sqrt(d2[feas])  # strictly > rho_v + delta
            if self.geometry == "lorentz":
                sin_arg_f = torch.sinh(rho_v[feas]) / torch.sinh(d_f)
            else:
                sin_arg_f = rho_v[feas] / d_f
            # Numerical safety: if extreme outer radius still puts sin_arg_f >= 1-1e-6, treat separately without asin
            sub_valid = sin_arg_f < (1.0 - 1e-5)
            if bool(sub_valid.any().item()):
                uv, vv = uf[sub_valid], vf[sub_valid]
                g_vec = self.logmap_to_o(uv, vv)
                un = torch.sqrt((uv * uv).sum(dim=-1).clamp_min(1e-12))
                e_u = uv / un.unsqueeze(-1)
                g_par = (g_vec * e_u).sum(dim=-1)
                g_perp = torch.sqrt(((g_vec - g_par.unsqueeze(-1) * e_u) ** 2).sum(dim=-1) + 1e-12)
                xi = torch.atan2(g_perp, g_par)
                omega = torch.arcsin((2.0 * self.k_cone / un).clamp(max=1.0 - 1e-6))
                alpha_v = torch.arcsin(sin_arg_f[sub_valid])
                m_f = F.relu(xi + alpha_v - omega)
                n_viol_cnt = int((m_f > 1e-4).sum().item())
                loss_parts.append(m_f.sum() / n_edges)
            if bool((~sub_valid).any().item()):
                # Pull distance slightly larger without calling asin on >= 1
                loss_parts.append((2.0 * F.relu(rho_v[feas][~sub_valid] + 2.0 * delta - d_f[~sub_valid])).sum() / n_edges)

        tot_loss = sum(loss_parts) if loss_parts else (u_centers.sum() * 0.0)
        return {
            "loss": tot_loss,
            "n_infeasible": torch.tensor(n_infeas_cnt, device=device),
            "n_angle_viol": torch.tensor(n_viol_cnt, device=device),
            "viol_rate": torch.tensor(float(n_infeas_cnt + n_viol_cnt) / max(1.0, n_edges), device=device),
            "max_margin_viol": tot_loss.detach(),
        }


def reset_optimizer_slots(
    optimizer: torch.optim.Optimizer,
    slot_param_pairs: Iterable[Tuple[torch.Tensor, Sequence[int]]],
) -> None:
    """
    Cleanly zero AdamW first/second moments (`exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`)
    on modified/reactivated buffer slots along dim 0 so dormant slots never carry stale momentum.
    """
    if optimizer is None:
        return
    for param, slots in slot_param_pairs:
        if len(slots) == 0:
            continue
        state = optimizer.state.get(param, None)
        if not state:
            continue
        idx = torch.as_tensor(list(slots), dtype=torch.long, device=param.device)
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in state and isinstance(state[key], torch.Tensor):
                state[key].index_fill_(0, idx, 0.0)
