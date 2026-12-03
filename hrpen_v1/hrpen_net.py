import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lorentz_ops import (
    euc_busemann,
    euc_dist_sq,
    euc_exp_from_o_tangent,
    euc_exp_o,
    euc_log_o,
    euc_logmap_to_o,
    lorentz_busemann,
    lorentz_dist_sq,
    lorentz_exp_from_o_tangent,
    lorentz_exp_o,
    lorentz_log_o,
    lorentz_logmap_to_o,
    lorentz_radius,
    smooth_bound,
)


class HRPENNetwork(nn.Module):
    """
    HRPEN v1.1: Hyperbolic Residual Parameter Evolution Network
    (and isomorphic HRPEN-Euc control with identical param count & compute budget).

    Four operators:
      1. P^(0) = E_theta(W_0)                -> 49,152 dual-role (R/W) positions in L_1^d (or R^d)
      2. M_t^(s) = K_H(P_t^(s), z_t)         -> Dynamic 32-neighbor bipartite directional interaction
      3. P_t^(s+1) = R_theta(P_t^(s), M_t)   -> 3-step zero-ref tangent residual evolution (step-shared)
      4. dW_t = D_theta(W_0, P^(0), P_t^(S)) -> Weight-conditioned Softplus differential decoder
    """

    def __init__(
        self,
        clip_visual: nn.Module,
        num_tasks: int = 4,
        geom_dim: int = 32,
        cond_dim: int = 16,
        num_evo_steps: int = 3,
        num_neighbors: int = 32,
        num_dyn_knn: int = 16,
        num_raw_compat: int = 8,
        num_explore: int = 8,
        step_eta_max: float = 0.5,
        geometry: str = "lorentz",
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
        init_radius_target: float = 0.95,
        init_task_std: float = 0.2,
        init_scale_s: float = 0.30,
        scale_s_max: float = 2.0,
        tau_bounds: Tuple[float, float] = (0.1, 4.0),
        ablate_cross_unit: bool = False,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        assert num_dyn_knn + num_raw_compat + num_explore == num_neighbors
        self.geometry = geometry
        self.num_tasks = num_tasks
        self.d = geom_dim
        self.cond_dim = cond_dim
        self.S = num_evo_steps
        self.K_nbr = num_neighbors
        self.K_dyn = num_dyn_knn
        self.K_raw = num_raw_compat
        self.K_exp = num_explore
        self.step_eta_max = float(step_eta_max)
        self.block_indices = block_indices
        self.L = len(block_indices)
        self.M = 3072
        self.N = self.L * self.M  # 24,576 native MLP neurons
        self.scale_s_max = float(scale_s_max)
        self.tau_min, self.tau_max = tau_bounds
        self.ablate_cross_unit = ablate_cross_unit
        self.use_checkpoint = use_checkpoint

        # 1. Extract static B5-B12 MLP carrier descriptors and raw read/write compatibility
        q0_list, w1_list, w2_list, w1_norms, w2_norms, layer_ids = [], [], [], [], [], []
        with torch.no_grad():
            for slot, idx in enumerate(block_indices):
                mlp = clip_visual.transformer.resblocks[idx].mlp
                w1 = mlp.c_fc.weight.detach().float().cpu()         # [3072, 768]
                w2 = mlp.c_proj.weight.detach().float().cpu()       # [768, 3072]
                b1 = mlp.c_fc.bias.detach().float().cpu().unsqueeze(-1)
                q0_l = torch.cat([w1, w2.t(), b1], dim=-1)    # [3072, 1537]
                q0_list.append(q0_l)
                w1_list.append(w1)
                w2_list.append(w2.t())
                w1_norms.append(torch.linalg.norm(w1, ord="fro"))
                w2_norms.append(torch.linalg.norm(w2, ord="fro"))
                layer_ids.append(torch.full((self.M,), slot, dtype=torch.long))

            q0 = torch.cat(q0_list, dim=0)  # [24576, 1537]
            q0_norm = (q0 - q0.mean(dim=0, keepdim=True)) / q0.std(dim=0, keepdim=True).clamp_min(1e-6)
            wR_unit = F.normalize(torch.cat(w1_list, dim=0), p=2, dim=-1, eps=1e-8)  # [24576, 768]
            wW_unit = F.normalize(torch.cat(w2_list, dim=0), p=2, dim=-1, eps=1e-8)  # [24576, 768]
            l_ids = torch.cat(layer_ids, dim=0)

            # Precompute static top-K_raw compatible indices by |C_{ij}^0| (excluding self j==i)
            c0_rw_idx = torch.empty((self.N, self.K_raw), dtype=torch.long)
            c0_wr_idx = torch.empty((self.N, self.K_raw), dtype=torch.long)
            best_wr_abs = torch.full((self.N, self.K_raw), -1.0)
            chunk = 2048
            for start in range(0, self.N, chunk):
                end = min(start + chunk, self.N)
                sim = wR_unit[start:end] @ wW_unit.t()  # [C, 24576]
                abs_sim = sim.abs()
                row_idx = torch.arange(start, end)
                abs_sim[torch.arange(end - start), row_idx] = -1.0
                _, top_rw = torch.topk(abs_sim, k=self.K_raw, dim=1, largest=True)
                c0_rw_idx[start:end] = top_rw

                val_wr, idx_wr_local = torch.topk(abs_sim, k=self.K_raw, dim=0, largest=True)  # [K_raw, 24576]
                idx_wr_global = idx_wr_local.t() + start  # [24576, K_raw]
                val_wr_t = val_wr.t()  # [24576, K_raw]
                cand_val = torch.cat([best_wr_abs, val_wr_t], dim=1)
                cand_idx = torch.cat([c0_wr_idx, idx_wr_global], dim=1)
                top_val, sel = torch.topk(cand_val, k=self.K_raw, dim=1, largest=True)
                best_wr_abs = top_val
                c0_wr_idx = torch.gather(cand_idx, 1, sel)

            # Fixed deterministic stratified cross-layer exploratory pattern for eval & fallback
            exp_pattern = torch.empty((self.N, self.K_exp), dtype=torch.long)
            for i in range(self.N):
                li = i // self.M
                mi = i % self.M
                other_layers = [l for l in range(self.L) if l != li]
                for e_k in range(self.K_exp):
                    target_l = other_layers[e_k % len(other_layers)]
                    target_m = (mi + (e_k * 389 + li * 131 + 17)) % self.M
                    exp_pattern[i, e_k] = target_l * self.M + target_m

        self.register_buffer("Q0_norm", q0_norm)
        self.register_buffer("wR_unit", wR_unit)
        self.register_buffer("wW_unit", wW_unit)
        self.register_buffer("layer_ids", l_ids)
        self.register_buffer("w1_base_norms", torch.stack(w1_norms))
        self.register_buffer("w2_base_norms", torch.stack(w2_norms))
        self.register_buffer("c0_rw_idx", c0_rw_idx)
        self.register_buffer("c0_wr_idx", c0_wr_idx)
        self.register_buffer("exp_pattern", exp_pattern)

        # 2. Shared trainable carrier encoder E_theta -> f_i [24576, 128] & initial anchors [24576, 32]
        self.layer_emb = nn.Embedding(self.L, 16)
        self.role_emb = nn.Embedding(2, 16)  # 0: Read, 1: Write
        self.enc_trunk = nn.Sequential(
            nn.Linear(1537 + 16, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
        )
        self.anchor_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(128 + 16, 64),
            nn.SiLU(),
            nn.Linear(64, geom_dim),
        )
        # Calibrate anchor_head output scale so initial radii lie cleanly in [0.7, 1.2]
        with torch.no_grad():
            f_tmp = self.enc_trunk(torch.cat([q0_norm, self.layer_emb(l_ids)], dim=-1))
            r_emb0 = self.role_emb(torch.zeros(self.N, dtype=torch.long))
            v_tmp = self.anchor_head(torch.cat([f_tmp, r_emb0], dim=-1))
            cur_r_mean = float(torch.linalg.norm(v_tmp, dim=-1).mean().item())
            scale_factor = init_radius_target / max(cur_r_mean, 1e-6)
            self.anchor_head[-1].weight.mul_(scale_factor)
            self.anchor_head[-1].bias.mul_(scale_factor)

        # 3. Task condition vectors z_t in R^{16} (non-zero init, zero weight decay)
        self.task_conds = nn.ParameterList([
            nn.Parameter(torch.randn(cond_dim) * init_task_std)
            for _ in range(num_tasks)
        ])

        # 4. Self structural reference H_theta(f_i, log_o(p_R), log_o(p_W)) -> [N, 64] (NO z_t!)
        self.self_ref_net = nn.Sequential(
            nn.Linear(128 + 2 * geom_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )

        # 5. Boundary direction generator F_xi (ONLY place where z_t enters)
        self.xi_base_head = nn.Linear(128 + 16, geom_dim)
        self.xi_task_net = nn.Sequential(
            nn.Linear(64 + cond_dim + 16, 64),
            nn.SiLU(),
            nn.Linear(64, geom_dim),
        )

        # 6. Bipartite geometric kernel scales (bounded, role-specific) and message networks
        self.raw_tau_d = nn.Parameter(torch.zeros(2))  # [R, W]
        self.raw_tau_B = nn.Parameter(torch.zeros(2))  # [R, W]
        # Initialize tau_d = 1.0, tau_B = 1.0
        init_tau_p = (1.0 - self.tau_min) / (self.tau_max - self.tau_min)
        init_raw_tau = math.log(init_tau_p / (1.0 - init_tau_p))
        with torch.no_grad():
            self.raw_tau_d.fill_(init_raw_tau)
            self.raw_tau_B.fill_(init_raw_tau)

        # Neighbor value F_value(f_j, log_o(p_j), role_j) -> [N, 32]
        self.value_net = nn.Sequential(
            nn.Linear(128 + geom_dim + 16, 48),
            nn.SiLU(),
            nn.Linear(48, 32),
        )
        # Neighbor message h_{ij} = [log_ij (32), val_j (32), C0_{ij} (1)] -> dim 65
        msg_dim = geom_dim + 32 + 1

        # 7. Shared nonlinear residual velocity operator F_theta(h_self, m_i, role) -> R^d (NO z_t!)
        self.res_net = nn.Sequential(
            nn.Linear(64 + msg_dim + 16, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, geom_dim),
        )

        # 8. Weight-conditioned Softplus differential decoder
        # b_i^R = C_R(f_i), b_i^W = C_W(f_i) in R^{768}, initialized with cross-neuron Std_i(b_{i,j}) ~ 1.2
        self.cond_R = nn.Linear(128, 768)
        self.cond_W = nn.Linear(128, 768)
        with torch.no_grad():
            f_tmp = self.enc_trunk(torch.cat([q0_norm, self.layer_emb(l_ids)], dim=-1))
            f_std = float(f_tmp.std(dim=0).mean().clamp_min(1e-4).item())
            nn.init.normal_(self.cond_R.weight, std=1.2 / (math.sqrt(128) * f_std))
            nn.init.zeros_(self.cond_R.bias)
            nn.init.normal_(self.cond_W.weight, std=1.2 / (math.sqrt(128) * f_std))
            nn.init.zeros_(self.cond_W.bias)

        p_r = torch.empty(768, geom_dim)
        p_w = torch.empty(768, geom_dim)
        nn.init.normal_(p_r, std=1.0 / math.sqrt(geom_dim))
        nn.init.normal_(p_w, std=1.0 / math.sqrt(geom_dim))
        self.P_R = nn.Parameter(p_r)
        self.P_W = nn.Parameter(p_w)

        self.s_R = nn.Parameter(torch.full((self.L,), float(init_scale_s)))
        self.s_W = nn.Parameter(torch.full((self.L,), float(init_scale_s)))

    # --- Geometry dispatch ---
    def _exp_o(self, v: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_o(v) if self.geometry == "lorentz" else euc_exp_o(v)

    def _log_o(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_log_o(p) if self.geometry == "lorentz" else euc_log_o(p)

    def _dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def _logmap_to_o(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_logmap_to_o(p, q) if self.geometry == "lorentz" else euc_logmap_to_o(p, q)

    def _exp_from_o(self, p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_from_o_tangent(p, u) if self.geometry == "lorentz" else euc_exp_from_o_tangent(p, u)

    def _busemann(self, p: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return lorentz_busemann(p, xi) if self.geometry == "lorentz" else euc_busemann(p, xi)

    def _tau_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        tau_d = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau_d)
        tau_B = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau_B)
        return tau_d, tau_B

    def encode_initial_state(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute shared carrier features f [N, 128] and initial anchor positions pR0, pW0 [N, d]."""
        f = self.enc_trunk(torch.cat([self.Q0_norm, self.layer_emb(self.layer_ids)], dim=-1))
        r_emb = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
        w_emb = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
        vR0 = self.anchor_head(torch.cat([f, r_emb], dim=-1))
        vW0 = self.anchor_head(torch.cat([f, w_emb], dim=-1))
        return f, self._exp_o(vR0), self._exp_o(vW0)

    @torch.no_grad()
    def retrieve_dynamic_neighbors(
        self, pR: torch.Tensor, pW: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single bidirectional chunked cross-pool retrieval (24576 x 24576 in 2048 chunks = 192 MiB).
        Strictly deterministic in eval() mode; excludes self-index j == i.
        Returns:
          nbr_R: [N, 32] write-pool neighbor indices for each read node
          c0_R:  [N, 32] signed raw compatibility C_{ij}^0
          nbr_W: [N, 32] read-pool neighbor indices for each write node
          c0_W:  [N, 32] signed raw compatibility C_{ji}^0
        """
        device = pR.device
        pR_f, pW_f = pR.detach().float(), pW.detach().float()
        chunk = 2048

        if self.geometry == "lorentz":
            pR0 = torch.sqrt(1.0 + (pR_f * pR_f).sum(dim=-1, keepdim=True))
            pW0 = torch.sqrt(1.0 + (pW_f * pW_f).sum(dim=-1, keepdim=True))
        else:
            pR_sq = (pR_f * pR_f).sum(dim=-1, keepdim=True)
            pW_sq = (pW_f * pW_f).sum(dim=-1).unsqueeze(0)

        dyn_R = torch.empty((self.N, self.K_dyn), dtype=torch.long, device=device)
        best_score_W = torch.full((self.N, self.K_dyn), float("inf"), device=device)
        dyn_W = torch.empty((self.N, self.K_dyn), dtype=torch.long, device=device)

        for start in range(0, self.N, chunk):
            end = min(start + chunk, self.N)
            if self.geometry == "lorentz":
                # Monotonic in geodesic distance: p0 * q0 - <p_s, q_s>
                score = pR0[start:end] @ pW0.t() - pR_f[start:end] @ pW_f.t()
            else:
                score = pR_sq[start:end] + pW_sq - 2.0 * (pR_f[start:end] @ pW_f.t())
            row_idx = torch.arange(start, end, device=device)
            score[torch.arange(end - start, device=device), row_idx] = float("inf")

            _, top_r = torch.topk(score, k=self.K_dyn, dim=1, largest=False)
            dyn_R[start:end] = top_r

            val_w, idx_w_local = torch.topk(score, k=self.K_dyn, dim=0, largest=False)
            idx_w_global = idx_w_local.t() + start
            cand_score = torch.cat([best_score_W, val_w.t()], dim=1)
            cand_idx = torch.cat([dyn_W, idx_w_global], dim=1)
            top_val_w, sel_w = torch.topk(cand_score, k=self.K_dyn, dim=1, largest=False)
            best_score_W = top_val_w
            dyn_W = torch.gather(cand_idx, 1, sel_w)

        if self.training:
            # Random cross-layer exploratory indices during training (excluding self layer)
            rand_l_off = torch.randint(1, self.L, (self.N, self.K_exp), device=device)
            tgt_l_R = (self.layer_ids.unsqueeze(1) + rand_l_off) % self.L
            exp_R = tgt_l_R * self.M + torch.randint(0, self.M, (self.N, self.K_exp), device=device)
            rand_l_off_W = torch.randint(1, self.L, (self.N, self.K_exp), device=device)
            tgt_l_W = (self.layer_ids.unsqueeze(1) + rand_l_off_W) % self.L
            exp_W = tgt_l_W * self.M + torch.randint(0, self.M, (self.N, self.K_exp), device=device)
        else:
            exp_R = self.exp_pattern
            exp_W = self.exp_pattern

        nbr_R = torch.cat([dyn_R, self.c0_rw_idx, exp_R], dim=1)  # [N, 32]
        nbr_W = torch.cat([dyn_W, self.c0_wr_idx, exp_W], dim=1)  # [N, 32]

        # Signed C0 compatibilities computed in chunks (zero extra VRAM)
        c0_R = torch.empty((self.N, self.K_nbr), dtype=torch.float32, device=device)
        c0_W = torch.empty((self.N, self.K_nbr), dtype=torch.float32, device=device)
        for start in range(0, self.N, chunk):
            end = min(start + chunk, self.N)
            c0_R[start:end] = (self.wR_unit[start:end].unsqueeze(1) * self.wW_unit[nbr_R[start:end]]).sum(dim=-1)
            c0_W[start:end] = (self.wW_unit[start:end].unsqueeze(1) * self.wR_unit[nbr_W[start:end]]).sum(dim=-1)

        return nbr_R, c0_R, nbr_W, c0_W

    def _evolve_one_step(
        self,
        f: torch.Tensor,
        pR: torch.Tensor,
        pW: torch.Tensor,
        z_t: torch.Tensor,
        nbr_R: torch.Tensor,
        c0_R: torch.Tensor,
        nbr_W: torch.Tensor,
        c0_W: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single shared-parameter evolution step (checkpoint-safe, deterministic given nbr_R/nbr_W)."""
        logR = self._log_o(pR)
        logW = self._log_o(pW)
        # Self structural reference (no z_t!)
        h_self = self.self_ref_net(torch.cat([f, logR, logW], dim=-1))  # [N, 64]

        r_emb = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
        w_emb = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)

        # Boundary directions xi_t and xi_0 (ONLY entry point of z_t; z=0 => diff == 0 strictly)
        a_R = F.normalize(self.xi_base_head(torch.cat([f, r_emb], dim=-1)), p=2, dim=-1, eps=1e-8)
        a_W = F.normalize(self.xi_base_head(torch.cat([f, w_emb], dim=-1)), p=2, dim=-1, eps=1e-8)

        z_b = z_t.unsqueeze(0).expand(self.N, -1)
        z_0 = torch.zeros_like(z_b)

        tR_t = self.xi_task_net(torch.cat([h_self, z_b, r_emb], dim=-1)) - self.xi_task_net(torch.cat([h_self, z_0, r_emb], dim=-1))
        tW_t = self.xi_task_net(torch.cat([h_self, z_b, w_emb], dim=-1)) - self.xi_task_net(torch.cat([h_self, z_0, w_emb], dim=-1))
        xi_R_t = F.normalize(a_R + tR_t, p=2, dim=-1, eps=1e-8)
        xi_W_t = F.normalize(a_W + tW_t, p=2, dim=-1, eps=1e-8)
        xi_R_0 = F.normalize(a_R, p=2, dim=-1, eps=1e-8)
        xi_W_0 = F.normalize(a_W, p=2, dim=-1, eps=1e-8)

        # Neighbor values (independent of z_t)
        val_W = self.value_net(torch.cat([f, logW, w_emb], dim=-1))  # [N, 32]
        val_R = self.value_net(torch.cat([f, logR, r_emb], dim=-1))  # [N, 32]
        tau_d, tau_B = self._tau_scales()

        def aggregate_dir(p_src, p_pool, nbr_idx, c0_val, val_pool, xi_t, xi_0, role_id):
            p_nbr = p_pool[nbr_idx]  # [N, K, d]
            p_exp = p_src.unsqueeze(1).expand(-1, self.K_nbr, -1)
            d2 = self._dist_sq(p_exp, p_nbr)  # [N, K]
            loc_kern = torch.exp(-d2 / (2.0 * (tau_d[role_id] ** 2)))  # [N, K]
            log_ij = self._logmap_to_o(p_exp, p_nbr)  # [N, K, d]
            msg = torch.cat([log_ij, val_pool[nbr_idx], c0_val.unsqueeze(-1)], dim=-1)  # [N, K, 65]

            # Task branch Busemann difference
            b_self_t = self._busemann(p_src, xi_t).unsqueeze(1)  # [N, 1]
            b_nbr_t = self._busemann(p_nbr, xi_t.unsqueeze(1).expand(-1, self.K_nbr, -1))  # [N, K]
            k_t = loc_kern * torch.sigmoid((b_self_t - b_nbr_t) / tau_B[role_id])

            # Zero-ref branch Busemann difference (identical p_src, p_nbr, nbr_idx, loc_kern)
            b_self_0 = self._busemann(p_src, xi_0).unsqueeze(1)
            b_nbr_0 = self._busemann(p_nbr, xi_0.unsqueeze(1).expand(-1, self.K_nbr, -1))
            k_0 = loc_kern * torch.sigmoid((b_self_0 - b_nbr_0) / tau_B[role_id])

            if self.ablate_cross_unit:
                k_t = k_t * 0.0
                k_0 = k_0 * 0.0

            m_t = (k_t.unsqueeze(-1) * msg).sum(dim=1) / (1.0 + k_t.sum(dim=1, keepdim=True))
            m_0 = (k_0.unsqueeze(-1) * msg).sum(dim=1) / (1.0 + k_0.sum(dim=1, keepdim=True))
            return m_t, m_0

        mR_t, mR_0 = aggregate_dir(pR, pW, nbr_R, c0_R, val_W, xi_R_t, xi_R_0, role_id=0)
        mW_t, mW_0 = aggregate_dir(pW, pR, nbr_W, c0_W, val_R, xi_W_t, xi_W_0, role_id=1)

        # Residual velocity F_theta(h_self, m_t, role) - F_theta(h_self, m_0, role) (NO z_t!)
        uR = self.res_net(torch.cat([h_self, mR_t, r_emb], dim=-1)) - self.res_net(torch.cat([h_self, mR_0, r_emb], dim=-1))
        uW = self.res_net(torch.cat([h_self, mW_t, w_emb], dim=-1)) - self.res_net(torch.cat([h_self, mW_0, w_emb], dim=-1))

        pR_next = self._exp_from_o(pR, smooth_bound(uR, self.step_eta_max))
        pW_next = self._exp_from_o(pW, smooth_bound(uW, self.step_eta_max))
        return pR_next, pW_next

    def decode_deltas(
        self, f: torch.Tensor, pR0: torch.Tensor, pW0: torch.Tensor, pRS: torch.Tensor, pWS: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Relative-anchor Softplus differential decoder (zero-exact at delta=0, neuron-conditioned Jacobian).
        Returns dW1 [L, M, 768], dW2 [L, 768, M], delta_R [N, d], delta_W [N, d].
        """
        delta_R = self._logmap_to_o(pR0, pRS)  # [N, d]
        delta_W = self._logmap_to_o(pW0, pWS)  # [N, d]

        b_R = self.cond_R(f).view(self.L, self.M, 768)
        b_W = self.cond_W(f).view(self.L, self.M, 768)
        dR = delta_R.view(self.L, self.M, self.d)
        dW = delta_W.view(self.L, self.M, self.d)

        sR = self.s_R.clamp(min=1e-4, max=self.scale_s_max).view(self.L, 1, 1)
        sW = self.s_W.clamp(min=1e-4, max=self.scale_s_max).view(self.L, 1, 1)

        # Process layer-by-layer to avoid allocating [8, 3072, 768] intermediates simultaneously
        dw1_layers, dw2_layers = [], []
        for l in range(self.L):
            proj_r = F.linear(dR[l], self.P_R)  # [M, 768]
            dw1_l = sR[l] * (F.softplus(b_R[l] + proj_r) - F.softplus(b_R[l]))
            dw1_layers.append(dw1_l)

            proj_w = F.linear(dW[l], self.P_W)  # [M, 768]
            dw2_l = sW[l] * (F.softplus(b_W[l] + proj_w) - F.softplus(b_W[l]))
            dw2_layers.append(dw2_l.t().contiguous())

        return torch.stack(dw1_layers, dim=0), torch.stack(dw2_layers, dim=0), delta_R, delta_W

    def forward_task_deltas(
        self, task_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """End-to-end differentiable forward generating static deltas for task `task_id`."""
        with torch.amp.autocast(device_type=self.Q0_norm.device.type, enabled=False):
            f, pR0, pW0 = self.encode_initial_state()
            pR, pW = pR0, pW0
            z_t = self.task_conds[task_id]

            for _ in range(self.S):
                nbr_R, c0_R, nbr_W, c0_W = self.retrieve_dynamic_neighbors(pR, pW)
                if self.use_checkpoint and torch.is_grad_enabled():
                    pR, pW = checkpoint(
                        self._evolve_one_step, f, pR, pW, z_t, nbr_R, c0_R, nbr_W, c0_W, use_reentrant=False
                    )
                else:
                    pR, pW = self._evolve_one_step(f, pR, pW, z_t, nbr_R, c0_R, nbr_W, c0_W)

            dW1, dW2, delta_R, delta_W = self.decode_deltas(f, pR0, pW0, pR, pW)

            with torch.no_grad():
                dW1_norms = torch.linalg.norm(dW1.reshape(self.L, -1), dim=-1)
                dW2_norms = torch.linalg.norm(dW2.reshape(self.L, -1), dim=-1)
                eta_all = torch.sqrt(dW1_norms ** 2 + dW2_norms ** 2) / torch.sqrt(
                    self.w1_base_norms ** 2 + self.w2_base_norms ** 2
                )
                r0_R = lorentz_radius(pR0) if self.geometry == "lorentz" else torch.linalg.norm(pR0, dim=-1)
                r0_W = lorentz_radius(pW0) if self.geometry == "lorentz" else torch.linalg.norm(pW0, dim=-1)
                rS_R = lorentz_radius(pR) if self.geometry == "lorentz" else torch.linalg.norm(pR, dim=-1)
                rS_W = lorentz_radius(pW) if self.geometry == "lorentz" else torch.linalg.norm(pW, dim=-1)
                tau_d, tau_B = self._tau_scales()
                info = {
                    "r0_R": r0_R,
                    "r0_W": r0_W,
                    "rS_R": rS_R,
                    "rS_W": rS_W,
                    "delta_R_norm": torch.linalg.norm(delta_R, dim=-1),
                    "delta_W_norm": torch.linalg.norm(delta_W, dim=-1),
                    "eta_layer": eta_all,
                    "tau_d": tau_d.detach(),
                    "tau_B": tau_B.detach(),
                }
            return dW1, dW2, info

    @torch.no_grad()
    def _sparse_union_rel_diff(
        self, nbr_a: torch.Tensor, k_a: torch.Tensor, nbr_b: torch.Tensor, k_b: torch.Tensor
    ) -> float:
        """Exact ||K_b - K_a||_F / (||K_a||_F + 1e-8) on the union of two sparse [N, K] edge sets."""
        device = k_a.device
        row_ids = torch.arange(self.N, device=device).unsqueeze(1).expand(self.N, self.K_nbr)
        keys_a = (row_ids * self.N + nbr_a).reshape(-1)
        keys_b = (row_ids * self.N + nbr_b).reshape(-1)
        keys_all = torch.cat([keys_a, keys_b], dim=0)
        uniq_keys, inv = torch.unique(keys_all, return_inverse=True)
        n_edges = uniq_keys.shape[0]
        va = torch.zeros(n_edges, device=device, dtype=torch.float32)
        vb = torch.zeros(n_edges, device=device, dtype=torch.float32)
        va.scatter_add_(0, inv[: keys_a.numel()], k_a.reshape(-1).float())
        vb.scatter_add_(0, inv[keys_a.numel() :], k_b.reshape(-1).float())
        return float((torch.linalg.norm(vb - va) / (torch.linalg.norm(va) + 1e-8)).item())

    @torch.no_grad()
    def forward_task_deltas_at_step(self, task_id: int, stop_step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode static FP32 deltas from intermediate evolution step `stop_step` in {1..S}."""
        was_training = self.training
        self.eval()
        try:
            f, pR0, pW0 = self.encode_initial_state()
            pR, pW = pR0, pW0
            z_t = self.task_conds[task_id]
            for _ in range(stop_step):
                nbr_R, c0_R, nbr_W, c0_W = self.retrieve_dynamic_neighbors(pR, pW)
                pR, pW = self._evolve_one_step(f, pR, pW, z_t, nbr_R, c0_R, nbr_W, c0_W)
            dW1, dW2, _, _ = self.decode_deltas(f, pR0, pW0, pR, pW)
            return dW1.float(), dW2.float()
        finally:
            self.train(was_training)

    @torch.no_grad()
    def collect_evolution_diagnostics(
        self, task_id: int, include_snapshot: bool = False
    ) -> Dict:
        """Pure observational telemetry across evolution steps s=0..S (zero training side-effects)."""
        was_training = self.training
        self.eval()
        try:
            f, pR0, pW0 = self.encode_initial_state()
            pR, pW = pR0, pW0
            z_t = self.task_conds[task_id]
            r_emb = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
            w_emb = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
            tau_d, tau_B = self._tau_scales()
            l_src = self.layer_ids.unsqueeze(1).expand(self.N, self.K_nbr)

            def _step_dist(pa, pb):
                d2 = self._dist_sq(pa, pb)
                return float(torch.sqrt(d2.clamp_min(0.0)).mean().item())

            def _rad_stats(p):
                r = lorentz_radius(p) if self.geometry == "lorentz" else torch.linalg.norm(p, dim=-1)
                return {"mean": float(r.mean().item()), "std": float(r.std().item()), "max": float(r.max().item())}

            dp_R, dp_W = [], []
            dk_R, dk_W = [], []
            turn_R, turn_W = [], []
            pr_R, pr_W = [], []
            cross_R, cross_W = [], []
            buse_stats = []
            radii_R = [_rad_stats(pR0)]
            radii_W = [_rad_stats(pW0)]

            prev_nbr_R = prev_k_R = prev_nbr_W = prev_k_W = None
            snap_steps = []

            for s in range(self.S):
                nbr_R, c0_R, nbr_W, c0_W = self.retrieve_dynamic_neighbors(pR, pW)

                logR, logW = self._log_o(pR), self._log_o(pW)
                h_self = self.self_ref_net(torch.cat([f, logR, logW], dim=-1))
                a_R = F.normalize(self.xi_base_head(torch.cat([f, r_emb], dim=-1)), p=2, dim=-1, eps=1e-8)
                a_W = F.normalize(self.xi_base_head(torch.cat([f, w_emb], dim=-1)), p=2, dim=-1, eps=1e-8)
                z_b = z_t.unsqueeze(0).expand(self.N, -1)
                z_0 = torch.zeros_like(z_b)
                tR_t = self.xi_task_net(torch.cat([h_self, z_b, r_emb], dim=-1)) - self.xi_task_net(torch.cat([h_self, z_0, r_emb], dim=-1))
                tW_t = self.xi_task_net(torch.cat([h_self, z_b, w_emb], dim=-1)) - self.xi_task_net(torch.cat([h_self, z_0, w_emb], dim=-1))
                xi_R_t = F.normalize(a_R + tR_t, p=2, dim=-1, eps=1e-8)
                xi_W_t = F.normalize(a_W + tW_t, p=2, dim=-1, eps=1e-8)

                def _inspect_dir(p_src, p_pool, nbr_idx, xi_t, role_id):
                    p_nbr = p_pool[nbr_idx]
                    p_exp = p_src.unsqueeze(1).expand(-1, self.K_nbr, -1)
                    d2 = self._dist_sq(p_exp, p_nbr)
                    loc_k = torch.exp(-d2 / (2.0 * (tau_d[role_id] ** 2)))
                    b_diff = self._busemann(p_src, xi_t).unsqueeze(1) - self._busemann(p_nbr, xi_t.unsqueeze(1).expand(-1, self.K_nbr, -1))
                    sig_b = torch.sigmoid(b_diff / tau_B[role_id])
                    k_mat = loc_k * sig_b

                    k_sum = k_mat.sum(dim=1)
                    k_sq_sum = (k_mat * k_mat).sum(dim=1)
                    pr = (k_sum * k_sum) / (k_sq_sum + 1e-12)

                    l_nbr = self.layer_ids[nbr_idx]
                    tot_w = float(k_sum.sum().item()) + 1e-12
                    w_early = float(k_mat[l_nbr < l_src].sum().item()) / tot_w
                    w_same = float(k_mat[l_nbr == l_src].sum().item()) / tot_w
                    w_late = float(k_mat[l_nbr > l_src].sum().item()) / tot_w

                    stats = {
                        "pr_mean": float(pr.mean().item()),
                        "pr_median": float(pr.median().item()),
                        "abs_dB_mean": float(b_diff.abs().mean().item()),
                        "sig_B_mean": float(sig_b.mean().item()),
                        "sig_B_std": float(sig_b.std().item()),
                        "loc_k_mean": float(loc_k.mean().item()),
                        "loc_k_std": float(loc_k.std().item()),
                        "cross": {"earlier": w_early, "same": w_same, "later": w_late},
                    }
                    return k_mat, stats

                k_R, st_R = _inspect_dir(pR, pW, nbr_R, xi_R_t, role_id=0)
                k_W, st_W = _inspect_dir(pW, pR, nbr_W, xi_W_t, role_id=1)

                pr_R.append({"mean": st_R["pr_mean"], "median": st_R["pr_median"]})
                pr_W.append({"mean": st_W["pr_mean"], "median": st_W["pr_median"]})
                cross_R.append(st_R["cross"])
                cross_W.append(st_W["cross"])
                buse_stats.append({
                    "step": s,
                    "R_abs_dB": st_R["abs_dB_mean"], "R_sig_B_std": st_R["sig_B_std"], "R_loc_k_mean": st_R["loc_k_mean"],
                    "W_abs_dB": st_W["abs_dB_mean"], "W_sig_B_std": st_W["sig_B_std"], "W_loc_k_mean": st_W["loc_k_mean"],
                })

                if prev_k_R is not None:
                    dk_R.append(self._sparse_union_rel_diff(prev_nbr_R, prev_k_R, nbr_R, k_R))
                    dk_W.append(self._sparse_union_rel_diff(prev_nbr_W, prev_k_W, nbr_W, k_W))
                    ov_R = (nbr_R[:, : self.K_dyn].unsqueeze(2) == prev_nbr_R[:, : self.K_dyn].unsqueeze(1)).any(dim=-1)
                    ov_W = (nbr_W[:, : self.K_dyn].unsqueeze(2) == prev_nbr_W[:, : self.K_dyn].unsqueeze(1)).any(dim=-1)
                    turn_R.append(float(1.0 - ov_R.float().mean().item()))
                    turn_W.append(float(1.0 - ov_W.float().mean().item()))

                prev_nbr_R, prev_k_R = nbr_R, k_R
                prev_nbr_W, prev_k_W = nbr_W, k_W

                pR_next, pW_next = self._evolve_one_step(f, pR, pW, z_t, nbr_R, c0_R, nbr_W, c0_W)
                dp_R.append(_step_dist(pR, pR_next))
                dp_W.append(_step_dist(pW, pW_next))
                pR, pW = pR_next, pW_next
                radii_R.append(_rad_stats(pR))
                radii_W.append(_rad_stats(pW))

                if include_snapshot:
                    snap_steps.append({
                        "nbr_R": nbr_R.half().cpu() if False else nbr_R.cpu(),
                        "k_R": k_R.half().cpu(),
                        "nbr_W": nbr_W.cpu(),
                        "k_W": k_W.half().cpu(),
                    })

            delta_R = self._logmap_to_o(pR0, pR)
            delta_W = self._logmap_to_o(pW0, pW)
            diag = {
                "D_P_R": dp_R,
                "D_P_W": dp_W,
                "D_K_R": dk_R,
                "D_K_W": dk_W,
                "turnover_R": turn_R,
                "turnover_W": turn_W,
                "PR_R": pr_R,
                "PR_W": pr_W,
                "cross_R": cross_R,
                "cross_W": cross_W,
                "busemann_stats": buse_stats,
                "radii_R": radii_R,
                "radii_W": radii_W,
                "tau_d": [float(x) for x in tau_d.tolist()],
                "tau_B": [float(x) for x in tau_B.tolist()],
                "net_disp_R_mean": float(torch.linalg.norm(delta_R, dim=-1).mean().item()),
                "net_disp_W_mean": float(torch.linalg.norm(delta_W, dim=-1).mean().item()),
            }
            if include_snapshot:
                diag["snapshot"] = {
                    "pR0": pR0.half().cpu(),
                    "pW0": pW0.half().cpu(),
                    "delta_R": delta_R.half().cpu(),
                    "delta_W": delta_W.half().cpu(),
                    "edges": snap_steps,
                }
            return diag
        finally:
            self.train(was_training)

    @torch.no_grad()
    def clamp_bounded_params(self):
        self.s_R.data.clamp_(min=1e-4, max=self.scale_s_max)
        self.s_W.data.clamp_(min=1e-4, max=self.scale_s_max)

    def optimizer_param_groups(self, lr_main: float = 3e-4, lr_cond: float = 2e-3, wd: float = 1e-2):
        cond_params = list(self.task_conds.parameters())
        cond_ids = {id(p) for p in cond_params}
        decay, nodecay = [], []
        for name, p in self.named_parameters():
            if id(p) in cond_ids:
                continue
            if "bias" in name or "LayerNorm" in name or "raw_tau" in name or name in ("s_R", "s_W") or "emb" in name or "enc_trunk.1" in name or "enc_trunk.4" in name or "self_ref_net.1" in name or "res_net.1" in name:
                nodecay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "lr": lr_main, "weight_decay": wd, "name": "main_decay"},
            {"params": nodecay, "lr": lr_main, "weight_decay": 0.0, "name": "main_nodecay"},
            {"params": cond_params, "lr": lr_cond, "weight_decay": 0.0, "name": "task_conds"},
        ]
