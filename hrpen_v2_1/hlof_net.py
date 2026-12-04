import math
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lorentz_ops import (
    euc_dist_sq,
    euc_exp_from_o_tangent,
    euc_exp_o,
    euc_hyperplane_signed_dist,
    lorentz_dist_sq,
    lorentz_exp_from_o_tangent,
    lorentz_exp_o,
    lorentz_hyperplane_signed_dist,
    lorentz_radius,
    smooth_bound,
    wendland_c2_from_dist_sq,
)


class HyperbolicLocalOperatorField(nn.Module):
    """
    HRPEN v2.1: Hyperbolic Local Operator Field (HLOF) on frozen CLIP ViT-B/16 B5-B12 MLPs.

    Capability configuration Z = {(z_p, alpha_p)}_{p=1}^P directly induces a localized bilateral
    computational operator T_m(z_p) = Diag(k_m^R(z_p)) C_m(h) Diag(c_m^W(z_p)) per capability point,
    with structural spatial-contrast centering eliminating constant-scalar shortcuts, followed by
    shared 256d zero-preserving residual evolution and 1024d joint Read-Write decoding.
    """

    def __init__(
        self,
        clip_visual: nn.Module,
        num_tasks: int = 4,
        num_points: int = 4,
        geom_dim: int = 32,
        func_dim: int = 256,
        num_channels: int = 4,
        rel_dim: int = 64,
        dec_hidden: int = 1024,
        num_evo_steps: int = 3,
        geometry: str = "lorentz",
        use_native_stream: bool = True,
        use_spatial_contrast: bool = True,
        nat_init_scale: float = 10.0,
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
        init_radius_target: float = 0.95,
        init_task_radius: float = 1.0,
        init_rho_mult: float = 1.55,
        target_init_dh: float = 0.04,
        step_eta_max: float = 2.5,
        target_init_eta: float = 2e-3,
        init_tau_s: float = 0.25,
        rho_bounds: Tuple[float, float] = (0.3, 6.0),
        tau_bounds: Tuple[float, float] = (0.05, 4.0),
        perturb_std: float = 0.06,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        assert func_dim % num_channels == 0
        self.geometry = geometry
        self.use_native_stream = bool(use_native_stream)
        self.use_spatial_contrast = bool(use_spatial_contrast)
        self.num_tasks = num_tasks
        self.num_points = num_points
        self.d = geom_dim
        self.D_f = func_dim
        self.M_ch = num_channels
        self.ch_dim = func_dim // num_channels
        self.rel_dim = rel_dim
        self.dec_hidden = dec_hidden
        self.S = num_evo_steps
        self.block_indices = block_indices
        self.L = len(block_indices)
        self.M = 3072
        self.N = self.L * self.M
        self.rho_min, self.rho_max = rho_bounds
        self.tau_min, self.tau_max = tau_bounds
        self.perturb_std = float(perturb_std)
        self.use_checkpoint = bool(use_checkpoint)
        self.step_eta_max = float(step_eta_max)

        # 1. Static B5-B12 MLP carrier descriptors & norm-preserving calibrated native Read/Write vectors
        q0_list, w1_list, w2_list, w1_norms, w2_norms, layer_ids = [], [], [], [], [], []
        with torch.no_grad():
            for slot, idx in enumerate(block_indices):
                mlp = clip_visual.transformer.resblocks[idx].mlp
                w1 = mlp.c_fc.weight.detach().float().cpu()
                w2 = mlp.c_proj.weight.detach().float().cpu()
                b1 = mlp.c_fc.bias.detach().float().cpu().unsqueeze(-1)
                q0_l = torch.cat([w1, w2.t(), b1], dim=-1)
                q0_list.append(q0_l)
                w1_list.append(w1)
                w2_list.append(w2.t())
                w1_norms.append(torch.linalg.norm(w1, ord="fro"))
                w2_norms.append(torch.linalg.norm(w2, ord="fro"))
                layer_ids.append(torch.full((self.M,), slot, dtype=torch.long))

            q0 = torch.cat(q0_list, dim=0)
            q0_norm = (q0 - q0.mean(dim=0, keepdim=True)) / q0.std(dim=0, keepdim=True).clamp_min(1e-6)

            wR_all = torch.stack(w1_list, dim=0)  # [L, 3072, 768]
            wW_all = torch.stack(w2_list, dim=0)  # [L, 3072, 768]
            wR_rms = torch.linalg.norm(wR_all, dim=-1).mean().clamp_min(1e-6)
            wW_rms = torch.linalg.norm(wW_all, dim=-1).mean().clamp_min(1e-6)
            wR_cal = wR_all / wR_rms
            wW_cal = wW_all / wW_rms
            l_ids = torch.cat(layer_ids, dim=0)

        self.register_buffer("Q0_norm", q0_norm)
        self.register_buffer("wR_cal", wR_cal)
        self.register_buffer("wW_cal", wW_cal)
        self.register_buffer("layer_ids", l_ids)
        self.register_buffer("w1_base_norms", torch.stack(w1_norms))
        self.register_buffer("w2_base_norms", torch.stack(w2_norms))

        # 2. Wide Native Neuron Encoder
        self.layer_emb = nn.Embedding(self.L, 16)
        self.role_emb = nn.Embedding(2, 16)
        self.enc_trunk = nn.Sequential(
            nn.Linear(1537 + 16, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, func_dim),
            nn.LayerNorm(func_dim),
        )

        # 3. Hyperbolic Local Receptive Field Parameters
        self.anchor_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(func_dim + 16, 128),
            nn.SiLU(),
            nn.Linear(128, num_channels * geom_dim),
        )
        with torch.no_grad():
            f_tmp = self.enc_trunk(torch.cat([q0_norm, self.layer_emb(l_ids)], dim=-1))
            r_emb0 = self.role_emb(torch.zeros(self.N, dtype=torch.long))
            v_tmp = self.anchor_head(torch.cat([f_tmp, r_emb0], dim=-1)).view(self.N, num_channels, geom_dim)
            cur_r_mean = float(torch.linalg.norm(v_tmp, dim=-1).mean().item())
            scale_factor = init_radius_target / max(cur_r_mean, 1e-6)
            self.anchor_head[-1].weight.mul_(scale_factor)
            self.anchor_head[-1].bias.mul_(scale_factor)
            vR_init = v_tmp * scale_factor

        self.xi_net = nn.Sequential(
            nn.Linear(func_dim + func_dim + 16, 128),
            nn.SiLU(),
            nn.Linear(128, num_channels * geom_dim),
        )

        init_tau_p = (init_tau_s - self.tau_min) / (self.tau_max - self.tau_min)
        init_tau_p = max(1e-3, min(1.0 - 1e-3, init_tau_p))
        init_raw_tau = math.log(init_tau_p / (1.0 - init_tau_p))
        self.raw_tau_s = nn.Parameter(torch.full((2, num_channels), init_raw_tau))

        # Capability constellation points initialized deterministically on neuron anchor directions
        gen = torch.Generator(device="cpu").manual_seed(12345)
        n_pick = max(num_tasks, 1) * max(num_points, 1)
        perm_n = torch.randperm(self.N, generator=gen)[:n_pick].view(max(num_tasks, 1), max(num_points, 1))
        pick_ch = torch.randint(0, num_channels, (max(num_tasks, 1), max(num_points, 1)), generator=gen)

        task_v_list = []
        for t in range(num_tasks):
            pts = torch.empty((num_points, geom_dim), dtype=torch.float32)
            for p_i in range(num_points):
                vec = vR_init[int(perm_n[t, p_i].item()), int(pick_ch[t, p_i].item())]
                vec = vec / vec.norm().clamp_min(1e-6) * float(init_task_radius)
                pts[p_i] = vec
            task_v_list.append(nn.Parameter(pts))
        self.task_v = nn.ParameterList(task_v_list)

        alpha_each = 1.0 / float(max(num_points, 1))
        raw_alpha_val = math.log(math.expm1(max(alpha_each, 1e-4)))
        self.task_raw_alpha = nn.ParameterList([
            nn.Parameter(torch.full((num_points,), raw_alpha_val))
            for _ in range(num_tasks)
        ])

        # Calibrate initial receptive field radii rho_R, rho_W = init_rho_mult * median(d_init) per channel
        self.raw_rho = nn.Parameter(torch.zeros((2, num_channels)))
        if num_tasks > 0 and num_points > 0:
            with torch.no_grad():
                _, aR_0, aW_0 = self.encode_neurons()
                z0_all = torch.cat([self._exp_o(p) for p in self.task_v], dim=0)  # [T*P, d]
                z0_exp = z0_all[:, None, None, :]  # [TP, 1, 1, d]
                d_R0 = torch.sqrt(self._dist_sq(aR_0.unsqueeze(0), z0_exp).clamp_min(0.0))  # [TP, N, M_ch]
                d_W0 = torch.sqrt(self._dist_sq(aW_0.unsqueeze(0), z0_exp).clamp_min(0.0))
                raw_init = torch.empty((2, num_channels), dtype=torch.float32)
                for m in range(num_channels):
                    qR = float(init_rho_mult) * float(torch.quantile(d_R0[:, ::4, m].reshape(-1), 0.5).item())
                    qW = float(init_rho_mult) * float(torch.quantile(d_W0[:, ::4, m].reshape(-1), 0.5).item())
                    qR = max(self.rho_min + 0.05, min(self.rho_max - 0.5, qR))
                    qW = max(self.rho_min + 0.05, min(self.rho_max - 0.5, qW))
                    pR = (qR - self.rho_min) / (self.rho_max - self.rho_min)
                    pW = (qW - self.rho_min) / (self.rho_max - self.rho_min)
                    raw_init[0, m] = math.log(pR / (1.0 - pR))
                    raw_init[1, m] = math.log(pW / (1.0 - pW))
                self.raw_rho.copy_(raw_init)

        # 4. Source message projectors & 64d learned relational stream + cross-layer transport
        self.V_R = nn.Linear(func_dim, func_dim)
        self.V_W = nn.Linear(func_dim, func_dim)
        self.U_R = nn.Linear(func_dim, func_dim, bias=False)
        self.U_W = nn.Linear(func_dim, func_dim, bias=False)

        self.rel_R_net = nn.Sequential(
            nn.Linear(2 * func_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, rel_dim),
            nn.LayerNorm(rel_dim),
        )
        self.rel_W_net = nn.Sequential(
            nn.Linear(2 * func_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, rel_dim),
            nn.LayerNorm(rel_dim),
        )

        if self.use_native_stream:
            self.log_nat_scale = nn.Parameter(torch.tensor(math.log(max(float(nat_init_scale), 1e-4))))
        else:
            self.register_buffer("log_nat_scale", torch.tensor(-20.0))
        self.log_rel_scale = nn.Parameter(torch.tensor(0.0))

        self.A_R_logits = nn.Parameter(torch.zeros(num_channels, self.L, self.L))
        self.A_W_logits = nn.Parameter(torch.zeros(num_channels, self.L, self.L))

        # 5. Functional State Residual Evolution (strictly zero-preserving when M == 0)
        self.res_msg_in = nn.Linear(2 * func_dim, 512, bias=False)
        self.res_ctx_gate = nn.Sequential(
            nn.Linear(2 * func_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 512),
        )
        self.res_out = nn.Linear(512, func_dim, bias=False)

        # 6. Wide Joint Read-Write Conditioned Decoder
        self.phi_h = nn.Linear(func_dim, func_dim, bias=False)
        self.phi_gate = nn.Sequential(
            nn.Linear(func_dim, func_dim),
            nn.Sigmoid(),
        )
        self.dec_layer_emb = nn.Embedding(self.L, 32)
        self.dec_f = nn.Linear(func_dim + 32, dec_hidden)
        self.dec_h = nn.Linear(func_dim, dec_hidden, bias=False)
        self.dec_out = nn.Linear(dec_hidden, 1536, bias=False)

        self.gamma_R = nn.Parameter(torch.ones(self.L))
        self.gamma_W = nn.Parameter(torch.ones(self.L))

        if num_tasks > 0:
            with torch.no_grad():
                was_train = self.training
                self.eval()
                # Step A: calibrate message channel scales across 4 deterministic probe directions
                # independent of num_points and num_tasks so P=1 and P=4 share identical initial operator gain
                gen_p = torch.Generator(device="cpu").manual_seed(54321)
                p_n = torch.randperm(self.N, generator=gen_p)[:4]
                p_c = torch.randint(0, num_channels, (4,), generator=gen_p)
                probe_v4 = torch.empty((4, geom_dim), dtype=torch.float32)
                for pi in range(4):
                    pv = vR_init[int(p_n[pi].item()), int(p_c[pi].item())]
                    probe_v4[pi] = pv / pv.norm().clamp_min(1e-6) * float(init_task_radius)
                f_0, aR_0, aW_0 = self.encode_neurons()
                z_probe4 = self._exp_o(probe_v4)
                alpha_probe4 = torch.full((4,), 0.25, dtype=torch.float32)
                _, dh_raw = self._evolve_one_step(f_0, torch.zeros_like(f_0), aR_0, aW_0, z_probe4, alpha_probe4)
                dh_mean_raw = float(torch.linalg.norm(dh_raw, dim=-1).mean().item())
                gain = max(0.1, min(500.0, float(target_init_dh) / max(dh_mean_raw, 1e-8)))
                log_gain = math.log(gain)
                self.log_rel_scale.add_(log_gain)
                if self.use_native_stream:
                    self.log_nat_scale.add_(log_gain)

                # Step B: calibrate initial gamma_R, gamma_W on the SAME 4 deterministic probes so
                # P=1 and P=4 have identical initial decoder step amplification
                dw1_p, dw2_p, _ = self._forward_from_z(z_probe4, alpha_probe4)
                eta_raw = float(
                    (
                        torch.sqrt(
                            torch.linalg.norm(dw1_p.reshape(self.L, -1), dim=-1) ** 2
                            + torch.linalg.norm(dw2_p.reshape(self.L, -1), dim=-1) ** 2
                        )
                        / torch.sqrt(self.w1_base_norms ** 2 + self.w2_base_norms ** 2)
                    ).mean().item()
                )
                g_init = max(1e-4, min(0.5, target_init_eta / max(eta_raw, 1e-8)))
                self.gamma_R.fill_(g_init)
                self.gamma_W.fill_(g_init)
                self.train(was_train)

    # --- Geometry dispatch ---
    def _exp_o(self, v: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_o(v) if self.geometry == "lorentz" else euc_exp_o(v)

    def _exp_from_o_tangent(self, p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_from_o_tangent(p, u) if self.geometry == "lorentz" else euc_exp_from_o_tangent(p, u)

    def _dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def _hyperplane_signed_dist(self, z: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return lorentz_hyperplane_signed_dist(z, xi) if self.geometry == "lorentz" else euc_hyperplane_signed_dist(z, xi)

    def _rho_tau_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        rho = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho)
        tau_s = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau_s)
        return rho, tau_s

    def _channel_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        rel_s = torch.exp(self.log_rel_scale.clamp(-10.0, 10.0))
        nat_s = torch.exp(self.log_nat_scale.clamp(-10.0, 10.0)) if self.use_native_stream else torch.zeros_like(rel_s)
        return nat_s, rel_s

    def task_alphas(self, task_id: int) -> torch.Tensor:
        return F.softplus(self.task_raw_alpha[task_id])

    def encode_neurons(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute static neuron features f [N, 256] and anchors aR, aW [N, M_ch, 32]."""
        f = self.enc_trunk(torch.cat([self.Q0_norm, self.layer_emb(self.layer_ids)], dim=-1))
        r_emb = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
        w_emb = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
        vR = self.anchor_head(torch.cat([f, r_emb], dim=-1)).view(self.N, self.M_ch, self.d)
        vW = self.anchor_head(torch.cat([f, w_emb], dim=-1)).view(self.N, self.M_ch, self.d)
        return f, self._exp_o(vR), self._exp_o(vW)

    def _step_directions(self, f: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r_emb = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
        w_emb = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
        xi_R = F.normalize(self.xi_net(torch.cat([f, h, r_emb], dim=-1)).view(self.N, self.M_ch, self.d), p=2, dim=-1, eps=1e-8)
        xi_W = F.normalize(self.xi_net(torch.cat([f, h, w_emb], dim=-1)).view(self.N, self.M_ch, self.d), p=2, dim=-1, eps=1e-8)
        return xi_R, xi_W

    def compute_point_field(
        self,
        aR: torch.Tensor,
        aW: torch.Tensor,
        xi_R: torch.Tensor,
        xi_W: torch.Tensor,
        z_p: torch.Tensor,
        override_const_b: Optional[float] = None,
        override_const_k: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute compactly supported local kernels k_R, k_W [N, M_ch] and
        spatially contrasted source coefficients c_R, c_W [N, M_ch] for a single capability point z_p.
        """
        rho, tau_s = self._rho_tau_scales()
        z_exp = z_p.view(1, 1, self.d).expand(self.N, self.M_ch, self.d)
        d2_R = self._dist_sq(aR, z_exp)
        d2_W = self._dist_sq(aW, z_exp)

        if override_const_k is not None:
            k_R = torch.full_like(d2_R, float(override_const_k))
            k_W = torch.full_like(d2_W, float(override_const_k))
        else:
            k_R = wendland_c2_from_dist_sq(d2_R, rho[0].unsqueeze(0))
            k_W = wendland_c2_from_dist_sq(d2_W, rho[1].unsqueeze(0))

        if override_const_b is not None:
            b_R = torch.full_like(k_R, float(override_const_b))
            b_W = torch.full_like(k_W, float(override_const_b))
        else:
            s_R = self._hyperplane_signed_dist(z_exp, xi_R)
            s_W = self._hyperplane_signed_dist(z_exp, xi_W)
            b_R = k_R * torch.tanh(s_R / tau_s[0].unsqueeze(0))
            b_W = k_W * torch.tanh(s_W / tau_s[1].unsqueeze(0))

        if self.use_spatial_contrast:
            c_R = k_R * (b_R - b_R.mean(dim=0, keepdim=True))
            c_W = k_W * (b_W - b_W.mean(dim=0, keepdim=True))
        else:
            c_R = b_R
            c_W = b_W

        return k_R, k_W, c_R, c_W

    def _compute_operator_messages(
        self,
        f: torch.Tensor,
        h: torch.Tensor,
        aR: torch.Tensor,
        aW: torch.Tensor,
        z_stack: torch.Tensor,
        alpha_vec: torch.Tensor,
        override_const_b: Optional[float] = None,
        override_const_k: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Build and aggregate per-point bilateral local operators:
          T_m(z_p) = Diag(k_m^R(z_p)) C_m(h) Diag(c_m^W(z_p))
        and sum alpha_p * M^{R,p}, alpha_p * M^{W,p} across P capability points.
        """
        xi_R, xi_W = self._step_directions(f, h)
        base_R = (self.V_R(f) + self.U_R(h)).view(self.L, self.M, self.M_ch, self.ch_dim)
        base_W = (self.V_W(f) + self.U_W(h)).view(self.L, self.M, self.M_ch, self.ch_dim)

        fh = torch.cat([f, h], dim=-1)
        rel_R = (self.rel_R_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
        rel_W = (self.rel_W_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
        inv_sqrt_M = 1.0 / math.sqrt(float(self.M))
        nat_s, rel_s = self._channel_scales()
        A_R = F.softmax(self.A_R_logits, dim=-1)
        A_W = F.softmax(self.A_W_logits, dim=-1)

        M_R_tot = torch.zeros_like(f)
        M_W_tot = torch.zeros_like(f)
        nat_norm_R = torch.tensor(0.0, device=f.device)
        rel_norm_R = torch.tensor(0.0, device=f.device)
        nat_norm_W = torch.tensor(0.0, device=f.device)
        rel_norm_W = torch.tensor(0.0, device=f.device)

        P = z_stack.shape[0]
        for p_idx in range(P):
            z_p = z_stack[p_idx]
            alpha_p = alpha_vec[p_idx]
            k_R, k_W, c_R, c_W = self.compute_point_field(
                aR, aW, xi_R, xi_W, z_p,
                override_const_b=override_const_b,
                override_const_k=override_const_k,
            )

            v_W_p = (c_W.view(self.L, self.M, self.M_ch, 1) * base_W).reshape(self.L, self.M, self.D_f)
            v_R_p = (c_R.view(self.L, self.M, self.M_ch, 1) * base_R).reshape(self.L, self.M, self.D_f)

            S_rel_W = torch.bmm(rel_W.transpose(1, 2), v_W_p) * inv_sqrt_M
            S_rel_R = torch.bmm(rel_R.transpose(1, 2), v_R_p) * inv_sqrt_M
            Sbar_rel_R = torch.einsum(
                "mlk,kdmc->ldmc", A_R, S_rel_W.view(self.L, self.rel_dim, self.M_ch, self.ch_dim)
            ).reshape(self.L, self.rel_dim, self.D_f)
            Sbar_rel_W = torch.einsum(
                "mlk,kdmc->ldmc", A_W, S_rel_R.view(self.L, self.rel_dim, self.M_ch, self.ch_dim)
            ).reshape(self.L, self.rel_dim, self.D_f)

            M_rel_R_raw = rel_s * torch.bmm(rel_R, Sbar_rel_R).view(self.N, self.M_ch, self.ch_dim)
            M_rel_W_raw = rel_s * torch.bmm(rel_W, Sbar_rel_W).view(self.N, self.M_ch, self.ch_dim)

            if self.use_native_stream:
                S_nat_W = torch.bmm(self.wW_cal.transpose(1, 2), v_W_p) * inv_sqrt_M
                S_nat_R = torch.bmm(self.wR_cal.transpose(1, 2), v_R_p) * inv_sqrt_M
                Sbar_nat_R = torch.einsum(
                    "mlk,kdmc->ldmc", A_R, S_nat_W.view(self.L, 768, self.M_ch, self.ch_dim)
                ).reshape(self.L, 768, self.D_f)
                Sbar_nat_W = torch.einsum(
                    "mlk,kdmc->ldmc", A_W, S_nat_R.view(self.L, 768, self.M_ch, self.ch_dim)
                ).reshape(self.L, 768, self.D_f)
                M_nat_R_raw = nat_s * torch.bmm(self.wR_cal, Sbar_nat_R).view(self.N, self.M_ch, self.ch_dim)
                M_nat_W_raw = nat_s * torch.bmm(self.wW_cal, Sbar_nat_W).view(self.N, self.M_ch, self.ch_dim)
            else:
                M_nat_R_raw = torch.zeros_like(M_rel_R_raw)
                M_nat_W_raw = torch.zeros_like(M_rel_W_raw)

            kR_u = k_R.unsqueeze(-1)
            kW_u = k_W.unsqueeze(-1)
            M_nat_R_p = (kR_u * M_nat_R_raw).reshape(self.N, self.D_f)
            M_rel_R_p = (kR_u * M_rel_R_raw).reshape(self.N, self.D_f)
            M_nat_W_p = (kW_u * M_nat_W_raw).reshape(self.N, self.D_f)
            M_rel_W_p = (kW_u * M_rel_W_raw).reshape(self.N, self.D_f)

            M_R_tot = M_R_tot + alpha_p * (M_nat_R_p + M_rel_R_p)
            M_W_tot = M_W_tot + alpha_p * (M_nat_W_p + M_rel_W_p)

            with torch.no_grad():
                nat_norm_R = nat_norm_R + alpha_p * torch.linalg.norm(M_nat_R_p, dim=-1).mean()
                rel_norm_R = rel_norm_R + alpha_p * torch.linalg.norm(M_rel_R_p, dim=-1).mean()
                nat_norm_W = nat_norm_W + alpha_p * torch.linalg.norm(M_nat_W_p, dim=-1).mean()
                rel_norm_W = rel_norm_W + alpha_p * torch.linalg.norm(M_rel_W_p, dim=-1).mean()

        stats = {
            "nat_norm_R": nat_norm_R,
            "rel_norm_R": rel_norm_R,
            "nat_norm_W": nat_norm_W,
            "rel_norm_W": rel_norm_W,
        }
        return M_R_tot, M_W_tot, stats

    def _evolve_one_step(
        self,
        f: torch.Tensor,
        h: torch.Tensor,
        aR: torch.Tensor,
        aW: torch.Tensor,
        z_stack: torch.Tensor,
        alpha_vec: torch.Tensor,
        override_const_b: Optional[float] = None,
        override_const_k: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        M_R, M_W, _ = self._compute_operator_messages(
            f, h, aR, aW, z_stack, alpha_vec,
            override_const_b=override_const_b,
            override_const_k=override_const_k,
        )
        m_hid = F.silu(self.res_msg_in(torch.cat([M_R, M_W], dim=-1)))
        ctx = self.res_ctx_gate(torch.cat([f, h], dim=-1))
        dh = smooth_bound(self.res_out(m_hid * ctx), eta_max=self.step_eta_max)
        return h + dh, dh

    def decode_deltas(self, f: torch.Tensor, h_S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-exact joint Read-Write conditioned decoder returning dW1 [L, 3072, 768], dW2 [L, 768, 3072]."""
        u = F.silu(self.phi_h(h_S)) * self.phi_gate(f)
        f_layers = f.view(self.L, self.M, self.D_f)
        u_layers = u.view(self.L, self.M, self.D_f)

        dw1_layers, dw2_layers = [], []
        for l in range(self.L):
            l_emb = self.dec_layer_emb.weight[l].unsqueeze(0).expand(self.M, -1)
            pre_0 = self.dec_f(torch.cat([f_layers[l], l_emb], dim=-1))
            pre_h = self.dec_h(u_layers[l])
            diff_act = F.gelu(pre_0 + pre_h) - F.gelu(pre_0)
            dq = self.dec_out(diff_act)
            dw_r, dw_w = dq[:, :768], dq[:, 768:]
            dw1_layers.append(self.gamma_R[l] * dw_r)
            dw2_layers.append((self.gamma_W[l] * dw_w).t().contiguous())
        return torch.stack(dw1_layers, dim=0), torch.stack(dw2_layers, dim=0)

    def _forward_from_z(
        self,
        z_stack: torch.Tensor,
        alpha_vec: torch.Tensor,
        stop_step: Optional[int] = None,
        override_const_b: Optional[float] = None,
        override_const_k: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        steps_to_run = self.S if stop_step is None else stop_step
        with torch.amp.autocast(device_type=self.Q0_norm.device.type, enabled=False):
            f, aR, aW = self.encode_neurons()
            h = torch.zeros_like(f)

            for _ in range(steps_to_run):
                if (
                    self.use_checkpoint
                    and torch.is_grad_enabled()
                    and override_const_b is None
                    and override_const_k is None
                ):
                    h, dh = checkpoint(
                        self._evolve_one_step, f, h, aR, aW, z_stack, alpha_vec, use_reentrant=False
                    )
                else:
                    h, dh = self._evolve_one_step(
                        f, h, aR, aW, z_stack, alpha_vec,
                        override_const_b=override_const_b,
                        override_const_k=override_const_k,
                    )

            dW1, dW2 = self.decode_deltas(f, h)

            with torch.no_grad():
                dW1_norms = torch.linalg.norm(dW1.reshape(self.L, -1), dim=-1)
                dW2_norms = torch.linalg.norm(dW2.reshape(self.L, -1), dim=-1)
                eta_all = torch.sqrt(dW1_norms ** 2 + dW2_norms ** 2) / torch.sqrt(
                    self.w1_base_norms ** 2 + self.w2_base_norms ** 2
                )
                z_rad = lorentz_radius(z_stack) if self.geometry == "lorentz" else torch.linalg.norm(z_stack, dim=-1)
                rho, tau_s = self._rho_tau_scales()
                nat_s, rel_s = self._channel_scales()
                info = {
                    "z_radius": z_rad.mean(),
                    "h_norm": torch.linalg.norm(h, dim=-1).mean(),
                    "eta_layer": eta_all,
                    "rho_mean": rho.mean(),
                    "tau_s": tau_s.detach(),
                    "nat_scale": nat_s.detach(),
                    "rel_scale": rel_s.detach(),
                    "alpha_sum": alpha_vec.sum().detach(),
                }
            return dW1, dW2, info

    def forward_capability_field(
        self,
        v_list: Sequence[torch.Tensor],
        alphas: Optional[Sequence[float]] = None,
        stop_step: Optional[int] = None,
        override_const_b: Optional[float] = None,
        override_const_k: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Evaluate arbitrary capability set {(Exp_o(v_p), alpha_p)} cleanly without geodesic noise."""
        if alphas is None:
            alphas = [1.0] * len(v_list)
        v_stack = torch.stack([v.float() for v in v_list], dim=0)
        z_stack = self._exp_o(v_stack)
        if isinstance(alphas, torch.Tensor):
            alpha_vec = alphas.to(device=z_stack.device, dtype=torch.float32)
        else:
            alpha_vec = torch.stack([
                a.float() if isinstance(a, torch.Tensor) else torch.tensor(float(a), device=z_stack.device, dtype=torch.float32)
                for a in alphas
            ])
        return self._forward_from_z(
            z_stack, alpha_vec, stop_step=stop_step,
            override_const_b=override_const_b, override_const_k=override_const_k,
        )

    def forward_task_deltas(
        self, task_id: int, apply_perturb: Optional[bool] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward a task's capability constellation Z_t = {(z_{t,p}, alpha_{t,p})}."""
        if apply_perturb is None:
            apply_perturb = self.training and self.perturb_std > 0.0
        v_t = self.task_v[task_id].float()
        z_stack = self._exp_o(v_t)
        if apply_perturb:
            eps = torch.randn_like(v_t) * (self.perturb_std / math.sqrt(float(self.d)))
            z_stack = self._exp_from_o_tangent(z_stack, eps)
        alpha_vec = self.task_alphas(task_id)
        return self._forward_from_z(z_stack, alpha_vec)

    @torch.no_grad()
    def forward_task_deltas_at_step(self, task_id: int, stop_step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        was_training = self.training
        self.eval()
        try:
            z_stack = self._exp_o(self.task_v[task_id].float())
            alpha_vec = self.task_alphas(task_id)
            dw1, dw2, _ = self._forward_from_z(z_stack, alpha_vec, stop_step=stop_step)
            return dw1.float(), dw2.float()
        finally:
            self.train(was_training)

    @torch.no_grad()
    def measure_cross_layer_flow(
        self,
        z_stack: torch.Tensor,
        alpha_vec: torch.Tensor,
        step_idx: int = 0,
    ) -> Dict[str, List[List[float]]]:
        """
        Measure exact empirical 8x8 cross-layer message norms E[target_l, source_k] induced by Z
        at step `step_idx` (e.g., s=0). Separately tracks R-side (W->R) and W-side (R->W).
        """
        was_training = self.training
        self.eval()
        try:
            f, aR, aW = self.encode_neurons()
            h = torch.zeros_like(f)
            for _ in range(step_idx):
                h, _ = self._evolve_one_step(f, h, aR, aW, z_stack, alpha_vec)

            xi_R, xi_W = self._step_directions(f, h)
            base_R = (self.V_R(f) + self.U_R(h)).view(self.L, self.M, self.M_ch, self.ch_dim)
            base_W = (self.V_W(f) + self.U_W(h)).view(self.L, self.M, self.M_ch, self.ch_dim)
            fh = torch.cat([f, h], dim=-1)
            rel_R = (self.rel_R_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
            rel_W = (self.rel_W_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
            inv_sqrt_M = 1.0 / math.sqrt(float(self.M))
            nat_s, rel_s = self._channel_scales()
            A_R = F.softmax(self.A_R_logits, dim=-1)  # [M_ch, L, L]
            A_W = F.softmax(self.A_W_logits, dim=-1)

            flow_R = torch.zeros((self.L, self.L), device=f.device, dtype=torch.float32)
            flow_W = torch.zeros((self.L, self.L), device=f.device, dtype=torch.float32)

            # Accumulate full signed message tensor [target_l, source_k, M, D_f] across capability points
            msg_R_lk = torch.zeros((self.L, self.L, self.M, self.D_f), device=f.device, dtype=torch.float32)
            msg_W_lk = torch.zeros((self.L, self.L, self.M, self.D_f), device=f.device, dtype=torch.float32)
            for p_idx in range(z_stack.shape[0]):
                alpha_p = alpha_vec[p_idx]
                k_R, k_W, c_R, c_W = self.compute_point_field(aR, aW, xi_R, xi_W, z_stack[p_idx])
                v_W_p = (c_W.view(self.L, self.M, self.M_ch, 1) * base_W).reshape(self.L, self.M, self.D_f)
                v_R_p = (c_R.view(self.L, self.M, self.M_ch, 1) * base_R).reshape(self.L, self.M, self.D_f)

                S_rel_W = (torch.bmm(rel_W.transpose(1, 2), v_W_p) * inv_sqrt_M).view(self.L, self.rel_dim, self.M_ch, self.ch_dim)
                S_rel_R = (torch.bmm(rel_R.transpose(1, 2), v_R_p) * inv_sqrt_M).view(self.L, self.rel_dim, self.M_ch, self.ch_dim)
                if self.use_native_stream:
                    S_nat_W = (torch.bmm(self.wW_cal.transpose(1, 2), v_W_p) * inv_sqrt_M).view(self.L, 768, self.M_ch, self.ch_dim)
                    S_nat_R = (torch.bmm(self.wR_cal.transpose(1, 2), v_R_p) * inv_sqrt_M).view(self.L, 768, self.M_ch, self.ch_dim)

                kR_l = k_R.view(self.L, self.M, self.M_ch, 1)
                kW_l = k_W.view(self.L, self.M, self.M_ch, 1)
                for k_src in range(self.L):
                    wR_rel = torch.einsum("ml,dmc->ldmc", A_R[:, :, k_src], S_rel_W[k_src]).reshape(self.L, self.rel_dim, self.D_f)
                    wW_rel = torch.einsum("ml,dmc->ldmc", A_W[:, :, k_src], S_rel_R[k_src]).reshape(self.L, self.rel_dim, self.D_f)
                    part_R = (rel_s * torch.bmm(rel_R, wR_rel)).view(self.L, self.M, self.M_ch, self.ch_dim)
                    part_W = (rel_s * torch.bmm(rel_W, wW_rel)).view(self.L, self.M, self.M_ch, self.ch_dim)
                    if self.use_native_stream:
                        wR_nat = torch.einsum("ml,dmc->ldmc", A_R[:, :, k_src], S_nat_W[k_src]).reshape(self.L, 768, self.D_f)
                        wW_nat = torch.einsum("ml,dmc->ldmc", A_W[:, :, k_src], S_nat_R[k_src]).reshape(self.L, 768, self.D_f)
                        part_R = part_R + (nat_s * torch.bmm(self.wR_cal, wR_nat)).view(self.L, self.M, self.M_ch, self.ch_dim)
                        part_W = part_W + (nat_s * torch.bmm(self.wW_cal, wW_nat)).view(self.L, self.M, self.M_ch, self.ch_dim)
                    msg_R_lk[:, k_src] += alpha_p * (kR_l * part_R).reshape(self.L, self.M, self.D_f)
                    msg_W_lk[:, k_src] += alpha_p * (kW_l * part_W).reshape(self.L, self.M, self.D_f)

            flow_R = torch.linalg.norm(msg_R_lk, dim=-1).mean(dim=-1)  # [L, L]
            flow_W = torch.linalg.norm(msg_W_lk, dim=-1).mean(dim=-1)
            flow_R_frac = flow_R / flow_R.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            flow_W_frac = flow_W / flow_W.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return {
                "flow_R_raw": [[round(float(x), 5) for x in r] for r in flow_R.cpu().tolist()],
                "flow_W_raw": [[round(float(x), 5) for x in r] for r in flow_W.cpu().tolist()],
                "flow_R_frac": [[round(float(x), 4) for x in r] for r in flow_R_frac.cpu().tolist()],
                "flow_W_frac": [[round(float(x), 4) for x in r] for r in flow_W_frac.cpu().tolist()],
            }
        finally:
            self.train(was_training)

    @torch.no_grad()
    def collect_field_diagnostics(self, task_id: int) -> Dict:
        """Pure observational telemetry across steps s=0..S-1 and points p=0..P-1."""
        was_training = self.training
        self.eval()
        try:
            f, aR, aW = self.encode_neurons()
            z_stack = self._exp_o(self.task_v[task_id].float())
            alpha_vec = self.task_alphas(task_id)
            P = z_stack.shape[0]
            h = torch.zeros_like(f)

            # Per-point geometry & receptive field coverage at s=0 (k_R, k_W depend only on a, z, rho)
            xi_R0, xi_W0 = self._step_directions(f, h)
            z_radii = (
                lorentz_radius(z_stack) if self.geometry == "lorentz" else torch.linalg.norm(z_stack, dim=-1)
            ).tolist()
            cov_R_pts, cov_W_pts, cov_union_pts, c_rms_pts = [], [], [], []
            union_any = torch.zeros((self.N,), dtype=torch.bool, device=f.device)
            for p_idx in range(P):
                k_R, k_W, c_R, c_W = self.compute_point_field(aR, aW, xi_R0, xi_W0, z_stack[p_idx])
                act_R = (k_R > 0).any(dim=-1)
                act_W = (k_W > 0).any(dim=-1)
                act_u = act_R | act_W
                union_any = union_any | act_u
                cov_R_pts.append(round(float((k_R > 0).float().mean().item()), 4))
                cov_W_pts.append(round(float((k_W > 0).float().mean().item()), 4))
                cov_union_pts.append(round(float(act_u.float().mean().item()), 4))
                c_rms_pts.append(round(float(torch.sqrt(0.5 * ((c_R ** 2).mean() + (c_W ** 2).mean())).item()), 5))

            # Pairwise distance & RF Jaccard among constellation points within the task
            intra_dists, intra_jacc = [], []
            if P > 1:
                act_masks = []
                for p_idx in range(P):
                    k_R, k_W, _, _ = self.compute_point_field(aR, aW, xi_R0, xi_W0, z_stack[p_idx])
                    act_masks.append((k_R > 0).any(dim=-1) | (k_W > 0).any(dim=-1))
                for i in range(P):
                    for j in range(i + 1, P):
                        dij = float(torch.sqrt(self._dist_sq(z_stack[i], z_stack[j]).clamp_min(0.0)).item())
                        inter = float((act_masks[i] & act_masks[j]).sum().item())
                        uni = float((act_masks[i] | act_masks[j]).sum().clamp_min(1).item())
                        intra_dists.append(round(dij, 4))
                        intra_jacc.append(round(inter / uni, 4))

            dh_list, dh_norms, h_norms, msg_ratios = [], [], [], []
            for _ in range(self.S):
                M_R, M_W, m_st = self._compute_operator_messages(f, h, aR, aW, z_stack, alpha_vec)
                nat_r, rel_r = float(m_st["nat_norm_R"].item()), float(m_st["rel_norm_R"].item())
                nat_w, rel_w = float(m_st["nat_norm_W"].item()), float(m_st["rel_norm_W"].item())
                msg_ratios.append({
                    "nat_R": round(nat_r, 4), "rel_R": round(rel_r, 4),
                    "nat_frac_R": round(nat_r / max(nat_r + rel_r, 1e-8), 4),
                    "nat_W": round(nat_w, 4), "rel_W": round(rel_w, 4),
                    "nat_frac_W": round(nat_w / max(nat_w + rel_w, 1e-8), 4),
                })
                m_hid = F.silu(self.res_msg_in(torch.cat([M_R, M_W], dim=-1)))
                ctx = self.res_ctx_gate(torch.cat([f, h], dim=-1))
                dh = smooth_bound(self.res_out(m_hid * ctx), eta_max=self.step_eta_max)
                h = h + dh
                dh_list.append(dh.reshape(-1))
                dh_norms.append(round(float(torch.linalg.norm(dh, dim=-1).mean().item()), 4))
                h_norms.append(round(float(torch.linalg.norm(h, dim=-1).mean().item()), 4))

            step_cos = [
                round(float(F.cosine_similarity(dh_list[s].unsqueeze(0), dh_list[s + 1].unsqueeze(0)).item()), 4)
                for s in range(self.S - 1)
            ]

            dW1, dW2 = self.decode_deltas(f, h)
            dW1_n = torch.linalg.norm(dW1.reshape(self.L, -1), dim=-1)
            dW2_n = torch.linalg.norm(dW2.reshape(self.L, -1), dim=-1)
            eta = [round(float(x), 5) for x in (torch.sqrt(dW1_n ** 2 + dW2_n ** 2) / torch.sqrt(self.w1_base_norms ** 2 + self.w2_base_norms ** 2)).tolist()]

            rho, tau_s = self._rho_tau_scales()
            nat_s, rel_s = self._channel_scales()
            return {
                "z_radii": [round(float(x), 4) for x in z_radii],
                "z_radius_mean": round(float(sum(z_radii) / max(len(z_radii), 1)), 4),
                "alphas": [round(float(x), 4) for x in alpha_vec.tolist()],
                "alpha_sum": round(float(alpha_vec.sum().item()), 4),
                "anchor_radius_R": round(float((lorentz_radius(aR) if self.geometry == "lorentz" else torch.linalg.norm(aR, dim=-1)).mean().item()), 4),
                "anchor_radius_W": round(float((lorentz_radius(aW) if self.geometry == "lorentz" else torch.linalg.norm(aW, dim=-1)).mean().item()), 4),
                "rho_R": [round(float(x), 4) for x in rho[0].tolist()],
                "rho_W": [round(float(x), 4) for x in rho[1].tolist()],
                "tau_s": [[round(float(x), 3) for x in row] for row in tau_s.tolist()],
                "cov_R_pts": cov_R_pts,
                "cov_W_pts": cov_W_pts,
                "cov_union_pts": cov_union_pts,
                "task_union_cov": round(float(union_any.float().mean().item()), 4),
                "c_rms_pts": c_rms_pts,
                "intra_dists": intra_dists,
                "intra_jacc": intra_jacc,
                "dh_norms": dh_norms,
                "h_norms": h_norms,
                "dh_step_cos": step_cos,
                "msg_ratios": msg_ratios,
                "eta_layer": eta,
                "nat_scale": round(float(nat_s.item()), 4),
                "rel_scale": round(float(rel_s.item()), 4),
            }
        finally:
            self.train(was_training)

    @torch.no_grad()
    def clamp_bounded_params(self):
        self.gamma_R.data.clamp_(min=1e-5, max=2.0)
        self.gamma_W.data.clamp_(min=1e-5, max=2.0)
        self.log_rel_scale.data.clamp_(min=-10.0, max=10.0)
        if self.use_native_stream:
            self.log_nat_scale.data.clamp_(min=-10.0, max=10.0)
        for p in self.task_raw_alpha:
            p.data.clamp_(min=-6.0, max=4.0)

    def optimizer_param_groups(self, lr_main: float = 3e-4, lr_ctrl: float = 2e-3, wd: float = 1e-2):
        ctrl_params = list(self.task_v.parameters()) + list(self.task_raw_alpha.parameters()) + [self.raw_rho]
        ctrl_ids = {id(p) for p in ctrl_params}
        decay, nodecay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in ctrl_ids:
                continue
            if (
                "bias" in name
                or "LayerNorm" in name
                or "raw_" in name
                or "log_" in name
                or "gamma_" in name
                or "A_" in name
                or "emb" in name
                or "enc_trunk.1" in name
                or "enc_trunk.4" in name
                or "rel_R_net.1" in name
                or "rel_R_net.4" in name
                or "rel_W_net.1" in name
                or "rel_W_net.4" in name
                or "res_ctx_gate.1" in name
            ):
                nodecay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "lr": lr_main, "weight_decay": wd, "name": "main_decay"},
            {"params": nodecay, "lr": lr_main, "weight_decay": 0.0, "name": "main_nodecay"},
            {"params": ctrl_params, "lr": lr_ctrl, "weight_decay": 0.0, "name": "task_ctrl"},
        ]
