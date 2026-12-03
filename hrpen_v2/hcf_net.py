import math
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lorentz_ops import (
    euc_busemann,
    euc_dist_sq,
    euc_exp_o,
    lorentz_busemann,
    lorentz_dist_sq,
    lorentz_exp_o,
    lorentz_radius,
)


class HyperbolicCapabilityField(nn.Module):
    """
    HRPEN v2: Hyperbolic Capability Field (HCF) on frozen CLIP ViT-B/16 B5-B12 MLPs.

    Clean separation of three spaces:
      1. Capability Control Space: L_1^32 (or R^32 control) — continuous field z -> g_{i,m}(z)
      2. Neuron Functional State: R^256 (per native neuron, bias-free zero-preserving residual evolution)
      3. Native ViT Residual Stream: R^768 + R^64 learned relational channel for continuous cross-layer transport
    """

    def __init__(
        self,
        clip_visual: nn.Module,
        num_tasks: int = 4,
        geom_dim: int = 32,
        func_dim: int = 256,
        num_channels: int = 4,
        rel_dim: int = 64,
        dec_hidden: int = 1024,
        num_evo_steps: int = 3,
        geometry: str = "lorentz",
        use_native_stream: bool = True,
        nat_init_scale: float = 1.0,
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
        init_radius_target: float = 0.95,
        init_task_std: float = 0.25,
        target_init_eta: float = 2e-3,
        tau_bounds: Tuple[float, float] = (0.1, 4.0),
        ablate_messages: bool = False,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        assert func_dim % num_channels == 0
        self.geometry = geometry
        self.use_native_stream = bool(use_native_stream)
        self.num_tasks = num_tasks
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
        self.tau_min, self.tau_max = tau_bounds
        self.ablate_messages = ablate_messages
        self.use_checkpoint = use_checkpoint

        # 1. Extract static B5-B12 MLP carrier descriptors & norm-preserving calibrated native Read/Write vectors
        q0_list, w1_list, w2_list, w1_norms, w2_norms, layer_ids = [], [], [], [], [], []
        with torch.no_grad():
            for slot, idx in enumerate(block_indices):
                mlp = clip_visual.transformer.resblocks[idx].mlp
                w1 = mlp.c_fc.weight.detach().float().cpu()         # [3072, 768] Read
                w2 = mlp.c_proj.weight.detach().float().cpu()       # [768, 3072] Write^T
                b1 = mlp.c_fc.bias.detach().float().cpu().unsqueeze(-1)
                q0_l = torch.cat([w1, w2.t(), b1], dim=-1)          # [3072, 1537]
                q0_list.append(q0_l)
                w1_list.append(w1)
                w2_list.append(w2.t())
                w1_norms.append(torch.linalg.norm(w1, ord="fro"))
                w2_norms.append(torch.linalg.norm(w2, ord="fro"))
                layer_ids.append(torch.full((self.M,), slot, dtype=torch.long))

            q0 = torch.cat(q0_list, dim=0)  # [24576, 1537]
            q0_norm = (q0 - q0.mean(dim=0, keepdim=True)) / q0.std(dim=0, keepdim=True).clamp_min(1e-6)

            wR_all = torch.stack(w1_list, dim=0)  # [8, 3072, 768]
            wW_all = torch.stack(w2_list, dim=0)  # [8, 3072, 768]
            wR_rms = torch.linalg.norm(wR_all, dim=-1).mean().clamp_min(1e-6)
            wW_rms = torch.linalg.norm(wW_all, dim=-1).mean().clamp_min(1e-6)
            # Calibrated native keys preserve per-neuron relative norms with mean L2 norm == 1.0
            wR_cal = wR_all / wR_rms
            wW_cal = wW_all / wW_rms
            l_ids = torch.cat(layer_ids, dim=0)

        self.register_buffer("Q0_norm", q0_norm)               # [24576, 1537]
        self.register_buffer("wR_cal", wR_cal)                 # [8, 3072, 768]
        self.register_buffer("wW_cal", wW_cal)                 # [8, 3072, 768]
        self.register_buffer("layer_ids", l_ids)               # [24576]
        self.register_buffer("w1_base_norms", torch.stack(w1_norms))
        self.register_buffer("w2_base_norms", torch.stack(w2_norms))

        # 2. Wide Native Neuron Encoder: 1537 + layer_emb(16) -> 512 -> 256
        self.layer_emb = nn.Embedding(self.L, 16)
        self.role_emb = nn.Embedding(2, 16)
        self.enc_trunk = nn.Sequential(
            nn.Linear(1537 + 16, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, func_dim),
            nn.LayerNorm(func_dim),
        )

        # 3. Continuous Multi-Channel Geometric Response (M_ch=4 channels in H^32 / R^32)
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

        self.xi_net = nn.Sequential(
            nn.Linear(func_dim + func_dim + 16, 128),
            nn.SiLU(),
            nn.Linear(128, num_channels * geom_dim),
        )

        init_tau_p = (1.0 - self.tau_min) / (self.tau_max - self.tau_min)
        init_raw_tau = math.log(init_tau_p / (1.0 - init_tau_p))
        self.raw_tau_d = nn.Parameter(torch.full((2, num_channels), init_raw_tau))
        self.raw_tau_B = nn.Parameter(torch.full((2, num_channels), init_raw_tau))

        # Task tangent positions v_t in R^32 -> z_t = Exp_o(v_t)
        self.task_v = nn.ParameterList([
            nn.Parameter(torch.randn(geom_dim) * init_task_std)
            for _ in range(num_tasks)
        ])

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

        init_softplus_1 = math.log(math.expm1(1.0))
        init_softplus_nat = math.log(math.expm1(max(float(nat_init_scale), 1e-4)))
        if self.use_native_stream:
            self.log_nat_scale = nn.Parameter(torch.tensor(init_softplus_nat))
        else:
            self.register_buffer("log_nat_scale", torch.tensor(-20.0))
        self.log_rel_scale = nn.Parameter(torch.tensor(init_softplus_1))

        # Cross-layer transport weights A_{m, l, k} initialized uniform (logits = 0)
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

        # 6. Wide Joint Read-Write Conditioned Decoder (NO Softplus, NO odd symmetry)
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

        # Calibrate initial gamma_R, gamma_W so initial eta_l ~ target_init_eta
        if num_tasks > 0:
            with torch.no_grad():
                v_probe = self.task_v[0]
                dw1_p, dw2_p, _ = self.forward_capability_field([v_probe], [1.0])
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

    # --- Geometry dispatch ---
    def _exp_o(self, v: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_o(v) if self.geometry == "lorentz" else euc_exp_o(v)

    def _dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def _busemann(self, p: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return lorentz_busemann(p, xi) if self.geometry == "lorentz" else euc_busemann(p, xi)

    def _tau_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        tau_d = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau_d)
        tau_B = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau_B)
        return tau_d, tau_B

    def _channel_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        nat_s = F.softplus(self.log_nat_scale) if self.use_native_stream else torch.zeros_like(self.log_rel_scale)
        rel_s = F.softplus(self.log_rel_scale)
        return nat_s, rel_s

    def encode_neurons(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute wide neuron features f [N, 256] and geometric anchors aR, aW [N, M_ch, 32]."""
        f = self.enc_trunk(torch.cat([self.Q0_norm, self.layer_emb(self.layer_ids)], dim=-1))
        r_emb = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
        w_emb = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
        vR = self.anchor_head(torch.cat([f, r_emb], dim=-1)).view(self.N, self.M_ch, self.d)
        vW = self.anchor_head(torch.cat([f, w_emb], dim=-1)).view(self.N, self.M_ch, self.d)
        return f, self._exp_o(vR), self._exp_o(vW)

    def compute_field_responses(
        self,
        f: torch.Tensor,
        h: torch.Tensor,
        aR: torch.Tensor,
        aW: torch.Tensor,
        z_list: List[torch.Tensor],
        alphas: Sequence[float],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute g_R, g_W [N, M_ch] and step-adaptive xi_R, xi_W [N, M_ch, d]."""
        r_emb = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
        w_emb = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
        fh_r = torch.cat([f, h, r_emb], dim=-1)
        fh_w = torch.cat([f, h, w_emb], dim=-1)
        xi_R = F.normalize(self.xi_net(fh_r).view(self.N, self.M_ch, self.d), p=2, dim=-1, eps=1e-8)
        xi_W = F.normalize(self.xi_net(fh_w).view(self.N, self.M_ch, self.d), p=2, dim=-1, eps=1e-8)

        tau_d, tau_B = self._tau_scales()
        g_R = torch.zeros((self.N, self.M_ch), device=f.device, dtype=f.dtype)
        g_W = torch.zeros((self.N, self.M_ch), device=f.device, dtype=f.dtype)

        for z_k, alpha_k in zip(z_list, alphas):
            z_exp = z_k.view(1, 1, self.d).expand(self.N, self.M_ch, self.d)
            d2_R = self._dist_sq(aR, z_exp)
            d2_W = self._dist_sq(aW, z_exp)
            b_R = self._busemann(z_exp, xi_R)
            b_W = self._busemann(z_exp, xi_W)
            loc_R = torch.exp(-d2_R / (2.0 * (tau_d[0].unsqueeze(0) ** 2)))
            loc_W = torch.exp(-d2_W / (2.0 * (tau_d[1].unsqueeze(0) ** 2)))
            dir_R = torch.tanh(-b_R / tau_B[0].unsqueeze(0))
            dir_W = torch.tanh(-b_W / tau_B[1].unsqueeze(0))
            g_R = g_R + alpha_k * (loc_R * dir_R)
            g_W = g_W + alpha_k * (loc_W * dir_W)

        return g_R, g_W, xi_R, xi_W

    def _compute_messages(
        self,
        f: torch.Tensor,
        h: torch.Tensor,
        g_R: torch.Tensor,
        g_W: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute continuous residual-stream + learned relational cross-layer messages."""
        if self.ablate_messages:
            zeros = torch.zeros_like(f)
            return zeros, zeros, {
                "nat_norm_R": torch.tensor(0.0, device=f.device),
                "rel_norm_R": torch.tensor(0.0, device=f.device),
                "nat_norm_W": torch.tensor(0.0, device=f.device),
                "rel_norm_W": torch.tensor(0.0, device=f.device),
            }

        # Source signals [N, M_ch, ch_dim]
        v_R = (
            g_R.unsqueeze(-1) * self.V_R(f).view(self.N, self.M_ch, self.ch_dim)
            + self.U_R(h).view(self.N, self.M_ch, self.ch_dim)
        ).view(self.L, self.M, self.D_f)
        v_W = (
            g_W.unsqueeze(-1) * self.V_W(f).view(self.N, self.M_ch, self.ch_dim)
            + self.U_W(h).view(self.N, self.M_ch, self.ch_dim)
        ).view(self.L, self.M, self.D_f)

        fh = torch.cat([f, h], dim=-1)
        rel_R = (self.rel_R_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
        rel_W = (self.rel_W_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)

        inv_sqrt_M = 1.0 / math.sqrt(float(self.M))
        nat_s, rel_s = self._channel_scales()
        A_R = F.softmax(self.A_R_logits, dim=-1)  # [M_ch, L, L] (target l, source k)
        A_W = F.softmax(self.A_W_logits, dim=-1)

        # Learned 64d channel aggregation: [L, 64, 256] -> [L, 64, M_ch, ch_dim]
        S_rel_W = torch.bmm(rel_W.transpose(1, 2), v_W) * inv_sqrt_M  # [L, 64, 256]
        S_rel_R = torch.bmm(rel_R.transpose(1, 2), v_R) * inv_sqrt_M
        Sbar_rel_R = torch.einsum("mlk,kdmc->ldmc", A_R, S_rel_W.view(self.L, self.rel_dim, self.M_ch, self.ch_dim)).reshape(self.L, self.rel_dim, self.D_f)
        Sbar_rel_W = torch.einsum("mlk,kdmc->ldmc", A_W, S_rel_R.view(self.L, self.rel_dim, self.M_ch, self.ch_dim)).reshape(self.L, self.rel_dim, self.D_f)
        M_rel_R = rel_s * torch.bmm(rel_R, Sbar_rel_R).reshape(self.N, self.D_f)
        M_rel_W = rel_s * torch.bmm(rel_W, Sbar_rel_W).reshape(self.N, self.D_f)

        if self.use_native_stream:
            S_nat_W = torch.bmm(self.wW_cal.transpose(1, 2), v_W) * inv_sqrt_M  # [L, 768, 256]
            S_nat_R = torch.bmm(self.wR_cal.transpose(1, 2), v_R) * inv_sqrt_M
            Sbar_nat_R = torch.einsum("mlk,kdmc->ldmc", A_R, S_nat_W.view(self.L, 768, self.M_ch, self.ch_dim)).reshape(self.L, 768, self.D_f)
            Sbar_nat_W = torch.einsum("mlk,kdmc->ldmc", A_W, S_nat_R.view(self.L, 768, self.M_ch, self.ch_dim)).reshape(self.L, 768, self.D_f)
            M_nat_R = nat_s * torch.bmm(self.wR_cal, Sbar_nat_R).reshape(self.N, self.D_f)
            M_nat_W = nat_s * torch.bmm(self.wW_cal, Sbar_nat_W).reshape(self.N, self.D_f)
            M_R = M_nat_R + M_rel_R
            M_W = M_nat_W + M_rel_W
        else:
            M_nat_R = torch.zeros_like(M_rel_R)
            M_nat_W = torch.zeros_like(M_rel_W)
            M_R = M_rel_R
            M_W = M_rel_W

        with torch.no_grad():
            stats = {
                "nat_norm_R": torch.linalg.norm(M_nat_R, dim=-1).mean(),
                "rel_norm_R": torch.linalg.norm(M_rel_R, dim=-1).mean(),
                "nat_norm_W": torch.linalg.norm(M_nat_W, dim=-1).mean(),
                "rel_norm_W": torch.linalg.norm(M_rel_W, dim=-1).mean(),
            }
        return M_R, M_W, stats

    def _evolve_one_step(
        self,
        f: torch.Tensor,
        h: torch.Tensor,
        aR: torch.Tensor,
        aW: torch.Tensor,
        z_list: List[torch.Tensor],
        alphas: Sequence[float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_R, g_W, _, _ = self.compute_field_responses(f, h, aR, aW, z_list, alphas)
        M_R, M_W, _ = self._compute_messages(f, h, g_R, g_W)
        m_hid = F.silu(self.res_msg_in(torch.cat([M_R, M_W], dim=-1)))
        ctx = self.res_ctx_gate(torch.cat([f, h], dim=-1))
        dh = self.res_out(m_hid * ctx)
        return h + dh, dh

    def decode_deltas(
        self, f: torch.Tensor, h_S: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Wide joint Read-Write conditioned decoder (zero-exact at h_S=0, unconstrained sign & non-odd).
        Returns dW1 [L, 3072, 768], dW2 [L, 768, 3072].
        """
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

    def forward_capability_field(
        self,
        v_list: List[torch.Tensor],
        alphas: Optional[Sequence[float]] = None,
        stop_step: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Evaluate W_0 + G_theta({(Exp_o(v_k), alpha_k)}).
        Supports single-point task evaluation and multi-point EC composition.
        """
        if alphas is None:
            alphas = [1.0] * len(v_list)
        steps_to_run = self.S if stop_step is None else stop_step

        with torch.amp.autocast(device_type=self.Q0_norm.device.type, enabled=False):
            f, aR, aW = self.encode_neurons()
            z_list = [self._exp_o(v.float()) for v in v_list]
            h = torch.zeros_like(f)

            for _ in range(steps_to_run):
                if self.use_checkpoint and torch.is_grad_enabled():
                    h, dh = checkpoint(
                        self._evolve_one_step, f, h, aR, aW, z_list, alphas, use_reentrant=False
                    )
                else:
                    h, dh = self._evolve_one_step(f, h, aR, aW, z_list, alphas)

            dW1, dW2 = self.decode_deltas(f, h)

            with torch.no_grad():
                dW1_norms = torch.linalg.norm(dW1.reshape(self.L, -1), dim=-1)
                dW2_norms = torch.linalg.norm(dW2.reshape(self.L, -1), dim=-1)
                eta_all = torch.sqrt(dW1_norms ** 2 + dW2_norms ** 2) / torch.sqrt(
                    self.w1_base_norms ** 2 + self.w2_base_norms ** 2
                )
                z_rad = [
                    lorentz_radius(zk) if self.geometry == "lorentz" else torch.linalg.norm(zk)
                    for zk in z_list
                ]
                tau_d, tau_B = self._tau_scales()
                nat_s, rel_s = self._channel_scales()
                info = {
                    "z_radius": torch.stack(z_rad).mean(),
                    "h_norm": torch.linalg.norm(h, dim=-1).mean(),
                    "eta_layer": eta_all,
                    "tau_d": tau_d.detach(),
                    "tau_B": tau_B.detach(),
                    "nat_scale": nat_s.detach(),
                    "rel_scale": rel_s.detach(),
                }
            return dW1, dW2, info

    def forward_task_deltas(
        self, task_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        return self.forward_capability_field([self.task_v[task_id]], [1.0])

    @torch.no_grad()
    def forward_task_deltas_at_step(
        self, task_id: int, stop_step: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        was_training = self.training
        self.eval()
        try:
            dw1, dw2, _ = self.forward_capability_field([self.task_v[task_id]], [1.0], stop_step=stop_step)
            return dw1.float(), dw2.float()
        finally:
            self.train(was_training)

    @torch.no_grad()
    def collect_field_diagnostics(self, task_id: int) -> Dict:
        """Pure observational telemetry across steps s=0..S-1."""
        was_training = self.training
        self.eval()
        try:
            f, aR, aW = self.encode_neurons()
            z = self._exp_o(self.task_v[task_id].float())
            h = torch.zeros_like(f)

            dh_list = []
            dh_norms = []
            h_norms = []
            xi_cos_vs_s0 = []
            g_stats = []
            msg_ratios = []
            xi_R0 = xi_W0 = None

            for s in range(self.S):
                g_R, g_W, xi_R, xi_W = self.compute_field_responses(f, h, aR, aW, [z], [1.0])
                if xi_R0 is None:
                    xi_R0, xi_W0 = xi_R, xi_W
                xi_cos_vs_s0.append({
                    "R": round(float((xi_R * xi_R0).sum(dim=-1).mean().item()), 4),
                    "W": round(float((xi_W * xi_W0).sum(dim=-1).mean().item()), 4),
                })
                g_stats.append({
                    "gR_abs_mean": [round(float(x), 4) for x in g_R.abs().mean(dim=0).tolist()],
                    "gW_abs_mean": [round(float(x), 4) for x in g_W.abs().mean(dim=0).tolist()],
                    "gR_std": [round(float(x), 4) for x in g_R.std(dim=0).tolist()],
                    "gW_std": [round(float(x), 4) for x in g_W.std(dim=0).tolist()],
                })

                M_R, M_W, m_st = self._compute_messages(f, h, g_R, g_W)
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
                dh = self.res_out(m_hid * ctx)
                h = h + dh

                dh_list.append(dh.reshape(-1))
                dh_norms.append(round(float(torch.linalg.norm(dh, dim=-1).mean().item()), 4))
                h_norms.append(round(float(torch.linalg.norm(h, dim=-1).mean().item()), 4))

            step_cos = []
            for s in range(self.S - 1):
                c = F.cosine_similarity(dh_list[s].unsqueeze(0), dh_list[s + 1].unsqueeze(0)).item()
                step_cos.append(round(float(c), 4))

            dW1, dW2 = self.decode_deltas(f, h)
            dW1_n = torch.linalg.norm(dW1.reshape(self.L, -1), dim=-1)
            dW2_n = torch.linalg.norm(dW2.reshape(self.L, -1), dim=-1)
            eta = [round(float(x), 5) for x in (torch.sqrt(dW1_n ** 2 + dW2_n ** 2) / torch.sqrt(self.w1_base_norms ** 2 + self.w2_base_norms ** 2)).tolist()]

            A_R = F.softmax(self.A_R_logits, dim=-1).mean(dim=0).cpu().tolist()
            A_W = F.softmax(self.A_W_logits, dim=-1).mean(dim=0).cpu().tolist()
            nat_s, rel_s = self._channel_scales()
            tau_d, tau_B = self._tau_scales()

            return {
                "z_radius": round(float((lorentz_radius(z) if self.geometry == "lorentz" else torch.linalg.norm(z)).item()), 4),
                "anchor_radius_R": round(float((lorentz_radius(aR) if self.geometry == "lorentz" else torch.linalg.norm(aR, dim=-1)).mean().item()), 4),
                "anchor_radius_W": round(float((lorentz_radius(aW) if self.geometry == "lorentz" else torch.linalg.norm(aW, dim=-1)).mean().item()), 4),
                "dh_norms": dh_norms,
                "h_norms": h_norms,
                "dh_step_cos": step_cos,
                "xi_cos_vs_s0": xi_cos_vs_s0,
                "g_stats": g_stats,
                "msg_ratios": msg_ratios,
                "eta_layer": eta,
                "nat_scale": round(float(nat_s.item()), 4),
                "rel_scale": round(float(rel_s.item()), 4),
                "tau_d": [[round(float(x), 3) for x in row] for row in tau_d.tolist()],
                "tau_B": [[round(float(x), 3) for x in row] for row in tau_B.tolist()],
                "A_R_mean": [[round(float(x), 4) for x in r] for r in A_R],
                "A_W_mean": [[round(float(x), 4) for x in r] for r in A_W],
            }
        finally:
            self.train(was_training)

    @torch.no_grad()
    def clamp_bounded_params(self):
        self.gamma_R.data.clamp_(min=1e-5, max=2.0)
        self.gamma_W.data.clamp_(min=1e-5, max=2.0)

    def optimizer_param_groups(self, lr_main: float = 3e-4, lr_ctrl: float = 2e-3, wd: float = 1e-2):
        ctrl_params = list(self.task_v.parameters())
        ctrl_ids = {id(p) for p in ctrl_params}
        decay, nodecay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in ctrl_ids:
                continue
            if (
                "bias" in name
                or "LayerNorm" in name
                or "raw_tau" in name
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
            {"params": ctrl_params, "lr": lr_ctrl, "weight_decay": 0.0, "name": "task_v"},
        ]
