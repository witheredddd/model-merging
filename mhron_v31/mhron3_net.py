import math
from typing import Dict, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lorentz_ops_v3 import (
    euc_dist_sq,
    euc_exp_o,
    euc_hyperplane_signed_dist,
    euc_log_o,
    euc_radius,
    euc_shadow_cone_exact,
    lorentz_dist_sq,
    lorentz_exp_o,
    lorentz_hyperplane_signed_dist,
    lorentz_log_o,
    lorentz_radius,
    lorentz_shadow_cone_exact,
    smooth_bound,
    wendland_c2_from_dist_sq,
)
from native_calib_v3 import NativeCircuitCalibrator

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class MHRON3Net(nn.Module):
    """
    MHRON 3.0: Continuous Hyperbolic Parameter Organization Constrained by Native CLIP Circuits.

    Strict architectural principles:
      1. No 32-region prototypes, no region dynamic states, no transition matrices T_{l-l'}, no self-referential L_hier.
      2. Neuron 4-channel R/W ports sit directly in H^32 (or matched R^32) with nonlinear neuron-varying R/W heads.
      3. Support functions phi^a_{i,m}(z) = k_{i,m}^a(z) + lambda^a_m * sigma(E_exact(p_{i,m}^a -> z)/tau_cone),
         WITHOUT forced sum-to-1 row normalization on write-back (weak support decays proportionally).
      4. Frozen finite quadrature measure nu (default M=64 Sobol points, switchable 32/64/128 for refinement audit).
      5. Three native calibrated signed pathways (Residual k<l, OV k<m<=l, QK k<m<=l) via factored Section 6.1/6.2
         integrals + preserved HLOF NoContrast M_local, projected separately into 3-step NoContrast evolution.
      6. Continuous task calling field a_t(z) = s_t * [g_theta(z, c_t) - g_theta(z, 0)] injected once at source.
    """

    def __init__(
        self,
        clip_visual: nn.Module,
        calib: NativeCircuitCalibrator,
        num_tasks: int = 4,
        geom_dim: int = 32,
        func_dim: int = 256,
        num_channels: int = 4,
        rel_dim: int = 64,
        ctrl_dim: int = 16,
        dec_hidden: int = 1024,
        num_evo_steps: int = 3,
        num_quad: int = 64,
        geometry: str = "lorentz",
        use_cone: bool = True,
        use_res_native: bool = True,
        use_ov: bool = True,
        use_qk: bool = True,
        use_local: bool = True,
        use_checkpoint: bool = True,
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
        r0_cone: float = 0.10,
        r_border: float = 0.25,
        r_max: float = 3.50,
        rho_bounds: Tuple[float, float] = (0.35, 8.0),
        tau_cone_init: float = 0.18,
        init_dh_target: float = 0.04,
        step_eta_max: float = 2.5,
        target_init_eta: float = 2e-3,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        assert func_dim % num_channels == 0
        self.geometry = geometry
        self.use_cone = bool(use_cone)
        self.use_res_native = bool(use_res_native)
        self.use_ov = bool(use_ov)
        self.use_qk = bool(use_qk)
        self.use_local = bool(use_local)
        self.use_checkpoint = bool(use_checkpoint)

        self.num_tasks = int(num_tasks)
        self.d = int(geom_dim)
        self.D_f = int(func_dim)
        self.M_ch = int(num_channels)
        self.ch_dim = self.D_f // self.M_ch  # 64
        self.rel_dim = int(rel_dim)
        self.ctrl_dim = int(ctrl_dim)
        self.dec_hidden = int(dec_hidden)
        self.S = int(num_evo_steps)
        self.block_indices = tuple(block_indices)
        self.L = len(self.block_indices)
        self.M = 3072
        self.N = self.L * self.M
        self.H = calib.H
        self.D_clip = 768

        self.r0_cone = float(r0_cone)
        self.r_border = float(r_border)
        self.r_max = float(r_max)
        self.rho_min, self.rho_max = rho_bounds
        self.step_eta_max = float(step_eta_max)

        # Register frozen native calibration factors (single global RMS scalar normalization preserves signs & relative magnitudes)
        self.rank_res = calib.rank_res
        self.rank_ov = min(8, calib.rank_ov)
        self.rank_qk = min(8, calib.rank_qk)
        self.attn_ch_dim = 32

        def _global_unit_scale(U_t: torch.Tensor, V_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            u = U_t.detach().float().clone()
            v = V_t.detach().float().clone()
            u_nz = u[u != 0]
            v_nz = v[v != 0]
            su = float(torch.sqrt((u_nz * u_nz).mean()).clamp_min(1e-8).item()) if u_nz.numel() > 0 else 1.0
            sv = float(torch.sqrt((v_nz * v_nz).mean()).clamp_min(1e-8).item()) if v_nz.numel() > 0 else 1.0
            return u / su, v / sv

        U_res_n, V_res_n = _global_unit_scale(calib.U_res, calib.V_res)
        U_ov_n, V_ov_n = _global_unit_scale(calib.U_ov[..., : self.rank_ov], calib.V_ov[..., : self.rank_ov])
        U_qk_n, V_qk_n = _global_unit_scale(calib.U_qk[..., : self.rank_qk], calib.V_qk[..., : self.rank_qk])
        self.register_buffer("U_res", U_res_n)
        self.register_buffer("V_res", V_res_n)
        self.register_buffer("U_ov", U_ov_n)
        self.register_buffer("V_ov", V_ov_n)
        self.register_buffer("U_qk", U_qk_n)
        self.register_buffer("V_qk", V_qk_n)

        # Standardize frozen Head I/O residual-space descriptors across active blocks m=1..L-1
        def _std_desc(x: torch.Tensor) -> torch.Tensor:
            xf = x.detach().float()
            mu = xf[1:].mean(dim=(0, 1), keepdim=True)
            sd = xf[1:].std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
            out = torch.zeros_like(xf)
            out[1:] = (xf[1:] - mu) / sd
            return out

        self.register_buffer("head_ov_in_desc", _std_desc(calib.head_ov_in_desc))
        self.register_buffer("head_ov_out_desc", _std_desc(calib.head_ov_out_desc))
        self.register_buffer("head_qk_in_desc", _std_desc(calib.head_qk_in_desc))
        self.register_buffer("head_qk_out_desc", _std_desc(calib.head_qk_out_desc))

        # 1. Static B5-B12 MLP carrier descriptors (preserved HLOF base)
        q0_list, w1_norms, w2_norms, layer_ids = [], [], [], []
        with torch.no_grad():
            for slot, idx in enumerate(self.block_indices):
                mlp = clip_visual.transformer.resblocks[idx].mlp
                w1 = mlp.c_fc.weight.detach().float().cpu()
                w2 = mlp.c_proj.weight.detach().float().cpu()
                b1 = mlp.c_fc.bias.detach().float().cpu().unsqueeze(-1)
                q0_list.append(torch.cat([w1, w2.t(), b1], dim=-1))
                w1_norms.append(float(torch.linalg.norm(w1).item()))
                w2_norms.append(float(torch.linalg.norm(w2).item()))
                layer_ids.append(torch.full((self.M,), slot, dtype=torch.long))
        q0_all = torch.cat(q0_list, dim=0)
        q_mean = q0_all.mean(dim=0, keepdim=True)
        q_std = q0_all.std(dim=0, keepdim=True).clamp_min(1e-5)
        self.register_buffer("Q0_norm", (q0_all - q_mean) / q_std)
        self.register_buffer("layer_ids", torch.cat(layer_ids, dim=0))
        self.register_buffer("w1_base_norms", torch.tensor(w1_norms, dtype=torch.float32))
        self.register_buffer("w2_base_norms", torch.tensor(w2_norms, dtype=torch.float32))

        self.layer_emb = nn.Embedding(self.L, 32)
        self.enc_trunk = nn.Sequential(
            nn.Linear(1537 + 32, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, func_dim),
            nn.LayerNorm(func_dim),
        )

        # 2. Nonlinear neuron-varying Role-Conditioned R/W Anchor Heads
        self.role_emb = nn.Embedding(2, 32)  # 0=Read, 1=Write
        self.anchor_head = nn.Sequential(
            nn.Linear(func_dim + 32, 256),
            nn.SiLU(),
            nn.Linear(256, num_channels * geom_dim),
        )
        self.raw_rho = nn.Parameter(torch.zeros(2, num_channels))  # [R/W, M_ch]
        if self.use_cone:
            self.raw_cone_lambda = nn.Parameter(torch.full((2, num_channels), math.log(math.expm1(0.25))))
            self.raw_tau_cone = nn.Parameter(torch.tensor(math.log(math.expm1(tau_cone_init))))
        else:
            self.register_buffer("raw_cone_lambda", torch.full((2, num_channels), -30.0))
            self.register_buffer("raw_tau_cone", torch.tensor(math.log(math.expm1(tau_cone_init))))

        # 3. Head I/O Hyperbolic Supports & Cross-Scale Geometric Kernels (OV & QK separated)
        self.head_role_emb = nn.Embedding(4, 16)  # 0=OV_in, 1=OV_out, 2=QK_in, 3=QK_out
        self.head_io_net = nn.Sequential(
            nn.Linear(self.D_clip + 16, 128),
            nn.SiLU(),
            nn.Linear(128, geom_dim),
        )
        self.raw_rho_head = nn.Parameter(torch.zeros(4))  # OV_in, OV_out, QK_in, QK_out
        if self.use_cone:
            self.raw_head_lambda = nn.Parameter(torch.full((4,), math.log(math.expm1(0.20))))
        else:
            self.register_buffer("raw_head_lambda", torch.full((4,), -30.0))
        self.raw_tau_kappa_ov = nn.Parameter(torch.full((self.L, self.H), math.log(math.expm1(1.2))))
        self.raw_tau_kappa_qk = nn.Parameter(torch.full((self.L, self.H), math.log(math.expm1(1.2))))

        # 4. Frozen Finite Quadrature Measure nu (switchable M via set_quadrature)
        self.register_buffer("quad_z", torch.zeros(num_quad, geom_dim))
        self.register_buffer("quad_w", torch.zeros(num_quad))
        self.num_quad = int(num_quad)

        # 5. Continuous Task Calling Field Generator a_t(z) = s_t * [g_theta(z, c_t) - g_theta(z, 0)]
        # Low-capacity hyperbolic coordinate modulation to avoid lookup-table memorization of quad nodes
        self.task_c = nn.Parameter(torch.randn(num_tasks, ctrl_dim) * 0.35)
        self.task_raw_s = nn.Parameter(torch.full((num_tasks,), math.log(math.expm1(1.0))))
        self.field_z_proj = nn.Linear(geom_dim, 32, bias=True)
        self.field_c_scale = nn.Linear(ctrl_dim, 32, bias=True)
        self.field_c_shift = nn.Linear(ctrl_dim, 32, bias=True)
        self.field_out = nn.Linear(32, num_channels, bias=False)

        # 6. Four Independent Bias-Free Pathway Source & Projection Modules + 3-Step Evolution + Differential Decoder
        self.V_src = nn.Linear(func_dim, func_dim, bias=False)
        self.U_src = nn.Linear(func_dim, func_dim, bias=False)

        # Preserved HLOF local signed relation pathway (strictly distinct from native residual)
        self.xi_net = nn.Sequential(
            nn.Linear(2 * func_dim + 32, 128),
            nn.SiLU(),
            nn.Linear(128, num_channels * geom_dim),
        )
        self.raw_tau_s = nn.Parameter(torch.full((2, num_channels), math.log(math.expm1(0.25))))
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
        self.A_local_logits = nn.Parameter(torch.zeros(num_channels, self.L, self.L))

        # Separate pathway identity projections (no biases so 0 input -> exact 0 output)
        self.ov_v_proj = nn.Linear(self.ch_dim, self.attn_ch_dim, bias=False)
        self.qk_v_proj = nn.Linear(self.ch_dim, self.attn_ch_dim, bias=False)
        self.P_local = nn.Linear(func_dim, 256, bias=False)
        self.P_res = nn.Linear(func_dim, 256, bias=False)
        self.P_ov = nn.Linear(num_channels * self.attn_ch_dim, 256, bias=False)
        self.P_qk = nn.Linear(num_channels * self.attn_ch_dim, 256, bias=False)

        self.raw_gain_local = nn.Parameter(torch.tensor(0.0))
        self.raw_gain_res = nn.Parameter(torch.tensor(math.log(0.5)))
        self.raw_gain_ov = nn.Parameter(torch.tensor(math.log(0.5)))
        self.raw_gain_qk = nn.Parameter(torch.tensor(math.log(0.5)))

        self.evo_in = nn.Linear(1024, 512, bias=False)
        self.evo_ctx_gate = nn.Sequential(
            nn.Linear(2 * func_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 512),
        )
        self.evo_out = nn.Linear(512, func_dim, bias=False)

        # Differential joint Read-Write decoder: Delta W = D(f, h^3) - D(f, 0)
        self.phi_h = nn.Linear(func_dim, func_dim, bias=False)
        self.phi_gate = nn.Sequential(nn.Linear(func_dim, func_dim), nn.Sigmoid())
        self.dec_layer_emb = nn.Embedding(self.L, 32)
        self.dec_f = nn.Linear(func_dim + 32, dec_hidden)
        self.dec_h = nn.Linear(func_dim, dec_hidden, bias=False)
        self.dec_out = nn.Linear(dec_hidden, 1536, bias=False)
        self.gamma_R = nn.Parameter(torch.ones(self.L))
        self.gamma_W = nn.Parameter(torch.ones(self.L))

        # Move to CLIP device BEFORE calibration
        dev = next(clip_visual.parameters()).device
        self.to(dev)
        self.set_quadrature(num_quad)
        self._calibrate_init(init_dh_target, target_init_eta)

    # --- Geometry Helpers ---
    def _exp_o(self, v: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_o(v) if self.geometry == "lorentz" else euc_exp_o(v)

    def _log_o(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_log_o(p) if self.geometry == "lorentz" else euc_log_o(p)

    def _dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def _radius(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_radius(p) if self.geometry == "lorentz" else euc_radius(p)

    def _cone_margin(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        if self.geometry == "lorentz":
            return lorentz_shadow_cone_exact(src, dst, r0=self.r0_cone)
        return euc_shadow_cone_exact(src, dst, r0=self.r0_cone)

    def _hyperplane_signed_dist(self, z: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return lorentz_hyperplane_signed_dist(z, xi) if self.geometry == "lorentz" else euc_hyperplane_signed_dist(z, xi)

    def _bound_tangent(self, v: torch.Tensor) -> torch.Tensor:
        """Map unconstrained tangent vector into bounded annulus r in [r_border, r_max]."""
        s = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-6)
        dir_v = v / s
        rad = self.r_border + (self.r_max - self.r_border) * torch.sigmoid(s - 1.0)
        return dir_v * rad

    @torch.no_grad()
    def set_quadrature(self, num_quad: int) -> None:
        """
        Freeze deterministic nested Sobol QMC points over safe radial shells [0.35, 2.20].
        Allows exact refinement convergence auditing (M=32 -> 64 -> 128) without changing model weights.
        """
        dev = self.Q0_norm.device
        sobol = torch.quasirandom.SobolEngine(dimension=self.d + 1, scramble=True, seed=98765)
        u = sobol.draw(int(num_quad), dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)
        # Box-Muller / Inverse Normal CDF for isotropic directions, last coordinate for radial shell
        g = torch.erfinv(2.0 * u[:, : self.d] - 1.0) * math.sqrt(2.0)
        dirs = F.normalize(g, p=2, dim=-1)
        rads = 0.35 + (2.20 - 0.35) * u[:, self.d :].pow(0.75)
        z_pts = self._exp_o((dirs * rads).to(dev))
        w_pts = torch.full((int(num_quad),), 1.0 / float(num_quad), dtype=torch.float32, device=dev)
        self.num_quad = int(num_quad)
        self.quad_z = z_pts
        self.quad_w = w_pts

    @torch.no_grad()
    def _calibrate_init(self, init_dh_target: float, target_init_eta: float) -> None:
        was_train = self.training
        self.eval()
        dev = self.Q0_norm.device

        f_0, pR_0, pW_0 = self.encode_ports()
        # Calibrate rho so each channel spans median port-to-quadrature distance cleanly
        z_q = self.quad_z
        raw_rho = torch.empty((2, self.M_ch), dtype=torch.float32, device=dev)
        for m in range(self.M_ch):
            dR = torch.sqrt(self._dist_sq(pR_0[::16, m].unsqueeze(1), z_q.unsqueeze(0)).clamp_min(0.0))
            dW = torch.sqrt(self._dist_sq(pW_0[::16, m].unsqueeze(1), z_q.unsqueeze(0)).clamp_min(0.0))
            qR = max(self.rho_min + 0.05, min(self.rho_max - 0.5, 1.35 * float(torch.quantile(dR.reshape(-1), 0.50).item())))
            qW = max(self.rho_min + 0.05, min(self.rho_max - 0.5, 1.35 * float(torch.quantile(dW.reshape(-1), 0.50).item())))
            pRu = (qR - self.rho_min) / (self.rho_max - self.rho_min)
            pWu = (qW - self.rho_min) / (self.rho_max - self.rho_min)
            raw_rho[0, m] = math.log(pRu / (1.0 - pRu))
            raw_rho[1, m] = math.log(pWu / (1.0 - pWu))
        self.raw_rho.copy_(raw_rho)

        # Calibrate Head rho similarly
        eta_all = self.encode_head_anchors()
        raw_rh = torch.empty(4, dtype=torch.float32, device=dev)
        for k in range(4):
            dh = torch.sqrt(self._dist_sq(eta_all[k, 1:].reshape(-1, self.d).unsqueeze(1), z_q.unsqueeze(0)).clamp_min(0.0))
            qh = max(self.rho_min + 0.05, min(self.rho_max - 0.5, 1.35 * float(torch.quantile(dh.reshape(-1), 0.50).item())))
            phu = (qh - self.rho_min) / (self.rho_max - self.rho_min)
            raw_rh[k] = math.log(phu / (1.0 - phu))
        self.raw_rho_head.copy_(raw_rh)

        # Balance initial pathway projections on task 0
        a_0 = self.compute_task_field(0)
        geo = self.build_support_context(pR_0, pW_0)
        h0 = torch.zeros_like(f_0)
        v0 = self.V_src(f_0).view(self.L, self.M, self.M_ch, self.ch_dim)
        m_loc, m_res, m_ov, m_qk = self._compute_all_pathways(f_0, h0, v0, pR_0, pW_0, geo, a_0)

        def _match_norm(tensor: torch.Tensor, target: float = 0.05) -> float:
            n = float(torch.linalg.norm(tensor, dim=-1).mean().item())
            return target / max(n, 1e-12)

        if self.use_local:
            self.raw_gain_local.fill_(math.log(_match_norm(self.P_local(m_loc), 0.05)))
        if self.use_res_native:
            self.raw_gain_res.fill_(math.log(_match_norm(self.P_res(m_res), 0.05)))
        if self.use_ov:
            self.raw_gain_ov.fill_(math.log(_match_norm(self.P_ov(m_ov), 0.05)))
        if self.use_qk:
            self.raw_gain_qk.fill_(math.log(_match_norm(self.P_qk(m_qk), 0.05)))

        # Scale evo_out so step-0 dh ~ init_dh_target
        h1, dh0, _ = self._evolve_step_from_msgs(f_0, h0, m_loc, m_res, m_ov, m_qk)
        dh_n = float(torch.linalg.norm(dh0, dim=-1).mean().item())
        if dh_n > 1e-8:
            self.evo_out.weight.mul_(float(init_dh_target) / dh_n)

        # Scale decoder gamma_R, gamma_W so initial delta weight relative norm eta_l ~ target_init_eta
        dW1_0, dW2_0, _ = self.forward_from_calling_field(a_0)
        eta_0 = float(
            (
                torch.sqrt(
                    torch.linalg.norm(dW1_0.reshape(self.L, -1), dim=-1) ** 2
                    + torch.linalg.norm(dW2_0.reshape(self.L, -1), dim=-1) ** 2
                )
                / torch.sqrt(self.w1_base_norms ** 2 + self.w2_base_norms ** 2)
            ).mean().item()
        )
        g_init = max(1e-4, min(0.5, float(target_init_eta) / max(eta_0, 1e-8)))
        self.gamma_R.fill_(g_init)
        self.gamma_W.fill_(g_init)
        self.train(was_train)

    def encode_ports(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.enc_trunk(torch.cat([self.Q0_norm, self.layer_emb(self.layer_ids)], dim=-1))
        r_e = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
        w_e = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
        vR = self._bound_tangent(self.anchor_head(torch.cat([f, r_e], dim=-1)).view(self.N, self.M_ch, self.d))
        vW = self._bound_tangent(self.anchor_head(torch.cat([f, w_e], dim=-1)).view(self.N, self.M_ch, self.d))
        return f, self._exp_o(vR), self._exp_o(vW)

    def encode_head_anchors(self) -> torch.Tensor:
        """Returns 4 sets of bounded Head I/O anchors [4, L, H, d] on manifold."""
        descs = [self.head_ov_in_desc, self.head_ov_out_desc, self.head_qk_in_desc, self.head_qk_out_desc]
        out = []
        for role_id, desc in enumerate(descs):
            re = self.head_role_emb.weight[role_id].view(1, 1, -1).expand(self.L, self.H, -1)
            v = self._bound_tangent(self.head_io_net(torch.cat([desc, re], dim=-1)))
            out.append(self._exp_o(v))
        return torch.stack(out, dim=0)

    def _scales(self):
        rho = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho)
        rho_head = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho_head)
        tau_cone = F.softplus(self.raw_tau_cone).clamp(0.06, 1.0)
        lam_port = F.softplus(self.raw_cone_lambda) if self.use_cone else torch.zeros_like(self.raw_cone_lambda)
        lam_head = F.softplus(self.raw_head_lambda) if self.use_cone else torch.zeros_like(self.raw_head_lambda)
        return rho, rho_head, tau_cone, lam_port, lam_head

    def evaluate_calling_field(self, z_pts: torch.Tensor, c: torch.Tensor, s_amp: torch.Tensor) -> torch.Tensor:
        """
        a_t(z) = s_t * [g_theta(z, c_t) - g_theta(z, 0)] over quadrature points z_pts [Q, d].
        Strictly zero when c == 0 or s_amp == 0.
        """
        z_tan = self._log_o(z_pts)  # [Q, d]
        h_z = self.field_z_proj(z_tan)  # [Q, 32]
        c_zero = torch.zeros_like(c)
        g_c = self.field_out(torch.tanh(h_z * torch.tanh(self.field_c_scale(c)).unsqueeze(0) + self.field_c_shift(c).unsqueeze(0)))
        g_0 = self.field_out(torch.tanh(h_z * torch.tanh(self.field_c_scale(c_zero)).unsqueeze(0) + self.field_c_shift(c_zero).unsqueeze(0)))
        return s_amp * (g_c - g_0)  # [Q, M_ch]

    def compute_task_field(self, task_id: int) -> torch.Tensor:
        s_t = F.softplus(self.task_raw_s[task_id])
        return self.evaluate_calling_field(self.quad_z, self.task_c[task_id], s_t)

    def _eval_layer_port_supports(
        self,
        pr_l: torch.Tensor,
        pw_l: torch.Tensor,
        z_exp: torch.Tensor,
        rhoR: torch.Tensor,
        rhoW: torch.Tensor,
        tau_cone: torch.Tensor,
        lamR: torch.Tensor,
        lamW: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kR = wendland_c2_from_dist_sq(self._dist_sq(pr_l, z_exp), rhoR)
        kW = wendland_c2_from_dist_sq(self._dist_sq(pw_l, z_exp), rhoW)
        if self.use_cone:
            sR = torch.sigmoid(self._cone_margin(pr_l, z_exp) / tau_cone)
            sW = torch.sigmoid(self._cone_margin(pw_l, z_exp) / tau_cone)
            return kR + lamR * sR, kW + lamW * sW
        return kR, kW

    def build_support_context(self, pR: torch.Tensor, pW: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Evaluate 4-channel port supports phi^R/W(zeta_q) and Head I/O supports + geometric kernels."""
        rho, rho_head, tau_cone, lam_port, lam_head = self._scales()
        z_q = self.quad_z  # [Q, d]
        Q = z_q.shape[0]
        pR_b = pR.view(self.L, self.M, self.M_ch, self.d)
        pW_b = pW.view(self.L, self.M, self.M_ch, self.d)
        z_exp = z_q.view(1, 1, Q, self.d)
        rhoR = rho[0].view(1, self.M_ch, 1)
        rhoW = rho[1].view(1, self.M_ch, 1)
        lamR = lam_port[0].view(1, self.M_ch, 1)
        lamW = lam_port[1].view(1, self.M_ch, 1)
        ckpt_ports = bool(self.use_checkpoint and self.training and (pR.requires_grad or pW.requires_grad))

        phiR_list, phiW_list = [], []
        for l_idx in range(self.L):
            pr_l = pR_b[l_idx].unsqueeze(2)  # [M, M_ch, 1, d]
            pw_l = pW_b[l_idx].unsqueeze(2)
            if ckpt_ports:
                phi_r_l, phi_w_l = checkpoint(
                    self._eval_layer_port_supports, pr_l, pw_l, z_exp, rhoR, rhoW, tau_cone, lamR, lamW,
                    use_reentrant=False,
                )
            else:
                phi_r_l, phi_w_l = self._eval_layer_port_supports(
                    pr_l, pw_l, z_exp, rhoR, rhoW, tau_cone, lamR, lamW
                )
            phiR_list.append(phi_r_l)
            phiW_list.append(phi_w_l)

        phi_R = torch.stack(phiR_list, dim=0)  # [L, M, M_ch, Q]
        phi_W = torch.stack(phiW_list, dim=0)  # [L, M, M_ch, Q]

        # Head I/O supports [L, H, Q]
        eta_all = self.encode_head_anchors()  # [4, L, H, d]
        chi_list = []
        z_h_exp = z_q.view(1, 1, Q, self.d)
        for k in range(4):
            src_h = eta_all[k].unsqueeze(2)  # [L, H, 1, d]
            kh = wendland_c2_from_dist_sq(self._dist_sq(src_h, z_h_exp), rho_head[k])
            if self.use_cone:
                sh = torch.sigmoid(self._cone_margin(src_h, z_h_exp) / tau_cone)
                chi_list.append(kh + lam_head[k] * sh)
            else:
                chi_list.append(kh)

        d2_qq = self._dist_sq(z_q.unsqueeze(1), z_q.unsqueeze(0))  # [Q, Q]
        tau_ov = F.softplus(self.raw_tau_kappa_ov).clamp(0.1, 8.0).view(self.L, self.H, 1, 1)
        tau_qk = F.softplus(self.raw_tau_kappa_qk).clamp(0.1, 8.0).view(self.L, self.H, 1, 1)
        kappa_ov = torch.exp(-d2_qq.view(1, 1, Q, Q) / tau_ov)
        kappa_qk = torch.exp(-d2_qq.view(1, 1, Q, Q) / tau_qk)

        return {
            "phi_R": phi_R,
            "phi_W": phi_W,
            "chi_ov_in": chi_list[0],
            "chi_ov_out": chi_list[1],
            "chi_qk_in": chi_list[2],
            "chi_qk_out": chi_list[3],
            "kappa_ov": kappa_ov,
            "kappa_qk": kappa_qk,
        }

    def _compute_local_msg(
        self, f: torch.Tensor, h: torch.Tensor, v_src: torch.Tensor, geo: Dict[str, torch.Tensor], a_field: torch.Tensor
    ) -> torch.Tensor:
        if not self.use_local:
            return torch.zeros_like(f)
        fh = torch.cat([f, h], dim=-1)
        xi_rw = F.normalize(self.xi_net(torch.cat([fh, self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)], dim=-1)).view(self.N, self.M_ch, self.d), p=2, dim=-1, eps=1e-8)
        xi_ww = F.normalize(self.xi_net(torch.cat([fh, self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)], dim=-1)).view(self.N, self.M_ch, self.d), p=2, dim=-1, eps=1e-8)
        tau_s = F.softplus(self.raw_tau_s).clamp(0.05, 4.0)

        # Signed hyperplane scores at quadrature nodes [N, M_ch, Q] -> contracted with a_field [Q, M_ch]
        s_R = torch.tanh(self._hyperplane_signed_dist(self.quad_z.view(1, 1, -1, self.d), xi_rw.unsqueeze(2)) / tau_s[0].view(1, self.M_ch, 1))
        s_W = torch.tanh(self._hyperplane_signed_dist(self.quad_z.view(1, 1, -1, self.d), xi_ww.unsqueeze(2)) / tau_s[1].view(1, self.M_ch, 1))

        wa = (self.quad_w.unsqueeze(1) * a_field).t().view(1, 1, self.M_ch, self.num_quad)  # [1, 1, M_ch, Q]
        c_W = (geo["phi_W"] * s_W.view(self.L, self.M, self.M_ch, -1) * wa).sum(dim=-1)    # [L, M, M_ch] (exact 0 if a_field==0)
        c_R_sup = (geo["phi_R"] * s_R.view(self.L, self.M, self.M_ch, -1) * self.quad_w.view(1, 1, 1, -1)).sum(dim=-1)

        rel_R = (self.rel_R_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
        rel_W = (self.rel_W_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
        inv_sqrt_M = 1.0 / math.sqrt(float(self.M))

        v_w_in = (c_W.unsqueeze(-1) * v_src).reshape(self.L, self.M, self.D_f)  # [L, M, D_f]
        S_w = torch.bmm(rel_W.transpose(1, 2), v_w_in) * inv_sqrt_M             # [L, rel_dim, D_f]
        A_loc = F.softmax(self.A_local_logits, dim=-1)
        S_bar = torch.einsum("mlk,kdmc->ldmc", A_loc, S_w.view(self.L, self.rel_dim, self.M_ch, self.ch_dim)).reshape(self.L, self.rel_dim, self.D_f)
        M_raw = torch.bmm(rel_R, S_bar).view(self.L, self.M, self.M_ch, self.ch_dim)
        return (c_R_sup.unsqueeze(-1) * M_raw).reshape(self.N, self.D_f)

    def _compute_res_msg(
        self, v_src: torch.Tensor, phi_R: torch.Tensor, phi_W: torch.Tensor, a_field: torch.Tensor
    ) -> torch.Tensor:
        """Section 6.1 exact single-calling factored integral over causal pairs k < l."""
        if not self.use_res_native:
            return torch.zeros(self.N, self.D_f, device=v_src.device, dtype=v_src.dtype)
        wa_t = (self.quad_w.unsqueeze(1) * a_field).t().unsqueeze(-1)  # [M_ch, Q, 1]
        m_res = torch.zeros((self.L, self.M, self.M_ch, self.ch_dim), device=v_src.device, dtype=v_src.dtype)
        phi_W_t = phi_W.permute(0, 2, 3, 1).contiguous()  # [L, M_ch, Q, M]
        phi_R_t = phi_R.permute(0, 2, 1, 3).contiguous()  # [L, M_ch, M, Q]
        v_ch = v_src.permute(0, 2, 1, 3).contiguous()     # [L, M_ch, M, ch_dim]

        for l_dst in range(1, self.L):
            acc_l = torch.zeros((self.M_ch, self.M, self.ch_dim), device=v_src.device, dtype=v_src.dtype)
            for k_src in range(l_dst):
                V_lk = self.V_res[l_dst, k_src]  # [M, r]
                U_lk = self.U_res[l_dst, k_src]  # [M, r]
                Vv = (v_ch[k_src].unsqueeze(2) * V_lk.view(1, self.M, self.rank_res, 1)).reshape(self.M_ch, self.M, self.rank_res * self.ch_dim)
                S_W = torch.bmm(phi_W_t[k_src], Vv) * wa_t  # [M_ch, Q, r*ch_dim]
                T_l = torch.bmm(phi_R_t[l_dst], S_W).view(self.M_ch, self.M, self.rank_res, self.ch_dim)
                acc_l = acc_l + (T_l * U_lk.view(1, self.M, self.rank_res, 1)).sum(dim=2)
            m_res[l_dst] = acc_l.permute(1, 0, 2)
        return m_res.reshape(self.N, self.D_f)

    def _compute_attn_block_msg(
        self,
        m_blk: int,
        v_src: torch.Tensor,
        phi_R_dst: torch.Tensor,
        phi_W_src: torch.Tensor,
        chi_in_m: torch.Tensor,
        chi_out_m: torch.Tensor,
        kappa_m: torch.Tensor,
        U_m: torch.Tensor,
        V_m: torch.Tensor,
        a_field: torch.Tensor,
    ) -> torch.Tensor:
        """Section 6.2 exact factored double integral for all H=12 heads at Attention block m_blk."""
        Q = self.num_quad
        r = U_m.shape[-1]
        d_c = v_src.shape[-1]
        n_src = m_blk * self.M
        n_dst = (self.L - m_blk) * self.M
        wa_t = (self.quad_w.unsqueeze(1) * a_field).t()  # [M_ch, Q]
        qw = self.quad_w  # [Q]

        phi_W_flat = phi_W_src.reshape(n_src, self.M_ch, Q).permute(1, 2, 0)  # [M_ch, Q, n_src]
        phi_R_flat = phi_R_dst.reshape(n_dst, self.M_ch, Q).permute(1, 0, 2)  # [M_ch, n_dst, Q]
        v_flat = v_src[:m_blk].reshape(n_src, self.M_ch, d_c).permute(1, 0, 2)  # [M_ch, n_src, d_c]

        acc_dst = torch.zeros((self.M_ch, n_dst, d_c), device=v_src.device, dtype=v_src.dtype)
        for h in range(self.H):
            V_mh = V_m[h, :n_src]       # [n_src, r]
            U_mh = U_m[h, m_blk * self.M :]  # [n_dst, r]
            Vv = (v_flat.unsqueeze(2) * V_mh.view(1, n_src, r, 1)).reshape(self.M_ch, n_src, r * d_c)
            E_in = torch.bmm(phi_W_flat, Vv)  # [M_ch, Q, r*d_c]
            wt_in = (wa_t * chi_in_m[h].unsqueeze(0)).unsqueeze(-1)  # [M_ch, Q, 1]
            E_in_w = E_in * wt_in

            K_h = (qw * chi_out_m[h]).view(Q, 1) * kappa_m[h]  # [Q, Q']
            E_out = torch.bmm(K_h.unsqueeze(0).expand(self.M_ch, -1, -1), E_in_w)  # [M_ch, Q, r*d_c]
            T_dst = torch.bmm(phi_R_flat, E_out).view(self.M_ch, n_dst, r, d_c)
            acc_dst = acc_dst + (T_dst * U_mh.view(1, n_dst, r, 1)).sum(dim=2)
        return acc_dst.permute(1, 0, 2).reshape(self.L - m_blk, self.M, self.M_ch * d_c)

    def _compute_all_pathways(
        self,
        f: torch.Tensor,
        h_state: torch.Tensor,
        v_src: torch.Tensor,
        pR: torch.Tensor,
        pW: torch.Tensor,
        geo: Dict[str, torch.Tensor],
        a_field: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        phi_R, phi_W = geo["phi_R"], geo["phi_W"]

        if self.use_checkpoint and self.training and a_field.requires_grad:
            m_local = checkpoint(self._compute_local_msg, f, h_state, v_src, geo, a_field, use_reentrant=False)
            m_res = checkpoint(self._compute_res_msg, v_src, phi_R, phi_W, a_field, use_reentrant=False)
        else:
            m_local = self._compute_local_msg(f, h_state, v_src, geo, a_field)
            m_res = self._compute_res_msg(v_src, phi_R, phi_W, a_field)

        if self.use_ov:
            v_ov = self.ov_v_proj(v_src)  # [L, M, M_ch, attn_ch_dim]
            m_ov_blk = torch.zeros((self.L, self.M, self.M_ch * self.attn_ch_dim), device=f.device, dtype=f.dtype)
            for m_blk in range(1, self.L):
                fn_args = (
                    m_blk, v_ov, phi_R[m_blk:], phi_W[:m_blk],
                    geo["chi_ov_in"][m_blk], geo["chi_ov_out"][m_blk], geo["kappa_ov"][m_blk],
                    self.U_ov[m_blk], self.V_ov[m_blk], a_field,
                )
                out_m = checkpoint(self._compute_attn_block_msg, *fn_args, use_reentrant=False) if (self.use_checkpoint and self.training and a_field.requires_grad) else self._compute_attn_block_msg(*fn_args)
                m_ov_blk[m_blk:] = m_ov_blk[m_blk:] + out_m
            m_ov = m_ov_blk.reshape(self.N, self.M_ch * self.attn_ch_dim)
        else:
            m_ov = torch.zeros((self.N, self.M_ch * self.attn_ch_dim), device=f.device, dtype=f.dtype)

        if self.use_qk:
            v_qk = self.qk_v_proj(v_src)
            m_qk_blk = torch.zeros((self.L, self.M, self.M_ch * self.attn_ch_dim), device=f.device, dtype=f.dtype)
            for m_blk in range(1, self.L):
                fn_args = (
                    m_blk, v_qk, phi_R[m_blk:], phi_W[:m_blk],
                    geo["chi_qk_in"][m_blk], geo["chi_qk_out"][m_blk], geo["kappa_qk"][m_blk],
                    self.U_qk[m_blk], self.V_qk[m_blk], a_field,
                )
                out_m = checkpoint(self._compute_attn_block_msg, *fn_args, use_reentrant=False) if (self.use_checkpoint and self.training and a_field.requires_grad) else self._compute_attn_block_msg(*fn_args)
                m_qk_blk[m_blk:] = m_qk_blk[m_blk:] + out_m
            m_qk = m_qk_blk.reshape(self.N, self.M_ch * self.attn_ch_dim)
        else:
            m_qk = torch.zeros((self.N, self.M_ch * self.attn_ch_dim), device=f.device, dtype=f.dtype)

        return m_local, m_res, m_ov, m_qk

    def _evolve_step_from_msgs(
        self, f: torch.Tensor, h_state: torch.Tensor,
        m_local: torch.Tensor, m_res: torch.Tensor, m_ov: torch.Tensor, m_qk: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        p_loc = torch.exp(self.raw_gain_local.clamp(-12.0, 12.0)) * self.P_local(m_local) if self.use_local else torch.zeros((self.N, 256), device=f.device, dtype=f.dtype)
        p_res = torch.exp(self.raw_gain_res.clamp(-12.0, 12.0)) * self.P_res(m_res) if self.use_res_native else torch.zeros((self.N, 256), device=f.device, dtype=f.dtype)
        p_ov = torch.exp(self.raw_gain_ov.clamp(-12.0, 12.0)) * self.P_ov(m_ov) if self.use_ov else torch.zeros((self.N, 256), device=f.device, dtype=f.dtype)
        p_qk = torch.exp(self.raw_gain_qk.clamp(-12.0, 12.0)) * self.P_qk(m_qk) if self.use_qk else torch.zeros((self.N, 256), device=f.device, dtype=f.dtype)

        with torch.no_grad():
            proj_norms = {
                "local": float(torch.linalg.norm(p_loc, dim=-1).mean().item()),
                "res": float(torch.linalg.norm(p_res, dim=-1).mean().item()),
                "ov": float(torch.linalg.norm(p_ov, dim=-1).mean().item()),
                "qk": float(torch.linalg.norm(p_qk, dim=-1).mean().item()),
            }

        hid = F.silu(self.evo_in(torch.cat([p_loc, p_res, p_ov, p_qk], dim=-1)))
        ctx = self.evo_ctx_gate(torch.cat([f, h_state], dim=-1))
        dh = smooth_bound(self.evo_out(hid * ctx), eta_max=self.step_eta_max)
        return h_state + dh, dh, proj_norms

    def decode_deltas(self, f: torch.Tensor, h_S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
            dw1_layers.append(self.gamma_R[l] * dq[:, :768])
            dw2_layers.append((self.gamma_W[l] * dq[:, 768:]).t().contiguous())
        return torch.stack(dw1_layers, dim=0), torch.stack(dw2_layers, dim=0)

    def forward_from_calling_field_with_ctx(
        self,
        a_field: torch.Tensor,
        f: torch.Tensor,
        pR: torch.Tensor,
        pW: torch.Tensor,
        geo: Dict[str, torch.Tensor],
        stop_step: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        steps_to_run = self.S if stop_step is None else stop_step
        with torch.amp.autocast(device_type=self.Q0_norm.device.type, enabled=False):
            h = torch.zeros_like(f)
            last_msgs = None
            last_proj = {"local": 0.0, "res": 0.0, "ov": 0.0, "qk": 0.0}
            for _ in range(steps_to_run):
                v_src = (self.V_src(f) + self.U_src(h)).view(self.L, self.M, self.M_ch, self.ch_dim)
                m_loc, m_res, m_ov, m_qk = self._compute_all_pathways(f, h, v_src, pR, pW, geo, a_field)
                h, dh, last_proj = self._evolve_step_from_msgs(f, h, m_loc, m_res, m_ov, m_qk)
                last_msgs = (m_loc, m_res, m_ov, m_qk)

            dW1, dW2 = self.decode_deltas(f, h)
            with torch.no_grad():
                dW1_n = torch.linalg.norm(dW1.reshape(self.L, -1), dim=-1)
                dW2_n = torch.linalg.norm(dW2.reshape(self.L, -1), dim=-1)
                eta_all = torch.sqrt(dW1_n ** 2 + dW2_n ** 2) / torch.sqrt(self.w1_base_norms ** 2 + self.w2_base_norms ** 2)
                pR_rad = self._radius(pR)
                pW_rad = self._radius(pW)
                raw_norms = {
                    "local": float(torch.linalg.norm(last_msgs[0], dim=-1).mean().item()) if last_msgs else 0.0,
                    "res": float(torch.linalg.norm(last_msgs[1], dim=-1).mean().item()) if last_msgs else 0.0,
                    "ov": float(torch.linalg.norm(last_msgs[2], dim=-1).mean().item()) if last_msgs else 0.0,
                    "qk": float(torch.linalg.norm(last_msgs[3], dim=-1).mean().item()) if last_msgs else 0.0,
                }
                proj_tot = sum(last_proj.values()) + 1e-12
                proj_shares = {k: v / proj_tot for k, v in last_proj.items()}
                info = {
                    "eta_layer": eta_all,
                    "dW1_norm": float(torch.linalg.norm(dW1).item()),
                    "dW2_norm": float(torch.linalg.norm(dW2).item()),
                    "h_norm": torch.linalg.norm(h, dim=-1).mean(),
                    "pR_rad_mean": pR_rad.mean(),
                    "pW_rad_mean": pW_rad.mean(),
                    "msg_norms": raw_norms,
                    "raw_msg_norms": raw_norms,
                    "proj_msg_norms": last_proj,
                    "proj_msg_shares": proj_shares,
                }
            return dW1, dW2, info

    def forward_from_calling_field(
        self, a_field: torch.Tensor, stop_step: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=self.Q0_norm.device.type, enabled=False):
            f, pR, pW = self.encode_ports()
            geo = self.build_support_context(pR, pW)
            return self.forward_from_calling_field_with_ctx(a_field, f, pR, pW, geo, stop_step=stop_step)

    def forward_task_deltas(self, task_id: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        return self.forward_from_calling_field(self.compute_task_field(task_id))

    @torch.no_grad()
    def forward_ec_deltas_with_ctx(
        self,
        alphas: Sequence[float],
        f: torch.Tensor,
        pR: torch.Tensor,
        pW: torch.Tensor,
        geo: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        was_train = self.training
        self.eval()
        try:
            a_comb = torch.zeros((self.num_quad, self.M_ch), device=self.quad_z.device, dtype=torch.float32)
            for tid, a_val in enumerate(alphas):
                if float(a_val) != 0.0:
                    a_comb = a_comb + float(a_val) * self.compute_task_field(tid)
            return self.forward_from_calling_field_with_ctx(a_comb, f, pR, pW, geo)
        finally:
            self.train(was_train)

    @torch.no_grad()
    def forward_ec_deltas(self, alphas: Sequence[float]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        was_train = self.training
        self.eval()
        try:
            f, pR, pW = self.encode_ports()
            geo = self.build_support_context(pR, pW)
            return self.forward_ec_deltas_with_ctx(alphas, f, pR, pW, geo)
        finally:
            self.train(was_train)
