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
from native_port_init import make_native_projection_weights

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def _compute_pr(vals: torch.Tensor, qw: torch.Tensor) -> torch.Tensor:
    """Normalized participation ratio (sum w*v)^2 / sum(w*v^2) along last dim."""
    m1 = (vals * qw).sum(dim=-1)
    m2 = ((vals * vals) * qw).sum(dim=-1)
    return torch.where(m2 > 1e-24, (m1 * m1) / m2.clamp_min(1e-24), torch.zeros_like(m1))


class MHRON31Net(nn.Module):
    """
    MHRON 3.1: Decoupled Port Geometry (G1), Floor-Calibrated Dual Support (G2),
    Task-Independent Fixed Reference Mixed Measure nu_0 with Anchor-Tangent Cone Sampling (G3),
    and Bounded Local Gaussian Calling Field (G4).

    When geom_v31=0 and field_v31=0 and r0_cone=0.1, state_dict and forward strictly match MHRON3Net (3.0).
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
        num_quad: int = 128,
        geometry: str = "lorentz",
        use_cone: bool = True,
        use_res_native: bool = True,
        use_ov: bool = True,
        use_qk: bool = True,
        use_local: bool = True,
        use_checkpoint: bool = True,
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
        r0_cone: float = 0.50,
        r_border: float = 0.25,
        r_max: float = 3.50,
        rho_bounds: Tuple[float, float] = (0.35, 8.0),
        tau_cone_init: float = 0.18,
        init_dh_target: float = 0.04,
        step_eta_max: float = 2.5,
        target_init_eta: float = 2e-3,
        geom_v31: int = 1,
        field_v31: int = 1,
        mu_min: float = 0.1,
        n_ctrl: int = 8,
        rho_max_v31: float = 2.5,
        cone_tau_mode: str = "abs",
        dir_init_mode: str = "current",
        native_feats: Optional[Dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        assert func_dim % num_channels == 0
        assert cone_tau_mode in ("abs", "rel")
        assert dir_init_mode in ("current", "random", "native_pca", "native_bal", "native_co_pca", "native_co_bal", "native_kr_pca", "native_kr_bal", "native_kr_l2_pca", "native_kr_l2_bal")
        self.geometry = geometry
        self.use_cone = bool(use_cone)
        self.use_res_native = bool(use_res_native)
        self.use_ov = bool(use_ov)
        self.use_qk = bool(use_qk)
        self.use_local = bool(use_local)
        self.use_checkpoint = bool(use_checkpoint)

        self.geom_v31 = int(geom_v31)
        self.field_v31 = int(field_v31)
        self.mu_min = float(mu_min)
        self.n_ctrl = int(n_ctrl)
        self.rho_min_v31 = 0.15
        self.rho_max_v31 = float(rho_max_v31)
        self.cone_tau_mode = str(cone_tau_mode)
        self.dir_init_mode = str(dir_init_mode)
        self.support_mode = "mix"  # "mix", "g0", "g1", "drop_H", "drop_L"

        self.num_tasks = int(num_tasks)
        self.d = int(geom_dim)
        self.D_f = int(func_dim)
        self.M_ch = int(num_channels)
        self.ch_dim = self.D_f // self.M_ch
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

        # Preserve exact 3.0 operating ranks (rank_res=16, rank_ov/qk=8)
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

        # 1. Static B5-B12 MLP carrier descriptors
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

        # 2. R/W Anchor Heads + 3. Head I/O Nets
        self.role_emb = nn.Embedding(2, 32)
        if self.geom_v31:
            self.anchor_head = nn.Sequential(
                nn.Linear(func_dim + 32, 256),
                nn.SiLU(),
                nn.Linear(256, num_channels * (geom_dim + 3)),
            )
            self.raw_tau_cone = nn.Parameter(torch.tensor(math.log(math.expm1(tau_cone_init))))
            self.head_role_emb = nn.Embedding(4, 16)
            self.head_io_net = nn.Sequential(
                nn.Linear(self.D_clip + 16, 128),
                nn.SiLU(),
                nn.Linear(128, geom_dim + 2),
            )
            # Stratified b0 buffers on [0.7, 3.3], identically constructed across geometries
            self.register_buffer("port_b0", self._make_stratified_b0((2, self.N, self.M_ch), seed=1234))
            self.register_buffer("head_b0", self._make_stratified_b0((4, self.L, self.H), seed=1235))
            self.register_buffer("ref_pool_v", torch.zeros(16384, geom_dim))
            self.register_buffer("c0_port", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("c0_head", torch.tensor(0.0, dtype=torch.float32))
            self._port_aux: Optional[Dict[str, torch.Tensor]] = None
            self._head_rho: Optional[torch.Tensor] = None

            if self.dir_init_mode != "current":
                self._zero_init_anchor_dir_rows()
                if self.dir_init_mode == "random":
                    gen_dp = torch.Generator(device="cpu").manual_seed(2468)
                    dp = torch.randn((2, self.N, num_channels, geom_dim), generator=gen_dp, dtype=torch.float32)
                    self.register_buffer("init_dir_port", F.normalize(dp, p=2, dim=-1, eps=1e-12))
                    gen_dh = torch.Generator(device="cpu").manual_seed(2469)
                    dh = torch.randn((4, self.L, self.H, geom_dim), generator=gen_dh, dtype=torch.float32)
                    self.register_buffer("init_dir_head", F.normalize(dh, p=2, dim=-1, eps=1e-12))
                else:
                    assert native_feats is not None, f"native_feats required for dir_init_mode={self.dir_init_mode}"
                    e_R = native_feats["e_R"].detach().float().cpu()
                    e_W = native_feats["e_W"].detach().float().cpu()
                    e_head = native_feats["e_head"].detach().float().cpu()
                    S_E = native_feats["S_E"].detach().float().cpu()
                    V_E = native_feats["V_E"].detach().float().cpu()
                    feat_dim = int(e_R.shape[-1])
                    self.register_buffer("native_e_R", e_R)
                    self.register_buffer("native_e_W", e_W)
                    self.register_buffer("native_e_head", e_head)
                    w_port, w_head = make_native_projection_weights(
                        e_R, e_W, S_E, V_E, d_g=geom_dim, M_ch=num_channels, mode=self.dir_init_mode
                    )
                    with torch.random.fork_rng(devices=[]):
                        self.native_dir_proj = nn.Linear(feat_dim, num_channels * geom_dim, bias=False)
                        self.head_native_proj = nn.Linear(feat_dim, geom_dim, bias=False)
                    with torch.no_grad():
                        self.native_dir_proj.weight.copy_(w_port)
                        self.head_native_proj.weight.copy_(w_head)
        else:
            self.anchor_head = nn.Sequential(
                nn.Linear(func_dim + 32, 256),
                nn.SiLU(),
                nn.Linear(256, num_channels * geom_dim),
            )
            self.raw_rho = nn.Parameter(torch.zeros(2, num_channels))
            if self.use_cone:
                self.raw_cone_lambda = nn.Parameter(torch.full((2, num_channels), math.log(math.expm1(0.25))))
                self.raw_tau_cone = nn.Parameter(torch.tensor(math.log(math.expm1(tau_cone_init))))
            else:
                self.register_buffer("raw_cone_lambda", torch.full((2, num_channels), -30.0))
                self.register_buffer("raw_tau_cone", torch.tensor(math.log(math.expm1(tau_cone_init))))

            self.head_role_emb = nn.Embedding(4, 16)
            self.head_io_net = nn.Sequential(
                nn.Linear(self.D_clip + 16, 128),
                nn.SiLU(),
                nn.Linear(128, geom_dim),
            )
            self.raw_rho_head = nn.Parameter(torch.zeros(4))
            if self.use_cone:
                self.raw_head_lambda = nn.Parameter(torch.full((4,), math.log(math.expm1(0.20))))
            else:
                self.register_buffer("raw_head_lambda", torch.full((4,), -30.0))

        self.raw_tau_kappa_ov = nn.Parameter(torch.full((self.L, self.H), math.log(math.expm1(1.2))))
        self.raw_tau_kappa_qk = nn.Parameter(torch.full((self.L, self.H), math.log(math.expm1(1.2))))

        # 4. Quadrature buffers
        self.register_buffer("quad_z", torch.zeros(num_quad, geom_dim))
        self.register_buffer("quad_w", torch.zeros(num_quad))
        self.num_quad = int(num_quad)

        # 5. Task Calling Field (3.0 or 3.1 local Gaussian kernels)
        if self.field_v31:
            gen_cu = torch.Generator(device="cpu").manual_seed(777)
            self.field_ctrl_u = nn.Parameter(torch.randn(num_tasks, self.n_ctrl, geom_dim, generator=gen_cu))
            total_c = num_tasks * self.n_ctrl
            qc = (torch.arange(total_c, dtype=torch.float32) + 0.5) / float(total_c)
            rc = (0.3 + 2.7 * qc)[torch.randperm(total_c, generator=torch.Generator(device="cpu").manual_seed(778))]
            pc = (rc - 0.2) / 3.3
            self.field_ctrl_b = nn.Parameter(torch.log(pc / (1.0 - pc)).view(num_tasks, self.n_ctrl))
            gen_beta = torch.Generator(device="cpu").manual_seed(779)
            self.field_beta = nn.Parameter(
                torch.randn(num_tasks, num_channels, self.n_ctrl, generator=gen_beta) / math.sqrt(float(self.n_ctrl))
            )
            self.field_raw_sigma = nn.Parameter(torch.zeros(num_tasks, num_channels, self.n_ctrl))
            self.task_raw_s_ch = nn.Parameter(torch.full((num_tasks, num_channels), math.log(math.expm1(1.0))))
            self.register_buffer("sigma0", torch.tensor(0.0, dtype=torch.float32))
        else:
            self.task_c = nn.Parameter(torch.randn(num_tasks, ctrl_dim) * 0.35)
            self.task_raw_s = nn.Parameter(torch.full((num_tasks,), math.log(math.expm1(1.0))))
            self.field_z_proj = nn.Linear(geom_dim, 32, bias=True)
            self.field_c_scale = nn.Linear(ctrl_dim, 32, bias=True)
            self.field_c_shift = nn.Linear(ctrl_dim, 32, bias=True)
            self.field_out = nn.Linear(32, num_channels, bias=False)

        # 6. Four Pathways + Evolution + Differential Decoder (shared 3.0 backbone)
        self.V_src = nn.Linear(func_dim, func_dim, bias=False)
        self.U_src = nn.Linear(func_dim, func_dim, bias=False)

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

        self.phi_h = nn.Linear(func_dim, func_dim, bias=False)
        self.phi_gate = nn.Sequential(nn.Linear(func_dim, func_dim), nn.Sigmoid())
        self.dec_layer_emb = nn.Embedding(self.L, 32)
        self.dec_f = nn.Linear(func_dim + 32, dec_hidden)
        self.dec_h = nn.Linear(func_dim, dec_hidden, bias=False)
        self.dec_out = nn.Linear(dec_hidden, 1536, bias=False)
        self.gamma_R = nn.Parameter(torch.ones(self.L))
        self.gamma_W = nn.Parameter(torch.ones(self.L))

        dev = next(clip_visual.parameters()).device
        self.to(dev)
        if self.geom_v31:
            self.build_ref_pool()
            self.set_eval_quadrature(num_quad)
        else:
            self.set_quadrature(num_quad)
        self._calibrate_init(init_dh_target, target_init_eta)

    @staticmethod
    def _make_stratified_b0(shape: Tuple[int, ...], seed: int) -> torch.Tensor:
        total = 1
        for s in shape:
            total *= int(s)
        q_idx = (torch.arange(total, dtype=torch.float32) + 0.5) / float(total)
        r_star = 0.7 + 2.6 * q_idx
        perm = torch.randperm(total, generator=torch.Generator(device="cpu").manual_seed(seed))
        r_star = r_star[perm]
        p = (r_star - 0.6) / 2.9
        return torch.log(p / (1.0 - p)).view(*shape)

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
        """Used only in 3.0 (geom_v31=0) compatibility mode."""
        s = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-6)
        dir_v = v / s
        rad = self.r_border + (self.r_max - self.r_border) * torch.sigmoid(s - 1.0)
        return dir_v * rad

    @torch.no_grad()
    def _zero_init_anchor_dir_rows(self) -> None:
        """Zero out only direction output rows in anchor_head & head_io_net, preserving b/c/g init."""
        ah_last = self.anchor_head[-1]
        d = self.d
        stride = d + 3
        row_mask_port = (torch.arange(ah_last.weight.shape[0]) % stride) < d
        ah_last.weight[row_mask_port].zero_()
        if ah_last.bias is not None:
            ah_last.bias[row_mask_port].zero_()

        hi_last = self.head_io_net[-1]
        hi_last.weight[:d].zero_()
        if hi_last.bias is not None:
            hi_last.bias[:d].zero_()

    def _safe_unit_dir(self, u: torch.Tensor) -> torch.Tensor:
        if self.dir_init_mode == "current":
            return u / torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-6)
        nrm_sq = (u * u).sum(dim=-1, keepdim=True)
        degenerate = nrm_sq < 1e-16
        if degenerate.any():
            fb = torch.zeros_like(u)
            fb[..., 0] = 1.0
            u = torch.where(degenerate, fb, u)
            nrm_sq = (u * u).sum(dim=-1, keepdim=True)
        return u / torch.sqrt(nrm_sq.clamp_min(1e-24))

    def _raw_port_components(
        self,
        f: Optional[torch.Tensor] = None,
        port_stride: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if f is None:
            f_sub = self.enc_trunk(
                torch.cat([self.Q0_norm[::port_stride], self.layer_emb(self.layer_ids[::port_stride])], dim=-1)
            )
        else:
            f_sub = f if port_stride == 1 else f[::port_stride]
        n_sub = f_sub.shape[0]
        r_e = self.role_emb.weight[0].unsqueeze(0).expand(n_sub, -1)
        w_e = self.role_emb.weight[1].unsqueeze(0).expand(n_sub, -1)
        vR_raw = self.anchor_head(torch.cat([f_sub, r_e], dim=-1)).view(n_sub, self.M_ch, self.d + 3)
        vW_raw = self.anchor_head(torch.cat([f_sub, w_e], dim=-1)).view(n_sub, self.M_ch, self.d + 3)
        uR_enc, bR, cR, gR_l = vR_raw[..., : self.d], vR_raw[..., self.d], vR_raw[..., self.d + 1], vR_raw[..., self.d + 2]
        uW_enc, bW, cW, gW_l = vW_raw[..., : self.d], vW_raw[..., self.d], vW_raw[..., self.d + 1], vW_raw[..., self.d + 2]

        if self.dir_init_mode == "current":
            uR, uW = uR_enc, uW_enc
        elif self.dir_init_mode == "random":
            uR = self.init_dir_port[0, ::port_stride] + uR_enc
            uW = self.init_dir_port[1, ::port_stride] + uW_enc
        else:
            uR_base = self._safe_unit_dir(
                self.native_dir_proj(self.native_e_R[::port_stride]).view(n_sub, self.M_ch, self.d)
            )
            uW_base = self._safe_unit_dir(
                self.native_dir_proj(self.native_e_W[::port_stride]).view(n_sub, self.M_ch, self.d)
            )
            uR = uR_base + uR_enc
            uW = uW_base + uW_enc

        dirR = self._safe_unit_dir(uR)
        dirW = self._safe_unit_dir(uW)
        rR = 0.6 + 2.9 * torch.sigmoid(bR + self.port_b0[0, ::port_stride])
        rW = 0.6 + 2.9 * torch.sigmoid(bW + self.port_b0[1, ::port_stride])
        return f_sub, dirR, dirW, rR, rW, cR, cW, gR_l, gW_l

    def _raw_head_components(self) -> Tuple[list, list, list]:
        descs = [self.head_ov_in_desc, self.head_ov_out_desc, self.head_qk_in_desc, self.head_qk_out_desc]
        dirs, rads, cs = [], [], []
        for role_id, desc in enumerate(descs):
            re = self.head_role_emb.weight[role_id].view(1, 1, -1).expand(self.L, self.H, -1)
            raw = self.head_io_net(torch.cat([desc, re], dim=-1))
            uh_enc, bh, ch = raw[..., : self.d], raw[..., self.d], raw[..., self.d + 1]
            if self.dir_init_mode == "current":
                uh = uh_enc
            elif self.dir_init_mode == "random":
                uh = self.init_dir_head[role_id] + uh_enc
            else:
                uh = self._safe_unit_dir(self.head_native_proj(self.native_e_head[role_id])) + uh_enc
            dirs.append(self._safe_unit_dir(uh))
            rads.append(0.6 + 2.9 * torch.sigmoid(bh + self.head_b0[role_id]))
            cs.append(ch)
        return dirs, rads, cs

    @torch.no_grad()
    def build_ref_pool(self) -> None:
        """Extract step-0 R/W port tangent vectors r*dir cleanly before any calibration."""
        was_train = self.training
        self.eval()
        _, dirR, dirW, rR, rW, _, _, _, _ = self._raw_port_components(f=None, port_stride=1)
        tanR = (dirR * rR.unsqueeze(-1)).reshape(-1, self.d)
        tanW = (dirW * rW.unsqueeze(-1)).reshape(-1, self.d)
        all_tan = torch.cat([tanR, tanW], dim=0)

        n_pick = min(self.ref_pool_v.shape[0], all_tan.shape[0])
        perm = torch.randperm(all_tan.shape[0], generator=torch.Generator(device="cpu").manual_seed(4321))[:n_pick]
        self.ref_pool_v.copy_(all_tan[perm.to(all_tan.device)].detach())
        self.train(was_train)

    @torch.no_grad()
    def sample_nodes(self, Q: int, gen: torch.Generator, return_meta: bool = False):
        """
        Sample Q manifold nodes on task-independent mixed reference measure nu_0 = 0.5*bg + 0.5*port:
          - Background Q//2: stratified r in [0.35, 3.80], isotropic directions -> exp_o.
          - Port-aware Q - Q//2: shared ref_pool_v anchors & identical RNG order across Lor/Euc;
            prob 0.6 native anchor-tangent-space cone sampling Exp_{p}(delta*v) (r0=0.5, theta in [0, psi(r)/2]),
            prob 0.4 local tangent jitter v_a + 0.25*N(0, I/d) -> exp_o.
        """
        dev = self.Q0_norm.device
        Q_bg = Q // 2
        Q_port = Q - Q_bg

        # Background nodes
        u_r = torch.rand(Q_bg, generator=gen, dtype=torch.float32)
        r_k = 0.35 + 3.45 * (torch.arange(Q_bg, dtype=torch.float32) + u_r) / float(Q_bg)
        g_bg = torch.randn((Q_bg, self.d), generator=gen, dtype=torch.float32)
        v_bg = F.normalize(g_bg, p=2, dim=-1) * r_k.unsqueeze(-1)
        z_bg = self._exp_o(v_bg.to(dev))

        # Port-aware nodes (shared RNG sequence on CPU)
        ref_cpu = self.ref_pool_v.detach().float().cpu()
        pick = torch.randint(0, ref_cpu.shape[0], (Q_port,), generator=gen)
        v_a = ref_cpu[pick].double()  # [Q_port, d]
        is_cone = torch.rand(Q_port, generator=gen) < 0.6
        deltas = torch.tensor([0.3, 0.8, 1.5], dtype=torch.float64)
        delta_idx = torch.randint(0, 3, (Q_port,), generator=gen)
        delta = deltas[delta_idx].unsqueeze(-1)
        u_theta = torch.rand((Q_port, 1), generator=gen, dtype=torch.float64)
        g_orth = torch.randn((Q_port, self.d), generator=gen, dtype=torch.float32).double()
        g_jit = torch.randn((Q_port, self.d), generator=gen, dtype=torch.float32) / math.sqrt(float(self.d))

        r_a = v_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        n_a = v_a / r_a
        g_perp = g_orth - (g_orth * n_a).sum(dim=-1, keepdim=True) * n_a
        if self.d == 2:
            perp_fb = torch.stack([-n_a[:, 1], n_a[:, 0]], dim=-1)
            g_perp = torch.where(g_perp.norm(dim=-1, keepdim=True) < 1e-8, perp_fb, g_perp)
        xi_s = F.normalize(g_perp, p=2, dim=-1, eps=1e-12)

        if self.geometry == "lorentz":
            sin_psi = (math.sinh(self.r0_cone) / torch.sinh(r_a.clamp_min(self.r0_cone + 1e-4))).clamp(max=0.999999)
            psi = torch.arcsin(sin_psi)
            theta = u_theta * (0.5 * psi)
            z_cone = (
                torch.cosh(delta) * torch.sinh(r_a) * n_a
                + torch.sinh(delta) * (torch.cos(theta) * torch.cosh(r_a) * n_a + torch.sin(theta) * xi_s)
            ).float()
        else:
            sin_psi = (self.r0_cone / r_a.clamp_min(self.r0_cone + 1e-4)).clamp(max=0.999999)
            psi = torch.arcsin(sin_psi)
            theta = u_theta * (0.5 * psi)
            z_cone = (r_a * n_a + delta * (torch.cos(theta) * n_a + torch.sin(theta) * xi_s)).float()

        v_jit = v_a.float() + 0.25 * g_jit
        z_jit = self._exp_o(v_jit.to(dev))
        z_port = torch.where(is_cone.to(dev).unsqueeze(-1), z_cone.to(dev), z_jit)

        z_all = torch.cat([z_bg, z_port], dim=0)
        if not return_meta:
            return z_all
        meta = {
            "is_cone_all": torch.cat([torch.zeros(Q_bg, dtype=torch.bool), is_cone], dim=0).to(dev),
            "anchor_v_a": v_a.float().to(dev),
            "is_cone_port": is_cone.to(dev),
        }
        return z_all, meta

    @torch.no_grad()
    def set_eval_quadrature(self, Q: int) -> None:
        seed_map = {128: 2024, 256: 2025, 512: 2026}
        seed = seed_map.get(int(Q), 2024 + int(Q))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        dev = self.Q0_norm.device
        self.quad_z = self.sample_nodes(int(Q), gen)
        self.quad_w = torch.full((int(Q),), 1.0 / float(Q), dtype=torch.float32, device=dev)
        self.num_quad = int(Q)

    @torch.no_grad()
    def resample_train_quadrature(self, step_seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(step_seed))
        dev = self.Q0_norm.device
        self.quad_z = self.sample_nodes(int(self.num_quad), gen)
        self.quad_w = torch.full((int(self.num_quad),), 1.0 / float(self.num_quad), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def set_quadrature(self, num_quad: int) -> None:
        """3.0 Sobol background quadrature (kept for geom_v31=0 compatibility)."""
        if self.geom_v31:
            self.set_eval_quadrature(num_quad)
            return
        dev = self.Q0_norm.device
        sobol = torch.quasirandom.SobolEngine(dimension=self.d + 1, scramble=True, seed=98765)
        u = sobol.draw(int(num_quad), dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)
        g = torch.erfinv(2.0 * u[:, : self.d] - 1.0) * math.sqrt(2.0)
        dirs = F.normalize(g, p=2, dim=-1)
        rads = 0.35 + (2.20 - 0.35) * u[:, self.d :].pow(0.75)
        z_pts = self._exp_o((dirs * rads).to(dev))
        w_pts = torch.full((int(num_quad),), 1.0 / float(num_quad), dtype=torch.float32, device=dev)
        self.num_quad = int(num_quad)
        self.quad_z = z_pts
        self.quad_w = w_pts

    @torch.no_grad()
    def _calibrate_v31_offsets(self, rho_max_override: Optional[float] = None) -> Dict[str, float]:
        dev = self.Q0_norm.device
        rho_hi_val = self.rho_max_v31 if rho_max_override is None else float(rho_max_override)
        z_q = self.quad_z
        qw = self.quad_w

        # Raw c logits for ports (1/16 subsample) & head anchors
        _, dirR_sub, dirW_sub, rR_sub, rW_sub, cR_sub, cW_sub, _, _ = self._raw_port_components(f=None, port_stride=16)
        pR_sub = self._exp_o(dirR_sub * rR_sub.unsqueeze(-1))
        pW_sub = self._exp_o(dirW_sub * rW_sub.unsqueeze(-1))
        d2_R = self._dist_sq(pR_sub.unsqueeze(2), z_q.view(1, 1, -1, self.d))
        d2_W = self._dist_sq(pW_sub.unsqueeze(2), z_q.view(1, 1, -1, self.d))
        d2_port = torch.cat([d2_R, d2_W], dim=0)
        c_port_cat = torch.cat([cR_sub, cW_sub], dim=0)

        lo, hi = -10.0, 10.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            rho = self.rho_min_v31 + (rho_hi_val - self.rho_min_v31) * torch.sigmoid(c_port_cat + mid)
            L_vals = wendland_c2_from_dist_sq(d2_port, rho.unsqueeze(-1))
            pr_med = float(_compute_pr(L_vals, qw.view(1, 1, -1)).median().item())
            if pr_med < 0.15:
                lo = mid
            else:
                hi = mid
        c0_p_val = 0.5 * (lo + hi)
        if rho_max_override is None:
            self.c0_port.fill_(c0_p_val)

        # Head anchors
        dir_h_list, r_h_list, c_h_list = self._raw_head_components()
        p_heads, c_heads = [], []
        for dirh, rh, ch in zip(dir_h_list, r_h_list, c_h_list):
            p_heads.append(self._exp_o(dirh * rh.unsqueeze(-1))[1:])
            c_heads.append(ch[1:])
        p_h_cat = torch.stack(p_heads, dim=0)
        c_h_cat = torch.stack(c_heads, dim=0)
        d2_h = self._dist_sq(p_h_cat.unsqueeze(3), z_q.view(1, 1, 1, -1, self.d))

        lo, hi = -10.0, 10.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            rho_h = self.rho_min_v31 + (rho_hi_val - self.rho_min_v31) * torch.sigmoid(c_h_cat + mid)
            Lh = wendland_c2_from_dist_sq(d2_h, rho_h.unsqueeze(-1))
            pr_h = float(_compute_pr(Lh, qw.view(1, 1, 1, -1)).median().item())
            if pr_h < 0.15:
                lo = mid
            else:
                hi = mid
        c0_h_val = 0.5 * (lo + hi)
        if rho_max_override is None:
            self.c0_head.fill_(c0_h_val)

        # Evaluate resulting medians at chosen c0_p_val
        rho_f = self.rho_min_v31 + (rho_hi_val - self.rho_min_v31) * torch.sigmoid(c_port_cat + c0_p_val)
        pr_port_med = float(_compute_pr(wendland_c2_from_dist_sq(d2_port, rho_f.unsqueeze(-1)), qw.view(1, 1, -1)).median().item())

        sigma0_val = 0.0
        pr_field_med = 0.0
        if self.field_v31:
            z_ctrls = []
            for tid in range(self.num_tasks):
                u_c = self.field_ctrl_u[tid]
                dir_c = u_c / torch.sqrt((u_c * u_c).sum(dim=-1, keepdim=True) + 1e-6)
                r_c = 0.2 + 3.3 * torch.sigmoid(self.field_ctrl_b[tid])
                z_ctrls.append(self._exp_o(dir_c * r_c.unsqueeze(-1)))
            z_c_all = torch.cat(z_ctrls, dim=0)  # [T*P, d]
            d2_c = self._dist_sq(z_c_all.unsqueeze(1), z_q.unsqueeze(0))  # [T*P, Q]
            raw_sig = self.field_raw_sigma.mean(dim=1).reshape(-1, 1)  # init=0
            lo, hi = -10.0, 10.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                sig = 0.1 + 1.4 * torch.sigmoid(raw_sig + mid)
                K = torch.exp(-d2_c / (2.0 * sig * sig))
                pr_k = float(_compute_pr(K, qw.view(1, -1)).median().item())
                if pr_k < 0.25:
                    lo = mid
                else:
                    hi = mid
            sigma0_val = 0.5 * (lo + hi)
            if rho_max_override is None:
                self.sigma0.fill_(sigma0_val)
            sig_f = 0.1 + 1.4 * torch.sigmoid(raw_sig + sigma0_val)
            pr_field_med = float(_compute_pr(torch.exp(-d2_c / (2.0 * sig_f * sig_f)), qw.view(1, -1)).median().item())

        return {
            "c0_port": c0_p_val,
            "c0_head": c0_h_val,
            "sigma0": sigma0_val,
            "pr_port_med": pr_port_med,
            "pr_field_med": pr_field_med,
        }

    @torch.no_grad()
    def _calibrate_init(self, init_dh_target: float, target_init_eta: float) -> None:
        was_train = self.training
        self.eval()
        dev = self.Q0_norm.device

        if self.geom_v31:
            self._calibrate_v31_offsets(rho_max_override=None)
            f_0, pR_0, pW_0 = self.encode_ports()
        else:
            f_0, pR_0, pW_0 = self.encode_ports()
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

            eta_all = self.encode_head_anchors()
            raw_rh = torch.empty(4, dtype=torch.float32, device=dev)
            for k in range(4):
                dh = torch.sqrt(self._dist_sq(eta_all[k, 1:].reshape(-1, self.d).unsqueeze(1), z_q.unsqueeze(0)).clamp_min(0.0))
                qh = max(self.rho_min + 0.05, min(self.rho_max - 0.5, 1.35 * float(torch.quantile(dh.reshape(-1), 0.50).item())))
                phu = (qh - self.rho_min) / (self.rho_max - self.rho_min)
                raw_rh[k] = math.log(phu / (1.0 - phu))
            self.raw_rho_head.copy_(raw_rh)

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

        h1, dh0, _ = self._evolve_step_from_msgs(f_0, h0, m_loc, m_res, m_ov, m_qk)
        dh_n = float(torch.linalg.norm(dh0, dim=-1).mean().item())
        if dh_n > 1e-8:
            self.evo_out.weight.mul_(float(init_dh_target) / dh_n)

        dW1_0, dW2_0, _ = self.forward_from_calling_field_with_ctx(a_0, f_0, pR_0, pW_0, geo)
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
        if self.geom_v31:
            _, dirR, dirW, rR, rW, cR, cW, gR_l, gW_l = self._raw_port_components(f=f, port_stride=1)
            pR = self._exp_o(dirR * rR.unsqueeze(-1))
            pW = self._exp_o(dirW * rW.unsqueeze(-1))
            assert (self._radius(pR).detach() > self.r0_cone).all(), "Actual pR geodesic radius <= r0_cone"
            assert (self._radius(pW).detach() > self.r0_cone).all(), "Actual pW geodesic radius <= r0_cone"
            self._port_aux = {
                "rhoR": self.rho_min_v31 + (self.rho_max_v31 - self.rho_min_v31) * torch.sigmoid(cR + self.c0_port),
                "rhoW": self.rho_min_v31 + (self.rho_max_v31 - self.rho_min_v31) * torch.sigmoid(cW + self.c0_port),
                "gR": torch.sigmoid(gR_l),
                "gW": torch.sigmoid(gW_l),
            }
            return f, pR, pW

        r_e = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
        w_e = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
        vR = self._bound_tangent(self.anchor_head(torch.cat([f, r_e], dim=-1)).view(self.N, self.M_ch, self.d))
        vW = self._bound_tangent(self.anchor_head(torch.cat([f, w_e], dim=-1)).view(self.N, self.M_ch, self.d))
        return f, self._exp_o(vR), self._exp_o(vW)

    def encode_head_anchors(self) -> torch.Tensor:
        if self.geom_v31:
            dir_h_list, r_h_list, c_h_list = self._raw_head_components()
            out, rho_list = [], []
            for dir_h, r_h, c_h in zip(dir_h_list, r_h_list, c_h_list):
                p_h = self._exp_o(dir_h * r_h.unsqueeze(-1))
                assert (self._radius(p_h).detach() > self.r0_cone).all(), "Actual head geodesic radius <= r0_cone"
                out.append(p_h)
                rho_list.append(
                    self.rho_min_v31 + (self.rho_max_v31 - self.rho_min_v31) * torch.sigmoid(c_h + self.c0_head)
                )
            self._head_rho = torch.stack(rho_list, dim=0)  # [4, L, H]
            return torch.stack(out, dim=0)

        descs = [self.head_ov_in_desc, self.head_ov_out_desc, self.head_qk_in_desc, self.head_qk_out_desc]
        out = []
        for role_id, desc in enumerate(descs):
            re = self.head_role_emb.weight[role_id].view(1, 1, -1).expand(self.L, self.H, -1)
            raw = self.head_io_net(torch.cat([desc, re], dim=-1))
            v = self._bound_tangent(raw)
            out.append(self._exp_o(v))
        return torch.stack(out, dim=0)

    def _scales(self):
        tau_cone = F.softplus(self.raw_tau_cone).clamp(0.06, 1.0)
        if self.geom_v31:
            return None, None, tau_cone, None, None
        rho = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho)
        rho_head = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho_head)
        lam_port = F.softplus(self.raw_cone_lambda) if self.use_cone else torch.zeros_like(self.raw_cone_lambda)
        lam_head = F.softplus(self.raw_head_lambda) if self.use_cone else torch.zeros_like(self.raw_head_lambda)
        return rho, rho_head, tau_cone, lam_port, lam_head

    def evaluate_calling_field(self, z_pts: torch.Tensor, c: torch.Tensor, s_amp: torch.Tensor) -> torch.Tensor:
        z_tan = self._log_o(z_pts)
        h_z = self.field_z_proj(z_tan)
        c_zero = torch.zeros_like(c)
        g_c = self.field_out(torch.tanh(h_z * torch.tanh(self.field_c_scale(c)).unsqueeze(0) + self.field_c_shift(c).unsqueeze(0)))
        g_0 = self.field_out(torch.tanh(h_z * torch.tanh(self.field_c_scale(c_zero)).unsqueeze(0) + self.field_c_shift(c_zero).unsqueeze(0)))
        return s_amp * (g_c - g_0)

    def compute_task_field(self, task_id: int) -> torch.Tensor:
        if self.field_v31:
            u_c = self.field_ctrl_u[task_id]
            dir_c = u_c / torch.sqrt((u_c * u_c).sum(dim=-1, keepdim=True) + 1e-6)
            r_c = 0.2 + 3.3 * torch.sigmoid(self.field_ctrl_b[task_id])
            z_ctrl = self._exp_o(dir_c * r_c.unsqueeze(-1))
            d2 = self._dist_sq(self.quad_z.unsqueeze(1), z_ctrl.unsqueeze(0))  # [Q, P]
            sigma = 0.1 + 1.4 * torch.sigmoid(self.field_raw_sigma[task_id] + self.sigma0)  # [M_ch, P]
            K = torch.exp(-d2.unsqueeze(1) / (2.0 * (sigma * sigma).unsqueeze(0)))  # [Q, M_ch, P]
            s_t = F.softplus(self.task_raw_s_ch[task_id])  # [M_ch]
            return s_t.unsqueeze(0) * (K * self.field_beta[task_id].unsqueeze(0)).sum(dim=-1)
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

    def _cone_soft(self, src: torch.Tensor, z_exp: torch.Tensor, tau_cone: torch.Tensor) -> torch.Tensor:
        margin = self._cone_margin(src, z_exp)  # [M, M_ch, Q]
        if self.cone_tau_mode == "rel":
            r_p = self._radius(src.squeeze(2)).clamp_min(self.r0_cone + 1e-4)  # [M, M_ch]
            if self.geometry == "lorentz":
                sin_psi = (math.sinh(self.r0_cone) / torch.sinh(r_p)).clamp(max=0.999999)
            else:
                sin_psi = (self.r0_cone / r_p).clamp(max=0.999999)
            cos_psi = torch.sqrt((1.0 - sin_psi * sin_psi).clamp_min(1e-12))
            tau_eff = (tau_cone * (1.0 - cos_psi)).clamp_min(1e-5).unsqueeze(-1)
            return torch.sigmoid(margin / tau_eff)
        return torch.sigmoid(margin / tau_cone)

    def _eval_layer_port_supports_v31(
        self,
        pr_l: torch.Tensor,
        pw_l: torch.Tensor,
        z_exp: torch.Tensor,
        qw_exp: torch.Tensor,
        rhoR_l: torch.Tensor,
        rhoW_l: torch.Tensor,
        gR_l: torch.Tensor,
        gW_l: torch.Tensor,
        tau_cone: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        LR = wendland_c2_from_dist_sq(self._dist_sq(pr_l, z_exp), rhoR_l)
        LW = wendland_c2_from_dist_sq(self._dist_sq(pw_l, z_exp), rhoW_l)
        mLR = (LR * qw_exp).sum(dim=-1, keepdim=True).clamp_min(self.mu_min)
        mLW = (LW * qw_exp).sum(dim=-1, keepdim=True).clamp_min(self.mu_min)
        LhatR = LR / mLR
        LhatW = LW / mLW

        mode = self.support_mode
        if not self.use_cone and mode == "mix":
            mode = "g0"
        if mode == "g0":
            return LhatR, LhatW
        if mode == "drop_H":
            return (1.0 - gR_l) * LhatR, (1.0 - gW_l) * LhatW

        HR = self._cone_soft(pr_l, z_exp, tau_cone)
        HW = self._cone_soft(pw_l, z_exp, tau_cone)
        mHR = (HR * qw_exp).sum(dim=-1, keepdim=True).clamp_min(self.mu_min)
        mHW = (HW * qw_exp).sum(dim=-1, keepdim=True).clamp_min(self.mu_min)
        HhatR = HR / mHR
        HhatW = HW / mHW

        if mode == "g1":
            return HhatR, HhatW
        if mode == "drop_L":
            return gR_l * HhatR, gW_l * HhatW
        return (1.0 - gR_l) * LhatR + gR_l * HhatR, (1.0 - gW_l) * LhatW + gW_l * HhatW

    def build_support_context(self, pR: torch.Tensor, pW: torch.Tensor) -> Dict[str, torch.Tensor]:
        rho, rho_head, tau_cone, lam_port, lam_head = self._scales()
        z_q = self.quad_z
        Q = z_q.shape[0]
        pR_b = pR.view(self.L, self.M, self.M_ch, self.d)
        pW_b = pW.view(self.L, self.M, self.M_ch, self.d)
        z_exp = z_q.view(1, 1, Q, self.d)
        ckpt_ports = bool(self.use_checkpoint and self.training and (pR.requires_grad or pW.requires_grad))

        if self.geom_v31:
            assert self._port_aux is not None, "Call encode_ports() before build_support_context() in geom_v31=1"
            qw_exp = self.quad_w.view(1, 1, Q)
            rhoR_b = self._port_aux["rhoR"].view(self.L, self.M, self.M_ch, 1)
            rhoW_b = self._port_aux["rhoW"].view(self.L, self.M, self.M_ch, 1)
            gR_b = self._port_aux["gR"].view(self.L, self.M, self.M_ch, 1)
            gW_b = self._port_aux["gW"].view(self.L, self.M, self.M_ch, 1)

            phiR_list, phiW_list = [], []
            for l_idx in range(self.L):
                pr_l = pR_b[l_idx].unsqueeze(2)
                pw_l = pW_b[l_idx].unsqueeze(2)
                args_l = (pr_l, pw_l, z_exp, qw_exp, rhoR_b[l_idx], rhoW_b[l_idx], gR_b[l_idx], gW_b[l_idx], tau_cone)
                if ckpt_ports:
                    phi_r_l, phi_w_l = checkpoint(self._eval_layer_port_supports_v31, *args_l, use_reentrant=False)
                else:
                    phi_r_l, phi_w_l = self._eval_layer_port_supports_v31(*args_l)
                phiR_list.append(phi_r_l)
                phiW_list.append(phi_w_l)
            phi_R = torch.stack(phiR_list, dim=0)
            phi_W = torch.stack(phiW_list, dim=0)

            eta_all = self.encode_head_anchors()  # [4, L, H, d]
            assert self._head_rho is not None
            chi_list = []
            z_h_exp = z_q.view(1, 1, Q, self.d)
            for k in range(4):
                src_h = eta_all[k].unsqueeze(2)  # [L, H, 1, d]
                kh = wendland_c2_from_dist_sq(self._dist_sq(src_h, z_h_exp), self._head_rho[k].unsqueeze(-1))
                mk = (kh * self.quad_w.view(1, 1, Q)).sum(dim=-1, keepdim=True).clamp_min(self.mu_min)
                chi_list.append(kh / mk)
        else:
            rhoR = rho[0].view(1, self.M_ch, 1)
            rhoW = rho[1].view(1, self.M_ch, 1)
            lamR = lam_port[0].view(1, self.M_ch, 1)
            lamW = lam_port[1].view(1, self.M_ch, 1)
            phiR_list, phiW_list = [], []
            for l_idx in range(self.L):
                pr_l = pR_b[l_idx].unsqueeze(2)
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
            phi_R = torch.stack(phiR_list, dim=0)
            phi_W = torch.stack(phiW_list, dim=0)

            eta_all = self.encode_head_anchors()
            chi_list = []
            z_h_exp = z_q.view(1, 1, Q, self.d)
            for k in range(4):
                src_h = eta_all[k].unsqueeze(2)
                kh = wendland_c2_from_dist_sq(self._dist_sq(src_h, z_h_exp), rho_head[k])
                if self.use_cone:
                    sh = torch.sigmoid(self._cone_margin(src_h, z_h_exp) / tau_cone)
                    chi_list.append(kh + lam_head[k] * sh)
                else:
                    chi_list.append(kh)

        d2_qq = self._dist_sq(z_q.unsqueeze(1), z_q.unsqueeze(0))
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

        s_R = torch.tanh(self._hyperplane_signed_dist(self.quad_z.view(1, 1, -1, self.d), xi_rw.unsqueeze(2)) / tau_s[0].view(1, self.M_ch, 1))
        s_W = torch.tanh(self._hyperplane_signed_dist(self.quad_z.view(1, 1, -1, self.d), xi_ww.unsqueeze(2)) / tau_s[1].view(1, self.M_ch, 1))

        wa = (self.quad_w.unsqueeze(1) * a_field).t().view(1, 1, self.M_ch, self.num_quad)
        c_W = (geo["phi_W"] * s_W.view(self.L, self.M, self.M_ch, -1) * wa).sum(dim=-1)
        c_R_sup = (geo["phi_R"] * s_R.view(self.L, self.M, self.M_ch, -1) * self.quad_w.view(1, 1, 1, -1)).sum(dim=-1)

        rel_R = (self.rel_R_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
        rel_W = (self.rel_W_net(fh) / math.sqrt(self.rel_dim)).view(self.L, self.M, self.rel_dim)
        inv_sqrt_M = 1.0 / math.sqrt(float(self.M))

        v_w_in = (c_W.unsqueeze(-1) * v_src).reshape(self.L, self.M, self.D_f)
        S_w = torch.bmm(rel_W.transpose(1, 2), v_w_in) * inv_sqrt_M
        A_loc = F.softmax(self.A_local_logits, dim=-1)
        S_bar = torch.einsum("mlk,kdmc->ldmc", A_loc, S_w.view(self.L, self.rel_dim, self.M_ch, self.ch_dim)).reshape(self.L, self.rel_dim, self.D_f)
        M_raw = torch.bmm(rel_R, S_bar).view(self.L, self.M, self.M_ch, self.ch_dim)
        return (c_R_sup.unsqueeze(-1) * M_raw).reshape(self.N, self.D_f)

    def _compute_res_msg(
        self, v_src: torch.Tensor, phi_R: torch.Tensor, phi_W: torch.Tensor, a_field: torch.Tensor
    ) -> torch.Tensor:
        if not self.use_res_native:
            return torch.zeros(self.N, self.D_f, device=v_src.device, dtype=v_src.dtype)
        wa_t = (self.quad_w.unsqueeze(1) * a_field).t().unsqueeze(-1)
        m_res = torch.zeros((self.L, self.M, self.M_ch, self.ch_dim), device=v_src.device, dtype=v_src.dtype)
        phi_W_t = phi_W.permute(0, 2, 3, 1).contiguous()
        phi_R_t = phi_R.permute(0, 2, 1, 3).contiguous()
        v_ch = v_src.permute(0, 2, 1, 3).contiguous()

        for l_dst in range(1, self.L):
            acc_l = torch.zeros((self.M_ch, self.M, self.ch_dim), device=v_src.device, dtype=v_src.dtype)
            for k_src in range(l_dst):
                V_lk = self.V_res[l_dst, k_src]
                U_lk = self.U_res[l_dst, k_src]
                Vv = (v_ch[k_src].unsqueeze(2) * V_lk.view(1, self.M, self.rank_res, 1)).reshape(self.M_ch, self.M, self.rank_res * self.ch_dim)
                S_W = torch.bmm(phi_W_t[k_src], Vv) * wa_t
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
        Q = self.num_quad
        r = U_m.shape[-1]
        d_c = v_src.shape[-1]
        n_src = m_blk * self.M
        n_dst = (self.L - m_blk) * self.M
        wa_t = (self.quad_w.unsqueeze(1) * a_field).t()
        qw = self.quad_w

        phi_W_flat = phi_W_src.reshape(n_src, self.M_ch, Q).permute(1, 2, 0)
        phi_R_flat = phi_R_dst.reshape(n_dst, self.M_ch, Q).permute(1, 0, 2)
        v_flat = v_src[:m_blk].reshape(n_src, self.M_ch, d_c).permute(1, 0, 2)

        acc_dst = torch.zeros((self.M_ch, n_dst, d_c), device=v_src.device, dtype=v_src.dtype)
        for h in range(self.H):
            V_mh = V_m[h, :n_src]
            U_mh = U_m[h, m_blk * self.M :]
            Vv = (v_flat.unsqueeze(2) * V_mh.view(1, n_src, r, 1)).reshape(self.M_ch, n_src, r * d_c)
            E_in = torch.bmm(phi_W_flat, Vv)
            wt_in = (wa_t * chi_in_m[h].unsqueeze(0)).unsqueeze(-1)
            E_in_w = E_in * wt_in

            K_h = (qw * chi_out_m[h]).view(Q, 1) * kappa_m[h]
            E_out = torch.bmm(K_h.unsqueeze(0).expand(self.M_ch, -1, -1), E_in_w)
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
            v_ov = self.ov_v_proj(v_src)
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

    @torch.no_grad()
    def collect_v31_geom_stats(self, active_tasks: Optional[Sequence[str]] = None) -> Dict[str, object]:
        """Lightweight runtime & post-eval geometry diagnostics (r, rho, g, PR, C_hier, R_inside, V_t)."""
        was_train = self.training
        self.eval()
        try:
            _, pR, pW = self.encode_ports()
            rR = self._radius(pR)
            rW = self._radius(pW)
            Q = self.quad_z.shape[0]
            z_exp = self.quad_z.view(1, 1, Q, self.d)
            qw = self.quad_w.view(1, 1, Q)
            tau_cone = F.softplus(self.raw_tau_cone).clamp(0.06, 1.0)

            def _qs(t: torch.Tensor) -> dict:
                fl = t.detach().float().reshape(-1)
                qv = torch.quantile(fl, torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=fl.device)).tolist()
                return {
                    "p05": qv[0], "p25": qv[1], "p50": qv[2], "p75": qv[3], "p95": qv[4],
                    "min": float(fl.min().item()), "max": float(fl.max().item()),
                    "mean": float(fl.mean().item()), "std": float(fl.std().item()),
                }

            if self.geom_v31:
                rhoR_b = self._port_aux["rhoR"].view(self.L, self.M, self.M_ch, 1)
                gR_b = self._port_aux["gR"].view(self.L, self.M, self.M_ch, 1)
            else:
                rho, _, _, _, _ = self._scales()
                rhoR_b = rho[0].view(1, 1, self.M_ch, 1).expand(self.L, self.M, -1, -1)
                gR_b = torch.full((self.L, self.M, self.M_ch, 1), 0.5, device=pR.device)

            pR_b = pR.view(self.L, self.M, self.M_ch, self.d)
            pr_loc_l, ccov_l, chier_l, rins_l, mL_l, mH_l, hit_l = [], [], [], [], [], [], []
            for l_idx in range(self.L):
                pr_l = pR_b[l_idx].unsqueeze(2)
                L_l = wendland_c2_from_dist_sq(self._dist_sq(pr_l, z_exp), rhoR_b[l_idx])
                mL_raw = (L_l * qw).sum(dim=-1)  # [M, M_ch]
                pr_loc_l.append(_compute_pr(L_l, qw))

                margin_l = self._cone_margin(pr_l, z_exp)
                inside_l = margin_l > 0.0
                ccov_l.append(inside_l.float().mean(dim=-1))
                hit_l.append(inside_l.any(dim=-1))

                H_l = self._cone_soft(pr_l, z_exp, tau_cone)
                mH_raw = (H_l * qw).sum(dim=-1)
                mH_cal = mH_raw / mH_raw.clamp_min(self.mu_min)
                chier_l.append(gR_b[l_idx].squeeze(-1) * mH_cal)

                in_mass = (H_l * inside_l.float() * qw).sum(dim=-1)
                rins_l.append(in_mass / (mH_raw + 1e-12))
                mL_l.append(mL_raw)
                mH_l.append(mH_raw)

            pr_loc = torch.stack(pr_loc_l, dim=0)
            ccov = torch.stack(ccov_l, dim=0)
            chier = torch.stack(chier_l, dim=0)
            rins = torch.stack(rins_l, dim=0)
            hits = torch.stack(hit_l, dim=0)
            mL_all = torch.stack(mL_l, dim=0)
            mH_all = torch.stack(mH_l, dim=0)

            hits_flat = hits.reshape(-1)
            rins_flat = rins.reshape(-1)
            rins_hit_med = float(rins_flat[hits_flat].median().item()) if hits_flat.any() else 0.0

            # Calling field norm and spatial energy fraction V_t
            qw_1d = self.quad_w.view(Q, 1)
            cf_stats = {}
            task_names = list(active_tasks) if active_tasks is not None else [f"T{i}" for i in range(self.num_tasks)]
            for tid, tname in enumerate(task_names):
                a_t = self.compute_task_field(tid)
                a_bar = (qw_1d * a_t).sum(dim=0, keepdim=True)
                a_til = a_t - a_bar
                e_tot = float((qw_1d * (a_t * a_t)).sum().item())
                e_til = float((qw_1d * (a_til * a_til)).sum().item())
                cf_stats[tname] = {
                    "a_norm": math.sqrt(max(e_tot, 0.0)),
                    "spatial_norm": math.sqrt(max(e_til, 0.0)),
                    "V_t": e_til / (e_tot + 1e-12),
                }

            out = {
                "rad_R": _qs(rR),
                "rad_W": _qs(rW),
                "rho_R": _qs(rhoR_b),
                "g_R": _qs(gR_b),
                "local_PR": _qs(pr_loc),
                "exact_cone_cov": _qs(ccov),
                "frac_ports_hit_ge1": float(hits.float().mean().item()),
                "C_hier_R": _qs(chier),
                "R_inside": {
                    "p50": float(rins_flat.median().item()),
                    "p90": float(torch.quantile(rins_flat, 0.90).item()),
                    "hit_ge1_p50": rins_hit_med,
                    "frac_gt_05": float((rins_flat > 0.5).float().mean().item()),
                },
                "frac_no_effective_support": float(((mL_all < self.mu_min) & (mH_all < self.mu_min)).float().mean().item()),
                "calling_field": cf_stats,
            }
            return out
        finally:
            self.train(was_train)
