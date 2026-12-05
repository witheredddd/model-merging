import math
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from clip_native_ops import CLIPNativeAttnOps
from lorentz_ops import (
    euc_dist_sq,
    euc_exp_from_o_tangent,
    euc_exp_o,
    euc_gromov_prod,
    euc_hyperplane_signed_dist,
    euc_log_o,
    euc_shadow_cone_entail,
    euc_smooth_dist,
    euc_smooth_radius,
    lorentz_dist_sq,
    lorentz_exp_from_o_tangent,
    lorentz_exp_o,
    lorentz_gromov_prod,
    lorentz_hyperplane_signed_dist,
    lorentz_log_o,
    lorentz_radius,
    lorentz_shadow_cone_entail,
    lorentz_smooth_dist,
    lorentz_smooth_radius,
    smooth_bound,
    wendland_c2_from_dist_sq,
)


class MHRON2Net(nn.Module):
    """
    MHRON 2.0: Hyperbolic Hierarchical Regional Operator Network on frozen CLIP ViT-B/16 B5-B12 MLPs.

    Combines:
      1. HLOF v2.1 NoContrast local neuron operator field + alpha = s * pi task amplitude/proportion split.
      2. Pure 32-region shared hyperbolic space L_1^32 (no task graph nodes, bounded radius [0.20, 3.50],
         Wendland + smooth Gaussian tail for zero-deadzone positioning gradients, dual aggregation/scatter norm).
      3. Per-head Hyperbolic Regional Attention (geodesic dist^2 + Gromov prefix + Shadow Cone soft inclusion +
         Native QK-induced parameter compatibility with LN mean local Jacobian & 1/sqrt(d_h) scaling).
      4. Closed 128 -> 768 -> 64 -> 768 -> 128 -> 256 bias-free OV content message & causal (l' <= l)
         bidirectional-feedback Residual routing on strictly dynamic region states s_{r,l}(h + M_hlof).
      5. Support Hierarchy slow-EMA alignment L_hier, C_eff(r) bounds L_cov, stability L_stab, and D(h)-D(0) decoder.
    """

    def __init__(
        self,
        clip_visual: nn.Module,
        calib_images: Optional[torch.Tensor] = None,
        num_tasks: int = 4,
        num_points: int = 4,
        num_regions: int = 32,
        geom_dim: int = 32,
        func_dim: int = 256,
        num_channels: int = 4,
        rel_dim: int = 64,
        reg_dim: int = 128,
        dec_hidden: int = 1024,
        num_evo_steps: int = 3,
        geometry: str = "lorentz",
        use_native_stream: bool = True,
        use_spatial_contrast: bool = False,
        use_cone: bool = True,
        use_gromov: bool = True,
        use_qk: bool = True,
        use_ov: bool = True,
        use_res_routing: bool = True,
        use_hier_loss: bool = True,
        nat_init_scale: float = 10.0,
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
        init_radius_target: float = 0.95,
        init_task_radius: float = 1.0,
        init_rho_mult: float = 1.55,
        reg_r_min: float = 0.20,
        reg_r_max: float = 3.50,
        reg_tail_eps: float = 1e-4,
        target_init_dh: float = 0.04,
        step_eta_max: float = 2.5,
        target_init_eta: float = 2e-3,
        init_tau_s: float = 0.25,
        rho_bounds: Tuple[float, float] = (0.3, 6.0),
        tau_bounds: Tuple[float, float] = (0.05, 4.0),
        perturb_std: float = 0.06,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        assert func_dim % num_channels == 0
        self.geometry = geometry
        self.use_native_stream = bool(use_native_stream)
        self.use_spatial_contrast = bool(use_spatial_contrast)
        self.use_cone = bool(use_cone)
        self.use_gromov = bool(use_gromov)
        self.use_qk = bool(use_qk)
        self.use_ov = bool(use_ov)
        self.use_res_routing = bool(use_res_routing)
        self.use_hier_loss = bool(use_hier_loss)

        self.num_tasks = num_tasks
        self.num_points = num_points
        self.R = num_regions
        self.d = geom_dim
        self.D_f = func_dim
        self.M_ch = num_channels
        self.ch_dim = func_dim // num_channels
        self.rel_dim = rel_dim
        self.reg_dim = reg_dim
        self.dec_hidden = dec_hidden
        self.S = num_evo_steps
        self.block_indices = block_indices
        self.L = len(block_indices)
        self.M = 3072
        self.N = self.L * self.M
        self.D_clip = 768
        self.rho_min, self.rho_max = rho_bounds
        self.tau_min, self.tau_max = tau_bounds
        self.reg_r_min = float(reg_r_min)
        self.reg_r_max = float(reg_r_max)
        self.reg_tail_eps = float(reg_tail_eps)
        self.perturb_std = float(perturb_std)
        self.use_checkpoint = bool(use_checkpoint)
        self.step_eta_max = float(step_eta_max)

        # 0. Frozen CLIP Native Attention Operators (mean local LN1 Jacobian + QK/OV)
        self.clip_ops = CLIPNativeAttnOps(clip_visual, calib_images=calib_images, block_indices=block_indices)
        self.H = self.clip_ops.H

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

        w1_blk = torch.stack(w1_list, dim=0)
        w2_blk = torch.stack(w2_list, dim=0)
        wR_rms = float(torch.linalg.norm(w1_blk, dim=-1).mean().clamp_min(1e-6).item())
        wW_rms = float(torch.linalg.norm(w2_blk, dim=-1).mean().clamp_min(1e-6).item())
        self.register_buffer("wR_cal", w1_blk / wR_rms)  # [L, M, 768]
        self.register_buffer("wW_cal", w2_blk / wW_rms)  # [L, M, 768]

        # 2. Neuron static trunk, Read/Write anchors, and dynamic hyperplanes (HLOF v2.1)
        self.layer_emb = nn.Embedding(self.L, 32)
        self.enc_trunk = nn.Sequential(
            nn.Linear(1537 + 32, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, func_dim),
            nn.LayerNorm(func_dim),
        )
        self.role_emb = nn.Embedding(2, 32)
        self.anchor_head = nn.Linear(func_dim + 32, num_channels * geom_dim)

        # 3. HLOF Local Operator Fields
        self.xi_net = nn.Sequential(
            nn.Linear(2 * func_dim + 32, 128),
            nn.SiLU(),
            nn.Linear(128, num_channels * geom_dim),
        )

        init_tau_p = max(1e-3, min(1.0 - 1e-3, (init_tau_s - self.tau_min) / (self.tau_max - self.tau_min)))
        self.raw_tau_s = nn.Parameter(torch.full((2, num_channels), math.log(init_tau_p / (1.0 - init_tau_p))))

        self.task_v = nn.ParameterList([nn.Parameter(torch.zeros((num_points, geom_dim))) for _ in range(num_tasks)])
        raw_s0 = math.log(math.expm1(1.0))
        self.task_raw_s = nn.ParameterList([nn.Parameter(torch.tensor(raw_s0)) for _ in range(num_tasks)])
        self.task_raw_pi = nn.ParameterList([nn.Parameter(torch.zeros(num_points)) for _ in range(num_tasks)])
        self.raw_rho = nn.Parameter(torch.zeros((2, num_channels)))

        # 4. Shared 32-Region Hyperbolic Dictionary (No task nodes!)
        self.region_dir = nn.Parameter(torch.zeros((num_regions, geom_dim)))
        self.region_raw_rad = nn.Parameter(torch.zeros((num_regions,)))
        self.reg_ch_logits = nn.Parameter(torch.zeros(2, num_channels))
        self.raw_rho_reg = nn.Parameter(torch.zeros(2, num_channels))

        # Unified region Read/Write base calibration (rank-16 over static e_{r,l})
        self.cal_R_down = nn.Linear(func_dim, 16)
        self.cal_R_up = nn.Linear(16, self.D_clip, bias=False)
        self.cal_W_down = nn.Linear(func_dim, 16)
        self.cal_W_up = nn.Linear(16, self.D_clip, bias=False)

        # 5. Hyperbolic Regional Attention + Per-Head QK Compatibility + Closed OV Message + Causal Residual
        self.raw_tau_d = nn.Parameter(torch.full((self.H,), math.log(1.0)))  # softplus -> ~1.31
        self.beta_g = nn.Parameter(torch.full((self.H,), 0.25))
        self.beta_c = nn.Parameter(torch.full((self.H,), 1.0))
        self.lambda_q = nn.Parameter(torch.full((self.L, self.H), 0.5))
        self.g_ov_head = nn.Parameter(torch.full((self.L, self.H), 1.0 / float(self.H)))

        # Strictly bias=False dynamic regional pooling and OV/Residual adapters
        self.reg_pool = nn.Linear(func_dim, reg_dim, bias=False)
        self.ov_in_base = nn.Linear(reg_dim, self.D_clip, bias=False)
        self.ov_in_down = nn.Linear(reg_dim, 32, bias=False)
        self.ov_in_id_gate = nn.Linear(func_dim, 32)
        self.ov_in_up = nn.Linear(32, self.D_clip, bias=False)

        self.ov_out_base = nn.Linear(self.D_clip, reg_dim, bias=False)
        self.ov_out_down = nn.Linear(self.D_clip, 32, bias=False)
        self.ov_out_id_gate = nn.Linear(func_dim, 32)
        self.ov_out_up = nn.Linear(32, reg_dim, bias=False)
        self.ov_to_f = nn.Linear(reg_dim, func_dim, bias=False)

        # Causal Residual routing parameters (strictly l' <= l)
        self.raw_tau_res = nn.Parameter(torch.tensor(math.log(1.0)))
        self.beta_res_g = nn.Parameter(torch.tensor(0.25))
        self.beta_res_c = nn.Parameter(torch.tensor(1.0))
        self.beta_res_rev = nn.Parameter(torch.tensor(0.5))  # soft bias via softplus
        self.res_layer_delta_bias = nn.Parameter(torch.linspace(0.5, -0.5, self.L))
        self.res_trans = nn.Parameter(torch.randn(self.L, reg_dim, reg_dim) * (0.5 / math.sqrt(float(reg_dim))))
        self.res_out_base = nn.Linear(reg_dim, func_dim, bias=False)
        self.res_out_id_gate = nn.Linear(func_dim, func_dim)

        self.log_ov_scale = nn.Parameter(torch.tensor(-3.0))
        self.log_res_scale = nn.Parameter(torch.tensor(-3.0))

        # Support Hierarchy slow EMA reference buffer [R, R] (I[dst, src] = I(src -> dst))
        self.register_buffer("ema_I", torch.zeros(num_regions, num_regions))
        self.register_buffer("ema_ready", torch.tensor(False))
        self.raw_kappa_h = nn.Parameter(torch.tensor(math.log(math.expm1(4.0))))

        # 6. HLOF v2.1 Source Message Stream + 3-Step Evolution + Differential Joint Decoder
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

        self.res_msg_in = nn.Linear(2 * func_dim, 512, bias=False)
        self.res_ctx_gate = nn.Sequential(
            nn.Linear(2 * func_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 512),
        )
        self.res_out = nn.Linear(512, func_dim, bias=False)

        self.phi_h = nn.Linear(func_dim, func_dim, bias=False)
        self.phi_gate = nn.Sequential(nn.Linear(func_dim, func_dim), nn.Sigmoid())
        self.dec_layer_emb = nn.Embedding(self.L, 32)
        self.dec_f = nn.Linear(func_dim + 32, dec_hidden)
        self.dec_h = nn.Linear(func_dim, dec_hidden, bias=False)
        self.dec_out = nn.Linear(dec_hidden, 1536, bias=False)

        self.gamma_R = nn.Parameter(torch.ones(self.L))
        self.gamma_W = nn.Parameter(torch.ones(self.L))

        # Move to clip_visual device (GPU) BEFORE heavy geometric/gain calibration
        dev = next(clip_visual.parameters()).device
        self.to(dev)

        with torch.no_grad():
            f_init = self.enc_trunk(torch.cat([self.Q0_norm, self.layer_emb(self.layer_ids)], dim=-1))
            r_e = self.role_emb.weight[0].unsqueeze(0).expand(self.N, -1)
            w_e = self.role_emb.weight[1].unsqueeze(0).expand(self.N, -1)
            vR_init = self.anchor_head(torch.cat([f_init, r_e], dim=-1)).view(self.N, num_channels, geom_dim)
            vW_init = self.anchor_head(torch.cat([f_init, w_e], dim=-1)).view(self.N, num_channels, geom_dim)
            cur_mean = 0.5 * (vR_init.norm(dim=-1).mean() + vW_init.norm(dim=-1).mean())
            scale_a = float(init_radius_target) / max(float(cur_mean.item()), 1e-6)
            self.anchor_head.weight.mul_(scale_a)
            if self.anchor_head.bias is not None:
                self.anchor_head.bias.mul_(scale_a)
            vR_init = self.anchor_head(torch.cat([f_init, r_e], dim=-1)).view(self.N, num_channels, geom_dim)
            vW_init = self.anchor_head(torch.cat([f_init, w_e], dim=-1)).view(self.N, num_channels, geom_dim)

            gen = torch.Generator(device="cpu").manual_seed(12345)
            n_pick = max(num_tasks, 1) * max(num_points, 1)
            perm_n = torch.randperm(self.N, generator=gen)[:n_pick].view(max(num_tasks, 1), max(num_points, 1))
            pick_ch = torch.randint(0, num_channels, (max(num_tasks, 1), max(num_points, 1)), generator=gen)
            for t in range(num_tasks):
                pts = torch.empty((num_points, geom_dim), dtype=torch.float32, device=dev)
                for p_i in range(num_points):
                    vec = vR_init[int(perm_n[t, p_i].item()), int(pick_ch[t, p_i].item())]
                    pts[p_i] = vec / vec.norm().clamp_min(1e-6) * float(init_task_radius)
                self.task_v[t].copy_(pts)

            if num_tasks > 0 and num_points > 0:
                _, aR_0, aW_0 = self.encode_neurons()
                z0_all = torch.cat([self._exp_o(p) for p in self.task_v], dim=0)
                z0_exp = z0_all[:, None, None, :]
                d_R0 = torch.sqrt(self._dist_sq(aR_0.unsqueeze(0), z0_exp).clamp_min(0.0))
                d_W0 = torch.sqrt(self._dist_sq(aW_0.unsqueeze(0), z0_exp).clamp_min(0.0))
                raw_init = torch.empty((2, num_channels), dtype=torch.float32, device=dev)
                for m in range(num_channels):
                    qR = max(self.rho_min + 0.05, min(self.rho_max - 0.5, float(init_rho_mult) * float(torch.quantile(d_R0[:, ::4, m].reshape(-1), 0.5).item())))
                    qW = max(self.rho_min + 0.05, min(self.rho_max - 0.5, float(init_rho_mult) * float(torch.quantile(d_W0[:, ::4, m].reshape(-1), 0.5).item())))
                    pR_u = (qR - self.rho_min) / (self.rho_max - self.rho_min)
                    pW_u = (qW - self.rho_min) / (self.rho_max - self.rho_min)
                    raw_init[0, m] = math.log(pR_u / (1.0 - pR_u))
                    raw_init[1, m] = math.log(pW_u / (1.0 - pW_u))
                self.raw_rho.copy_(raw_init)

            cand = F.normalize(0.5 * (vR_init[::16, 0, :] + vW_init[::16, 0, :]), p=2, dim=-1)
            sel_idx = [0]
            min_sims = torch.ones(cand.shape[0], dtype=torch.float32, device=dev)
            for _ in range(1, num_regions):
                last_vec = cand[sel_idx[-1]]
                min_sims = torch.minimum(min_sims, 1.0 - (cand @ last_vec))
                sel_idx.append(int(min_sims.argmax().item()))
            r0_shells = torch.linspace(0.70, 1.15, num_regions, device=dev)
            raw_r_p = ((r0_shells - self.reg_r_min) / (self.reg_r_max - self.reg_r_min)).clamp(1e-3, 1.0 - 1e-3)
            self.region_dir.copy_(cand[sel_idx])
            self.region_raw_rad.copy_(torch.log(raw_r_p / (1.0 - raw_r_p)))

            _, aR_0, aW_0 = self.encode_neurons()
            u0 = self.region_points()
            raw_reg_rho = torch.empty((2, num_channels), dtype=torch.float32, device=dev)
            for m in range(num_channels):
                dR_r = torch.sqrt(self._dist_sq(aR_0[::8, m].unsqueeze(1), u0.unsqueeze(0)).clamp_min(0.0))
                dW_r = torch.sqrt(self._dist_sq(aW_0[::8, m].unsqueeze(1), u0.unsqueeze(0)).clamp_min(0.0))
                qR_r = max(self.rho_min + 0.05, min(self.rho_max - 0.5, 1.22 * float(torch.quantile(dR_r.reshape(-1), 0.25).item())))
                qW_r = max(self.rho_min + 0.05, min(self.rho_max - 0.5, 1.22 * float(torch.quantile(dW_r.reshape(-1), 0.25).item())))
                pRr = (qR_r - self.rho_min) / (self.rho_max - self.rho_min)
                pWr = (qW_r - self.rho_min) / (self.rho_max - self.rho_min)
                raw_reg_rho[0, m] = math.log(pRr / (1.0 - pRr))
                raw_reg_rho[1, m] = math.log(pWr / (1.0 - pWr))
            self.raw_rho_reg.copy_(raw_reg_rho)

        if num_tasks > 0:
            self._calibrate_init(vR_init, init_task_radius, target_init_dh, target_init_eta)

    @torch.no_grad()
    def _calibrate_init(self, vR_init, init_task_radius, target_init_dh, target_init_eta):
        was_train = self.training
        self.eval()
        dev = vR_init.device
        gen_p = torch.Generator(device="cpu").manual_seed(54321)
        p_n = torch.randperm(self.N, generator=gen_p)[:4]
        p_c = torch.randint(0, self.M_ch, (4,), generator=gen_p)
        probe_v4 = torch.empty((4, self.d), dtype=torch.float32, device=dev)
        for pi in range(4):
            pv = vR_init[int(p_n[pi].item()), int(p_c[pi].item())]
            probe_v4[pi] = pv / pv.norm().clamp_min(1e-6) * float(init_task_radius)

        f_0, aR_0, aW_0 = self.encode_neurons()
        z_probe4 = self._exp_o(probe_v4)
        alpha_probe4 = torch.full((4,), 0.25, dtype=torch.float32, device=dev)

        # Initialize slow EMA I[dst, src] from initial region membership overlap
        _, mW_0, _, mW_t0, _ = self.compute_region_memberships(aR_0, aW_0)
        q0_flat = mW_t0.reshape(self.N, self.R)
        inter0 = torch.minimum(q0_flat.unsqueeze(1), q0_flat.unsqueeze(2)).sum(dim=0)  # [R, R]
        I0 = inter0 / q0_flat.sum(dim=0).unsqueeze(1).clamp_min(1e-8)
        I0.fill_diagonal_(0.0)
        self.ema_I.copy_(I0)
        self.ema_ready.fill_(True)

        # Step A: calibrate HLOF stream gain so initial dh matches target_init_dh
        h0 = torch.zeros_like(f_0)
        M_hR0, M_hW0 = self._compute_hlof_messages(f_0, h0, aR_0, aW_0, z_probe4, alpha_probe4)
        dh_hlof = smooth_bound(
            self.res_out(F.silu(self.res_msg_in(torch.cat([M_hR0, M_hW0], dim=-1))) * self.res_ctx_gate(torch.cat([f_0, h0], dim=-1))),
            eta_max=self.step_eta_max,
        )
        dh_mean_raw = float(torch.linalg.norm(dh_hlof, dim=-1).mean().item())
        gain = max(0.1, min(500.0, float(target_init_dh) / max(dh_mean_raw, 1e-8)))
        log_gain = math.log(gain)
        self.log_rel_scale.add_(log_gain)
        if self.use_native_stream:
            self.log_nat_scale.add_(log_gain)

        # Calibrate OV and Residual stream scales gently (~3% of HLOF message norm at step 0)
        reg_ctx0 = self.build_region_context(f_0, aR_0, aW_0)
        M_hR_cal, M_hW_cal = self._compute_hlof_messages(f_0, h0, aR_0, aW_0, z_probe4, alpha_probe4)
        hlof_mag = 0.5 * (float(torch.linalg.norm(M_hR_cal, dim=-1).mean().item()) + float(torch.linalg.norm(M_hW_cal, dim=-1).mean().item()))
        M_ov0, M_res0 = self._compute_mhron_messages(h0, M_hR_cal, M_hW_cal, reg_ctx0, apply_scale=False)
        ov_mag = float(torch.linalg.norm(M_ov0, dim=-1).mean().item())
        res_mag = float(torch.linalg.norm(M_res0, dim=-1).mean().item())
        if ov_mag > 1e-8:
            self.log_ov_scale.fill_(max(-8.0, min(2.0, math.log(0.03 * hlof_mag / ov_mag))))
        if res_mag > 1e-8:
            self.log_res_scale.fill_(max(-8.0, min(2.0, math.log(0.03 * hlof_mag / res_mag))))

        # Step B: calibrate decoder gamma_R, gamma_W so initial eta_l ~ 2e-3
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

    def _log_o(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_log_o(p) if self.geometry == "lorentz" else euc_log_o(p)

    def _exp_from_o_tangent(self, p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return lorentz_exp_from_o_tangent(p, u) if self.geometry == "lorentz" else euc_exp_from_o_tangent(p, u)

    def _dist_sq(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(p, q) if self.geometry == "lorentz" else euc_dist_sq(p, q)

    def _smooth_dist(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_smooth_dist(p, q) if self.geometry == "lorentz" else euc_smooth_dist(p, q)

    def _gromov_prod(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return lorentz_gromov_prod(p, q) if self.geometry == "lorentz" else euc_gromov_prod(p, q)

    def _shadow_cone_entail(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        return lorentz_shadow_cone_entail(src, dst) if self.geometry == "lorentz" else euc_shadow_cone_entail(src, dst)

    def _hyperplane_signed_dist(self, z: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return lorentz_hyperplane_signed_dist(z, xi) if self.geometry == "lorentz" else euc_hyperplane_signed_dist(z, xi)

    def _radius(self, p: torch.Tensor) -> torch.Tensor:
        return lorentz_radius(p) if self.geometry == "lorentz" else torch.linalg.norm(p, dim=-1)

    def _rho_tau_scales(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rho = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho)
        rho_reg = self.rho_min + (self.rho_max - self.rho_min) * torch.sigmoid(self.raw_rho_reg)
        tau_s = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau_s)
        return rho, rho_reg, tau_s

    def _channel_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        rel_s = torch.exp(self.log_rel_scale.clamp(-10.0, 10.0))
        nat_s = torch.exp(self.log_nat_scale.clamp(-10.0, 10.0)) if self.use_native_stream else torch.zeros_like(rel_s)
        return nat_s, rel_s

    def task_amplitude(self, task_id: int) -> torch.Tensor:
        return F.softplus(self.task_raw_s[task_id])

    def task_proportions(self, task_id: int) -> torch.Tensor:
        return F.softmax(self.task_raw_pi[task_id], dim=0)

    def task_alphas(self, task_id: int) -> torch.Tensor:
        return self.task_amplitude(task_id) * self.task_proportions(task_id)

    def region_radii(self) -> torch.Tensor:
        return self.reg_r_min + (self.reg_r_max - self.reg_r_min) * torch.sigmoid(self.region_raw_rad)

    def region_tangents(self) -> torch.Tensor:
        dirs = self.region_dir / torch.sqrt((self.region_dir * self.region_dir).sum(dim=-1, keepdim=True) + 1e-8)
        return dirs * self.region_radii().unsqueeze(-1)

    def region_points(self) -> torch.Tensor:
        return self._exp_o(self.region_tangents())

    def encode_neurons(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        self, aR: torch.Tensor, aW: torch.Tensor, xi_R: torch.Tensor, xi_W: torch.Tensor, z_p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rho, _, tau_s = self._rho_tau_scales()
        z_exp = z_p.view(1, 1, self.d).expand(self.N, self.M_ch, self.d)
        d2_R = self._dist_sq(aR, z_exp)
        d2_W = self._dist_sq(aW, z_exp)

        k_R = wendland_c2_from_dist_sq(d2_R, rho[0].unsqueeze(0))
        k_W = wendland_c2_from_dist_sq(d2_W, rho[1].unsqueeze(0))

        s_R = self._hyperplane_signed_dist(z_exp, xi_R)
        s_W = self._hyperplane_signed_dist(z_exp, xi_W)
        b_R = k_R * torch.tanh(s_R / tau_s[0].unsqueeze(0))
        b_W = k_W * torch.tanh(s_W / tau_s[1].unsqueeze(0))

        if self.use_spatial_contrast:
            c_R = k_R * (b_R - b_R.mean(dim=0, keepdim=True))
            c_W = k_W * (b_W - b_W.mean(dim=0, keepdim=True))
        else:
            c_R, c_W = b_R, b_W
        return k_R, k_W, c_R, c_W

    def compute_region_memberships(
        self, aR: torch.Tensor, aW: torch.Tensor, u_reg: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute separate Read/Write region memberships (Wendland + non-compact Gaussian tail) and
        distinct neuron-aggregation (m_tilde_R/W) vs region-scatter (a_scatter_R) normalizations.
        """
        if u_reg is None:
            u_reg = self.region_points()  # [R, d]
        _, rho_reg, _ = self._rho_tau_scales()
        w_ch_R = F.softmax(self.reg_ch_logits[0], dim=0)  # [M_ch]
        w_ch_W = F.softmax(self.reg_ch_logits[1], dim=0)

        aR_blk = aR.view(self.L, self.M, self.M_ch, self.d)
        aW_blk = aW.view(self.L, self.M, self.M_ch, self.d)
        rhoR_b = rho_reg[0].view(1, self.M_ch, 1)
        rhoW_b = rho_reg[1].view(1, self.M_ch, 1)
        u_exp = u_reg.view(1, 1, self.R, self.d)

        mR_layers, mW_layers = [], []
        for l_idx in range(self.L):
            d2R = self._dist_sq(aR_blk[l_idx].unsqueeze(2), u_exp)  # [M, M_ch, R]
            d2W = self._dist_sq(aW_blk[l_idx].unsqueeze(2), u_exp)
            kR = wendland_c2_from_dist_sq(d2R, rhoR_b) + self.reg_tail_eps * torch.exp(-d2R / (2.0 * rhoR_b * rhoR_b))
            kW = wendland_c2_from_dist_sq(d2W, rhoW_b) + self.reg_tail_eps * torch.exp(-d2W / (2.0 * rhoW_b * rhoW_b))
            mR_layers.append(torch.einsum("c,mcr->mr", w_ch_R, kR))
            mW_layers.append(torch.einsum("c,mcr->mr", w_ch_W, kW))

        m_R = torch.stack(mR_layers, dim=0)  # [L, M, R]
        m_W = torch.stack(mW_layers, dim=0)  # [L, M, R]

        m_tilde_R = m_R / (m_R.sum(dim=1, keepdim=True) + 1e-8)   # [L, M, R] sum over M == 1
        m_tilde_W = m_W / (m_W.sum(dim=1, keepdim=True) + 1e-8)   # [L, M, R] sum over M == 1
        a_scatter_R = m_R / (m_R.sum(dim=2, keepdim=True) + 1e-8) # [L, M, R] sum over R == 1
        return m_R, m_W, m_tilde_R, m_tilde_W, a_scatter_R

    def build_region_context(self, f: torch.Tensor, aR: torch.Tensor, aW: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Build static region geometry, R/W native bases P_R/P_W, per-head Regional Attention A_lh, and Causal A_res."""
        u_reg = self.region_points()  # [R, d]
        m_R, m_W, m_tilde_R, m_tilde_W, a_scatter_R = self.compute_region_memberships(aR, aW, u_reg)

        f_blk = f.view(self.L, self.M, self.D_f)
        e_rl = torch.einsum("lmr,lmd->lrd", m_tilde_R, f_blk)  # [L, R, D_f]

        # Unified native region R/W bases with tiny rank-16 static calibration
        pR_nat = torch.einsum("lmr,lmk->lrk", m_tilde_R, self.wR_cal)
        pW_nat = torch.einsum("lmr,lmk->lrk", m_tilde_W, self.wW_cal)
        cal_R = self.cal_R_up(torch.tanh(self.cal_R_down(e_rl)))
        cal_W = self.cal_W_up(torch.tanh(self.cal_W_down(e_rl)))
        P_R = F.normalize(pR_nat + 0.05 * cal_R, p=2, dim=-1, eps=1e-8)  # [L, R, 768]
        P_W = F.normalize(pW_nat + 0.05 * cal_W, p=2, dim=-1, eps=1e-8)  # [L, R, 768]

        # Pairwise regional geometry: [dst r, src r']
        u_dst = u_reg.unsqueeze(1)  # [R, 1, d]
        u_src = u_reg.unsqueeze(0)  # [1, R, d]
        d2_reg = self._dist_sq(u_dst, u_src)
        gromov_reg = self._gromov_prod(u_dst, u_src)
        ent_in = self._shadow_cone_entail(u_src, u_dst)  # Ent(src r' -> dst r)
        diag_mask = ~torch.eye(self.R, dtype=torch.bool, device=u_reg.device)
        d2_reg = d2_reg * diag_mask.float()
        gromov_reg = gromov_reg * diag_mask.float()
        ent_in = ent_in * diag_mask.float()
        ent_out = ent_in.t()  # Ent(dst r -> src r')

        # Per-head hyperbolic prior [H, R, R]
        tau_d = F.softplus(self.raw_tau_d).clamp_min(0.1).view(self.H, 1, 1)
        e_H = -d2_reg.unsqueeze(0) / tau_d
        if self.use_gromov:
            e_H = e_H + self.beta_g.view(self.H, 1, 1) * gromov_reg.unsqueeze(0)
        if self.use_cone:
            e_H = e_H + self.beta_c.view(self.H, 1, 1) * ent_in.unsqueeze(0)

        psi_qk = self.clip_ops.compute_qk_compat(P_R, P_W) if self.use_qk else torch.zeros((self.L, self.H, self.R, self.R), device=u_reg.device)
        logits_attn = e_H.unsqueeze(0) + self.lambda_q.view(self.L, self.H, 1, 1) * psi_qk
        A_lh = F.softmax(logits_attn, dim=-1)  # [L, H, R, R]

        # Causal bidirectional-feedback Residual routing matrix A_res [L, R, L, R] with strict l' <= l mask
        tau_res = F.softplus(self.raw_tau_res).clamp_min(0.1)
        e_res_pair = -d2_reg / tau_res
        if self.use_gromov:
            e_res_pair = e_res_pair + self.beta_res_g * gromov_reg
        if self.use_cone:
            beta_rev = F.softplus(self.beta_res_rev)
            e_res_pair = e_res_pair + self.beta_res_c * ent_in - beta_rev * F.relu(ent_out - ent_in)

        idx_l = torch.arange(self.L, device=u_reg.device)
        diff_l = idx_l.unsqueeze(1) - idx_l.unsqueeze(0)  # [l_dst, l_src]
        causal_mask = diff_l >= 0  # l' <= l
        diff_clamped = diff_l.clamp(min=0, max=self.L - 1)
        l_bias = self.res_layer_delta_bias[diff_clamped]  # [L, L]
        logits_res = e_res_pair.unsqueeze(0).unsqueeze(2) + l_bias.view(self.L, 1, self.L, 1)  # [L, R, L, R]
        logits_res = logits_res.masked_fill(~causal_mask.view(self.L, 1, self.L, 1), -1e9)
        A_res = F.softmax(logits_res.reshape(self.L, self.R, self.L * self.R), dim=-1).view(self.L, self.R, self.L, self.R)

        return {
            "u_reg": u_reg,
            "m_R": m_R,
            "m_W": m_W,
            "m_tilde_R": m_tilde_R,
            "m_tilde_W": m_tilde_W,
            "a_scatter_R": a_scatter_R,
            "e_rl": e_rl,
            "P_R": P_R,
            "P_W": P_W,
            "d2_reg": d2_reg,
            "gromov_reg": gromov_reg,
            "ent_in": ent_in,
            "e_H": e_H,
            "psi_qk": psi_qk,
            "A_lh": A_lh,
            "A_res": A_res,
        }

    def _compute_hlof_messages(
        self, f: torch.Tensor, h: torch.Tensor, aR: torch.Tensor, aW: torch.Tensor,
        z_stack: torch.Tensor, alpha_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
        for p_idx in range(z_stack.shape[0]):
            k_R, k_W, c_R, c_W = self.compute_point_field(aR, aW, xi_R, xi_W, z_stack[p_idx])
            alpha_p = alpha_vec[p_idx]

            v_W_p = (c_W.view(self.L, self.M, self.M_ch, 1) * base_W).reshape(self.L, self.M, self.D_f)
            v_R_p = (c_R.view(self.L, self.M, self.M_ch, 1) * base_R).reshape(self.L, self.M, self.D_f)

            S_rel_W = torch.bmm(rel_W.transpose(1, 2), v_W_p) * inv_sqrt_M
            S_rel_R = torch.bmm(rel_R.transpose(1, 2), v_R_p) * inv_sqrt_M
            Sbar_rel_R = torch.einsum("mlk,kdmc->ldmc", A_R, S_rel_W.view(self.L, self.rel_dim, self.M_ch, self.ch_dim)).reshape(self.L, self.rel_dim, self.D_f)
            Sbar_rel_W = torch.einsum("mlk,kdmc->ldmc", A_W, S_rel_R.view(self.L, self.rel_dim, self.M_ch, self.ch_dim)).reshape(self.L, self.rel_dim, self.D_f)
            M_rel_R_raw = rel_s * torch.bmm(rel_R, Sbar_rel_R).view(self.N, self.M_ch, self.ch_dim)
            M_rel_W_raw = rel_s * torch.bmm(rel_W, Sbar_rel_W).view(self.N, self.M_ch, self.ch_dim)

            if self.use_native_stream:
                S_nat_W = torch.bmm(self.wW_cal.transpose(1, 2), v_W_p) * inv_sqrt_M
                S_nat_R = torch.bmm(self.wR_cal.transpose(1, 2), v_R_p) * inv_sqrt_M
                Sbar_nat_R = torch.einsum("mlk,kdmc->ldmc", A_R, S_nat_W.view(self.L, 768, self.M_ch, self.ch_dim)).reshape(self.L, 768, self.D_f)
                Sbar_nat_W = torch.einsum("mlk,kdmc->ldmc", A_W, S_nat_R.view(self.L, 768, self.M_ch, self.ch_dim)).reshape(self.L, 768, self.D_f)
                M_nat_R_raw = nat_s * torch.bmm(self.wR_cal, Sbar_nat_R).view(self.N, self.M_ch, self.ch_dim)
                M_nat_W_raw = nat_s * torch.bmm(self.wW_cal, Sbar_nat_W).view(self.N, self.M_ch, self.ch_dim)
            else:
                M_nat_R_raw = torch.zeros_like(M_rel_R_raw)
                M_nat_W_raw = torch.zeros_like(M_rel_W_raw)

            kR_u, kW_u = k_R.unsqueeze(-1), k_W.unsqueeze(-1)
            M_R_tot = M_R_tot + alpha_p * (kR_u * (M_nat_R_raw + M_rel_R_raw)).reshape(self.N, self.D_f)
            M_W_tot = M_W_tot + alpha_p * (kW_u * (M_nat_W_raw + M_rel_W_raw)).reshape(self.N, self.D_f)
        return M_R_tot, M_W_tot

    def _compute_mhron_messages(
        self,
        h: torch.Tensor,
        M_hlof_R: torch.Tensor,
        M_hlof_W: torch.Tensor,
        reg_ctx: Dict[str, torch.Tensor],
        apply_scale: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute bias-free OV content message and causal Residual routing message on dynamic s_{r,l}."""
        x_dyn_blk = (h + 0.5 * (M_hlof_R + M_hlof_W)).view(self.L, self.M, self.D_f)
        s_rl = self.reg_pool(torch.einsum("lmr,lmd->lrd", reg_ctx["m_tilde_W"], x_dyn_blk))  # [L, R, reg_dim]
        e_rl = reg_ctx["e_rl"]
        a_scat = reg_ctx["a_scatter_R"]

        if self.use_ov:
            g_in = torch.tanh(self.ov_in_id_gate(e_rl))
            x_768 = self.ov_in_base(s_rl) + self.ov_in_up(self.ov_in_down(s_rl) * g_in)  # [L, R, 768]
            y_768 = self.clip_ops.apply_ov_per_head(x_768, reg_ctx["A_lh"], self.g_ov_head)  # [L, R, 768]
            g_out = torch.tanh(self.ov_out_id_gate(e_rl))
            m_ov_rl = self.ov_out_base(y_768) + self.ov_out_up(self.ov_out_down(y_768) * g_out)  # [L, R, reg_dim]
            M_ov = torch.einsum("lmr,lrd->lmd", a_scat, self.ov_to_f(m_ov_rl)).reshape(self.N, self.D_f)
        else:
            M_ov = torch.zeros_like(h)

        if self.use_res_routing:
            # Exact causal cross-layer operator: m_res_{r,l} = P_res [ sum_{l'<=l, r'} A_res(l,r,l',r') T_{l-l'}(s_{r',l'}) ]
            A_res = reg_ctx["A_res"]  # [L, R, L, R]
            m_res_acc = torch.zeros((self.L, self.R, self.reg_dim), dtype=s_rl.dtype, device=s_rl.device)
            for dl in range(self.L):
                # Pairs where l_dst - l_src == dl -> l_src = l_dst - dl >= 0
                l_dst_slice = slice(dl, self.L)
                l_src_slice = slice(0, self.L - dl)
                s_tr = s_rl[l_src_slice] @ self.res_trans[dl].t()  # [L-dl, R_src, reg_dim]
                A_diag = torch.diagonal(A_res[l_dst_slice, :, l_src_slice, :], dim1=0, dim2=2).permute(2, 0, 1)  # [L-dl, R_dst, R_src]
                m_res_acc[l_dst_slice] = m_res_acc[l_dst_slice] + torch.bmm(A_diag, s_tr)
            g_res = torch.sigmoid(self.res_out_id_gate(e_rl))
            m_res_f = self.res_out_base(m_res_acc) * g_res  # [L, R, D_f], strictly 0 when s_rl == 0
            M_res = torch.einsum("lmr,lrd->lmd", a_scat, m_res_f).reshape(self.N, self.D_f)
        else:
            M_res = torch.zeros_like(h)

        if apply_scale:
            M_ov = torch.exp(self.log_ov_scale.clamp(-10.0, 4.0)) * M_ov
            M_res = torch.exp(self.log_res_scale.clamp(-10.0, 4.0)) * M_res
        return M_ov, M_res

    def _evolve_one_step(
        self,
        f: torch.Tensor,
        h: torch.Tensor,
        aR: torch.Tensor,
        aW: torch.Tensor,
        reg_ctx: Dict[str, torch.Tensor],
        z_stack: torch.Tensor,
        alpha_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M_hR, M_hW = self._compute_hlof_messages(f, h, aR, aW, z_stack, alpha_vec)
        M_ov, M_res = self._compute_mhron_messages(h, M_hR, M_hW, reg_ctx, apply_scale=True)
        M_R = M_hR + M_ov + M_res
        M_W = M_hW + M_ov + M_res
        m_hid = F.silu(self.res_msg_in(torch.cat([M_R, M_W], dim=-1)))
        ctx = self.res_ctx_gate(torch.cat([f, h], dim=-1))
        dh = smooth_bound(self.res_out(m_hid * ctx), eta_max=self.step_eta_max)
        x_dyn_end = h + dh + 0.5 * (M_hR + M_hW)
        return h + dh, dh, x_dyn_end

    def decode_deltas(self, f: torch.Tensor, h_S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact D(h) - D(0) differential joint Read-Write decoder: zero at h_S == 0."""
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

    def _forward_from_z(
        self, z_stack: torch.Tensor, alpha_vec: torch.Tensor, stop_step: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        steps_to_run = self.S if stop_step is None else stop_step
        with torch.amp.autocast(device_type=self.Q0_norm.device.type, enabled=False):
            f, aR, aW = self.encode_neurons()
            reg_ctx = self.build_region_context(f, aR, aW)
            h = torch.zeros_like(f)
            x_dyn_last = torch.zeros_like(f)

            for _ in range(steps_to_run):
                h, dh, x_dyn_last = self._evolve_one_step(f, h, aR, aW, reg_ctx, z_stack, alpha_vec)

            dW1, dW2 = self.decode_deltas(f, h)
            with torch.no_grad():
                dW1_n = torch.linalg.norm(dW1.reshape(self.L, -1), dim=-1)
                dW2_n = torch.linalg.norm(dW2.reshape(self.L, -1), dim=-1)
                eta_all = torch.sqrt(dW1_n ** 2 + dW2_n ** 2) / torch.sqrt(self.w1_base_norms ** 2 + self.w2_base_norms ** 2)
                z_rad = self._radius(z_stack)
                rho, rho_reg, _ = self._rho_tau_scales()
                info = {
                    "z_radius": z_rad.mean(),
                    "h_norm": torch.linalg.norm(h, dim=-1).mean(),
                    "eta_layer": eta_all,
                    "rho_mean": rho.mean(),
                    "rho_reg_mean": rho_reg.mean(),
                    "alpha_sum": alpha_vec.sum().detach(),
                    "x_dyn_norms": torch.linalg.norm(x_dyn_last, dim=-1).view(self.L, self.M).detach(),
                    "reg_ctx": reg_ctx,
                }
            return dW1, dW2, info

    def forward_capability_field(
        self,
        v_list: Sequence[torch.Tensor],
        alphas: Optional[Sequence[float]] = None,
        amp_s: Optional[float] = None,
        stop_step: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        v_stack = torch.stack([v.float() for v in v_list], dim=0)
        z_stack = self._exp_o(v_stack)
        if alphas is None:
            alpha_vec = torch.full((len(v_list),), 1.0 / max(len(v_list), 1), device=z_stack.device, dtype=torch.float32)
        elif isinstance(alphas, torch.Tensor):
            alpha_vec = alphas.to(device=z_stack.device, dtype=torch.float32)
        else:
            alpha_vec = torch.stack([
                a.float() if isinstance(a, torch.Tensor) else torch.tensor(float(a), device=z_stack.device, dtype=torch.float32)
                for a in alphas
            ])
        if amp_s is not None:
            pi_norm = alpha_vec / alpha_vec.sum().clamp_min(1e-8)
            alpha_vec = float(amp_s) * pi_norm
        return self._forward_from_z(z_stack, alpha_vec, stop_step=stop_step)

    def forward_task_deltas(
        self, task_id: int, apply_perturb: Optional[bool] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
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
        was_train = self.training
        self.eval()
        try:
            z_stack = self._exp_o(self.task_v[task_id].float())
            return self._forward_from_z(z_stack, self.task_alphas(task_id), stop_step=stop_step)[:2]
        finally:
            self.train(was_train)

    def compute_aux_losses(
        self,
        dyn_norms_mean: torch.Tensor,
        reg_ctx: Optional[Dict[str, torch.Tensor]] = None,
        update_ema: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """
        Compute Support Hierarchy L_hier (against slow EMA target), Coverage bounds L_cov (C_eff in [0.05, 0.75]),
        and unweighted stability penalty L_stab (single lambda_s applied in total loss).
        """
        if reg_ctx is None:
            f, aR, aW = self.encode_neurons()
            reg_ctx = self.build_region_context(f, aR, aW)

        m_W = reg_ctx["m_W"].reshape(self.N, self.R)
        m_tilde_W = reg_ctx["m_tilde_W"]  # [L, M, R]

        with torch.no_grad():
            q_flat = (m_tilde_W * dyn_norms_mean.unsqueeze(-1)).reshape(self.N, self.R)
            inter = torch.minimum(q_flat.unsqueeze(1), q_flat.unsqueeze(2)).sum(dim=0)  # [R_dst, R_src]
            I_batch = inter / q_flat.sum(dim=0).unsqueeze(1).clamp_min(1e-8)
            I_batch.fill_diagonal_(0.0)
            if update_ema and self.training:
                self.ema_I.mul_(0.98).add_(0.02 * I_batch)

        off_mask = ~torch.eye(self.R, dtype=torch.bool, device=m_W.device)
        if self.use_hier_loss and self.use_cone:
            kappa_h = F.softplus(self.raw_kappa_h)
            logits_h = kappa_h * reg_ctx["ent_in"][off_mask]
            targets_h = self.ema_I[off_mask].detach().clamp(0.0, 1.0)
            l_hier = F.binary_cross_entropy_with_logits(logits_h, targets_h)
        else:
            l_hier = torch.tensor(0.0, device=m_W.device)

        s1 = m_W.sum(dim=0)
        s2 = (m_W * m_W).sum(dim=0).clamp_min(1e-12)
        ceff_r = (s1 * s1) / (float(self.N) * s2)
        l_cov = (F.relu(0.05 - ceff_r) ** 2 + F.relu(ceff_r - 0.75) ** 2).mean()

        radii_r = self.region_radii()
        l_stab = F.relu(radii_r - 2.5).pow(2).mean()

        stats = {
            "l_hier": float(l_hier.item()),
            "l_cov": float(l_cov.item()),
            "l_stab": float(l_stab.item()),
            "ceff_reg_min": float(ceff_r.min().item()),
            "ceff_reg_mean": float(ceff_r.mean().item()),
            "ceff_reg_max": float(ceff_r.max().item()),
            "reg_r_min": float(radii_r.min().item()),
            "reg_r_mean": float(radii_r.mean().item()),
            "reg_r_max": float(radii_r.max().item()),
        }
        return l_hier, l_cov, l_stab, stats

    @torch.no_grad()
    def collect_mhron_diagnostics(self, task_id: int) -> Dict:
        was_train = self.training
        self.eval()
        try:
            f, aR, aW = self.encode_neurons()
            reg_ctx = self.build_region_context(f, aR, aW)
            z_stack = self._exp_o(self.task_v[task_id].float())
            alpha_vec = self.task_alphas(task_id)

            h = torch.zeros_like(f)
            msg_shares = []
            for _ in range(self.S):
                M_hR, M_hW = self._compute_hlof_messages(f, h, aR, aW, z_stack, alpha_vec)
                M_ov, M_res = self._compute_mhron_messages(h, M_hR, M_hW, reg_ctx, apply_scale=True)
                hlof_n = float((0.5 * (torch.linalg.norm(M_hR, dim=-1) + torch.linalg.norm(M_hW, dim=-1))).mean().item())
                ov_n = float(torch.linalg.norm(M_ov, dim=-1).mean().item())
                res_n = float(torch.linalg.norm(M_res, dim=-1).mean().item())
                tot = max(hlof_n + ov_n + res_n, 1e-8)
                msg_shares.append({
                    "hlof_frac": round(hlof_n / tot, 4),
                    "ov_frac": round(ov_n / tot, 4),
                    "res_frac": round(res_n / tot, 4),
                })
                M_R, M_W = M_hR + M_ov + M_res, M_hW + M_ov + M_res
                dh = smooth_bound(self.res_out(F.silu(self.res_msg_in(torch.cat([M_R, M_W], dim=-1))) * self.res_ctx_gate(torch.cat([f, h], dim=-1))), eta_max=self.step_eta_max)
                h = h + dh

            ent_in = reg_ctx["ent_in"]
            asym = float((ent_in - ent_in.t()).abs().mean().item())
            m_W = reg_ctx["m_W"].reshape(self.N, self.R)
            ceff_r = ((m_W.sum(0) ** 2) / (float(self.N) * (m_W ** 2).sum(0).clamp_min(1e-12))).tolist()
            return {
                "z_radii": [round(float(x), 4) for x in self._radius(z_stack).tolist()],
                "s_amp": round(float(self.task_amplitude(task_id).item()), 4),
                "pi": [round(float(x), 4) for x in self.task_proportions(task_id).tolist()],
                "reg_radii": [round(float(x), 4) for x in self.region_radii().tolist()],
                "reg_ceff": [round(float(x), 4) for x in ceff_r],
                "cone_asym_mean": round(asym, 4),
                "ov_scale": round(float(torch.exp(self.log_ov_scale).item()), 5),
                "res_scale": round(float(torch.exp(self.log_res_scale).item()), 5),
                "beta_g_mean": round(float(self.beta_g.mean().item()), 4),
                "beta_c_mean": round(float(self.beta_c.mean().item()), 4),
                "lambda_q_mean": round(float(self.lambda_q.mean().item()), 4),
                "msg_shares": msg_shares,
            }
        finally:
            self.train(was_train)

    @torch.no_grad()
    def clamp_bounded_params(self):
        self.gamma_R.data.clamp_(min=1e-5, max=2.0)
        self.gamma_W.data.clamp_(min=1e-5, max=2.0)
        self.log_rel_scale.data.clamp_(min=-10.0, max=10.0)
        self.log_ov_scale.data.clamp_(min=-10.0, max=4.0)
        self.log_res_scale.data.clamp_(min=-10.0, max=4.0)
        if self.use_native_stream:
            self.log_nat_scale.data.clamp_(min=-10.0, max=10.0)
        for p in self.task_raw_s:
            p.data.clamp_(min=-8.0, max=4.0)

    def optimizer_param_groups(self, lr_main: float = 3e-4, lr_ctrl: float = 2e-3, wd: float = 1e-2):
        ctrl_params = (
            list(self.task_v.parameters())
            + list(self.task_raw_s.parameters())
            + list(self.task_raw_pi.parameters())
            + [self.raw_rho, self.raw_rho_reg, self.region_dir, self.region_raw_rad]
        )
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
                or "beta_" in name
                or "lambda_" in name
                or "g_ov" in name
                or "A_" in name
                or "emb" in name
                or "reg_ch" in name
                or "res_layer" in name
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
