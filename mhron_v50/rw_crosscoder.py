import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from hyperbolic_router import GlobalHyperbolicRouter, reset_optimizer_slots

TARGET_BLOCKS = (4, 5, 6, 7, 8, 9, 10, 11)  # B5..B12 (L = 8)


class MultiComponentRWCrosscoder(nn.Module):
    """
    MHRON 5.0 Shared Multi-Component RW Crosscoder:
      - Zero DRW parameter passthrough; zero Matryoshka; zero free ghost gate_logits
      - Shared Read-Write layer calibration interfaces (A_l, B_l)
      - Unit-norm column-parameterized E_u, D_u in R^{768 x q_max} with bounded bias
      - Bounded matrix polarity modulation: c_{i,u} = (M_u^0 + diag(0.5*tanh(W_{g,u} v_{i,u}))) p_i
      - Algebraic layer factorization: C_{t,l,u} = sum_{i in (t,l)} a_{i,u} eta_i c_{i,u}
      - Saliency-based BatchTopK (training) & offline calibrated fixed thresholds (eval, G0.10)
      - Exact rank-2 Gram-trace local MSE computation (zero [N_samp, N_tok, 768] tensor!)
    """

    def __init__(
        self,
        num_tasks: int = 3,
        num_layers: int = 8,
        K_max: int = 128,
        K_init: int = 32,
        q_max: int = 32,
        q_init: int = 16,
        geom_dim: int = 16,
        pol_dim: int = 32,
        geometry: str = "lorentz",
        read_mode: str = "B_inv_ln2",
        write_mode: str = "identity",
        ln2_weight: Optional[torch.Tensor] = None,
        ln2_bias: Optional[torch.Tensor] = None,
        b_max: float = 6.0,
    ):
        super().__init__()
        assert pol_dim == q_max, "M_u^0 + diag(g_u(v)) requires pol_dim == q_max"
        assert read_mode in ("A_raw_ln2", "B_inv_ln2", "C_inv_ln2_ortho")
        assert write_mode in ("identity", "ortho")

        self.T = num_tasks
        self.L = num_layers
        self.K_max = K_max
        self.q_max = q_max
        self.q_init = q_init
        self.geom_dim = geom_dim
        self.pol_dim = pol_dim
        self.geometry = geometry
        self.read_mode = read_mode
        self.write_mode = write_mode
        self.b_max = b_max

        # Component active mask [K_max, q_max] synced to active regions & q_active
        q_act = torch.zeros(K_max, dtype=torch.long)
        q_act[:K_init] = q_init
        self.register_buffer("q_active", q_act)
        comp_mask = torch.zeros(K_max, q_max, dtype=torch.bool)
        comp_mask[:K_init, :q_init] = True
        self.register_buffer("comp_mask", comp_mask)

        # Frozen LN2 affine parameters [L, 768] for pre-affine residual stream inverse
        w_ln = ln2_weight.float().clone() if ln2_weight is not None else torch.ones(num_layers, 768)
        b_ln = ln2_bias.float().clone() if ln2_bias is not None else torch.zeros(num_layers, 768)
        self.register_buffer("ln2_weight", w_ln)
        self.register_buffer("ln2_bias", b_ln)

        # Offline calibrated fixed thresholds for batch-independent eval (G0.10)
        self.register_buffer("theta_cal", torch.zeros(num_layers, K_max, q_max, dtype=torch.float32))
        self.register_buffer("theta_cal_ready", torch.tensor(False, dtype=torch.bool))

        # Shared layer Read & Write orthogonal calibration (Cayley transform SO(768), initialized I)
        if read_mode == "C_inv_ln2_ortho":
            self.S_read = nn.Parameter(torch.zeros(num_layers, 768, 768))
        else:
            self.S_read = None
        if write_mode == "ortho":
            self.S_write = nn.Parameter(torch.zeros(num_layers, 768, 768))
        else:
            self.S_write = None

        # Global shared region bases E_u, D_u in R^{768 x q_max} + bounded bias
        self.E_raw = nn.Parameter(torch.randn(K_max, 768, q_max) / math.sqrt(768))
        self.D_raw = nn.Parameter(torch.randn(K_max, 768, q_max) / math.sqrt(768))
        self.b_raw = nn.Parameter(torch.zeros((K_max, q_max)))

        # Bounded matrix polarity modulation: M_u(v) = M_u^0 + diag(0.5 * tanh(W_{g,u} v))
        M0_init = torch.eye(q_max).unsqueeze(0).repeat(K_max, 1, 1) * 0.25
        self.M0 = nn.Parameter(M0_init)
        self.W_g = nn.Parameter(torch.randn(K_max, q_max, geom_dim) * 0.02)

    def sync_comp_mask(self, active_region_mask: torch.Tensor) -> None:
        q_grid = torch.arange(self.q_max, device=active_region_mask.device).unsqueeze(0)
        m = active_region_mask.unsqueeze(1) & (q_grid < self.q_active.unsqueeze(1))
        self.comp_mask.copy_(m)

    def _cayley_ortho(self, S_mat: torch.Tensor) -> torch.Tensor:
        A = 0.5 * (S_mat - S_mat.t())
        I = torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
        return torch.linalg.solve(I - A, I + A)

    def apply_read_calib(self, layer_idx: int, h_l: torch.Tensor) -> torch.Tensor:
        if self.read_mode == "A_raw_ln2":
            return h_l
        h_bar = (h_l - self.ln2_bias[layer_idx]) / self.ln2_weight[layer_idx]
        if self.read_mode == "B_inv_ln2" or self.S_read is None:
            return h_bar
        Q_l = self._cayley_ortho(self.S_read[layer_idx])
        return h_bar @ Q_l.t()

    def apply_write_calib(self, layer_idx: int, D_cols: torch.Tensor) -> torch.Tensor:
        """D_cols has shape [..., 768, q] or [768, M]. Applies B_l (default I)."""
        if self.write_mode == "identity" or self.S_write is None:
            return D_cols
        B_l = self._cayley_ortho(self.S_write[layer_idx])
        return torch.einsum("cd,...dq->...cq", B_l, D_cols)

    def get_unit_bases(
        self, active_region_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns active indices `act_idx`, unit-norm `E_act [K_act,768,q]`, `D_act [K_act,768,q]`, `b_act [K_act,q]`."""
        act_idx = torch.where(active_region_mask)[0]
        E_act = F.normalize(self.E_raw[act_idx], dim=1, eps=1e-8)
        D_act = F.normalize(self.D_raw[act_idx], dim=1, eps=1e-8)
        b_act = self.b_max * torch.tanh(self.b_raw[act_idx])
        return act_idx, E_act, D_act, b_act

    def _compute_layer_C_and_E(
        self,
        z_l: torch.Tensor,
        p_l: torch.Tensor,
        eta_l: torch.Tensor,
        a_l: torch.Tensor,
        u_centers_act: torch.Tensor,
        M0_act: torch.Tensor,
        W_g_act: torch.Tensor,
        comp_mask_act: torch.Tensor,
        router: GlobalHyperbolicRouter,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute C_{t,l,act_u} [T, K_act, q_max] and E_phys_{t,l,act_u} [T, K_act] for one layer l.
        Factors M0 linearly outside the neuron loop and restricts Lorentz logmap/tanh to eta_l > 0
        for exact forward & backward equivalence.
        """
        T, M_l, _ = z_l.shape
        K_act = u_centers_act.shape[0]
        w_ae = a_l * eta_l.unsqueeze(-1)  # [T, M_l, K_act]
        P_agg = torch.einsum("tmu,tmj->tuj", w_ae, p_l)  # [T, K_act, pol_dim]
        C_base = torch.einsum("uqj,tuj->tuq", M0_act, P_agg)  # [T, K_act, q_max]

        if self.geometry not in ("none", "random_partition"):
            nz_t, nz_m = torch.where(eta_l > 0)
            if nz_t.numel() > 0:
                z_nz = z_l[nz_t, nz_m]  # [N_nz, D]
                p_nz = p_l[nz_t, nz_m]  # [N_nz, q_max]
                w_nz = w_ae[nz_t, nz_m]  # [N_nz, K_act]
                N_nz = z_nz.shape[0]
                z_exp = z_nz.unsqueeze(1).expand(N_nz, K_act, self.geom_dim).reshape(-1, self.geom_dim)
                u_exp = u_centers_act.unsqueeze(0).expand(N_nz, K_act, self.geom_dim).reshape(-1, self.geom_dim)
                v_iu = router.logmap_to_o(u_exp, z_exp).view(N_nz, K_act, self.geom_dim)
                g_v = 0.5 * torch.tanh(torch.einsum("uqg,nug->nuq", W_g_act, v_iu))
                contrib = (w_nz.unsqueeze(-1) * g_v) * p_nz.unsqueeze(1)
                C_mod = torch.zeros((T, K_act, self.q_max), dtype=C_base.dtype, device=C_base.device)
                C_mod.index_add_(0, nz_t, contrib)
                C_l = C_base + C_mod
            else:
                C_l = C_base
        else:
            C_l = C_base

        C_l = C_l * comp_mask_act.view(1, K_act, self.q_max).float()
        E_l = torch.einsum("tmu,tm->tu", a_l, eta_l * eta_l)  # [T, K_act]
        return C_l, E_l

    def aggregate_layer_C(
        self,
        z_pts: torch.Tensor,
        p_pts: torch.Tensor,
        eta_flat: torch.Tensor,
        a_reg: torch.Tensor,
        u_centers: torch.Tensor,
        router: GlobalHyperbolicRouter,
        use_ckpt: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute layer-level signed calling states C [T, L, K_max, q_max] and physical energy
        E_phys [T, L, K_max] across all 8 layers (B5..B12) via checkpointed layer loop.
        """
        T, P, _ = z_pts.shape
        device = z_pts.device
        act_idx = torch.where(router.active_region_mask)[0]
        K_act = int(act_idx.numel())
        u_cent_act = u_centers[act_idx]
        M0_act = self.M0[act_idx]
        W_g_act = self.W_g[act_idx]
        cm_act = self.comp_mask[act_idx]

        C_layers: List[torch.Tensor] = []
        E_layers: List[torch.Tensor] = []
        do_ckpt = use_ckpt and torch.is_grad_enabled()

        for l in range(self.L):
            s0, s1 = l * 3072, (l + 1) * 3072
            zl = z_pts[:, s0:s1]
            pl = p_pts[:, s0:s1]
            el = eta_flat[:, s0:s1]
            al = a_reg[:, s0:s1, act_idx]
            if do_ckpt:
                Cl_act, El_act = ckpt_utils.checkpoint(
                    lambda _z, _p, _e, _a, _u, _m, _w: self._compute_layer_C_and_E(
                        _z, _p, _e, _a, _u, _m, _w, cm_act, router
                    ),
                    zl, pl, el, al, u_cent_act, M0_act, W_g_act,
                    use_reentrant=False,
                )
            else:
                Cl_act, El_act = self._compute_layer_C_and_E(
                    zl, pl, el, al, u_cent_act, M0_act, W_g_act, cm_act, router
                )
            Cl_full = torch.zeros((T, self.K_max, self.q_max), dtype=Cl_act.dtype, device=device)
            Cl_full[:, act_idx] = Cl_act
            El_full = torch.zeros((T, self.K_max), dtype=El_act.dtype, device=device)
            El_full[:, act_idx] = El_act
            C_layers.append(Cl_full)
            E_layers.append(El_full)

        return torch.stack(C_layers, dim=1), torch.stack(E_layers, dim=1)

    def encode_layer_f(
        self,
        layer_idx: int,
        h_l: torch.Tensor,
        C_l: torch.Tensor,
        active_region_mask: torch.Tensor,
        k_frac: float = 0.20,
        k_max_cap: int = 256,
        use_sparsity: bool = True,
        eval_mode: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode layer inputs -> sparse component activations f_sp [B, K_tok, K_act, q_max].
        - Saliency uses actual layer write norm |C_{t,l,u,j}| * |f| * ||B_l D_{u,:,j}||_2 balanced across tasks.
        - Training (use_sparsity=True, eval_mode=False): BatchTopK over batch tokens.
        - Evaluation (use_sparsity=True, eval_mode=True): calibrated fixed per-component threshold theta_cal (G0.10).
        """
        act_idx, E_act, D_act, b_act = self.get_unit_bases(active_region_mask)
        K_act = int(act_idx.numel())
        cm_act = self.comp_mask[act_idx]  # [K_act, q_max]

        h_read = self.apply_read_calib(layer_idx, h_l)  # [B, K_tok, 768]
        B, K_tok, _ = h_read.shape
        E_flat = E_act.permute(1, 0, 2).reshape(768, K_act * self.q_max)
        pre = (h_read.reshape(B * K_tok, 768) @ E_flat).view(B, K_tok, K_act, self.q_max) + b_act.view(1, 1, K_act, self.q_max)
        f_raw = F.relu(pre) * cm_act.view(1, 1, K_act, self.q_max).float()

        D_eff_act = self.apply_write_calib(layer_idx, D_act)  # [K_act, 768, q_max]
        d_col_norm = torch.sqrt((D_eff_act * D_eff_act).sum(dim=1).clamp_min(1e-12))  # [K_act, q_max]

        # Task-balanced effective output saliency (Section 5)
        C_act = C_l[:, act_idx]  # [T, K_act, q_max]
        C_t_scale = C_act.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        C_bal = (C_act.abs() / C_t_scale).sum(dim=0)  # [K_act, q_max]
        s_agg = C_bal.view(1, 1, K_act, self.q_max) * f_raw.abs() * d_col_norm.view(1, 1, K_act, self.q_max)

        B, K_tok, _, _ = f_raw.shape
        N_tok = B * K_tok
        M_act = int(cm_act.sum().item())

        if (not use_sparsity) or M_act == 0:
            f_sp = f_raw
        elif eval_mode:
            th_act = self.theta_cal[layer_idx, act_idx].view(1, 1, K_act, self.q_max)
            mask_th = (s_agg > th_act) & (s_agg > 0.0) & cm_act.view(1, 1, K_act, self.q_max)
            f_sp = f_raw * mask_th.float()
            # Strictly batch-independent per-token cap guard (only triggers if a single token exceeds k_max_cap)
            if M_act > k_max_cap:
                s_tok = (s_agg * mask_th.float()).view(N_tok, K_act * self.q_max)[:, cm_act.view(-1)]
                _, topk_tok_idx = torch.topk(s_tok, k=k_max_cap, dim=-1)
                cap_act = torch.zeros_like(s_tok, dtype=torch.bool)
                cap_act.scatter_(1, topk_tok_idx, s_tok.gather(1, topk_tok_idx) > 0.0)
                cap_full = torch.zeros((N_tok, K_act * self.q_max), dtype=torch.bool, device=s_agg.device)
                cap_full[:, cm_act.view(-1)] = cap_act
                f_sp = f_sp * cap_full.view_as(f_sp).float()
        else:
            k_per_tok = min(k_max_cap, max(1, int(round(k_frac * M_act))))
            k_tot = min(N_tok * M_act, N_tok * k_per_tok)
            s_flat = s_agg.view(N_tok, K_act * self.q_max)[:, cm_act.view(-1)]
            flat_1d = s_flat.reshape(-1)
            topk_vals, topk_idx = torch.topk(flat_1d, k=k_tot, sorted=False)
            keep_1d = torch.zeros_like(flat_1d, dtype=torch.bool)
            keep_1d.scatter_(0, topk_idx, topk_vals > 0.0)
            mask_full = torch.zeros((N_tok, K_act * self.q_max), dtype=torch.bool, device=s_agg.device)
            mask_full[:, cm_act.view(-1)] = keep_1d.view(N_tok, M_act)
            f_sp = f_raw * mask_full.view_as(f_raw).float()

        l0_mean = (f_sp > 0).float().sum(dim=(-2, -1)).mean()
        return {
            "f_sp": f_sp,
            "f_raw": f_raw,
            "s_agg": s_agg,
            "l0_mean": l0_mean,
            "act_idx": act_idx,
            "D_eff_act": D_eff_act,
        }

    @torch.no_grad()
    def calibrate_fixed_thresholds(
        self,
        h_layers: Sequence[torch.Tensor],
        C: torch.Tensor,
        active_region_mask: torch.Tensor,
        k_frac: float = 0.20,
        k_max_cap: int = 256,
        use_sparsity: bool = True,
    ) -> None:
        """
        Calibrate batch-independent global per-layer threshold theta_cal[l] on training probes
        so eval_mode=True reproduces target L0 without cross-image batch dependence (G0.10).
        """
        if not use_sparsity:
            self.theta_cal.zero_()
            self.theta_cal_ready.fill_(True)
            return

        act_idx = torch.where(active_region_mask)[0]
        cm_act = self.comp_mask[act_idx]
        M_act = int(cm_act.sum().item())
        self.theta_cal.zero_()
        if M_act == 0:
            self.theta_cal_ready.fill_(True)
            return

        for l in range(self.L):
            out = self.encode_layer_f(
                l, h_layers[l], C[:, l], active_region_mask,
                k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=True, eval_mode=False,
            )
            s_flat = out["s_agg"].reshape(-1, len(act_idx) * self.q_max)[:, cm_act.view(-1)]
            flat_1d = s_flat.reshape(-1)
            N_tok = s_flat.shape[0]
            k_per_tok = min(k_max_cap, max(1, int(round(k_frac * M_act))))
            k_tot = min(N_tok * M_act, N_tok * k_per_tok)
            if k_tot >= flat_1d.numel():
                th_val = 1e-12
            else:
                sorted_vals, _ = torch.sort(flat_1d, descending=True)
                v_k = float(sorted_vals[k_tot - 1].item())
                v_next = float(sorted_vals[k_tot].item())
                th_val = max(1e-12, 0.5 * (v_k + v_next))
            self.theta_cal[l].fill_(th_val)
        self.theta_cal_ready.fill_(True)

    def forward_layer_pred(
        self,
        layer_idx: int,
        f_sp: torch.Tensor,
        C_l: torch.Tensor,
        active_region_mask: torch.Tensor,
        D_eff_act: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Factorized layer output prediction [T, B, K_tok, 768]. Zero ghost output if C_{t,l,u} == 0."""
        act_idx = torch.where(active_region_mask)[0]
        if D_eff_act is None:
            D_act = F.normalize(self.D_raw[act_idx], dim=1, eps=1e-8)
            D_eff_act = self.apply_write_calib(layer_idx, D_act)
        C_act = C_l[:, act_idx] * self.comp_mask[act_idx].unsqueeze(0).float()  # [T, K_act, q_max]
        B, K_tok, K_act, q_m = f_sp.shape
        M = K_act * q_m
        f_flat = f_sp.reshape(B * K_tok, M)
        D_flat = D_eff_act.permute(0, 2, 1).reshape(M, 768)
        C_flat = C_act.reshape(self.T, M)
        preds = torch.stack([(f_flat * C_flat[t].unsqueeze(0)) @ D_flat for t in range(self.T)], dim=0)
        return preds.view(self.T, B, K_tok, 768)

    def predict_region_instances(
        self,
        layer_idx: int,
        task_idx: int,
        region_u: int,
        h_l: torch.Tensor,
        C: torch.Tensor,
        active_region_mask: torch.Tensor,
        use_sparsity: bool = True,
        eval_mode: bool = True,
    ) -> torch.Tensor:
        """Single region-layer instance output F_{t, l, u}(h_l) [B, K_tok, 768] for trajectory intervention."""
        out_f = self.encode_layer_f(
            layer_idx, h_l, C[:, layer_idx], active_region_mask,
            use_sparsity=use_sparsity, eval_mode=eval_mode,
        )
        act_idx = out_f["act_idx"]
        pos = torch.where(act_idx == region_u)[0]
        if pos.numel() == 0:
            return torch.zeros_like(h_l)
        up = int(pos[0].item())
        cm_u = self.comp_mask[region_u].float()
        c_tu = C[task_idx, layer_idx, region_u] * cm_u
        f_u = out_f["f_sp"][:, :, up, :]  # [B, K_tok, q_max]
        D_u = out_f["D_eff_act"][up]  # [768, q_max]
        return torch.einsum("bkq,q,dq->bkd", f_u, c_tu, D_u)

    def compute_local_loss_gram(
        self,
        layer_idx: int,
        h_l: torch.Tensor,
        f_sp_l: torch.Tensor,
        D_eff_act: torch.Tensor,
        z_pts_l: torch.Tensor,
        p_pts_l: torch.Tensor,
        eta_l: torch.Tensor,
        act_mask_l: torch.Tensor,
        a_hard_l: torch.Tensor,
        scores_u_l: torch.Tensor,
        u_centers: torch.Tensor,
        router: GlobalHyperbolicRouter,
        W1_0_l: torch.Tensor,
        b1_0_l: torch.Tensor,
        act_dW1_l: torch.Tensor,
        act_db1_l: torch.Tensor,
        w0_eff_l: torch.Tensor,
        dw_eff_l: torch.Tensor,
        gelu_fn,
        n_samp_per_task: int = 16,
        k_cand: int = 8,
        mode: str = "ste",
        unconstrained_global: bool = False,
    ) -> torch.Tensor:
        """
        Exact rank-2 Gram-trace unbiased importance-sampled local reconstruction loss:
          sum_{t} E_{i ~ q_samp}[ (p_e(i)/q_samp(i)) * ||F_i - sum_{u in C_i} a^{ST}_{i,u} F_hat_{i,u}||^2 / eta_i^2 ] / T
        Never materializes [N_samp, N_tok, 768]!
        """
        device = h_l.device
        act_idx = torch.where(router.active_region_mask)[0]
        K_act = int(act_idx.numel())
        cm_act = self.comp_mask[act_idx]  # [K_act, q_max]
        active_comp_flat = torch.where(cm_act.reshape(-1))[0]
        M_true = int(active_comp_flat.numel())
        if M_true == 0:
            return h_l.sum() * 0.0

        N_tok = int(h_l.shape[0] * h_l.shape[1])
        h_flat = h_l.reshape(N_tok, 768)

        F_flat = f_sp_l.reshape(N_tok, K_act * self.q_max)[:, active_comp_flat]  # [N_tok, M_true]
        D_flat = D_eff_act.permute(1, 0, 2).reshape(768, K_act * self.q_max)[:, active_comp_flat]  # [768, M_true]
        G_l = (F_flat.t() @ F_flat) * (D_flat.t() @ D_flat)  # [M_true, M_true]

        # Map global region index u in [0..K_max-1] and component j to true index in [0..M_true]
        comp_to_true = torch.full((self.K_max, self.q_max), M_true, dtype=torch.long, device=device)
        true_local_map = torch.full((K_act * self.q_max,), M_true, dtype=torch.long, device=device)
        true_local_map[active_comp_flat] = torch.arange(M_true, device=device)
        comp_to_true[act_idx] = true_local_map.view(K_act, self.q_max)

        # Sample stratified across tasks (85% p_energy + 15% uniform)
        samp_t_list, samp_i_list, imp_w_list = [], [], []
        with torch.no_grad():
            for t in range(self.T):
                act_i = torch.where(act_mask_l[t])[0]
                if act_i.numel() == 0:
                    continue
                eta_i = eta_l[t, act_i]
                p_e = (eta_i * eta_i) / (eta_i * eta_i).sum().clamp_min(1e-12)
                q_s = 0.85 * p_e + 0.15 * (1.0 / float(act_i.numel()))
                pick = torch.multinomial(q_s, num_samples=min(n_samp_per_task, int(act_i.numel())), replacement=True)
                samp_t_list.append(torch.full_like(pick, t))
                samp_i_list.append(act_i[pick])
                w_imp = (p_e[pick] / q_s[pick]).clamp_max(20.0)
                w_imp = w_imp / w_imp.mean().clamp_min(1e-8)
                imp_w_list.append(w_imp)

        if not samp_t_list:
            return h_l.sum() * 0.0

        st = torch.cat(samp_t_list, dim=0)
        si = torch.cat(samp_i_list, dim=0)
        w_imp_all = torch.cat(imp_w_list, dim=0)
        N_s = int(st.numel())

        # True rank-2 factors X_i [N_s, N_tok, 2], V_i [N_s, 768, 2]
        with torch.no_grad():
            a0 = gelu_fn(F.linear(h_flat, W1_0_l[si], b1_0_l[si]))  # [N_tok, N_s]
            at = gelu_fn(F.linear(h_flat, W1_0_l[si] + act_dW1_l[st, si], b1_0_l[si] + act_db1_l[st, si]))
            X_s = torch.stack([at.t() - a0.t(), at.t()], dim=-1)  # [N_s, N_tok, 2]
            V_s = torch.stack([w0_eff_l[si], dw_eff_l[st, si]], dim=-1)  # [N_s, 768, 2]

        cand_idx, a_cand_st, _, _ = router.build_consistent_candidates(
            a_hard_l[st, si], scores_u_l[st, si], k_cand=k_cand, mode=mode, unconstrained_global=unconstrained_global
        )  # [N_s, m_cand]
        m_cand = cand_idx.shape[1]

        z_s = z_pts_l[st, si]
        p_s = p_pts_l[st, si]
        eta_s = eta_l[st, si]

        # c_{i, u} for consistent candidates ONLY ([N_s, m_cand, q_max])
        p_base = torch.einsum("nmqj,nj->nmq", self.M0[cand_idx], p_s)
        if self.geometry not in ("none", "random_partition"):
            u_c = u_centers[cand_idx].reshape(-1, self.geom_dim)
            z_e = z_s.unsqueeze(1).expand(N_s, m_cand, self.geom_dim).reshape(-1, self.geom_dim)
            v_iu = router.logmap_to_o(u_c, z_e).view(N_s, m_cand, self.geom_dim)
            g_v = 0.5 * torch.tanh(torch.einsum("nmgd,nmd->nmg", self.W_g[cand_idx], v_iu))
            c_cand = p_base + g_v * p_s.unsqueeze(1)
        else:
            c_cand = p_base

        cm_cand = self.comp_mask[cand_idx].float()
        w_cand = (a_cand_st * eta_s.unsqueeze(-1)).unsqueeze(-1) * c_cand * cm_cand  # [N_s, m_cand, q_max]
        w_flat = w_cand.reshape(N_s, m_cand * self.q_max)
        idx_flat = comp_to_true[cand_idx].reshape(N_s, m_cand * self.q_max)  # [N_s, S_c]

        # Term 1: tr((X^T X)(V^T V))
        XX = torch.bmm(X_s.transpose(1, 2), X_s)  # [N_s, 2, 2]
        VV = torch.bmm(V_s.transpose(1, 2), V_s)  # [N_s, 2, 2]
        term1 = (XX * VV).sum(dim=(-2, -1))

        # Scatter w_flat into dense [N_s, M_true] for collision-free GEMM backward (zero 2D fancy-index atomicAdd!)
        W_dense = torch.zeros((N_s, M_true + 1), dtype=w_flat.dtype, device=device)
        W_dense.scatter_add_(1, idx_flat, w_flat)
        W_act = W_dense[:, :M_true]  # [N_s, M_true]

        # Term 2: w^T G_l w
        term2 = ((W_act @ G_l) * W_act).sum(dim=-1)

        # Term 3: -2 sum_{r=0}^1 w^T ((F^T X_r) * (D^T V_r))
        FT_X = (F_flat.t() @ X_s.permute(1, 0, 2).reshape(N_tok, 2 * N_s)).view(M_true, N_s, 2)
        DT_V = (D_flat.t() @ V_s.permute(1, 0, 2).reshape(768, 2 * N_s)).view(M_true, N_s, 2)
        cross = (FT_X * DT_V).sum(dim=-1).t()  # [N_s, M_true]
        term3 = -2.0 * (W_act * cross).sum(dim=-1)

        mse_tok = (term1 + term2 + term3).clamp_min(0.0) / float(N_tok)
        rel_mse = mse_tok / (eta_s * eta_s + 1e-8)
        return (w_imp_all * rel_mse).mean()


def zero_dormant_and_sync(
    router: GlobalHyperbolicRouter,
    crosscoder: MultiComponentRWCrosscoder,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> None:
    """Zero dormant slots and reset Adam momentum on newly freed/dormant slots if needed."""
    crosscoder.sync_comp_mask(router.active_region_mask)
    if optimizer is not None:
        dormant_u = torch.where(~router.active_region_mask)[0].tolist()
        if dormant_u:
            reset_optimizer_slots(
                optimizer,
                [
                    (router.u_dir_raw, dormant_u),
                    (router.u_rad_raw, dormant_u),
                    (router.raw_rho, dormant_u),
                    (crosscoder.E_raw, dormant_u),
                    (crosscoder.D_raw, dormant_u),
                    (crosscoder.b_raw, dormant_u),
                    (crosscoder.M0, dormant_u),
                    (crosscoder.W_g, dormant_u),
                ],
            )
