import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

V50_DIR = "/root/autodl-tmp/mhron_v50"
if V50_DIR not in sys.path:
    sys.path.append(V50_DIR)

from lorentz_ops_v3 import lorentz_dist_sq, lorentz_exp_o, lorentz_radius, smooth_bound  # noqa: E402


class JumpReLUFn(torch.autograd.Function):
    """JumpReLU(u; theta) = u * I[u > theta] with Rajamanoharan et al. bandwidth-kernel STE."""

    @staticmethod
    def forward(ctx, u: torch.Tensor, log_theta: torch.Tensor, eps_j: float = 0.05) -> torch.Tensor:
        theta = torch.exp(log_theta)
        mask = (u > theta).to(u.dtype)
        ctx.save_for_backward(u, theta, mask)
        ctx.eps_j = float(eps_j)
        return u * mask

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        u, theta, mask = ctx.saved_tensors
        eps_j = ctx.eps_j
        grad_u = grad_out * mask
        rect = ((u - theta).abs() < (0.5 * eps_j)).to(u.dtype) / eps_j
        reduce_dims = tuple(range(u.ndim - 1))
        grad_log_theta = -(grad_out * theta * theta * rect).sum(dim=reduce_dims)
        return grad_u, grad_log_theta, None


class StepL0Fn(torch.autograd.Function):
    """Differentiable L0 indicator I[u > theta] updating ONLY log_theta via bandwidth-kernel STE."""

    @staticmethod
    def forward(ctx, u: torch.Tensor, log_theta: torch.Tensor, eps_j: float = 0.05) -> torch.Tensor:
        theta = torch.exp(log_theta)
        ctx.save_for_backward(u, theta)
        ctx.eps_j = float(eps_j)
        return (u > theta).to(u.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        u, theta = ctx.saved_tensors
        eps_j = ctx.eps_j
        rect = ((u - theta).abs() < (0.5 * eps_j)).to(u.dtype) / eps_j
        reduce_dims = tuple(range(u.ndim - 1))
        grad_log_theta = -(grad_out * theta * rect).sum(dim=reduce_dims)
        return None, grad_log_theta, None


class Entmax15Fn(torch.autograd.Function):
    """
    NaN-free exact 1.5-entmax along dim=-1:
      - Forward computed under no_grad via exact sorting threshold
      - Backward uses exact analytical Peters et al. (2019) Jacobian:
          s = sqrt(p),  dL/dz = s * (dL/dp - <s, dL/dp> / sum(s))
        Zero sqrt(0) or sort backward singularity!
    """

    @staticmethod
    def forward(ctx, z: torch.Tensor) -> torch.Tensor:
        orig_dtype = z.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        z_f = z.detach().to(work_dtype)
        n = z_f.shape[-1]
        z_max = z_f.max(dim=-1, keepdim=True).values
        z_shift = z_f - z_max
        z_sorted, _ = torch.sort(z_shift, dim=-1, descending=True)

        k = torch.arange(1, n + 1, device=z_f.device, dtype=work_dtype)
        z_cumsum = torch.cumsum(z_sorted, dim=-1)
        z2_cumsum = torch.cumsum(z_sorted * z_sorted, dim=-1)
        mean_k = z_cumsum / k
        var_k = (z2_cumsum / k - mean_k * mean_k).clamp_min(0.0)
        disc = (4.0 / k - var_k).clamp_min(0.0)
        tau_k = mean_k - torch.sqrt(disc)

        support = (4.0 / k - var_k >= -1e-7) & (z_sorted > tau_k)
        support[..., 0] = True
        k_star_idx = support.sum(dim=-1, keepdim=True).clamp(min=1, max=n) - 1
        tau_star = torch.gather(tau_k, -1, k_star_idx)

        out = F.relu((z_shift - tau_star) * 0.5)
        out = out * out
        p = (out / out.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(orig_dtype)
        ctx.save_for_backward(p)
        return p

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (p,) = ctx.saved_tensors
        work_dtype = torch.float64 if grad_out.dtype == torch.float64 else torch.float32
        p_w = p.to(work_dtype)
        g_w = grad_out.to(work_dtype)
        s = torch.sqrt(p_w.clamp_min(0.0))
        gp = s * g_w
        dot = gp.sum(dim=-1, keepdim=True)
        denom = s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        grad_z = s * (g_w - dot / denom)
        return grad_z.to(grad_out.dtype)


def pairwise_lorentz_dist_sq(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """
    Cancellation-free pairwise squared geodesic distance d_H^2(p_s[i], q_s[j]) on L_1^d
    computed cleanly via [N, M] GEMM without materializing [N, M, d].
    """
    p = p_s.float()
    q = q_s.float()
    rp_sq = (p * p).sum(dim=-1)
    rq_sq = (q * q).sum(dim=-1)
    dot = torch.matmul(p, q.T)

    thresh_sq = math.sinh(0.25) ** 2
    both_far = (rp_sq[:, None] >= thresh_sq) & (rq_sq[None, :] >= thresh_sq)

    sp = torch.sqrt(rp_sq.clamp_min(1e-12))
    sq = torch.sqrt(rq_sq.clamp_min(1e-12))
    r_p = torch.arcsinh(sp)
    r_q = torch.arcsinh(sq)
    cos_nu = (dot / (sp[:, None] * sq[None, :]).clamp_min(1e-12)).clamp(-1.0, 1.0)
    x_far = (torch.sinh(0.5 * (r_p[:, None] - r_q[None, :])) ** 2) + 0.5 * sp[:, None] * sq[None, :] * (1.0 - cos_nu).clamp_min(0.0)

    p0 = torch.sqrt(1.0 + rp_sq)
    q0 = torch.sqrt(1.0 + rq_sq)
    delta_0 = (rp_sq[:, None] - rq_sq[None, :]) / (p0[:, None] + q0[None, :])
    diff_s_sq = (rp_sq[:, None] + rq_sq[None, :] - 2.0 * dot).clamp_min(0.0)
    x_near = 0.25 * (diff_s_sq - delta_0 * delta_0).clamp_min(0.0)

    x = torch.where(both_far, x_far, x_near)
    small = x < 1e-6
    x_safe = torch.where(small, torch.ones_like(x), x)
    taylor = 4.0 * x * (1.0 - x / 3.0 + (8.0 / 45.0) * x * x)
    exact = 4.0 * (torch.arcsinh(torch.sqrt(x_safe)) ** 2)
    return torch.where(small, taylor, exact)


class StructuredLinearTransportFn(torch.autograd.Function):
    """
    Structured local linear approximation operator across all 197 tokens and 12 attention heads,
    holding at most one [K_dst, K_src] matrix in GPU memory at a time.
    """

    @staticmethod
    def forward(
        ctx,
        A_l: torch.Tensor,
        s_src: torch.Tensor,
        s_ln1_3d: torch.Tensor,
        attn_w: torch.Tensor,
        std_ln2_inv: torch.Tensor,
        e_hat_dst: torch.Tensor,
        d_src: torch.Tensor,
        d_attn_h: torch.Tensor,
    ) -> torch.Tensor:
        A_f = A_l.float()
        s_bf = s_src.to(torch.bfloat16)
        s_ln1_bf = s_ln1_3d.to(torch.bfloat16)
        aw_bf = attn_w.to(torch.bfloat16)
        inv2_f = std_ln2_inv.float()
        e_bf = e_hat_dst.to(torch.bfloat16)
        d_bf = d_src.to(torch.bfloat16)
        da_bf = d_attn_h.to(torch.bfloat16)

        N_flat, K_src = s_bf.shape
        n_heads = aw_bf.shape[1]

        G0 = torch.matmul(e_bf, d_bf.T).float()
        Y = torch.matmul(s_bf, (A_f * G0).to(torch.bfloat16).T).float()
        del G0

        for h in range(n_heads):
            S_h = torch.bmm(aw_bf[:, h], s_ln1_bf).reshape(N_flat, K_src)
            G_h = torch.matmul(e_bf, da_bf[h].T).float()
            Y.add_(torch.matmul(S_h, (A_f * G_h).to(torch.bfloat16).T).float())
            del S_h, G_h

        Y = Y * inv2_f
        ctx.save_for_backward(s_src, s_ln1_3d, attn_w, std_ln2_inv, e_hat_dst, d_src, d_attn_h)
        ctx.n_heads = n_heads
        return Y

    @staticmethod
    def backward(ctx, grad_Y: torch.Tensor):
        s_src, s_ln1_3d, attn_w, std_ln2_inv, e_hat_dst, d_src, d_attn_h = ctx.saved_tensors
        gY_bf = (grad_Y.float() * std_ln2_inv.float()).to(torch.bfloat16)
        s_bf = s_src.to(torch.bfloat16)
        s_ln1_bf = s_ln1_3d.to(torch.bfloat16)
        aw_bf = attn_w.to(torch.bfloat16)
        e_bf = e_hat_dst.to(torch.bfloat16)
        d_bf = d_src.to(torch.bfloat16)
        da_bf = d_attn_h.to(torch.bfloat16)
        N_flat, K_src = s_bf.shape

        G0 = torch.matmul(e_bf, d_bf.T).float()
        grad_A = torch.matmul(gY_bf.T, s_bf).float() * G0
        del G0

        for h in range(ctx.n_heads):
            S_h = torch.bmm(aw_bf[:, h], s_ln1_bf).reshape(N_flat, K_src)
            G_h = torch.matmul(e_bf, da_bf[h].T).float()
            grad_A.add_(torch.matmul(gY_bf.T, S_h).float() * G_h)
            del S_h, G_h

        return grad_A, None, None, None, None, None, None, None


class LayerSharedRWDict(nn.Module):
    """
    Per-layer Shared JumpReLU RW Dictionary:
      - e_raw [K, 768] (unit-normalized e_{l,k})
      - d_raw [K, 768] (unit-normalized signed D_{l,k} -- preserves raw direction polarity)
      - b_enc [K], log_theta [K]
      - c [T, K] (Level 3 signed task usage; NEVER fed into geometry or updated by L_org)
      - beta_dec [T, 768]
    """

    def __init__(
        self,
        K: int = 3072,
        n_tasks: int = 3,
        d_model: int = 768,
        eps_j: float = 0.05,
        init_theta: float = 0.10,
        init_c: float = 0.05,
    ):
        super().__init__()
        self.n_tasks = n_tasks
        self.d_model = d_model
        self.eps_j = float(eps_j)

        self.e_raw = nn.Parameter(F.normalize(torch.randn(K, d_model), dim=-1))
        self.d_raw = nn.Parameter(F.normalize(torch.randn(K, d_model), dim=-1))
        self.b_enc = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.log_theta = nn.Parameter(torch.full((K,), math.log(init_theta), dtype=torch.float32))
        self.c = nn.Parameter(torch.full((n_tasks, K), init_c, dtype=torch.float32))
        self.beta_dec = nn.Parameter(torch.zeros(n_tasks, d_model, dtype=torch.float32))
        self.register_buffer("h_mean", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer("h_rms", torch.tensor(1.0, dtype=torch.float32))

    @property
    def K(self) -> int:
        return int(self.e_raw.shape[0])

    @torch.no_grad()
    def init_from_native_experts(
        self,
        W1_0: torch.Tensor,
        b1_0: torch.Tensor,
        dW1_t: torch.Tensor,
        db1_t: torch.Tensor,
        W2_0: torch.Tensor,
        dW2_t: torch.Tensor,
        ls2_w: torch.Tensor,
        dc_mean: torch.Tensor,
        h_mean: torch.Tensor,
        h_rms: Optional[torch.Tensor] = None,
        init_k: int = 9216,
    ):
        T = dW1_t.shape[0]
        self.h_mean.copy_(h_mean.float())
        if h_rms is not None:
            self.h_rms.copy_(h_rms.float().clamp_min(1e-6))
        else:
            self.h_rms.fill_(1.0)
        s_rms = self.h_rms.clamp_min(1e-6)
        per_t = init_k // T
        rem = init_k - per_t * T
        e_list, b_list, d_list = [], [], []
        for t in range(T):
            n_pick = min(per_t + (1 if t < rem else 0), int(dW1_t[t].shape[0]))
            r_t = (W1_0 + dW1_t[t]).float()
            b_t = (b1_0 + db1_t[t]).float()
            w_t = ((W2_0 + dW2_t[t]).T * ls2_w.unsqueeze(0)).float()
            score = dW1_t[t].norm(dim=-1) * w_t.norm(dim=-1) + (dW2_t[t].T * ls2_w.unsqueeze(0)).norm(dim=-1)
            top_i = torch.topk(score, k=n_pick, largest=True).indices
            r_sel = r_t[top_i]
            b_sel = b_t[top_i]
            r_norm = r_sel.norm(dim=-1).clamp_min(1e-8)
            e_list.append(r_sel / r_norm.unsqueeze(-1))
            b_list.append((b_sel + (r_sel * self.h_mean.unsqueeze(0)).sum(dim=-1)) / (r_norm * s_rms))
            d_list.append(F.normalize(w_t[top_i], dim=-1, eps=1e-8))
        self.e_raw.data.copy_(torch.cat(e_list, dim=0))
        self.b_enc.data.copy_(torch.cat(b_list, dim=0))
        self.d_raw.data.copy_(torch.cat(d_list, dim=0))
        self.log_theta.data.fill_(math.log(0.05))
        self.beta_dec.data.copy_(dc_mean.float())

    @torch.no_grad()
    def project_unit_norms_and_clamp_(self):
        self.e_raw.data.copy_(F.normalize(self.e_raw.data, dim=-1, eps=1e-8))
        self.d_raw.data.copy_(F.normalize(self.d_raw.data, dim=-1, eps=1e-8))
        self.log_theta.data.clamp_(-6.9, 4.0)

    def forward(self, h_ln2: torch.Tensor) -> Dict[str, torch.Tensor]:
        """h_ln2: [T, N_tok, 768] -> dF_hat, a, l0, e, d, u."""
        e = F.normalize(self.e_raw, dim=-1, eps=1e-8)
        d = F.normalize(self.d_raw, dim=-1, eps=1e-8)
        h_f = (h_ln2.float() - self.h_mean) / self.h_rms.clamp_min(1e-6)
        u = torch.matmul(h_f, e.T) + self.b_enc.view(1, 1, -1)
        a = JumpReLUFn.apply(u, self.log_theta, self.eps_j)
        l0 = StepL0Fn.apply(u, self.log_theta, self.eps_j)
        ca = a * self.c[:, None, :]
        dF_hat = torch.matmul(ca, d) + self.beta_dec[:, None, :]
        return {"dF_hat": dF_hat, "a": a, "l0": l0, "e": e, "d": d, "u": u}

    def encode_activations_for_fp(
        self,
        h_layer: torch.Tensor,
        atom_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiably compute Level-1 RW Read activations A_sub [B_a, M] and signed Write D_sub [B_a, 768]
        over cross-domain probe h_layer [T, N, 197, 768] (or [T, N_tok, 768]).
        Strictly independent of c_{t,l,k} and beta_{t,l}.
        """
        if atom_idx is None:
            e_sub = F.normalize(self.e_raw, dim=-1, eps=1e-8)
            d_sub = F.normalize(self.d_raw, dim=-1, eps=1e-8)
            b_sub = self.b_enc
            lt_sub = self.log_theta
        else:
            e_sub = F.normalize(self.e_raw[atom_idx], dim=-1, eps=1e-8)
            d_sub = F.normalize(self.d_raw[atom_idx], dim=-1, eps=1e-8)
            b_sub = self.b_enc[atom_idx]
            lt_sub = self.log_theta[atom_idx]

        T = h_layer.shape[0]
        h_flat = (h_layer.reshape(T, -1, self.d_model).float() - self.h_mean) / self.h_rms.clamp_min(1e-6)
        u = torch.matmul(h_flat, e_sub.T) + b_sub.view(1, 1, -1)  # [T, N*197, B_a]
        a = JumpReLUFn.apply(u, lt_sub, self.eps_j)              # [T, N*197, B_a]
        a_atoms = a.reshape(-1, e_sub.shape[0]).T.contiguous()    # [B_a, M]
        return a_atoms, d_sub

    @torch.no_grad()
    def _calibrate_quantile_bias(
        self,
        e_new: torch.Tensor,
        h_ref: torch.Tensor,
        target_quantile: float = 0.96,
        target_theta: float = 0.05,
    ) -> torch.Tensor:
        device = self.e_raw.device
        s_rms = self.h_rms.clamp_min(1e-6)
        h_ref_n = (h_ref.reshape(-1, self.d_model).float().to(device) - self.h_mean) / s_rms
        if h_ref_n.shape[0] > 4096:
            step_s = max(1, h_ref_n.shape[0] // 4096)
            h_ref_n = h_ref_n[::step_s][:4096]
        q_parts = []
        for k0 in range(0, e_new.shape[0], 512):
            proj = torch.matmul(h_ref_n, e_new[k0 : k0 + 512].T)
            q_parts.append(torch.quantile(proj, float(target_quantile), dim=0))
        q_val = torch.cat(q_parts, dim=0)
        return float(target_theta) - q_val

    @torch.no_grad()
    def append_residual_atoms(
        self,
        h_sel: torch.Tensor,
        r_sel: torch.Tensor,
        h_ref: Optional[torch.Tensor] = None,
        init_c: float = 0.005,
        target_quantile: float = 0.96,
    ):
        device = self.e_raw.device
        s_rms = self.h_rms.clamp_min(1e-6)
        hc = (h_sel.float().to(device) - self.h_mean) / s_rms
        r_sel = r_sel.float().to(device)
        n_add = int(hc.shape[0])
        e_new = F.normalize(hc, dim=-1, eps=1e-8)
        d_new = F.normalize(r_sel, dim=-1, eps=1e-8)
        ref_toks = h_sel if h_ref is None else h_ref
        b_new = self._calibrate_quantile_bias(e_new, ref_toks, target_quantile=target_quantile, target_theta=0.05)
        log_theta_new = torch.full((n_add,), math.log(0.05), device=device, dtype=torch.float32)
        c_new = torch.full((self.n_tasks, n_add), init_c, device=device, dtype=torch.float32)

        self.e_raw = nn.Parameter(torch.cat([self.e_raw.data, e_new], dim=0))
        self.d_raw = nn.Parameter(torch.cat([self.d_raw.data, d_new], dim=0))
        self.b_enc = nn.Parameter(torch.cat([self.b_enc.data, b_new], dim=0))
        self.log_theta = nn.Parameter(torch.cat([self.log_theta.data, log_theta_new], dim=0))
        self.c = nn.Parameter(torch.cat([self.c.data, c_new], dim=1))

    @torch.no_grad()
    def reseed_dead_atoms(
        self,
        dead_mask: torch.Tensor,
        h_res: torch.Tensor,
        r_res: torch.Tensor,
        h_ref: Optional[torch.Tensor] = None,
        max_reseed_frac: float = 0.10,
        init_c: float = 0.005,
        target_quantile: float = 0.96,
    ) -> torch.Tensor:
        n_dead = int(dead_mask.sum().item())
        cap = max(1, int(max_reseed_frac * self.K))
        n_use = min(n_dead, int(h_res.shape[0]), cap)
        if n_use <= 0:
            return torch.empty(0, dtype=torch.long, device=self.e_raw.device)
        device = self.e_raw.device
        s_rms = self.h_rms.clamp_min(1e-6)
        dead_idx = torch.where(dead_mask)[0][:n_use]
        hc = (h_res[:n_use].float().to(device) - self.h_mean) / s_rms
        r_s = r_res[:n_use].float().to(device)
        e_n = F.normalize(hc, dim=-1, eps=1e-8)
        d_n = F.normalize(r_s, dim=-1, eps=1e-8)
        ref_toks = h_res if h_ref is None else h_ref
        b_n = self._calibrate_quantile_bias(e_n, ref_toks, target_quantile=target_quantile, target_theta=0.05)
        self.e_raw.data[dead_idx] = e_n
        self.d_raw.data[dead_idx] = d_n
        self.b_enc.data[dead_idx] = b_n
        self.log_theta.data[dead_idx] = math.log(0.05)
        self.c.data[:, dead_idx] = init_c
        return dead_idx


class RWSetEncoder(nn.Module):
    """
    Shared DeepSets RW Set Encoder across all layers and tasks (ZERO Task-ID, ZERO Layer-ID, ZERO c_{t,i}):
      r_{i,m} = psi_theta(h_m, a_{i,m}, a_{i,m} * D_i, e_p[m])
      u_i = rho_theta(mean_m r_{i,m}) in R^{512}
      v_i = 0.5 * (to_tangent(u_i(+D_i)) + to_tangent(u_i(-D_i))) in R^{64}
      z_i = Exp_o(smooth_bound(v_i, r_max=6.0)) in L_1^{64}

    Factorized across inner width 256 before averaging over M contexts (mathematically exact vs naive cat),
    with a single global fixed scale buffer kappa_G calibrated once from training probe medians.
    """

    def __init__(
        self,
        d_model: int = 768,
        pos_dim: int = 64,
        psi_hidden: int = 256,
        desc_dim: int = 512,
        geom_dim: int = 64,
        r_max: float = 6.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pos_dim = pos_dim
        self.psi_hidden = psi_hidden
        self.desc_dim = desc_dim
        self.geom_dim = geom_dim
        self.r_max = float(r_max)

        self.w_h = nn.Linear(d_model, psi_hidden, bias=True)
        self.w_p = nn.Linear(pos_dim, psi_hidden, bias=False)
        self.w_a = nn.Parameter(torch.randn(psi_hidden) * 0.02)
        self.w_y = nn.Linear(d_model, psi_hidden, bias=False)
        self.ln_in = nn.LayerNorm(psi_hidden)

        self.w_psi2 = nn.Linear(psi_hidden, desc_dim)
        self.rho = nn.Sequential(
            nn.LayerNorm(desc_dim),
            nn.GELU(),
            nn.Linear(desc_dim, desc_dim),
            nn.LayerNorm(desc_dim),
            nn.GELU(),
        )
        self.to_tangent = nn.Linear(desc_dim, geom_dim)
        with torch.no_grad():
            self.to_tangent.weight.mul_(0.05)
            self.to_tangent.bias.zero_()

        self.register_buffer("kappa_G", torch.tensor(1.0, dtype=torch.float32))

    def _chunk_sum(self, g_c: torch.Tensor, a_c: torch.Tensor, m_pos: torch.Tensor, m_neg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_pos = g_c.unsqueeze(0) + a_c.unsqueeze(-1) * m_pos.unsqueeze(1)
        z_neg = g_c.unsqueeze(0) + a_c.unsqueeze(-1) * m_neg.unsqueeze(1)
        sum_pos = F.gelu(self.ln_in(z_pos)).sum(dim=1)
        sum_neg = F.gelu(self.ln_in(z_neg)).sum(dim=1)
        return sum_pos, sum_neg

    def encode_layer_atoms(
        self,
        h_ctx: torch.Tensor,
        e_p_ctx: torch.Tensor,
        a_atoms: torch.Tensor,
        d_atoms: torch.Tensor,
        chunk_c: int = 1182,
        use_ckpt: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
          h_ctx:   [M, 768]
          e_p_ctx: [M, 64]
          a_atoms: [B_a, M]
          d_atoms: [B_a, 768]
        Returns:
          z:       [B_a, 64] spatial Lorentz coords on L_1^64
          u_512:   [B_a, 512] polarity-averaged learned RW description
        """
        M = int(h_ctx.shape[0])
        B_a = int(a_atoms.shape[0])
        g_ctx = self.w_h(h_ctx.float()) + self.w_p(e_p_ctx.float())     # [M, 256]
        wy_d = self.w_y(d_atoms.float())                                 # [B_a, 256]
        m_pos = self.w_a.unsqueeze(0) + wy_d
        m_neg = self.w_a.unsqueeze(0) - wy_d
        a_f = a_atoms.float()

        acc_pos = torch.zeros(B_a, self.psi_hidden, device=a_f.device, dtype=torch.float32)
        acc_neg = torch.zeros(B_a, self.psi_hidden, device=a_f.device, dtype=torch.float32)
        for c0 in range(0, M, chunk_c):
            c1 = min(M, c0 + chunk_c)
            if use_ckpt and self.training:
                sp, sn = checkpoint(self._chunk_sum, g_ctx[c0:c1], a_f[:, c0:c1], m_pos, m_neg, use_reentrant=False)
            else:
                sp, sn = self._chunk_sum(g_ctx[c0:c1], a_f[:, c0:c1], m_pos, m_neg)
            acc_pos = acc_pos + sp
            acc_neg = acc_neg + sn

        mean_pos = acc_pos / float(M)
        mean_neg = acc_neg / float(M)
        u_pos = self.rho(self.w_psi2(mean_pos))
        u_neg = self.rho(self.w_psi2(mean_neg))
        u_512 = 0.5 * (u_pos + u_neg)
        v = 0.5 * (self.to_tangent(u_pos) + self.to_tangent(u_neg))
        z = lorentz_exp_o(smooth_bound(v, eta_max=self.r_max))
        return z, u_512

    def forward_naive_reference(
        self,
        h_ctx: torch.Tensor,
        e_p_ctx: torch.Tensor,
        a_atoms: torch.Tensor,
        d_atoms: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unfactorized explicit SetEncoder reference for unit-test exact equivalence verification."""
        B_a, M = a_atoms.shape
        h_b = h_ctx.float().unsqueeze(0).expand(B_a, M, self.d_model)
        ep_b = e_p_ctx.float().unsqueeze(0).expand(B_a, M, self.pos_dim)
        a_f = a_atoms.float()
        d_f = d_atoms.float()

        def _half(sign: float) -> torch.Tensor:
            y_b = (a_f.unsqueeze(-1) * (sign * d_f).unsqueeze(1))
            lin = self.w_h(h_b) + self.w_p(ep_b) + a_f.unsqueeze(-1) * self.w_a.view(1, 1, -1) + self.w_y(y_b)
            pooled = self.w_psi2(F.gelu(self.ln_in(lin))).mean(dim=1)
            return self.rho(pooled)

        u_pos = _half(+1.0)
        u_neg = _half(-1.0)
        u_512 = 0.5 * (u_pos + u_neg)
        v = 0.5 * (self.to_tangent(u_pos) + self.to_tangent(u_neg))
        return lorentz_exp_o(smooth_bound(v, eta_max=self.r_max)), u_512


@torch.no_grad()
def compute_proj_angular_dist(
    a_atoms: torch.Tensor,
    d_atoms: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Canonical polarity-invariant projective angular distance on unit-sphere RW tensor space:
      rho_func(i, j) = cos(vec A_i, vec A_j) * |cos(D_i, D_j)| = |cos(vec Y_i, vec Y_j)|
      d_func(i, j) = (2 / pi) * arccos(rho_func(i, j)) in [0, 1]
    Also returns exact signed write relation s^W_{ij} in {-1, +1} without altering D_i.
    """
    a_n = F.normalize(a_atoms.float(), dim=-1, eps=1e-8)
    d_n = F.normalize(d_atoms.float(), dim=-1, eps=1e-8)
    cos_a = (a_n @ a_n.T).clamp(0.0, 1.0)
    dot_d = (d_n @ d_n.T).clamp(-1.0, 1.0)
    rho = (cos_a * dot_d.abs()).clamp(0.0, 1.0 - 1e-7)
    d_func = (2.0 / math.pi) * torch.acos(rho)
    d_func.fill_diagonal_(0.0)
    s_w = torch.where(dot_d >= 0.0, 1.0, -1.0)
    return d_func, rho, s_w


class LorentzCrossLayerFlow(nn.Module):
    """
    Minimalist Lorentz-64D Cross-Layer Attention:
      - NO F_Q / F_K projection nets
      - NO per-atom gamma_j (ONLY 21 layer scalars: tau_l, gamma_l, s_null_l)
      - Exact NaN-free Entmax15Fn + empty slot null
      - NO Shadow Cone or radial priors
    """

    def __init__(self, n_transitions: int = 7):
        super().__init__()
        self.n_transitions = n_transitions
        self.tau_raw = nn.Parameter(torch.full((n_transitions,), math.log(math.exp(1.0 - 0.05) - 1.0)))
        self.gamma_raw = nn.Parameter(torch.full((n_transitions,), math.log(math.exp(1.0) - 1.0)))
        self.s_null = nn.Parameter(torch.full((n_transitions,), -1.5))

    def compute_attention(self, z_src: torch.Tensor, z_dst: torch.Tensor, l: int) -> Tuple[torch.Tensor, torch.Tensor]:
        d_sq = pairwise_lorentz_dist_sq(z_dst, z_src)
        tau = F.softplus(self.tau_raw[l]) + 1e-4
        gamma = F.softplus(self.gamma_raw[l])
        null_col = self.s_null[l].view(1, 1).expand(z_dst.shape[0], 1)
        logits = torch.cat([-d_sq / tau, null_col], dim=-1)
        pi = Entmax15Fn.apply(logits)
        return gamma * pi[:, :-1], pi[:, -1]
