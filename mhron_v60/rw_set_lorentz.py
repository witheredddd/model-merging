import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mhron60_common import lorentz_dist_sq, lorentz_exp_o


def native_gelu(u: torch.Tensor) -> torch.Tensor:
    """Exact CLIP QuickGELU activation: u * sigmoid(1.702 * u)."""
    return u * torch.sigmoid(1.702 * u)


def native_gelu_prime(u: torch.Tensor) -> torch.Tensor:
    """Exact analytical derivative of CLIP QuickGELU."""
    s = torch.sigmoid(1.702 * u)
    return s * (1.0 + 1.702 * u * (1.0 - s))


class JumpGELUFn(torch.autograd.Function):
    """JumpGELU(u; theta) = QuickGELU(u) * I[u > theta] with bandwidth-kernel STE."""

    @staticmethod
    def forward(ctx, u: torch.Tensor, theta: torch.Tensor, eps_j: float = 0.10) -> torch.Tensor:
        mask = (u > theta).to(u.dtype)
        ctx.save_for_backward(u, theta, mask)
        ctx.eps_j = float(eps_j)
        return native_gelu(u) * mask

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        u, theta, mask = ctx.saved_tensors
        eps_j = ctx.eps_j
        grad_u = grad_out * native_gelu_prime(u) * mask
        rect = ((u - theta).abs() < (0.5 * eps_j)).to(u.dtype) / eps_j
        reduce_dims = tuple(range(u.ndim - 1))
        grad_theta = -(grad_out * native_gelu(theta) * rect).sum(dim=reduce_dims)
        return grad_u, grad_theta, None


class StepL0GateFn(torch.autograd.Function):
    """Differentiable L0 indicator I[u > theta] updating ONLY theta via bandwidth-kernel STE."""

    @staticmethod
    def forward(ctx, u: torch.Tensor, theta: torch.Tensor, eps_j: float = 0.10) -> torch.Tensor:
        ctx.save_for_backward(u, theta)
        ctx.eps_j = float(eps_j)
        return (u > theta).to(u.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        u, theta = ctx.saved_tensors
        eps_j = ctx.eps_j
        rect = ((u - theta).abs() < (0.5 * eps_j)).to(u.dtype) / eps_j
        reduce_dims = tuple(range(u.ndim - 1))
        grad_theta = -(grad_out * rect).sum(dim=reduce_dims)
        return None, grad_theta, None


class Entmax15Fn(torch.autograd.Function):
    """
    NaN-free exact 1.5-entmax along dim=-1:
      - Forward computed under no_grad via exact sorting threshold
      - Backward uses exact analytical Peters et al. (2019) Jacobian:
          s = sqrt(p),  dL/dz = s * (dL/dp - <s, dL/dp> / sum(s))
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


def smooth_tangent_cap(v: torch.Tensor, r_max: float = 6.0) -> torch.Tensor:
    """Smooth cancellation-free tangent norm cap: r_max * tanh(||v||/r_max) * v / ||v||."""
    v_sq = (v * v).sum(dim=-1, keepdim=True)
    s_sq = v_sq / (r_max * r_max)
    small = s_sq < 1e-6
    s_safe = torch.sqrt(torch.where(small, torch.ones_like(s_sq), s_sq))
    taylor = 1.0 - s_sq / 3.0 + (2.0 / 15.0) * (s_sq * s_sq)
    exact = torch.tanh(s_safe) / s_safe
    scale = torch.where(small, taylor, exact)
    return v * scale


def pairwise_lorentz_chi2_quarter(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """Cancellation-free pairwise x = sinh^2(d_H(p, q) / 2) = 0.25 * (-2 - 2<p, q>_L) in FP32."""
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
    return torch.where(both_far, x_far, x_near)


def pairwise_squared_lorentzian(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """
    Smooth, arccosh-free Squared Lorentzian Distance:
      d_L^2(p, q) = -2 - 2<p, q>_L = 4 * sinh^2(d_H(p, q) / 2) >= 0 (FP32).
    """
    return 4.0 * pairwise_lorentz_chi2_quarter(p_s, q_s)


def pairwise_lorentz_dist_sq(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """Cancellation-free pairwise squared geodesic distance d_H^2(p_s[i], q_s[j]) on L_1^d (FP32)."""
    x = pairwise_lorentz_chi2_quarter(p_s, q_s)
    small = x < 1e-6
    x_safe = torch.where(small, torch.ones_like(x), x)
    taylor = 4.0 * x * (1.0 - x / 3.0 + (8.0 / 45.0) * x * x)
    exact = 4.0 * (torch.arcsinh(torch.sqrt(x_safe)) ** 2)
    return torch.where(small, taylor, exact)


def pairwise_multihead_lorentz_dist_sq(p_h: torch.Tensor, q_h: torch.Tensor) -> torch.Tensor:
    """Geodesic squared distance on product manifold (L_1^{16})^H: mean_h d_H^2(p[:, h], q[:, h])."""
    with torch.amp.autocast(device_type=p_h.device.type, enabled=False):
        H = int(p_h.shape[1])
        acc = pairwise_lorentz_dist_sq(p_h[:, 0], q_h[:, 0])
        for h in range(1, H):
            acc = acc + pairwise_lorentz_dist_sq(p_h[:, h], q_h[:, h])
        return acc / float(H)


def pairwise_multihead_squared_lorentzian(
    q_dst_h: torch.Tensor,
    k_src_h: torch.Tensor,
    head_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weighted multi-head Squared Lorentzian Distance d_L^2(q, k) = -2 - 2<q, k>_L (no arccosh, FP32)."""
    with torch.amp.autocast(device_type=q_dst_h.device.type, enabled=False):
        H = int(q_dst_h.shape[1])
        if head_weights is None:
            w = torch.full((H,), 1.0 / float(H), device=q_dst_h.device, dtype=torch.float32)
        else:
            w = head_weights.float()
        acc = w[0] * pairwise_squared_lorentzian(q_dst_h[:, 0], k_src_h[:, 0])
        for h in range(1, H):
            acc = acc + w[h] * pairwise_squared_lorentzian(q_dst_h[:, h], k_src_h[:, h])
        return acc


def batched_multihead_lorentz_dist(z_q: torch.Tensor, z_cand: torch.Tensor) -> torch.Tensor:
    """
    Elementwise multi-head geodesic distance d_H(z_q[b], z_cand[b, m]) on (L_1^{16})^H in strict FP32:
      z_q:    [B, H, D]
      z_cand: [B, M, H, D]
    Returns [B, M].
    """
    with torch.amp.autocast(device_type=z_q.device.type, enabled=False):
        dsq = lorentz_dist_sq(z_q.float().unsqueeze(1), z_cand.float()).mean(dim=-1)
        return torch.sqrt(dsq.clamp_min(0.0) + 1e-6)


class StructuredLinearTransportFn(torch.autograd.Function):
    """
    Structured local linear approximation operator across all 197 tokens and 12 attention heads,
    holding at most one [K_dst, K_src] matrix in GPU memory at a time.

    Gradient coupling boundary:
      backward() returns grad_A ONLY (other inputs return None). Thus L_flow provides live
      differentiable addressing gradients L_flow -> A -> Q/K -> z -> RW, while the linear
      transport bases (e_hat_dst, d_src, d_attn_h) are refreshed from live RW each step without
      backpropagating through payload bases.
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
    Fixed-Capacity Per-Layer Shared Native-Aligned JumpGELU RW Dictionary (NO adaptive growth):
      - e_raw [K, 768] (unit-normalized Read direction e_{l,k})
      - log_g [K] (log Read scale g = exp(log_g) in [0.05, 16.0])
      - d_raw [K, 768] (unit-normalized signed Write direction D_{l,k})
      - b_enc [K], theta [K] (unconstrained threshold in [-3.5, 4.0])
      - c [T, K] (Level 3 signed task usage; NEVER fed into geometry or updated by L_org)
      - beta_dec [T, 768]
    """

    def __init__(
        self,
        K: int = 9216,
        n_tasks: int = 3,
        d_model: int = 768,
        eps_j: float = 0.10,
        eps_c: float = 1e-4,
        init_theta: float = -3.0,
        init_c: float = 0.01,
    ):
        super().__init__()
        self.n_tasks = n_tasks
        self.d_model = d_model
        self.eps_j = float(eps_j)
        self.eps_c = float(eps_c)

        self.e_raw = nn.Parameter(F.normalize(torch.randn(K, d_model), dim=-1))
        self.log_g = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.d_raw = nn.Parameter(F.normalize(torch.randn(K, d_model), dim=-1))
        self.b_enc = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.theta = nn.Parameter(torch.full((K,), float(init_theta), dtype=torch.float32))
        self.c = nn.Parameter(torch.full((n_tasks, K), float(init_c), dtype=torch.float32))
        self.beta_dec = nn.Parameter(torch.zeros(n_tasks, d_model, dtype=torch.float32))
        self.register_buffer("h_mean", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer("h_rms", torch.tensor(1.0, dtype=torch.float32))

    @property
    def K(self) -> int:
        return int(self.e_raw.shape[0])

    def effective_read_vectors(self) -> torch.Tensor:
        return torch.exp(self.log_g).unsqueeze(-1) * F.normalize(self.e_raw, dim=-1, eps=1e-8)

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
        delta_energy_tk: Optional[torch.Tensor] = None,
        init_k: int = 9216,
    ):
        assert init_k == self.K, f"Fixed capacity mismatch: init_k={init_k} vs self.K={self.K}"
        T = int(dW1_t.shape[0])
        N_nat = int(W1_0.shape[0])
        self.h_mean.copy_(h_mean.float())
        if h_rms is not None:
            self.h_rms.copy_(h_rms.float().clamp_min(1e-6))
        else:
            self.h_rms.fill_(1.0)
        s_rms = self.h_rms.clamp_min(1e-6)

        n_base = N_nat if init_k > N_nat else max(1, init_k // (T + 1))
        per_t = (init_k - n_base) // T
        rem = (init_k - n_base) - per_t * T

        e_list, g_list, b_list, d_list = [], [], [], []
        c_init = torch.zeros((T, init_k), device=W1_0.device, dtype=torch.float32)

        if n_base == N_nat:
            base_i = torch.arange(N_nat, device=W1_0.device)
        else:
            if delta_energy_tk is not None:
                mean_score = delta_energy_tk.float().sum(dim=0)
            else:
                mean_score = sum(
                    dW1_t[t].norm(dim=-1) * ((W2_0 + dW2_t[t]).T * ls2_w.unsqueeze(0)).norm(dim=-1)
                    + (dW2_t[t].T * ls2_w.unsqueeze(0)).norm(dim=-1)
                    for t in range(T)
                )
            base_i = torch.topk(mean_score, k=n_base, largest=True).indices
        r0_sel = W1_0[base_i].float()
        b0_sel = b1_0[base_i].float()
        w0_sel = (W2_0[:, base_i].T * ls2_w.unsqueeze(0)).float()
        r0_norm = r0_sel.norm(dim=-1).clamp_min(1e-8)
        w0_norm = w0_sel.norm(dim=-1)
        e_list.append(r0_sel / r0_norm.unsqueeze(-1))
        g_list.append((r0_norm * s_rms).clamp(0.05, 16.0))
        b_list.append(b0_sel + (r0_sel * self.h_mean.unsqueeze(0)).sum(dim=-1))
        d_list.append(F.normalize(w0_sel, dim=-1, eps=1e-8))

        base_map = torch.full((N_nat,), -1, device=W1_0.device, dtype=torch.long)
        base_map[base_i] = torch.arange(n_base, device=W1_0.device, dtype=torch.long)

        col_start = n_base
        for t in range(T):
            n_pick = min(N_nat, per_t + (1 if t < rem else 0))
            if n_pick == N_nat:
                top_i = torch.arange(N_nat, device=W1_0.device)
            elif delta_energy_tk is not None:
                top_i = torch.topk(delta_energy_tk[t].float().to(W1_0.device), k=n_pick, largest=True).indices
            else:
                w_full_t = ((W2_0 + dW2_t[t]).T * ls2_w.unsqueeze(0)).float()
                score = dW1_t[t].norm(dim=-1) * w_full_t.norm(dim=-1) + (dW2_t[t].T * ls2_w.unsqueeze(0)).norm(dim=-1)
                top_i = torch.topk(score, k=n_pick, largest=True).indices

            r_sel = (W1_0[top_i] + dW1_t[t, top_i]).float()
            b_sel = (b1_0[top_i] + db1_t[t, top_i]).float()
            w_sel = ((W2_0[:, top_i] + dW2_t[t, :, top_i]).T * ls2_w.unsqueeze(0)).float()
            r_norm = r_sel.norm(dim=-1).clamp_min(1e-8)
            w_norm = w_sel.norm(dim=-1)
            e_list.append(r_sel / r_norm.unsqueeze(-1))
            g_list.append((r_norm * s_rms).clamp(0.05, 16.0))
            b_list.append(b_sel + (r_sel * self.h_mean.unsqueeze(0)).sum(dim=-1))
            d_list.append(F.normalize(w_sel, dim=-1, eps=1e-8))

            b_pos = base_map[top_i]
            valid_b = b_pos >= 0
            if valid_b.any():
                c_init[t, b_pos[valid_b]] = -w0_norm[b_pos[valid_b]]
            c_init[t, col_start : col_start + n_pick] = w_norm
            col_start += n_pick

        self.e_raw.data.copy_(torch.cat(e_list, dim=0))
        self.log_g.data.copy_(torch.log(torch.cat(g_list, dim=0)))
        self.b_enc.data.copy_(torch.cat(b_list, dim=0))
        self.d_raw.data.copy_(torch.cat(d_list, dim=0))
        self.theta.data.fill_(-3.0)
        self.c.data.copy_(c_init)
        self.beta_dec.data.copy_(dc_mean.float())

    @torch.no_grad()
    def project_orthogonal_grads_(self):
        """Riemannian tangent-space gradient projection on unit-sphere RW directions before optimizer.step()."""
        for p in (self.e_raw, self.d_raw):
            if p.grad is not None:
                u = F.normalize(p.data, dim=-1, eps=1e-8)
                par = (p.grad.data * u).sum(dim=-1, keepdim=True)
                p.grad.data.sub_(par * u)

    @torch.no_grad()
    def project_unit_norms_and_clamp_(self):
        self.e_raw.data.copy_(F.normalize(self.e_raw.data, dim=-1, eps=1e-8))
        self.d_raw.data.copy_(F.normalize(self.d_raw.data, dim=-1, eps=1e-8))
        self.log_g.data.clamp_(math.log(0.05), math.log(16.0))
        self.theta.data.clamp_(-3.5, 4.0)

    def forward(self, h_ln2: torch.Tensor) -> Dict[str, torch.Tensor]:
        """h_ln2: [T, N_tok, 768] -> dF_hat, a, l0_raw, l0_eff, l0, c_active, e, g, d, u."""
        e = F.normalize(self.e_raw, dim=-1, eps=1e-8)
        g = torch.exp(self.log_g)
        d = F.normalize(self.d_raw, dim=-1, eps=1e-8)
        h_f = (h_ln2.float() - self.h_mean) / self.h_rms.clamp_min(1e-6)
        u = torch.matmul(h_f, (g.unsqueeze(-1) * e).T) + self.b_enc.view(1, 1, -1)
        a = JumpGELUFn.apply(u, self.theta, self.eps_j)
        l0_raw = StepL0GateFn.apply(u, self.theta, self.eps_j)
        c_active = (self.c.detach().abs() > self.eps_c).to(u.dtype)
        l0_eff = l0_raw * c_active[:, None, :]
        ca = a * self.c[:, None, :]
        dF_hat = torch.matmul(ca, d) + self.beta_dec[:, None, :]
        return {
            "dF_hat": dF_hat,
            "a": a,
            "l0_raw": l0_raw,
            "l0_eff": l0_eff,
            "l0": l0_eff,
            "c_active": c_active,
            "e": e,
            "g": g,
            "d": d,
            "u": u,
        }

    def encode_activations_for_fp(
        self,
        h_layer: torch.Tensor,
        atom_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiably compute Level-1 RW Read activations A_sub [B_a, M] and signed Write D_sub [B_a, 768]
        over cross-domain probe h_layer [T, N, 197, 768]. Strictly independent of c and beta_dec.
        """
        device = self.e_raw.device
        if atom_idx is None:
            e_sub = F.normalize(self.e_raw, dim=-1, eps=1e-8)
            g_sub = torch.exp(self.log_g)
            d_sub = F.normalize(self.d_raw, dim=-1, eps=1e-8)
            b_sub = self.b_enc
            th_sub = self.theta
        else:
            e_sub = F.normalize(self.e_raw[atom_idx], dim=-1, eps=1e-8)
            g_sub = torch.exp(self.log_g[atom_idx])
            d_sub = F.normalize(self.d_raw[atom_idx], dim=-1, eps=1e-8)
            b_sub = self.b_enc[atom_idx]
            th_sub = self.theta[atom_idx]

        T = h_layer.shape[0]
        h_flat = (h_layer.to(device).reshape(T, -1, self.d_model).float() - self.h_mean) / self.h_rms.clamp_min(1e-6)
        u = torch.matmul(h_flat, (g_sub.unsqueeze(-1) * e_sub).T) + b_sub.view(1, 1, -1)
        a = JumpGELUFn.apply(u, th_sub, self.eps_j)
        a_atoms = a.reshape(-1, e_sub.shape[0]).T.contiguous()
        return a_atoms, d_sub


class MultiHeadLorentzProjector(nn.Module):
    """
    Fast End-to-End Shared Multi-Head Lorentz Capability Projector (H=4 heads x 16D = 64D):
      - Pure functional coordinate z: encodes ONLY (e, ±d, log_g, b, theta) -> (L_1^{16})^4
        (STRICTLY zero Layer Embedding, zero Task-ID, zero c_{t,k})
      - Exact d -> -d parity via additive even symmetrization 0.5 * (g(+d) + g(-d))
      - Layer-aware residual routing Q/K: lightweight zero-initialized residual W_Q/W_K + layer_to_q/k
        over tangent space (so step 0 has q == z == k bitwise and z remains layer-invariant)
      - Strict FP32 manifold operations + smooth_tangent_cap(r_max=6.0) + pre-cap tangent & grad monitors
    """

    def __init__(
        self,
        d_model: int = 768,
        layer_emb_dim: int = 64,
        hidden_dim: int = 512,
        n_heads: int = 4,
        head_dim: int = 16,
        max_layers: int = 8,
        r_max: float = 6.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.layer_emb_dim = layer_emb_dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.r_max = float(r_max)

        in_dim = 2 * d_model + 3  # 1539: [e_hat, ±d_hat, log_g, b_enc, theta]
        self.layer_emb = nn.Embedding(max_layers, layer_emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_heads * head_dim),
        )
        with torch.no_grad():
            self.mlp[-1].weight.mul_(1.2)
            self.mlp[-1].bias.zero_()

        # Zero-initialized lightweight residual Q/K transforms & layer shifts -> q == z == k at step 0
        self.W_Q = nn.Parameter(torch.zeros(n_heads, head_dim, head_dim, dtype=torch.float32))
        self.W_K = nn.Parameter(torch.zeros(n_heads, head_dim, head_dim, dtype=torch.float32))
        self.layer_to_q = nn.Linear(layer_emb_dim, 2 * n_heads * head_dim)
        self.layer_to_k = nn.Linear(layer_emb_dim, 2 * n_heads * head_dim)
        with torch.no_grad():
            self.layer_to_q.weight.zero_()
            self.layer_to_q.bias.zero_()
            self.layer_to_k.weight.zero_()
            self.layer_to_k.bias.zero_()
        self.register_buffer("kappa_G", torch.tensor(1.0, dtype=torch.float32))

        self.last_tangent_norm_max = 0.0
        self.last_tangent_norm_p95 = 0.0
        self.last_tangent_grad_norm_max = 0.0

    def reset_tangent_monitors(self):
        self.last_tangent_norm_max = 0.0
        self.last_tangent_norm_p95 = 0.0
        self.last_tangent_grad_norm_max = 0.0

    def get_tangent_monitor_stats(self) -> Dict[str, float]:
        return {
            "tangent_norm_max": round(float(self.last_tangent_norm_max), 5),
            "tangent_norm_p95": round(float(self.last_tangent_norm_p95), 5),
            "tangent_grad_norm_max": round(float(self.last_tangent_grad_norm_max), 6),
        }

    def encode_atoms(
        self,
        dict_layer: LayerSharedRWDict,
        glob_layer_slot: int,
        atom_idx: Optional[torch.Tensor] = None,
        d_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (z, q, k) each of shape [N_atoms, H=4, D=16] in strict FP32 on L_1^{16}."""
        if atom_idx is None:
            e_hat = F.normalize(dict_layer.e_raw, dim=-1, eps=1e-8).float()
            d_live = F.normalize(dict_layer.d_raw, dim=-1, eps=1e-8).float()
            lg = dict_layer.log_g.float().unsqueeze(-1)
            b = dict_layer.b_enc.float().unsqueeze(-1)
            th = dict_layer.theta.float().unsqueeze(-1)
        else:
            e_hat = F.normalize(dict_layer.e_raw[atom_idx], dim=-1, eps=1e-8).float()
            d_live = F.normalize(dict_layer.d_raw[atom_idx], dim=-1, eps=1e-8).float()
            lg = dict_layer.log_g[atom_idx].float().unsqueeze(-1)
            b = dict_layer.b_enc[atom_idx].float().unsqueeze(-1)
            th = dict_layer.theta[atom_idx].float().unsqueeze(-1)

        d_hat = d_live if d_override is None else d_override.float()
        N = int(e_hat.shape[0])

        with torch.amp.autocast(device_type=e_hat.device.type, enabled=False):
            feat_pos = torch.cat([e_hat, d_hat, lg, b, th], dim=-1)
            feat_neg = torch.cat([e_hat, -d_hat, lg, b, th], dim=-1)
            v_raw = 0.5 * (self.mlp(feat_pos) + self.mlp(feat_neg))
            v_raw = v_raw.view(N, self.n_heads, self.head_dim)

            with torch.no_grad():
                vn = v_raw.detach().reshape(N, -1).norm(dim=-1)
                if vn.numel() > 0:
                    self.last_tangent_norm_max = max(self.last_tangent_norm_max, float(vn.max().item()))
                    self.last_tangent_norm_p95 = max(self.last_tangent_norm_p95, float(torch.quantile(vn, 0.95).item()))
            if v_raw.requires_grad:
                def _tan_hook(g: torch.Tensor):
                    if g is not None:
                        gn = float(g.detach().reshape(N, -1).norm(dim=-1).max().item())
                        if gn > self.last_tangent_grad_norm_max:
                            self.last_tangent_grad_norm_max = gn
                v_raw.register_hook(_tan_hook)

            v = smooth_tangent_cap(v_raw, r_max=self.r_max)

            el = self.layer_emb(torch.tensor(int(glob_layer_slot), device=e_hat.device, dtype=torch.long)).float()
            dq_s, dq_b = self.layer_to_q(el).view(2, 1, self.n_heads, self.head_dim)
            dk_s, dk_b = self.layer_to_k(el).view(2, 1, self.n_heads, self.head_dim)
            delta_q = torch.einsum("khi,hij->khj", v, self.W_Q.float()) + v * dq_s + dq_b
            delta_k = torch.einsum("khi,hij->khj", v, self.W_K.float()) + v * dk_s + dk_b

            v_q = smooth_tangent_cap(v_raw + delta_q, r_max=self.r_max)
            v_k = smooth_tangent_cap(v_raw + delta_k, r_max=self.r_max)

            z = lorentz_exp_o(v)
            q = lorentz_exp_o(v_q)
            k = lorentz_exp_o(v_k)
            assert torch.isfinite(z).all() and torch.isfinite(q).all() and torch.isfinite(k).all(), "Non-finite Lorentz coord!"
        return z, q, k


@torch.no_grad()
def collect_activations_streaming(
    h_layer_cpu: torch.Tensor,
    dict_layer: LayerSharedRWDict,
    atom_idx: Optional[torch.Tensor],
    device: torch.device,
    img_chunk: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stream activations across probe images on CPU or GPU; returns [B_a, T*N*197] + d_sub."""
    N_all = int(h_layer_cpu.shape[1])
    T = int(h_layer_cpu.shape[0])
    S_tok = int(h_layer_cpu.shape[2])
    chunks = []
    d_sub = None
    for n0 in range(0, N_all, img_chunk):
        n1 = min(N_all, n0 + img_chunk)
        h_sub = h_layer_cpu[:, n0:n1]
        if h_sub.device != device:
            h_sub = h_sub.to(device, non_blocking=True)
        a_c, d_c = dict_layer.encode_activations_for_fp(h_sub, atom_idx)
        chunks.append(a_c.view(-1, T, (n1 - n0) * S_tok).to(out_dtype))
        if d_sub is None:
            d_sub = d_c
    a_full = torch.cat(chunks, dim=2).reshape(chunks[0].shape[0], -1)
    return a_full, d_sub


@torch.no_grad()
def compute_proj_angular_dist(
    a_atoms: torch.Tensor,
    d_atoms: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Canonical polarity-invariant projective angular distance on unit-sphere RW tensor space:
      rho_func(i, j) = |cos(vec A_i, vec A_j)| * |cos(D_i, D_j)| = |cos(vec Y_i, vec Y_j)|
      d_func(i, j) = (2 / pi) * arccos(rho_func(i, j)) in [0, 1]
    Also returns exact signed write relation s^W_{ij} in {-1, +1} without altering D_i.
    """
    a_n = F.normalize(a_atoms.float(), dim=-1, eps=1e-8)
    d_n = F.normalize(d_atoms.float(), dim=-1, eps=1e-8)
    dot_a = (a_n @ a_n.T).clamp(-1.0, 1.0)
    dot_d = (d_n @ d_n.T).clamp(-1.0, 1.0)
    rho = (dot_a.abs() * dot_d.abs()).clamp(0.0, 1.0 - 1e-7)
    d_func = (2.0 / math.pi) * torch.acos(rho)
    d_func.fill_diagonal_(0.0)
    s_w = torch.where((dot_a * dot_d) >= 0.0, 1.0, -1.0)
    return d_func, rho, s_w


class LorentzCrossLayerFlow(nn.Module):
    """
    Multi-Head Squared-Lorentzian Cross-Layer Attention (Strict FP32):
      - Squared Lorentzian kernel d_L^2(q, k) = -2 - 2<q, k>_L (NO arccosh singularity!)
      - Initial temperature tau_0 = exp(log_tau) = 1.0 (clamped strictly to [0.05, 5.0])
      - Exact NaN-free Entmax15Fn + empty slot null + per-downstream-atom gain eta_j
      - Row-chunked checkpointing enables FULL live end-to-end grads to ALL K atoms!
    """

    def __init__(self, ks: Sequence[int], n_heads: int = 4):
        super().__init__()
        self.n_transitions = max(1, len(ks) - 1)
        self.n_heads = n_heads
        self.log_tau = nn.Parameter(torch.zeros(self.n_transitions, dtype=torch.float32))
        self.head_logits = nn.Parameter(torch.zeros(self.n_transitions, n_heads, dtype=torch.float32))
        self.s_null = nn.Parameter(torch.full((self.n_transitions,), -1.5, dtype=torch.float32))
        eta_init_val = math.log(math.expm1(15.0))
        if len(ks) >= 2:
            self.eta_raw = nn.ParameterList([
                nn.Parameter(torch.full((int(ks[l + 1]),), eta_init_val, dtype=torch.float32))
                for l in range(self.n_transitions)
            ])
        else:
            k0 = int(ks[0]) if len(ks) == 1 else 16
            self.eta_raw = nn.ParameterList([nn.Parameter(torch.full((k0,), eta_init_val, dtype=torch.float32))])

    def get_tau(self, l: int) -> torch.Tensor:
        return torch.exp(self.log_tau[l].float()).clamp(0.10, 5.0)

    @staticmethod
    def _attn_chunk(
        k_src: torch.Tensor,
        q_dst_c: torch.Tensor,
        log_tau_l: torch.Tensor,
        head_logits_l: torch.Tensor,
        s_null_l: torch.Tensor,
        eta_c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=q_dst_c.device.type, enabled=False):
            hw = torch.softmax(head_logits_l.float(), dim=-1)
            d_sq = pairwise_multihead_squared_lorentzian(q_dst_c.float(), k_src.float(), head_weights=hw)
            d_min = d_sq.detach().min(dim=-1, keepdim=True).values
            d_rel = d_sq - d_min
            tau = torch.exp(log_tau_l.float()).clamp(0.10, 5.0)
            null_col = s_null_l.float().clamp(-8.0, 0.0).view(1, 1).expand(q_dst_c.shape[0], 1)
            logits = torch.cat([-d_rel / tau, null_col], dim=-1)
            pi = Entmax15Fn.apply(logits)
            eta = F.softplus(eta_c.float()).unsqueeze(-1)
            return eta * pi[:, :-1], pi[:, -1]

    def compute_attention(
        self,
        k_src: torch.Tensor,
        q_dst: torch.Tensor,
        l: int,
        row_chunk: int = 1536,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lt_l = self.log_tau[l]
        hl_l = self.head_logits[l]
        sn_l = self.s_null[l]
        eta_l = self.eta_raw[l]
        N_dst = int(q_dst.shape[0])
        if N_dst <= row_chunk or row_chunk <= 0:
            return self._attn_chunk(k_src, q_dst, lt_l, hl_l, sn_l, eta_l)

        use_ck = torch.is_grad_enabled() and any(
            t.requires_grad for t in (k_src, q_dst, lt_l, hl_l, sn_l, eta_l)
        )
        A_parts, pn_parts = [], []
        for r0 in range(0, N_dst, row_chunk):
            r1 = min(N_dst, r0 + row_chunk)
            if use_ck:
                Ac, pnc = checkpoint(
                    self._attn_chunk, k_src, q_dst[r0:r1], lt_l, hl_l, sn_l, eta_l[r0:r1], use_reentrant=False
                )
            else:
                Ac, pnc = self._attn_chunk(k_src, q_dst[r0:r1], lt_l, hl_l, sn_l, eta_l[r0:r1])
            A_parts.append(Ac)
            pn_parts.append(pnc)
        return torch.cat(A_parts, dim=0), torch.cat(pn_parts, dim=0)


class JointRWLorentzNetwork(nn.Module):
    """
    Single End-to-End Joint RW–Lorentz Capability Learning Network:
      - dicts: RW computational atoms (LayerSharedRWDict per modeled layer)
      - proj: Shared Multi-Head Lorentz Capability Projector (RW -> (z, q, k) in (L_1^{16})^4)
      - flow: Multi-Head Squared-Lorentzian Cross-Layer Attention (A_l -> upstream transport)
    """

    def __init__(
        self,
        layer_indices: Sequence[int],
        K: int = 9216,
        n_tasks: int = 3,
        d_model: int = 768,
        layer_emb_dim: int = 64,
        hidden_dim: int = 512,
        n_heads: int = 4,
        head_dim: int = 16,
        r_max: float = 6.0,
    ):
        super().__init__()
        self.layer_indices = tuple(int(x) for x in layer_indices)
        self.dicts = nn.ModuleList([LayerSharedRWDict(K=K, n_tasks=n_tasks, d_model=d_model) for _ in self.layer_indices])
        self.proj = MultiHeadLorentzProjector(
            d_model=d_model,
            layer_emb_dim=layer_emb_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            head_dim=head_dim,
            max_layers=8,
            r_max=r_max,
        )
        self.flow = LorentzCrossLayerFlow(ks=[dl.K for dl in self.dicts], n_heads=n_heads)

    def is_adjacent_transition(self, local_l: int) -> bool:
        if not (0 <= local_l < len(self.layer_indices) - 1):
            return False
        return self.layer_indices[local_l + 1] == self.layer_indices[local_l] + 1

    def encode_layer(
        self,
        local_l: int,
        atom_idx: Optional[torch.Tensor] = None,
        d_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        glob_l = self.layer_indices[local_l]
        return self.proj.encode_atoms(self.dicts[local_l], glob_l, atom_idx=atom_idx, d_override=d_override)
