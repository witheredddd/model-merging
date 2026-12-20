"""Three-module End-to-End Spherical Neural Process for Functional Primitives (V1).

Zero Task ID, zero Layer ID, zero Primitive ID, zero RW parameter inputs anywhere.
- Module 1: TransformationEncoder   (H, U0, V, s) -> e [512D]  (O(8 x 197) PMA Cross-Attn)
- Module 2: ProbabilisticSetEncoder {e_1..e_N}    -> vMF(mu in S^63, kappa > 0)
- Module 3: FunctionalPredictor     (H_q, U0_q, z)-> (V_hat [197, 768], log_s_hat [scalar])

Scale-alignment & non-collapse fixes:
- V_dir is scaled by sqrt(T * D) with NO per-token LayerNorm on pv, preserving true token amplitude rho_t.
- Initial PMA cross-attention uses skip_q=False to avoid constant-query residual drift.
- Affine-free BatchNorm1d(sphere_dim, affine=False) centers mu before spherical normalization (zero extra losses).
- FunctionalPredictor factorizes writes through a shared global write_basis seeded with encoder.pv.weight.T.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
from torch.nn import functional as F

from .vmf import vmf_kl_divergence, vmf_rsample


class _MAB(nn.Module):
    """Multihead Attention Block (Lee et al., Set Transformer) supporting optional logit bias & skip_q."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0, skip_q: bool = True) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.skip_q = bool(skip_q)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Nq, D = q_in.shape
        Nk = kv_in.shape[1]
        qn = self.norm_q(q_in)
        kvn = self.norm_kv(kv_in)
        q = self.q_proj(qn).reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).reshape(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).reshape(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        if attn_bias is not None:
            logits = logits + attn_bias.to(dtype=logits.dtype)
        attn = self.attn_drop(F.softmax(logits, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, Nq, D)
        h = (q_in + self.o_proj(ctx)) if self.skip_q else self.o_proj(ctx)
        return h + self.ff(self.norm_ff(h))


class _SAB(nn.Module):
    """Self-Attention Block."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.mab = _MAB(dim, num_heads=num_heads, dropout=dropout, skip_q=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mab(x, x)


class TransformationEncoder(nn.Module):
    """Module 1: E_phi(H_i, U0_i, V_{k,i}, s_{k,i}) -> e_{k,i} [N, 512] in FP32."""

    def __init__(
        self,
        d_model: int = 768,
        attn_dim: int = 128,
        num_heads: int = 4,
        num_queries: int = 8,
        embed_dim: int = 512,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.attn_dim = int(attn_dim)
        self.num_queries = int(num_queries)
        self.embed_dim = int(embed_dim)

        self.ph = nn.Sequential(nn.Linear(d_model, attn_dim), nn.LayerNorm(attn_dim))
        self.pu0 = nn.Sequential(nn.Linear(d_model, attn_dim), nn.LayerNorm(attn_dim))
        # No per-token LayerNorm on pv: preserves true token amplitude rho_t
        self.pv = nn.Linear(d_model, attn_dim, bias=False)
        self.pmeta = nn.Linear(4, attn_dim)
        self.tok_kv = nn.Sequential(
            nn.Linear(attn_dim * 4, attn_dim * 2),
            nn.GELU(),
            nn.Linear(attn_dim * 2, attn_dim),
        )

        # Learnable PMA queries: O(8 x 197) cross-attention (skip_q=False on cross1)
        self.queries = nn.Parameter(torch.randn(1, num_queries, attn_dim) * 0.2)
        self.e_scale = nn.Parameter(torch.tensor(2.5))
        self.cross1 = _MAB(attn_dim, num_heads=num_heads, dropout=dropout, skip_q=False)
        self.cross2 = _MAB(attn_dim, num_heads=num_heads, dropout=dropout, skip_q=True)
        self.q_sab = _SAB(attn_dim, num_heads=num_heads, dropout=dropout)

        flat_dim = num_queries * attn_dim + 2 * attn_dim + 1
        self.e_head = nn.Sequential(
            nn.Linear(flat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(
        self,
        h_in: torch.Tensor,
        u0: torch.Tensor,
        v_dir: torch.Tensor,
        s_amp: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = v_dir.shape
        vf = v_dir.float()
        rho = vf.norm(p=2, dim=-1, keepdim=True)  # [B, T, 1], sum_t rho^2 = 1
        v_scaled = (vf * math.sqrt(float(T * D))).to(dtype=u0.dtype)
        h_cent = h_in - h_in.mean(dim=1, keepdim=True)
        log_s = torch.log(s_amp.float().clamp_min(1e-6))
        is_cls = torch.zeros((B, T, 1), device=u0.device, dtype=u0.dtype)
        is_cls[:, 0, 0] = 1.0
        meta = torch.cat([
            (rho * math.sqrt(float(T))).to(dtype=u0.dtype),
            torch.log1p(float(T) * rho.square()).to(dtype=u0.dtype),
            log_s[:, None, None].expand(B, T, 1).to(dtype=u0.dtype),
            is_cls,
        ], dim=-1)

        fh = self.ph(h_cent)
        fu = self.pu0(u0)
        fv = self.pv(v_scaled)
        fm = self.pmeta(meta)
        tok = self.tok_kv(torch.cat([fh * fv, fh, fv, fm + 0.25 * fu], dim=-1))

        eb = self.e_scale.clamp(0.5, 5.0) * torch.log(rho.squeeze(-1) * math.sqrt(float(T)) + 1e-3)
        eb = eb[:, None, None, :]

        q = self.queries.expand(B, -1, -1).to(dtype=tok.dtype)
        q = self.cross1(q, tok, attn_bias=eb)
        q = self.cross2(q, tok, attn_bias=0.5 * eb)
        q = self.q_sab(q)

        # Energy-weighted dominant token summary
        w_pos = F.softmax(3.0 * torch.log(rho.squeeze(-1) + 1e-4), dim=-1).unsqueeze(-1)
        v_dom = (w_pos * fv.float()).sum(dim=1)
        h_dom = (w_pos * fh.float()).sum(dim=1)

        flat = torch.cat([q.reshape(B, -1).float(), v_dom, h_dom, log_s.unsqueeze(-1)], dim=-1)
        return self.e_head(flat.to(dtype=self.e_head[0].weight.dtype)).float()


class ProbabilisticSetEncoder(nn.Module):
    """Module 2: Set Transformer S_theta({e_{k,i}}_{i=1}^N) -> vMF(mu [B, 64], kappa [B])."""

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_seeds: int = 4,
        sphere_dim: int = 64,
        kappa_min: float = 5.0,
        kappa_max: float = 2000.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.sphere_dim = int(sphere_dim)
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)

        self.in_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.sab1 = _SAB(hidden_dim, num_heads=num_heads, dropout=dropout)
        self.sab2 = _SAB(hidden_dim, num_heads=num_heads, dropout=dropout)
        self.pma_seeds = nn.Parameter(torch.randn(1, num_seeds, hidden_dim) * 0.2)
        self.pma = _MAB(hidden_dim, num_heads=num_heads, dropout=dropout, skip_q=False)

        pool_dim = (num_seeds + 1) * hidden_dim
        self.mu_mlp = nn.Sequential(
            nn.LayerNorm(pool_dim),
            nn.Linear(pool_dim, 256),
            nn.GELU(),
            nn.Linear(256, sphere_dim, bias=False),
        )
        # Affine-free BatchNorm1d centers directions before projecting onto S^{d-1}
        self.mu_bn = nn.BatchNorm1d(sphere_dim, affine=False, momentum=0.05)

        self.kappa_head = nn.Sequential(
            nn.LayerNorm(pool_dim + hidden_dim),
            nn.Linear(pool_dim + hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        # Initialize kappa ~ 120.0
        nn.init.constant_(self.kappa_head[-1].bias, 115.0)

    def forward(self, e_set: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = int(e_set.shape[0])
        h = self.in_proj(e_set)
        h = self.sab1(h)
        h = self.sab2(h)
        h_mean = h.float().mean(dim=1)
        h_std = h.float().std(dim=1, unbiased=False)
        seeds = self.pma_seeds.expand(B, -1, -1).to(dtype=h.dtype)
        pma_out = self.pma(seeds, h).reshape(B, -1).float()
        c_mu = torch.cat([pma_out, h_mean], dim=-1)
        raw_mu = self.mu_mlp(c_mu.to(dtype=self.mu_mlp[0].weight.dtype)).float()
        if (not self.training) or (B > 1):
            raw_mu = self.mu_bn(raw_mu)
        mu = F.normalize(raw_mu, p=2, dim=-1, eps=1e-8)
        raw_k = self.kappa_head(torch.cat([c_mu, h_std], dim=-1).to(dtype=self.kappa_head[0].weight.dtype)).squeeze(-1).float()
        kappa = (F.softplus(raw_k) + self.kappa_min).clamp(self.kappa_min, self.kappa_max)
        return mu, kappa


class FunctionalPredictor(nn.Module):
    """Module 3: G_psi(H_q, U0_q, z) -> (V_hat [N, 197, 768], log_s_hat [N]).

    Strictly receives ONLY (h_q, u0_q, z) and frozen public LN11 weights.
    Zero access to Primitive ID, Task ID, Layer ID, RW params, or query ground truth.
    """

    def __init__(
        self,
        ln11_weight: torch.Tensor,
        ln11_bias: torch.Tensor,
        ln11_eps: float = 1e-5,
        d_model: int = 768,
        sphere_dim: int = 64,
        attn_dim: int = 128,
        num_heads: int = 4,
        num_modes: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.attn_dim = int(attn_dim)
        self.num_modes = int(num_modes)
        self.write_dim = max(int(attn_dim) * 2, 32)
        self.ln11_eps = float(ln11_eps)

        self.register_buffer('ln11_weight', ln11_weight.detach().float().clone())
        self.register_buffer('ln11_bias', ln11_bias.detach().float().clone())

        self.ph = nn.Sequential(nn.Linear(d_model, attn_dim), nn.LayerNorm(attn_dim))
        self.pu0 = nn.Sequential(nn.Linear(d_model, attn_dim), nn.LayerNorm(attn_dim))
        self.tok_mlp = nn.Sequential(
            nn.Linear(attn_dim * 2 + 1, attn_dim),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim),
            nn.LayerNorm(attn_dim),
        )

        self.z_net = nn.Sequential(
            nn.Linear(sphere_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
        )
        # Compact read trigger in 128D + shared global write_basis [write_dim -> d_model]
        self.z_r = nn.Linear(256, num_modes * attn_dim)
        self.z_rgain = nn.Linear(256, num_modes)
        self.z_rbias = nn.Linear(256, num_modes)
        nn.init.constant_(self.z_rgain.bias, 1.5)
        nn.init.constant_(self.z_rbias.bias, -0.5)

        self.z_mem = nn.Linear(256, num_modes * attn_dim)
        self.z_w_low = nn.Linear(256, num_modes * self.write_dim)
        self.write_basis = nn.Linear(self.write_dim, d_model, bias=False)

        self.z_read_mab = _MAB(attn_dim, num_heads=num_heads, dropout=dropout, skip_q=True)
        self.gate_mlp = nn.Sequential(
            nn.Linear(num_modes * 2 + attn_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_modes),
        )
        self.amp_head = nn.Sequential(
            nn.LayerNorm(num_modes * attn_dim + num_modes),
            nn.Linear(num_modes * attn_dim + num_modes, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    def forward(
        self,
        h_q: torch.Tensor,
        u0_q: torch.Tensor,
        z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, T, D = h_q.shape
        is_cls = torch.zeros((N, T, 1), device=h_q.device, dtype=h_q.dtype)
        is_cls[:, 0, 0] = 1.0
        fh_q = self.ph(h_q)
        fu_q = self.pu0(u0_q)
        tok = self.tok_mlp(torch.cat([fh_q, fu_q, is_cls], dim=-1))

        zf = self.z_net(z.to(dtype=h_q.dtype))
        r_dirs = F.normalize(self.z_r(zf).reshape(N, self.num_modes, self.attn_dim).float(), p=2, dim=-1, eps=1e-8)
        rgain = (F.softplus(self.z_rgain(zf).float()) + 0.2).unsqueeze(1)
        rbias = self.z_rbias(zf).float().unsqueeze(1)
        # Unit-variance <fh_q, r_dirs> dot product without extra attn_dim^{-0.5} attenuation
        pre_act = torch.matmul(fh_q.float(), r_dirs.transpose(-1, -2)) * rgain + rbias
        qg = pre_act * torch.sigmoid(1.702 * pre_act)

        z_m = self.z_mem(zf).reshape(N, self.num_modes, self.attn_dim)
        z_m_upd = self.z_read_mab(z_m, tok)  # O(6 x 197)
        attn_dots = torch.matmul(tok.float(), z_m_upd.float().transpose(-1, -2)) * (self.attn_dim ** -0.5)
        gate_res = self.gate_mlp(torch.cat([qg.to(dtype=tok.dtype), attn_dots.to(dtype=tok.dtype), tok], dim=-1)).float()
        mode_act = qg + 0.25 * gate_res

        w_low = self.z_w_low(zf).reshape(N, self.num_modes, self.write_dim)
        writes = F.normalize(self.write_basis(w_low).float(), p=2, dim=-1, eps=1e-8) * math.sqrt(float(D))

        amp_in = torch.cat([z_m_upd.reshape(N, -1).float(), mode_act.abs().mean(dim=1)], dim=-1)
        amp_out = self.amp_head(amp_in.to(dtype=self.amp_head[1].weight.dtype)).float()
        amp_scale = torch.exp(amp_out[:, 0].clamp(-4.0, 3.0))

        raw_delta = torch.matmul(mode_act, writes) / float(self.num_modes)
        dc = (raw_delta - raw_delta.mean(dim=-1, keepdim=True)) * amp_scale[:, None, None]

        u0_f = u0_q.float()
        lw = self.ln11_weight.clamp_min(1e-6)
        b_hat = (u0_f - self.ln11_bias) / lw
        b_new = b_hat + dc
        u_new_hat = b_new * torch.rsqrt(b_new.square().mean(dim=-1, keepdim=True) + self.ln11_eps)
        delta_hat = (u_new_hat - b_hat) * self.ln11_weight

        s_raw = delta_hat.flatten(1).norm(p=2, dim=1).clamp_min(1e-6)
        v_hat = delta_hat / s_raw[:, None, None]
        log_s_hat = torch.log(s_raw) + amp_out[:, 1]
        return v_hat, log_s_hat


class SphericalNeuralProcess(nn.Module):
    """Unified V1 End-to-End Spherical Neural Process wrapper."""

    def __init__(
        self,
        ln11_weight: torch.Tensor,
        ln11_bias: torch.Tensor,
        ln11_eps: float = 1e-5,
        d_model: int = 768,
        attn_dim: int = 128,
        num_heads: int = 4,
        num_queries: int = 8,
        embed_dim: int = 512,
        set_hidden_dim: int = 256,
        set_seeds: int = 4,
        sphere_dim: int = 64,
        num_modes: int = 6,
        kappa_min: float = 5.0,
        kappa_max: float = 2000.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.encoder = TransformationEncoder(
            d_model=d_model, attn_dim=attn_dim, num_heads=num_heads,
            num_queries=num_queries, embed_dim=embed_dim, dropout=dropout,
        )
        self.set_encoder = ProbabilisticSetEncoder(
            embed_dim=embed_dim, hidden_dim=set_hidden_dim, num_heads=num_heads,
            num_seeds=set_seeds, sphere_dim=sphere_dim,
            kappa_min=kappa_min, kappa_max=kappa_max, dropout=dropout,
        )
        self.predictor = FunctionalPredictor(
            ln11_weight=ln11_weight, ln11_bias=ln11_bias, ln11_eps=ln11_eps,
            d_model=d_model, sphere_dim=sphere_dim, attn_dim=attn_dim,
            num_heads=num_heads, num_modes=num_modes, dropout=0.0,
        )
        # Seed first attn_dim columns of shared global write_basis with encoder.pv.weight.T
        with torch.no_grad():
            self.predictor.write_basis.weight[:, :attn_dim].copy_(self.encoder.pv.weight.detach().t())

    def infer_distribution(
        self,
        h: torch.Tensor,
        u0: torch.Tensor,
        v_dir: torch.Tensor,
        s_amp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [B, N, 197, D] observations -> (mu [B, 64], kappa [B], e_obs [B, N, 512])."""
        B, N, T, D = h.shape
        e_flat = self.encoder(
            h.reshape(B * N, T, D),
            u0.reshape(B * N, T, D),
            v_dir.reshape(B * N, T, D),
            s_amp.reshape(B * N),
        )
        e_set = e_flat.reshape(B, N, -1)
        mu, kappa = self.set_encoder(e_set)
        return mu, kappa, e_set

    def forward_episode(
        self,
        h_ctx: torch.Tensor, u0_ctx: torch.Tensor, v_ctx: torch.Tensor, s_ctx: torch.Tensor,
        h_qry: torch.Tensor, u0_qry: torch.Tensor, v_qry: torch.Tensor, s_qry: torch.Tensor,
        *,
        n_mc: int = 2,
        lambda_s: float = 0.15,
        beta_kl: float = 0.005,
    ) -> Tuple[torch.Tensor, dict]:
        """Full V1 Spherical Neural Process training step (shared z_k across all Q queries)."""
        B, n_ctx, T, D = h_ctx.shape
        n_qry = int(h_qry.shape[1])

        e_ctx = self.encoder(
            h_ctx.reshape(B * n_ctx, T, D), u0_ctx.reshape(B * n_ctx, T, D),
            v_ctx.reshape(B * n_ctx, T, D), s_ctx.reshape(B * n_ctx),
        ).reshape(B, n_ctx, -1)
        e_qry = self.encoder(
            h_qry.reshape(B * n_qry, T, D), u0_qry.reshape(B * n_qry, T, D),
            v_qry.reshape(B * n_qry, T, D), s_qry.reshape(B * n_qry),
        ).reshape(B, n_qry, -1)

        mu_c, k_c = self.set_encoder(e_ctx)
        mu_cq, k_cq = self.set_encoder(torch.cat([e_ctx, e_qry], dim=1))

        kl_per_ep = vmf_kl_divergence(mu_cq, k_cq, mu_c, k_c)
        loss_kl = kl_per_ep.mean()

        z_mc = vmf_rsample(mu_cq, k_cq, n_samples=n_mc)

        loss_func_sum = torch.zeros((), device=h_qry.device, dtype=torch.float32)
        loss_dir_sum = torch.zeros((), device=h_qry.device, dtype=torch.float32)
        loss_amp_sum = torch.zeros((), device=h_qry.device, dtype=torch.float32)
        cos_sum = torch.zeros((), device=h_qry.device, dtype=torch.float32)

        hq_flat = h_qry.reshape(B * n_qry, T, D)
        u0q_flat = u0_qry.reshape(B * n_qry, T, D)
        vq_flat = v_qry.reshape(B * n_qry, T, D)
        sq_flat = s_qry.reshape(B * n_qry)

        for m in range(int(n_mc)):
            zm_exp = z_mc[:, m, :].unsqueeze(1).expand(B, n_qry, -1).reshape(B * n_qry, -1)
            v_hat, log_s_hat = self.predictor(hq_flat, u0q_flat, zm_exp)
            l_f, l_d, l_a, cos_f = np_functional_loss(v_hat, vq_flat, log_s_hat, sq_flat, lambda_s=lambda_s)
            loss_func_sum = loss_func_sum + l_f
            loss_dir_sum = loss_dir_sum + l_d.detach()
            loss_amp_sum = loss_amp_sum + l_a.detach()
            cos_sum = cos_sum + cos_f.detach().mean()

        inv_mc = 1.0 / float(max(int(n_mc), 1))
        loss_func = loss_func_sum * inv_mc
        total_loss = loss_func + float(beta_kl) * loss_kl

        with torch.no_grad():
            if B > 1:
                off = ~torch.eye(B, dtype=torch.bool, device=mu_c.device)
                pw_mu = float((mu_c.detach() @ mu_c.detach().T)[off].mean())
            else:
                pw_mu = 0.0

        stats = {
            'loss_total': float(total_loss.detach()),
            'loss_func': float(loss_func.detach()),
            'loss_dir': float(loss_dir_sum * inv_mc),
            'loss_amp': float(loss_amp_sum * inv_mc),
            'loss_kl': float(loss_kl.detach()),
            'cos_mean': float(cos_sum * inv_mc),
            'kappa_c_mean': float(k_c.detach().mean()),
            'kappa_cq_mean': float(k_cq.detach().mean()),
            'mu_dot_cq_c': float((mu_cq.detach() * mu_c.detach()).sum(dim=-1).mean()),
            'pw_mu_offdiag': pw_mu,
        }
        return total_loss, stats


def np_functional_loss(
    v_hat: torch.Tensor,
    v_true: torch.Tensor,
    log_s_hat: torch.Tensor,
    s_true: torch.Tensor,
    *,
    lambda_s: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 V1 functional prediction loss: (1 - cos_F) + lambda_s * Huber(log s_hat - log s)."""
    vh = v_hat.float().flatten(1)
    vt = v_true.float().flatten(1)
    cos_f = F.cosine_similarity(vh, vt, dim=-1, eps=1e-8)
    loss_dir = (1.0 - cos_f).mean()
    log_s_true = torch.log(s_true.float().clamp_min(1e-6))
    loss_amp = F.huber_loss(log_s_hat.float(), log_s_true, delta=1.0)
    total = loss_dir + float(lambda_s) * loss_amp
    return total, loss_dir, loss_amp, cos_f
