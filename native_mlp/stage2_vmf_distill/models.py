"""Three-module End-to-End Spherical Neural Process for Functional Primitives (Aligned Contracts).

Strict Mathematical Alignments:
1. ZERO U0 inversion and ZERO clamping of negative/zero `ln11_weight` anywhere.
2. ZERO post-LN amplitude fudge (`exp(amp_out)`). FunctionalPredictor predicts pre-LN native RW
   effect `f_hat(H_q, z)` and calls the exact shared `apply_ln11_intervention(B_q, f_hat, ...)`.
3. ZERO cross-primitive `BatchNorm1d` anywhere. `ProbabilisticSetEncoder` is 100% primitive-
   independent in both `train()` and `eval()`, using strictly FP32 per-primitive ops.
4. Supports pure-context deterministic center (`deterministic_center=True`, zero query posterior
   leakage and zero early vMF noise), context-posterior vMF (`use_context_posterior=True`), and
   standard NP posterior vMF (`use_context_posterior=False`, `KL(q_{C+Q} || q_C)`).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
from torch.nn import functional as F

from ..common.native_ops import quick_gelu_exact
from .probe_cache import apply_ln11_intervention
from .vmf import vmf_kl_divergence, vmf_rsample


class _MAB(nn.Module):
    """Multihead Attention Block (Lee et al., Set Transformer)."""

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
    """Module 1: E_phi(H_i, B_i, Delta_i) -> e_{k,i} [N, embed_dim] in FP32.

    Uses real pre-LN residual `B_i` solely to compute exact local scale `sigma_B` and sign-
    preserving raw `ln11_weight` division (zero clamping of negative/zero weights).
    """

    def __init__(
        self,
        ln11_weight: torch.Tensor,
        ln11_eps: float = 1e-5,
        d_model: int = 768,
        attn_dim: int = 128,
        num_heads: int = 4,
        num_queries: int = 8,
        embed_dim: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.attn_dim = int(attn_dim)
        self.num_queries = int(num_queries)
        self.embed_dim = int(embed_dim)
        self.ln11_eps = float(ln11_eps)
        # Store raw untouched ln11_weight (NO clamp_min!)
        self.register_buffer('ln11_weight', ln11_weight.detach().float().clone())

        self.ph = nn.Sequential(nn.Linear(d_model, attn_dim), nn.LayerNorm(attn_dim))
        # No per-token LayerNorm on pd: preserves true token amplitude rho_t
        self.pd = nn.Linear(d_model, attn_dim, bias=False)
        self.pmeta = nn.Linear(4, attn_dim)
        self.tok_kv = nn.Sequential(
            nn.Linear(attn_dim * 4, attn_dim * 2),
            nn.GELU(),
            nn.Linear(attn_dim * 2, attn_dim),
        )

        # Full-resolution bias-free orthogonal projections preserving native write & trigger directions
        half_e = embed_dim // 2
        self.pw_full = nn.Linear(d_model, half_e, bias=False)
        self.pr_full = nn.Linear(d_model, embed_dim - half_e, bias=False)
        nn.init.orthogonal_(self.pw_full.weight)
        nn.init.orthogonal_(self.pr_full.weight)

        self.queries = nn.Parameter(torch.randn(1, num_queries, attn_dim) * 0.2)
        self.e_scale = nn.Parameter(torch.tensor(2.5))
        self.cross1 = _MAB(attn_dim, num_heads=num_heads, dropout=dropout, skip_q=False)
        self.cross2 = _MAB(attn_dim, num_heads=num_heads, dropout=dropout, skip_q=True)
        self.q_sab = _SAB(attn_dim, num_heads=num_heads, dropout=dropout)

        flat_dim = num_queries * attn_dim + embed_dim + 1
        self.e_mlp = nn.Sequential(
            nn.LayerNorm(flat_dim),
            nn.Linear(flat_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim, bias=False),
        )
        # Small initial residual weight so Step-0 embeddings reflect isotropic 768D RW directions
        nn.init.normal_(self.e_mlp[-1].weight, std=0.02)

    def forward(
        self,
        h_in: torch.Tensor,
        b_in: torch.Tensor,
        delta_in: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast('cuda', enabled=False):
            hf = h_in.float()
            bf = b_in.float()
            df = delta_in.float()
            B, T, D = df.shape

            # Exact pre-LN scale from real B; sign-preserving inverse of ln11_weight (0 where |w|<=1e-6)
            sigma_b = torch.sqrt(bf.var(dim=-1, unbiased=False, keepdim=True) + self.ln11_eps)
            safe_inv_w = torch.where(
                self.ln11_weight.abs() > 1e-6,
                1.0 / self.ln11_weight.where(self.ln11_weight.abs() > 1e-6, torch.ones_like(self.ln11_weight)),
                torch.zeros_like(self.ln11_weight),
            )
            d_pre = df * safe_inv_w * sigma_b
            d_pre_norm = d_pre.flatten(1).norm(p=2, dim=1, keepdim=True).unsqueeze(-1)
            d_scaled = (d_pre / (d_pre_norm + 1e-8)) * math.sqrt(float(T * D))

            s_amp = df.flatten(1).norm(p=2, dim=1)
            log_s = torch.log(s_amp.clamp_min(1e-6))
            rho = df.norm(p=2, dim=-1, keepdim=True) / (s_amp[:, None, None] + 1e-8)
            h_cent = hf - hf.mean(dim=1, keepdim=True)

            is_cls = torch.zeros((B, T, 1), device=hf.device, dtype=torch.float32)
            is_cls[:, 0, 0] = 1.0
            meta = torch.cat([
                rho * math.sqrt(float(T)),
                torch.log1p(float(T) * rho.square()),
                log_s[:, None, None].expand(B, T, 1),
                is_cls,
            ], dim=-1)

            fh = self.ph(h_cent)
            fd = self.pd(d_scaled)
            fm = self.pmeta(meta)
            tok = self.tok_kv(torch.cat([fh * fd, fh, fd, fm], dim=-1))

            eb = self.e_scale.clamp(0.5, 5.0) * torch.log(rho.squeeze(-1) * math.sqrt(float(T)) + 1e-3)
            eb = eb[:, None, None, :]

            q = self.queries.expand(B, -1, -1)
            q = self.cross1(q, tok, attn_bias=eb)
            q = self.cross2(q, tok, attn_bias=0.5 * eb)
            q = self.q_sab(q)

            # Energy-weighted full-D write & trigger summaries (preserves sign & orientation)
            w_pos = F.softmax(4.0 * torch.log(rho.squeeze(-1) + 1e-4), dim=-1).unsqueeze(-1)
            w_raw = (w_pos * d_scaled).sum(dim=1)
            r_raw = (w_pos * h_cent).sum(dim=1)
            rw_skip = torch.cat([
                F.normalize(self.pw_full(w_raw), p=2, dim=-1, eps=1e-8),
                F.normalize(self.pr_full(r_raw), p=2, dim=-1, eps=1e-8),
            ], dim=-1)

            flat = torch.cat([q.reshape(B, -1), rw_skip, log_s.unsqueeze(-1)], dim=-1)
            return rw_skip + self.e_mlp(flat)


class ProbabilisticSetEncoder(nn.Module):
    """Module 2: 100% Primitive-Independent Set Transformer S_theta({e_{k,i}}) -> vMF(mu, kappa).

    ZERO BatchNorm1d anywhere! Every operation reduces strictly along `dim=1` (the images of
    a single primitive k), guaranteeing exact invariance to batch composition in train() and eval().
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_seeds: int = 4,
        sphere_dim: int = 64,
        kappa_init: float = 200.0,
        kappa_min: float = 5.0,
        kappa_max: float = 4000.0,
        dropout: float = 0.0,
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
        self.mu_skip = nn.Linear(embed_dim, sphere_dim, bias=False)
        nn.init.orthogonal_(self.mu_skip.weight)

        self.mu_mlp = nn.Sequential(
            nn.LayerNorm(pool_dim),
            nn.Linear(pool_dim, 256),
            nn.Tanh(),
            nn.Linear(256, sphere_dim, bias=False),
        )
        nn.init.orthogonal_(self.mu_mlp[-1].weight, gain=0.1)

        self.kappa_head = nn.Sequential(
            nn.LayerNorm(pool_dim + hidden_dim),
            nn.Linear(pool_dim + hidden_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        k_bias = max(float(kappa_init) - self.kappa_min, 0.1)
        nn.init.zeros_(self.kappa_head[-1].weight)
        nn.init.constant_(self.kappa_head[-1].bias, k_bias)

    def forward(self, e_set: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast('cuda', enabled=False):
            ef = e_set.float()
            B = int(ef.shape[0])
            e_mean_raw = ef.mean(dim=1)
            h = self.in_proj(ef)
            h = self.sab1(h)
            h = self.sab2(h)
            h_mean = h.mean(dim=1)
            h_std = h.std(dim=1, unbiased=False)
            seeds = self.pma_seeds.expand(B, -1, -1)
            pma_out = self.pma(seeds, h).reshape(B, -1)
            c_mu = torch.cat([pma_out, h_mean], dim=-1)

            raw_mu = self.mu_skip(e_mean_raw) + self.mu_mlp(c_mu)
            mu = F.normalize(raw_mu, p=2, dim=-1, eps=1e-8)

            raw_k = self.kappa_head(torch.cat([c_mu, h_std], dim=-1)).squeeze(-1)
            kappa = (F.softplus(raw_k) + self.kappa_min).clamp(self.kappa_min, self.kappa_max)
            return mu, kappa


class FunctionalPredictor(nn.Module):
    """Module 3: Exact native-mechanism predictor G_psi(H_q, B_q, z) -> (delta_hat, v_hat, s_hat).

    Polar-parameterized `(r_dir, r_scale, b_hat, w_dir, w_scale)` driven strictly by `z`,
    passed through the EXACT SAME `apply_ln11_intervention` as Teacher.
    ZERO U0 inversion, ZERO clamping of ln11_weight, ZERO post-LN amplitude fudge, ZERO tok bypass.
    """

    def __init__(
        self,
        ln11_weight: torch.Tensor,
        ln11_bias: torch.Tensor,
        ln11_eps: float = 1e-5,
        d_model: int = 768,
        sphere_dim: int = 64,
        hidden_dim: int = 512,
        num_rank: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.sphere_dim = int(sphere_dim)
        self.num_rank = int(num_rank)
        self.ln11_eps = float(ln11_eps)

        # Raw untouched ln11 buffers
        self.register_buffer('ln11_weight', ln11_weight.detach().float().clone())
        self.register_buffer('ln11_bias', ln11_bias.detach().float().clone())

        self.z_net = nn.Sequential(
            nn.Linear(sphere_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        R = self.num_rank
        self.r_dir_head = nn.Linear(hidden_dim, R * d_model)
        self.r_scale_head = nn.Linear(hidden_dim, R)
        self.b_head = nn.Linear(hidden_dim, R)
        self.w_dir_head = nn.Linear(hidden_dim, R * d_model)
        self.w_scale_head = nn.Linear(hidden_dim, R)

        # Smooth polar init: ||r_hat|| ~ 1.05, b_hat ~ -0.30, ||w_hat|| ~ 0.20
        nn.init.orthogonal_(self.r_dir_head.weight)
        nn.init.zeros_(self.r_dir_head.bias)
        nn.init.zeros_(self.r_scale_head.weight)
        nn.init.constant_(self.r_scale_head.bias, 0.55)
        nn.init.zeros_(self.b_head.weight)
        nn.init.constant_(self.b_head.bias, -0.30)
        nn.init.orthogonal_(self.w_dir_head.weight)
        nn.init.zeros_(self.w_dir_head.bias)
        nn.init.zeros_(self.w_scale_head.weight)
        nn.init.constant_(self.w_scale_head.bias, -1.50)

    def forward_from_effect(
        self,
        b_q: torch.Tensor,
        effect: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact shared LayerNorm intervention for a given pre-LN effect."""
        with torch.amp.autocast('cuda', enabled=False):
            delta, _u0, v, s = apply_ln11_intervention(
                b_q, effect, self.ln11_weight, self.ln11_bias, self.ln11_eps
            )
            return delta, v, s

    def predict_rw_params(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zf = self.z_net(z.float())
        N = int(zf.shape[0])
        R = self.num_rank
        D = self.d_model
        r_dir = F.normalize(self.r_dir_head(zf).reshape(N, R, D), p=2, dim=-1, eps=1e-8)
        r_scale = F.softplus(self.r_scale_head(zf)) + 0.05
        b_hat = self.b_head(zf)
        w_dir = F.normalize(self.w_dir_head(zf).reshape(N, R, D), p=2, dim=-1, eps=1e-8)
        w_scale = F.softplus(self.w_scale_head(zf))
        return r_dir * r_scale.unsqueeze(-1), b_hat, w_dir * w_scale.unsqueeze(-1)

    def forward(
        self,
        h_q: torch.Tensor,
        b_q: torch.Tensor,
        z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast('cuda', enabled=False):
            r_hat, b_hat, w_hat = self.predict_rw_params(z)
            pre = torch.einsum('ntd,nrd->ntr', h_q.float(), r_hat) + b_hat.unsqueeze(1)
            act = quick_gelu_exact(pre)
            effect = torch.einsum('ntr,nrd->ntd', act, w_hat) / float(self.num_rank)
            return self.forward_from_effect(b_q, effect)


class SphericalNeuralProcess(nn.Module):
    """Unified aligned Spherical Neural Process wrapper (zero BatchNorm, exact LN11)."""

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
        pred_hidden_dim: int = 512,
        num_rank: int = 1,
        kappa_init: float = 200.0,
        kappa_min: float = 5.0,
        kappa_max: float = 4000.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = TransformationEncoder(
            ln11_weight=ln11_weight, ln11_eps=ln11_eps,
            d_model=d_model, attn_dim=attn_dim, num_heads=num_heads,
            num_queries=num_queries, embed_dim=embed_dim, dropout=dropout,
        )
        self.set_encoder = ProbabilisticSetEncoder(
            embed_dim=embed_dim, hidden_dim=set_hidden_dim, num_heads=num_heads,
            num_seeds=set_seeds, sphere_dim=sphere_dim,
            kappa_init=kappa_init, kappa_min=kappa_min, kappa_max=kappa_max, dropout=dropout,
        )
        self.predictor = FunctionalPredictor(
            ln11_weight=ln11_weight, ln11_bias=ln11_bias, ln11_eps=ln11_eps,
            d_model=d_model, sphere_dim=sphere_dim, hidden_dim=pred_hidden_dim, num_rank=num_rank,
        )

    def infer_distribution(
        self,
        h: torch.Tensor,
        b: torch.Tensor,
        delta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [B, N, T, D] observations -> (mu [B, d], kappa [B], e_obs [B, N, E])."""
        B, N, T, D = h.shape
        e_flat = self.encoder(
            h.reshape(B * N, T, D),
            b.reshape(B * N, T, D),
            delta.reshape(B * N, T, D),
        )
        e_set = e_flat.reshape(B, N, -1)
        mu, kappa = self.set_encoder(e_set)
        return mu, kappa, e_set

    def forward_episode(
        self,
        h_ctx: torch.Tensor, b_ctx: torch.Tensor, delta_ctx: torch.Tensor,
        h_qry: torch.Tensor, b_qry: torch.Tensor, delta_qry: torch.Tensor,
        *,
        deterministic_center: bool = False,
        use_context_posterior: bool = True,
        n_mc: int = 2,
        beta_kl: float = 0.005,
    ) -> Tuple[torch.Tensor, dict]:
        """Aligned episode forward pass.

        - `deterministic_center=True`: uses `z = mu_c` (zero query leakage, zero early vMF noise).
        - `deterministic_center=False, use_context_posterior=True`: samples `z ~ q(z|C_k)` directly
          (train-test posterior match).
        - `deterministic_center=False, use_context_posterior=False`: classic NP posterior
          `z ~ q(z|C_k U Q_k)` with `KL(q_{C+Q} || q_C)`.
        """
        B, n_ctx, T, D = h_ctx.shape
        n_qry = int(h_qry.shape[1])

        e_ctx = self.encoder(
            h_ctx.reshape(B * n_ctx, T, D),
            b_ctx.reshape(B * n_ctx, T, D),
            delta_ctx.reshape(B * n_ctx, T, D),
        ).reshape(B, n_ctx, -1)
        mu_c, k_c = self.set_encoder(e_ctx)

        hq_flat = h_qry.reshape(B * n_qry, T, D)
        bq_flat = b_qry.reshape(B * n_qry, T, D)
        dq_flat = delta_qry.reshape(B * n_qry, T, D)

        if deterministic_center:
            z_exp = mu_c.unsqueeze(1).expand(B, n_qry, -1).reshape(B * n_qry, -1)
            d_hat, _v_hat, _s_hat = self.predictor(hq_flat, bq_flat, z_exp)
            loss_func, rel_per, cos_f, log_s_mae = functional_relative_loss(d_hat, dq_flat)
            loss_kl = torch.zeros((), device=h_qry.device, dtype=torch.float32)
            total_loss = loss_func
            mu_cq, k_cq = mu_c.detach(), k_c.detach()
        else:
            if use_context_posterior:
                mu_s, k_s = mu_c, k_c
                # Weak isotropic uniform KL only if beta_kl > 0 (keeps κ finite without query leakage)
                mu_cq, k_cq = mu_c.detach(), k_c.detach()
                k_prior = torch.zeros_like(k_c)
                loss_kl = vmf_kl_divergence(mu_c, k_c, mu_c.detach(), k_prior).mean()
            else:
                e_qry = self.encoder(
                    hq_flat, bq_flat, dq_flat,
                ).reshape(B, n_qry, -1)
                mu_cq, k_cq = self.set_encoder(torch.cat([e_ctx, e_qry], dim=1))
                mu_s, k_s = mu_cq, k_cq
                loss_kl = vmf_kl_divergence(mu_cq, k_cq, mu_c, k_c).mean()

            z_mc = vmf_rsample(mu_s, k_s, n_samples=n_mc)
            loss_sum = torch.zeros((), device=h_qry.device, dtype=torch.float32)
            cos_sum = torch.zeros((), device=h_qry.device, dtype=torch.float32)
            lsm_sum = torch.zeros((), device=h_qry.device, dtype=torch.float32)
            for m in range(int(n_mc)):
                zm_exp = z_mc[:, m, :].unsqueeze(1).expand(B, n_qry, -1).reshape(B * n_qry, -1)
                d_hat, _v_hat, _s_hat = self.predictor(hq_flat, bq_flat, zm_exp)
                l_f, _rel_p, c_f, ls_m = functional_relative_loss(d_hat, dq_flat)
                loss_sum = loss_sum + l_f
                cos_sum = cos_sum + c_f.mean()
                lsm_sum = lsm_sum + ls_m
            inv_mc = 1.0 / float(max(int(n_mc), 1))
            loss_func = loss_sum * inv_mc
            cos_f = cos_sum * inv_mc
            log_s_mae = lsm_sum * inv_mc
            total_loss = loss_func + float(beta_kl) * loss_kl

        with torch.no_grad():
            if B > 1:
                off = ~torch.eye(B, dtype=torch.bool, device=mu_c.device)
                pw_mu = float((mu_c.detach() @ mu_c.detach().T)[off].mean())
            else:
                pw_mu = 0.0

        stats = {
            'loss_total': float(total_loss.detach()),
            'loss_rel': float(loss_func.detach()),
            'loss_kl': float(loss_kl.detach()),
            'cos_mean': float(cos_f.detach().mean() if cos_f.ndim > 0 else cos_f.detach()),
            'log_s_mae': float(log_s_mae.detach()),
            'kappa_c_mean': float(k_c.detach().mean()),
            'kappa_cq_mean': float(k_cq.detach().mean()),
            'mu_dot_cq_c': float((mu_cq.detach() * mu_c.detach()).sum(dim=-1).mean()),
            'pw_mu_offdiag': pw_mu,
        }
        return total_loss, stats


def functional_relative_loss(
    delta_hat: torch.Tensor,
    delta_true: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact relative Frobenius functional loss: ||Delta_hat - Delta||_F^2 / (||Delta||_F^2 + 1e-6)."""
    dh = delta_hat.float().flatten(1)
    dt = delta_true.float().flatten(1)
    err_sq = (dh - dt).square().sum(dim=1)
    true_sq = dt.square().sum(dim=1)
    rel = err_sq / (true_sq + 1e-6)
    cos_f = F.cosine_similarity(dh, dt, dim=-1, eps=1e-8)
    s_hat = dh.norm(p=2, dim=1)
    s_true = dt.norm(p=2, dim=1)
    log_s_mae = (torch.log(s_hat.clamp_min(1e-6)) - torch.log(s_true.clamp_min(1e-6))).abs().mean()
    return rel.mean(), rel.detach(), cos_f.detach(), log_s_mae.detach()


class DeterministicFunctionalEncoder(nn.Module):
    """Stage-2 v2 primitive-independent deterministic encoder: (H_e, B_{e,-k}, Delta_{e,k}) -> z_k in S^63.

    Zero BatchNorm modules, zero Task/Layer/Primitive IDs, zero raw RW inputs, zero ln11_weight clamping.
    Uses peak-magnitude token anchor alignment to preserve signed QuickGELU two-lobe token profiles
    and combines them with 4-head learned token gating over all 197 tokens.
    """

    def __init__(
        self,
        ln11_weight: torch.Tensor,
        ln11_eps: float = 1e-5,
        d_model: int = 768,
        sphere_dim: int = 64,
        n_heads_gate: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.sphere_dim = int(sphere_dim)
        self.n_heads_gate = int(n_heads_gate)
        self.ln11_eps = float(ln11_eps)
        self.register_buffer('ln11_weight', ln11_weight.detach().float().clone())

        # Learned 4-head token gate over all 197 tokens
        self.tok_gate = nn.Sequential(
            nn.Linear(d_model * 2 + 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, n_heads_gate),
        )
        # Signed summary + 4-head pooled full-D orthogonal projections
        pool_d = d_model * (n_heads_gate + 1)
        self.w_proj = nn.Linear(pool_d, 256, bias=False)
        self.h_proj = nn.Linear(pool_d, 256, bias=False)
        nn.init.orthogonal_(self.w_proj.weight)
        nn.init.orthogonal_(self.h_proj.weight)

        self.skip_z = nn.Linear(512, sphere_dim, bias=False)
        nn.init.orthogonal_(self.skip_z.weight)

        self.img_mlp = nn.Sequential(
            nn.LayerNorm(512 + 3),
            nn.Linear(512 + 3, 256),
            nn.GELU(),
            nn.Linear(256, 256),
        )
        self.set_attn = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.set_head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, sphere_dim, bias=False),
        )
        # Zero-init residual head so Step-0 sphere coordinates reflect isotropic orthogonal skip_z
        nn.init.zeros_(self.set_head[-1].weight)

    def forward(
        self,
        h: torch.Tensor,
        b_minus: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast('cuda', enabled=False):
            B, N, T, D = delta.shape
            hf = h.reshape(B * N, T, D).float()
            bf = b_minus.reshape(B * N, T, D).float()
            df = delta.reshape(B * N, T, D).float()

            sigma_b = torch.sqrt(bf.var(dim=-1, unbiased=False, keepdim=True) + self.ln11_eps)
            abs_w = self.ln11_weight.abs()
            safe_inv = torch.where(
                abs_w > 1e-6,
                1.0 / self.ln11_weight.where(abs_w > 1e-6, torch.ones_like(self.ln11_weight)),
                torch.zeros_like(self.ln11_weight),
            )
            d_pre = df * safe_inv * sigma_b
            d_pre_f = d_pre.flatten(1).norm(p=2, dim=1)  # [B*N]
            d_unit = (d_pre / (d_pre_f[:, None, None] + 1e-8)) * math.sqrt(float(T))

            s_img = df.flatten(1).norm(p=2, dim=1)
            log_s = torch.log(s_img.clamp_min(1e-6))
            rho = df.norm(p=2, dim=-1, keepdim=True) / (s_img[:, None, None] + 1e-8)
            h_cent = (hf - hf.mean(dim=1, keepdim=True)) * 0.02

            # Peak-magnitude token anchor alignment for signed QuickGELU two-lobe profile
            tok_norms = d_pre.norm(p=2, dim=-1)  # [B*N, T]
            t_star = tok_norms.argmax(dim=1)     # [B*N]
            batch_idx = torch.arange(B * N, device=d_pre.device)
            u_star = F.normalize(d_pre[batch_idx, t_star], p=2, dim=-1, eps=1e-8)  # [B*N, D]
            signed_a = torch.einsum('ntd,nd->nt', d_pre, u_star) / (d_pre_f.unsqueeze(-1) + 1e-8)  # [B*N, T]
            signed_a_c = signed_a - signed_a.mean(dim=1, keepdim=True)
            w_signed = torch.einsum('nt,ntd->nd', signed_a, d_pre)
            r_signed = torch.einsum('nt,ntd->nd', signed_a_c, h_cent)

            gate_in = torch.cat([
                h_cent,
                d_unit,
                signed_a.unsqueeze(-1) * math.sqrt(float(T)),
                rho * math.sqrt(float(T)),
                log_s[:, None, None].expand(-1, T, 1),
            ], dim=-1)
            logits = self.tok_gate(gate_in) + 2.0 * torch.log(rho * math.sqrt(float(T)) + 1e-2)
            attn = F.softmax(logits, dim=1)  # [B*N, T, M]

            w_att = torch.einsum('ntm,ntd->nmd', attn, d_unit).reshape(B * N, self.n_heads_gate * D)
            h_att = torch.einsum('ntm,ntd->nmd', attn, h_cent).reshape(B * N, self.n_heads_gate * D)
            w_cat = torch.cat([w_att, w_signed / (w_signed.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(float(self.n_heads_gate))], dim=-1)
            h_cat = torch.cat([h_att, r_signed / (r_signed.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(float(self.n_heads_gate))], dim=-1)

            wh = torch.cat([
                F.normalize(self.w_proj(w_cat), p=2, dim=-1, eps=1e-8),
                F.normalize(self.h_proj(h_cat), p=2, dim=-1, eps=1e-8),
            ], dim=-1)
            signed_neg_frac = (signed_a < 0.0).float().mean(dim=1, keepdim=True)
            feat = torch.cat([
                wh,
                log_s.unsqueeze(-1),
                rho.max(dim=1).values,
                signed_neg_frac,
            ], dim=-1)
            e_img = self.img_mlp(feat).reshape(B, N, 256)
            wh_mean = wh.reshape(B, N, 512).mean(dim=1)

            w_set = F.softmax(self.set_attn(e_img), dim=1)
            e_att = (w_set * e_img).sum(dim=1)
            e_mean = e_img.mean(dim=1)
            raw_z = self.skip_z(wh_mean) + self.set_head(torch.cat([e_att, e_mean], dim=-1))
            return F.normalize(raw_z, p=2, dim=-1, eps=1e-8)


class ClosedLoopFunctionalModel(nn.Module):
    """Stage-2 v2 wrapper: DeterministicFunctionalEncoder + Step-0 calibrated FunctionalPredictor."""

    def __init__(
        self,
        ln11_weight: torch.Tensor,
        ln11_bias: torch.Tensor,
        ln11_eps: float = 1e-5,
        d_model: int = 768,
        sphere_dim: int = 64,
        pred_hidden_dim: int = 512,
        num_rank: int = 1,
    ) -> None:
        super().__init__()
        self.encoder = DeterministicFunctionalEncoder(
            ln11_weight=ln11_weight, ln11_eps=ln11_eps, d_model=d_model, sphere_dim=sphere_dim,
        )
        self.predictor = FunctionalPredictor(
            ln11_weight=ln11_weight, ln11_bias=ln11_bias, ln11_eps=ln11_eps,
            d_model=d_model, sphere_dim=sphere_dim, hidden_dim=pred_hidden_dim, num_rank=num_rank,
        )
        # Calibrate Step-0 predictor scales to match true B10 RW medians (||r||~0.36, b~-0.40, ||w||~0.13)
        with torch.no_grad():
            self.predictor.r_scale_head.bias.fill_(-1.0)
            self.predictor.b_head.bias.fill_(-0.40)
            self.predictor.w_scale_head.bias.fill_(-2.0)

    def encode(self, h: torch.Tensor, b_minus: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self.encoder(h, b_minus, delta)

    def predict(
        self,
        h_q: torch.Tensor,
        b_minus_q: torch.Tensor,
        z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.predictor(h_q, b_minus_q, z)


def compute_query_set_prediction_loss(
    d_hat_bq: torch.Tensor,
    d_true_bq: torch.Tensor,
    *,
    mode: str = 'qset_dir_energy',
    amp_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Query-set energy-normalized exact-LN11 prediction loss.

    Args:
      d_hat_bq, d_true_bq: [B, N_qry, T, D]
      mode:
        - 'qset_rel': exact user formula sum_q ||d_hat - d_true||^2 / (sum_q ||d_true||^2 + 1e-6)
        - 'qset_dir_energy': (1 - cos_F) + (amp_weight / 4) * (log(E_hat / E_true))^2
          (exact same global zero d_hat == d_true, avoids the alpha -> 0 absorbing saddle).
    """
    B = int(d_hat_bq.shape[0])
    dh = d_hat_bq.float().reshape(B, -1)
    dt = d_true_bq.float().reshape(B, -1)
    err_sq = (dh - dt).square().sum(dim=-1)
    true_sq = dt.square().sum(dim=-1)
    pred_sq = dh.square().sum(dim=-1)
    qset_rel = err_sq / (true_sq + 1e-6)
    cos_q = F.cosine_similarity(dh, dt, dim=-1, eps=1e-8)
    log_e_diff = torch.log(pred_sq.clamp_min(1e-8)) - torch.log(true_sq.clamp_min(1e-8))
    l_amp = 0.25 * log_e_diff.square()

    # Optimal scalar scale diagnostic alpha* = max(0, <dh, dt> / ||dh||^2)
    alpha_opt = ((dh * dt).sum(dim=-1) / (pred_sq + 1e-8)).clamp_min(0.0)
    opt_rel = (1.0 - cos_q.clamp_min(0.0).square())

    if mode == 'qset_rel':
        loss = qset_rel.mean()
    elif mode == 'qset_dir_energy':
        loss = (1.0 - cos_q + float(amp_weight) * l_amp).mean()
    else:
        raise ValueError(f'Unknown prediction loss mode: {mode}')

    metrics = {
        'qset_rel': qset_rel.detach().mean(),
        'qset_rel_opt_scale': opt_rel.detach().mean(),
        'qset_cos': cos_q.detach().mean(),
        'log_e_mae': log_e_diff.detach().abs().mean(),
        'alpha_opt_mean': alpha_opt.detach().mean(),
    }
    return loss, metrics


def compute_coactive_geo_loss(
    z_b: torch.Tensor,
    deltas_b: torch.Tensor,
    active_b: torch.Tensor,
) -> Tuple[torch.Tensor, float, int]:
    """Co-active pairwise functional similarity loss on shared anchor probe states.

    z_b:      [B, d] unit coordinates on S^{d-1}
    deltas_b: [B, T, D] exact native-ablation deltas on a single shared anchor state x_a
    active_b: [B] bool mask indicating ||Delta_i(x_a)||_F >= active_thr

    Strictly ignores any pair (i, j) where either primitive is inactive on x_a!
    """
    B = int(z_b.shape[0])
    if B < 2:
        return torch.zeros((), device=z_b.device, dtype=torch.float32), 0.0, 0
    df = deltas_b.float().reshape(B, -1)
    energies = df.square().sum(dim=-1)
    s_mat = (2.0 * (df @ df.T)) / (energies[:, None] + energies[None, :] + 1e-8)
    g_mat = z_b.float() @ z_b.float().T
    off = ~torch.eye(B, dtype=torch.bool, device=z_b.device)
    act = active_b.to(device=z_b.device, dtype=torch.bool)
    pair_mask = off & act[:, None] & act[None, :]
    n_pairs = int(pair_mask.sum().item())
    if n_pairs == 0:
        return torch.zeros((), device=z_b.device, dtype=torch.float32), 0.0, 0
    sq_err = (g_mat[pair_mask] - s_mat.detach()[pair_mask]).square().mean()
    s_std = float(s_mat[pair_mask].detach().std().item()) if n_pairs > 1 else 0.0
    return sq_err, s_std, n_pairs


def collect_step_telemetry(
    model: ClosedLoopFunctionalModel,
    z_k: torch.Tensor,
    a_true_q: torch.Tensor,
    d_true_q: torch.Tensor,
    h_q: torch.Tensor,
    d_hat_q: torch.Tensor,
) -> Dict[str, float]:
    """Record true/predicted gates, RW norms, functional delta norms, pw_z, and module grad norms."""
    def _gn(module: nn.Module) -> float:
        s = 0.0
        for p in module.parameters():
            if p.grad is not None:
                s += float(p.grad.detach().float().square().sum().item())
        return math.sqrt(s)

    with torch.no_grad():
        r_hat, b_hat, w_hat = model.predictor.predict_rw_params(z_k.detach())
        n_q_tot = int(h_q.shape[0])
        B = int(z_k.shape[0])
        n_qry = n_q_tot // max(B, 1)
        r_exp = r_hat.unsqueeze(1).expand(B, n_qry, -1, -1).reshape(n_q_tot, 1, -1)
        b_exp = b_hat.unsqueeze(1).expand(B, n_qry, -1).reshape(n_q_tot, 1)
        pre_hat = torch.einsum('ntd,nkd->nt', h_q.float(), r_exp) + b_exp
        a_hat = quick_gelu_exact(pre_hat)

        at = a_true_q.detach().float()
        dt_n = d_true_q.detach().float().flatten(1).norm(dim=1)
        dh_n = d_hat_q.detach().float().flatten(1).norm(dim=1)
        if B > 1:
            off = ~torch.eye(B, dtype=torch.bool, device=z_k.device)
            pw = (z_k.detach() @ z_k.detach().T)[off]
            pw_mean, pw_std = float(pw.mean().item()), float(pw.std().item())
        else:
            pw_mean, pw_std = 0.0, 0.0
        return {
            'true_gate_abs_mean': round(float(at.abs().mean().item()), 4),
            'true_gate_max_mean': round(float(at.abs().max(dim=1).values.mean().item()), 4),
            'true_pos_frac': round(float((at > 0.0).float().mean().item()), 4),
            'true_neg_frac': round(float((at < 0.0).float().mean().item()), 4),
            'pred_gate_abs_mean': round(float(a_hat.abs().mean().item()), 4),
            'pred_gate_max_mean': round(float(a_hat.abs().max(dim=1).values.mean().item()), 4),
            'pred_pos_frac': round(float((a_hat > 0.0).float().mean().item()), 4),
            'r_hat_norm_mean': round(float(r_hat.norm(dim=-1).mean().item()), 4),
            'b_hat_mean': round(float(b_hat.mean().item()), 4),
            'w_hat_norm_mean': round(float(w_hat.norm(dim=-1).mean().item()), 4),
            'true_delta_norm_mean': round(float(dt_n.mean().item()), 4),
            'pred_delta_norm_mean': round(float(dh_n.mean().item()), 4),
            'amp_ratio_pred_over_true': round(float(dh_n.mean().item() / max(float(dt_n.mean().item()), 1e-8)), 4),
            'pw_z_offdiag_mean': round(pw_mean, 4),
            'pw_z_offdiag_std': round(pw_std, 4),
            'grad_enc_tok_gate': round(_gn(model.encoder.tok_gate), 5),
            'grad_enc_proj': round(math.hypot(_gn(model.encoder.w_proj), _gn(model.encoder.h_proj)), 5),
            'grad_enc_set': round(math.hypot(_gn(model.encoder.set_attn), _gn(model.encoder.set_head)), 5),
            'grad_pred_z_net': round(_gn(model.predictor.z_net), 5),
            'grad_pred_r_dir': round(_gn(model.predictor.r_dir_head), 5),
            'grad_pred_w_dir': round(_gn(model.predictor.w_dir_head), 5),
            'grad_pred_r_scale': round(_gn(model.predictor.r_scale_head), 5),
            'grad_pred_w_scale': round(_gn(model.predictor.w_scale_head), 5),
        }

