"""
MHRON 8.0 Stage I (v1.1): Adaptive Sparse Differential Transcoder (Single-Task, Single-Block, Flat Primitives).

Strictly faithful to Transcoder (Dunefsky et al., 2024) + JumpReLU SAE (Rajamanoharan et al., 2024):
  - Flat [K_cur, d_model] differential RW primitives (ZERO capability groups, ZERO fixed width cap).
  - Canonical normalized residual coordinates (P0 2.1):
      q_l      = (h_ln2 - ln2_b) / ln2_w
      h_tilde  = (q_l - h_bar_mean) / h_bar_rms
      theta_i  = (e_can, e0_can, w_can, b_can, b0_can, lam, tau) in R^{2308}
    with LayerScale ls2 absorbed ONCE into w_can and c_bias, and lam == 0.0 zeroing e0_can/b0_can.
  - Positive JumpReLU log-threshold parameterization: tau = exp(log_tau), calibrated from |r| scale
    so d a / d log_tau != 0 (avoiding tau=0 dead threshold gradient).
  - Explicit provenance metadata (primitive_id, source_native_index, source_rw_type, source_expert, source_block)
    for Stage II/III tracing WITHOUT entering any encoder.
  - Exact 2 * N_nat full native differential decomposition reference builder.
"""

import argparse
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRATCH_ROOT = os.path.dirname(_HERE)
_V60_DIR = os.path.join(_SCRATCH_ROOT, "mhron_v60")
_V70_DIR = os.path.join(_SCRATCH_ROOT, "mhron_v70")
for _d in (_V60_DIR, _V70_DIR):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

try:
    from mhron60_common import disable_tf32  # noqa: E402
    from rw_set_lorentz import native_gelu  # noqa: E402
    from capability_lorentz_net import (  # noqa: E402
        TwoSidedL0GateFn,
        TwoSidedMagGateFn,
        safe_signed_scale,
    )
except ModuleNotFoundError as _e:
    if _e.name != "src":
        raise

    def disable_tf32() -> None:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    def native_gelu(u: torch.Tensor) -> torch.Tensor:
        return u * torch.sigmoid(1.702 * u)

    def safe_signed_scale(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return torch.where(w >= 0.0, w.clamp_min(eps), w.clamp_max(-eps))

    class TwoSidedMagGateFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, delta: torch.Tensor, tau: torch.Tensor, eps_tau: float = 0.05) -> torch.Tensor:
            d_f, t_f = delta.float(), tau.float()
            mask = (d_f.abs() > t_f).float()
            ctx.save_for_backward(d_f, t_f, mask)
            ctx.eps_tau = float(eps_tau)
            return d_f * mask

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            d_f, t_f, mask = ctx.saved_tensors
            eps_tau = ctx.eps_tau
            g_f = grad_out.float()
            rect = ((d_f.abs() - t_f).abs() < (0.5 * eps_tau)).float() / eps_tau
            reduce_dims = tuple(range(d_f.ndim - 1))
            grad_tau = -(g_f * d_f.sign() * t_f * rect).sum(dim=reduce_dims)
            return g_f * mask, grad_tau, None

    class TwoSidedL0GateFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, delta: torch.Tensor, tau: torch.Tensor, eps_tau: float = 0.05) -> torch.Tensor:
            d_f, t_f = delta.float(), tau.float()
            ctx.save_for_backward(d_f, t_f)
            ctx.eps_tau = float(eps_tau)
            return (d_f.abs() > t_f).float()

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            d_f, t_f = ctx.saved_tensors
            eps_tau = ctx.eps_tau
            g_f = grad_out.float()
            rect = ((d_f.abs() - t_f).abs() < (0.5 * eps_tau)).float() / eps_tau
            reduce_dims = tuple(range(d_f.ndim - 1))
            grad_tau = -(g_f * rect).sum(dim=reduce_dims)
            return None, grad_tau, None


PARAM_NAMES_1D = (
    "E_raw",
    "E_ref_raw",
    "D_raw",
    "log_g",
    "b_enc",
    "log_g_ref",
    "b_ref",
    "lam_diff",
    "s",
    "log_tau",
)

RW_TYPE_READ_SHIFT = 0
RW_TYPE_WRITE_SHIFT = 1
RW_TYPE_RESIDUAL_SYN = 2
RW_TYPE_NAMES = {0: "read_shift", 1: "write_shift", 2: "residual_syn"}

TAU_MIN = 1e-4
TAU_MAX = 2.0


class AdaptiveDiffTranscoder(nn.Module):
    """
    Single-task, single-block Adaptive Sparse Differential Transcoder:
      delta_F(h) ~= sum_{i=1}^{K_cur} a_i(h) * s_i * d_hat_i + c_bias
    All operations run in strict FP32 (autocast disabled).
    """

    def __init__(
        self,
        k_init: int = 512,
        d_model: int = 768,
        n_native: int = 3072,
        eps_tau: float = 0.03,
        init_tau: float = 0.01,
        source_expert: str = "Cars",
        source_block: str = "B10",
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_native = int(n_native)
        self.eps_tau = float(eps_tau)
        self.init_tau_val = float(max(TAU_MIN, min(TAU_MAX, init_tau)))
        self.source_expert = str(source_expert)
        self.source_block = str(source_block)
        self.next_primitive_id = int(k_init)
        K = int(k_init)

        self.E_raw = nn.Parameter(F.normalize(torch.randn(K, self.d_model, dtype=torch.float32), dim=-1))
        self.E_ref_raw = nn.Parameter(F.normalize(torch.randn(K, self.d_model, dtype=torch.float32), dim=-1))
        self.D_raw = nn.Parameter(F.normalize(torch.randn(K, self.d_model, dtype=torch.float32), dim=-1))
        self.log_g = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.b_enc = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.log_g_ref = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.b_ref = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.lam_diff = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.s = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        self.log_tau = nn.Parameter(torch.full((K,), math.log(self.init_tau_val), dtype=torch.float32))

        self.register_buffer("ln2_w", torch.ones(self.d_model, dtype=torch.float32))
        self.register_buffer("ln2_b", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("h_bar_mean", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("h_bar_rms", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ls2", torch.ones(self.d_model, dtype=torch.float32))
        self.register_buffer("c_bias", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("ungated_mask", torch.ones(K, dtype=torch.bool))
        self.register_buffer("used_native_read", torch.zeros(self.n_native, dtype=torch.bool))
        self.register_buffer("used_native_write", torch.zeros(self.n_native, dtype=torch.bool))

        # Provenance metadata buffers (not fed into any Stage II geometric encoder)
        self.register_buffer("primitive_id", torch.arange(K, dtype=torch.long))
        self.register_buffer("source_native_index", torch.full((K,), -1, dtype=torch.long))
        self.register_buffer("source_rw_type", torch.full((K,), RW_TYPE_RESIDUAL_SYN, dtype=torch.int8))

    @property
    def K_cur(self) -> int:
        return int(self.E_raw.shape[0])

    def effective_tau(self) -> torch.Tensor:
        """Strictly positive JumpReLU threshold tau = exp(log_tau) clamped to [TAU_MIN, TAU_MAX]."""
        return torch.exp(self.log_tau.float().clamp(math.log(TAU_MIN), math.log(TAU_MAX)))

    def to_canonical_q(self, h_ln2: torch.Tensor) -> torch.Tensor:
        """Transform post-LN2 hidden states [..., d_model] to canonical normalized residual coords q_l."""
        with torch.amp.autocast(device_type=h_ln2.device.type, enabled=False):
            return (h_ln2.float() - self.ln2_b.float()) / safe_signed_scale(self.ln2_w.float(), 1e-6)

    def to_h_tilde(self, h_ln2: torch.Tensor) -> torch.Tensor:
        """Transform post-LN2 hidden states [..., d_model] into zero-mean RMS-normalized training coords."""
        with torch.amp.autocast(device_type=h_ln2.device.type, enabled=False):
            q_l = self.to_canonical_q(h_ln2)
            return (q_l - self.h_bar_mean.float()) / self.h_bar_rms.float().clamp_min(1e-6)

    def forward(
        self,
        h_ln2: torch.Tensor,
        include_bias: bool = True,
        return_details: bool = False,
    ):
        """
        Strict FP32 forward pass:
          - Returns dF_hat [..., d_model] if return_details=False.
          - Returns dict with dF_hat, a, l0, l0_loss, r, d_hat, w_can, u, u_ref, tau if return_details=True.
        """
        dev = h_ln2.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            lead_shape = h_ln2.shape[:-1]
            h_flat = h_ln2.float().reshape(-1, self.d_model)
            N = int(h_flat.shape[0])
            K = self.K_cur

            if K == 0:
                dF_hat = (
                    self.c_bias.float().view(1, self.d_model).expand(N, self.d_model).clone()
                    if include_bias
                    else torch.zeros((N, self.d_model), device=dev, dtype=torch.float32)
                ).view(*lead_shape, self.d_model)
                if not return_details:
                    return dF_hat
                z0 = torch.zeros((N, 0), device=dev, dtype=torch.float32)
                return {
                    "dF_hat": dF_hat,
                    "a": z0.view(*lead_shape, 0),
                    "l0": z0.view(*lead_shape, 0),
                    "l0_loss": torch.tensor(0.0, device=dev, dtype=torch.float32),
                    "r": z0.view(*lead_shape, 0),
                    "d_hat": torch.zeros((0, self.d_model), device=dev, dtype=torch.float32),
                    "w_can": torch.zeros((0, self.d_model), device=dev, dtype=torch.float32),
                    "tau": torch.zeros((0,), device=dev, dtype=torch.float32),
                }

            h_tilde = self.to_h_tilde(h_flat)
            e_hat = F.normalize(self.E_raw.float(), dim=-1, eps=1e-8)
            e_ref_hat = F.normalize(self.E_ref_raw.float(), dim=-1, eps=1e-8)
            d_hat = F.normalize(self.D_raw.float(), dim=-1, eps=1e-8)

            g = torch.exp(self.log_g.float())
            g_ref = torch.exp(self.log_g_ref.float())
            lam = self.lam_diff.float().clamp(0.0, 1.5)
            tau = self.effective_tau()
            s = self.s.float()

            e_eff = e_hat * g.unsqueeze(-1)
            e_ref_eff = e_ref_hat * g_ref.unsqueeze(-1)
            u = torch.matmul(h_tilde, e_eff.T) + self.b_enc.float().unsqueeze(0)
            u_ref = torch.matmul(h_tilde, e_ref_eff.T) + self.b_ref.float().unsqueeze(0)

            r = native_gelu(u) - lam.unsqueeze(0) * native_gelu(u_ref)
            a_gated = TwoSidedMagGateFn.apply(r, tau, self.eps_tau)
            l0_gated = TwoSidedL0GateFn.apply(r, tau, self.eps_tau)

            ug = self.ungated_mask.unsqueeze(0)
            if ug.all():
                a = r
                l0 = torch.ones_like(l0_gated)
                l0_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
            elif not ug.any():
                a = a_gated
                l0 = l0_gated
                l0_loss = l0_gated.sum(dim=-1).mean()
            else:
                a = torch.where(ug, r, a_gated)
                l0 = torch.where(ug, torch.ones_like(l0_gated), l0_gated)
                gated_f = (~self.ungated_mask).float().unsqueeze(0)
                l0_loss = (l0_gated * gated_f).sum(dim=-1).mean()

            y_no_bias = torch.matmul(a * s.unsqueeze(0), d_hat)
            dF_hat = y_no_bias + self.c_bias.float().unsqueeze(0) if include_bias else y_no_bias
            dF_out = dF_hat.view(*lead_shape, self.d_model)

            if not return_details:
                return dF_out

            return {
                "dF_hat": dF_out,
                "a": a.view(*lead_shape, K),
                "l0": l0.view(*lead_shape, K),
                "l0_loss": l0_loss,
                "r": r.view(*lead_shape, K),
                "d_hat": d_hat,
                "w_can": s.unsqueeze(-1) * d_hat,
                "u": u.view(*lead_shape, K),
                "u_ref": u_ref.view(*lead_shape, K),
                "tau": tau,
            }

    @torch.no_grad()
    def calibrate_tau_and_eps_(self, h_ln2_sample: torch.Tensor) -> Dict[str, float]:
        """Calibrate init_tau_val and STE kernel bandwidth eps_tau from observed differential |r| scale."""
        if self.K_cur == 0:
            return {"r_pos_med": 0.0, "init_tau": self.init_tau_val, "eps_tau": self.eps_tau}
        det = self.forward(h_ln2_sample.to(self.E_raw.device), include_bias=True, return_details=True)
        r_abs = det["r"].detach().abs().reshape(-1)
        pos = r_abs[r_abs > 1e-6]
        r_med = float(torch.median(pos).item()) if pos.numel() > 0 else 0.05
        init_tau = max(1e-3, min(0.05, 0.05 * r_med))
        eps_tau = max(0.01, min(0.08, 0.15 * r_med))
        self.init_tau_val = float(init_tau)
        self.eps_tau = float(eps_tau)
        self.log_tau.data.fill_(math.log(init_tau))
        return {"r_pos_med": round(r_med, 6), "init_tau": round(init_tau, 6), "eps_tau": round(eps_tau, 6)}

    @torch.no_grad()
    def export_canonical_theta(self) -> torch.Tensor:
        """
        Export canonical parameter matrix [K_cur, 2308] operating directly on q_l = (h_ln2 - ln2_b) / ln2_w
        WITHOUT requiring h_bar_mean, h_bar_rms, or external ls2:
          [e_can (768), e0_can (768), w_can (768), b_can (1), b0_can (1), lam (1), tau (1)]
        When lam == 0.0, e0_can and b0_can are strictly zeroed to remove dead-branch redundancy.
        """
        if self.K_cur == 0:
            return torch.zeros((0, 3 * self.d_model + 4), dtype=torch.float32, device=self.E_raw.device)
        rms = self.h_bar_rms.float().clamp_min(1e-6)
        mu = self.h_bar_mean.float()

        e_hat = F.normalize(self.E_raw.float(), dim=-1, eps=1e-8)
        e_ref_hat = F.normalize(self.E_ref_raw.float(), dim=-1, eps=1e-8)
        d_hat = F.normalize(self.D_raw.float(), dim=-1, eps=1e-8)

        e_can = (torch.exp(self.log_g.float()).unsqueeze(-1) * e_hat) / rms
        b_can = self.b_enc.float() - torch.matmul(e_can, mu)

        lam = self.lam_diff.float().clamp(0.0, 1.5)
        e0_can = (torch.exp(self.log_g_ref.float()).unsqueeze(-1) * e_ref_hat) / rms
        b0_can = self.b_ref.float() - torch.matmul(e0_can, mu)

        active_ref = (lam > 0.0).float()
        e0_can = e0_can * active_ref.unsqueeze(-1)
        b0_can = b0_can * active_ref

        w_can = self.s.float().unsqueeze(-1) * d_hat
        tau_eff = self.effective_tau()
        tau = torch.where(self.ungated_mask, torch.zeros_like(tau_eff), tau_eff)

        return torch.cat(
            [
                e_can,
                e0_can,
                w_can,
                b_can.unsqueeze(-1),
                b0_can.unsqueeze(-1),
                lam.unsqueeze(-1),
                tau.unsqueeze(-1),
            ],
            dim=-1,
        )

    @staticmethod
    def forward_from_canonical_theta(
        q_l: torch.Tensor,
        canonical_theta: torch.Tensor,
        c_bias: Optional[torch.Tensor] = None,
        ungated_mask: Optional[torch.Tensor] = None,
        include_bias: bool = True,
        eps_tau: float = 0.03,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute exported canonical_theta [K, 2308] directly on canonical coordinates q_l [..., 768]."""
        with torch.amp.autocast(device_type=q_l.device.type, enabled=False):
            lead_shape = q_l.shape[:-1]
            qf = q_l.float().reshape(-1, q_l.shape[-1])
            D = int(qf.shape[-1])
            K = int(canonical_theta.shape[0])
            if K == 0:
                out = torch.zeros((qf.shape[0], D), device=qf.device, dtype=torch.float32)
                if include_bias and c_bias is not None:
                    out = out + c_bias.float().view(1, D)
                return out.view(*lead_shape, D), torch.zeros((*lead_shape, 0), device=qf.device, dtype=torch.float32)

            ct = canonical_theta.float()
            e_can = ct[:, :D]
            e0_can = ct[:, D : 2 * D]
            w_can = ct[:, 2 * D : 3 * D]
            b_can = ct[:, 3 * D]
            b0_can = ct[:, 3 * D + 1]
            lam = ct[:, 3 * D + 2].clamp(0.0, 1.5)
            tau = ct[:, 3 * D + 3].clamp(0.0, TAU_MAX)

            u = torch.matmul(qf, e_can.T) + b_can.unsqueeze(0)
            u_ref = torch.matmul(qf, e0_can.T) + b0_can.unsqueeze(0)
            r = native_gelu(u) - lam.unsqueeze(0) * native_gelu(u_ref)
            a_gated = TwoSidedMagGateFn.apply(r, tau, float(eps_tau))
            if ungated_mask is not None and bool(ungated_mask.any().item()):
                a = torch.where(ungated_mask.unsqueeze(0), r, a_gated)
            else:
                a = a_gated
            out = torch.matmul(a, w_can)
            if include_bias and c_bias is not None:
                out = out + c_bias.float().unsqueeze(0)
            return out.view(*lead_shape, D), a.view(*lead_shape, K)

    @torch.no_grad()
    def project_orthogonal_grads_(self) -> None:
        for p in (self.E_raw, self.E_ref_raw, self.D_raw):
            if p.grad is not None and p.numel() > 0:
                u = F.normalize(p.data, dim=-1, eps=1e-8)
                par = (p.grad.data * u).sum(dim=-1, keepdim=True)
                p.grad.data.sub_(par * u)

    @torch.no_grad()
    def project_unit_norms_and_clamp_(self) -> None:
        if self.K_cur == 0:
            return
        self.E_raw.data.copy_(F.normalize(self.E_raw.data, dim=-1, eps=1e-8))
        self.E_ref_raw.data.copy_(F.normalize(self.E_ref_raw.data, dim=-1, eps=1e-8))
        self.D_raw.data.copy_(F.normalize(self.D_raw.data, dim=-1, eps=1e-8))
        self.log_g.data.clamp_(math.log(0.05), math.log(64.0))
        self.log_g_ref.data.clamp_(math.log(0.05), math.log(64.0))
        self.lam_diff.data.clamp_(0.0, 1.5)
        self.log_tau.data.clamp_(math.log(TAU_MIN), math.log(TAU_MAX))

    def _map_native_reads_to_tilde(
        self,
        W_mat: torch.Tensor,
        b_vec: torch.Tensor,
        clamp_gain: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Map post-LN2 linear params (W_mat [M, D], b_vec [M]) to h_tilde unit vector + log_g + b_tilde.
        Returns (e_hat, log_g, b_tilde, n_gain_clipped).
        """
        gamma = safe_signed_scale(self.ln2_w.float(), 1e-6).cpu()
        beta = self.ln2_b.float().cpu()
        mu = self.h_bar_mean.float().cpu()
        rms = float(self.h_bar_rms.float().clamp_min(1e-6).item())
        g_shift = gamma * mu + beta
        w_tilde = rms * (W_mat.float().cpu() * gamma.unsqueeze(0))
        b_tilde = b_vec.float().cpu() + (W_mat.float().cpu() * g_shift.unsqueeze(0)).sum(dim=-1)
        wn_raw = w_tilde.norm(dim=-1)
        n_clipped = int(((wn_raw < 0.05) | (wn_raw > 64.0)).sum().item())
        wn = wn_raw.clamp(0.05, 64.0) if clamp_gain else wn_raw.clamp_min(1e-8)
        return F.normalize(w_tilde, dim=-1, eps=1e-8), torch.log(wn), b_tilde, n_clipped

    @torch.no_grad()
    def init_from_native_rw_(
        self,
        ln2_w: torch.Tensor,
        ln2_b: torch.Tensor,
        h_bar_mean: torch.Tensor,
        h_bar_rms: torch.Tensor,
        ls2: torch.Tensor,
        db2_raw: torch.Tensor,
        dF_rms: float,
        W1_base: torch.Tensor,
        b1_base: torch.Tensor,
        W2_base: torch.Tensor,
        dW1_task: torch.Tensor,
        db1_task: torch.Tensor,
        dW2_task: torch.Tensor,
        I_read_m: torch.Tensor,
        I_write_m: torch.Tensor,
        f_read: float,
        seed: int = 42,
    ) -> Dict[str, object]:
        """Flat ungrouped initialization from single expert's Read-shift & Write-shift decomposition."""
        dev = self.E_raw.device
        K = self.K_cur
        n_nat = int(W1_base.shape[0])
        assert n_nat == self.n_native

        self.ln2_w.copy_(ln2_w.float().to(dev))
        self.ln2_b.copy_(ln2_b.float().to(dev))
        self.h_bar_mean.copy_(h_bar_mean.float().to(dev))
        self.h_bar_rms.copy_(torch.as_tensor(float(h_bar_rms), dtype=torch.float32, device=dev).clamp_min(1e-6))
        self.ls2.copy_(ls2.float().to(dev))
        self.c_bias.copy_((db2_raw.float() * ls2.float()).to(dev))
        self.used_native_read.zero_()
        self.used_native_write.zero_()

        w1_b = W1_base.detach().float().cpu()
        b1_b = b1_base.detach().float().cpu()
        ls2_c = ls2.detach().float().cpu()
        v0_mat = W2_base.detach().float().cpu().T * ls2_c.view(1, -1)
        w1_t = w1_b + dW1_task.detach().float().cpu()
        b1_t = b1_b + db1_task.detach().float().cpu()
        dv_t = dW2_task.detach().float().cpu().T * ls2_c.view(1, -1)

        ir = I_read_m.detach().float().cpu()
        iw = I_write_m.detach().float().cpu()
        k_r = min(n_nat, max(0, min(K, int(round(K * float(f_read))))))
        k_w = min(n_nat, K - k_r)
        if k_r + k_w < K:
            rem = K - (k_r + k_w)
            extra_r = min(n_nat - k_r, rem)
            k_r += extra_r
            rem -= extra_r
            k_w += min(n_nat - k_w, rem)

        pick_r = torch.topk(ir, k=k_r, largest=True).indices if k_r > 0 else torch.empty(0, dtype=torch.long)
        pick_w = torch.topk(iw, k=k_w, largest=True).indices if k_w > 0 else torch.empty(0, dtype=torch.long)
        if k_r > 0:
            self.used_native_read[pick_r.to(dev)] = True
        if k_w > 0:
            self.used_native_write[pick_w.to(dev)] = True

        m_idx = torch.cat([pick_r, pick_w], dim=0)
        is_read = torch.cat([torch.ones(k_r, dtype=torch.bool), torch.zeros(k_w, dtype=torch.bool)], dim=0)
        n_seed = int(m_idx.numel())

        e_r, lg_r, b_r, clip_t = self._map_native_reads_to_tilde(w1_t[m_idx], b1_t[m_idx], clamp_gain=True)
        er_r, lgr_r, br_r, clip_0 = self._map_native_reads_to_tilde(w1_b[m_idx], b1_b[m_idx], clamp_gain=True)
        d_cand = torch.where(is_read.unsqueeze(-1), v0_mat[m_idx], dv_t[m_idx])
        s_seed = d_cand.norm(dim=-1)
        d_seed = F.normalize(d_cand, dim=-1, eps=1e-8)
        lam_seed = is_read.float()

        self.E_raw.data[:n_seed].copy_(e_r.to(dev))
        self.log_g.data[:n_seed].copy_(lg_r.to(dev))
        self.b_enc.data[:n_seed].copy_(b_r.to(dev))
        self.E_ref_raw.data[:n_seed].copy_(er_r.to(dev))
        self.log_g_ref.data[:n_seed].copy_(lgr_r.to(dev))
        self.b_ref.data[:n_seed].copy_(br_r.to(dev))
        self.lam_diff.data[:n_seed].copy_(lam_seed.to(dev))
        self.D_raw.data[:n_seed].copy_(d_seed.to(dev))
        self.s.data[:n_seed].copy_(s_seed.to(dev))

        self.primitive_id.copy_(torch.arange(K, dtype=torch.long, device=dev))
        self.next_primitive_id = int(K)
        self.source_native_index[:n_seed].copy_(m_idx.to(dev))
        rw_t = torch.where(is_read, torch.full_like(m_idx, RW_TYPE_READ_SHIFT), torch.full_like(m_idx, RW_TYPE_WRITE_SHIFT)).to(torch.int8)
        self.source_rw_type[:n_seed].copy_(rw_t.to(dev))

        if n_seed < K:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 801)
            n_rem = K - n_seed
            lw_cpu = ln2_w.detach().float().cpu().view(1, -1)
            e_rnd = F.normalize(torch.randn((n_rem, self.d_model), generator=gen) * lw_cpu, dim=-1, eps=1e-8)
            er_rnd = F.normalize(torch.randn((n_rem, self.d_model), generator=gen) * lw_cpu, dim=-1, eps=1e-8)
            d_rnd = F.normalize(torch.randn((n_rem, self.d_model), generator=gen), dim=-1, eps=1e-8)
            self.E_raw.data[n_seed:].copy_(e_rnd.to(dev))
            self.E_ref_raw.data[n_seed:].copy_(er_rnd.to(dev))
            self.D_raw.data[n_seed:].copy_(d_rnd.to(dev))
            self.log_g.data[n_seed:].zero_()
            self.b_enc.data[n_seed:].zero_()
            self.log_g_ref.data[n_seed:].zero_()
            self.b_ref.data[n_seed:].zero_()
            self.lam_diff.data[n_seed:].zero_()
            self.s.data[n_seed:].copy_(torch.randn((n_rem,), generator=gen) * (0.01 * max(float(dF_rms), 1e-3)))
            self.source_native_index[n_seed:].fill_(-1)
            self.source_rw_type[n_seed:].fill_(RW_TYPE_RESIDUAL_SYN)

        self.log_tau.data.fill_(math.log(self.init_tau_val))
        self.ungated_mask.fill_(True)

        return {
            "k_init": int(K),
            "n_seeded_native": int(n_seed),
            "n_read_seeds": int(k_r),
            "n_write_seeds": int(k_w),
            "f_read_target": float(f_read),
            "n_gain_clipped": int(clip_t + clip_0),
            "g_min": float(torch.exp(self.log_g.data[:n_seed]).min().item()),
            "g_max": float(torch.exp(self.log_g.data[:n_seed]).max().item()),
        }

    def _replace_1d_params_(
        self,
        new_tensors: Dict[str, torch.Tensor],
        new_ungated: torch.Tensor,
        new_prim_id: torch.Tensor,
        new_src_idx: torch.Tensor,
        new_src_type: torch.Tensor,
    ) -> None:
        for name in PARAM_NAMES_1D:
            setattr(self, name, nn.Parameter(new_tensors[name].contiguous()))
        self.ungated_mask = new_ungated.contiguous()
        self.primitive_id = new_prim_id.contiguous()
        self.source_native_index = new_src_idx.contiguous()
        self.source_rw_type = new_src_type.contiguous()

    @torch.no_grad()
    def grow_from_residual_(
        self,
        h_ln2_batch: torch.Tensor,
        R_batch: torch.Tensor,
        W1_base: torch.Tensor,
        b1_base: torch.Tensor,
        W2_base: torch.Tensor,
        dW1_task: torch.Tensor,
        db1_task: torch.Tensor,
        dW2_task: torch.Tensor,
        delta_k: int = 256,
        seed: int = 42,
    ) -> Tuple[int, int, Dict[str, object]]:
        """
        Residual-driven growth:
          - Prioritizes unused native Read/Write terms ranked by residual gain G = (sum a <R,d>)^2 / sum a^2.
          - Synthetic residual fallback uses zero-mean unit-variance reads (g=1, b=0) to avoid gate death.
          - Newly grown units start with ungated_mask=True and log_tau=log(init_tau_val).
        """
        dev = self.E_raw.device
        old_k = self.K_cur
        dk = int(delta_k)
        assert dk > 0

        h_f = h_ln2_batch.float().reshape(-1, self.d_model).to(dev)
        R_f = R_batch.float().reshape(-1, self.d_model).to(dev)
        h_tilde = self.to_h_tilde(h_f)

        un_r = torch.nonzero(~self.used_native_read, as_tuple=False).view(-1)
        un_w = torch.nonzero(~self.used_native_write, as_tuple=False).view(-1)
        n_nat_avail = int(un_r.numel() + un_w.numel())
        n_nat_pick = min(dk, n_nat_avail)

        e_list, lg_list, b_list = [], [], []
        er_list, lgr_list, br_list = [], [], []
        lam_list, d_list, s_list = [], [], []
        src_idx_list, src_type_list = [], []
        n_clip_tot = 0

        w1_b = W1_base.detach().float().to(dev)
        b1_b = b1_base.detach().float().to(dev)
        ls2_d = self.ls2.detach().float().to(dev)
        v0_mat = W2_base.detach().float().to(dev).T * ls2_d.view(1, -1)
        w1_t = w1_b + dW1_task.detach().float().to(dev)
        b1_t = b1_b + db1_task.detach().float().to(dev)
        dv_t = dW2_task.detach().float().to(dev).T * ls2_d.view(1, -1)

        if n_nat_pick > 0:
            cand_scores, cand_is_r, cand_m, cand_s_opt = [], [], [], []
            if un_r.numel() > 0:
                u0_r = F.linear(h_f, w1_b[un_r], b1_b[un_r])
                ut_r = F.linear(h_f, w1_t[un_r], b1_t[un_r])
                act_r = native_gelu(ut_r) - native_gelu(u0_r)
                d_r = F.normalize(v0_mat[un_r], dim=-1, eps=1e-8)
                proj_r = torch.matmul(R_f, d_r.T)
                num_r = (act_r * proj_r).sum(dim=0)
                den_r = (act_r * act_r).sum(dim=0).clamp_min(1e-8)
                cand_scores.append((num_r * num_r) / den_r)
                cand_is_r.append(torch.ones(un_r.numel(), dtype=torch.bool, device=dev))
                cand_m.append(un_r)
                cand_s_opt.append(num_r / den_r)

            if un_w.numel() > 0:
                ut_w = F.linear(h_f, w1_t[un_w], b1_t[un_w])
                act_w = native_gelu(ut_w)
                d_w = F.normalize(dv_t[un_w], dim=-1, eps=1e-8)
                proj_w = torch.matmul(R_f, d_w.T)
                num_w = (act_w * proj_w).sum(dim=0)
                den_w = (act_w * act_w).sum(dim=0).clamp_min(1e-8)
                cand_scores.append((num_w * num_w) / den_w)
                cand_is_r.append(torch.zeros(un_w.numel(), dtype=torch.bool, device=dev))
                cand_m.append(un_w)
                cand_s_opt.append(num_w / den_w)

            all_sc = torch.cat(cand_scores, dim=0)
            all_isr = torch.cat(cand_is_r, dim=0)
            all_m = torch.cat(cand_m, dim=0)
            all_so = torch.cat(cand_s_opt, dim=0)
            top_idx = torch.topk(all_sc, k=n_nat_pick, largest=True).indices
            sel_isr = all_isr[top_idx]
            sel_m = all_m[top_idx]
            sel_so = all_so[top_idx] * 0.5

            if sel_isr.any():
                self.used_native_read[sel_m[sel_isr]] = True
            if (~sel_isr).any():
                self.used_native_write[sel_m[~sel_isr]] = True

            e_n, lg_n, b_n, c1 = self._map_native_reads_to_tilde(w1_t[sel_m].cpu(), b1_t[sel_m].cpu(), clamp_gain=True)
            er_n, lgr_n, br_n, c2 = self._map_native_reads_to_tilde(w1_b[sel_m].cpu(), b1_b[sel_m].cpu(), clamp_gain=True)
            n_clip_tot += c1 + c2
            d_n = torch.where(
                sel_isr.unsqueeze(-1),
                F.normalize(v0_mat[sel_m], dim=-1, eps=1e-8),
                F.normalize(dv_t[sel_m], dim=-1, eps=1e-8),
            )
            e_list.append(e_n.to(dev))
            lg_list.append(lg_n.to(dev))
            b_list.append(b_n.to(dev))
            er_list.append(er_n.to(dev))
            lgr_list.append(lgr_n.to(dev))
            br_list.append(br_n.to(dev))
            lam_list.append(sel_isr.float())
            d_list.append(d_n)
            s_list.append(sel_so)
            src_idx_list.append(sel_m)
            src_type_list.append(
                torch.where(sel_isr, torch.full_like(sel_m, RW_TYPE_READ_SHIFT), torch.full_like(sel_m, RW_TYPE_WRITE_SHIFT)).to(torch.int8)
            )

        n_res_pick = dk - n_nat_pick
        if n_res_pick > 0:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + old_k * 17 + 13)
            r_norms = R_f.norm(dim=-1)
            probs = (r_norms.pow(2) + 1e-12).cpu()
            probs = probs / probs.sum().clamp_min(1e-12)
            tok_pick = torch.multinomial(probs, num_samples=n_res_pick, replacement=(probs.numel() < n_res_pick), generator=gen).to(dev)
            ht_sel = h_tilde[tok_pick]
            rt_sel = R_f[tok_pick]
            jitter_e = torch.randn((n_res_pick, self.d_model), generator=gen, dtype=torch.float32).to(dev) * 0.05
            jitter_er = torch.randn((n_res_pick, self.d_model), generator=gen, dtype=torch.float32).to(dev) * 0.05
            e_res = F.normalize(F.normalize(ht_sel, dim=-1, eps=1e-8) + jitter_e, dim=-1, eps=1e-8)
            er_res = F.normalize(e_res + jitter_er, dim=-1, eps=1e-8)
            g_init = 1.0
            lg_res = torch.full((n_res_pick,), math.log(g_init), dtype=torch.float32, device=dev)
            b_res = torch.zeros((n_res_pick,), dtype=torch.float32, device=dev)
            br_res = torch.zeros((n_res_pick,), dtype=torch.float32, device=dev)
            d_res = F.normalize(rt_sel, dim=-1, eps=1e-8)
            s_res = 0.05 * rt_sel.norm(dim=-1) / math.sqrt(float(max(1, n_res_pick)))
            lam_res = torch.zeros((n_res_pick,), dtype=torch.float32, device=dev)

            e_list.append(e_res)
            lg_list.append(lg_res)
            b_list.append(b_res)
            er_list.append(er_res)
            lgr_list.append(lg_res.clone())
            br_list.append(br_res)
            lam_list.append(lam_res)
            d_list.append(d_res)
            s_list.append(s_res)
            src_idx_list.append(torch.full((n_res_pick,), -1, dtype=torch.long, device=dev))
            src_type_list.append(torch.full((n_res_pick,), RW_TYPE_RESIDUAL_SYN, dtype=torch.int8, device=dev))

        add = {
            "E_raw": torch.cat(e_list, dim=0),
            "E_ref_raw": torch.cat(er_list, dim=0),
            "D_raw": torch.cat(d_list, dim=0),
            "log_g": torch.cat(lg_list, dim=0),
            "b_enc": torch.cat(b_list, dim=0),
            "log_g_ref": torch.cat(lgr_list, dim=0),
            "b_ref": torch.cat(br_list, dim=0),
            "lam_diff": torch.cat(lam_list, dim=0),
            "s": torch.cat(s_list, dim=0),
            "log_tau": torch.full((dk,), math.log(self.init_tau_val), dtype=torch.float32, device=dev),
        }
        new_tensors = {
            name: torch.cat([getattr(self, name).data, add[name]], dim=0)
            for name in PARAM_NAMES_1D
        }
        new_ungated = torch.cat([self.ungated_mask.data, torch.ones(dk, dtype=torch.bool, device=dev)], dim=0)
        add_pid = torch.arange(self.next_primitive_id, self.next_primitive_id + dk, dtype=torch.long, device=dev)
        self.next_primitive_id += dk
        new_pid = torch.cat([self.primitive_id.data, add_pid], dim=0)
        new_sidx = torch.cat([self.source_native_index.data] + src_idx_list, dim=0)
        new_stype = torch.cat([self.source_rw_type.data] + src_type_list, dim=0)
        self._replace_1d_params_(new_tensors, new_ungated, new_pid, new_sidx, new_stype)
        self.project_unit_norms_and_clamp_()
        return old_k, self.K_cur, {
            "old_k": old_k,
            "new_k": self.K_cur,
            "n_nat_added": int(n_nat_pick),
            "n_res_added": int(n_res_pick),
            "n_gain_clipped": int(n_clip_tot),
        }

    @torch.no_grad()
    def prune_by_mask_(self, keep_mask: torch.Tensor) -> Tuple[int, int]:
        """Keep only units where keep_mask == True (preserving exact provenance metadata)."""
        old_k = self.K_cur
        km = keep_mask.to(device=self.E_raw.device, dtype=torch.bool).view(old_k)
        new_tensors = {name: getattr(self, name).data[km] for name in PARAM_NAMES_1D}
        self._replace_1d_params_(
            new_tensors,
            self.ungated_mask.data[km],
            self.primitive_id.data[km],
            self.source_native_index.data[km],
            self.source_rw_type.data[km],
        )
        return old_k, self.K_cur

    @torch.no_grad()
    def snapshot_state(self) -> Dict[str, object]:
        return {
            "params": {name: getattr(self, name).data.detach().clone() for name in PARAM_NAMES_1D},
            "ungated_mask": self.ungated_mask.detach().clone(),
            "used_native_read": self.used_native_read.detach().clone(),
            "used_native_write": self.used_native_write.detach().clone(),
            "primitive_id": self.primitive_id.detach().clone(),
            "source_native_index": self.source_native_index.detach().clone(),
            "source_rw_type": self.source_rw_type.detach().clone(),
            "next_primitive_id": int(self.next_primitive_id),
            "init_tau_val": float(self.init_tau_val),
            "eps_tau": float(self.eps_tau),
        }

    @torch.no_grad()
    def restore_state(self, snap: Dict[str, object]) -> None:
        dev = self.E_raw.device
        new_tensors = {name: snap["params"][name].to(dev).clone() for name in PARAM_NAMES_1D}
        self._replace_1d_params_(
            new_tensors,
            snap["ungated_mask"].to(dev).clone(),
            snap["primitive_id"].to(dev).clone(),
            snap["source_native_index"].to(dev).clone(),
            snap["source_rw_type"].to(dev).clone(),
        )
        self.used_native_read.copy_(snap["used_native_read"].to(dev))
        self.used_native_write.copy_(snap["used_native_write"].to(dev))
        self.next_primitive_id = int(snap["next_primitive_id"])
        self.init_tau_val = float(snap["init_tau_val"])
        self.eps_tau = float(snap["eps_tau"])

    @torch.no_grad()
    def provenance_summary(self) -> Dict[str, int]:
        st = self.source_rw_type.detach().cpu()
        return {
            "k_total": int(self.K_cur),
            "n_read_shift": int((st == RW_TYPE_READ_SHIFT).sum().item()),
            "n_write_shift": int((st == RW_TYPE_WRITE_SHIFT).sum().item()),
            "n_residual_syn": int((st == RW_TYPE_RESIDUAL_SYN).sum().item()),
        }

    @torch.no_grad()
    def compute_exact_ablation_scores(
        self,
        h_ln2_images: torch.Tensor,
        dF_true_images: torch.Tensor,
        batch_imgs: int = 32,
    ) -> Dict[str, object]:
        """
        Compute exact local leave-one-out delta-MSE on fixed (h_ln2, dF_true) of shape [N_img, N_tok, D]:
          delta_MSE_i(h) = ||R + C_i||^2 - ||R||^2 = (a_i * s_i)^2 + 2 * (a_i * s_i) * <R, d_hat_i>.
        """
        dev = self.E_raw.device
        K = self.K_cur
        n_img, n_tok, D = h_ln2_images.shape
        assert D == self.d_model

        tot_err_sq = 0.0
        tot_df_sq = 0.0
        df_sum = torch.zeros(D, dtype=torch.float64, device=dev)
        df_sq_sum = torch.zeros(D, dtype=torch.float64, device=dev)
        tok_total = n_img * n_tok

        ab_global_acc = torch.zeros(K, dtype=torch.float64, device=dev)
        ab_max_img = torch.full((K,), float("-inf"), dtype=torch.float64, device=dev) if n_img > 0 else torch.zeros(K, dtype=torch.float64, device=dev)
        act_cnt = torch.zeros(K, dtype=torch.float64, device=dev)
        l0_sum = 0.0

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for i0 in range(0, n_img, batch_imgs):
                i1 = min(n_img, i0 + batch_imgs)
                hb = h_ln2_images[i0:i1].to(device=dev, dtype=torch.float32)
                df_b = dF_true_images[i0:i1].to(device=dev, dtype=torch.float32)
                det = self.forward(hb, include_bias=True, return_details=True)
                dF_hat = det["dF_hat"]
                a = det["a"]
                d_hat = det["d_hat"]
                s = self.s.float()

                R = df_b - dF_hat
                tot_err_sq += float((R.double() ** 2).sum().item())
                df_d = df_b.double()
                tot_df_sq += float((df_d ** 2).sum().item())
                df_sum += df_d.sum(dim=(0, 1))
                df_sq_sum += (df_d ** 2).sum(dim=(0, 1))

                if K > 0:
                    c_coef = a * s.view(1, 1, K)
                    dot_rd = torch.matmul(R, d_hat.T)
                    dmse_tok = c_coef.double() ** 2 + 2.0 * c_coef.double() * dot_rd.double()
                    img_dmse = dmse_tok.sum(dim=1)
                    img_en = (df_d ** 2).sum(dim=(1, 2)).clamp_min(1e-12)
                    img_rel = img_dmse / img_en.unsqueeze(-1)
                    ab_global_acc += img_dmse.sum(dim=0)
                    ab_max_img = torch.maximum(ab_max_img, img_rel.max(dim=0).values)
                    nz = (a.abs() > 0.0)
                    act_cnt += nz.double().sum(dim=(0, 1))
                    l0_sum += float(nz.float().sum().item())

        df_mean = df_sum / float(max(1, tok_total))
        tot_var_sq = float((df_sq_sum - float(tok_total) * (df_mean ** 2)).sum().clamp_min(1e-12).item())
        fvu_relmse = tot_err_sq / max(tot_df_sq, 1e-12)
        fvu_centered = tot_err_sq / max(tot_var_sq, 1e-12)

        I_global = (ab_global_acc / max(tot_df_sq, 1e-12)).float()
        I_max_img = ab_max_img.float()
        act_rate = (act_cnt / float(max(1, tok_total))).float()
        dead_frac = float((act_rate < 1e-4).float().mean().item()) if K > 0 else 0.0
        always_on_gt90 = float((act_rate > 0.90).float().mean().item()) if K > 0 else 0.0

        return {
            "I_global": I_global.cpu(),
            "I_max_img": I_max_img.cpu(),
            "act_rate": act_rate.cpu(),
            "dead_frac": dead_frac,
            "always_on_gt90_frac": always_on_gt90,
            "fvu_v73_relmse": float(fvu_relmse),
            "fvu_centered": float(fvu_centered),
            "l0_mean": float(l0_sum / float(max(1, tok_total))),
            "k_cur": int(K),
        }


@torch.no_grad()
def build_exact_native_differential_reference(
    ln2_w: torch.Tensor,
    ln2_b: torch.Tensor,
    h_bar_mean: torch.Tensor,
    h_bar_rms: torch.Tensor,
    ls2: torch.Tensor,
    db2_raw: torch.Tensor,
    W1_base: torch.Tensor,
    b1_base: torch.Tensor,
    W2_base: torch.Tensor,
    dW1_task: torch.Tensor,
    db1_task: torch.Tensor,
    dW2_task: torch.Tensor,
    source_expert: str = "Cars",
    source_block: str = "B10",
) -> Tuple[AdaptiveDiffTranscoder, int]:
    """
    Construct the EXACT 2 * N_nat (6,144 for ViT-B/16) ungated native differential decomposition
    (N_nat Read-shift + N_nat Write-shift + c_bias) without gain clamping or training (Section IX).
    Returns (reference_model_on_same_device, n_gain_would_clip_at_005_64).
    """
    dev = W1_base.device
    n_nat = int(W1_base.shape[0])
    d_model = int(W1_base.shape[1])
    ref = AdaptiveDiffTranscoder(
        k_init=2 * n_nat,
        d_model=d_model,
        n_native=n_nat,
        source_expert=source_expert,
        source_block=source_block,
    ).to(dev)
    ref.ln2_w.copy_(ln2_w.float().to(dev))
    ref.ln2_b.copy_(ln2_b.float().to(dev))
    ref.h_bar_mean.copy_(h_bar_mean.float().to(dev))
    ref.h_bar_rms.copy_(torch.as_tensor(float(h_bar_rms), dtype=torch.float32, device=dev).clamp_min(1e-6))
    ref.ls2.copy_(ls2.float().to(dev))
    ref.c_bias.copy_((db2_raw.float() * ls2.float()).to(dev))

    w1_b = W1_base.detach().float().cpu()
    b1_b = b1_base.detach().float().cpu()
    ls2_c = ls2.detach().float().cpu()
    v0_mat = W2_base.detach().float().cpu().T * ls2_c.view(1, -1)
    w1_t = w1_b + dW1_task.detach().float().cpu()
    b1_t = b1_b + db1_task.detach().float().cpu()
    dv_t = dW2_task.detach().float().cpu().T * ls2_c.view(1, -1)

    e_t, lg_t, b_t, c_t = ref._map_native_reads_to_tilde(w1_t, b1_t, clamp_gain=False)
    e_0, lg_0, b_0, c_0 = ref._map_native_reads_to_tilde(w1_b, b1_b, clamp_gain=False)

    # First N_nat: Read-shift; Next N_nat: Write-shift
    idx_nat = torch.arange(n_nat, dtype=torch.long)
    ref.E_raw.data[:n_nat].copy_(e_t.to(dev))
    ref.log_g.data[:n_nat].copy_(lg_t.to(dev))
    ref.b_enc.data[:n_nat].copy_(b_t.to(dev))
    ref.E_ref_raw.data[:n_nat].copy_(e_0.to(dev))
    ref.log_g_ref.data[:n_nat].copy_(lg_0.to(dev))
    ref.b_ref.data[:n_nat].copy_(b_0.to(dev))
    ref.lam_diff.data[:n_nat].fill_(1.0)
    ref.D_raw.data[:n_nat].copy_(F.normalize(v0_mat, dim=-1, eps=1e-8).to(dev))
    ref.s.data[:n_nat].copy_(v0_mat.norm(dim=-1).to(dev))
    ref.source_native_index[:n_nat].copy_(idx_nat.to(dev))
    ref.source_rw_type[:n_nat].fill_(RW_TYPE_READ_SHIFT)

    ref.E_raw.data[n_nat:].copy_(e_t.to(dev))
    ref.log_g.data[n_nat:].copy_(lg_t.to(dev))
    ref.b_enc.data[n_nat:].copy_(b_t.to(dev))
    ref.E_ref_raw.data[n_nat:].copy_(e_0.to(dev))
    ref.log_g_ref.data[n_nat:].copy_(lg_0.to(dev))
    ref.b_ref.data[n_nat:].copy_(b_0.to(dev))
    ref.lam_diff.data[n_nat:].fill_(0.0)
    ref.D_raw.data[n_nat:].copy_(F.normalize(dv_t, dim=-1, eps=1e-8).to(dev))
    ref.s.data[n_nat:].copy_(dv_t.norm(dim=-1).to(dev))
    ref.source_native_index[n_nat:].copy_(idx_nat.to(dev))
    ref.source_rw_type[n_nat:].fill_(RW_TYPE_WRITE_SHIFT)

    ref.ungated_mask.fill_(True)
    ref.used_native_read.fill_(True)
    ref.used_native_write.fill_(True)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    return ref, int(c_t + c_0)


def build_stage1_optimizer(
    model: AdaptiveDiffTranscoder,
    lr_e: float = 4e-4,
    lr_d: float = 1.5e-3,
    lr_s: float = 2e-3,
    lr_scalar: float = 1e-3,
    lr_log_tau: float = 1e-2,
) -> Tuple[torch.optim.AdamW, List[Tuple[str, float]]]:
    """Create AdamW optimizer with tagged parameter groups so growth/prune preserves momentum exactly."""
    spec = [
        ("E_raw", lr_e),
        ("E_ref_raw", lr_e),
        ("D_raw", lr_d),
        ("s", lr_s),
        ("log_g", lr_scalar),
        ("b_enc", lr_scalar),
        ("log_g_ref", lr_scalar),
        ("b_ref", lr_scalar),
        ("lam_diff", lr_scalar),
        ("log_tau", lr_log_tau),
    ]
    groups = [{"params": [getattr(model, name)], "lr": lr, "base_lr": lr, "param_name": name} for name, lr in spec]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    return opt, spec


def sync_optimizer_after_resize_(
    opt: torch.optim.AdamW,
    model: AdaptiveDiffTranscoder,
    old_k: int,
    keep_mask: Optional[torch.Tensor] = None,
) -> None:
    """Migrate AdamW exp_avg / exp_avg_sq / step seamlessly after growth or pruning."""
    new_k = model.K_cur
    for pg in opt.param_groups:
        pname = pg["param_name"]
        old_p = pg["params"][0]
        new_p = getattr(model, pname)
        old_st = opt.state.pop(old_p, None)
        pg["params"] = [new_p]
        if old_st is None or len(old_st) == 0:
            continue
        new_st = {}
        for sk, sv in old_st.items():
            if not isinstance(sv, torch.Tensor) or sv.ndim == 0:
                new_st[sk] = sv.clone() if isinstance(sv, torch.Tensor) else sv
            else:
                if keep_mask is not None:
                    km = keep_mask.to(device=sv.device, dtype=torch.bool).view(old_k)
                    new_st[sk] = sv[km].clone()
                else:
                    if sv.ndim == 2:
                        buf = torch.zeros((new_k, sv.shape[1]), dtype=sv.dtype, device=sv.device)
                        buf[:old_k].copy_(sv)
                    else:
                        buf = torch.zeros((new_k,), dtype=sv.dtype, device=sv.device)
                        buf[:old_k].copy_(sv)
                    new_st[sk] = buf
        opt.state[new_p] = new_st


def run_unit_tests() -> None:
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage I v1.1 Unit Tests] running on {device}")
    torch.manual_seed(2026)

    # ------------------------------------------------------------------
    # Test 1: Canonical theta equivalence (random, realistic, boundary inputs)
    #         + lam == 0 ref zeroing + positive log_tau
    # ------------------------------------------------------------------
    K_t, D_t = 32, 64
    tc = AdaptiveDiffTranscoder(k_init=K_t, d_model=D_t, n_native=64, eps_tau=0.05, init_tau=0.02).to(device)
    with torch.no_grad():
        tc.ln2_w.copy_(torch.where(torch.rand(D_t, device=device) > 0.2, 0.5 + torch.rand(D_t, device=device), -0.7 - 0.3 * torch.rand(D_t, device=device)))
        tc.ln2_b.copy_(torch.randn(D_t, device=device) * 0.25)
        tc.h_bar_mean.copy_(torch.randn(D_t, device=device) * 0.4)
        tc.h_bar_rms.copy_(torch.tensor(2.3, device=device))
        tc.ls2.copy_(0.4 + 0.8 * torch.rand(D_t, device=device))
        tc.c_bias.copy_(tc.ls2 * (torch.randn(D_t, device=device) * 0.05))
        tc.log_g.copy_(torch.randn(K_t, device=device) * 0.5)
        tc.log_g_ref.copy_(torch.randn(K_t, device=device) * 0.5)
        tc.b_enc.copy_(torch.randn(K_t, device=device) * 0.3)
        tc.b_ref.copy_(torch.randn(K_t, device=device) * 0.3)
        tc.lam_diff.copy_(torch.rand(K_t, device=device) * 1.2)
        tc.lam_diff[:8].zero_()
        tc.s.copy_(torch.randn(K_t, device=device) * 0.4)
        tc.log_tau.copy_(torch.log(0.1 + 0.4 * torch.rand(K_t, device=device)))
        tc.ungated_mask.fill_(False)
        tc.ungated_mask[-4:].fill_(True)
        tc.project_unit_norms_and_clamp_()

    ct = tc.export_canonical_theta()
    assert ct.shape == (K_t, 3 * D_t + 4)
    assert float(ct[:8, D_t : 2 * D_t].abs().max().item()) == 0.0
    assert float(ct[:8, 3 * D_t + 1].abs().max().item()) == 0.0

    with torch.no_grad():
        h_test_rand = torch.randn(40, D_t, device=device) * 1.5
        h_test_real = tc.ln2_b + tc.ln2_w * (tc.h_bar_mean + tc.h_bar_rms * torch.randn(40, D_t, device=device))
        h_all = torch.cat([h_test_rand, h_test_real], dim=0)
        det_ref = tc.forward(h_all, include_bias=True, return_details=True)
        q_l = tc.to_canonical_q(h_all)
        df_can, a_can = AdaptiveDiffTranscoder.forward_from_canonical_theta(
            q_l, ct, c_bias=tc.c_bias, ungated_mask=tc.ungated_mask, include_bias=True, eps_tau=tc.eps_tau
        )
        max_abs = float((det_ref["dF_hat"] - df_can).abs().max().item())
        rel_err = float(((det_ref["dF_hat"] - df_can).norm() / det_ref["dF_hat"].norm().clamp_min(1e-8)).item())
        away = ((det_ref["r"].abs() - det_ref["tau"].view(1, -1)).abs() > 1e-5) | tc.ungated_mask.view(1, -1)
        gate_match = float(((det_ref["a"].abs() > 0)[away] == (a_can.abs() > 0)[away]).float().mean().item())
        assert max_abs < 1e-5 and rel_err < 1e-5 and gate_match == 1.0

        tc.E_ref_raw.data[:8].copy_(F.normalize(torch.randn(8, D_t, device=device), dim=-1))
        tc.b_ref.data[:8].fill_(9.99)
        ct2 = tc.export_canonical_theta()
        assert float((ct - ct2).abs().max().item()) == 0.0
    print(f"  [Test 1 PASS] canonical_theta max_abs={max_abs:.2e} rel_err={rel_err:.2e} gate_match={gate_match:.4f}")

    # ------------------------------------------------------------------
    # Test 2: Exact O(K) Ablation Scores vs Brute-Force Zeroing
    # ------------------------------------------------------------------
    h_imgs = torch.randn(6, 12, D_t, device=device)
    df_imgs = torch.randn(6, 12, D_t, device=device) * 0.5
    with torch.no_grad():
        ab = tc.compute_exact_ablation_scores(h_imgs, df_imgs, batch_imgs=3)
        tot_df_sq = float((df_imgs.double() ** 2).sum().item())
        img_en = (df_imgs.double() ** 2).sum(dim=(1, 2)).clamp_min(1e-12)
        base_det = tc.forward(h_imgs, include_bias=True, return_details=True)
        base_R = df_imgs - base_det["dF_hat"]
        base_mse = float((base_R.double() ** 2).sum().item())
        base_img_mse = (base_R.double() ** 2).sum(dim=(1, 2))
        s_orig = tc.s.data.clone()
        bf_g, bf_m = [], []
        for i in range(K_t):
            tc.s.data[i] = 0.0
            r_i = df_imgs - tc.forward(h_imgs, include_bias=True)
            bf_g.append((float((r_i.double() ** 2).sum().item()) - base_mse) / tot_df_sq)
            bf_m.append(float((((r_i.double() ** 2).sum(dim=(1, 2)) - base_img_mse) / img_en).max().item()))
            tc.s.data[i] = s_orig[i]
        diff_g = float((ab["I_global"] - torch.tensor(bf_g)).abs().max().item())
        diff_m = float((ab["I_max_img"] - torch.tensor(bf_m)).abs().max().item())
        assert diff_g < 1e-5 and diff_m < 1e-5
    print(f"  [Test 2 PASS] exact ablation vs brute-force diff_g={diff_g:.2e} diff_m={diff_m:.2e}")

    # ------------------------------------------------------------------
    # Test 3: Gate-Death Fix + Non-Zero log_tau Recon Grad + Optimizer Resize
    # ------------------------------------------------------------------
    opt, _ = build_stage1_optimizer(tc)
    hb_tr = torch.randn(64, D_t, device=device)
    df_tr = torch.randn(64, D_t, device=device)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        det = tc.forward(hb_tr, include_bias=True, return_details=True)
        loss = F.mse_loss(det["dF_hat"], df_tr) + 1e-4 * det["l0_loss"]
        loss.backward()
        tc.project_orthogonal_grads_()
        opt.step()
        tc.project_unit_norms_and_clamp_()

    # Pure reconstruction loss MUST give non-zero gradient to log_tau when tau > 0 and |r| near tau
    with torch.no_grad():
        det_tau = tc.forward(hb_tr, include_bias=True, return_details=True)
        r_med_b = float(torch.median(det_tau["r"][:, 0].abs()).item())
        tc.log_tau.data[0] = math.log(max(TAU_MIN, r_med_b))
    opt.zero_grad(set_to_none=True)
    det_rec = tc.forward(hb_tr, include_bias=True, return_details=True)
    F.mse_loss(det_rec["dF_hat"], df_tr).backward()
    rec_grad_log_tau = float(tc.log_tau.grad[0].abs().item())
    assert rec_grad_log_tau > 0.0, f"Pure L_rec produced 0 grad on log_tau[0]! tau={float(tc.effective_tau()[0])}"

    with torch.no_grad():
        R_tr = df_tr - tc.forward(hb_tr, include_bias=True)
        W1_b = torch.randn(64, D_t, device=device)
        b1_b = torch.zeros(64, device=device)
        W2_b = torch.randn(D_t, 64, device=device)
        dW1 = torch.randn(64, D_t, device=device) * 0.05
        db1 = torch.zeros(64, device=device)
        dW2 = torch.randn(D_t, 64, device=device) * 0.05

    old_k, new_k, ginfo = tc.grow_from_residual_(
        hb_tr, R_tr, W1_b, b1_b, W2_b, dW1, db1, dW2, delta_k=16, seed=7
    )
    sync_optimizer_after_resize_(opt, tc, old_k, keep_mask=None)
    assert new_k == old_k + 16 and bool(tc.ungated_mask[old_k:].all().item())
    opt.zero_grad(set_to_none=True)
    det2 = tc.forward(hb_tr, include_bias=True, return_details=True)
    loss2 = F.mse_loss(det2["dF_hat"], df_tr) + 1e-4 * det2["l0_loss"]
    loss2.backward()
    grad_new_e = float(tc.E_raw.grad[old_k:].abs().max().item())
    grad_old_tau = float(tc.log_tau.grad[:old_k].abs().max().item())
    assert grad_new_e > 0.0 and grad_old_tau > 0.0
    opt.step()
    print(f"  [Test 3 PASS] grow {old_k}->{new_k}, new_E_grad={grad_new_e:.2e}, log_tau_rec_grad={rec_grad_log_tau:.2e}")

    # ------------------------------------------------------------------
    # Test 4: Provenance-Preserving Prune + Rollback Exact Restore + K=0 Empty Set
    # ------------------------------------------------------------------
    snap = tc.snapshot_state()
    ref_out = tc.forward(hb_tr, include_bias=True).detach()
    pid_before = tc.primitive_id.clone()
    keep = torch.ones(new_k, dtype=torch.bool, device=device)
    keep[5:10] = False
    tc.prune_by_mask_(keep)
    sync_optimizer_after_resize_(opt, tc, new_k, keep_mask=keep)
    assert tc.K_cur == new_k - 5
    assert torch.equal(tc.primitive_id, pid_before[keep])
    tc.restore_state(snap)
    assert tc.K_cur == new_k and torch.equal(tc.primitive_id, pid_before)
    restored_out = tc.forward(hb_tr, include_bias=True).detach()
    rb_diff = float((ref_out - restored_out).abs().max().item())
    assert rb_diff == 0.0

    tc_empty = AdaptiveDiffTranscoder(k_init=0, d_model=D_t, n_native=64).to(device)
    with torch.no_grad():
        tc_empty.c_bias.copy_(torch.randn(D_t, device=device))
    assert float((tc_empty.forward(hb_tr, include_bias=True) - tc_empty.c_bias.view(1, -1)).abs().max().item()) == 0.0
    assert float(tc_empty.forward(hb_tr, include_bias=False).abs().max().item()) == 0.0
    print(f"  [Test 4 PASS] provenance prune+rollback diff={rb_diff:.1e}, K=0 empty bias exact.")

    # ------------------------------------------------------------------
    # Test 5 (Section IX): Exact 2 * N_nat Full Native Differential Reference
    # ------------------------------------------------------------------
    N_nat_test = 128
    ln2_w_r = torch.where(torch.rand(D_t, device=device) > 0.2, 0.7 + torch.rand(D_t, device=device), -0.8 - 0.3 * torch.rand(D_t, device=device))
    ln2_b_r = torch.randn(D_t, device=device) * 0.2
    hb_m_r = torch.randn(D_t, device=device) * 0.3
    hb_rms_r = torch.tensor(1.9, device=device)
    ls2_r = 0.3 + 0.9 * torch.rand(D_t, device=device)
    W1_b_r = torch.randn(N_nat_test, D_t, device=device) * 0.15
    b1_b_r = torch.randn(N_nat_test, device=device) * 0.1
    W2_b_r = torch.randn(D_t, N_nat_test, device=device) * 0.15
    dW1_r = torch.randn(N_nat_test, D_t, device=device) * 0.05
    db1_r = torch.randn(N_nat_test, device=device) * 0.05
    dW2_r = torch.randn(D_t, N_nat_test, device=device) * 0.05
    db2_r = torch.randn(D_t, device=device) * 0.03

    ref_net, n_clip_ref = build_exact_native_differential_reference(
        ln2_w_r, ln2_b_r, hb_m_r, hb_rms_r, ls2_r, db2_r,
        W1_b_r, b1_b_r, W2_b_r, dW1_r, db1_r, dW2_r,
    )
    with torch.no_grad():
        h_probe = ln2_b_r + ln2_w_r * (hb_m_r + hb_rms_r * torch.randn(50, D_t, device=device))
        u0_ref = F.linear(h_probe, W1_b_r, b1_b_r)
        ut_ref = F.linear(h_probe, W1_b_r + dW1_r, b1_b_r + db1_r)
        y0_nat = ls2_r * F.linear(native_gelu(u0_ref), W2_b_r)
        yt_nat = ls2_r * (F.linear(native_gelu(ut_ref), W2_b_r + dW2_r) + db2_r)
        dF_nat_true = yt_nat - y0_nat
        dF_nat_ref = ref_net.forward(h_probe, include_bias=True)
        exact_err = float((dF_nat_true - dF_nat_ref).abs().max().item())
        exact_rel = float(((dF_nat_true - dF_nat_ref).norm() / dF_nat_true.norm().clamp_min(1e-8)).item())
        assert exact_err < 1e-5, f"Exact native diff ref err={exact_err}"
    print(f"  [Test 5 PASS] 2*N_nat ({2*N_nat_test} terms) exact native diff max_abs={exact_err:.2e} rel={exact_rel:.2e} (would_clip={n_clip_ref})")
    print("ALL 5 MHRON 8.0 STAGE I v1.1 UNIT TESTS PASSED.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--unit_test", action="store_true")
    args = p.parse_args()
    if args.unit_test:
        run_unit_tests()
