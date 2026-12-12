"""Single-Read JumpReLU sparse decomposition of a frozen MLP delta."""
import math

import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "single_read_jumprelu_v1"


class JumpReLUWithGate(torch.autograd.Function):
    """One-sided JumpReLU and its L0 indicator using boxed threshold STEs."""

    @staticmethod
    def forward(ctx, pre, threshold, bandwidth):
        on = pre > threshold
        ctx.save_for_backward(pre, threshold, on)
        ctx.bandwidth = bandwidth
        return pre * on, on.to(pre.dtype)

    @staticmethod
    def backward(ctx, grad_activation, grad_l0):
        pre, threshold, on = ctx.saved_tensors
        # A negative preactivation must not enter the threshold STE after widening the window.
        near = (pre > 0) & ((pre - threshold).abs() < (ctx.bandwidth / 2))
        grad_threshold = (-(threshold * grad_activation + grad_l0) * near / ctx.bandwidth)
        dims = tuple(range(pre.ndim - 1))
        return grad_activation * on, grad_threshold.sum(dims) if dims else grad_threshold, None


def execute_canonical(q, theta, c_bias=None):
    """Canonical layout [Read (D), Read bias, positive threshold, signed Write (D)]."""
    d = q.shape[-1]
    if theta.ndim != 2 or theta.shape[-1] != 2 * d + 2:
        raise ValueError(f"Expected [K, {2*d+2}] canonical single-Read parameters")
    read, bias, tau, write = theta.split((d, 1, 1, d), dim=-1)
    pre = F.linear(q, read, bias.flatten())
    activation = pre * (pre > tau.flatten())
    out = activation @ write
    if c_bias is not None:
        out = out + c_bias
    return out, activation


class SingleReadTranscoder(nn.Module):
    def __init__(self, width, ln2_w, ln2_b, initial_tau=1e-3, bandwidth=1e-3):
        super().__init__()
        self.d_model = len(ln2_w)
        self.width = width
        self.bandwidth = bandwidth
        self.register_buffer("ln2_w", ln2_w.detach().float().clone())
        self.register_buffer("ln2_b", ln2_b.detach().float().clone())
        self.read = nn.Parameter(ln2_w.new_empty(width, self.d_model))
        self.read_bias = nn.Parameter(ln2_w.new_zeros(width))
        self.log_tau = nn.Parameter(ln2_w.new_full((width,), math.log(initial_tau)))
        self.write = nn.Parameter(ln2_w.new_empty(width, self.d_model))
        self.c_bias = nn.Parameter(ln2_w.new_zeros(self.d_model))
        nn.init.normal_(self.read, std=1 / math.sqrt(self.d_model))
        nn.init.normal_(self.write)
        self.project_write_()

    def to_canonical_q(self, h):
        g = self.ln2_w
        scale = torch.where(g < 0, g.clamp_max(-1e-6), g.clamp_min(1e-6))
        return (h - self.ln2_b) / scale

    def normalized_write(self):
        # Normalization projects the gradient onto the tangent plane of the sphere.
        return F.normalize(self.write, dim=-1)

    @torch.no_grad()
    def project_write_(self):
        self.write.copy_(self.normalized_write())

    @torch.no_grad()
    def initialize_scale_and_bias_(self, q_rms, target_rms, target_mean):
        # Approximate the residual output RMS using independent unit Write directions.
        pre_rms = math.sqrt(2 * self.d_model / self.width) * target_rms
        self.read.mul_(pre_rms / q_rms.clamp_min(1e-6))
        self.c_bias.copy_(target_mean)

    def preactivate(self, q):
        return F.linear(q, self.read, self.read_bias)

    def activate(self, pre):
        tau = self.log_tau.exp()
        if self.training:
            return JumpReLUWithGate.apply(pre, tau, self.bandwidth)
        gated = pre > tau
        return pre * gated, gated

    def forward(self, h, include_bias=True, return_details=False, *, return_preactivation=False):
        pre = self.preactivate(self.to_canonical_q(h))
        act, gate = self.activate(pre)
        out = act @ self.normalized_write()
        if include_bias:
            out = out + self.c_bias
        if return_preactivation:
            return out, act, gate, pre
        return (out, act, gate) if return_details else out

    @torch.no_grad()
    def export_canonical_theta(self):
        return torch.cat((self.read, self.read_bias[:, None], self.log_tau.exp()[:, None],
                          self.normalized_write()), dim=1)
