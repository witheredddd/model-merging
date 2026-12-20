"""Single Source of Truth for Native MLP Read-Write (RW) Primitives (`common/native_ops.py`).

CRITICAL INVARIANT:
Stage 0 (sparsity diagnosis), Stage 1 (progressive shared dictionary training & expansion),
and Stage 3 (EC native writeback) MUST ALL call the exact same primitive extraction, assembly,
and writeback functions defined here:

    F_{l, t}(h) = sum_{i in S_{l, t}} w_{l, i} * QuickGELU(r_{l, i}^T h + b_{l, i}) + c_l

This guarantees zero mathematical drift between training-time dictionary forward passes and
inference-time physical `fc1 / fc2` parameter writeback.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel

def _vision_layers(m):
    inner = getattr(m, 'vision_model', None)
    return inner.encoder.layers if (inner is not None and hasattr(inner, 'encoder')) else m.encoder.layers

from ..config import layer_label


def configure_precision(disable_tf32: bool = True, seed: int = 42) -> None:
    """Sets deterministic RNG seeds and disables TF32 matmul rounding when requested."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")


def atomic_write_json(path: Path | str, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    tmp.replace(p)


def atomic_torch_save(path: Path | str, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


def quick_gelu_exact(x: torch.Tensor) -> torch.Tensor:
    """Exact OpenAI CLIP QuickGELU: x * sigmoid(1.702 * x)."""
    return x * torch.sigmoid(1.702 * x)


def quick_gelu_delta_stable(
    z0: torch.Tensor, dz: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cancellation-free evaluation of (a_t, a_0, Delta_a = a_t - a_0) for z_t = z_0 + dz."""
    zt = z0 + dz
    sig_0 = torch.sigmoid(1.702 * z0)
    sig_t = torch.sigmoid(1.702 * zt)
    a_0 = z0 * sig_0
    a_t = zt * sig_t

    dz_small = dz.clamp(-2.0, 2.0)
    dsig_inc = -sig_t * (1.0 - sig_0) * torch.expm1(-1.702 * dz_small)
    da_inc = dz_small * sig_t + z0 * dsig_inc
    da = torch.where(dz.abs() < 1.0, da_inc, a_t - a_0)
    return a_t, a_0, da


# =============================================================================
# 1. Unified Assembly, Physical Writeback & First-Order Expansion Benefit
# =============================================================================

def assemble_mlp_output(
    h: torch.Tensor,
    r_sel: torch.Tensor,
    b1_sel: torch.Tensor,
    w_sel: torch.Tensor,
    c_ell: torch.Tensor,
) -> torch.Tensor:
    """Canonical forward pass assembling K (e.g. 3072) selected native RW primitives + output bias c_l:

        F_{l, t}(h) = sum_{i in S_{l, t}} w_{l, i} * QuickGELU(r_{l, i}^T h + b_{l, i}) + c_l

    Differentiable wrt (h, r_sel, b1_sel, w_sel, c_ell) for Stage 1 dictionary optimization, and
    bit-for-bit identical in structure to `writeback_rw_to_mlp_module_`!

    Args:
        h:      [B, Tokens, 768] post-LN2 MLP input
        r_sel:  [3072, 768] selected read vectors
        b1_sel: [3072]      selected read biases
        w_sel:  [3072, 768] selected write vectors (row-major: row k is write vector w_k)
        c_ell:  [768]       independent output bias c_l
    """
    if r_sel.dtype != h.dtype and not torch.is_autocast_enabled():
        r_sel = r_sel.to(dtype=h.dtype)
        b1_sel = b1_sel.to(dtype=h.dtype)
        w_sel = w_sel.to(dtype=h.dtype)
        c_ell = c_ell.to(dtype=h.dtype)
    act = quick_gelu_exact(F.linear(h, r_sel, b1_sel))  # [B, Tokens, K]
    return F.linear(act, w_sel.t(), c_ell)              # [B, Tokens, 768]


@torch.no_grad()
def writeback_rw_to_mlp_module_(
    mlp_module: nn.Module,
    r_sel: torch.Tensor,
    b1_sel: torch.Tensor,
    w_sel: torch.Tensor,
    c_ell: torch.Tensor,
) -> None:
    """Physically writes 3072 selected RW primitives + output bias c_l into a native `CLIPMLP` block."""
    fc1 = mlp_module.fc1
    fc2 = mlp_module.fc2
    if r_sel.shape != fc1.weight.shape:
        raise ValueError(f"r_sel shape {r_sel.shape} != fc1.weight shape {fc1.weight.shape}")
    if w_sel.shape != (fc2.weight.shape[1], fc2.weight.shape[0]):
        raise ValueError(f"w_sel shape {w_sel.shape} incompatible with fc2.weight {fc2.weight.shape}")

    fc1.weight.copy_(r_sel.to(device=fc1.weight.device, dtype=fc1.weight.dtype))
    fc1.bias.copy_(b1_sel.to(device=fc1.bias.device, dtype=fc1.bias.dtype))
    fc2.weight.copy_(w_sel.t().contiguous().to(device=fc2.weight.device, dtype=fc2.weight.dtype))
    fc2.bias.copy_(c_ell.to(device=fc2.bias.device, dtype=fc2.bias.dtype))


@torch.no_grad()
def measure_assembled_vs_writeback_error(
    mlp_module: nn.Module,
    h_sample: torch.Tensor,
    r_sel: torch.Tensor,
    b1_sel: torch.Tensor,
    w_sel: torch.Tensor,
    c_ell: torch.Tensor,
) -> Dict[str, float]:
    """Measures exact discrepancy between `assemble_mlp_output` (used in Stage 1 training)
    and actual `mlp_module(h)` after `writeback_rw_to_mlp_module_` (used in native inference).
    """
    mlp_copy = deepcopy(mlp_module).to(device=h_sample.device, dtype=h_sample.dtype).eval()
    writeback_rw_to_mlp_module_(mlp_copy, r_sel, b1_sel, w_sel, c_ell)

    y_assembled = assemble_mlp_output(
        h_sample,
        r_sel.to(device=h_sample.device, dtype=h_sample.dtype),
        b1_sel.to(device=h_sample.device, dtype=h_sample.dtype),
        w_sel.to(device=h_sample.device, dtype=h_sample.dtype),
        c_ell.to(device=h_sample.device, dtype=h_sample.dtype),
    )
    y_native = mlp_copy(h_sample)
    diff = (y_assembled.double() - y_native.double())
    rel_l2 = float(diff.norm().item()) / max(float(y_native.double().norm().item()), 1e-15)
    max_abs = float(diff.abs().max().item())
    return {"rel_l2_err": rel_l2, "max_abs_err": max_abs}


@torch.no_grad()
def compute_first_order_swap_scores(
    h_ell: torch.Tensor,
    grad_y_ell: torch.Tensor,
    r_cur: torch.Tensor,
    b1_cur: torch.Tensor,
    w_cur: torch.Tensor,
    r_cand: torch.Tensor,
    b1_cand: torch.Tensor,
    w_cand: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Computes exact Rank-1 factorized first-order replacement gains without 768-dim outer products:

        B_{l, i -> p}^{(t)} = -E_x [ < grad_{y_l} L_t,  phi_p(h_l) - phi_i(h_l) > ]
                            = psi_cur[i] - psi_cand[p]

    where for any primitive k = (r_k, b_k, w_k):
        psi[k] = E_x [ sum_{tau=1}^{197} QuickGELU(r_k^T h_{l, tau} + b_k) * < grad_{y_l, tau} L_t, w_k > ].

    Notice:
    - Does NOT restrict candidate p to have the same slot index as i!
    - Sorting `psi_cur` descending (most harmful/redundant active primitives i) and `psi_cand`
      ascending (most beneficial incoming primitives p) yields the maximum cross-slot replacement
      gains B_{l, i -> p} = psi_cur[i] - psi_cand[p] in O(M log M) time!

    Args:
        h_ell:      [B, 197, 768] layer MLP input in actual student forward pass
        grad_y_ell: [B, 197, 768] gradient d(L_t) / d(y_ell) wrt layer MLP output
        r_cur, b1_cur, w_cur:   [K_cur, 768], [K_cur], [K_cur, 768] currently selected primitives
        r_cand, b1_cand, w_cand:[K_cand, 768], [K_cand], [K_cand, 768] candidate primitives
    """
    B = max(int(h_ell.shape[0]), 1)
    h_f = h_ell.float()
    g_f = grad_y_ell.float()

    a_cur = quick_gelu_exact(F.linear(h_f, r_cur.float(), b1_cur.float()))      # [B, 197, K_cur]
    u_cur = F.linear(g_f, w_cur.float())                                         # [B, 197, K_cur]
    psi_cur = (a_cur.double() * u_cur.double()).sum(dim=(0, 1)).float() / B      # [K_cur]

    a_cand = quick_gelu_exact(F.linear(h_f, r_cand.float(), b1_cand.float()))    # [B, 197, K_cand]
    u_cand = F.linear(g_f, w_cand.float())                                       # [B, 197, K_cand]
    psi_cand = (a_cand.double() * u_cand.double()).sum(dim=(0, 1)).float() / B   # [K_cand]

    same_slot_gain = None
    if psi_cur.shape == psi_cand.shape:
        same_slot_gain = psi_cur - psi_cand  # [3072] if testing 1-to-1 same-slot replacement

    return {
        "psi_cur": psi_cur,
        "psi_cand": psi_cand,
        "same_slot_gain": same_slot_gain,
    }


# =============================================================================
# 2. RW Snapshot Containers, Extraction & Closed-Form Response Observables
# =============================================================================

@dataclass
class LayerRW:
    """Independent `.clone()`d 3072-slot Read-Write (RW) snapshot of a single CLIP MLP block."""

    layer_idx: int
    r: torch.Tensor            # [3072, 768]
    b1: torch.Tensor           # [3072]
    w: torch.Tensor            # [3072, 768] (columns of fc2.weight stored row-major)
    b2: torch.Tensor           # [768]
    w_norm_sq64: torch.Tensor  # [3072] permanent float64

    @property
    def label(self) -> str:
        return layer_label(self.layer_idx)

    @property
    def num_slots(self) -> int:
        return int(self.r.shape[0])

    def to(self, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> "LayerRW":
        dt = dtype or self.r.dtype
        r_new = self.r.to(device=device, dtype=dt).clone()
        b1_new = self.b1.to(device=device, dtype=dt).clone()
        w_new = self.w.to(device=device, dtype=dt).clone()
        b2_new = self.b2.to(device=device, dtype=dt).clone()
        wn64 = (
            (w_new.double() * w_new.double()).sum(dim=-1)
            if self.w.dtype == torch.float64
            else self.w_norm_sq64.to(device=device, dtype=torch.float64).clone()
        )
        return LayerRW(
            layer_idx=self.layer_idx,
            r=r_new,
            b1=b1_new,
            w=w_new,
            b2=b2_new,
            w_norm_sq64=wn64,
        )


@dataclass
class LayerPairDeltaCache:
    """High-precision (FP64-derived) incremental parameter differences (expert t - base 0)."""

    layer_idx: int
    dr: torch.Tensor
    db1: torch.Tensor
    dw: torch.Tensor
    db2: torch.Tensor
    norm_wt_sq64: torch.Tensor
    norm_w0_sq64: torch.Tensor
    norm_dw_sq64: torch.Tensor
    inner_w0_dw64: torch.Tensor

    def to(self, device: torch.device | str, param_dtype: torch.dtype = torch.float32) -> "LayerPairDeltaCache":
        return LayerPairDeltaCache(
            layer_idx=self.layer_idx,
            dr=self.dr.to(device=device, dtype=param_dtype),
            db1=self.db1.to(device=device, dtype=param_dtype),
            dw=self.dw.to(device=device, dtype=param_dtype),
            db2=self.db2.to(device=device, dtype=param_dtype),
            norm_wt_sq64=self.norm_wt_sq64.to(device=device, dtype=torch.float64),
            norm_w0_sq64=self.norm_w0_sq64.to(device=device, dtype=torch.float64),
            norm_dw_sq64=self.norm_dw_sq64.to(device=device, dtype=torch.float64),
            inner_w0_dw64=self.inner_w0_dw64.to(device=device, dtype=torch.float64),
        )


@torch.no_grad()
def extract_rw_bank(
    vision_model: CLIPVisionModel,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> List[LayerRW]:
    """Extracts all 12 layers' MLP weights into independent `.clone()`d slot-major LayerRW snapshots."""
    bank: List[LayerRW] = []
    for ell, layer in enumerate(_vision_layers(vision_model)):
        fc1 = layer.mlp.fc1
        fc2 = layer.mlp.fc2
        dev = torch.device(device) if device is not None else fc1.weight.device

        w_orig64 = fc2.weight.detach().T.to(device=dev, dtype=torch.float64).contiguous()
        w_norm_sq64 = (w_orig64 * w_orig64).sum(dim=-1).clone()

        r = fc1.weight.detach().to(device=dev, dtype=dtype).contiguous().clone()
        b1 = fc1.bias.detach().to(device=dev, dtype=dtype).contiguous().clone()
        w = w_orig64.to(dtype=dtype).contiguous().clone()
        b2 = fc2.bias.detach().to(device=dev, dtype=dtype).contiguous().clone()

        bank.append(LayerRW(layer_idx=ell, r=r, b1=b1, w=w, b2=b2, w_norm_sq64=w_norm_sq64))
    return bank


@torch.no_grad()
def build_layer_pair_delta_caches(
    expert_vision: CLIPVisionModel,
    base_vision: CLIPVisionModel,
    device: Optional[torch.device | str] = None,
    param_dtype: torch.dtype = torch.float32,
) -> List[LayerPairDeltaCache]:
    """Computes exact parameter deltas & inner products directly from original weights in float64."""
    bank_t64 = extract_rw_bank(expert_vision, device=device, dtype=torch.float64)
    bank_064 = extract_rw_bank(base_vision, device=device, dtype=torch.float64)

    caches: List[LayerPairDeltaCache] = []
    for ell, (rwt, rw0) in enumerate(zip(bank_t64, bank_064)):
        dr64 = rwt.r - rw0.r
        db1_64 = rwt.b1 - rw0.b1
        dw64 = rwt.w - rw0.w
        db2_64 = rwt.b2 - rw0.b2

        norm_dw_sq64 = (dw64 * dw64).sum(dim=-1)
        inner_w0_dw64 = (rw0.w * dw64).sum(dim=-1)

        caches.append(
            LayerPairDeltaCache(
                layer_idx=ell,
                dr=dr64.to(dtype=param_dtype).clone(),
                db1=db1_64.to(dtype=param_dtype).clone(),
                dw=dw64.to(dtype=param_dtype).clone(),
                db2=db2_64.to(dtype=param_dtype).clone(),
                norm_wt_sq64=rwt.w_norm_sq64.clone(),
                norm_w0_sq64=rw0.w_norm_sq64.clone(),
                norm_dw_sq64=norm_dw_sq64.clone(),
                inner_w0_dw64=inner_w0_dw64.clone(),
            )
        )
    return caches


def entropy_effective_count(energy: torch.Tensor, zero_eps: float = 1e-30) -> torch.Tensor:
    """Computes N_eff = exp(H(p)) along the last axis; exact-zero rows return 0.0."""
    e = energy.double().clamp_min(0.0)
    denom = e.sum(dim=-1, keepdim=True)
    active_row = denom.squeeze(-1) > zero_eps

    safe_denom = torch.where(denom > zero_eps, denom, torch.ones_like(denom))
    p = e / safe_denom
    log_p = torch.where(p > zero_eps, torch.log(p.clamp_min(zero_eps)), torch.zeros_like(p))
    h = -(p * log_p).sum(dim=-1)
    return torch.where(active_row, torch.exp(h), torch.zeros_like(h)).float()


def k90_count(energy: torch.Tensor, ratio: float = 0.90, zero_eps: float = 1e-30) -> torch.Tensor:
    """Computes K_90 along the last axis; exact-zero rows return 0."""
    e = energy.double().clamp_min(0.0)
    sorted_e, _ = torch.sort(e, dim=-1, descending=True)
    total = sorted_e.sum(dim=-1, keepdim=True)
    csum = torch.cumsum(sorted_e, dim=-1)
    reached = csum >= (ratio * (1.0 - 1e-12) * total)
    first_idx = torch.argmax(reached.int(), dim=-1) + 1
    zero_mask = total.squeeze(-1) <= zero_eps
    return torch.where(zero_mask, torch.zeros_like(first_idx), first_idx)


def summarize_energy_sparsity(energy_rows: torch.Tensor, zero_eps: float = 1e-30) -> Dict[str, Any]:
    """Summarizes K90, N_eff, and explicit zero_response_fraction over sample rows [..., 3072]."""
    flat = energy_rows.double().reshape(-1, energy_rows.shape[-1]).clamp_min(0.0)
    row_totals = flat.sum(dim=-1)
    nonzero_mask = row_totals > zero_eps
    zero_frac = float((~nonzero_mask).float().mean().item())

    if not bool(nonzero_mask.any()):
        return {
            "num_rows": int(flat.shape[0]),
            "zero_response_fraction": 1.0,
            "k90_mean_on_nonzero": 0.0,
            "n_eff_mean_on_nonzero": 0.0,
        }

    nz = flat[nonzero_mask]
    return {
        "num_rows": int(flat.shape[0]),
        "zero_response_fraction": round(zero_frac, 6),
        "k90_mean_on_nonzero": round(float(k90_count(nz, zero_eps=zero_eps).float().mean().item()), 2),
        "n_eff_mean_on_nonzero": round(float(entropy_effective_count(nz, zero_eps=zero_eps).float().mean().item()), 2),
    }


@torch.no_grad()
def compute_param_modification_stats(
    bank_t: Sequence[LayerRW],
    bank_0: Sequence[LayerRW],
) -> Dict[str, Any]:
    """Computes static per-neuron parameter modification norms p_i across all 12 layers."""
    p_rows: List[torch.Tensor] = []
    per_layer_summary: Dict[str, Any] = {}

    for ell, (rw_t, rw_0) in enumerate(zip(bank_t, bank_0)):
        dr_sq = (rw_t.r.double().cpu() - rw_0.r.double().cpu()).pow(2).sum(dim=-1)
        db1_sq = (rw_t.b1.double().cpu() - rw_0.b1.double().cpu()).pow(2)
        dw_sq = (rw_t.w.double().cpu() - rw_0.w.double().cpu()).pow(2).sum(dim=-1)
        p_sq = (dr_sq + db1_sq + dw_sq).clamp_min(0.0)
        p_i = torch.sqrt(p_sq).float()
        p_rows.append(p_i)

        db2_norm = float((rw_t.b2.double().cpu() - rw_0.b2.double().cpu()).norm().item())
        per_layer_summary[layer_label(ell)] = {
            "param_delta_l2_total": round(float(torch.sqrt(p_sq.sum()).item()), 6),
            "delta_b2_l2": round(db2_norm, 6),
            "param_k90_sq": int(k90_count(p_sq).item()),
            "param_n_eff_sq": round(float(entropy_effective_count(p_sq).item()), 2),
            "zero_slot_fraction": round(float((p_sq <= 1e-30).float().mean().item()), 6),
            "param_p_i_mean": round(float(p_i.mean().item()), 6),
            "param_p_i_median": round(float(p_i.median().item()), 6),
            "param_p_i_max": round(float(p_i.max().item()), 6),
        }

    return {
        "p_matrix": torch.stack(p_rows, dim=0),
        "per_layer": per_layer_summary,
    }


@torch.no_grad()
def writeback_selected_slots_(
    target_vision_model: CLIPVisionModel,
    base_bank: Sequence[LayerRW],
    expert_bank: Sequence[LayerRW],
    keep_mask: torch.Tensor,
    use_expert_b2: bool = True,
) -> None:
    """Delegates selective slot masking directly to `writeback_rw_to_mlp_module_`."""
    for ell, layer in enumerate(_vision_layers(target_vision_model)):
        dev = layer.mlp.fc1.weight.device
        m = keep_mask[ell].bool().to(dev)
        rw0 = base_bank[ell].to(dev, dtype=torch.float32)
        rwt = expert_bank[ell].to(dev, dtype=torch.float32)

        r_sel = torch.where(m[:, None], rwt.r, rw0.r)
        b1_sel = torch.where(m, rwt.b1, rw0.b1)
        w_sel = torch.where(m[:, None], rwt.w, rw0.w)
        c_ell = rwt.b2 if use_expert_b2 else rw0.b2
        writeback_rw_to_mlp_module_(layer.mlp, r_sel, b1_sel, w_sel, c_ell)


@torch.no_grad()
def stream_mlp_inputs(
    vision_model: CLIPVisionModel,
    pixel_values: torch.Tensor,
    on_layer_input: Callable[[int, torch.Tensor], None],
) -> torch.Tensor:
    """Streams each layer's post-LN2 MLP input h_l [B, 197, 768] during forward execution."""
    handles = []
    try:
        for ell, layer in enumerate(_vision_layers(vision_model)):

            def _make_hook(idx: int):
                def _hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                    on_layer_input(idx, out.detach())

                return _hook

            handles.append(layer.layer_norm2.register_forward_hook(_make_hook(ell)))

        outputs = vision_model(pixel_values=pixel_values)
        if isinstance(outputs, torch.Tensor):
            return outputs.detach()
        return getattr(outputs, "pooler_output", outputs[1]).detach()
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def compute_layer_observables_closed_form(
    h_ell: torch.Tensor,
    rw_0: LayerRW,
    pair_delta: LayerPairDeltaCache,
    compute_dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Cancellation-free closed-form computation of all three token-level squared observables [B, 197, 3072]."""
    dev = h_ell.device
    h = h_ell.to(device=dev, dtype=compute_dtype)

    r_0 = rw_0.r.to(device=dev, dtype=compute_dtype)
    b1_0 = rw_0.b1.to(device=dev, dtype=compute_dtype)
    dr = pair_delta.dr.to(device=dev, dtype=compute_dtype)
    db1 = pair_delta.db1.to(device=dev, dtype=compute_dtype)

    z0 = F.linear(h, r_0, b1_0)
    dz = F.linear(h, dr, db1)
    at64, _a0_64, da64 = quick_gelu_delta_stable(z0.double(), dz.double())

    wn_t64 = pair_delta.norm_wt_sq64.to(device=dev, dtype=torch.float64)
    wn_064 = pair_delta.norm_w0_sq64.to(device=dev, dtype=torch.float64)
    wn_dw64 = pair_delta.norm_dw_sq64.to(device=dev, dtype=torch.float64)
    in_w0_dw64 = pair_delta.inner_w0_dw64.to(device=dev, dtype=torch.float64)

    act_sq64 = at64 * at64
    nat_sq64 = act_sq64 * wn_t64
    mod_sq64 = (
        (da64 * da64) * wn_064
        + act_sq64 * wn_dw64
        + 2.0 * (da64 * at64) * in_w0_dw64
    ).clamp_min(0.0)

    out_dt = torch.float64 if compute_dtype == torch.float64 else torch.float32
    return {
        "native_act_sq": act_sq64.to(dtype=out_dt),
        "native_contrib_sq": nat_sq64.to(dtype=out_dt),
        "ft_mod_sq": mod_sq64.to(dtype=out_dt),
    }


@torch.no_grad()
def measure_writeback_boundaries(
    expert_vision: CLIPVisionModel,
    base_vision: CLIPVisionModel,
    pixel_values: torch.Tensor,
) -> Dict[str, Any]:
    """Measures numerical errors of 0% writeback, b_2-only writeback, 100% writeback, and snapshot isolation."""
    dev = pixel_values.device
    bank_0 = extract_rw_bank(base_vision, device=dev, dtype=torch.float32)
    bank_t = extract_rw_bank(expert_vision, device=dev, dtype=torch.float32)
    r0_before = sum(float(rw.r.double().sum().item()) for rw in bank_0)
    rt_before = sum(float(rw.r.double().sum().item()) for rw in bank_t)

    captured_h: Dict[int, torch.Tensor] = {}
    stream_mlp_inputs(expert_vision, pixel_values, lambda ell, h: captured_h.__setitem__(ell, h.clone()))

    wb_model = deepcopy(base_vision).to(dev).eval()
    n_layers, n_slots = len(bank_0), bank_0[0].num_slots
    zero_mask = torch.zeros((n_layers, n_slots), dtype=torch.bool, device=dev)
    full_mask = torch.ones((n_layers, n_slots), dtype=torch.bool, device=dev)

    writeback_selected_slots_(wb_model, bank_0, bank_t, zero_mask, use_expert_b2=False)
    err_zero = {
        layer_label(ell): float(
            (_vision_layers(wb_model)[ell].mlp(captured_h[ell].float())
             - _vision_layers(base_vision)[ell].mlp(captured_h[ell].float())).abs().max().item()
        )
        for ell in range(n_layers)
    }

    writeback_selected_slots_(wb_model, bank_0, bank_t, zero_mask, use_expert_b2=True)
    err_b2 = {
        layer_label(ell): float(
            ((_vision_layers(wb_model)[ell].mlp(captured_h[ell].float())
              - _vision_layers(base_vision)[ell].mlp(captured_h[ell].float()))
             - (bank_t[ell].b2 - bank_0[ell].b2).view(1, 1, -1)).abs().max().item()
        )
        for ell in range(n_layers)
    }

    writeback_selected_slots_(wb_model, bank_0, bank_t, full_mask, use_expert_b2=True)
    err_full = {
        layer_label(ell): float(
            (_vision_layers(wb_model)[ell].mlp(captured_h[ell].float())
             - _vision_layers(expert_vision)[ell].mlp(captured_h[ell].float())).abs().max().item()
        )
        for ell in range(n_layers)
    }

    r0_after = sum(float(rw.r.double().sum().item()) for rw in bank_0)
    rt_after = sum(float(rw.r.double().sum().item()) for rw in bank_t)
    return {
        "zero_mask_base_b2_max_abs_err": max(err_zero.values()),
        "zero_mask_b2_only_isolation_max_abs_err": max(err_b2.values()),
        "full_mask_expert_mlp_max_abs_err": max(err_full.values()),
        "snapshot_checksum_drift_base": abs(r0_after - r0_before),
        "snapshot_checksum_drift_expert": abs(rt_after - rt_before),
    }


@torch.no_grad()
def _measure_single_trajectory_identity(
    traj_name: str,
    traj_model: CLIPVisionModel,
    expert_model: CLIPVisionModel,
    base_model: CLIPVisionModel,
    bank_t64: Sequence[LayerRW],
    bank_064: Sequence[LayerRW],
    deltas64: Sequence[LayerPairDeltaCache],
    deltas32: Sequence[LayerPairDeltaCache],
    pixel_values: torch.Tensor,
    sampled_slots: int,
) -> Dict[str, Any]:
    captured_h: Dict[int, torch.Tensor] = {}
    stream_mlp_inputs(traj_model, pixel_values, lambda ell, h: captured_h.__setitem__(ell, h.clone()))

    per_layer_results: Dict[str, Any] = {}
    max_vec_rel_fp64, max_vec_rel_fp32 = 0.0, 0.0
    max_cf_rel_fp64, max_cf_rel_fp32 = 0.0, 0.0
    rng = np.random.default_rng(12345)

    for ell in range(len(bank_t64)):
        h_raw = captured_h[ell]
        dev = h_raw.device
        mlp_t = _vision_layers(expert_model)[ell].mlp
        mlp_0 = _vision_layers(base_model)[ell].mlp

        h32 = h_raw.float()
        lhs32 = mlp_t(h32) - mlp_0(h32)
        rwt32 = bank_t64[ell].to(dev, dtype=torch.float32)
        rw032 = bank_064[ell].to(dev, dtype=torch.float32)
        dlt32 = deltas32[ell].to(dev, param_dtype=torch.float32)

        z0_32 = F.linear(h32, rw032.r, rw032.b1)
        dz_32 = F.linear(h32, dlt32.dr, dlt32.db1)
        at32_d, _, da32_d = quick_gelu_delta_stable(z0_32.double(), dz_32.double())
        at32, da32 = at32_d.float(), da32_d.float()

        rhs32 = dlt32.db2.view(1, 1, -1).expand_as(lhs32).clone()
        for s0 in range(0, rwt32.num_slots, 256):
            s1 = min(rwt32.num_slots, s0 + 256)
            q_chunk32 = (
                da32[..., s0:s1, None] * rw032.w[None, None, s0:s1, :]
                + at32[..., s0:s1, None] * dlt32.dw[None, None, s0:s1, :]
            )
            rhs32 = rhs32 + q_chunk32.sum(dim=-2)

        rel_l2_fp32 = float((lhs32 - rhs32).norm().item()) / max(float(lhs32.norm().item()), 1e-12)
        max_abs_fp32 = float((lhs32 - rhs32).abs().max().item())

        h64 = h_raw.double()
        mlp_t64 = deepcopy(mlp_t).to(device=dev, dtype=torch.float64).eval()
        mlp_064 = deepcopy(mlp_0).to(device=dev, dtype=torch.float64).eval()
        lhs64 = mlp_t64(h64) - mlp_064(h64)

        rwt64 = bank_t64[ell].to(dev, dtype=torch.float64)
        rw064 = bank_064[ell].to(dev, dtype=torch.float64)
        dlt64 = deltas64[ell].to(dev, param_dtype=torch.float64)

        at64 = quick_gelu_exact(F.linear(h64, rwt64.r, rwt64.b1))
        a064 = quick_gelu_exact(F.linear(h64, rw064.r, rw064.b1))
        rhs64 = (rwt64.b2 - rw064.b2).view(1, 1, -1).expand_as(lhs64).clone()
        for s0 in range(0, rwt64.num_slots, 256):
            s1 = min(rwt64.num_slots, s0 + 256)
            q_chunk64 = (
                at64[..., s0:s1, None] * rwt64.w[None, None, s0:s1, :]
                - a064[..., s0:s1, None] * rw064.w[None, None, s0:s1, :]
            )
            rhs64 = rhs64 + q_chunk64.sum(dim=-2)

        rel_l2_fp64 = float((lhs64 - rhs64).norm().item()) / max(float(lhs64.norm().item()), 1e-15)
        max_abs_fp64 = float((lhs64 - rhs64).abs().max().item())

        slot_ids = torch.tensor(
            rng.choice(rwt64.num_slots, size=min(sampled_slots, rwt64.num_slots), replace=False),
            device=dev,
            dtype=torch.long,
        )
        obs32 = compute_layer_observables_closed_form(h32, rw032, dlt32, compute_dtype=torch.float32)
        obs64 = compute_layer_observables_closed_form(h64, rw064, dlt64, compute_dtype=torch.float64)

        nat_vec64 = at64[..., slot_ids, None] * rwt64.w[None, None, slot_ids, :]
        q_vec64 = nat_vec64 - a064[..., slot_ids, None] * rw064.w[None, None, slot_ids, :]
        exp_nat_sq64 = (nat_vec64 * nat_vec64).sum(dim=-1)
        exp_mod_sq64 = (q_vec64 * q_vec64).sum(dim=-1)

        cf_nat_err64 = float(
            (obs64["native_contrib_sq"][..., slot_ids] - exp_nat_sq64).norm().item()
        ) / max(float(exp_nat_sq64.norm().item()), 1e-15)
        cf_mod_err64 = float(
            (obs64["ft_mod_sq"][..., slot_ids] - exp_mod_sq64).norm().item()
        ) / max(float(exp_mod_sq64.norm().item()), 1e-15)
        cf_mod_err32 = float(
            (obs32["ft_mod_sq"][..., slot_ids].double() - exp_mod_sq64).norm().item()
        ) / max(float(exp_mod_sq64.norm().item()), 1e-12)

        max_vec_rel_fp64 = max(max_vec_rel_fp64, rel_l2_fp64)
        max_vec_rel_fp32 = max(max_vec_rel_fp32, rel_l2_fp32)
        max_cf_rel_fp64 = max(max_cf_rel_fp64, max(cf_nat_err64, cf_mod_err64))
        max_cf_rel_fp32 = max(max_cf_rel_fp32, cf_mod_err32)

        per_layer_results[layer_label(ell)] = {
            "mlp_diff_l2_norm": float(lhs64.norm().item()),
            "vector_identity_fp64_rel_l2": rel_l2_fp64,
            "vector_identity_fp64_max_abs": max_abs_fp64,
            "vector_identity_fp32_rel_l2": rel_l2_fp32,
            "vector_identity_fp32_max_abs": max_abs_fp32,
            "closed_form_nat_fp64_rel_l2": cf_nat_err64,
            "closed_form_mod_fp64_rel_l2": cf_mod_err64,
            "closed_form_mod_fp32_rel_l2": cf_mod_err32,
        }

    return {
        "trajectory": traj_name,
        "max_vector_identity_fp64_rel_l2": max_vec_rel_fp64,
        "max_vector_identity_fp32_rel_l2": max_vec_rel_fp32,
        "max_closed_form_fp64_rel_l2": max_cf_rel_fp64,
        "max_closed_form_fp32_rel_l2": max_cf_rel_fp32,
        "per_layer": per_layer_results,
    }


@torch.no_grad()
def measure_mlp_identity_12layers(
    expert_vision: CLIPVisionModel,
    base_vision: CLIPVisionModel,
    pixel_values: torch.Tensor,
    sampled_slots: int = 64,
) -> Dict[str, Any]:
    """Measures 12-layer decomposition & closed-form errors across both expert & base trajectories."""
    expert_vision.eval()
    base_vision.eval()
    dev = pixel_values.device

    bank_t64 = extract_rw_bank(expert_vision, device=dev, dtype=torch.float64)
    bank_064 = extract_rw_bank(base_vision, device=dev, dtype=torch.float64)
    deltas64 = build_layer_pair_delta_caches(expert_vision, base_vision, device=dev, param_dtype=torch.float64)
    deltas32 = build_layer_pair_delta_caches(expert_vision, base_vision, device=dev, param_dtype=torch.float32)

    return {
        "num_images_tested": int(pixel_values.shape[0]),
        "sampled_slots_per_layer": int(sampled_slots),
        "expert_trajectory": _measure_single_trajectory_identity(
            "expert_trajectory_h_t", expert_vision, expert_vision, base_vision,
            bank_t64, bank_064, deltas64, deltas32, pixel_values, sampled_slots
        ),
        "base_trajectory": _measure_single_trajectory_identity(
            "base_trajectory_h_0", base_vision, expert_vision, base_vision,
            bank_t64, bank_064, deltas64, deltas32, pixel_values, sampled_slots
        ),
    }


@torch.no_grad()
def compute_functional_distance_stats(
    h_probe: torch.Tensor,
    r_left: torch.Tensor,
    b1_left: torch.Tensor,
    w_left: torch.Tensor,
    r_right: torch.Tensor,
    b1_right: torch.Tensor,
    w_right: torch.Tensor,
    compute_dtype: torch.dtype = torch.float32,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Computes [M_left, M_right] functional response distance & similarity in FP32 by default.

    Uses the single-neuron identity phi_i(h) = w_i * a_i(h) so we avoid materializing
    [N_tokens, M_left, M_right, 768]:
        E_i        = ||w_i||_2^2 * E_h[a_i(h)^2]
        E_j        = ||w_j||_2^2 * E_h[a_j(h)^2]
        C_{ij}     = <w_i, w_j>  * E_h[a_i(h) * a_j(h)]
        mse(i, j)  = max(E_i + E_j - 2 * C_{ij}, 0)
        rel(i, j)  = mse(i, j) / max(E_i, E_j, eps)
        cos(i, j)  = C_{ij} / sqrt(max(E_i * E_j, eps^2))

    Note: `rel_dist` and `func_cos` prevent two rarely-activated primitives (E_i ~ 0, E_j ~ 0)
    from receiving an artificially tiny raw MSE distance. Candidate scores only rank proposals;
    final sharing acceptance is determined strictly by end-to-end fidelity on affected experts.
    """
    h_flat = h_probe.reshape(-1, h_probe.shape[-1]).to(dtype=compute_dtype)
    n_tok = max(int(h_flat.shape[0]), 1)

    rl = r_left.to(device=h_flat.device, dtype=compute_dtype)
    bl = b1_left.to(device=h_flat.device, dtype=compute_dtype)
    wl = w_left.to(device=h_flat.device, dtype=compute_dtype)
    rr = r_right.to(device=h_flat.device, dtype=compute_dtype)
    br = b1_right.to(device=h_flat.device, dtype=compute_dtype)
    wr = w_right.to(device=h_flat.device, dtype=compute_dtype)

    a_left = quick_gelu_exact(F.linear(h_flat, rl, bl))          # [N_tok, M_left]
    a_right = quick_gelu_exact(F.linear(h_flat, rr, br))         # [N_tok, M_right]

    e_left = (wl * wl).sum(dim=-1) * (a_left * a_left).mean(dim=0)    # [M_left]
    e_right = (wr * wr).sum(dim=-1) * (a_right * a_right).mean(dim=0) # [M_right]

    cross_a = (a_left.t() @ a_right) / float(n_tok)              # [M_left, M_right]
    cross_w = wl @ wr.t()                                        # [M_left, M_right]
    cross_phi = cross_w * cross_a                                # [M_left, M_right]

    mse_dist = (e_left[:, None] + e_right[None, :] - 2.0 * cross_phi).clamp_min(0.0)
    max_energy = torch.maximum(e_left[:, None], e_right[None, :]).clamp_min(eps)
    rel_dist = mse_dist / max_energy
    denom_cos = torch.sqrt((e_left[:, None] * e_right[None, :]).clamp_min(eps * eps))
    func_cos = (cross_phi / denom_cos).clamp(-1.0, 1.0)

    return {
        "energy_left": e_left.float(),
        "energy_right": e_right.float(),
        "mse_dist": mse_dist.float(),
        "rel_dist": rel_dist.float(),
        "func_cos": func_cos.float(),
    }


@torch.no_grad()
def compute_pairwise_functional_distance_matrix(
    h_probe: torch.Tensor,
    r_left: torch.Tensor,
    b1_left: torch.Tensor,
    w_left: torch.Tensor,
    r_right: torch.Tensor,
    b1_right: torch.Tensor,
    w_right: torch.Tensor,
    normalize: bool = True,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Returns normalized relative functional distance `rel_dist` (default) or raw `mse_dist` in FP32."""
    stats = compute_functional_distance_stats(
        h_probe, r_left, b1_left, w_left, r_right, b1_right, w_right, compute_dtype=compute_dtype
    )
    return stats["rel_dist"] if normalize else stats["mse_dist"]
