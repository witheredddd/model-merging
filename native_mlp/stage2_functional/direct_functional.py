"""Decoupled direct conditional functional learning (clean single mainline).

Separates functional representation learning from native RW parameter generation:
  - Encoder: DirectFunctionEncoder([B,C,197,768] active pairs) -> z_k in S^63.
      Pure Attention over all 197 tokens with fixed constant delta_gain=32.0.
      NO handcrafted RMS/log-RMS stats, NO orthogonal skip_proj + zero-init hacks,
      NO BatchNorm, NO RW/ID/Task inputs, NO Gaussian/vMF, NO inter-atom repulsion.
  - Predictor: ConditionalEffectPredictor(H_q, z_k) -> E_hat_k(x_q) in R^{197x768}.
      Full-rank 768D token space with 768x768 output projection.
      NEVER reads target ablated background B^-_{k,q} inside any trainable layer.
  - Observation interface: external exact frozen LayerNorm intervention:
      Delta_hat = ln_effect(B^-_{k,q}, E_hat, ln_weight, ln_bias, ln_eps).
  - Loss: F1 three-term prediction_loss averaged over two disjoint active context
      views (zA, zB) + explicit same-atom consistency (0.05 * (1 - zA^T zB)).

Also saves full checkpoints (best.pt, untrained_step0_encoder.pt), coordinates,
per-atom evaluation JSON, and complete [N,N] neighbor/distillation matrices (.npz).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .core import (
    AttentionBlock,
    AttentivePool,
    NativeObserver,
    Observation,
    ln_effect,
    metrics,
    native_effect,
    prediction_loss,
    quick_gelu,
    train_objective,
)
from .data import (
    NativeData,
    active_image_count,
    atom_splits,
    build_native_data,
    choose_rows,
    eval_plan,
    screen_active,
)


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def _save_pt(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return 0.0
    rx, ry = _rankdata(x), _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 1e-12 else 0.0


def _coord_stats(z: torch.Tensor) -> dict:
    zf = F.normalize(z.detach().float(), p=2, dim=-1)
    n = zf.shape[0]
    if n < 2:
        return {"mean": 0.0, "q10": 0.0, "median": 0.0, "q90": 0.0, "std": 0.0}
    sim = zf @ zf.T
    tri = sim[torch.triu(torch.ones((n, n), dtype=torch.bool, device=zf.device), diagonal=1)]
    qs = torch.quantile(tri, torch.tensor([0.1, 0.5, 0.9], device=zf.device))
    return {
        "mean": round(float(tri.mean().item()), 5),
        "std": round(float(tri.std().item()), 5),
        "q10": round(float(qs[0].item()), 5),
        "median": round(float(qs[1].item()), 5),
        "q90": round(float(qs[2].item()), 5),
    }


def _zero_linear_biases(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)


# ---------------------------------------------------------------------------
# Step 1: Clean Attention DirectFunctionEncoder (no RMS stats, no skip_proj)
# ---------------------------------------------------------------------------
class DirectFunctionEncoder(nn.Module):
    """Pure Attention encoder: paired active (H, B^-_k, Delta_k) -> z_k in S^63.

    Uses fixed constant invertible rescaling (delta_gain=32.0). No per-sample RMS
    normalization, no handcrafted log-RMS scalars, no orthogonal skip_proj, no
    BatchNorm, no RW/Task/Atom ID inputs.
    """

    def __init__(
        self,
        d_model: int = 768,
        tokens: int = 197,
        width: int = 128,
        sphere_dim: int = 64,
        heads: int = 4,
        delta_gain: float = 32.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.tokens = int(tokens)
        self.width = int(width)
        self.sphere_dim = int(sphere_dim)
        self.delta_gain = float(delta_gain)

        self.norm_h = nn.LayerNorm(self.d_model)
        self.norm_b = nn.LayerNorm(self.d_model)
        self.ctx_proj = nn.Linear(self.d_model * 2, self.width)
        self.position = nn.Parameter(torch.randn(1, self.tokens, self.width) * 0.01)

        # Bias-free delta interaction: standard delta-driven token entry
        self.delta_proj = nn.Linear(self.d_model, self.width, bias=False)
        self.delta_gate = nn.Linear(self.d_model, self.width, bias=False)

        self.token_block = AttentionBlock(self.width, heads)
        self.image_pool = AttentivePool(self.width, heads)
        self.set_block = AttentionBlock(self.width, heads)
        self.set_pool = AttentivePool(self.width, heads)
        self.out_norm = nn.LayerNorm(self.width)
        self.project = nn.Linear(self.width, self.sphere_dim, bias=False)

        _zero_linear_biases(self)

    def forward(self, obs: Observation) -> torch.Tensor:
        if obs.delta.ndim != 4 or obs.delta.shape != obs.h.shape or obs.h.shape != obs.background.shape:
            raise ValueError("expected matched [B,C,T,D] observation tensors")
        b, c, t, d = obs.delta.shape
        if (t, d) != (self.tokens, self.d_model):
            raise ValueError(f"expected ({self.tokens}, {self.d_model}), got ({t}, {d})")
        with torch.autocast(device_type=obs.delta.device.type, enabled=False):
            d_in = obs.delta.reshape(b * c, t, d).float() * self.delta_gain
            h = obs.h.reshape(b * c, t, d).float()
            bg = obs.background.reshape(b * c, t, d).float()

            ctx = self.ctx_proj(torch.cat((self.norm_h(h), self.norm_b(bg)), dim=-1)) + self.position[:, :t, :]
            tok = self.delta_proj(d_in) + ctx * torch.tanh(self.delta_gate(d_in))
            e_img = self.image_pool(self.token_block(tok)).reshape(b, c, self.width)
            z = self.project(self.out_norm(self.set_pool(self.set_block(e_img))))
            return F.normalize(z.float(), p=2, dim=-1, eps=1e-8)


# ---------------------------------------------------------------------------
# Step 2: Direct Conditional Functional Predictor G_psi(H_q, z_k) -> E_hat
# ---------------------------------------------------------------------------
class _CondAttnBlock(nn.Module):
    """Full-rank 768D conditional attention block with FiLM(c) and memory KV tokens."""

    def __init__(self, d_model: int, cond_dim: int, heads: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.film1 = nn.Linear(cond_dim, d_model * 2, bias=False)
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.film2 = nn.Linear(cond_dim, d_model * 2, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Mild residual scale for stable initialization without killing z gradients
        nn.init.normal_(self.film1.weight, std=0.02)
        nn.init.normal_(self.film2.weight, std=0.02)

    def forward(self, x: torch.Tensor, mem: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # x: [N, T, D], mem: [N, M, D], c: [N, C]
        g1, b1 = self.film1(c).chunk(2, dim=-1)
        y1 = self.norm1(x) * (1.0 + g1[:, None, :]) + b1[:, None, :]
        kv = torch.cat((y1, mem), dim=1)
        x = x + self.attn(y1, kv, kv, need_weights=False)[0]
        g2, b2 = self.film2(c).chunk(2, dim=-1)
        y2 = self.norm2(x) * (1.0 + g2[:, None, :]) + b2[:, None, :]
        return x + self.ff(y2)


class ConditionalEffectPredictor(nn.Module):
    """G_psi(H_q, z_k) -> E_hat_k(x_q) in full [B,Q,T,768] space.

    NEVER receives background B^-_{k,q} inside any trainable layer.
    B^-_{k,q} enters ONLY the external frozen exact LayerNorm observation interface.
    Uses a full-rank 768x768 output projection (no narrow linear head bottleneck).
    """

    def __init__(
        self,
        ln_weight: torch.Tensor,
        ln_bias: torch.Tensor,
        ln_eps: float,
        *,
        tokens: int = 197,
        sphere_dim: int = 64,
        cond_dim: int = 256,
        n_mem: int = 4,
        n_layers: int = 2,
        heads: int = 8,
        out_scale: float = 0.05,
    ) -> None:
        super().__init__()
        d = int(ln_weight.numel())
        self.d_model = d
        self.tokens = int(tokens)
        self.sphere_dim = int(sphere_dim)
        self.cond_dim = int(cond_dim)
        self.n_mem = int(n_mem)
        self.out_scale = float(out_scale)
        self.ln_eps = float(ln_eps)
        self.register_buffer("ln_weight", ln_weight.detach().float().clone())
        self.register_buffer("ln_bias", ln_bias.detach().float().clone())

        self.cond_mlp = nn.Sequential(
            nn.Linear(self.sphere_dim, self.cond_dim),
            nn.GELU(),
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.GELU(),
        )
        self.norm_h = nn.LayerNorm(d)
        self.pos_q = nn.Parameter(torch.randn(1, self.tokens, d) * 0.01)

        # Initial multiplicative conditioning (NO unmodulated 1 + H bypass)
        self.init_film = nn.Linear(self.cond_dim, d * 2, bias=False)
        self.mem_proj = nn.Linear(self.cond_dim, self.n_mem * d)
        self.blocks = nn.ModuleList([_CondAttnBlock(d, self.cond_dim, heads=heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.out_film = nn.Linear(self.cond_dim, d * 2, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)  # full-rank 768 x 768

    def predict_effect(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Purely G_psi(H_q, z_k) -> E_hat [B, Q, T, D]; NO background argument."""
        b, q, t, d = h.shape
        if z.shape != (b, self.sphere_dim) or (t, d) != (self.tokens, self.d_model):
            raise ValueError("mismatched predictor shapes")
        with torch.autocast(device_type=h.device.type, enabled=False):
            zf = z.float()
            hf = h.reshape(b * q, t, d).float()
            c_b = self.cond_mlp(zf * math.sqrt(float(self.sphere_dim)))  # [B, C]
            c = c_b[:, None, :].expand(b, q, self.cond_dim).reshape(b * q, self.cond_dim)
            mem = self.mem_proj(c_b).reshape(b, 1, self.n_mem, d).expand(b, q, self.n_mem, d).reshape(b * q, self.n_mem, d)

            g0, b0 = self.init_film(c).chunk(2, dim=-1)
            x = (self.norm_h(hf) + self.pos_q[:, :t, :]) * g0[:, None, :] + b0[:, None, :]
            for blk in self.blocks:
                x = blk(x, mem, c)
            go, bo = self.out_film(c).chunk(2, dim=-1)
            y = self.out_norm(x) * go[:, None, :] + bo[:, None, :]
            return (self.out_proj(y) * self.out_scale).reshape(b, q, t, d)

    def forward(self, z: torch.Tensor, h: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
        e_hat = self.predict_effect(z, h)
        with torch.autocast(device_type=h.device.type, enabled=False):
            return ln_effect(background.float(), e_hat, self.ln_weight, self.ln_bias, self.ln_eps)


class DirectFunctionalModel(nn.Module):
    def __init__(
        self,
        ln_weight: torch.Tensor,
        ln_bias: torch.Tensor,
        ln_eps: float,
        *,
        tokens: int = 197,
        width: int = 128,
        sphere_dim: int = 64,
        cond_dim: int = 256,
        n_mem: int = 4,
        n_layers: int = 2,
        enc_heads: int = 4,
        dec_heads: int = 8,
        delta_gain: float = 32.0,
        out_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.encoder = DirectFunctionEncoder(
            d_model=int(ln_weight.numel()),
            tokens=tokens,
            width=width,
            sphere_dim=sphere_dim,
            heads=enc_heads,
            delta_gain=delta_gain,
        )
        self.observer = ConditionalEffectPredictor(
            ln_weight,
            ln_bias,
            ln_eps,
            tokens=tokens,
            sphere_dim=sphere_dim,
            cond_dim=cond_dim,
            n_mem=n_mem,
            n_layers=n_layers,
            heads=dec_heads,
            out_scale=out_scale,
        )


# ---------------------------------------------------------------------------
# GPU-Cached Observation & Episode Helpers (bit-exact with data.py)
# ---------------------------------------------------------------------------
def _observe_gpu(data: NativeData, gpu_parts: dict, part: str, atoms, rows) -> Observation:
    p = data.parts[part]
    gh, gfull = gpu_parts[part]
    atoms = np.asarray(atoms, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    n, c = rows.shape
    rid = rows.reshape(-1)
    aid = np.repeat(atoms, c)
    if not data.membership[p.env[rid], aid].all():
        raise ValueError("attempted native ablation of a non-member atom")
    idx = torch.as_tensor(rid, dtype=torch.long, device=data.device)
    a = torch.as_tensor(aid, dtype=torch.long, device=data.device)
    h = gh.index_select(0, idx)
    full = gfull.index_select(0, idx)
    eff = native_effect(h, data.r[a], data.b[a], data.w[a])
    bg = full - eff
    d = (
        F.layer_norm(full, (full.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps)
        - F.layer_norm(bg, (bg.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps)
    )
    return Observation(h, bg, d).reshape(n, c)


def _fast_episode(data: NativeData, gpu_parts: dict, atoms, ctx: int, qry: int, rng):
    p = data.parts["train"]
    atoms = np.asarray(atoms, dtype=np.int64)
    anchors = np.full(len(atoms), -1, dtype=np.int64)
    remaining = list(range(len(atoms)))
    while remaining:
        counts = p.active[:, atoms[remaining]].sum(1)
        best = np.flatnonzero(counts == counts.max())
        row = int(rng.choice(best))
        assigned = [i for i in remaining if p.active[row, atoms[i]]]
        anchors[assigned] = row
        assigned_set = set(assigned)
        remaining = [i for i in remaining if i not in assigned_set]
    a_rows, b_rows, q_rows = [], [], []
    for atom, anchor in zip(atoms, anchors):
        sel = choose_rows(p, int(atom), qry + 2 * ctx, rng, include=anchor)
        q_rows.append(sel[:qry])
        a_rows.append(sel[qry : qry + ctx])
        b_rows.append(sel[qry + ctx :])
    return (
        _observe_gpu(data, gpu_parts, "train", atoms, np.stack(a_rows)),
        _observe_gpu(data, gpu_parts, "train", atoms, np.stack(b_rows)),
        _observe_gpu(data, gpu_parts, "train", atoms, np.stack(q_rows)),
    )


def _balanced_subset(data: NativeData, atoms: np.ndarray, per_kind: int, seed: int) -> np.ndarray:
    if not per_kind:
        return np.asarray(atoms, dtype=np.int64)
    rng = np.random.default_rng(seed)
    out = []
    for k in (0, 1, 2):
        g = np.asarray([a for a in atoms if data.kind[a] == k], dtype=np.int64)
        out.extend(rng.choice(g, min(len(g), per_kind), replace=False).tolist())
    return np.asarray(out, dtype=np.int64)


# ---------------------------------------------------------------------------
# Self-Test (includes FP64 SVD rank<=256 verification!)
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    import inspect
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, t = 768, 197
    lw = torch.ones(d, device=dev)
    lb = torch.zeros(d, device=dev)
    model = DirectFunctionalModel(lw, lb, 1e-5, tokens=t).to(dev)

    # 1. Zero BatchNorm & zero handcrafted RMS attributes
    bn_cnt = sum(1 for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)))
    assert bn_cnt == 0, f"found {bn_cnt} BatchNorm"
    assert not hasattr(model.encoder, "skip_proj"), "unexpected skip_proj"
    sig = inspect.signature(model.observer.predict_effect)
    assert list(sig.parameters.keys()) == ["z", "h"], f"predict_effect signature leaks bg: {sig}"

    # 2. Exact FP64 SVD check on NativeObserver (verifying fix for FP32->FP64 cast bug)
    obs_test = NativeObserver(lw.cpu(), lb.cpu(), 1e-5, sphere_dim=64, width=256).double().eval()
    zs = F.normalize(torch.randn(512, 64, dtype=torch.float64), p=2, dim=-1)
    u = obs_test.net(zs * math.sqrt(64.0))
    w_out = (u @ obs_test.w.weight.double().T + obs_test.w.bias.double()) * float(obs_test.head_scale)
    s_c = torch.linalg.svdvals(w_out - w_out.mean(dim=0, keepdim=True))
    tol = s_c[0] * 1e-10
    rank_c = int((s_c > tol).sum().item())
    assert rank_c <= 256, f"FP64 centered rank exceeded 256: {rank_c}"

    # 3. Full-rank 768x768 output projection check
    assert model.observer.out_proj.weight.shape == (768, 768)

    # 4. Batch invariance + silent-bg immunity inside predict_effect + backward smoke
    model.eval()
    h = torch.randn(2, 4, t, d, device=dev)
    bg = torch.randn(2, 4, t, d, device=dev)
    dl = torch.randn(2, 4, t, d, device=dev) * 0.03
    z_pair = model.encoder(Observation(h, bg, dl))
    z_one = model.encoder(Observation(h[:1], bg[:1], dl[:1]))
    bi_err = float((z_pair[:1] - z_one).abs().max().item())
    assert bi_err < 1e-5, f"batch invariance err={bi_err}"
    assert abs(float(z_pair.norm(dim=-1).mean().item()) - 1.0) < 1e-5
    step0_cos = float((z_pair[0] * z_pair[1]).sum().item())

    # Backward + finite loss check
    model.train()
    ca = Observation(h, bg, dl)
    cb = Observation(torch.randn_like(h), torch.randn_like(bg), torch.randn_like(dl) * 0.03)
    qr = Observation(torch.randn_like(h), torch.randn_like(bg), torch.randn_like(dl) * 0.03)
    loss, det = train_objective(model, ca, cb, qr, consistency_weight=0.05)
    assert bool(torch.isfinite(loss))
    loss.backward()
    enc_gn = math.sqrt(sum(float(p.grad.square().sum().item()) for p in model.encoder.parameters() if p.grad is not None))
    dec_gn = math.sqrt(sum(float(p.grad.square().sum().item()) for p in model.observer.parameters() if p.grad is not None))
    assert enc_gn > 0 and dec_gn > 0

    # 5. Check outlier-free pairwise win_prob_vs_random sanity (random -> ~0.5)
    rng = np.random.default_rng(0)
    rand_m = rng.random((40, 40))
    assert 0.35 < _pairwise_win_prob(np.arange(40), rand_m, rng) < 0.65

    print(
        json.dumps(
            {
                "status": "PASS",
                "device": str(dev),
                "fp64_native_observer_centered_rank": rank_c,
                "batch_invariance_max_abs": bi_err,
                "step0_pair_cos": round(step0_cos, 4),
                "loss": round(float(loss.detach()), 4),
                "enc_grad_norm": round(enc_gn, 4),
                "dec_grad_norm": round(dec_gn, 4),
            },
            indent=2,
        ),
        flush=True,
    )


# ---------------------------------------------------------------------------
# Evaluation, Cross-Environment Transfer, Cross-Private Neighborhoods & Distillation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_plan(model: DirectFunctionalModel, data: NativeData, gpu_parts: dict, plan: dict, prefix: str, batch_size: int = 8):
    model.eval()
    c_part = f"{prefix}_ctx"
    q_part = f"{prefix}_qry"
    atoms = plan["atoms"]
    if not len(atoms):
        return {"requested": plan["requested"], "evaluated": 0, "skipped_global_atom_ids": data.atom_ids[plan["skipped_atoms"]].tolist()}, None, None

    za_l, zb_l, z_l = [], [], []
    for s in range(0, len(atoms), batch_size):
        sl = slice(s, s + batch_size)
        oa = _observe_gpu(data, gpu_parts, c_part, atoms[sl], np.stack(plan["a"][sl]))
        ob = _observe_gpu(data, gpu_parts, c_part, atoms[sl], np.stack(plan["b"][sl]))
        za, zb = model.encoder(oa), model.encoder(ob)
        za_l.append(za)
        zb_l.append(zb)
        z_l.append(F.normalize(0.5 * (za + zb), p=2, dim=-1, eps=1e-8))
    za_all, zb_all, z_all = torch.cat(za_l), torch.cat(zb_l), torch.cat(z_l)
    z_sw = z_all.roll(1, 0)
    ctx_cos = (za_all * zb_all).sum(dim=-1)

    recs = []
    for s in range(0, len(atoms), batch_size):
        sl = slice(s, s + batch_size)
        oq = _observe_gpu(data, gpu_parts, q_part, atoms[sl], np.stack(plan["q"][sl]))
        pred = model.observer(z_all[sl], oq.h, oq.background)
        pred_a = model.observer(za_all[sl], oq.h, oq.background)
        pred_sw = model.observer(z_sw[sl], oq.h, oq.background)
        n_b, q_b = oq.h.shape[:2]
        m = metrics(pred.reshape(n_b * q_b, *pred.shape[2:]), oq.delta.reshape(n_b * q_b, *oq.delta.shape[2:]))
        ma = metrics(pred_a.reshape(n_b * q_b, *pred_a.shape[2:]), oq.delta.reshape(n_b * q_b, *oq.delta.shape[2:]))
        ms = metrics(pred_sw.reshape(n_b * q_b, *pred_sw.shape[2:]), oq.delta.reshape(n_b * q_b, *oq.delta.shape[2:]))
        for i, aid in enumerate(atoms[sl]):
            j = slice(i * q_b, (i + 1) * q_b)
            recs.append(
                {
                    "global_atom_id": int(data.atom_ids[aid]),
                    "kind": int(data.kind[aid]),
                    "context_cos": float(ctx_cos[s + i].item()),
                    "rel": float(m["rel"][j].mean().item()),
                    "one_view_rel": float(ma["rel"][j].mean().item()),
                    "cos": float(m["cos"][j].mean().item()),
                    "optimal_positive_scale_rel": float(m["optimal_positive_scale_rel"][j].mean().item()),
                    "energy_ratio": float(m["energy_ratio"][j].mean().item()),
                    "swapped_rel": float(ms["rel"][j].mean().item()),
                    "swapped_cos": float(ms["cos"][j].mean().item()),
                }
            )

    def _agg(rows):
        if not rows:
            return {"n": 0}
        keys = ("context_cos", "rel", "one_view_rel", "cos", "optimal_positive_scale_rel", "energy_ratio", "swapped_rel", "swapped_cos")
        d = {"n": len(rows), "zero_change_baseline_rel": 1.0}
        for k in keys:
            d[k] = round(float(np.mean([r[k] for r in rows])), 5)
        d["rel_median"] = round(float(np.median([r["rel"] for r in rows])), 5)
        return d

    summary = {
        "requested": int(plan["requested"]),
        "evaluated": len(recs),
        "skipped_global_atom_ids": data.atom_ids[plan["skipped_atoms"]].tolist(),
        "overall": _agg(recs),
        "by_kind": {str(k): _agg([r for r in recs if r["kind"] == k]) for k in (0, 1, 2)},
        "coord_cos_descriptive": _coord_stats(z_all),
    }
    return summary, z_all.detach(), recs


@torch.no_grad()
def shared_transfer_audit(model: DirectFunctionalModel, data: NativeData, gpu_parts: dict, unseen_atoms: np.ndarray, ctx: int, qry: int, seed: int) -> dict:
    model.eval()
    rng = np.random.default_rng(seed)
    pc, pq = data.parts["test_ctx"], data.parts["test_qry"]
    shared = [int(a) for a in unseen_atoms if int(data.kind[a]) == 0]
    recs = []
    for a in shared:
        per = {}
        ok = True
        for e in (0, 1):
            rc = np.flatnonzero(pc.active[:, a] & (pc.env == e))
            rq = np.flatnonzero(pq.active[:, a] & (pq.env == e))
            uc = np.unique(pc.image[rc])
            uq = np.unique(pq.image[rq])
            if len(uc) < ctx or len(uq) < qry:
                ok = False
                break
            sc = np.asarray([rng.choice(rc[pc.image[rc] == img]) for img in rng.choice(uc, ctx, replace=False)], dtype=np.int64)
            sq = np.asarray([rng.choice(rq[pq.image[rq] == img]) for img in rng.choice(uq, qry, replace=False)], dtype=np.int64)
            per[e] = (sc, sq)
        if not ok:
            continue
        zs = {e: model.encoder(_observe_gpu(data, gpu_parts, "test_ctx", [a], per[e][0][None])) for e in (0, 1)}
        oqs = {e: _observe_gpu(data, gpu_parts, "test_qry", [a], per[e][1][None]) for e in (0, 1)}
        item = {"global_atom_id": int(data.atom_ids[a]), "context_cos": float((zs[0] * zs[1]).sum().item())}
        for ec in (0, 1):
            for eq in (0, 1):
                pred = model.observer(zs[ec], oqs[eq].h, oqs[eq].background)
                m = metrics(pred.reshape(qry, *pred.shape[2:]), oqs[eq].delta.reshape(qry, *oqs[eq].delta.shape[2:]))
                item[f"env{ec}_to_env{eq}_rel"] = float(m["rel"].mean().item())
                item[f"env{ec}_to_env{eq}_cos"] = float(m["cos"].mean().item())
        recs.append(item)
    means = {k: round(float(np.mean([r[k] for r in recs])), 5) for k in recs[0] if k != "global_atom_id"} if recs else {}
    return {"requested": len(shared), "evaluated": len(recs), "means": means, "records": recs}


def _pairwise_win_prob(nn_idx: np.ndarray, err_mat: np.ndarray, rng: np.random.Generator) -> float:
    """Outlier-proof probability that 1-NN error < uniformly random candidate error (random = 0.5)."""
    n = len(nn_idx)
    wins = []
    for i in range(n):
        cands = [j for j in range(n) if j != i and np.isfinite(err_mat[i, j])]
        j_nn = int(nn_idx[i])
        if not cands or not np.isfinite(err_mat[i, j_nn]):
            continue
        e_nn = err_mat[i, j_nn]
        vals = err_mat[i, cands]
        wins.append(float((e_nn < vals).mean() + 0.5 * (e_nn == vals).mean()))
    return float(np.mean(wins)) if wins else 0.5


@torch.no_grad()
def build_neighbor_matrices_and_audit(
    model: DirectFunctionalModel,
    enc_step0: DirectFunctionEncoder,
    data: NativeData,
    gpu_parts: dict,
    plan: dict,
    prefix: str,
    seed: int,
    save_npz_path: Path,
) -> dict:
    """Compute & persist full [N, N] matrices covering BOTH intra-expert AND cross-private pairs."""
    model.eval()
    enc_step0.eval()
    atoms = plan["atoms"]
    n = len(atoms)
    c_part = f"{prefix}_ctx"
    q_part = f"{prefix}_qry"

    # Encoded coordinates on disjoint ctx (trained vs untrained Step-0)
    zt_l, z0_l = [], []
    for s in range(0, n, 16):
        sl = slice(s, s + 16)
        oa = _observe_gpu(data, gpu_parts, c_part, atoms[sl], np.stack(plan["a"][sl]))
        ob = _observe_gpu(data, gpu_parts, c_part, atoms[sl], np.stack(plan["b"][sl]))
        zt_l.append(F.normalize(0.5 * (model.encoder(oa) + model.encoder(ob)), p=2, dim=-1, eps=1e-8))
        z0_l.append(F.normalize(0.5 * (enc_step0(oa) + enc_step0(ob)), p=2, dim=-1, eps=1e-8))
    z_tr = torch.cat(zt_l, dim=0)
    z_0 = torch.cat(z0_l, dim=0)
    sim_tr = (z_tr @ z_tr.T).cpu().numpy()
    sim_0 = (z_0 @ z_0.T).cpu().numpy()

    # Common physical probe states (unmasked counterfactual probe so Cars-priv x MNIST-priv ARE evaluated!)
    pq = data.parts[q_part]
    gh, gfull = gpu_parts[q_part]
    rng = np.random.default_rng(seed)
    # Pick 16 balanced physical pictures across BOTH experts (32 rows total)
    uniq_imgs = np.unique(pq.image)
    pick_imgs = rng.choice(uniq_imgs, min(16, len(uniq_imgs)), replace=False)
    probe_rows = np.asarray([r for r in range(len(pq.image)) if pq.image[r] in set(pick_imgs.tolist())], dtype=np.int64)
    # Sort for determinism
    probe_rows = np.sort(probe_rows)
    h_p = gh.index_select(0, torch.as_tensor(probe_rows, device=data.device))
    f_p = gfull.index_select(0, torch.as_tensor(probe_rows, device=data.device))
    base_ln = F.layer_norm(f_p, (f_p.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps)

    ix = torch.as_tensor(atoms, dtype=torch.long, device=data.device)
    r_sub, b_sub, w_sub = data.r[ix], data.b[ix], data.w[ix]
    # Pre-LN read gate cos over common physical probe rows
    g_vecs = []
    for hc in h_p.split(16):
        g_vecs.append(quick_gelu(F.linear(hc, r_sub, b_sub)).permute(2, 0, 1).reshape(n, -1).cpu())
    g_unit = F.normalize(torch.cat(g_vecs, dim=1), p=2, dim=-1)
    gate_cos = (g_unit @ g_unit.T).numpy()

    # Common-probe functional Delta cosine (ALL pairs including Cars-priv x MNIST-priv!)
    dot_cp = np.zeros((n, n), dtype=np.float64)
    n_probe_rows = len(probe_rows)
    for ri in range(n_probe_rows):
        hr = h_p[ri : ri + 1].expand(n, -1, -1)
        fr = f_p[ri : ri + 1].expand(n, -1, -1)
        br = base_ln[ri : ri + 1].expand(n, -1, -1)
        # Process atom chunks to keep VRAM low
        du_list = []
        for s in range(0, n, 32):
            sl = slice(s, min(s + 32, n))
            g_a = quick_gelu(torch.einsum("ntd,nd->nt", hr[sl], r_sub[sl]) + b_sub[sl][:, None])
            eff = g_a[..., None] * w_sub[sl][:, None, :]
            dm = (F.layer_norm(fr[sl] + eff, (f_p.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps) - br[sl]).flatten(1)
            du_list.append(F.normalize(dm, p=2, dim=-1, eps=1e-12))
        du = torch.cat(du_list, dim=0)
        dot_cp += (du @ du.T).cpu().numpy()
    common_delta_cos = dot_cp / max(1, n_probe_rows)

    # Co-active delta cos (same env, active)
    act_q = pq.active[:, atoms]
    dot_co = np.zeros((n, n), dtype=np.float64)
    cnt_co = np.zeros((n, n), dtype=np.int64)
    for ri in range(len(pq.h)):
        aa = np.flatnonzero(act_q[ri])
        if len(aa) < 2:
            continue
        ga = torch.as_tensor(atoms[aa], dtype=torch.long, device=data.device)
        hr = gh[ri : ri + 1].expand(len(aa), -1, -1)
        fr = gfull[ri : ri + 1].expand(len(aa), -1, -1)
        du_l = []
        for s in range(0, len(aa), 32):
            sl = slice(s, min(s + 32, len(aa)))
            eff = native_effect(hr[sl], data.r[ga[sl]], data.b[ga[sl]], data.w[ga[sl]])
            dm = (
                F.layer_norm(fr[sl], (fr.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps)
                - F.layer_norm(fr[sl] - eff, (fr.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps)
            ).flatten(1)
            du_l.append(F.normalize(dm, p=2, dim=-1, eps=1e-12))
        du = torch.cat(du_l, dim=0)
        grid = np.ix_(aa, aa)
        dot_co[grid] += (du @ du.T).cpu().numpy()
        cnt_co[grid] += 1
    coactive_delta_cos = np.where(cnt_co > 0, dot_co / np.maximum(cnt_co, 1), np.nan)

    # Also write/read parameter cos purely for diagnostic logging (NEVER trained on)
    w_unit = F.normalize(w_sub.float(), p=2, dim=-1)
    r_unit = F.normalize(r_sub.float(), p=2, dim=-1)
    w_cos = (w_unit @ w_unit.T).cpu().numpy()
    r_cos = (r_unit @ r_unit.T).cpu().numpy()

    np.savez_compressed(
        save_npz_path,
        atom_ids=data.atom_ids[atoms],
        kinds=data.kind[atoms],
        z_trained_sim=sim_tr.astype(np.float32),
        z_step0_sim=sim_0.astype(np.float32),
        common_probe_delta_cos=common_delta_cos.astype(np.float32),
        coactive_delta_cos=coactive_delta_cos.astype(np.float32),
        coactive_counts=cnt_co.astype(np.int32),
        gate_cos=gate_cos.astype(np.float32),
        w_cos_diag=w_cos.astype(np.float32),
        r_cos_diag=r_cos.astype(np.float32),
    )

    kinds = data.kind[atoms]

    def _subset_corr(idx_a: np.ndarray, idx_b: np.ndarray | None = None):
        if idx_b is None:
            ti, tj = np.triu_indices(len(idx_a), k=1)
            gi, gj = idx_a[ti], idx_a[tj]
        else:
            gi, gj = np.meshgrid(idx_a, idx_b, indexing="ij")
            gi, gj = gi.reshape(-1), gj.reshape(-1)
        out = {"n_pairs": int(len(gi)), "n_coactive_pairs": int((cnt_co[gi, gj] > 0).sum())}
        for sname, smat in (("trained", sim_tr), ("untrained_step0", sim_0)):
            sv = smat[gi, gj]
            # Outlier-proof pairwise win prob on NEGATIVE common_probe_delta_cos (lower = more similar)
            if idx_b is None and len(idx_a) >= 4:
                sub_s = smat[np.ix_(idx_a, idx_a)] - 2.0 * np.eye(len(idx_a))
                nn_loc = np.argmax(sub_s, axis=1)
                sub_d = common_delta_cos[np.ix_(idx_a, idx_a)]
                win_p = _pairwise_win_prob(nn_loc, -sub_d, rng)
                nn_cp = float(sub_d[np.arange(len(idx_a)), nn_loc].mean())
                nn_w = float(w_cos[np.ix_(idx_a, idx_a)][np.arange(len(idx_a)), nn_loc].mean())
                nn_g = float(gate_cos[np.ix_(idx_a, idx_a)][np.arange(len(idx_a)), nn_loc].mean())
            elif idx_b is not None and len(idx_a) >= 2 and len(idx_b) >= 2:
                sub_s = smat[np.ix_(idx_a, idx_b)]
                nn_loc = np.argmax(sub_s, axis=1)
                sub_d = common_delta_cos[np.ix_(idx_a, idx_b)]
                # Cross-set win prob: does argmax z partner beat uniform random cross-set partner?
                wp = [float((-sub_d[i, nn_loc[i]] < -sub_d[i]).mean() + 0.5 * (sub_d[i, nn_loc[i]] == sub_d[i]).mean()) for i in range(len(idx_a))]
                win_p = float(np.mean(wp))
                nn_cp = float(sub_d[np.arange(len(idx_a)), nn_loc].mean())
                nn_w = float(w_cos[np.ix_(idx_a, idx_b)][np.arange(len(idx_a)), nn_loc].mean())
                nn_g = float(gate_cos[np.ix_(idx_a, idx_b)][np.arange(len(idx_a)), nn_loc].mean())
            else:
                win_p, nn_cp, nn_w, nn_g = 0.5, 0.0, 0.0, 0.0
            out[sname] = {
                "spearman_common_delta_cos": round(_spearman(sv, common_delta_cos[gi, gj]), 4),
                "spearman_coactive_delta_cos": round(_spearman(sv, coactive_delta_cos[gi, gj]), 4),
                "spearman_gate_cos": round(_spearman(sv, gate_cos[gi, gj]), 4),
                "spearman_w_cos_diag": round(_spearman(sv, w_cos[gi, gj]), 4),
                "spearman_r_cos_diag": round(_spearman(sv, r_cos[gi, gj]), 4),
                "nn1_common_delta_cos": round(nn_cp, 4),
                "nn1_w_cos_diag": round(nn_w, 4),
                "nn1_gate_cos": round(nn_g, 4),
                "win_prob_common_delta_vs_random": round(win_p, 4),
            }
        return out

    idx_all = np.arange(n, dtype=np.int64)
    idx_c = np.flatnonzero(kinds == 1)
    idx_m = np.flatnonzero(kinds == 2)
    return {
        "n_atoms": int(n),
        "n_common_probe_rows": int(n_probe_rows),
        "saved_npz": str(save_npz_path.name),
        "all_pairs": _subset_corr(idx_all),
        "cars_private_internal": _subset_corr(idx_c) if len(idx_c) >= 4 else {},
        "mnist_private_internal": _subset_corr(idx_m) if len(idx_m) >= 4 else {},
        "cross_private_cars_x_mnist": _subset_corr(idx_c, idx_m) if (len(idx_c) >= 2 and len(idx_m) >= 2) else {},
        "z_trained_stats": _coord_stats(z_tr),
        "z_step0_stats": _coord_stats(z_0),
    }


def _greedy_match_pairs(sim: np.ndarray) -> list[tuple[int, int]]:
    n = sim.shape[0]
    assert n % 2 == 0
    order = np.argsort(-sim[np.triu_indices(n, k=1)])
    ti, tj = np.triu_indices(n, k=1)
    used = np.zeros(n, dtype=bool)
    pairs = []
    for k in order:
        i, j = int(ti[k]), int(tj[k])
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            pairs.append((i, j))
            if len(pairs) * 2 == n:
                break
    return pairs


def _bipartite_match_pairs(sim_ab: np.ndarray) -> list[tuple[int, int]]:
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-sim_ab)
    return [(int(a), int(b)) for a, b in zip(ri, ci)]


def _distill_pair_batch(
    data: NativeData,
    gpu_parts: dict,
    pairs_global_idx: list[tuple[int, int]],
    train_rows: np.ndarray,
    eval_rows: np.ndarray,
    *,
    steps: int = 250,
    lr: float = 1e-2,
    seed: int = 0,
) -> dict:
    """Jointly distill each (teacher_a, teacher_b) pair -> 1 unmasked student RW atom.

    Evaluated on disjoint eval_rows using IDENTICAL pool-total teacher energy denominator!
    """
    torch.manual_seed(seed)
    m = len(pairs_global_idx)
    d = data.r.shape[-1]
    gh_tr, _ = gpu_parts["train"]
    gh_ev, _ = gpu_parts["test_qry"]
    h_tr = gh_tr.index_select(0, torch.as_tensor(train_rows, dtype=torch.long, device=data.device))  # [S, T, D]
    h_ev = gh_ev.index_select(0, torch.as_tensor(eval_rows, dtype=torch.long, device=data.device))

    ia = torch.tensor([p[0] for p in pairs_global_idx], dtype=torch.long, device=data.device)
    ib = torch.tensor([p[1] for p in pairs_global_idx], dtype=torch.long, device=data.device)

    with torch.no_grad():
        y_tr = (
            quick_gelu(torch.einsum("std,md->mst", h_tr, data.r[ia]) + data.b[ia][:, None, None])[..., None] * data.w[ia][:, None, None, :]
            + quick_gelu(torch.einsum("std,md->mst", h_tr, data.r[ib]) + data.b[ib][:, None, None])[..., None] * data.w[ib][:, None, None, :]
        )  # [M, S, T, D]
        y_ev = (
            quick_gelu(torch.einsum("std,md->mst", h_ev, data.r[ia]) + data.b[ia][:, None, None])[..., None] * data.w[ia][:, None, None, :]
            + quick_gelu(torch.einsum("std,md->mst", h_ev, data.r[ib]) + data.b[ib][:, None, None])[..., None] * data.w[ib][:, None, None, :]
        )
        # Initialize student RW at mean-sum teacher (fair, task-blind)
        r_init = 0.5 * (data.r[ia] + data.r[ib])
        b_init = 0.5 * (data.b[ia] + data.b[ib])
        w_init = data.w[ia] + data.w[ib]

    r_s = nn.Parameter(r_init.clone())
    b_s = nn.Parameter(b_init.clone())
    w_s = nn.Parameter(w_init.clone())
    opt = torch.optim.Adam([r_s, b_s, w_s], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _st in range(steps):
        opt.zero_grad(set_to_none=True)
        g = quick_gelu(torch.einsum("std,md->mst", h_tr, r_s) + b_s[:, None, None])
        pred = g[..., None] * w_s[:, None, None, :]
        loss = (pred - y_tr).square().sum(dim=(1, 2, 3)).sum() / y_tr.square().sum().clamp_min(1e-12)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        g_ev = quick_gelu(torch.einsum("std,md->mst", h_ev, r_s) + b_s[:, None, None])
        p_ev = g_ev[..., None] * w_s[:, None, None, :]
        err_per = (p_ev - y_ev).square().sum(dim=(1, 2, 3))
        tgt_per = y_ev.square().sum(dim=(1, 2, 3))
        pool_rel = float((err_per.sum() / tgt_per.sum().clamp_min(1e-12)).item())
        mean_pair_rel = float((err_per / tgt_per.clamp_min(1e-12)).mean().item())
        cos_ev = F.cosine_similarity(p_ev.flatten(1), y_ev.flatten(1), dim=-1, eps=1e-8)
        return {
            "n_pairs": m,
            "pool_total_rel_err": round(pool_rel, 5),
            "mean_pair_rel_err": round(mean_pair_rel, 5),
            "mean_pair_cos": round(float(cos_ev.mean().item()), 5),
            "pool_teacher_energy": round(float(tgt_per.sum().item()), 3),
        }


def run_distillation_audit(data: NativeData, gpu_parts: dict, npz_path: Path, seed: int) -> dict:
    """Intra-expert 2M->M and Cross-expert M+M->M unmasked joint native RW distillation."""
    npz = np.load(npz_path)
    gids = npz["atom_ids"]
    kinds = npz["kinds"]
    sim_tr = npz["z_trained_sim"]
    sim_0 = npz["z_step0_sim"]
    cp_cos = npz["common_probe_delta_cos"]
    w_cos = npz["w_cos_diag"]
    gid_to_loc = {int(g): i for i, g in enumerate(data.atom_ids)}
    locs = np.asarray([gid_to_loc[int(g)] for g in gids], dtype=np.int64)

    rng = np.random.default_rng(seed)
    # Use balanced physical pictures from train (distill) and test_qry (eval)
    p_tr = data.parts["train"]
    p_ev = data.parts["test_qry"]

    def _sample_env_rows(part, envs, per_env=24):
        rows = []
        for e in envs:
            cand = np.flatnonzero(part.env == e)
            rows.extend(rng.choice(cand, min(per_env, len(cand)), replace=False).tolist())
        return np.sort(np.asarray(rows, dtype=np.int64))

    res = {}
    # 1. Intra-Cars & Intra-MNIST (48 -> 24, identical teacher pool)
    for name, k_id, env in (("intra_cars_2to1", 1, 0), ("intra_mnist_2to1", 2, 1)):
        idx = np.flatnonzero(kinds == k_id)
        m_cap = min(48, (len(idx) // 2) * 2)
        if m_cap < 8:
            continue
        sub = idx[:m_cap]
        tr_r = _sample_env_rows(p_tr, (env,), per_env=32)
        ev_r = _sample_env_rows(p_ev, (env,), per_env=32)
        schemes = {
            "trained_z": _greedy_match_pairs(sim_tr[np.ix_(sub, sub)]),
            "untrained_z0": _greedy_match_pairs(sim_0[np.ix_(sub, sub)]),
            "random": [(int(a), int(b)) for a, b in rng.permutation(m_cap).reshape(-1, 2)],
            "oracle_common_delta_ref": _greedy_match_pairs(cp_cos[np.ix_(sub, sub)]),
        }
        res[name] = {
            "n_teachers": int(m_cap),
            "n_students": int(m_cap // 2),
            "results": {
                sn: _distill_pair_batch(
                    data, gpu_parts, [(int(locs[sub[i]]), int(locs[sub[j]])) for i, j in pr], tr_r, ev_r, steps=250, seed=seed + 1
                )
                for sn, pr in schemes.items()
            },
        }
        print(
            f"[distill {name}] "
            + " | ".join(f"{sn}={v['pool_total_rel_err']:.4f}(cos={v['mean_pair_cos']:.4f})" for sn, v in res[name]["results"].items()),
            flush=True,
        )

    # 2. Cross-expert Cars-priv + MNIST-priv -> unmasked shared student RW slots
    ic = np.flatnonzero(kinds == 1)
    im = np.flatnonzero(kinds == 2)
    m_x = min(48, len(ic), len(im))
    if m_x >= 8:
        sc, sm = ic[:m_x], im[:m_x]
        tr_r = _sample_env_rows(p_tr, (0, 1), per_env=24)
        ev_r = _sample_env_rows(p_ev, (0, 1), per_env=24)
        perm_m = rng.permutation(m_x)
        schemes_x = {
            "trained_z": _bipartite_match_pairs(sim_tr[np.ix_(sc, sm)]),
            "untrained_z0": _bipartite_match_pairs(sim_0[np.ix_(sc, sm)]),
            "random": [(i, int(perm_m[i])) for i in range(m_x)],
            "native_w_cos_ref": _bipartite_match_pairs(w_cos[np.ix_(sc, sm)]),
            "oracle_common_delta_ref": _bipartite_match_pairs(cp_cos[np.ix_(sc, sm)]),
        }
        res["cross_private_unmasked_shared"] = {
            "n_teachers": int(2 * m_x),
            "n_students": int(m_x),
            "results": {
                sn: _distill_pair_batch(
                    data, gpu_parts, [(int(locs[sc[i]]), int(locs[sm[j]])) for i, j in pr], tr_r, ev_r, steps=250, seed=seed + 2
                )
                for sn, pr in schemes_x.items()
            },
        }
        print(
            "[distill cross_private_unmasked_shared] "
            + " | ".join(
                f"{sn}={v['pool_total_rel_err']:.4f}(cos={v['mean_pair_cos']:.4f})"
                for sn, v in res["cross_private_unmasked_shared"]["results"].items()
            ),
            flush=True,
        )
    return res


@torch.no_grad()
def export_coordinates(model: DirectFunctionalModel, enc_step0: DirectFunctionEncoder, data: NativeData, gpu_parts: dict, count: int, batch_size: int, seed: int, out: Path) -> dict:
    p = data.parts["train"]
    rng = np.random.default_rng(seed)
    ids = np.asarray([a for a in range(len(data.atom_ids)) if active_image_count(p, a) >= count], dtype=np.int64)
    missing = np.setdiff1d(np.arange(len(data.atom_ids)), ids)
    if not len(ids):
        return {"exported": 0, "unsupported_global_atom_ids": data.atom_ids[missing].tolist()}
    rows = np.stack([choose_rows(p, int(a), count, rng) for a in ids])
    zt, z0 = [], []
    for s in range(0, len(ids), batch_size):
        sl = slice(s, s + batch_size)
        obs = _observe_gpu(data, gpu_parts, "train", ids[sl], rows[sl])
        zt.append(model.encoder(obs).cpu())
        z0.append(enc_step0(obs).cpu())
    zt_all = torch.cat(zt)
    z0_all = torch.cat(z0)
    _save_pt(
        out / "functional_coordinates.pt",
        {
            "z": zt_all,
            "z_step0": z0_all,
            "atom_ids": torch.from_numpy(data.atom_ids[ids]),
            "kind": torch.from_numpy(data.kind[ids]),
            "source_image_ids": torch.from_numpy(p.image[rows]),
            "source_environment": torch.from_numpy(p.env[rows]),
        },
    )
    return {
        "exported": int(len(ids)),
        "requested": int(len(data.atom_ids)),
        "context_count": int(count),
        "unsupported_count": int(len(missing)),
        "max_unit_norm_error": float((zt_all.norm(dim=1) - 1).abs().max()),
        "z_trained_stats": _coord_stats(zt_all),
        "z_step0_stats": _coord_stats(z0_all),
    }


def run_train(args) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = torch.device(args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    _save_json(out / "config.json", vars(args))
    t0 = time.time()

    data = build_native_data(args, device)
    splits, coverage = atom_splits(data, 2 * args.context + args.query, args.seed + 1)
    _save_json(
        out / "splits.json",
        {
            "provenance": data.provenance,
            "selected_atom_ids": data.atom_ids.tolist(),
            "kind": data.kind.tolist(),
            "splits_global_ids": {k: data.atom_ids[v].tolist() for k, v in splits.items()},
            "train_coverage": coverage,
            "threshold": data.threshold,
        },
    )
    # Physical forward oracle already ran in build_native_data; save compact oracle.json
    oracle = {"physical_forward_ablation": data.provenance["physical_forward_ablation_oracle"]}
    _save_json(out / "oracle.json", oracle)
    print(f"[data] ready in {time.time() - t0:.1f}s | splits={{k: len(v) for k, v in splits.items()}} -> "
          f"train={len(splits['train'])} val={len(splits['val'])} unseen={len(splits['unseen'])}", flush=True)

    # Cache train/val_ctx/val_qry on GPU for fast training (test_ctx/test_qry stay untouched until post-training!)
    gpu_parts = {
        k: (data.parts[k].h.to(device), data.parts[k].full.to(device))
        for k in ("train", "val_ctx", "val_qry")
    }
    mb = sum((h.numel() + f.numel()) * 4 for h, f in gpu_parts.values()) / (1024 ** 2)
    print(f"[gpu_cache] train/val_ctx/val_qry = {mb:.1f} MiB on {device}", flush=True)

    seen_val = _balanced_subset(data, splits["train"], args.eval_per_kind, args.seed + 3)
    plans_val = {
        "seen": eval_plan(data, seen_val, "val", args.context, args.query, args.seed + 4),
        "unseen": eval_plan(data, splits["val"], "val", args.context, args.query, args.seed + 5),
    }

    model = DirectFunctionalModel(
        data.ln_weight,
        data.ln_bias,
        data.ln_eps,
        tokens=data.parts["train"].h.shape[1],
        width=args.width,
        sphere_dim=64,
        cond_dim=args.cond_dim,
        n_mem=args.n_mem,
        n_layers=args.n_layers,
        enc_heads=4,
        dec_heads=8,
        delta_gain=args.delta_gain,
        out_scale=args.out_scale,
    ).to(device)
    # Persist exact Step-0 untrained encoder snapshot
    enc_step0 = copy.deepcopy(model.encoder).eval()
    _save_pt(out / "untrained_step0_encoder.pt", {"state_dict": enc_step0.state_dict(), "seed": args.seed})

    n_enc_p = sum(p.numel() for p in model.encoder.parameters())
    n_dec_p = sum(p.numel() for p in model.observer.parameters())
    print(f"[model] DirectFunctionEncoder={n_enc_p/1e6:.2f}M | ConditionalEffectPredictor={n_dec_p/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * math.ceil(len(splits["train"]) / args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    best, best_ep = float("inf"), -1
    rng = np.random.default_rng(args.seed + 6)
    visits = np.zeros(len(data.atom_ids), dtype=np.int64)
    step = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        vals = []
        order = rng.permutation(splits["train"])
        for i in range(0, len(order), args.batch):
            ids = order[i : i + args.batch]
            oa, ob, oq = _fast_episode(data, gpu_parts, ids, args.context, args.query, rng)
            opt.zero_grad(set_to_none=True)
            loss, det = train_objective(model, oa, ob, oq, consistency_weight=args.consistency)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {i}")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            visits[ids] += 1
            step += 1
            vals.append((len(ids), float(loss.detach()), float(det["prediction"]), float(det["same_view_cos"]), float(gn)))

        w = np.average(np.asarray(vals)[:, 1:], axis=0, weights=np.asarray(vals)[:, 0])
        entry = {
            "epoch": epoch,
            "step": step,
            "train_loss": round(float(w[0]), 5),
            "train_pred_loss": round(float(w[1]), 5),
            "same_view_cos": round(float(w[2]), 5),
            "grad_norm": round(float(w[3]), 4),
            "lr": opt.param_groups[0]["lr"],
            "elapsed_s": round(time.time() - t0, 1),
        }
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            vr = {}
            for k, pl in plans_val.items():
                vr[k], _, _ = evaluate_plan(model, data, gpu_parts, pl, "val", args.eval_batch)
            score = float(np.mean([vr[k]["overall"]["rel"] for k in ("seen", "unseen")]))
            entry["val_score_rel"] = round(score, 5)
            entry["val_seen"] = vr["seen"]
            entry["val_unseen"] = vr["unseen"]
            if score < best:
                best, best_ep = score, epoch
                _save_pt(
                    out / "best.pt",
                    {
                        "state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_score": score,
                        "config": vars(args),
                        "dictionary_reference": data.provenance["dictionary_ckpt"],
                    },
                )
            print(
                f"[F2] ep {epoch:3d}/{args.epochs} ({entry['elapsed_s']:5.1f}s) | tr={w[0]:.4f} same={w[2]:.4f} gn={w[3]:.2f} | "
                f"seen rel={vr['seen']['overall']['rel']:.4f} cos={vr['seen']['overall']['cos']:.4f} z={vr['seen']['coord_cos_descriptive']['median']:.3f} | "
                f"unseen rel={vr['unseen']['overall']['rel']:.4f} cos={vr['unseen']['overall']['cos']:.4f} z={vr['unseen']['coord_cos_descriptive']['median']:.3f} | best={best:.4f}",
                flush=True,
            )
        history.append(entry)
        with (out / "history.jsonl").open("a") as fp:
            fp.write(json.dumps(entry, allow_nan=False) + "\n")

    # Reload best checkpoint BEFORE touching held-out test partitions!
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"[best] reloaded epoch {best_ep} (val_score_rel={best:.4f}); now screening held-out test sets...", flush=True)

    for s in ("test_ctx", "test_qry"):
        screen_active(data, s, args.screen_images, args.screen_atoms)
        gpu_parts[s] = (data.parts[s].h.to(device), data.parts[s].full.to(device))

    test_seen_atoms = _balanced_subset(data, splits["train"], args.test_seen_per_kind, args.seed + 101)
    plans_test = {
        "seen": eval_plan(data, test_seen_atoms, "test", args.context, args.query, args.seed + 102),
        "unseen": eval_plan(data, splits["unseen"], "test", args.context, args.query, args.seed + 103),
    }
    test_reports, per_atom_eval, neighbor_audits = {}, {}, {}
    for k in ("seen", "unseen"):
        pl = plans_test[k]
        rep_k, z_k, recs_k = evaluate_plan(model, data, gpu_parts, pl, "test", args.eval_batch)
        test_reports[k] = rep_k
        per_atom_eval[f"test_{k}"] = recs_k
        if z_k is not None:
            _save_pt(
                out / f"test_coordinates_{k}.pt",
                {
                    "z": z_k.cpu(),
                    "atom_ids": torch.from_numpy(data.atom_ids[pl["atoms"]]),
                    "kind": torch.from_numpy(data.kind[pl["atoms"]]),
                    "context_image_ids": torch.from_numpy(
                        data.parts["test_ctx"].image[np.concatenate([np.stack(pl["a"]), np.stack(pl["b"])], axis=1)]
                    ),
                    "query_image_ids": torch.from_numpy(data.parts["test_qry"].image[np.stack(pl["q"])]),
                },
            )
            neighbor_audits[k] = build_neighbor_matrices_and_audit(
                model, enc_step0, data, gpu_parts, pl, "test", args.seed + 200 + (0 if k == "seen" else 1),
                out / f"neighbor_matrices_test_{k}.npz",
            )

    shared_transfer = shared_transfer_audit(model, data, gpu_parts, splits["unseen"], args.context, args.query, args.seed + 113)
    per_atom_eval["shared_cross_environment"] = shared_transfer.pop("records", [])
    distill_audit = run_distillation_audit(data, gpu_parts, out / "neighbor_matrices_test_unseen.npz", args.seed + 301)
    exported = export_coordinates(model, enc_step0, data, gpu_parts, args.export_context, args.eval_batch, args.seed + 112, out)

    _save_json(out / "per_atom_evaluation.json", per_atom_eval)
    report = {
        "method": "Direct decoupled conditional functional learning: G_psi(H_q, z_k) -> E_hat -> frozen exact LN",
        "config": vars(args),
        "physical_forward_ablation": oracle["physical_forward_ablation"],
        "train_coverage": coverage,
        "train_visits_summary": {
            "n_train": int(len(splits["train"])),
            "min": int(visits[splits["train"]].min()),
            "max": int(visits[splits["train"]].max()),
        },
        "best_epoch": best_ep,
        "best_validation_score_rel": round(best, 5),
        "zero_prediction_is_rel_1": True,
        "test": test_reports,
        "shared_cross_environment": shared_transfer,
        "neighborhood_audits": neighbor_audits,
        "joint_rw_distillation_on_blind_unseen": distill_audit,
        "coordinate_export": exported,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    _save_json(out / "report.json", report)
    print(f"Saved direct_functional artifacts to {out} in {report['elapsed_seconds']}s", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Clean mainline decoupled conditional functional learning")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("train")
    r.add_argument("--work-dir", default="/root/autodl-tmp/native_mlp/outputs/native_mlp")
    r.add_argument("--dictionary-ckpt", default=None)
    r.add_argument("--output", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--layer", type=int, default=10)
    r.add_argument("--seed", type=int, default=1042)
    r.add_argument("--max-shared", type=int, default=256)
    r.add_argument("--max-private", type=int, default=512)
    r.add_argument("--train-images", type=int, default=160)
    r.add_argument("--val-images", type=int, default=64)
    r.add_argument("--test-images", type=int, default=64)
    r.add_argument("--active-threshold", type=float, default=0.15)
    r.add_argument("--context", type=int, default=4)
    r.add_argument("--query", type=int, default=4)
    r.add_argument("--export-context", type=int, default=16)
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--eval-batch", type=int, default=8)
    r.add_argument("--epochs", type=int, default=120)
    r.add_argument("--lr", type=float, default=3e-4)
    r.add_argument("--weight-decay", type=float, default=1e-4)
    r.add_argument("--consistency", type=float, default=0.05)
    r.add_argument("--width", type=int, default=128)
    r.add_argument("--cond-dim", type=int, default=256)
    r.add_argument("--n-mem", type=int, default=4)
    r.add_argument("--n-layers", type=int, default=2)
    r.add_argument("--delta-gain", type=float, default=32.0)
    r.add_argument("--out-scale", type=float, default=0.05)
    r.add_argument("--capture-batch", type=int, default=1)
    r.add_argument("--screen-images", type=int, default=4)
    r.add_argument("--screen-atoms", type=int, default=32)
    r.add_argument("--eval-every", type=int, default=5)
    r.add_argument("--eval-per-kind", type=int, default=32)
    r.add_argument("--test-seen-per-kind", type=int, default=32)
    args = p.parse_args()
    if args.command == "selftest":
        run_selftest()
    else:
        run_train(args)


if __name__ == "__main__":
    main()
