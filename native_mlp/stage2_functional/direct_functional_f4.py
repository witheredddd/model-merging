"""F4 bounded functional-space repair, based on F3 a07590d.
Same active-image intervention encoder; no decoder, Gaussian or uniformity loss.
Supervise continuous signed functional similarity, not binary margin triplets.
Mixed, capacity-constrained native distillation on independent image partitions.
See F4_README.md for scope and acceptance criteria.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .core import (
    Observation,
    ln_effect,
    native_effect,
    quick_gelu,
)
from .data import (
    NativeData,
    Partition,
    active_image_count,
    build_native_data,
    choose_rows,
    screen_active,
)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=_json_default) + "\n")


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
    zf = F.normalize(z.detach().float(), p=2, dim=-1, eps=1e-8)
    n = zf.shape[0]
    if n < 2:
        return {"mean": 0.0, "std": 0.0, "q10": 0.0, "median": 0.0, "q90": 0.0}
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


# ---------------------------------------------------------------------------
# 1. Change-Driven Attention Encoder (Delayed Compression, Permanent 0->0)
# ---------------------------------------------------------------------------
class RMSNormNoBias(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


class BiasFreeMHA(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        assert dim % heads == 0
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        b, lq, d = q_in.shape
        lk = k_in.shape[1]
        q = self.q_proj(q_in).reshape(b, lq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).reshape(b, lk, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v_in).reshape(b, lk, self.heads, self.head_dim).transpose(1, 2)
        att = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5), dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).reshape(b, lq, d)
        return self.out_proj(out)


class BiasFreeSetBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, res_scale: float = 0.2) -> None:
        super().__init__()
        self.res_scale = float(res_scale)
        self.norm1 = RMSNormNoBias(dim)
        self.mha = BiasFreeMHA(dim, heads)
        self.norm2 = RMSNormNoBias(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2, bias=False),
            nn.GELU(),
            nn.Linear(dim * 2, dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        x = x + self.res_scale * self.mha(y, y, y)
        return x + self.res_scale * self.ff(self.norm2(x))


class BiasFreeSetPool(nn.Module):
    """Single-query attentive pooling: normalizes Keys only, keeps raw Value amplitudes."""

    def __init__(self, dim: int, heads: int = 8) -> None:
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, dim) * (dim ** -0.5))
        self.norm_k = RMSNormNoBias(dim)
        self.mha = BiasFreeMHA(dim, heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.seed.expand(x.shape[0], -1, -1)
        return self.mha(q, self.norm_k(x), x)[:, 0, :]


class DirectFunctionEncoder(nn.Module):
    """Change-driven Attention Encoder with delayed compression from full 768D Delta.

    - Context (H, B^-_k) and change (Delta_k) jointly compute token attention Keys.
    - Token attention aggregates UNCOMPRESSED 768D Delta_k values directly.
    - Downstream set layers are strictly bias-free RMSNorm + Attention so Delta == 0
      guarantees z == 0 permanently (both before and after training).
    """

    def __init__(
        self,
        d_model: int = 768,
        tokens: int = 197,
        key_dim: int = 128,
        n_queries: int = 8,
        set_width: int = 256,
        sphere_dim: int = 64,
        set_heads: int = 8,
        delta_gain: float = 32.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.tokens = int(tokens)
        self.key_dim = int(key_dim)
        self.n_queries = int(n_queries)
        self.set_width = int(set_width)
        self.sphere_dim = int(sphere_dim)
        self.delta_gain = float(delta_gain)

        # Context helps SELECT real changes without bypassing them into Values
        self.norm_h = nn.LayerNorm(self.d_model)
        self.norm_b = nn.LayerNorm(self.d_model)
        self.ctx_proj = nn.Linear(self.d_model * 2, self.key_dim)
        self.position = nn.Parameter(torch.randn(1, self.tokens, self.key_dim) * 0.01)

        self.key_delta = nn.Linear(self.d_model, self.key_dim, bias=False)
        self.key_gate = nn.Linear(self.d_model, self.key_dim, bias=False)
        self.key_norm = RMSNormNoBias(self.key_dim)
        self.tok_queries = nn.Parameter(torch.randn(1, self.n_queries, self.key_dim) * (self.key_dim ** -0.5))

        # Compress ONLY AFTER aggregating full 768D delta values across tokens
        self.img_proj = nn.Linear(self.n_queries * self.d_model, self.set_width, bias=False)
        self.set_block = BiasFreeSetBlock(self.set_width, heads=set_heads, res_scale=0.2)
        self.set_pool = BiasFreeSetPool(self.set_width, heads=set_heads)
        self.out_norm = RMSNormNoBias(self.set_width)
        self.project = nn.Linear(self.set_width, self.sphere_dim, bias=False)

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
            keys = self.key_norm(self.key_delta(d_in) + ctx * torch.tanh(self.key_gate(d_in)))
            q = self.tok_queries.expand(b * c, -1, -1)
            attn = F.softmax(torch.matmul(q, keys.transpose(-1, -2)) * (self.key_dim ** -0.5), dim=-1)
            # Aggregate FULL uncompressed 768D delta values directly!
            img_delta_768 = torch.matmul(attn, d_in)  # [B*C, n_queries, 768]

            e_img = self.img_proj(img_delta_768.reshape(b * c, self.n_queries * self.d_model)).reshape(b, c, self.set_width)
            pooled = self.set_pool(self.set_block(e_img))
            raw_z = self.project(self.out_norm(pooled))
            return F.normalize(raw_z.float(), p=2, dim=-1, eps=1e-8)


# ---------------------------------------------------------------------------
# 2. Exact Rank-1 LayerNorm Bidirectional Controlled-Replacement Distance
# ---------------------------------------------------------------------------
@torch.no_grad()
def _rank1_ln_pairwise_on_anchor_states(
    h_s: torch.Tensor,         # [S, T, D]
    full_s: torch.Tensor,      # [S, T, D]
    r_a: torch.Tensor,         # [D]
    b_a: torch.Tensor,         # scalar
    w_a: torch.Tensor,         # [D]
    r_all: torch.Tensor,       # [K, D]
    b_all: torch.Tensor,       # [K]
    v_all: torch.Tensor,       # [K, D] = ln_weight * (w_all - mean(w_all))
    w_centered_all: torch.Tensor,  # [K, D] = w_all - mean(w_all)
    g22_all: torch.Tensor,     # [K] = ||v_all||^2
    ln_weight: torch.Tensor,   # [D]
    ln_bias: torch.Tensor,     # [D]
    ln_eps: float,
    active_sq: float,
    k_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact rank-1 LN norm^2 and dot product for ALL K candidates B on anchor A's states.

    Returns (err_sum [K], dir_err_sum [K], valid_cnt [K]) over active states where
    BOTH ||Delta_A(x)|| >= thresh AND ||Delta_{B|A}(x)|| >= thresh.
    Zero [S, T, K, D] allocation; algebraically identical to explicit F.layer_norm.
    """
    dtype = h_s.dtype
    s_n, t_n, d = h_s.shape
    k_n = r_all.shape[0]
    nt = s_n * t_n

    h_f = h_s.reshape(nt, d)
    full_f = full_s.reshape(nt, d)
    eff_a = (quick_gelu(h_f @ r_a + b_a))[:, None] * w_a[None, :]
    bg_f = full_f - eff_a  # exact B^-_A

    mu_b = bg_f.mean(dim=-1, keepdim=True)
    c = bg_f - mu_b
    vb = c.square().mean(dim=-1, keepdim=True) + ln_eps
    sb = torch.rsqrt(vb)  # [nt, 1]
    u1 = ln_weight[None, :] * c  # [nt, D]
    g11 = u1.square().sum(dim=-1)  # [nt]

    da_tok = (
        F.layer_norm(full_f, (d,), ln_weight, ln_bias, ln_eps)
        - F.layer_norm(bg_f, (d,), ln_weight, ln_bias, ln_eps)
    )  # [nt, D]
    da_norm_sq = da_tok.reshape(s_n, t_n, d).square().sum(dim=(1, 2))  # [S]
    p1 = (u1 * da_tok).sum(dim=-1)  # [nt]
    inv_d = 1.0 / float(d)

    err_sum = torch.zeros(k_n, device=h_s.device, dtype=dtype)
    dir_err_sum = torch.zeros(k_n, device=h_s.device, dtype=dtype)
    valid_cnt = torch.zeros(k_n, device=h_s.device, dtype=torch.int64)

    for ks in range(0, k_n, k_chunk):
        ke = min(ks + k_chunk, k_n)
        rc = r_all[ks:ke]
        bc = b_all[ks:ke]
        vc = v_all[ks:ke]
        wc = w_centered_all[ks:ke]
        g22 = g22_all[ks:ke]  # [kc]

        a_b = quick_gelu(h_f @ rc.T + bc[None, :])  # [nt, kc]
        c_dot_w = c @ wc.T                          # [nt, kc]
        delta_var = inv_d * (2.0 * a_b * c_dot_w + a_b.square() * wc.square().sum(dim=-1)[None, :])
        vb_new = vb + delta_var
        # Stable algebra for rsqrt(vb_new)-rsqrt(vb); no subtraction of nearly equal numbers.
        # A true LN variance plus eps cannot be below eps. Fail if numerical cancellation occurs.
        if bool((vb_new <= 0).any()):
            raise FloatingPointError("nonpositive LayerNorm variance in exact relation evaluation")
        s_new = torch.rsqrt(vb_new)
        ds = -delta_var * (sb*s_new).square() / (sb+s_new)
        sa = s_new * a_b                            # [nt, kc]

        g12 = u1 @ vc.T                             # [nt, kc]
        p2 = da_tok @ vc.T                          # [nt, kc]
        db_sq_tok = ds.square() * g11[:, None] + 2.0 * ds * sa * g12 + sa.square() * g22[None, :]
        dot_tok = ds * p1[:, None] + sa * p2

        db_sq = db_sq_tok.reshape(s_n, t_n, ke - ks).sum(dim=1)  # [S, kc]
        dot = dot_tok.reshape(s_n, t_n, ke - ks).sum(dim=1)      # [S, kc]
        ok = (da_norm_sq[:, None] >= active_sq) & (db_sq >= active_sq)
        denom = (da_norm_sq[:, None] + db_sq).clamp_min(1e-24)
        d_err = ((da_norm_sq[:, None] + db_sq - 2.0 * dot).clamp_min(0.0)) / denom
        cos_val = dot / (da_norm_sq[:, None].clamp_min(1e-24) * db_sq.clamp_min(1e-24)).sqrt()
        cos_err = 1.0 - cos_val.clamp(-1.0, 1.0)

        err_sum[ks:ke] = torch.where(ok, d_err, torch.zeros_like(d_err)).sum(dim=0)
        dir_err_sum[ks:ke] = torch.where(ok, cos_err, torch.zeros_like(cos_err)).sum(dim=0)
        valid_cnt[ks:ke] = ok.sum(dim=0)

    return err_sum, dir_err_sum, valid_cnt


@torch.no_grad()
def compute_bidirectional_dfunc(
    data: NativeData,
    gpu_parts: dict,
    part_name: str,
    atom_indices: np.ndarray,
    *,
    allowed_rows: np.ndarray | None = None,
    q_max: int = 8,
    min_co_count: int = 2,
    seed: int = 0,
    k_chunk: int = 512,
    log_every: int = 0,
) -> dict:
    """Compute exact symmetric bidirectional D_func[i, j] over atom_indices.

    Non-evidenced pairs (co_count[i,j] < min_co_count or co_count[j,i] < min_co_count)
    are stored as NaN and masked out.
    """
    t0 = time.time()
    p = data.parts[part_name]
    gh, gfull = gpu_parts[part_name]
    atoms = np.asarray(atom_indices, dtype=np.int64)
    n = len(atoms)
    ix = torch.as_tensor(atoms, dtype=torch.long, device=data.device)
    r_all = data.r[ix].float()
    b_all = data.b[ix].float()
    w_all = data.w[ix].float()
    w_cent = w_all - w_all.mean(dim=-1, keepdim=True)
    v_all = data.ln_weight[None, :].float() * w_cent
    g22_all = v_all.square().sum(dim=-1)
    active_sq = float(data.threshold ** 2)

    allowed_mask = np.ones(len(p.h), dtype=bool)
    if allowed_rows is not None:
        allowed_mask[:] = False
        allowed_mask[allowed_rows] = True

    rng = np.random.default_rng(seed)
    err_dir = np.zeros((n, n), dtype=np.float32)
    cos_err_dir = np.zeros((n, n), dtype=np.float32)
    cnt_dir = np.zeros((n, n), dtype=np.int32)
    anchor_probe_count = np.zeros(n, dtype=np.int32)

    for i in range(n):
        a = int(atoms[i])
        rows_i = np.flatnonzero(p.active[:, a] & allowed_mask)
        if len(rows_i) == 0:
            continue
        # Sample up to q_max distinct physical pictures
        uniq_imgs = np.unique(p.image[rows_i])
        pick_imgs = rng.choice(uniq_imgs, min(q_max, len(uniq_imgs)), replace=False)
        sel_rows = np.asarray([rng.choice(rows_i[p.image[rows_i] == img]) for img in pick_imgs], dtype=np.int64)
        anchor_probe_count[i] = len(sel_rows)
        idx_t = torch.as_tensor(sel_rows, dtype=torch.long, device=data.device)
        e_s, c_s, cnt_s = _rank1_ln_pairwise_on_anchor_states(
            gh.index_select(0, idx_t),
            gfull.index_select(0, idx_t),
            r_all[i],
            b_all[i],
            w_all[i],
            r_all,
            b_all,
            v_all,
            w_cent,
            g22_all,
            data.ln_weight.float(),
            data.ln_bias.float(),
            data.ln_eps,
            active_sq,
            k_chunk=k_chunk,
        )
        cnt_np = cnt_s.cpu().numpy().astype(np.int32)
        cnt_dir[i] = cnt_np
        ok = cnt_np > 0
        e_np = e_s.cpu().numpy()
        c_np = c_s.cpu().numpy()
        err_dir[i, ok] = (e_np[ok] / cnt_np[ok]).astype(np.float32)
        cos_err_dir[i, ok] = (c_np[ok] / cnt_np[ok]).astype(np.float32)
        if log_every and ((i + 1) % log_every == 0 or i + 1 == n):
            print(f"  [D_func {part_name}] {i + 1}/{n} anchors ({time.time() - t0:.1f}s)", flush=True)

    valid_bidir = (cnt_dir >= min_co_count) & (cnt_dir.T >= min_co_count)
    np.fill_diagonal(valid_bidir, False)
    d_func = np.where(valid_bidir, 0.5 * (err_dir + err_dir.T), np.nan).astype(np.float32)
    d_cos = np.where(valid_bidir, 0.5 * (cos_err_dir + cos_err_dir.T), np.nan).astype(np.float32)
    return {
        "atom_indices": atoms,
        "d_func": d_func,
        "d_dir_err": d_cos,
        "valid_bidir": valid_bidir,
        "co_count": cnt_dir,
        "anchor_probe_count": anchor_probe_count,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _split_partition_by_physical_image(part: Partition, frac_a: float, seed: int) -> tuple[Partition, Partition]:
    uniq = np.unique(part.image)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_a = int(round(frac_a * len(perm)))
    imgs_a = set(perm[:n_a].tolist())
    mask_a = np.asarray([int(x) in imgs_a for x in part.image], dtype=bool)
    mask_b = ~mask_a
    assert not (set(part.image[mask_a].tolist()) & set(part.image[mask_b].tolist()))

    def _sub(m):
        idx = torch.from_numpy(np.flatnonzero(m))
        return Partition(
            part.h.index_select(0, idx),
            part.full.index_select(0, idx),
            part.env[m],
            part.image[m],
            part.active[m] if part.active is not None else None,
        )

    return _sub(mask_a), _sub(mask_b)


def _dfunc_summary(df: dict, kinds: np.ndarray, margin: float = 0.05) -> dict:
    d = df["d_func"]
    v = df["valid_bidir"]
    n = len(kinds)

    def _sub(ia, ib=None):
        if ib is None:
            ti, tj = np.triu_indices(len(ia), k=1)
            gi, gj = ia[ti], ia[tj]
        else:
            gi, gj = np.meshgrid(ia, ib, indexing="ij")
            gi, gj = gi.reshape(-1), gj.reshape(-1)
        vm = v[gi, gj]
        vals = d[gi[vm], gj[vm]]
        out = {"n_pairs": int(len(gi)), "n_evidenced": int(vm.sum()), "evidenced_frac": round(float(vm.mean()), 4) if len(gi) else 0.0}
        if len(vals):
            q = np.quantile(vals, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
            out.update({
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std()), 4),
                "q01_05_10_25_50_75_90_95": [round(float(x), 4) for x in q],
                "frac_lt_0_5": round(float((vals < 0.5).mean()), 4),
                "frac_lt_0_8": round(float((vals < 0.8).mean()), 4),
                "frac_lt_0_9": round(float((vals < 0.9).mean()), 4),
            })
        return out

    idx_all = np.arange(n)
    idx_c = np.flatnonzero(kinds == 1)
    idx_m = np.flatnonzero(kinds == 2)
    idx_s = np.flatnonzero(kinds == 0)
    # Count anchors with valid close/far triplets
    n_anchors_with_triplet = 0
    for i in range(n):
        ev = np.flatnonzero(v[i])
        if len(ev) >= 2 and (float(d[i, ev].max()) - float(d[i, ev].min()) >= margin):
            n_anchors_with_triplet += 1
    return {
        "n_atoms": int(n),
        "n_anchors_with_valid_triplet": int(n_anchors_with_triplet),
        "all_pairs": _sub(idx_all),
        "shared_internal": _sub(idx_s) if len(idx_s) >= 2 else {},
        "cars_priv_internal": _sub(idx_c) if len(idx_c) >= 2 else {},
        "mnist_priv_internal": _sub(idx_m) if len(idx_m) >= 2 else {},
        "cross_private_cars_x_mnist": _sub(idx_c, idx_m) if (len(idx_c) >= 1 and len(idx_m) >= 1) else {},
    }


def _merge_evidence(a: dict, b: dict) -> dict:
    """Only trust relations measured in both independent physical-image banks."""
    valid = a["valid_bidir"] & b["valid_bidir"]
    sa, sb = 1.0 - a["d_func"], 1.0 - b["d_func"]
    # Draw positives by reproducible signed functional overlap, not a made-up margin.
    pos = np.where(valid, np.sqrt(np.maximum(sa, 0) * np.maximum(sb, 0)), 0)
    return {"d_func": np.where(valid, 0.5 * (a["d_func"] + b["d_func"]), np.nan),
            "valid_bidir": valid, "positive_weight": pos,
            "co_count_bank_a": a["co_count"], "co_count_bank_b": b["co_count"],
            "elapsed_s": a["elapsed_s"] + b["elapsed_s"]}


def _sample_pairs(anchors, df, rng):
    """Exactly two draws per anchor; one uniform, one evidence-weighted positive.
    Both use continuous actual labels. Unknown pairs never become negatives.
    """
    pairs = []
    for i in anchors:
        ev = np.flatnonzero(df["valid_bidir"][i])
        if not len(ev):
            raise ValueError("invalid training anchor")
        p = df["positive_weight"][i, ev].astype(np.float64)
        p = p / p.sum() if p.sum() > 0 else None
        pairs.extend([(int(i), int(rng.choice(ev))), (int(i), int(rng.choice(ev, p=p)))])
    pairs = np.asarray(pairs, dtype=np.int64)
    uniq = np.unique(pairs)
    return uniq, np.searchsorted(uniq, pairs)


def _continuous_pair_loss(z1, z2, pairs, target, consistency):
    """1-D_func = signed normalized effect overlap; unknown is not zero.
    No fixed angular margin, repulsion, whitening, or variance target.
    """
    p = torch.as_tensor(pairs, dtype=torch.long, device=z1.device)
    y = torch.as_tensor(target, dtype=z1.dtype, device=z1.device)
    if not bool(torch.isfinite(y).all()) or bool((y.abs() > 1.0001).any()):
        raise ValueError("invalid measured functional similarity")
    # Supervising both actual image sets, including when their coordinates differ.
    s1 = (z1[p[:, 0]] * z1[p[:, 1]]).sum(-1)
    s2 = (z2[p[:, 0]] * z2[p[:, 1]]).sum(-1)
    rel = 0.5 * ((s1 - y).square().mean() + (s2 - y).square().mean())
    same = (z1 * z2).sum(-1)
    total = rel + consistency * (1.0 - same).mean()
    return total, {"rel_loss": float(rel.detach()), "same_cos": float(same.detach().mean())}


def _full_relation_calibration(sim, df):
    """All evidenced pairs, with equal anchor weights. No random 64-item subset."""
    v = df["valid_bidir"]
    y = np.where(v, 1.0-df["d_func"], 0.0)
    e = np.where(v, (sim-y)**2, 0.0)
    cnt = v.sum(axis=1)
    ok = cnt > 0
    if not ok.any():
        raise ValueError("no evidenced evaluation pairs")
    uniform = e.sum(axis=1)[ok] / cnt[ok]
    p = df.get("positive_weight", np.maximum(y, 0))
    p = np.where(v, p, 0)
    w = p.sum(axis=1)[ok]
    positive = np.divide((p*e).sum(axis=1)[ok], w,
                         out=uniform.copy(), where=w>0)
    return {"relation_loss": float((0.5*(uniform+positive)).mean()),
            "pair_mse": float(uniform.mean()),
            "positive_weighted_mse": float(positive.mean()),
            "n_evidenced_directed_pairs": int(v.sum())}


def _full_triplet_diagnostic(sim, d, v, margin):
    """Diagnostic ONLY. Exact all anchors, O(n^2) peak memory."""
    num = correct = 0
    for i in range(len(sim)):
        js = np.flatnonzero(v[i])
        if len(js) < 2:
            continue
        di = d[i, js]
        si = sim[i, js]
        ok = (di[None, :] - di[:, None]) >= margin
        num += int(ok.sum())
        correct += int(((si[:, None] > si[None, :]) & ok).sum())
    return (correct/num if num else None), num


def _spectrum(sim):
    ev = np.linalg.eigvalsh(sim.astype(np.float64))[::-1].clip(0)
    ev /= max(ev.sum(), 1e-30)
    return {"participation_rank": float(1/max(ev@ev, 1e-30)),
            "top6_energy": float(ev[:6].sum()), "top16_energy": float(ev[:16].sum())}


def _stable_pair_banks(data, gpu_parts, part_name, atoms, q_max, seed, log_every=0):
    part = data.parts[part_name]
    images = np.unique(part.image)
    perm = np.random.default_rng(seed).permutation(images)
    aa = np.flatnonzero(np.isin(part.image, perm[:len(perm)//2]))
    bb = np.flatnonzero(np.isin(part.image, perm[len(perm)//2:]))
    assert not np.intersect1d(part.image[aa], part.image[bb]).size
    x = compute_bidirectional_dfunc(data, gpu_parts, part_name, atoms,
         allowed_rows=aa, q_max=q_max, seed=seed+1, log_every=log_every)
    y = compute_bidirectional_dfunc(data, gpu_parts, part_name, atoms,
         allowed_rows=bb, q_max=q_max, seed=seed+2, log_every=log_every)
    df = _merge_evidence(x, y)
    v = df["valid_bidir"]
    if not v.any():
        raise RuntimeError("No repeatably evidenced pairs; stop before encoder training")
    df["retest_spearman"] = _spearman(x["d_func"][v], y["d_func"][v])
    df["retest_distance_mse"] = float(np.mean((x["d_func"][v]-y["d_func"][v])**2))
    df["retest_evidenced_directed_pairs"] = int(v.sum())
    return df


@torch.no_grad()
def _encode_atoms_from_part(encoder: DirectFunctionEncoder, data: NativeData, gpu_parts: dict, part_name: str, atoms: np.ndarray, ctx: int, seed: int, batch_size: int = 16):
    encoder.eval()
    p = data.parts[part_name]
    rng = np.random.default_rng(seed)
    rows_a, rows_b = [], []
    kept = []
    for a in atoms:
        if active_image_count(p, int(a)) < 2 * ctx:
            continue
        sel = choose_rows(p, int(a), 2 * ctx, rng)
        kept.append(int(a))
        rows_a.append(sel[:ctx])
        rows_b.append(sel[ctx:])
    kept = np.asarray(kept, dtype=np.int64)
    if not len(kept):
        return kept, None, None, None
    za_l, zb_l = [], []
    for s in range(0, len(kept), batch_size):
        sl = slice(s, s + batch_size)
        oa = _observe_gpu(data, gpu_parts, part_name, kept[sl], np.stack(rows_a[sl]))
        ob = _observe_gpu(data, gpu_parts, part_name, kept[sl], np.stack(rows_b[sl]))
        za_l.append(encoder(oa))
        zb_l.append(encoder(ob))
    za = torch.cat(za_l, dim=0)
    zb = torch.cat(zb_l, dim=0)
    z = F.normalize(0.5 * (za + zb), p=2, dim=-1, eps=1e-8)
    return kept, z, za, zb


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


def _eval_relation_metrics(z: torch.Tensor, za: torch.Tensor, zb: torch.Tensor, df: dict, kinds: np.ndarray, margin: float, seed: int) -> dict:
    sim = (z @ z.T).cpu().numpy()
    d = df["d_func"]
    v = df["valid_bidir"]
    n = len(z)
    calibration = _full_relation_calibration(sim, df)
    trip_acc, n_tr = _full_triplet_diagnostic(sim, d, v, margin)

    def _subset(ia, ib=None):
        if ib is None:
            ti, tj = np.triu_indices(len(ia), k=1)
            gi, gj = ia[ti], ia[tj]
        else:
            gi, gj = np.meshgrid(ia, ib, indexing="ij")
            gi, gj = gi.reshape(-1), gj.reshape(-1)
        vm = v[gi, gj]
        if vm.sum() < 3:
            return {"n_evidenced": int(vm.sum())}
        sv = sim[gi[vm], gj[vm]]
        dv = d[gi[vm], gj[vm]]
        # Outlier-proof pairwise win_prob: does argmax-z evidenced neighbor have smaller D_func than random evidenced neighbor?
        wins, nn_ds, rand_ds = [], [], []
        if ib is None:
            for a in ia:
                ev = [j for j in ia if j != a and v[a, j]]
                if len(ev) < 2:
                    continue
                ev_a = np.asarray(ev, dtype=np.int64)
                j_nn = int(ev_a[np.argmax(sim[a, ev_a])])
                d_nn = d[a, j_nn]
                d_rest = d[a, ev_a]
                wins.append(float((d_nn < d_rest).mean() + 0.5 * (d_nn == d_rest).mean()))
                nn_ds.append(float(d_nn))
                rand_ds.append(float(d_rest.mean()))
        else:
            for a in ia:
                ev = [j for j in ib if v[a, j]]
                if len(ev) < 2:
                    continue
                ev_a = np.asarray(ev, dtype=np.int64)
                j_nn = int(ev_a[np.argmax(sim[a, ev_a])])
                d_nn = d[a, j_nn]
                d_rest = d[a, ev_a]
                wins.append(float((d_nn < d_rest).mean() + 0.5 * (d_nn == d_rest).mean()))
                nn_ds.append(float(d_nn))
                rand_ds.append(float(d_rest.mean()))
        return {
            "n_evidenced": int(vm.sum()),
            "spearman_neg_dfunc": round(_spearman(sv, -dv), 4),
            "win_prob_vs_random": round(float(np.mean(wins)), 4) if wins else 0.5,
            "nn1_mean_dfunc": round(float(np.mean(nn_ds)), 4) if nn_ds else None,
            "pool_mean_dfunc": round(float(np.mean(rand_ds)), 4) if rand_ds else None,
        }

    idx_all = np.arange(n)
    idx_c = np.flatnonzero(kinds == 1)
    idx_m = np.flatnonzero(kinds == 2)
    return {
        "n_atoms": int(n),
        **calibration,
        "spectrum": _spectrum(sim),
        "triplet_acc": round(trip_acc, 4) if trip_acc is not None else None,
        "n_triplets_eval": int(n_tr),
        "context_cos": round(float((za * zb).sum(dim=-1).mean().item()), 5),
        "coord_cos": _coord_stats(z),
        "all_pairs": _subset(idx_all),
        "cars_priv_internal": _subset(idx_c) if len(idx_c) >= 4 else {},
        "mnist_priv_internal": _subset(idx_m) if len(idx_m) >= 4 else {},
        "cross_private_cars_x_mnist": _subset(idx_c, idx_m) if (len(idx_c) >= 2 and len(idx_m) >= 2) else {},
    }


# ---------------------------------------------------------------------------
# 3. Fixed Micro-Distillation (Teacher Membership Masks + Fixed Denominators)
# ---------------------------------------------------------------------------
def _distill_masked_teachers_to_students(
    h_tr: torch.Tensor,         # [S_tr, T, D]
    full_tr: torch.Tensor,      # [S_tr, T, D]
    env_tr: torch.Tensor,       # [S_tr] long in {0,1}
    h_ev: torch.Tensor,         # [S_ev, T, D]
    full_ev: torch.Tensor,      # [S_ev, T, D]
    env_ev: torch.Tensor,       # [S_ev] long in {0,1}
    r_t: torch.Tensor,          # [N_t, D]
    b_t: torch.Tensor,          # [N_t]
    w_t: torch.Tensor,          # [N_t, D]
    mask_t: torch.Tensor,       # [2, N_t] bool (teacher membership mask!)
    pairs: list[tuple[int, int]],
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
    *,
    steps: int = 400,
    lr: float = 1e-3,
    init_noise: float = 0.0,
    seed: int = 0,
    optimize: bool = True,
) -> dict:
    """Distill singletons/pairs of MASKED teacher RW atoms into UNMASKED shared student RW atoms.

    Evaluates TWO pairing-invariant fixed-denominator errors on disjoint eval states:
      1. pool_joint_rel_err: all students jointly replacing all teachers vs fixed pool target energy
      2. sum_pair_err_over_fixed_single_energy: sum of per-pair post-LN errors vs fixed single-teacher energy sum
    """
    torch.manual_seed(seed)
    m_p = len(pairs)
    covered = [i for a,b in pairs for i in ((a,) if a == b else (a,b))]
    if sorted(covered) != list(range(len(r_t))):
        raise ValueError("groups must partition the teacher atoms exactly once")
    dev = h_tr.device
    ia = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=dev)
    ib = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=dev)

    with torch.no_grad():
        # Per-teacher masked effects on train & eval states
        def _masked_eff(h, env, r, b, w, msk):
            g = quick_gelu(torch.einsum("std,nd->nst", h, r) + b[:, None, None])  # [N, S, T]
            e = g[..., None] * w[:, None, None, :]                                # [N, S, T, D]
            em = msk[env].T.float()                                                # [N, S]
            return e * em[:, :, None, None]

        et_tr = _masked_eff(h_tr, env_tr, r_t, b_t, w_t, mask_t)  # [N_t, S_tr, T, D]
        et_ev = _masked_eff(h_ev, env_ev, r_t, b_t, w_t, mask_t)  # [N_t, S_ev, T, D]

        # Fixed pairing-invariant denominators on eval states
        ln_full_ev = F.layer_norm(full_ev, (full_ev.shape[-1],), ln_weight, ln_bias, ln_eps)
        pool_t_ev = et_ev.sum(dim=0)
        bg_pool_ev = full_ev - pool_t_ev
        d_pool_true_ev = ln_full_ev - F.layer_norm(bg_pool_ev, (full_ev.shape[-1],), ln_weight, ln_bias, ln_eps)
        fixed_pool_energy = float(d_pool_true_ev.square().sum().item())

        single_d_ev = ln_full_ev[None] - F.layer_norm(full_ev[None] - et_ev, (full_ev.shape[-1],), ln_weight, ln_bias, ln_eps)
        fixed_single_energy = float(single_d_ev.square().sum().item())

        # Per-pair masked targets on train & eval
        second = (ia != ib).float()[:,None,None,None]
        pair_t_tr = et_tr[ia] + second * et_tr[ib]
        pair_t_ev = et_ev[ia] + second * et_ev[ib]
        bg_pair_tr = full_tr[None] - pair_t_tr
        bg_pair_ev = full_ev[None] - pair_t_ev
        d_pair_tr = F.layer_norm(full_tr, (full_tr.shape[-1],), ln_weight, ln_bias, ln_eps)[None] - F.layer_norm(bg_pair_tr, (full_tr.shape[-1],), ln_weight, ln_bias, ln_eps)
        d_pair_ev = ln_full_ev[None] - F.layer_norm(bg_pair_ev, (full_ev.shape[-1],), ln_weight, ln_bias, ln_eps)

        # Fixed read initialization; solve actual masked pre-LN targets for write.
        # No assumption that two teachers should always average or always sum.
        r_init = 0.5 * (r_t[ia] + r_t[ib])
        b_init = 0.5 * (b_t[ia] + b_t[ib])
        g_init = quick_gelu(torch.einsum("std,md->mst", h_tr, r_init) + b_init[:,None,None])
        w_init = torch.einsum("mst,mstd->md",g_init,pair_t_tr) / g_init.square().sum((1,2))[:,None].clamp_min(1e-12)
        is_single = ia == ib
        # Keep initial single-slot RW exact; no artificial ratio shrinkage.
        w_init[is_single] = w_t[ia[is_single]]
        # Pair losses use fixed single-teacher energy PER environment, not per pairing.
        ln_full_tr = F.layer_norm(full_tr,(full_tr.shape[-1],),ln_weight,ln_bias,ln_eps)
        single_d_tr = ln_full_tr[None] - F.layer_norm(full_tr[None]-et_tr,(full_tr.shape[-1],),ln_weight,ln_bias,ln_eps)
        env_ids = torch.unique(env_tr).tolist()
        den_tr = {int(e): single_d_tr[:,env_tr==e].square().sum() for e in env_ids}
        positive_den = [v for v in den_tr.values() if bool(v>1e-12)]
        if not positive_den:
            raise ValueError("zero teacher intervention energy")
        # Exact-zero teacher environments still supervise unwanted output.
        fallback = torch.stack(positive_den).mean()
        den_tr = {e: torch.where(v>1e-12,v,fallback) for e,v in den_tr.items()}
        del ln_full_tr, single_d_tr, et_tr, et_ev, pair_t_tr, pair_t_ev, g_init
        if init_noise > 0:
            r_init = r_init + torch.randn_like(r_init) * init_noise
            b_init = b_init + torch.randn_like(b_init) * init_noise
            w_init = w_init + torch.randn_like(w_init) * init_noise

    r_s = nn.Parameter(r_init.clone())
    b_s = nn.Parameter(b_init.clone())
    w_s = nn.Parameter(w_init.clone())

    loss_start, loss_last = None, None
    if optimize:
        opt = torch.optim.Adam([r_s, b_s, w_s], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        for step_i in range(steps):
            opt.zero_grad(set_to_none=True)
            g = quick_gelu(torch.einsum("std,md->mst", h_tr, r_s) + b_s[:, None, None])
            es = g[..., None] * w_s[:, None, None, :]
            d_hat = ln_effect(bg_pair_tr, es, ln_weight, ln_bias, ln_eps)
            err = (d_hat - d_pair_tr).square()
            loss = torch.stack([err[:,env_tr==e].sum()/den_tr[e] for e in env_ids]).mean()
            if step_i == 0:
                loss_start = float(loss.detach())
            if step_i == steps-1:
                loss_last = float(loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r_s, b_s, w_s], 5.0)
            opt.step()
            sched.step()

    with torch.no_grad():
        g_ev = quick_gelu(torch.einsum("std,md->mst", h_ev, r_s) + b_s[:, None, None])
        es_ev = g_ev[..., None] * w_s[:, None, None, :]  # [M, S_ev, T, D]
        # 1. Pairwise post-LN error
        d_hat_pair_ev = ln_effect(bg_pair_ev, es_ev, ln_weight, ln_bias, ln_eps)
        pair_err_sq = (d_hat_pair_ev - d_pair_ev).square().sum(dim=(1, 2, 3))
        pair_tgt_sq = d_pair_ev.square().sum(dim=(1, 2, 3))
        pair_rel = pair_err_sq / pair_tgt_sq.clamp_min(1e-12)
        pair_cos = F.cosine_similarity(d_hat_pair_ev.flatten(1), d_pair_ev.flatten(1), dim=-1, eps=1e-8)

        # 2. Simultaneous pool replacement error (all students unmasked replacing all teachers!)
        pool_s_ev = es_ev.sum(dim=0)
        d_pool_hat_ev = ln_effect(bg_pool_ev, pool_s_ev, ln_weight, ln_bias, ln_eps)
        pool_joint_rel = float(((d_pool_hat_ev - d_pool_true_ev).square().sum() / max(fixed_pool_energy, 1e-12)).item())
        pool_joint_cos = float(F.cosine_similarity(d_pool_hat_ev.flatten(0)[None], d_pool_true_ev.flatten(0)[None], dim=-1, eps=1e-8).item())
        by_env = {}
        for e in torch.unique(env_ev).tolist():
            m = env_ev == e
            numer = float((d_pool_hat_ev[m]-d_pool_true_ev[m]).square().sum().item())
            denom = float(d_pool_true_ev[m].square().sum().item())
            by_env[str(e)] = {"joint_rel_err": numer/denom if denom>1e-12 else None,
                              "joint_absolute_squared_error": numer, "teacher_energy": denom}
        macro = [x["joint_rel_err"] for x in by_env.values() if x["joint_rel_err"] is not None]

    return {
        "n_students": m_p,
        "n_pairs": sum(a!=b for a,b in pairs),
        "n_singletons": sum(a==b for a,b in pairs),
        "fit_loss_first_step": loss_start,
        "fit_loss_last_pre_step": loss_last,
        "pool_joint_macro_env_rel_err": float(np.mean(macro)) if macro else None,
        "by_environment": by_env,
        "pool_joint_rel_err": round(pool_joint_rel, 6),
        "pool_joint_cos": round(pool_joint_cos, 6),
        "sum_pair_err_over_fixed_single_energy": round(float(pair_err_sq.sum().item() / max(fixed_single_energy, 1e-12)), 6),
        "mean_pair_rel_err": round(float(pair_rel.mean().item()), 6),
        "median_pair_rel_err": round(float(pair_rel.median().item()), 6),
        "mean_pair_cos": round(float(pair_cos.mean().item()), 6),
        "fixed_pool_teacher_energy": round(fixed_pool_energy, 6),
        "fixed_single_teacher_energy_sum": round(fixed_single_energy, 6),
    }


def _run_distillation_positive_controls(device: torch.device) -> dict:
    """Algebraic positive controls plus optimizer-recovery check."""
    torch.manual_seed(7)
    s_n, t_n, d = 16, 16, 64
    h_tr = torch.randn(s_n, t_n, d, device=device)
    full_tr = torch.randn(s_n, t_n, d, device=device)
    env_tr = torch.tensor([0] * (s_n // 2) + [1] * (s_n // 2), dtype=torch.long, device=device)
    h_ev = torch.randn(s_n, t_n, d, device=device)
    full_ev = torch.randn(s_n, t_n, d, device=device)
    env_ev = env_tr.clone()
    lw = torch.ones(d, device=device)
    lb = torch.zeros(d, device=device)

    r0 = F.normalize(torch.randn(d, device=device), dim=0) * 0.5
    b0 = torch.tensor(-0.3, device=device)
    w0 = F.normalize(torch.randn(d, device=device), dim=0) * 0.3
    w_orth = F.normalize(torch.randn(d, device=device), dim=0) * 0.3
    w_orth2 = F.normalize(torch.randn(d, device=device), dim=0)
    w_orth2 = F.normalize(w_orth2 - (w_orth2 @ w_orth) / (w_orth @ w_orth) * w_orth, dim=0) * 0.3

    # PC1: Intra-expert exact duplicate (2 -> 1) with matched initialization/optimization
    res1 = _distill_masked_teachers_to_students(
        h_tr, full_tr, torch.zeros_like(env_tr), h_ev, full_ev, torch.zeros_like(env_ev),
        torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w0, w0]),
        torch.ones((2, 2), dtype=torch.bool, device=device), [(0, 1)], lw, lb, 1e-5,
        steps=400, lr=1e-3, init_noise=0.0, seed=1, optimize=True,
    )
    # PC2: Cross-expert homologous pair (masked teacher [1,0]/[0,1] -> unmasked student [1,1])
    res2 = _distill_masked_teachers_to_students(
        h_tr, full_tr, env_tr, h_ev, full_ev, env_ev,
        torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w0, w0]),
        torch.tensor([[True, False], [False, True]], device=device), [(0, 1)], lw, lb, 1e-5,
        steps=400, lr=1e-3, init_noise=0.0, seed=2, optimize=True,
    )
    # PC3: Same-read orthogonal-write exact merge (2 -> 1) with matched initialization/optimization
    res3 = _distill_masked_teachers_to_students(
        h_tr, full_tr, torch.zeros_like(env_tr), h_ev, full_ev, torch.zeros_like(env_ev),
        torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w_orth, w_orth2]),
        torch.ones((2, 2), dtype=torch.bool, device=device), [(0, 1)], lw, lb, 1e-5,
        steps=400, lr=1e-3, init_noise=0.0, seed=3, optimize=True,
    )
    # Separate optimizer-recovery control: deliberately perturb an exact initialization.
    # Same LR and steps as the real pilot, NOT evidence that arbitrary real groups fit.
    res4 = _distill_masked_teachers_to_students(
        h_tr,full_tr,env_tr,h_ev,full_ev,env_ev,torch.stack([r0,r0]),
        torch.stack([b0,b0]),torch.stack([w0,w0]),
        torch.tensor([[True,False],[False,True]],device=device),[(0,1)],lw,lb,1e-5,
        steps=400,lr=1e-3,init_noise=0.02,seed=4,optimize=True)
    controls={"pc1_intra_dup":res1,"pc2_cross_homologous_masked":res2,
              "pc3_same_read_orth_write":res3,"pc4_noisy_optimizer_recovery":res4}
    for name,r in controls.items():
        assert r["pool_joint_rel_err"] < 0.01 and r["pool_joint_cos"] > 0.995, f"{name} failed: {r}"
    return controls



def _capacity_match(cost: np.ndarray, valid: np.ndarray, n_students: int):
    """Exact cardinality-constrained matching, with singleton/merge choice.
    An invalid edge is excluded from the optimization, never a finite penalty.
    For N teachers, N-K disjoint two-to-one merges reduce capacity to K.
    """
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import coo_matrix, vstack
    n = len(cost)
    need = n-n_students
    if not (0 <= need <= n//2):
        raise ValueError("for singleton/pair micro pilot require ceil(N/2) <= K <= N")
    if need == 0:
        return [(i,i) for i in range(n)]
    a,b = np.where(np.triu(valid & np.isfinite(cost),1))
    if not len(a):
        raise RuntimeError("no feasible evidenced edges")
    m = len(a)
    incidence = coo_matrix((np.ones(2*m),(np.r_[a,b],np.tile(np.arange(m),2))),shape=(n,m))
    all_rows = vstack([incidence, np.ones((1,m))],format="csr")
    res = milp(cost[a,b].astype(np.float64),integrality=np.ones(m),
               bounds=Bounds(np.zeros(m),np.ones(m)),
               constraints=LinearConstraint(all_rows,np.r_[np.zeros(n),need],np.r_[np.ones(n),need]),
               options={"time_limit":30.0})
    if not res.success or res.x is None:
        raise RuntimeError(f"budget infeasible or exact matching not solved: {res.message}")
    groups = [(int(i),int(j)) for i,j in zip(a[res.x>0.5],b[res.x>0.5])]
    used = {x for g in groups for x in g}
    assert len(groups)==need and len(used)==2*need
    groups += [(i,i) for i in range(n) if i not in used]
    assert len(groups)==n_students
    return groups


@torch.no_grad()
def _native_rank1_cost(h, env, r, b, w, membership):
    """Exact raw residual rank-1 lower bound, NOT an encoder input or final loss.
    Weights balance teacher environments by fixed total single-atom energy.
    One rank-1 student cannot attain less raw-residual squared error than sigma_2^2.
    This does not imply gate realizability or a lower bound after LayerNorm.
    """
    gate = quick_gelu(torch.einsum("std,nd->nst",h,r)+b[:,None,None]).double()
    gate = gate * membership[env].T[:,:,None]
    wd = w.double()
    gw = wd @ wd.T
    for e in torch.unique(env).tolist():
        m = env==e
        energy = (gate[:,m].square().sum((1,2))*gw.diag()).sum()
        if bool(energy>1e-24):
            gate[:,m] /= energy.sqrt()
    aa = gate.flatten(1) @ gate.flatten(1).T
    ae, we = aa.diag(),gw.diag()
    tr = ae[:,None]*we[:,None] + ae[None,:]*we[None,:] + 2*aa*gw
    det = (ae[:,None]*ae[None,:]-aa.square()).clamp_min(0) * (we[:,None]*we[None,:]-gw.square()).clamp_min(0)
    disc = (tr.square()-4*det).clamp_min(0).sqrt()
    floor = 2*det/(tr+disc).clamp_min(1e-30)
    return floor.cpu().numpy()


def run_micro_distillation_suite(data, gpu_parts, atoms_unseen, sim_tr, sim_0,
                                 assignment_df, seed):
    """Two predeclared non-overlapping 48 -> 32 pools. Matching from test_ctx only.
    Actual native fits on train_ctx, evaluated on separate test_qry images.
    16 merges: cross or within are optional, remaining 16 teachers stay singleton.
    This is a local B10 compression diagnostic, not end-to-end fusion.
    """
    rng = np.random.default_rng(seed)
    kinds = data.kind[atoms_unseen]
    ic = rng.permutation(np.flatnonzero(kinds==1))
    im = rng.permutation(np.flatnonzero(kinds==2))
    if min(len(ic),len(im))<48:
        raise ValueError("Need >=48 held-out private atoms per expert for two nonoverlapping pools")
    # Provenance is generated by data.py in global physical-ID order.
    records = [r for rs in data.provenance["physical_image_records"].values() for r in rs]
    task_names = data.provenance["tasks"]
    image_env = np.asarray([task_names.index(r[0]) for r in records])
    def in_domain_rows(part, per_env=32):
        out = []
        for e in (0,1):
            ev = np.flatnonzero((part.env==e)&(image_env[part.image]==e))
            if len(ev)<per_env:
                raise ValueError("insufficient independent in-domain pictures")
            out.extend(rng.choice(ev,per_env,replace=False).tolist())
        return np.sort(np.asarray(out,dtype=np.int64))
    p_tr,p_ev=data.parts["train_ctx"],data.parts["test_qry"]
    gh_tr,gf_tr=gpu_parts["train_ctx"]; gh_ev,gf_ev=gpu_parts["test_qry"]
    tr_r,ev_r=in_domain_rows(p_tr),in_domain_rows(p_ev)
    assert not np.intersect1d(p_tr.image[tr_r],p_ev.image[ev_r]).size
    def tensors(p,gh,gf,rows):
        ix=torch.as_tensor(rows,device=data.device)
        return gh.index_select(0,ix),gf.index_select(0,ix),torch.as_tensor(p.env[rows],device=data.device)
    h_tr,f_tr,e_tr=tensors(p_tr,gh_tr,gf_tr,tr_r)
    h_ev,f_ev,e_ev=tensors(p_ev,gh_ev,gf_ev,ev_r)
    results={}
    for pool in range(2):
        sub=np.r_[ic[pool*24:(pool+1)*24],im[pool*24:(pool+1)*24]]
        g_sub=atoms_unseen[sub]; a=np.ix_(sub,sub)
        ix=torch.as_tensor(g_sub,device=data.device)
        r,b,w=data.r[ix],data.b[ix],data.w[ix]
        mask=torch.as_tensor(data.membership[:,g_sub],dtype=torch.bool,device=data.device)
        v=assignment_df["valid_bidir"][a].copy()
        # All arms use exactly the same admissible graph. Unknown pair != bad pair.
        # Native rank-1 floor is a separate physical comparator, not a geometry label.
        rc=_native_rank1_cost(h_tr,e_tr,r,b,w,mask)
        costs={"trained_z":1-sim_tr[a],"untrained_z0":1-sim_0[a],
               "random":rng.random((48,48)),
               "reference_dfunc_ctx":assignment_df["d_func"][a],
               "reference_native_rank1_floor":rc}
        arms={}
        for name,cost in costs.items():
            groups=_capacity_match(cost,v,32)
            # Same true native optimization budget and initialization rule in every arm.
            report=_distill_masked_teachers_to_students(h_tr,f_tr,e_tr,h_ev,f_ev,e_ev,r,b,w,
                mask,groups,data.ln_weight,data.ln_bias,data.ln_eps,steps=400,lr=1e-3,seed=seed+pool)
            report["groups_global_ids"]=[[int(data.atom_ids[g_sub[i]])] if i==j else
                [int(data.atom_ids[g_sub[i]]),int(data.atom_ids[g_sub[j]])] for i,j in groups]
            report["n_cross_private_merges"]=int(sum(bool(i!=j and kinds[sub[i]]!=kinds[sub[j]]) for i,j in groups))
            report["rank1_floor_sum_pre_ln"]=float(sum(rc[i,j] for i,j in groups if i!=j))
            arms[name]=report
            print(f"[F4 micro pool {pool}] {name}: macro={report['pool_joint_macro_env_rel_err']} cross={report['n_cross_private_merges']}",flush=True)
        for field in ("fixed_pool_teacher_energy","fixed_single_teacher_energy_sum"):
            vals=[a[field] for a in arms.values()]
            assert max(vals)-min(vals)<1e-4, (field,vals)
        for e in ("0","1"):
            vals=[a["by_environment"][e]["teacher_energy"] for a in arms.values()]
            assert max(vals)-min(vals)<1e-4, (e,vals)
        results[f"mixed_pool_{pool}"]={"n_teachers":48,"n_students":32,
            "n_evidenced_edges":int(np.triu(v,1).sum()),"assignment_partition":"test_ctx",
            "fit_partition":"train_ctx","evaluation_partition":"test_qry","results":arms,
            "train_image_ids":p_tr.image[tr_r].tolist(),"eval_image_ids":p_ev.image[ev_r].tolist()}
    return results


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, t, k_n, s_n = 768, 197, 16, 4

    # 1. Encoder-only: permanent Delta == 0 => z == 0 even with random non-zero weights!
    enc = DirectFunctionEncoder(d_model=d, tokens=t).to(dev).eval()
    bn_cnt = sum(1 for m in enc.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)))
    assert bn_cnt == 0
    h1 = torch.randn(2, 4, t, d, device=dev)
    b1 = torch.randn(2, 4, t, d, device=dev)
    h2 = torch.randn(2, 4, t, d, device=dev) * 10.0 + 5.0
    b2 = torch.randn(2, 4, t, d, device=dev) * 10.0 - 3.0
    z_zero1 = enc(Observation(h1, b1, torch.zeros_like(h1)))
    z_zero2 = enc(Observation(h2, b2, torch.zeros_like(h2)))
    zero_max = float(max(z_zero1.abs().max().item(), z_zero2.abs().max().item()))
    assert zero_max == 0.0, f"background leak on zero delta: {zero_max}"

    # Batch invariance & finite gradients
    dl = torch.randn(4, 4, t, d, device=dev) * 0.03
    h_b = torch.randn(4, 4, t, d, device=dev)
    b_b = torch.randn(4, 4, t, d, device=dev)
    zp = enc(Observation(h_b[:2], b_b[:2], dl[:2]))
    z1 = enc(Observation(h_b[:1], b_b[:1], dl[:1]))
    bi_err = float((zp[:1] - z1).abs().max().item())
    assert bi_err < 1e-5
    enc.train()
    z_a = enc(Observation(h_b, b_b, dl))
    z_c = enc(Observation(h_b, b_b, dl + torch.randn_like(dl) * 0.005))
    d_fake = np.array([
        [0.0, 0.2, 0.9, 1.2],
        [0.2, 0.0, 0.8, 1.1],
        [0.9, 0.8, 0.0, 0.3],
        [1.2, 1.1, 0.3, 0.0],
    ], dtype=np.float32)
    v_fake = ~np.eye(4, dtype=bool)
    ix, pp = _sample_pairs(np.arange(4), {"valid_bidir": v_fake,
        "positive_weight": np.where(v_fake, np.maximum(1.0-d_fake,0), 0)}, np.random.default_rng(0))
    assert np.array_equal(ix, np.arange(4))
    loss, info = _continuous_pair_loss(z_a, z_c, pp, 1.0-d_fake[pp[:,0],pp[:,1]], 0.05)
    assert loss is not None and bool(torch.isfinite(loss))
    loss.backward()
    gn = math.sqrt(sum(float(p.grad.square().sum().item()) for p in enc.parameters() if p.grad is not None))
    assert gn > 0

    # 2. Exact rank-1 LayerNorm identity vs brute-force F.layer_norm (FP32 & FP64!)
    rank1_errs = {}
    for dt_name, dt, tol in (("fp32", torch.float32, 1e-5), ("fp64", torch.float64, 1e-12)):
        g = torch.Generator(device=dev).manual_seed(123)
        hs = torch.randn(s_n, t, d, device=dev, dtype=dt, generator=g)
        fs = torch.randn(s_n, t, d, device=dev, dtype=dt, generator=g)
        lw = (torch.randn(d, device=dev, dtype=dt, generator=g) * 0.2 + 1.0)
        lb = torch.randn(d, device=dev, dtype=dt, generator=g) * 0.1
        rs = torch.randn(k_n, d, device=dev, dtype=dt, generator=g) * 0.05
        bs = torch.randn(k_n, device=dev, dtype=dt, generator=g) * 0.2
        ws = torch.randn(k_n, d, device=dev, dtype=dt, generator=g) * 0.05
        wc = ws - ws.mean(dim=-1, keepdim=True)
        vs = lw[None, :] * wc
        g22 = vs.square().sum(dim=-1)
        e_fast, c_fast, cnt_fast = _rank1_ln_pairwise_on_anchor_states(
            hs, fs, rs[0], bs[0], ws[0], rs, bs, vs, wc, g22, lw, lb, 1e-5, active_sq=0.01, k_chunk=7
        )
        # Brute force
        eff_a = native_effect(hs, rs[0:1].expand(s_n, -1), bs[0:1].expand(s_n), ws[0:1].expand(s_n, -1))
        bg_a = fs - eff_a
        ln_bg = F.layer_norm(bg_a, (d,), lw, lb, 1e-5)
        da = F.layer_norm(fs, (d,), lw, lb, 1e-5) - ln_bg
        da_sq = da.flatten(1).square().sum(dim=1)
        e_ref = torch.zeros(k_n, device=dev, dtype=dt)
        c_ref = torch.zeros(k_n, device=dev, dtype=dt)
        cnt_ref = torch.zeros(k_n, device=dev, dtype=torch.int64)
        for j in range(k_n):
            eb = native_effect(hs, rs[j:j+1].expand(s_n, -1), bs[j:j+1].expand(s_n), ws[j:j+1].expand(s_n, -1))
            db = F.layer_norm(bg_a + eb, (d,), lw, lb, 1e-5) - ln_bg
            db_sq = db.flatten(1).square().sum(dim=1)
            ok = (da_sq >= 0.01) & (db_sq >= 0.01)
            er = (db - da).flatten(1).square().sum(dim=1) / (da_sq + db_sq).clamp_min(1e-24)
            cs = 1.0 - F.cosine_similarity(db.flatten(1), da.flatten(1), dim=-1, eps=1e-12)
            e_ref[j] = er[ok].sum()
            c_ref[j] = cs[ok].sum()
            cnt_ref[j] = ok.sum()
        assert torch.equal(cnt_fast, cnt_ref), f"{dt_name} count mismatch"
        max_e = float((e_fast - e_ref).abs().max().item())
        max_c = float((c_fast - c_ref).abs().max().item())
        assert max_e < tol, f"{dt_name} functional distance error too big: {max_e}"
        # The direction-only diagnostic is more sensitive to cancellation in FP32
        # (not the training target); enforce a separate measured numerical tolerance.
        cos_tol = 1e-4 if dt == torch.float32 else tol
        assert max_c < cos_tol, f"{dt_name} direction diagnostic error too big: {max_c}"
        rank1_errs[dt_name] = {"max_d_err": max_e, "max_cos_err": max_c}

    # 3. Mandatory distillation positive controls + bipartite match signature check
    pcs = _run_distillation_positive_controls(dev)
    c = np.zeros((4,4))
    legal = np.zeros((4,4),dtype=bool); legal[0,1]=legal[1,0]=True
    bm_res = _capacity_match(c,legal,3)
    assert bm_res == [(0,1),(2,2),(3,3)]
    try:
        _capacity_match(c,legal,2)
    except RuntimeError:
        pass
    else:
        raise AssertionError("invalid edges must not be silently forced")

    print(json.dumps({
        "status": "PASS",
        "device": str(dev),
        "encoder_params": int(sum(p.numel() for p in enc.parameters())),
        "zero_delta_max_z": zero_max,
        "batch_invariance_max_abs": bi_err,
        "train_step": {"loss": round(float(loss.detach()), 4), "grad_norm": round(gn, 4), **info},
        "rank1_ln_identity": rank1_errs,
        "capacity_match_check": bm_res,
        "distill_pos_controls": {k: {"pool_rel": v["pool_joint_rel_err"], "cos": v["pool_joint_cos"]} for k, v in pcs.items()},
    }, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------------------------------
def _pick_atoms(data: NativeData, min_ctx: int, min_qry: int, seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    tr, va, un = [], [], []
    cov = {}
    for k in (0, 1, 2):
        pool = np.flatnonzero(data.kind == k)
        good = np.asarray([
            a for a in pool
            if active_image_count(data.parts["train_ctx"], int(a)) >= min_ctx
            and active_image_count(data.parts["train_qry"], int(a)) >= min_qry
        ], dtype=np.int64)
        cov[str(k)] = {"candidate": int(len(pool)), "eligible_train": int(len(good))}
        if len(good) < 8:
            raise RuntimeError(f"kind {k}: only {len(good)} eligible atoms")
        order = rng.permutation(good)
        nv = max(2, int(round(0.125 * len(order))))
        nu = max(2, int(round(0.125 * len(order))))
        va.extend(order[:nv].tolist())
        un.extend(order[nv : nv + nu].tolist())
        tr.extend(order[nv + nu :].tolist())
    res = {k: rng.permutation(np.asarray(v, dtype=np.int64)) for k, v in (("train", tr), ("val", va), ("unseen", un))}
    assert not (set(res["train"]) & set(res["val"]))
    assert not (set(res["train"]) & set(res["unseen"]))
    assert not (set(res["val"]) & set(res["unseen"]))
    return res, cov


def _balanced_subset(data: NativeData, atoms: np.ndarray, per_kind: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for k in (0, 1, 2):
        g = np.asarray([a for a in atoms if data.kind[a] == k], dtype=np.int64)
        out.extend(rng.choice(g, min(len(g), per_kind), replace=False).tolist())
    return np.asarray(out, dtype=np.int64)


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
    args.f4_version = "F4-continuous-mixed-v1"
    _save_json(out / "config.json", vars(args))
    t0 = time.time()

    # Run mandatory distillation positive controls upfront
    pos_ctrl = _run_distillation_positive_controls(device)
    print("[pos_ctrl] all distillation positive controls passed (< 0.01)", flush=True)

    data = build_native_data(args, device)
    # Split train partition into strictly disjoint train_ctx (2/3) & train_qry (1/3) by physical image ID
    tr_ctx, tr_qry = _split_partition_by_physical_image(data.parts["train"], frac_a=2.0 / 3.0, seed=args.seed + 1)
    data.parts["train_ctx"] = tr_ctx
    data.parts["train_qry"] = tr_qry
    assert not (set(tr_ctx.image.tolist()) & set(tr_qry.image.tolist()))

    splits, cov = _pick_atoms(data, min_ctx=2 * args.context, min_qry=4, seed=args.seed + 2)
    print(f"[data] ready in {time.time() - t0:.1f}s | train={len(splits['train'])} val={len(splits['val'])} unseen={len(splits['unseen'])} | cov={cov}", flush=True)
    _save_json(out / "splits.json", {
        "provenance": data.provenance,
        "train_coverage": cov,
        "splits_global_ids": {k: data.atom_ids[v].tolist() for k, v in splits.items()},
        "threshold": data.threshold,
    })
    _save_json(out / "oracle.json", {"physical_forward_ablation": data.provenance["physical_forward_ablation_oracle"], "distill_pos_controls": pos_ctrl})

    gpu_parts = {
        k: (data.parts[k].h.to(device), data.parts[k].full.to(device))
        for k in ("train_ctx", "train_qry", "val_ctx", "val_qry")
    }
    mb = sum((h.numel() + f.numel()) * 4 for h, f in gpu_parts.values()) / (1024 ** 2)
    print(f"[gpu_cache] train_ctx/train_qry/val_ctx/val_qry = {mb:.1f} MiB on {device}", flush=True)

    # Two full, disjoint train-query banks are the evidence check and the labels.
    # Do not run an additional random, margin-based precheck on a 192-atom subset.
    df_tr = _stable_pair_banks(data, gpu_parts, "train_qry", splits["train"],
                               q_max=args.dfunc_q, seed=args.seed+10, log_every=256)
    precheck = {"full_train_retest_spearman": df_tr["retest_spearman"],
                "full_train_retest_distance_mse": df_tr["retest_distance_mse"],
                "retest_common_evidenced_directed_pairs": df_tr["retest_evidenced_directed_pairs"],
                "n_train_atoms": len(splits["train"])}
    _save_json(out / "teacher_relation_precheck.json", precheck)
    if df_tr["retest_spearman"] <= 0:
        raise RuntimeError("No positive cross-image ordering reproducibility; do not train encoder")
    tr_summary = _dfunc_summary(df_tr, data.kind[splits["train"]], margin=args.margin)
    print(f"[D_func train] done in {df_tr['elapsed_s']}s | evidenced={tr_summary['all_pairs']['evidenced_frac']:.3f} "
          f"cross_priv_ev={tr_summary['cross_private_cars_x_mnist'].get('evidenced_frac', 0.0):.3f} "
          f"anchors_with_triplet={tr_summary['n_anchors_with_valid_triplet']}/{len(splits['train'])}", flush=True)

    # Validation D_func on val_qry ONLY (strictly disjoint from val_ctx!)
    val_seen_atoms = _balanced_subset(data, splits["train"], per_kind=32, seed=args.seed + 15)
    df_val_seen = compute_bidirectional_dfunc(data, gpu_parts, "val_qry", val_seen_atoms, q_max=args.dfunc_q, min_co_count=2, seed=args.seed + 16)
    df_val_unseen = compute_bidirectional_dfunc(data, gpu_parts, "val_qry", splits["val"], q_max=args.dfunc_q, min_co_count=2, seed=args.seed + 17)

    # Build Encoder-only model (ZERO Decoder!)
    encoder = DirectFunctionEncoder(
        d_model=data.r.shape[-1],
        tokens=data.parts["train_ctx"].h.shape[1],
        key_dim=args.key_dim,
        n_queries=args.n_queries,
        set_width=args.set_width,
        sphere_dim=64,
        set_heads=8,
        delta_gain=args.delta_gain,
    ).to(device)
    enc_step0 = copy.deepcopy(encoder).eval()
    _save_pt(out / "untrained_step0_encoder.pt", {"state_dict": enc_step0.state_dict(), "seed": args.seed})
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"[model] ENCODER-ONLY DirectFunctionEncoder params={n_params/1e6:.2f}M (0 Decoder params!)", flush=True)

    # Eligible anchors inside splits["train"]
    valid_anchors = np.asarray([
        i for i in range(len(splits["train"]))
        if bool(df_tr["valid_bidir"][i].any())
    ], dtype=np.int64)
    if len(valid_anchors) < 16:
        raise RuntimeError(f"Only {len(valid_anchors)} valid anchors with repeatable evidence in train pool!")
    print(f"[train] {len(valid_anchors)}/{len(splits['train'])} train anchors have repeatably evidenced pairs", flush=True)

    opt = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * math.ceil(len(valid_anchors) / args.batch_anchors)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    rng = np.random.default_rng(args.seed + 20)
    visits = np.zeros(len(splits["train"]), dtype=np.int64)
    # A trained model must earn its place over its own untrained initializer.
    kv0, zv0, za0, zb0 = _encode_atoms_from_part(encoder, data, gpu_parts, "val_ctx",
        splits["val"], args.context, args.seed+31)
    p0 = np.asarray([int(np.flatnonzero(splits["val"] == x)[0]) for x in kv0])
    d0 = {k: df_val_unseen[k][np.ix_(p0,p0)] for k in ("d_func","valid_bidir")}
    best = _full_relation_calibration((zv0@zv0.T).cpu().numpy(), d0)["relation_loss"]
    best_ep = 0
    _save_pt(out/"best.pt", {"state_dict": encoder.state_dict(), "epoch": 0,
                             "val_score_rel_loss": best, "config": vars(args),
                             "dictionary_reference": data.provenance["dictionary_ckpt"]})
    _save_json(out/"step0_validation.json", {"relation_loss": best})
    stale = 0
    step = 0
    tr_atoms_g = splits["train"]
    tr_p = data.parts["train_ctx"]

    for epoch in range(1, args.epochs + 1):
        encoder.train()
        order = rng.permutation(valid_anchors)
        ep_vals = []
        for s in range(0, len(order), args.batch_anchors):
            anc_b = order[s : s + args.batch_anchors]
            uniq_loc, pairs_loc = _sample_pairs(anc_b, df_tr, rng)
            g_ids = tr_atoms_g[uniq_loc]
            rows_a, rows_b = [], []
            for a in g_ids:
                sel = choose_rows(tr_p, int(a), 2 * args.context, rng)
                rows_a.append(sel[: args.context])
                rows_b.append(sel[args.context :])
            oa = _observe_gpu(data, gpu_parts, "train_ctx", g_ids, np.stack(rows_a))
            ob = _observe_gpu(data, gpu_parts, "train_ctx", g_ids, np.stack(rows_b))

            opt.zero_grad(set_to_none=True)
            z1, z2 = encoder(oa), encoder(ob)
            g_pairs = uniq_loc[pairs_loc]
            target = 1.0 - df_tr["d_func"][g_pairs[:,0], g_pairs[:,1]]
            loss, det = _continuous_pair_loss(z1, z2, pairs_loc, target, args.consistency)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {s}")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            visits[anc_b] += 1
            step += 1
            ep_vals.append((float(loss.detach()), det["rel_loss"], det["same_cos"], float(gn)))

        avg = np.mean(np.asarray(ep_vals), axis=0)
        entry = {
            "epoch": epoch,
            "step": step,
            "train_loss": round(float(avg[0]), 5),
            "train_rel_loss": round(float(avg[1]), 5),
            "same_view_cos": round(float(avg[2]), 5),
            "grad_norm": round(float(avg[3]), 4),
            "lr": opt.param_groups[0]["lr"],
            "elapsed_s": round(time.time() - t0, 1),
        }
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            k_vs, z_vs, za_vs, zb_vs = _encode_atoms_from_part(encoder, data, gpu_parts, "val_ctx", val_seen_atoms, args.context, args.seed + 30)
            k_vu, z_vu, za_vu, zb_vu = _encode_atoms_from_part(encoder, data, gpu_parts, "val_ctx", splits["val"], args.context, args.seed + 31)
            # Align indices in case any val atom was skipped (rare)
            def _align(df_orig, orig_atoms, kept):
                idx = np.searchsorted(orig_atoms, kept) if np.all(np.diff(orig_atoms) > 0) else np.asarray([int(np.flatnonzero(orig_atoms == x)[0]) for x in kept])
                return {"d_func": df_orig["d_func"][np.ix_(idx, idx)], "valid_bidir": df_orig["valid_bidir"][np.ix_(idx, idx)]}

            vs_m = _eval_relation_metrics(z_vs, za_vs, zb_vs, _align(df_val_seen, val_seen_atoms, k_vs), data.kind[k_vs], args.margin, args.seed + 32)
            vu_m = _eval_relation_metrics(z_vu, za_vu, zb_vu, _align(df_val_unseen, splits["val"], k_vu), data.kind[k_vu], args.margin, args.seed + 33)
            score = vu_m["relation_loss"]
            entry["val_score_rel_loss"] = round(score, 5)
            entry["val_seen"] = vs_m
            entry["val_unseen"] = vu_m
            if score < best:
                best, best_ep = score, epoch
                stale = 0
                _save_pt(out / "best.pt", {
                    "state_dict": encoder.state_dict(),
                    "epoch": epoch,
                    "val_score_rel_loss": score,
                    "config": vars(args),
                    "dictionary_reference": data.provenance["dictionary_ckpt"],
                })
            else:
                stale += 1
            print(
                f"[F4] ep {epoch:3d}/{args.epochs} ({entry['elapsed_s']:5.1f}s) | tr={avg[0]:.4f} same={avg[2]:.3f} | "
                f"seen loss={vs_m['relation_loss']:.4f} sp={vs_m['all_pairs'].get('spearman_neg_dfunc', 0):+.3f} "
                f"xp={vs_m['cross_private_cars_x_mnist'].get('spearman_neg_dfunc', 0):+.3f} | "
                f"unseen loss={vu_m['relation_loss']:.4f} sp={vu_m['all_pairs'].get('spearman_neg_dfunc', 0):+.3f} "
                f"xp={vu_m['cross_private_cars_x_mnist'].get('spearman_neg_dfunc', 0):+.3f} z={vu_m['coord_cos']['median']:.3f} | best={best:.4f}",
                flush=True,
            )
        with (out / "history.jsonl").open("a") as fp:
            fp.write(json.dumps(entry, allow_nan=False, default=_json_default) + "\n")
        if stale >= 3:
            print("[F4] stop: 3 validation checks without improvement", flush=True)
            break

    # Reload best checkpoint BEFORE screening held-out test partitions!
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
    encoder.load_state_dict(ckpt["state_dict"])
    return _evaluate_and_finalize(
        args, out, device, data, gpu_parts, splits, cov, pos_ctrl, precheck, tr_summary,
        valid_anchors, visits, encoder, enc_step0, n_params, best_ep, best, t0,
    )


def _evaluate_and_finalize(
    args,
    out: Path,
    device: torch.device,
    data: NativeData,
    gpu_parts: dict,
    splits: dict,
    cov: dict,
    pos_ctrl: dict,
    precheck: dict,
    tr_summary: dict,
    valid_anchors: np.ndarray,
    visits: np.ndarray | None,
    encoder: DirectFunctionEncoder,
    enc_step0: DirectFunctionEncoder,
    n_params: int,
    best_ep: int,
    best: float,
    t0: float,
    train_elapsed_s: float | None = None,
) -> Path:
    encoder.eval()
    enc_step0.eval()
    print(f"[best] reloaded epoch {best_ep} (val_score_rel_loss={best:.4f}); now screening blind test sets...", flush=True)

    for s in ("test_ctx", "test_qry"):
        screen_active(data, s, args.screen_images, args.screen_atoms)
        gpu_parts[s] = (data.parts[s].h.to(device), data.parts[s].full.to(device))

    # Blind test evaluation: trained vs untrained Step-0 on BOTH seen and unseen pools
    test_seen_atoms = _balanced_subset(data, splits["train"], per_kind=32, seed=args.seed + 101)
    test_audits, per_atom_eval = {}, {}
    test_unseen_bundle = None
    for name, atoms_p in (("seen", test_seen_atoms), ("unseen", splits["unseen"])):
        df_te = compute_bidirectional_dfunc(data, gpu_parts, "test_qry", atoms_p, q_max=args.dfunc_q, min_co_count=2, seed=args.seed + 110)
        kt, zt, zat, zbt = _encode_atoms_from_part(encoder, data, gpu_parts, "test_ctx", atoms_p, args.context, args.seed + 111)
        k0, z0, za0, zb0 = _encode_atoms_from_part(enc_step0, data, gpu_parts, "test_ctx", atoms_p, args.context, args.seed + 111)
        assert np.array_equal(kt, k0)
        pos = np.asarray([int(np.flatnonzero(atoms_p == x)[0]) for x in kt])
        df_al = {"d_func": df_te["d_func"][np.ix_(pos, pos)], "valid_bidir": df_te["valid_bidir"][np.ix_(pos, pos)]}
        m_tr = _eval_relation_metrics(zt, zat, zbt, df_al, data.kind[kt], args.margin, args.seed + 112)
        m_0 = _eval_relation_metrics(z0, za0, zb0, df_al, data.kind[kt], args.margin, args.seed + 112)
        sim_tr = (zt @ zt.T).cpu().numpy()
        sim_0 = (z0 @ z0.T).cpu().numpy()
        np.savez_compressed(
            out / f"neighbor_matrices_test_{name}.npz",
            atom_ids=data.atom_ids[kt],
            kinds=data.kind[kt],
            z_trained_sim=sim_tr.astype(np.float32),
            z_step0_sim=sim_0.astype(np.float32),
            d_func=df_al["d_func"].astype(np.float32),
            valid_bidir=df_al["valid_bidir"],
            co_count=df_te["co_count"][np.ix_(pos,pos)],
            anchor_probe_count=df_te["anchor_probe_count"][pos],
            d_dir_err=df_te["d_dir_err"][np.ix_(pos,pos)],
        )
        _save_pt(out / f"test_coordinates_{name}.pt", {
            "z": zt.cpu(), "z_step0": z0.cpu(), "atom_ids": torch.from_numpy(data.atom_ids[kt]), "kind": torch.from_numpy(data.kind[kt])
        })
        test_audits[name] = {
            "requested": int(len(atoms_p)), "evaluated": int(len(kt)),
            "dfunc_summary": _dfunc_summary(df_al, data.kind[kt], margin=args.margin),
            "trained": m_tr, "untrained_step0": m_0,
        }
        per_atom_eval[f"test_{name}"] = [
            {"global_atom_id": int(data.atom_ids[kt[i]]), "kind": int(data.kind[kt[i]]), "context_cos": float((zat[i] * zbt[i]).sum().item())}
            for i in range(len(kt))
        ]
        if name == "unseen":
            test_unseen_bundle = (kt, sim_tr, sim_0, df_al)

    # Mixed native micro-distillation at fixed capacity
    kt_u, sim_tr_u, sim_0_u, df_u = test_unseen_bundle
    # Matching and representation use test_ctx; test_qry never chooses a grouping.
    df_assignment = compute_bidirectional_dfunc(data, gpu_parts, "test_ctx", kt_u,
        q_max=args.dfunc_q, min_co_count=2, seed=args.seed+202)
    distill = run_micro_distillation_suite(data, gpu_parts, kt_u, sim_tr_u, sim_0_u, df_assignment, args.seed + 201)

    # Export full dictionary sample coordinates from train_ctx
    all_tr_pool = np.arange(len(data.atom_ids), dtype=np.int64)
    ke, ze, _, _ = _encode_atoms_from_part(encoder, data, gpu_parts, "train_ctx", all_tr_pool, args.context, args.seed + 301)
    _, ze0, _, _ = _encode_atoms_from_part(enc_step0, data, gpu_parts, "train_ctx", all_tr_pool, args.context, args.seed + 301)
    _save_pt(out / "functional_coordinates.pt", {
        "z": ze.cpu(), "z_step0": ze0.cpu(), "atom_ids": torch.from_numpy(data.atom_ids[ke]), "kind": torch.from_numpy(data.kind[ke])
    })
    _save_json(out / "per_atom_evaluation.json", per_atom_eval)

    elapsed = round(time.time() - t0, 2)
    report = {
        "method": ("F4 audit only: existing checkpoint weights, corrected metrics and mixed matching"
                   if getattr(args,"audit_existing",False) else
                   "F4: same attention encoder, continuous signed functional similarity, repeatable evidence, mixed matching"),
        "config": vars(args),
        "encoder_params": int(n_params),
        "decoder_params": 0,
        "physical_forward_ablation": data.provenance["physical_forward_ablation_oracle"],
        "distill_positive_controls": pos_ctrl,
        "teacher_relation_precheck": precheck,
        "train_dfunc_summary": tr_summary,
        "train_coverage": cov,
        "train_visits_summary": (
            {"n_valid_anchors": int(len(valid_anchors)), "min": int(visits[valid_anchors].min()), "max": int(visits[valid_anchors].max())}
            if visits is not None
            else {"note": "audit_existing_no_training" if getattr(args,"audit_existing",False)
                  else "finalized_from_saved_checkpoint"}
        ),
        "best_epoch": int(best_ep),
        "trained_encoder_selected_over_step0": (None if getattr(args,"audit_existing",False) else bool(best_ep > 0)),
        "best_val_score_rel_loss": round(float(best), 5),
        "test": test_audits,
        "micro_distillation_mixed_48to32": distill,
        "coordinate_export": {"exported": int(len(ke)), "requested": int(len(data.atom_ids)), "z_trained_stats": _coord_stats(ze), "z_step0_stats": _coord_stats(ze0)},
        "train_elapsed_s": round(float(train_elapsed_s), 2) if train_elapsed_s is not None else elapsed,
        "finalize_elapsed_s": elapsed,
        "elapsed_seconds": elapsed,
    }
    _save_json(out / "report.json", report)
    print(f"Saved Encoder-only artifacts to {out} in {report['elapsed_seconds']}s", flush=True)
    return out


def run_finalize(cli_args) -> Path:
    t0 = time.time()
    out = Path(cli_args.output)
    audit_existing = cli_args.command == "audit-existing"
    source = Path(cli_args.source_output) if audit_existing else out
    cfg = json.loads((source / "config.json").read_text())
    if audit_existing:
        if source.resolve() == out.resolve():
            raise ValueError("audit output must be a NEW directory")
        out.mkdir(parents=True, exist_ok=False)
        cfg["audit_existing"] = True
        cfg["checkpoint_source"] = str(source)
    elif cfg.get("f4_version") != "F4-continuous-mixed-v1":
        raise ValueError("finalize only accepts F4 outputs")
    cfg["device"] = cli_args.device
    cfg["output"] = str(out)
    args = argparse.Namespace(**cfg)
    oracle_j = json.loads((source / "oracle.json").read_text())
    pos_ctrl = (_run_distillation_positive_controls(torch.device(args.device))
                if audit_existing else oracle_j["distill_pos_controls"])
    precheck = json.loads((source / "teacher_relation_precheck.json").read_text())
    saved_splits = json.loads((source / "splits.json").read_text())
    # Pin the historical checkpoint reference instead of resolving a possibly changed default.
    args.dictionary_ckpt = saved_splits["provenance"]["dictionary_ckpt"]
    history = [json.loads(line) for line in (source / "history.jsonl").read_text().splitlines() if line.strip()]
    if audit_existing:
        _save_json(out/"config.json", vars(args))
        _save_json(out/"splits.json", saved_splits)
        _save_json(out/"oracle.json", {"distill_pos_controls":pos_ctrl, "source":str(source)})
        _save_json(out/"teacher_relation_precheck.json", precheck)
    assert 0 < len(history) <= args.epochs
    assert len(history) == args.epochs or history[-1]["epoch"] % args.eval_every == 0
    train_elapsed_s = float(history[-1]["elapsed_s"])

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = torch.device(args.device)
    data = build_native_data(args, device)
    assert data.provenance["physical_image_records"] == saved_splits["provenance"]["physical_image_records"] or (
        json.dumps(data.provenance["physical_image_records"],sort_keys=True)
        == json.dumps(saved_splits["provenance"]["physical_image_records"],sort_keys=True)
    ), "physical image provenance mismatch"
    tr_ctx, tr_qry = _split_partition_by_physical_image(data.parts["train"], frac_a=2.0 / 3.0, seed=args.seed + 1)
    data.parts["train_ctx"] = tr_ctx
    data.parts["train_qry"] = tr_qry
    assert not (set(tr_ctx.image.tolist()) & set(tr_qry.image.tolist()))

    splits, cov = _pick_atoms(data, min_ctx=2 * args.context, min_qry=4, seed=args.seed + 2)
    for k in ("train", "val", "unseen"):
        got_ids = data.atom_ids[splits[k]].tolist()
        exp_ids = saved_splits["splits_global_ids"][k]
        assert got_ids == exp_ids, f"split mismatch on {k}: len {len(got_ids)} vs {len(exp_ids)}"
    print(f"[finalize] exact splits.json match verified for train/val/unseen ({len(splits['train'])}/{len(splits['val'])}/{len(splits['unseen'])})", flush=True)

    gpu_parts = {
        k: (data.parts[k].h.to(device), data.parts[k].full.to(device))
        for k in ("train_ctx", "train_qry", "val_ctx", "val_qry")
    }
    if audit_existing:
        # Do not recompute training labels or change any encoder weight.
        tr_summary = json.loads((source/"report.json").read_text())["train_dfunc_summary"]
        valid_anchors = np.empty(0,dtype=np.int64)
    else:
        df_tr = _stable_pair_banks(data, gpu_parts, "train_qry", splits["train"],
                                   q_max=args.dfunc_q, seed=args.seed+10, log_every=512)
        tr_summary = _dfunc_summary(df_tr, data.kind[splits["train"]], margin=args.margin)
        valid_anchors = np.flatnonzero(df_tr["valid_bidir"].any(axis=1))

    encoder = DirectFunctionEncoder(
        d_model=data.r.shape[-1],
        tokens=data.parts["train_ctx"].h.shape[1],
        key_dim=args.key_dim,
        n_queries=args.n_queries,
        set_width=args.set_width,
        sphere_dim=64,
        set_heads=8,
        delta_gain=args.delta_gain,
    ).to(device)
    enc_step0 = copy.deepcopy(encoder).eval()
    ckpt0 = torch.load(source / "untrained_step0_encoder.pt", map_location=device, weights_only=True)
    enc_step0.load_state_dict(ckpt0["state_dict"])
    ckpt = torch.load(source / "best.pt", map_location=device, weights_only=True)
    encoder.load_state_dict(ckpt["state_dict"])
    n_params = sum(p.numel() for p in encoder.parameters())
    best_ep = int(ckpt["epoch"])
    best = float(ckpt["val_score_rel_loss"])

    return _evaluate_and_finalize(
        args, out, device, data, gpu_parts, splits, cov, pos_ctrl, precheck, tr_summary,
        valid_anchors, None, encoder, enc_step0, n_params, best_ep, best, t0, train_elapsed_s=train_elapsed_s,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Encoder-only spherical functional space learning")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("train")
    r.add_argument("--work-dir", default="/root/autodl-tmp/native_mlp/outputs/native_mlp")
    r.add_argument("--dictionary-ckpt", default=None)
    r.add_argument("--output", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--layer", type=int, default=10)
    r.add_argument("--seed", type=int, default=3042)
    r.add_argument("--max-shared", type=int, default=384)
    r.add_argument("--max-private", type=int, default=832)
    r.add_argument("--train-images", type=int, default=192)
    r.add_argument("--val-images", type=int, default=64)
    r.add_argument("--test-images", type=int, default=64)
    r.add_argument("--active-threshold", type=float, default=0.15)
    r.add_argument("--context", type=int, default=4)
    r.add_argument("--dfunc-q", type=int, default=8)
    r.add_argument("--margin", type=float, default=0.05, help="legacy triplet audit only; not used by learning")
    r.add_argument("--batch-anchors", type=int, default=8)
    r.add_argument("--epochs", type=int, default=40)
    r.add_argument("--lr", type=float, default=3e-4)
    r.add_argument("--weight-decay", type=float, default=1e-4)
    r.add_argument("--consistency", type=float, default=0.05)
    r.add_argument("--key-dim", type=int, default=128)
    r.add_argument("--n-queries", type=int, default=8)
    r.add_argument("--set-width", type=int, default=256)
    r.add_argument("--delta-gain", type=float, default=32.0)
    r.add_argument("--capture-batch", type=int, default=1)
    r.add_argument("--screen-images", type=int, default=4)
    r.add_argument("--screen-atoms", type=int, default=32)
    r.add_argument("--eval-every", type=int, default=5)
    f = sub.add_parser("finalize")
    f.add_argument("--output", required=True)
    f.add_argument("--device", default="cuda")
    a = sub.add_parser("audit-existing", help="read old F3 checkpoints, write new audit directory, no encoder training")
    a.add_argument("--source-output", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.command == "selftest":
        run_selftest()
    elif args.command in ("finalize","audit-existing"):
        run_finalize(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
