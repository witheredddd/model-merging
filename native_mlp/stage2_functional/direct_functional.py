"""Encoder-only Spherical Functional Space Learning (clean single mainline).

No Decoder, no RW parameter generation, no Gaussian/vMF, no handcrafted RMS stats,
no orthogonal skip_proj, no BatchNorm, no inter-atom repulsion or uniformity loss.

Components:
  1. DirectFunctionEncoder: change-driven Attention with delayed feature compression.
     - Context (H, B^-_k) and change (Delta_k) jointly form token Keys.
     - Token Attention aggregates uncompressed full 768D Delta_k values directly.
     - Bias-free RMSNorm + Set Attention map to a single z_k in S^63 with permanent
       invariance: Delta_k == 0 => z_k == 0 (even after arbitrary training).
  2. Exact vectorized rank-1 LayerNorm bidirectional controlled-replacement distance:
       Delta_{B|A}(x) = LN(B^-_A(x) + f_B(H(x))) - LN(B^-_A(x))
     Strictly active-only (||Delta_A|| >= thresh AND ||Delta_{B|A}|| >= thresh),
     bidirectionally evidenced (co_count[A,B] >= 2 AND co_count[B,A] >= 2).
     Non-evidenced pairs are masked out (never treated as negative/distant).
  3. Direct relative functional relation ranking loss + cross-context consistency:
       L = 0.5 * (L_rel(z1) + L_rel(z2)) + consistency * (1 - z1^T z2)
       L_rel = mean softplus(z_i^T z_k - z_i^T z_j) for D_func(i,k) - D_func(i,j) >= margin.
  4. Fixed micro-distillation (48 -> 24) with teacher membership masks, unmasked
     students, bit-exact fixed denominators, and 3 mandatory positive controls.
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


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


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
        vb_new = vb + inv_d * (2.0 * a_b * c_dot_w + a_b.square() * wc.square().sum(dim=-1)[None, :])
        s_new = torch.rsqrt(vb_new.clamp_min(ln_eps * 0.01))
        ds = s_new - sb                             # [nt, kc]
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

    for i in range(n):
        a = int(atoms[i])
        rows_i = np.flatnonzero(p.active[:, a] & allowed_mask)
        if len(rows_i) == 0:
            continue
        # Sample up to q_max distinct physical pictures
        uniq_imgs = np.unique(p.image[rows_i])
        pick_imgs = rng.choice(uniq_imgs, min(q_max, len(uniq_imgs)), replace=False)
        sel_rows = np.asarray([rng.choice(rows_i[p.image[rows_i] == img]) for img in pick_imgs], dtype=np.int64)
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


def _triplet_loss_and_acc(z: torch.Tensor, d_mat: np.ndarray, valid_mat: np.ndarray, margin: float):
    """Exact Section 4.2 relative ranking loss: softplus(z_i^T z_k - z_i^T z_j)."""
    sim = z @ z.T  # [M, M]
    m = len(z)
    # Vectorized over all valid triplets (i, j, k) with D(i, k) - D(i, j) >= margin
    v_t = torch.as_tensor(valid_mat, dtype=torch.bool, device=z.device)
    d_t = torch.as_tensor(np.nan_to_num(d_mat, nan=0.0), dtype=torch.float32, device=z.device)
    # [i, j, k]
    ok = v_t[:, :, None] & v_t[:, None, :] & ((d_t[:, None, :] - d_t[:, :, None]) >= margin)
    if not bool(ok.any()):
        return None, 0.0, 0
    s_ij = sim[:, :, None].expand(m, m, m)
    s_ik = sim[:, None, :].expand(m, m, m)
    diff = (s_ik - s_ij)[ok]
    loss = F.softplus(diff).mean()
    acc = float((diff.detach() < 0).float().mean().item())
    return loss, acc, int(diff.numel())


def _sample_anchor_batch_triplets(
    anchors: np.ndarray,
    d_mat: np.ndarray,
    valid_mat: np.ndarray,
    margin: float,
    rng: np.random.Generator,
    close_top_k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """For each anchor A, pick 1 close evidenced neighbor B and 1 far neighbor C (D_AC - D_AB >= margin).

    Returns (unique_local_indices, local_triplets [T, 3]).
    """
    selected = set(int(a) for a in anchors)
    raw_trips = []
    for a in anchors:
        a = int(a)
        ev = np.flatnonzero(valid_mat[a])
        if len(ev) < 2:
            continue
        order = ev[np.argsort(d_mat[a, ev])]
        # Sample B from closer half / top-k closest evidenced neighbors
        b_pool = order[: min(close_top_k, max(1, len(order) // 2))]
        b = int(rng.choice(b_pool))
        c_pool = order[d_mat[a, order] >= d_mat[a, b] + margin]
        if len(c_pool) == 0:
            continue
        c = int(rng.choice(c_pool))
        selected.add(b)
        selected.add(c)
        raw_trips.append((a, b, c))
    uniq = np.asarray(sorted(selected), dtype=np.int64)
    loc = {int(g): i for i, g in enumerate(uniq)}
    trips = np.asarray([(loc[a], loc[b], loc[c]) for a, b, c in raw_trips], dtype=np.int64) if raw_trips else np.zeros((0, 3), dtype=np.int64)
    return uniq, trips


def _batch_relation_loss(z1: torch.Tensor, z2: torch.Tensor, d_sub: np.ndarray, v_sub: np.ndarray, margin: float, consistency: float):
    # Use ALL evidenced valid triplets inside the step's unique primitives (<= 24 atoms)
    l1, acc1, n_tr = _triplet_loss_and_acc(z1, d_sub, v_sub, margin)
    l2, acc2, _ = _triplet_loss_and_acc(z2, d_sub, v_sub, margin)
    if l1 is None or l2 is None:
        return None, {}
    l_rel = 0.5 * (l1 + l2)
    same_cos = (z1 * z2).sum(dim=-1)
    l_same = (1.0 - same_cos).mean()
    total = l_rel + consistency * l_same
    return total, {
        "rel_loss": float(l_rel.detach()),
        "same_loss": float(l_same.detach()),
        "same_cos": float(same_cos.detach().mean()),
        "triplet_acc": 0.5 * (acc1 + acc2),
        "n_triplets": n_tr,
    }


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
    rng = np.random.default_rng(seed)

    # Exact relation loss & triplet accuracy (sample up to 64 anchors for speed on large pools)
    if n > 64:
        sub = np.sort(rng.choice(n, 64, replace=False))
        z_sub, d_sub, v_sub = z[sub], d[np.ix_(sub, sub)], v[np.ix_(sub, sub)]
    else:
        z_sub, d_sub, v_sub = z, d, v
    l_rel, trip_acc, n_tr = _triplet_loss_and_acc(z_sub, d_sub, v_sub, margin)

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
        "relation_loss": round(float(l_rel.item()), 5) if l_rel is not None else float("nan"),
        "triplet_acc": round(trip_acc, 4),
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
    """Distill pairs of MASKED teacher RW atoms into UNMASKED shared student RW atoms.

    Evaluates TWO pairing-invariant fixed-denominator errors on disjoint eval states:
      1. pool_joint_rel_err: all students jointly replacing all teachers vs fixed pool target energy
      2. sum_pair_err_over_fixed_single_energy: sum of per-pair post-LN errors vs fixed single-teacher energy sum
    """
    torch.manual_seed(seed)
    m_p = len(pairs)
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
        pair_t_tr = et_tr[ia] + et_tr[ib]  # [M, S_tr, T, D]
        pair_t_ev = et_ev[ia] + et_ev[ib]  # [M, S_ev, T, D]
        bg_pair_tr = full_tr[None] - pair_t_tr
        bg_pair_ev = full_ev[None] - pair_t_ev
        d_pair_tr = F.layer_norm(full_tr, (full_tr.shape[-1],), ln_weight, ln_bias, ln_eps)[None] - F.layer_norm(bg_pair_tr, (full_tr.shape[-1],), ln_weight, ln_bias, ln_eps)
        d_pair_ev = ln_full_ev[None] - F.layer_norm(bg_pair_ev, (full_ev.shape[-1],), ln_weight, ln_bias, ln_eps)

        # Fair symmetric initialization from teacher pair average/sum
        r_init = 0.5 * (r_t[ia] + r_t[ib])
        b_init = 0.5 * (b_t[ia] + b_t[ib])
        w_init = 0.5 * (w_t[ia] + w_t[ib])
        if init_noise > 0:
            r_init = r_init + torch.randn_like(r_init) * init_noise
            b_init = b_init + torch.randn_like(b_init) * init_noise
            w_init = w_init + torch.randn_like(w_init) * init_noise

    r_s = nn.Parameter(r_init.clone())
    b_s = nn.Parameter(b_init.clone())
    w_s = nn.Parameter(w_init.clone())

    if optimize:
        opt = torch.optim.Adam([r_s, b_s, w_s], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            g = quick_gelu(torch.einsum("std,md->mst", h_tr, r_s) + b_s[:, None, None])
            es = g[..., None] * w_s[:, None, None, :]
            d_hat = ln_effect(bg_pair_tr, es, ln_weight, ln_bias, ln_eps)
            loss = (d_hat - d_pair_tr).square().sum() / d_pair_tr.square().sum().clamp_min(1e-12)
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

    return {
        "n_pairs": m_p,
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
    """3 mandatory positive controls asserting distillation math & optimizer work to < 0.01."""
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
    w_orth = F.normalize(torch.randn(d, device=device) - (torch.randn(1, device=device) * 0.0), dim=0)
    w_orth = F.normalize(w_orth - (w_orth @ r0) / (r0 @ r0) * r0, dim=0) * 0.3
    w_orth2 = F.normalize(torch.randn(d, device=device), dim=0)
    w_orth2 = F.normalize(w_orth2 - (w_orth2 @ w_orth) / (w_orth @ w_orth) * w_orth, dim=0) * 0.3

    # PC1: Intra-expert exact duplicate (2 -> 1) with noisy init optimization
    res1 = _distill_masked_teachers_to_students(
        h_tr, full_tr, torch.zeros_like(env_tr), h_ev, full_ev, torch.zeros_like(env_ev),
        torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w0, w0]),
        torch.ones((2, 2), dtype=torch.bool, device=device), [(0, 1)], lw, lb, 1e-5,
        steps=400, lr=1e-2, init_noise=0.05, seed=1, optimize=True,
    )
    # PC2: Cross-expert homologous pair (masked teacher [1,0]/[0,1] -> unmasked student [1,1])
    res2 = _distill_masked_teachers_to_students(
        h_tr, full_tr, env_tr, h_ev, full_ev, env_ev,
        torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w0, w0]),
        torch.tensor([[True, False], [False, True]], device=device), [(0, 1)], lw, lb, 1e-5,
        steps=400, lr=1e-2, init_noise=0.05, seed=2, optimize=True,
    )
    # PC3: Same-read orthogonal-write exact merge (2 -> 1) with noisy init optimization
    res3 = _distill_masked_teachers_to_students(
        h_tr, full_tr, torch.zeros_like(env_tr), h_ev, full_ev, torch.zeros_like(env_ev),
        torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w_orth, w_orth2]),
        torch.ones((2, 2), dtype=torch.bool, device=device), [(0, 1)], lw, lb, 1e-5,
        steps=400, lr=1e-2, init_noise=0.05, seed=3, optimize=True,
    )
    for name, r in (("pc1_intra_dup", res1), ("pc2_cross_homologous_masked", res2), ("pc3_same_read_orth_write", res3)):
        assert r["pool_joint_rel_err"] < 0.01 and r["pool_joint_cos"] > 0.995, f"{name} failed: {r}"
    return {"pc1_intra_dup": res1, "pc2_cross_homologous_masked": res2, "pc3_same_read_orth_write": res3}


def _greedy_match(sim: np.ndarray, valid: np.ndarray | None = None) -> list[tuple[int, int]]:
    n = sim.shape[0]
    assert n % 2 == 0
    ti, tj = np.triu_indices(n, k=1)
    scores = sim[ti, tj].copy()
    if valid is not None:
        scores = np.where(valid[ti, tj], scores, -1e9)
    order = np.argsort(-scores)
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


def _bipartite_match(sim_ab: np.ndarray, valid_ab: np.ndarray | None = None) -> list[tuple[int, int]]:
    from scipy.optimize import linear_sum_assignment
    mat = sim_ab.copy()
    if valid_ab is not None:
        mat = np.where(valid_ab, mat, -1e6)
    ri, ci = linear_sum_assignment(-mat)
    return [(int(a), int(b)) for a, b in zip(ri, ci)]


def run_micro_distillation_suite(
    data: NativeData,
    gpu_parts: dict,
    atoms_unseen: np.ndarray,
    sim_tr: np.ndarray,
    sim_0: np.ndarray,
    df_test_oracle: dict,
    seed: int,
) -> dict:
    """48 -> 24 micro-distillation with teacher membership masks and EXACT fixed denominators."""
    rng = np.random.default_rng(seed)
    kinds = data.kind[atoms_unseen]
    ic = np.flatnonzero(kinds == 1)
    im = np.flatnonzero(kinds == 2)

    p_tr = data.parts["train_ctx"]
    p_ev = data.parts["test_qry"]
    gh_tr, gf_tr = gpu_parts["train_ctx"]
    gh_ev, gf_ev = gpu_parts["test_qry"]

    def _pick_rows(part, envs, per_env):
        out = []
        for e in envs:
            c = np.flatnonzero(part.env == e)
            out.extend(rng.choice(c, min(per_env, len(c)), replace=False).tolist())
        return np.sort(np.asarray(out, dtype=np.int64))

    results = {}
    # 1. Intra-Cars & Intra-MNIST (48 -> 24)
    for name, idx_pool, env in (("intra_cars_48to24", ic, 0), ("intra_mnist_48to24", im, 1)):
        m = min(48, (len(idx_pool) // 2) * 2)
        if m < 8:
            continue
        sub = idx_pool[:m]
        g_sub = atoms_unseen[sub]
        tr_r = _pick_rows(p_tr, (env,), 32)
        ev_r = _pick_rows(p_ev, (env,), 32)
        h_tr = gh_tr.index_select(0, torch.as_tensor(tr_r, device=data.device))
        f_tr = gf_tr.index_select(0, torch.as_tensor(tr_r, device=data.device))
        e_tr = torch.as_tensor(p_tr.env[tr_r], dtype=torch.long, device=data.device)
        h_ev = gh_ev.index_select(0, torch.as_tensor(ev_r, device=data.device))
        f_ev = gf_ev.index_select(0, torch.as_tensor(ev_r, device=data.device))
        e_ev = torch.as_tensor(p_ev.env[ev_r], dtype=torch.long, device=data.device)
        ix_t = torch.as_tensor(g_sub, dtype=torch.long, device=data.device)
        mask_t = torch.as_tensor(data.membership[:, g_sub], dtype=torch.bool, device=data.device)

        d_sub = np.nan_to_num(df_test_oracle["d_func"][np.ix_(sub, sub)], nan=1e6)
        v_sub = df_test_oracle["valid_bidir"][np.ix_(sub, sub)]
        schemes = {
            "trained_z": _greedy_match(sim_tr[np.ix_(sub, sub)]),
            "untrained_z0": _greedy_match(sim_0[np.ix_(sub, sub)]),
            "random": [(int(a), int(b)) for a, b in rng.permutation(m).reshape(-1, 2)],
            "oracle_dfunc_ref": _greedy_match(-d_sub, valid=v_sub),
        }
        arm_out = {}
        for sn, pr in schemes.items():
            arm_out[sn] = _distill_masked_teachers_to_students(
                h_tr, f_tr, e_tr, h_ev, f_ev, e_ev,
                data.r[ix_t], data.b[ix_t], data.w[ix_t], mask_t, pr,
                data.ln_weight, data.ln_bias, data.ln_eps,
                steps=400, lr=1e-3, seed=seed + 11, optimize=True,
            )
        # Assert bit-exact fixed denominators across ALL 4 schemes!
        den_p = [v["fixed_pool_teacher_energy"] for v in arm_out.values()]
        den_s = [v["fixed_single_teacher_energy_sum"] for v in arm_out.values()]
        assert max(den_p) - min(den_p) < 1e-4, f"pool denominator drift: {den_p}"
        assert max(den_s) - min(den_s) < 1e-4, f"single denominator drift: {den_s}"
        results[name] = {"n_teachers": int(m), "n_students": int(m // 2), "results": arm_out}
        print(
            f"[distill {name}] "
            + " | ".join(f"{sn}: pool={v['pool_joint_rel_err']:.4f} pair_fix={v['sum_pair_err_over_fixed_single_energy']:.4f} cos={v['mean_pair_cos']:.4f}" for sn, v in arm_out.items()),
            flush=True,
        )

    # 2. Cross-private (24 Cars-priv + 24 MNIST-priv = 48 masked teachers -> 24 unmasked shared students)
    mx = min(24, len(ic), len(im))
    if mx >= 4:
        sc, sm = ic[:mx], im[:mx]
        sub = np.concatenate([sc, sm])
        g_sub = atoms_unseen[sub]
        tr_r = _pick_rows(p_tr, (0, 1), 24)
        ev_r = _pick_rows(p_ev, (0, 1), 24)
        h_tr = gh_tr.index_select(0, torch.as_tensor(tr_r, device=data.device))
        f_tr = gf_tr.index_select(0, torch.as_tensor(tr_r, device=data.device))
        e_tr = torch.as_tensor(p_tr.env[tr_r], dtype=torch.long, device=data.device)
        h_ev = gh_ev.index_select(0, torch.as_tensor(ev_r, device=data.device))
        f_ev = gf_ev.index_select(0, torch.as_tensor(ev_r, device=data.device))
        e_ev = torch.as_tensor(p_ev.env[ev_r], dtype=torch.long, device=data.device)
        ix_t = torch.as_tensor(g_sub, dtype=torch.long, device=data.device)
        mask_t = torch.as_tensor(data.membership[:, g_sub], dtype=torch.bool, device=data.device)

        d_cm = np.nan_to_num(df_test_oracle["d_func"][np.ix_(sc, sm)], nan=1e6)
        v_cm = df_test_oracle["valid_bidir"][np.ix_(sc, sm)]
        perm = rng.permutation(mx)
        schemes_x = {
            "trained_z": [(i, mx + j) for i, j in _bipartite_match(sim_tr[np.ix_(sc, sm)])],
            "untrained_z0": [(i, mx + j) for i, j in _bipartite_match(sim_0[np.ix_(sc, sm)])],
            "random": [(i, mx + int(perm[i])) for i in range(mx)],
            "oracle_dfunc_ref": [(i, mx + j) for i, j in _bipartite_match(-d_cm, valid_ab=v_cm)],
        }
        arm_x = {}
        for sn, pr in schemes_x.items():
            arm_x[sn] = _distill_masked_teachers_to_students(
                h_tr, f_tr, e_tr, h_ev, f_ev, e_ev,
                data.r[ix_t], data.b[ix_t], data.w[ix_t], mask_t, pr,
                data.ln_weight, data.ln_bias, data.ln_eps,
                steps=400, lr=1e-3, seed=seed + 17, optimize=True,
            )
        den_p = [v["fixed_pool_teacher_energy"] for v in arm_x.values()]
        den_s = [v["fixed_single_teacher_energy_sum"] for v in arm_x.values()]
        assert max(den_p) - min(den_p) < 1e-4, f"cross pool denominator drift: {den_p}"
        assert max(den_s) - min(den_s) < 1e-4, f"cross single denominator drift: {den_s}"
        results["cross_private_48to24"] = {"n_teachers": int(2 * mx), "n_students": int(mx), "results": arm_x}
        print(
            "[distill cross_private_48to24] "
            + " | ".join(f"{sn}: pool={v['pool_joint_rel_err']:.4f} pair_fix={v['sum_pair_err_over_fixed_single_energy']:.4f} cos={v['mean_pair_cos']:.4f}" for sn, v in arm_x.items()),
            flush=True,
        )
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
    loss, info = _batch_relation_loss(z_a, z_c, d_fake, v_fake, margin=0.05, consistency=0.05)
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
        assert max_e < tol and max_c < tol, f"{dt_name} rank-1 error too big: e={max_e} c={max_c}"
        rank1_errs[dt_name] = {"max_d_err": max_e, "max_cos_err": max_c}

    # 3. Mandatory distillation positive controls + bipartite match signature check
    pcs = _run_distillation_positive_controls(dev)
    bm_res = _bipartite_match(np.array([[1.0, 0.2], [0.1, 0.9]]), valid_ab=np.ones((2, 2), dtype=bool))
    assert bm_res == [(0, 0), (1, 1)], f"unexpected bipartite match: {bm_res}"

    print(json.dumps({
        "status": "PASS",
        "device": str(dev),
        "encoder_params": int(sum(p.numel() for p in enc.parameters())),
        "zero_delta_max_z": zero_max,
        "batch_invariance_max_abs": bi_err,
        "train_step": {"loss": round(float(loss.detach()), 4), "grad_norm": round(gn, 4), **info},
        "rank1_ln_identity": rank1_errs,
        "bipartite_match_check": bm_res,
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
    _save_json(out / "config.json", vars(args))
    t0 = time.time()

    # Run mandatory distillation positive controls upfront
    pos_ctrl = _run_distillation_positive_controls(device)
    print("[pos_ctrl] all 3 distillation positive controls passed (< 0.01)", flush=True)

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

    # Pre-training scientific gate: check cross-image stability of D_func on splits["train"]!
    print("[precheck] splitting train_qry into 2 disjoint physical-image halves to verify learnable D_func...", flush=True)
    uniq_tq = np.unique(tr_qry.image)
    rng_p = np.random.default_rng(args.seed + 5)
    perm_tq = rng_p.permutation(uniq_tq)
    h1_imgs = set(perm_tq[: len(perm_tq) // 2].tolist())
    r_h1 = np.flatnonzero([int(x) in h1_imgs for x in tr_qry.image])
    r_h2 = np.flatnonzero([int(x) not in h1_imgs for x in tr_qry.image])
    pre_atoms = _balanced_subset(data, splits["train"], per_kind=64, seed=args.seed + 6)
    df_h1 = compute_bidirectional_dfunc(data, gpu_parts, "train_qry", pre_atoms, allowed_rows=r_h1, q_max=6, min_co_count=2, seed=args.seed + 7)
    df_h2 = compute_bidirectional_dfunc(data, gpu_parts, "train_qry", pre_atoms, allowed_rows=r_h2, q_max=6, min_co_count=2, seed=args.seed + 8)
    both_v = df_h1["valid_bidir"] & df_h2["valid_bidir"]
    ti, tj = np.triu_indices(len(pre_atoms), k=1)
    bm = both_v[ti, tj]
    retest_sp = _spearman(df_h1["d_func"][ti[bm], tj[bm]], df_h2["d_func"][ti[bm], tj[bm]]) if bm.sum() >= 3 else 0.0
    # Cross-half triplet order consistency
    h1_d, h2_d = df_h1["d_func"], df_h2["d_func"]
    agree, tot = 0, 0
    for i in range(len(pre_atoms)):
        ev = np.flatnonzero(both_v[i])
        if len(ev) < 3:
            continue
        for _ in range(10):
            a, b = rng_p.choice(ev, 2, replace=False)
            if abs(float(h1_d[i, a] - h1_d[i, b])) >= args.margin:
                tot += 1
                if (h1_d[i, a] - h1_d[i, b]) * (h2_d[i, a] - h2_d[i, b]) > 0:
                    agree += 1
    precheck = {
        "n_precheck_atoms": int(len(pre_atoms)),
        "half1_summary": _dfunc_summary(df_h1, data.kind[pre_atoms], margin=args.margin),
        "retest_common_evidenced_pairs": int(bm.sum()),
        "retest_spearman_dfunc": round(retest_sp, 4),
        "retest_triplet_agreement": round(agree / max(1, tot), 4),
        "retest_triplet_count": int(tot),
    }
    _save_json(out / "teacher_relation_precheck.json", precheck)
    print(f"[precheck] retest_pairs={precheck['retest_common_evidenced_pairs']} spearman={precheck['retest_spearman_dfunc']:+.4f} triplet_agree={precheck['retest_triplet_agreement']:.4f} (n={tot})", flush=True)

    # Compute exact bidirectional D_func on splits["train"] using train_qry ONLY
    print(f"[D_func train] computing exact bidirectional matrix for {len(splits['train'])} train atoms...", flush=True)
    df_tr = compute_bidirectional_dfunc(
        data, gpu_parts, "train_qry", splits["train"], q_max=args.dfunc_q, min_co_count=2, seed=args.seed + 10, log_every=256
    )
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
        if int(df_tr["valid_bidir"][i].sum()) >= 2
        and (float(df_tr["d_func"][i, df_tr["valid_bidir"][i]].max()) - float(df_tr["d_func"][i, df_tr["valid_bidir"][i]].min()) >= args.margin)
    ], dtype=np.int64)
    if len(valid_anchors) < 16:
        raise RuntimeError(f"Only {len(valid_anchors)} valid anchors with triplets in train pool!")
    print(f"[train] {len(valid_anchors)}/{len(splits['train'])} train anchors have valid close/far triplets (margin={args.margin})", flush=True)

    opt = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * math.ceil(len(valid_anchors) / args.batch_anchors)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    rng = np.random.default_rng(args.seed + 20)
    visits = np.zeros(len(splits["train"]), dtype=np.int64)
    best, best_ep = float("inf"), -1
    step = 0
    tr_atoms_g = splits["train"]
    tr_p = data.parts["train_ctx"]

    for epoch in range(1, args.epochs + 1):
        encoder.train()
        order = rng.permutation(valid_anchors)
        ep_vals = []
        for s in range(0, len(order), args.batch_anchors):
            anc_b = order[s : s + args.batch_anchors]
            uniq_loc, _trips = _sample_anchor_batch_triplets(anc_b, df_tr["d_func"], df_tr["valid_bidir"], args.margin, rng)
            if len(uniq_loc) < 3:
                continue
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
            d_sub = df_tr["d_func"][np.ix_(uniq_loc, uniq_loc)]
            v_sub = df_tr["valid_bidir"][np.ix_(uniq_loc, uniq_loc)]
            loss, det = _batch_relation_loss(z1, z2, d_sub, v_sub, args.margin, args.consistency)
            if loss is None:
                continue
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {s}")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            visits[anc_b] += 1
            step += 1
            ep_vals.append((float(loss.detach()), det["rel_loss"], det["same_cos"], det["triplet_acc"], float(gn)))

        avg = np.mean(np.asarray(ep_vals), axis=0)
        entry = {
            "epoch": epoch,
            "step": step,
            "train_loss": round(float(avg[0]), 5),
            "train_rel_loss": round(float(avg[1]), 5),
            "same_view_cos": round(float(avg[2]), 5),
            "train_triplet_acc": round(float(avg[3]), 4),
            "grad_norm": round(float(avg[4]), 4),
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
            score = 0.5 * (vs_m["relation_loss"] + vu_m["relation_loss"])
            entry["val_score_rel_loss"] = round(score, 5)
            entry["val_seen"] = vs_m
            entry["val_unseen"] = vu_m
            if score < best:
                best, best_ep = score, epoch
                _save_pt(out / "best.pt", {
                    "state_dict": encoder.state_dict(),
                    "epoch": epoch,
                    "val_score_rel_loss": score,
                    "config": vars(args),
                    "dictionary_reference": data.provenance["dictionary_ckpt"],
                })
            print(
                f"[F3] ep {epoch:3d}/{args.epochs} ({entry['elapsed_s']:5.1f}s) | tr={avg[0]:.4f} acc={avg[3]:.3f} same={avg[2]:.3f} | "
                f"seen loss={vs_m['relation_loss']:.4f} acc={vs_m['triplet_acc']:.3f} sp={vs_m['all_pairs'].get('spearman_neg_dfunc', 0):+.3f} "
                f"xp={vs_m['cross_private_cars_x_mnist'].get('spearman_neg_dfunc', 0):+.3f} | "
                f"unseen loss={vu_m['relation_loss']:.4f} acc={vu_m['triplet_acc']:.3f} sp={vu_m['all_pairs'].get('spearman_neg_dfunc', 0):+.3f} "
                f"xp={vu_m['cross_private_cars_x_mnist'].get('spearman_neg_dfunc', 0):+.3f} z={vu_m['coord_cos']['median']:.3f} | best={best:.4f}",
                flush=True,
            )
        with (out / "history.jsonl").open("a") as fp:
            fp.write(json.dumps(entry, allow_nan=False) + "\n")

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

    # Micro-distillation on blind test_unseen (48 -> 24, teacher membership masks + fixed denominators)
    kt_u, sim_tr_u, sim_0_u, df_u = test_unseen_bundle
    distill = run_micro_distillation_suite(data, gpu_parts, kt_u, sim_tr_u, sim_0_u, df_u, args.seed + 201)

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
        "method": "Encoder-only change-driven Attention + exact bidirectional controlled-replacement D_func ranking + consistency",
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
            else {"n_valid_anchors": int(len(valid_anchors)), "note": "finalized_from_saved_checkpoint"}
        ),
        "best_epoch": int(best_ep),
        "best_val_score_rel_loss": round(float(best), 5),
        "test": test_audits,
        "micro_distillation_48to24": distill,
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
    cfg = json.loads((out / "config.json").read_text())
    cfg["device"] = cli_args.device
    cfg["output"] = str(out)
    args = argparse.Namespace(**cfg)

    oracle_j = json.loads((out / "oracle.json").read_text())
    pos_ctrl = oracle_j["distill_pos_controls"]
    precheck = json.loads((out / "teacher_relation_precheck.json").read_text())
    saved_splits = json.loads((out / "splits.json").read_text())
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines() if line.strip()]
    assert len(history) == args.epochs, f"expected {args.epochs} history entries, got {len(history)}"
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
    df_tr = compute_bidirectional_dfunc(
        data, gpu_parts, "train_qry", splits["train"], q_max=args.dfunc_q, min_co_count=2, seed=args.seed + 10, log_every=512
    )
    tr_summary = _dfunc_summary(df_tr, data.kind[splits["train"]], margin=args.margin)
    valid_anchors = np.asarray([
        i for i in range(len(splits["train"]))
        if int(df_tr["valid_bidir"][i].sum()) >= 2
        and (float(df_tr["d_func"][i, df_tr["valid_bidir"][i]].max()) - float(df_tr["d_func"][i, df_tr["valid_bidir"][i]].min()) >= args.margin)
    ], dtype=np.int64)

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
    ckpt0 = torch.load(out / "untrained_step0_encoder.pt", map_location=device, weights_only=True)
    enc_step0.load_state_dict(ckpt0["state_dict"])
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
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
    r.add_argument("--seed", type=int, default=2042)
    r.add_argument("--max-shared", type=int, default=384)
    r.add_argument("--max-private", type=int, default=832)
    r.add_argument("--train-images", type=int, default=192)
    r.add_argument("--val-images", type=int, default=64)
    r.add_argument("--test-images", type=int, default=64)
    r.add_argument("--active-threshold", type=float, default=0.15)
    r.add_argument("--context", type=int, default=4)
    r.add_argument("--dfunc-q", type=int, default=8)
    r.add_argument("--margin", type=float, default=0.05)
    r.add_argument("--batch-anchors", type=int, default=8)
    r.add_argument("--epochs", type=int, default=100)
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
    args = p.parse_args()
    if args.command == "selftest":
        run_selftest()
    elif args.command == "finalize":
        run_finalize(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
