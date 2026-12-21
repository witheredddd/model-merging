"""F5: Encoder-only Spherical Functional Space (Functional Relation Alignment Loss)
+ Candidate-Proposed Marginal-Cost (Delta C_ij = C_ij - C_i - C_j) Native RW Fusion.

Preserves F4's exact 2,799,744-parameter DirectFunctionEncoder (Delta == 0 => z == 0),
all 197 tokens, zero Decoder, zero Gaussian/vMF, zero orthogonality/uniformity penalty,
and exact bidirectional rank-1 LayerNorm distance D_func.

Key changes from F4:
  1. Replaces absolute MSE with weighted Functional Relation Alignment Loss:
       L_rel = 1 - (sum w_ij * S_ij * Q_ij) / (sqrt(sum w_ij * S_ij^2) * sqrt(sum w_ij * Q_ij^2) + eps)
     where Q_ij = 1 - D_func(i, j), S_ij = z_i^T z_j, w_ij are F4 evidence weights.
  2. Training uses anchor batch=24 (+1 positive-evidence partner -> 24..48 unique atoms),
     ALL evidenced pairs inside the batch, joint coordinate z = normalize(0.5*(z1+z2)),
     lr=3e-5, 1-epoch linear warmup + cosine decay, 40 epochs, NO early stopping,
     separate checkpoints untrained_step0_encoder.pt & best_trained.pt (epochs >= 1).
  3. Fusion uses strict 4-partition separation:
       - test_ctx : candidate proposal (trained z, step0 z, df_ctx)
       - train_ctx: exact rank-1 post-LN native RW student fit (fast chunked bmm) & rank-1 floor
       - val_qry  : out-of-sample singleton/pair costs C_i, C_j, C_ij -> Delta C_ij = C_ij - C_i - C_j
       - test_qry : blind per-task post-LN retention + end-to-end CLIP ViT-B/16 accuracy/KL
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .core import Observation, ln_effect, native_effect, quick_gelu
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


def _spectrum(sim: np.ndarray) -> dict:
    ev = np.linalg.eigvalsh(sim.astype(np.float64))[::-1].clip(0)
    ev /= max(float(ev.sum()), 1e-30)
    return {
        "participation_rank": float(1.0 / max(float(ev @ ev), 1e-30)),
        "top6_energy": float(ev[:6].sum()),
        "top16_energy": float(ev[:16].sum()),
    }


# ---------------------------------------------------------------------------
# 1. Exact F4 Encoder (Unchanged: 2,799,744 params, Delta == 0 => z == 0)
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
    def __init__(self, dim: int, heads: int = 8) -> None:
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, dim) * (dim ** -0.5))
        self.norm_k = RMSNormNoBias(dim)
        self.mha = BiasFreeMHA(dim, heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.seed.expand(x.shape[0], -1, -1)
        return self.mha(q, self.norm_k(x), x)[:, 0, :]


class DirectFunctionEncoder(nn.Module):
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

        self.norm_h = nn.LayerNorm(self.d_model)
        self.norm_b = nn.LayerNorm(self.d_model)
        self.ctx_proj = nn.Linear(self.d_model * 2, self.key_dim)
        self.position = nn.Parameter(torch.randn(1, self.tokens, self.key_dim) * 0.01)

        self.key_delta = nn.Linear(self.d_model, self.key_dim, bias=False)
        self.key_gate = nn.Linear(self.d_model, self.key_dim, bias=False)
        self.key_norm = RMSNormNoBias(self.key_dim)
        self.tok_queries = nn.Parameter(torch.randn(1, self.n_queries, self.key_dim) * (self.key_dim ** -0.5))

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
            img_delta_768 = torch.matmul(attn, d_in)

            e_img = self.img_proj(img_delta_768.reshape(b * c, self.n_queries * self.d_model)).reshape(b, c, self.set_width)
            pooled = self.set_pool(self.set_block(e_img))
            raw_z = self.project(self.out_norm(pooled))
            return F.normalize(raw_z.float(), p=2, dim=-1, eps=1e-8)


# ---------------------------------------------------------------------------
# 2. Exact Rank-1 LayerNorm Bidirectional D_func & Two-Bank Evidence
# ---------------------------------------------------------------------------
@torch.no_grad()
def _rank1_ln_pairwise_on_anchor_states(
    h_s: torch.Tensor,
    full_s: torch.Tensor,
    r_a: torch.Tensor,
    b_a: torch.Tensor,
    w_a: torch.Tensor,
    r_all: torch.Tensor,
    b_all: torch.Tensor,
    v_all: torch.Tensor,
    w_centered_all: torch.Tensor,
    g22_all: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
    active_sq: float,
    k_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = h_s.dtype
    s_n, t_n, d = h_s.shape
    k_n = r_all.shape[0]
    nt = s_n * t_n

    h_f = h_s.reshape(nt, d)
    full_f = full_s.reshape(nt, d)
    eff_a = (quick_gelu(h_f @ r_a + b_a))[:, None] * w_a[None, :]
    bg_f = full_f - eff_a

    mu_b = bg_f.mean(dim=-1, keepdim=True)
    c = bg_f - mu_b
    vb = c.square().mean(dim=-1, keepdim=True) + ln_eps
    sb = torch.rsqrt(vb)
    u1 = ln_weight[None, :] * c
    g11 = u1.square().sum(dim=-1)

    da_tok = (
        F.layer_norm(full_f, (d,), ln_weight, ln_bias, ln_eps)
        - F.layer_norm(bg_f, (d,), ln_weight, ln_bias, ln_eps)
    )
    da_norm_sq = da_tok.reshape(s_n, t_n, d).square().sum(dim=(1, 2))
    p1 = (u1 * da_tok).sum(dim=-1)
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
        g22 = g22_all[ks:ke]

        a_b = quick_gelu(h_f @ rc.T + bc[None, :])
        c_dot_w = c @ wc.T
        delta_var = inv_d * (2.0 * a_b * c_dot_w + a_b.square() * wc.square().sum(dim=-1)[None, :])
        vb_new = vb + delta_var
        if bool((vb_new <= 0).any()):
            raise FloatingPointError("nonpositive LayerNorm variance in exact relation evaluation")
        s_new = torch.rsqrt(vb_new)
        ds = -delta_var * (sb * s_new).square() / (sb + s_new)
        sa = s_new * a_b

        g12 = u1 @ vc.T
        p2 = da_tok @ vc.T
        db_sq_tok = ds.square() * g11[:, None] + 2.0 * ds * sa * g12 + sa.square() * g22[None, :]
        dot_tok = ds * p1[:, None] + sa * p2

        db_sq = db_sq_tok.reshape(s_n, t_n, ke - ks).sum(dim=1)
        dot = dot_tok.reshape(s_n, t_n, ke - ks).sum(dim=1)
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


def _merge_evidence(a: dict, b: dict) -> dict:
    valid = a["valid_bidir"] & b["valid_bidir"]
    np.fill_diagonal(valid, False)
    sa, sb = 1.0 - a["d_func"], 1.0 - b["d_func"]
    pos = np.where(valid, np.sqrt(np.maximum(sa, 0.0) * np.maximum(sb, 0.0)), 0.0).astype(np.float32)
    return {
        "d_func": np.where(valid, 0.5 * (a["d_func"] + b["d_func"]), np.nan).astype(np.float32),
        "valid_bidir": valid,
        "positive_weight": pos,
        "co_count_bank_a": a["co_count"],
        "co_count_bank_b": b["co_count"],
        "elapsed_s": float(a["elapsed_s"] + b["elapsed_s"]),
    }


def _stable_pair_banks(data, gpu_parts, part_name, atoms, q_max, seed, log_every=0):
    part = data.parts[part_name]
    images = np.unique(part.image)
    perm = np.random.default_rng(seed).permutation(images)
    aa = np.flatnonzero(np.isin(part.image, perm[: len(perm) // 2]))
    bb = np.flatnonzero(np.isin(part.image, perm[len(perm) // 2 :]))
    assert not np.intersect1d(part.image[aa], part.image[bb]).size
    x = compute_bidirectional_dfunc(data, gpu_parts, part_name, atoms, allowed_rows=aa, q_max=q_max, seed=seed + 1, log_every=log_every)
    y = compute_bidirectional_dfunc(data, gpu_parts, part_name, atoms, allowed_rows=bb, q_max=q_max, seed=seed + 2, log_every=log_every)
    df = _merge_evidence(x, y)
    v = df["valid_bidir"]
    if not v.any():
        raise RuntimeError("No repeatably evidenced pairs; stop before encoder training")
    df["retest_spearman"] = float(_spearman(x["d_func"][v], y["d_func"][v]))
    df["retest_distance_mse"] = float(np.mean((x["d_func"][v] - y["d_func"][v]) ** 2))
    df["retest_evidenced_directed_pairs"] = int(v.sum())
    return df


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


# ---------------------------------------------------------------------------
# 3. F5 Functional Relation Alignment Loss & Evaluation
# ---------------------------------------------------------------------------
def _evidence_pair_weights(valid_mat: np.ndarray, pos_mat: np.ndarray | None = None, q_mat: np.ndarray | None = None) -> np.ndarray:
    """Symmetric F4 evidence weights w_ij combining uniform and positive-overlap weights per anchor."""
    v = np.asarray(valid_mat, dtype=bool).copy()
    np.fill_diagonal(v, False)
    n = v.shape[0]
    cnt = v.sum(axis=1)
    ok = cnt > 0
    n_ok = int(ok.sum())
    if n_ok == 0:
        raise ValueError("no evidenced pairs to weight")
    u_w = np.zeros((n, n), dtype=np.float64)
    u_w[ok] = v[ok].astype(np.float64) / cnt[ok, None]
    if pos_mat is not None:
        p_raw = np.where(v, np.maximum(np.asarray(pos_mat, dtype=np.float64), 0.0), 0.0)
    elif q_mat is not None:
        p_raw = np.where(v, np.maximum(np.asarray(q_mat, dtype=np.float64), 0.0), 0.0)
    else:
        raise ValueError("need pos_mat or q_mat")
    p_sum = p_raw.sum(axis=1)
    p_w = u_w.copy()
    has_p = ok & (p_sum > 0)
    p_w[has_p] = p_raw[has_p] / p_sum[has_p, None]
    w = 0.5 * (u_w + p_w) / float(n_ok)
    w = 0.5 * (w + w.T)
    w = np.where(v, w, 0.0)
    w_sum = float(w.sum())
    if w_sum > 0:
        w /= w_sum
    return w


def _relation_alignment_loss_torch(
    z: torch.Tensor,
    w_np: np.ndarray,
    q_np: np.ndarray,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L_rel = 1 - (sum w_ij S_ij Q_ij) / (sqrt(sum w_ij S_ij^2) * sqrt(sum w_ij Q_ij^2) + eps)."""
    zf = z.float()
    s = zf @ zf.T
    w = torch.as_tensor(w_np, dtype=torch.float32, device=z.device)
    q = torch.as_tensor(q_np, dtype=torch.float32, device=z.device)
    if not bool(torch.isfinite(q).all()):
        raise ValueError("non-finite target Q in alignment loss")
    num = (w * s * q).sum()
    den = torch.sqrt((w * s.square()).sum().clamp_min(1e-24)) * torch.sqrt((w * q.square()).sum().clamp_min(1e-24)) + eps
    align = num / den
    return 1.0 - align, align


def _full_relation_alignment_eval(sim: np.ndarray, df: dict, eps: float = 1e-12) -> dict:
    v = np.asarray(df["valid_bidir"], dtype=bool).copy()
    np.fill_diagonal(v, False)
    q = np.where(v, 1.0 - df["d_func"], 0.0).astype(np.float64)
    s = np.where(v, sim, 0.0).astype(np.float64)
    p_mat = df.get("positive_weight", None)
    w = _evidence_pair_weights(v, pos_mat=p_mat, q_mat=q)
    num = float((w * s * q).sum())
    den = float(math.sqrt(max(float((w * s * s).sum()), 0.0)) * math.sqrt(max(float((w * q * q).sum()), 0.0)) + eps)
    align_omega = num / den

    n_ev = int(v.sum())
    wu = np.where(v, 1.0 / max(n_ev, 1), 0.0)
    num_u = float((wu * s * q).sum())
    den_u = float(math.sqrt(max(float((wu * s * s).sum()), 0.0)) * math.sqrt(max(float((wu * q * q).sum()), 0.0)) + eps)
    align_uniform = num_u / den_u

    # MSE diagnostics for direct comparison to F3/F4
    e = np.where(v, (s - q) ** 2, 0.0)
    cnt = v.sum(axis=1)
    ok = cnt > 0
    uniform_mse = e.sum(axis=1)[ok] / cnt[ok]
    p_raw = np.where(v, p_mat if p_mat is not None else np.maximum(q, 0.0), 0.0).astype(np.float64)
    pw_sum = p_raw.sum(axis=1)[ok]
    pos_mse = np.divide((p_raw * e).sum(axis=1)[ok], pw_sum, out=uniform_mse.copy(), where=pw_sum > 0)
    return {
        "relation_loss": float(1.0 - align_omega),
        "align_omega": float(align_omega),
        "align_uniform": float(align_uniform),
        "pair_mse": float(uniform_mse.mean()),
        "positive_weighted_mse": float(pos_mse.mean()),
        "n_evidenced_directed_pairs": n_ev,
    }


def _full_triplet_diagnostic(sim: np.ndarray, d: np.ndarray, v: np.ndarray, margin: float):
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
    return (correct / num if num else None), num


@torch.no_grad()
def _encode_atoms_from_part(
    encoder: DirectFunctionEncoder,
    data: NativeData,
    gpu_parts: dict,
    part_name: str,
    atoms: np.ndarray,
    ctx: int,
    seed: int,
    batch_size: int = 16,
):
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


def _eval_relation_metrics(z: torch.Tensor, za: torch.Tensor, zb: torch.Tensor, df: dict, kinds: np.ndarray, margin: float) -> dict:
    sim = (z @ z.T).cpu().numpy()
    d = df["d_func"]
    v = df["valid_bidir"]
    n = len(z)
    alignment = _full_relation_alignment_eval(sim, df)
    trip_acc, n_tr = _full_triplet_diagnostic(sim, d, v, margin)

    cross_mask = (kinds[:, None] == 1) & (kinds[None, :] == 2) & v
    cross_gt90 = int(((sim > 0.9) & cross_mask).sum())
    cross_false90 = int(((sim > 0.9) & cross_mask & (d > 0.95)).sum())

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
        **alignment,
        "spectrum": _spectrum(sim),
        "cross_cos_gt_0_9": cross_gt90,
        "cross_cos_gt_0_9_and_dfunc_gt_0_95": cross_false90,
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
# 4. Fast Exact Rank-1 Post-LN Student Fit + Marginal-Cost Fusion + CLIP Tail
# ---------------------------------------------------------------------------
@torch.no_grad()
def _native_rank1_cost(h, env, r, b, w, membership):
    gate = quick_gelu(torch.einsum("std,nd->nst", h, r) + b[:, None, None]).double()
    gate = gate * membership[env].T[:, :, None]
    wd = w.double()
    gw = wd @ wd.T
    for e in torch.unique(env).tolist():
        m = env == e
        energy = (gate[:, m].square().sum((1, 2)) * gw.diag()).sum()
        if bool(energy > 1e-24):
            gate[:, m] /= energy.sqrt()
    aa = gate.flatten(1) @ gate.flatten(1).T
    ae, we = aa.diag(), gw.diag()
    tr = ae[:, None] * we[:, None] + ae[None, :] * we[None, :] + 2 * aa * gw
    det = (ae[:, None] * ae[None, :] - aa.square()).clamp_min(0) * (we[:, None] * we[None, :] - gw.square()).clamp_min(0)
    disc = (tr.square() - 4 * det).clamp_min(0).sqrt()
    floor = 2 * det / (tr + disc).clamp_min(1e-30)
    return floor.cpu().numpy()


def _fit_student_groups_rank1(
    h_tr: torch.Tensor,         # [S_tr, T, D]
    full_tr: torch.Tensor,      # [S_tr, T, D]
    env_tr: torch.Tensor,       # [S_tr]
    r_t: torch.Tensor,          # [N_t, D]
    b_t: torch.Tensor,          # [N_t]
    w_t: torch.Tensor,          # [N_t, D]
    mask_t: torch.Tensor,       # [2, N_t] bool
    groups: list[tuple[int, int]],
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
    *,
    steps: int = 400,
    lr: float = 1e-3,
    init_noise: float = 0.0,
    chunk_size: int = 8,
    seed: int = 0,
    optimize: bool = True,
) -> dict:
    """Fast EXACT rank-1 post-LN optimizer for an arbitrary list of singleton/pair groups.

    Algebraically identical to explicit F.layer_norm(bg + a*w) - F.layer_norm(bg),
    precomputing [M_c, N_tok, D] background states outside the 400-step loop and
    accumulating the scalar token squared error in float64 (zero cancellation).
    """
    dev = h_tr.device
    s_tr, t_n, d = h_tr.shape
    nt = s_tr * t_n
    inv_d = 1.0 / float(d)
    n_g = len(groups)

    with torch.no_grad():
        h_f = h_tr.float().reshape(nt, d)
        full_f = full_tr.float().reshape(nt, d)
        lw_f = ln_weight.float()
        lb_f = ln_bias.float()
        ln_full_tr = F.layer_norm(full_tr.float(), (d,), lw_f, lb_f, ln_eps)

        # Compute per-teacher masked effect [N_t, S_tr, T, D] lazily per chunk to save VRAM
        g_t_all = quick_gelu(torch.einsum("std,nd->nst", h_tr.float(), r_t.float()) + b_t.float()[:, None, None])
        env_tr_l = env_tr.long()
        g_t_all = g_t_all * mask_t[env_tr_l].T.float()[:, :, None]  # [N_t, S_tr, T]

        # Fixed per-environment single-teacher post-LN energy denominators on train_ctx
        env_ids = torch.unique(env_tr_l).tolist()
        env_tok_masks = {int(e): (env_tr_l == e).repeat_interleave(t_n) for e in env_ids}
        den_raw = {int(e): 0.0 for e in env_ids}
        n_t = r_t.shape[0]
        for i0 in range(0, n_t, 16):
            i1 = min(i0 + 16, n_t)
            ec = g_t_all[i0:i1, ..., None] * w_t.float()[i0:i1, None, None, :]
            sd_c = ln_full_tr[None] - F.layer_norm(full_tr.float()[None] - ec, (d,), lw_f, lb_f, ln_eps)
            for e in env_ids:
                den_raw[int(e)] += float(sd_c[:, env_tr_l == e].square().sum().item())
        pos_dens = [v for v in den_raw.values() if v > 1e-12]
        if not pos_dens:
            raise ValueError("zero teacher intervention energy on train_ctx")
        fallback = float(np.mean(pos_dens))
        den_tr = {int(e): (v if v > 1e-12 else fallback) for e, v in den_raw.items()}
        ln_full_f = ln_full_tr.reshape(nt, d)

    r_out = torch.empty((n_g, d), device=dev, dtype=torch.float32)
    b_out = torch.empty((n_g,), device=dev, dtype=torch.float32)
    w_out = torch.empty((n_g, d), device=dev, dtype=torch.float32)
    loss_starts = np.zeros(n_g, dtype=np.float64)
    loss_lasts = np.zeros(n_g, dtype=np.float64)

    for c0 in range(0, n_g, chunk_size):
        c1 = min(c0 + chunk_size, n_g)
        sub_g = groups[c0:c1]
        mc = len(sub_g)
        ia = torch.tensor([p[0] for p in sub_g], dtype=torch.long, device=dev)
        ib = torch.tensor([p[1] for p in sub_g], dtype=torch.long, device=dev)
        is_single = ia == ib

        with torch.no_grad():
            ea = g_t_all[ia].reshape(mc, nt, 1) * w_t.float()[ia, None, :]
            eb = g_t_all[ib].reshape(mc, nt, 1) * w_t.float()[ib, None, :]
            pair_t = ea + (~is_single).float()[:, None, None] * eb
            del ea, eb
            bg_m = full_f[None] - pair_t  # [mc, nt, D]
            d_tgt_m = ln_full_f[None] - F.layer_norm(bg_m, (d,), lw_f, lb_f, ln_eps)
            mu_b = bg_m.mean(dim=-1, keepdim=True)
            c_m = bg_m - mu_b
            vb = c_m.square().mean(dim=-1) + ln_eps  # [mc, nt]
            sb = torch.rsqrt(vb).double()
            vb_64 = vb.double()
            u1_m = lw_f[None, None, :] * c_m  # [mc, nt, D]
            g11 = u1_m.square().sum(dim=-1).double()  # [mc, nt]
            p1 = (u1_m * d_tgt_m).sum(dim=-1).double()  # [mc, nt]
            dtgt_sq = d_tgt_m.square().sum(dim=-1).double()  # [mc, nt]
            del bg_m

            r_init = 0.5 * (r_t.float()[ia] + r_t.float()[ib])
            b_init = 0.5 * (b_t.float()[ia] + b_t.float()[ib])
            g_init = quick_gelu(torch.matmul(h_f[None], r_init[:, :, None]).squeeze(-1) + b_init[:, None])  # [mc, nt]
            w_init = torch.einsum("mn,mnd->md", g_init, pair_t) / g_init.square().sum(dim=1)[:, None].clamp_min(1e-12)
            w_init[is_single] = w_t.float()[ia[is_single]]
            del pair_t, g_init
            if init_noise > 0:
                torch.manual_seed(seed + c0)
                r_init = r_init + torch.randn_like(r_init) * init_noise
                b_init = b_init + torch.randn_like(b_init) * init_noise
                w_init = w_init + torch.randn_like(w_init) * init_noise

        r_s = nn.Parameter(r_init.clone())
        b_s = nn.Parameter(b_init.clone())
        w_s = nn.Parameter(w_init.clone())

        if optimize:
            opt = torch.optim.Adam([r_s, b_s, w_s], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
            # Precompute environment weighting tensor [nt] for exact match to F4's per-env normalized sum
            env_w = torch.zeros(nt, device=dev, dtype=torch.float64)
            inv_nenv = 1.0 / float(len(env_ids))
            for e in env_ids:
                env_w[env_tok_masks[int(e)]] = inv_nenv / den_tr[int(e)]

            for step_i in range(steps):
                opt.zero_grad(set_to_none=True)
                a_s = quick_gelu(torch.matmul(h_f, r_s.T).T + b_s[:, None])  # [mc, nt]
                wc = w_s - w_s.mean(dim=-1, keepdim=True)                    # [mc, D]
                vc = lw_f[None, :] * wc                                      # [mc, D]
                c_dot_w = torch.bmm(c_m, wc[:, :, None]).squeeze(-1)         # [mc, nt]
                g12 = torch.bmm(u1_m, vc[:, :, None]).squeeze(-1)            # [mc, nt]
                p2 = torch.bmm(d_tgt_m, vc[:, :, None]).squeeze(-1)          # [mc, nt]

                a_64 = a_s.double()
                wc_sq_64 = wc.square().sum(dim=-1).double()[:, None]
                g22_64 = vc.square().sum(dim=-1).double()[:, None]
                delta_var = inv_d * (2.0 * a_64 * c_dot_w.double() + a_64.square() * wc_sq_64)
                vb_new = (vb_64 + delta_var).clamp_min(ln_eps * 0.01)
                s_new = torch.rsqrt(vb_new)
                ds = -delta_var * (sb * s_new).square() / (sb + s_new)
                sa = s_new * a_64
                db_sq_tok = ds.square() * g11 + 2.0 * ds * sa * g12.double() + sa.square() * g22_64
                dot_tok = ds * p1 + sa * p2.double()
                tok_err = (db_sq_tok - 2.0 * dot_tok + dtgt_sq).clamp_min(0.0)
                per_g_loss = (tok_err * env_w[None, :]).sum(dim=1)  # [mc]
                if step_i == 0:
                    loss_starts[c0:c1] = per_g_loss.detach().cpu().numpy()
                if step_i == steps - 1:
                    loss_lasts[c0:c1] = per_g_loss.detach().cpu().numpy()
                per_g_loss.sum().backward()
                g_norm_sq = (
                    r_s.grad.square().sum(dim=-1)
                    + b_s.grad.square()
                    + w_s.grad.square().sum(dim=-1)
                )
                g_scale = (5.0 / (g_norm_sq.sqrt() + 1e-6)).clamp_max(1.0)
                r_s.grad.mul_(g_scale[:, None])
                b_s.grad.mul_(g_scale)
                w_s.grad.mul_(g_scale[:, None])
                opt.step()
                sched.step()

        r_out[c0:c1] = r_s.detach()
        b_out[c0:c1] = b_s.detach()
        w_out[c0:c1] = w_s.detach()
        del c_m, u1_m, d_tgt_m, vb_64, sb, g11, p1, dtgt_sq

    return {
        "r": r_out,
        "b": b_out,
        "w": w_out,
        "den_tr": den_tr,
        "loss_start_per_group": loss_starts,
        "loss_last_per_group": loss_lasts,
    }


@torch.no_grad()
def _eval_group_costs_on_partition(
    h_ev: torch.Tensor,         # [S_ev, T, D]
    full_ev: torch.Tensor,      # [S_ev, T, D]
    env_ev: torch.Tensor,       # [S_ev]
    r_t: torch.Tensor,          # [N_t, D]
    b_t: torch.Tensor,          # [N_t]
    w_t: torch.Tensor,          # [N_t, D]
    mask_t: torch.Tensor,       # [2, N_t] bool
    groups: list[tuple[int, int]],
    r_s: torch.Tensor,          # [M, D]
    b_s: torch.Tensor,          # [M]
    w_s: torch.Tensor,          # [M, D]
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
    chunk_size: int = 16,
) -> tuple[np.ndarray, dict]:
    """Evaluates out-of-sample per-group post-LN error normalized by FIXED per-env single-teacher energy."""
    dev = h_ev.device
    s_ev, t_n, d = h_ev.shape
    lw_f, lb_f = ln_weight.float(), ln_bias.float()
    env_l = env_ev.long()
    env_ids = sorted(torch.unique(env_l).tolist())
    ln_full = F.layer_norm(full_ev.float(), (d,), lw_f, lb_f, ln_eps)

    g_t = quick_gelu(torch.einsum("std,nd->nst", h_ev.float(), r_t.float()) + b_t.float()[:, None, None])
    g_t = g_t * mask_t[env_l].T.float()[:, :, None]

    # Fixed per-env single-teacher denominators on val_qry
    den_env = {e: 0.0 for e in env_ids}
    for i0 in range(0, r_t.shape[0], 16):
        i1 = min(i0 + 16, r_t.shape[0])
        ec = g_t[i0:i1, ..., None] * w_t.float()[i0:i1, None, None, :]
        sd = ln_full[None] - F.layer_norm(full_ev.float()[None] - ec, (d,), lw_f, lb_f, ln_eps)
        for e in env_ids:
            den_env[e] += float(sd[:, env_l == e].square().sum().item())

    costs = np.zeros(len(groups), dtype=np.float64)
    for c0 in range(0, len(groups), chunk_size):
        c1 = min(c0 + chunk_size, len(groups))
        sub = groups[c0:c1]
        mc = len(sub)
        ia = torch.tensor([p[0] for p in sub], dtype=torch.long, device=dev)
        ib = torch.tensor([p[1] for p in sub], dtype=torch.long, device=dev)
        second = (ia != ib).float()[:, None, None, None]
        pt = g_t[ia, ..., None] * w_t.float()[ia, None, None, :] + second * g_t[ib, ..., None] * w_t.float()[ib, None, None, :]
        bg = full_ev.float()[None] - pt
        d_tgt = ln_full[None] - F.layer_norm(bg, (d,), lw_f, lb_f, ln_eps)
        gs = quick_gelu(torch.einsum("std,md->mst", h_ev.float(), r_s[c0:c1]) + b_s[c0:c1, None, None])
        es = gs[..., None] * w_s[c0:c1, None, None, :]
        d_hat = ln_effect(bg, es, lw_f, lb_f, ln_eps)
        err = (d_hat - d_tgt).square()
        c_chunk = torch.zeros(mc, device=dev, dtype=torch.float64)
        for e in env_ids:
            c_chunk += err[:, env_l == e].sum(dim=(1, 2, 3)).double() / max(den_env[e], 1e-12)
        costs[c0:c1] = (c_chunk / float(len(env_ids))).cpu().numpy()
    return costs, {str(e): float(v) for e, v in den_env.items()}


def _propose_candidates(
    cost_mat: np.ndarray,
    valid: np.ndarray,
    budget: int,
    k_per: int = 2,
    min_matching: int = 0,
) -> list[tuple[int, int]]:
    """Propose EXACTLY `budget` unique evidenced undirected edges (i < j).

    When `min_matching > 0`, seeds the candidate set with the exact minimum-cost
    disjoint matching of size `min_matching` on `valid` so downstream capacity
    MILP is guaranteed feasible, then expands with degree-capped best-first
    edges (falling back to uncapped edges only if needed to hit `budget`).
    """
    del k_per
    n = cost_mat.shape[0]
    if min_matching > budget:
        raise ValueError(f"min_matching={min_matching} exceeds budget={budget}")
    vu = np.triu(valid & np.isfinite(cost_mat), 1)
    ti, tj = np.where(vu)
    if len(ti) < budget:
        raise RuntimeError(f"Only {len(ti)} valid edges available for budget={budget}")
    chosen: set[tuple[int, int]] = set()
    deg = np.zeros(n, dtype=np.int64)
    if min_matching > 0:
        seed_groups = _capacity_match(cost_mat, valid, n - min_matching)
        for i, j in seed_groups:
            if i != j:
                a, b = (int(i), int(j)) if i < j else (int(j), int(i))
                chosen.add((a, b))
                deg[a] += 1
                deg[b] += 1
        assert len(chosen) == min_matching
    if len(chosen) < budget:
        order = np.lexsort((tj, ti, cost_mat[ti, tj]))
        max_deg = max(4, int(math.ceil(2.0 * budget / max(n, 1))) + 2)
        for idx in order:
            e = (int(ti[idx]), int(tj[idx]))
            if e in chosen:
                continue
            if deg[e[0]] < max_deg and deg[e[1]] < max_deg:
                chosen.add(e)
                deg[e[0]] += 1
                deg[e[1]] += 1
                if len(chosen) == budget:
                    break
        if len(chosen) < budget:
            for idx in order:
                e = (int(ti[idx]), int(tj[idx]))
                if e not in chosen:
                    chosen.add(e)
                    deg[e[0]] += 1
                    deg[e[1]] += 1
                    if len(chosen) == budget:
                        break
    assert len(chosen) == budget
    return sorted(chosen)


def _propose_hybrid_candidates(
    cost_a: np.ndarray,
    cost_b: np.ndarray,
    valid: np.ndarray,
    budget: int,
    min_matching: int = 0,
) -> list[tuple[int, int]]:
    ba = budget // 2
    bb = budget - ba
    ea = _propose_candidates(cost_a, valid, ba, min_matching=min(min_matching, ba))
    rem_valid = valid.copy()
    for i, j in ea:
        rem_valid[i, j] = rem_valid[j, i] = False
    try:
        eb = _propose_candidates(cost_b, rem_valid, bb, min_matching=min(min_matching, bb))
    except RuntimeError as exc:
        if "infeasible" not in str(exc).lower():
            raise
        eb = _propose_candidates(cost_b, rem_valid, bb, min_matching=0)
    out = sorted(set(ea) | set(eb))
    assert len(out) == budget
    return out


def _capacity_match(cost: np.ndarray, valid: np.ndarray, n_students: int) -> list[tuple[int, int]]:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix, vstack

    n = len(cost)
    need = n - n_students
    if not (0 <= need <= n // 2):
        raise ValueError(f"require ceil(N/2) <= K <= N, got N={n}, K={n_students}")
    if need == 0:
        return [(i, i) for i in range(n)]
    a, b = np.where(np.triu(valid & np.isfinite(cost), 1))
    if len(a) < need:
        raise RuntimeError(f"infeasible: only {len(a)} legal edges for need={need} merges")
    m = len(a)
    incidence = coo_matrix((np.ones(2 * m), (np.r_[a, b], np.tile(np.arange(m), 2))), shape=(n, m))
    all_rows = vstack([incidence, np.ones((1, m))], format="csr")
    res = milp(
        cost[a, b].astype(np.float64),
        integrality=np.ones(m),
        bounds=Bounds(np.zeros(m), np.ones(m)),
        constraints=LinearConstraint(all_rows, np.r_[np.zeros(n), need], np.r_[np.ones(n), need]),
        options={"time_limit": 60.0},
    )
    if res.x is None or not (res.success or res.status == 1):
        raise RuntimeError(f"budget infeasible or MILP failed: {res.message}")
    groups = [(int(i), int(j)) for i, j in zip(a[res.x > 0.5], b[res.x > 0.5])]
    used = {x for g in groups for x in g}
    assert len(groups) == need and len(used) == 2 * need
    groups += [(i, i) for i in range(n) if i not in used]
    assert len(groups) == n_students
    return groups


class ExpertTailEvaluator:
    """Frozen post-B10 CLIP ViT-B/16 tail evaluator (layers[10], layers[11], post_LN, proj, zero-shot head)."""

    def __init__(self, args, data: NativeData, device: torch.device) -> None:
        from ..common.model_io import UnifiedCLIPClassifier, get_vision_encoder_layers, load_frozen_base_bundle, load_hf_task_splits
        from ..config import native_mlp_default_config
        from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary

        cfg = native_mlp_default_config(work_dir=args.work_dir)
        cfg.stage2.dictionary_ckpt = str(data.provenance["dictionary_ckpt"])
        tasks = list(data.provenance["tasks"])
        bundle = load_frozen_base_bundle(cfg, tasks, device=device)
        dictionary = ProgressiveSharedDictionary.load_checkpoint(data.provenance["dictionary_ckpt"], map_location=device)
        dictionary = dictionary.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
        self.device = device
        self.tasks = tasks
        self.proj = bundle.visual_projection_weight.detach().float().to(device)
        self.logit_scale = float(bundle.logit_scale)
        self.heads = {t: F.normalize(bundle.heads[t].detach().float().to(device), p=2, dim=-1) for t in tasks}
        self.tails = {}
        self.post_lns = {}
        self.oracle = []

        # Map physical_image_records in test_qry to ground-truth labels
        recs = data.provenance["physical_image_records"]
        offset = sum(len(recs[s]) for s in ("train", "val_ctx", "val_qry", "test_ctx"))
        test_qry_recs = recs["test_qry"]
        self.test_qry_labels = {}
        self.test_qry_pixels_check = {}
        ds_cache = {}
        for t in tasks:
            _, test_ds, _ = load_hf_task_splits(t, cfg, bundle.image_processor)
            ds_cache[t] = test_ds
        for local_i, (t, split_name, ds_idx) in enumerate(test_qry_recs):
            assert split_name == "test"
            self.test_qry_labels[offset + local_i] = int(ds_cache[t][int(ds_idx)][1])

        base_v = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
        p_tq = data.parts["test_qry"]
        for env_id, task in enumerate(tasks):
            with dictionary.bind_to_vision_model(base_v, task) as expert:
                expert.eval()
                layers = get_vision_encoder_layers(expert)
                self.tails[env_id] = nn.ModuleList([copy.deepcopy(layers[i]).eval().requires_grad_(False) for i in range(args.layer, len(layers))])
                self.post_lns[env_id] = copy.deepcopy(expert.vision_model.post_layernorm).eval().requires_grad_(False)
                # Verify tail parity against full UnifiedCLIPClassifier on 4 in-domain test_qry images
                clf = UnifiedCLIPClassifier(expert, bundle.visual_projection_weight, bundle.heads[task], bundle.logit_scale).to(device).eval()
                rows = np.flatnonzero(p_tq.env == env_id)
                id_rows = [int(r) for r in rows if test_qry_recs[int(p_tq.image[r]) - offset][0] == task][:4]
                max_diff = 0.0
                for r in id_rows:
                    pid = int(p_tq.image[r])
                    _, _, ds_idx = test_qry_recs[pid - offset]
                    px = ds_cache[task][int(ds_idx)][0].unsqueeze(0).to(device)
                    with torch.no_grad():
                        full_logits = clf(px)
                        tail_logits = self.logits_from_b10(env_id, p_tq.full[r : r + 1].to(device))
                        max_diff = max(max_diff, float((full_logits - tail_logits).abs().max().item()))
                assert max_diff < 1e-4, f"Tail oracle mismatch for {task}: {max_diff}"
                self.oracle.append({"task": task, "n_images": len(id_rows), "max_logit_abs_diff": max_diff})
        del bundle, dictionary, base_v, ds_cache
        if device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def logits_from_b10(self, env_id: int, post_b10_states: torch.Tensor) -> torch.Tensor:
        out = []
        head = self.heads[self.tasks[env_id]]
        for x in post_b10_states.float().split(1):
            for layer in self.tails[env_id]:
                x = layer(x, None, None)[0]
            pooled = self.post_lns[env_id](x[:, 0, :])
            emb = F.normalize(F.linear(pooled, self.proj), p=2, dim=-1)
            out.append(self.logit_scale * F.linear(emb, head))
        return torch.cat(out, dim=0)


@torch.no_grad()
def _eval_assembly_on_test_qry(
    tail: ExpertTailEvaluator,
    h_ev: torch.Tensor,
    full_ev: torch.Tensor,
    env_ev: torch.Tensor,
    img_ids_ev: np.ndarray,
    r_t: torch.Tensor,
    b_t: torch.Tensor,
    w_t: torch.Tensor,
    mask_t: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
    r_s: torch.Tensor | None,
    b_s: torch.Tensor | None,
    w_s: torch.Tensor | None,
    teacher_logits_by_env: dict[int, torch.Tensor],
) -> dict:
    s_ev, t_n, d = h_ev.shape
    lw_f, lb_f = ln_weight.float(), ln_bias.float()
    env_l = env_ev.long()
    pool_t = torch.zeros_like(full_ev, dtype=torch.float32)
    for i0 in range(0, r_t.shape[0], 16):
        i1 = min(i0 + 16, r_t.shape[0])
        g = quick_gelu(torch.einsum("std,nd->nst", h_ev.float(), r_t.float()[i0:i1]) + b_t.float()[i0:i1, None, None])
        g = g * mask_t[env_l, i0:i1].T.float()[:, :, None]
        pool_t += torch.einsum("nst,nd->std", g, w_t.float()[i0:i1])
    bg_pool = full_ev.float() - pool_t
    if r_s is not None and r_s.shape[0] > 0:
        pool_s = torch.zeros_like(full_ev, dtype=torch.float32)
        for i0 in range(0, r_s.shape[0], 16):
            i1 = min(i0 + 16, r_s.shape[0])
            g = quick_gelu(torch.einsum("std,nd->nst", h_ev.float(), r_s.float()[i0:i1]) + b_s.float()[i0:i1, None, None])
            pool_s += torch.einsum("nst,nd->std", g, w_s.float()[i0:i1])
    else:
        pool_s = torch.zeros_like(full_ev, dtype=torch.float32)
    new_full = bg_pool + pool_s
    d_true = F.layer_norm(full_ev.float(), (d,), lw_f, lb_f, ln_eps) - F.layer_norm(bg_pool, (d,), lw_f, lb_f, ln_eps)
    d_hat = F.layer_norm(new_full, (d,), lw_f, lb_f, ln_eps) - F.layer_norm(bg_pool, (d,), lw_f, lb_f, ln_eps)

    by_env = {}
    for e in (0, 1):
        m = env_l == e
        rows_e = np.flatnonzero(m.cpu().numpy())
        num = float((d_hat[m] - d_true[m]).square().sum().item())
        den = float(d_true[m].square().sum().item())
        rel = num / max(den, 1e-12)
        cos = float(F.cosine_similarity(d_hat[m].flatten(0)[None], d_true[m].flatten(0)[None], dim=-1, eps=1e-8).item())
        logits_s = tail.logits_from_b10(e, new_full[m])
        logits_t = teacher_logits_by_env[e]
        y_true = torch.tensor([tail.test_qry_labels[int(img_ids_ev[r])] for r in rows_e], dtype=torch.long, device=logits_s.device)
        acc_s = float((logits_s.argmax(dim=-1) == y_true).float().mean().item())
        acc_t = float((logits_t.argmax(dim=-1) == y_true).float().mean().item())
        agree = float((logits_s.argmax(dim=-1) == logits_t.argmax(dim=-1)).float().mean().item())
        kl = float(F.kl_div(F.log_softmax(logits_s, dim=-1), F.softmax(logits_t, dim=-1), reduction="batchmean").item())
        by_env[str(e)] = {
            "task": tail.tasks[e],
            "joint_rel_err": round(rel, 6),
            "functional_retention": round(1.0 - rel, 6),
            "joint_cos": round(cos, 6),
            "teacher_energy": round(den, 4),
            "top1_acc": round(acc_s, 6),
            "teacher_top1_acc": round(acc_t, 6),
            "acc_drop_vs_teacher": round(acc_s - acc_t, 6),
            "teacher_top1_agreement": round(agree, 6),
            "kl_to_teacher": round(kl, 6),
        }
    rels = [by_env[str(e)]["joint_rel_err"] for e in (0, 1)]
    return {
        "pool_joint_macro_env_rel_err": round(float(np.mean(rels)), 6),
        "worst_task_rel_err": round(float(np.max(rels)), 6),
        "mean_acc_drop_vs_teacher": round(float(np.mean([by_env[str(e)]["acc_drop_vs_teacher"] for e in (0, 1)])), 6),
        "by_environment": by_env,
    }


def _run_one_marginal_pool(
    pool_name: str,
    data: NativeData,
    tail: ExpertTailEvaluator,
    h_tr: torch.Tensor, f_tr: torch.Tensor, e_tr: torch.Tensor,
    h_va: torch.Tensor, f_va: torch.Tensor, e_va: torch.Tensor,
    h_ev: torch.Tensor, f_ev: torch.Tensor, e_ev: torch.Tensor, img_ev: np.ndarray,
    g_sub: np.ndarray,
    kinds_sub: np.ndarray,
    sim_tr_sub: np.ndarray,
    sim_0_sub: np.ndarray,
    df_ctx_sub: np.ndarray,
    valid_ctx_sub: np.ndarray,
    n_students: int,
    budget: int,
    include_dfunc_ref: bool,
    seed: int,
) -> dict:
    t0 = time.time()
    n_t = len(g_sub)
    rng = np.random.default_rng(seed)
    ix = torch.as_tensor(g_sub, device=data.device)
    r_t, b_t, w_t = data.r[ix], data.b[ix], data.w[ix]
    mask_t = torch.as_tensor(data.membership[:, g_sub], dtype=torch.bool, device=data.device)

    # Rank-1 lower bound computed strictly on train_ctx
    rc = _native_rank1_cost(h_tr, e_tr, r_t, b_t, w_t, mask_t)
    # Candidate proposals STRICTLY from test_ctx / train_ctx (never val_qry or test_qry!)
    rand_mat = rng.random((n_t, n_t))
    rand_mat = 0.5 * (rand_mat + rand_mat.T)
    np.fill_diagonal(rand_mat, 1e9)
    cost_tr_z = 1.0 - sim_tr_sub
    cost_0_z = 1.0 - sim_0_sub

    need = n_t - n_students
    arm_cands = {
        "rank1_only": _propose_candidates(rc, valid_ctx_sub, budget, min_matching=need),
        "rank1_plus_trained_z": _propose_hybrid_candidates(rc, cost_tr_z, valid_ctx_sub, budget, min_matching=need),
        "rank1_plus_step0_z": _propose_hybrid_candidates(rc, cost_0_z, valid_ctx_sub, budget, min_matching=need),
        "rank1_plus_random": _propose_hybrid_candidates(rc, rand_mat, valid_ctx_sub, budget, min_matching=need),
        "trained_z_only": _propose_candidates(cost_tr_z, valid_ctx_sub, budget, min_matching=need),
        "step0_z_only": _propose_candidates(cost_0_z, valid_ctx_sub, budget, min_matching=need),
    }
    if include_dfunc_ref:
        arm_cands["rank1_plus_dfunc_ctx_ref"] = _propose_hybrid_candidates(rc, df_ctx_sub, valid_ctx_sub, budget, min_matching=need)

    union_pairs = sorted({e for el in arm_cands.values() for e in el})
    singletons = [(i, i) for i in range(n_t)]
    all_groups = singletons + union_pairs
    g2idx = {g: idx for idx, g in enumerate(all_groups)}
    print(f"  [{pool_name}] N={n_t}->K={n_students} budget={budget}/arm | union_pairs={len(union_pairs)} + {n_t} singletons = {len(all_groups)} exact fits", flush=True)

    # Fit EVERY singleton and unique candidate pair ONCE on train_ctx
    fit = _fit_student_groups_rank1(
        h_tr, f_tr, e_tr, r_t, b_t, w_t, mask_t, all_groups,
        data.ln_weight, data.ln_bias, data.ln_eps,
        steps=400, lr=1e-3, chunk_size=24, seed=seed, optimize=True,
    )
    # Out-of-sample singleton/pair costs strictly on disjoint val_qry!
    val_costs, val_dens = _eval_group_costs_on_partition(
        h_va, f_va, e_va, r_t, b_t, w_t, mask_t, all_groups,
        fit["r"], fit["b"], fit["w"], data.ln_weight, data.ln_bias, data.ln_eps, chunk_size=16,
    )
    c_single = val_costs[:n_t]
    delta_c = np.full((n_t, n_t), np.inf, dtype=np.float64)
    pair_c_map = {}
    for p_idx, (i, j) in enumerate(union_pairs):
        cij = float(val_costs[n_t + p_idx])
        dc = cij - float(c_single[i]) - float(c_single[j])
        delta_c[i, j] = delta_c[j, i] = dc
        pair_c_map[(i, j)] = (cij, dc)

    # Teacher logits cached once per environment on test_qry
    teacher_logits = {e: tail.logits_from_b10(e, f_ev[e_ev == e]) for e in (0, 1)}

    # Reference baselines: zeroed pool & uncompressed N unmasked singletons
    zeroed_res = _eval_assembly_on_test_qry(
        tail, h_ev, f_ev, e_ev, img_ev, r_t, b_t, w_t, mask_t,
        data.ln_weight, data.ln_bias, data.ln_eps, None, None, None, teacher_logits,
    )
    uncomp_res = _eval_assembly_on_test_qry(
        tail, h_ev, f_ev, e_ev, img_ev, r_t, b_t, w_t, mask_t,
        data.ln_weight, data.ln_bias, data.ln_eps,
        fit["r"][:n_t], fit["b"][:n_t], fit["w"][:n_t], teacher_logits,
    )

    arm_results = {}
    # 1. All marginal-cost arms
    for aname, cand_list in arm_cands.items():
        v_arm = np.zeros((n_t, n_t), dtype=bool)
        for i, j in cand_list:
            v_arm[i, j] = v_arm[j, i] = True
        groups = _capacity_match(delta_c, v_arm, n_students)
        sel_idx = torch.tensor([g2idx[g] for g in groups], dtype=torch.long, device=data.device)
        ev_res = _eval_assembly_on_test_qry(
            tail, h_ev, f_ev, e_ev, img_ev, r_t, b_t, w_t, mask_t,
            data.ln_weight, data.ln_bias, data.ln_eps,
            fit["r"][sel_idx], fit["b"][sel_idx], fit["w"][sel_idx], teacher_logits,
        )
        merges = [g for g in groups if g[0] != g[1]]
        dc_vals = [float(delta_c[i, j]) for i, j in merges]
        ev_res.update({
            "n_students": int(len(groups)),
            "n_merges": int(len(merges)),
            "n_singletons": int(len(groups) - len(merges)),
            "n_candidates": int(len(cand_list)),
            "n_cross_private_merges": int(sum(bool(kinds_sub[i] != kinds_sub[j]) for i, j in merges)),
            "n_negative_marginal_merges": int(sum(v < 0 for v in dc_vals)),
            "marginal_cost_sum": round(float(np.sum(dc_vals)), 6),
            "marginal_cost_mean": round(float(np.mean(dc_vals)), 6) if dc_vals else 0.0,
            "val_selected_cost_sum": round(float(sum(val_costs[g2idx[g]] for g in groups)), 6),
            "candidate_neg_marginal_count": int(sum(pair_c_map[e][1] < 0 for e in cand_list)),
            "candidate_best16_marginal_mean": round(float(np.mean(sorted(pair_c_map[e][1] for e in cand_list)[: min(16, len(cand_list))])), 6),
        })
        arm_results[aname] = ev_res
        print(
            f"    [{pool_name}] {aname:26s} | macro={ev_res['pool_joint_macro_env_rel_err']:.4f} "
            f"Cars={ev_res['by_environment']['0']['joint_rel_err']:.4f}(acc {ev_res['by_environment']['0']['top1_acc']:.3f}/{ev_res['by_environment']['0']['teacher_top1_acc']:.3f}) "
            f"MNIST={ev_res['by_environment']['1']['joint_rel_err']:.4f}(acc {ev_res['by_environment']['1']['top1_acc']:.3f}/{ev_res['by_environment']['1']['teacher_top1_acc']:.3f}) "
            f"cross={ev_res['n_cross_private_merges']:2d} neg_dC={ev_res['n_negative_marginal_merges']:2d}",
            flush=True,
        )

    # 2. Ablation: naive_rank1_no_marginal (picks merges strictly by rank-1 floor inside rank1_only candidates!)
    v_r1 = np.zeros((n_t, n_t), dtype=bool)
    for i, j in arm_cands["rank1_only"]:
        v_r1[i, j] = v_r1[j, i] = True
    groups_naive = _capacity_match(rc, v_r1, n_students)
    sel_naive = torch.tensor([g2idx[g] for g in groups_naive], dtype=torch.long, device=data.device)
    naive_res = _eval_assembly_on_test_qry(
        tail, h_ev, f_ev, e_ev, img_ev, r_t, b_t, w_t, mask_t,
        data.ln_weight, data.ln_bias, data.ln_eps,
        fit["r"][sel_naive], fit["b"][sel_naive], fit["w"][sel_naive], teacher_logits,
    )
    merges_n = [g for g in groups_naive if g[0] != g[1]]
    naive_res.update({
        "n_students": int(len(groups_naive)),
        "n_merges": int(len(merges_n)),
        "n_singletons": int(len(groups_naive) - len(merges_n)),
        "n_candidates": int(len(arm_cands["rank1_only"])),
        "n_cross_private_merges": int(sum(bool(kinds_sub[i] != kinds_sub[j]) for i, j in merges_n)),
        "n_negative_marginal_merges": int(sum(float(delta_c[i, j]) < 0 for i, j in merges_n)),
        "marginal_cost_sum": round(float(sum(float(delta_c[i, j]) for i, j in merges_n)), 6),
    })
    arm_results["naive_rank1_no_marginal"] = naive_res
    print(
        f"    [{pool_name}] {'naive_rank1_no_marginal':26s} | macro={naive_res['pool_joint_macro_env_rel_err']:.4f} "
        f"Cars={naive_res['by_environment']['0']['joint_rel_err']:.4f} MNIST={naive_res['by_environment']['1']['joint_rel_err']:.4f} "
        f"cross={naive_res['n_cross_private_merges']:2d} neg_dC={naive_res['n_negative_marginal_merges']:2d}",
        flush=True,
    )

    return {
        "n_teachers": int(n_t),
        "n_students": int(n_students),
        "budget_per_arm": int(budget),
        "n_unique_candidate_pairs_fitted": int(len(union_pairs)),
        "val_singleton_cost_summary": {
            "mean": round(float(c_single.mean()), 6),
            "median": round(float(np.median(c_single)), 6),
            "max": round(float(c_single.max()), 6),
            "sum": round(float(c_single.sum()), 6),
        },
        "val_fixed_single_denominators": val_dens,
        "zeroed_pool_baseline": zeroed_res,
        "uncompressed_unmasked_singletons": uncomp_res,
        "results": arm_results,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_marginal_cost_fusion_suite(
    data: NativeData,
    gpu_parts: dict,
    tail: ExpertTailEvaluator,
    atoms_unseen: np.ndarray,
    sim_tr: np.ndarray,
    sim_0: np.ndarray,
    df_ctx: dict,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    kinds = data.kind[atoms_unseen]
    ic = rng.permutation(np.flatnonzero(kinds == 1))
    im = rng.permutation(np.flatnonzero(kinds == 2))
    if min(len(ic), len(im)) < 96:
        raise ValueError(f"need >=96 held-out private atoms per expert, got Cars={len(ic)}, MNIST={len(im)}")

    records = [r for rs in data.provenance["physical_image_records"].values() for r in rs]
    task_names = data.provenance["tasks"]
    image_env = np.asarray([task_names.index(r[0]) for r in records])

    def _in_domain_rows(part: Partition, per_env: int):
        out = []
        for e in (0, 1):
            ev = np.flatnonzero((part.env == e) & (image_env[part.image] == e))
            if len(ev) < per_env:
                raise ValueError(f"insufficient in-domain images for env {e}: {len(ev)} < {per_env}")
            out.extend(rng.choice(ev, per_env, replace=False).tolist())
        return np.sort(np.asarray(out, dtype=np.int64))

    p_tr, p_va, p_ev = data.parts["train_ctx"], data.parts["val_qry"], data.parts["test_qry"]
    tr_r = _in_domain_rows(p_tr, 32)
    va_r = _in_domain_rows(p_va, 32)
    ev_r = _in_domain_rows(p_ev, 64)
    # Assert strict physical-image disjointness across fit / marginal-cost / blind-eval
    s_tr_img, s_va_img, s_ev_img = set(p_tr.image[tr_r].tolist()), set(p_va.image[va_r].tolist()), set(p_ev.image[ev_r].tolist())
    assert not (s_tr_img & s_va_img) and not (s_tr_img & s_ev_img) and not (s_va_img & s_ev_img)

    def _sel(part, gp, rows):
        ix = torch.as_tensor(rows, device=data.device)
        return gp[0].index_select(0, ix), gp[1].index_select(0, ix), torch.as_tensor(part.env[rows], device=data.device)

    h_tr, f_tr, e_tr = _sel(p_tr, gpu_parts["train_ctx"], tr_r)
    h_va, f_va, e_va = _sel(p_va, gpu_parts["val_qry"], va_r)
    h_ev, f_ev, e_ev = _sel(p_ev, gpu_parts["test_qry"], ev_r)
    img_ev = p_ev.image[ev_r]

    suite = {}
    # Suite A: 2 disjoint 48 -> 32 pools (B=120 candidates/arm)
    for pool in range(2):
        sub = np.r_[ic[pool * 24 : (pool + 1) * 24], im[pool * 24 : (pool + 1) * 24]]
        ix_m = np.ix_(sub, sub)
        suite[f"mixed_pool_{pool}_48to32"] = _run_one_marginal_pool(
            f"pool{pool}_48to32", data, tail,
            h_tr, f_tr, e_tr, h_va, f_va, e_va, h_ev, f_ev, e_ev, img_ev,
            atoms_unseen[sub], kinds[sub], sim_tr[ix_m], sim_0[ix_m],
            df_ctx["d_func"][ix_m], df_ctx["valid_bidir"][ix_m],
            n_students=32, budget=120, include_dfunc_ref=True, seed=seed + pool,
        )

    # Suite B: Macro 192 -> 128 sub-dictionary fusion (B=480 candidates/arm)
    sub_m = np.r_[ic[:96], im[:96]]
    ix_big = np.ix_(sub_m, sub_m)
    suite["macro_192to128"] = _run_one_marginal_pool(
        "macro_192to128", data, tail,
        h_tr, f_tr, e_tr, h_va, f_va, e_va, h_ev, f_ev, e_ev, img_ev,
        atoms_unseen[sub_m], kinds[sub_m], sim_tr[ix_big], sim_0[ix_big],
        df_ctx["d_func"][ix_big], df_ctx["valid_bidir"][ix_big],
        n_students=128, budget=480, include_dfunc_ref=False, seed=seed + 10,
    )
    return suite


# ---------------------------------------------------------------------------
# 5. Self-Test
# ---------------------------------------------------------------------------
def _run_distillation_positive_controls(device: torch.device) -> dict:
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

    def _chk(name, e_tr_arg, e_ev_arg, rt, bt, wt, msk, noise=0.0, sd=1):
        fit = _fit_student_groups_rank1(h_tr, full_tr, e_tr_arg, rt, bt, wt, msk, [(0, 1)], lw, lb, 1e-5, steps=400, lr=1e-3, init_noise=noise, seed=sd)
        costs, _ = _eval_group_costs_on_partition(h_ev, full_ev, e_ev_arg, rt, bt, wt, msk, [(0, 1)], fit["r"], fit["b"], fit["w"], lw, lb, 1e-5)
        val = float(costs[0])
        assert val < 0.01, f"{name} failed: {val}"
        return {"val_cost": round(val, 6), "loss_start": round(float(fit["loss_start_per_group"][0]), 6), "loss_last": round(float(fit["loss_last_per_group"][0]), 6)}

    out = {
        "pc1_intra_dup": _chk("pc1", torch.zeros_like(env_tr), torch.zeros_like(env_ev), torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w0, w0]), torch.ones((2, 2), dtype=torch.bool, device=device), 0.0, 1),
        "pc2_cross_homologous_masked": _chk("pc2", env_tr, env_ev, torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w0, w0]), torch.tensor([[True, False], [False, True]], device=device), 0.0, 2),
        "pc3_same_read_orth_write": _chk("pc3", torch.zeros_like(env_tr), torch.zeros_like(env_ev), torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w_orth, w_orth2]), torch.ones((2, 2), dtype=torch.bool, device=device), 0.0, 3),
        "pc4_noisy_optimizer_recovery": _chk("pc4", env_tr, env_ev, torch.stack([r0, r0]), torch.stack([b0, b0]), torch.stack([w0, w0]), torch.tensor([[True, False], [False, True]], device=device), 0.02, 4),
    }

    # PC5: Marginal cost Delta C_ij = C_ij - C_i - C_j must select the cross-expert homologous twin!
    r1 = F.normalize(torch.randn(d, device=device), dim=0) * 0.5
    w1 = F.normalize(torch.randn(d, device=device), dim=0) * 0.3
    r2 = F.normalize(torch.randn(d, device=device), dim=0) * 0.5
    w2 = F.normalize(torch.randn(d, device=device), dim=0) * 0.3
    rt5 = torch.stack([r0, r0, r1, r2])
    bt5 = torch.stack([b0, b0, b0, b0])
    wt5 = torch.stack([w0, w0, w1, w2])
    mk5 = torch.tensor([[True, False, True, False], [False, True, False, True]], device=device)
    g5 = [(i, i) for i in range(4)] + [(i, j) for i in range(4) for j in range(i + 1, 4)]
    fit5 = _fit_student_groups_rank1(h_tr, full_tr, env_tr, rt5, bt5, wt5, mk5, g5, lw, lb, 1e-5, steps=250, lr=1e-3, seed=5)
    c5, _ = _eval_group_costs_on_partition(h_ev, full_ev, env_ev, rt5, bt5, wt5, mk5, g5, fit5["r"], fit5["b"], fit5["w"], lw, lb, 1e-5)
    dc5 = np.full((4, 4), np.inf, dtype=np.float64)
    for k, (i, j) in enumerate(g5[4:]):
        dc5[i, j] = dc5[j, i] = float(c5[4 + k] - c5[i] - c5[j])
    chosen5 = _capacity_match(dc5, ~np.eye(4, dtype=bool), 3)
    assert (0, 1) in chosen5 and dc5[0, 1] < -0.05, f"PC5 failed: dc01={dc5[0,1]}, chosen={chosen5}"
    out["pc5_marginal_cost_cross_twin"] = {"c0": round(float(c5[0]), 4), "c1": round(float(c5[1]), 4), "c01": round(float(c5[4]), 4), "delta_c01": round(float(dc5[0, 1]), 4), "chosen": chosen5}
    return out


def run_selftest() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, t, k_n, s_n = 768, 197, 16, 4

    # 1. Encoder invariants
    enc = DirectFunctionEncoder(d_model=d, tokens=t).to(dev).eval()
    h1 = torch.randn(2, 4, t, d, device=dev)
    b1 = torch.randn(2, 4, t, d, device=dev)
    z0a = enc(Observation(h1, b1, torch.zeros_like(h1)))
    z0b = enc(Observation(h1 * 7.0 + 3.0, b1 * 5.0 - 2.0, torch.zeros_like(h1)))
    zero_max = float(max(z0a.abs().max().item(), z0b.abs().max().item()))
    assert zero_max == 0.0

    dl = torch.randn(4, 4, t, d, device=dev) * 0.03
    h_b = torch.randn(4, 4, t, d, device=dev)
    b_b = torch.randn(4, 4, t, d, device=dev)
    bi_err = float((enc(Observation(h_b[:2], b_b[:2], dl[:2]))[:1] - enc(Observation(h_b[:1], b_b[:1], dl[:1]))).abs().max().item())
    assert bi_err < 1e-5

    # 2. Alignment loss scale invariance + random vs aligned test
    enc.train()
    z1 = enc(Observation(h_b, b_b, dl))
    z2 = enc(Observation(h_b, b_b, dl + torch.randn_like(dl) * 0.005))
    zj = F.normalize(0.5 * (z1 + z2), p=2, dim=-1, eps=1e-8)
    v_f = ~np.eye(4, dtype=bool)
    q_f = np.array([[0.0, 0.03, -0.01, 0.005], [0.03, 0.0, 0.002, -0.008], [-0.01, 0.002, 0.0, 0.02], [0.005, -0.008, 0.02, 0.0]], dtype=np.float32)
    w_f = _evidence_pair_weights(v_f, q_mat=q_f)
    loss_a, _ = _relation_alignment_loss_torch(zj, w_f, q_f)
    loss_b, _ = _relation_alignment_loss_torch(zj, w_f, q_f * 0.2)
    scale_inv_err = float((loss_a - loss_b).abs().item())
    assert scale_inv_err < 1e-6, f"alignment scale invariance violated: {scale_inv_err}"
    loss_a.backward()
    gn = math.sqrt(sum(float(p.grad.square().sum().item()) for p in enc.parameters() if p.grad is not None))
    assert gn > 0

    # Random S^63 vs aligned check
    zr = F.normalize(torch.randn(128, 64, device=dev), p=2, dim=-1)
    v128 = ~np.eye(128, dtype=bool)
    q128 = ((zr @ zr.T).cpu().numpy() * 0.02).astype(np.float32)
    np.fill_diagonal(q128, 0.0)
    w128 = _evidence_pair_weights(v128, q_mat=q128)
    l_aligned, _ = _relation_alignment_loss_torch(zr, w128, q128)
    l_rand, _ = _relation_alignment_loss_torch(F.normalize(torch.randn(128, 64, device=dev), p=2, dim=-1), w128, q128)
    assert float(l_aligned) < 0.01 and float(l_rand) > 0.85

    # 3. Fast exact rank-1 optimizer vs explicit F.layer_norm over 20 Adam steps
    torch.manual_seed(11)
    hs = torch.randn(8, 12, 32, device=dev)
    fs = torch.randn(8, 12, 32, device=dev)
    es = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=dev)
    lwt = torch.randn(32, device=dev) * 0.2 + 1.0
    lbt = torch.randn(32, device=dev) * 0.1
    rt = torch.randn(3, 32, device=dev) * 0.2
    bt = torch.randn(3, device=dev) * 0.1
    wt = torch.randn(3, 32, device=dev) * 0.2
    mt = torch.tensor([[True, True, False], [False, True, True]], device=dev)
    fast = _fit_student_groups_rank1(hs, fs, es, rt, bt, wt, mt, [(0, 2)], lwt, lbt, 1e-5, steps=20, lr=1e-3, seed=0)
    # Explicit reference
    with torch.no_grad():
        g0 = quick_gelu(torch.einsum("std,nd->nst", hs, rt) + bt[:, None, None]) * mt[es].T.float()[:, :, None]
        et = g0[..., None] * wt[:, None, None, :]
        ln_f = F.layer_norm(fs, (32,), lwt, lbt, 1e-5)
        sd_e = ln_f[None] - F.layer_norm(fs[None] - et, (32,), lwt, lbt, 1e-5)
        den_e = {e: sd_e[:, es == e].square().sum() for e in (0, 1)}
        pt = et[0] + et[2]
        bg = fs - pt
        dt = ln_f - F.layer_norm(bg, (32,), lwt, lbt, 1e-5)
        ri = (0.5 * (rt[0] + rt[2])).clone()
        bi = (0.5 * (bt[0] + bt[2])).clone()
        gi = quick_gelu(torch.einsum("std,d->st", hs, ri) + bi)
        wi = (gi[..., None] * pt).sum((0, 1)) / gi.square().sum().clamp_min(1e-12)
    rp, bp, wp = nn.Parameter(ri), nn.Parameter(bi), nn.Parameter(wi)
    op = torch.optim.Adam([rp, bp, wp], lr=1e-3)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, T_max=20, eta_min=5e-5)
    for st in range(20):
        op.zero_grad(set_to_none=True)
        gs = quick_gelu(torch.einsum("std,d->st", hs, rp) + bp)
        dh = ln_effect(bg, gs[..., None] * wp[None, None, :], lwt, lbt, 1e-5)
        er = (dh - dt).square()
        ls = torch.stack([er[es == e].sum() / den_e[e] for e in (0, 1)]).mean()
        if st == 19:
            l_ref = float(ls.detach())
        ls.backward()
        torch.nn.utils.clip_grad_norm_([rp, bp, wp], 5.0)
        op.step()
        sc.step()
    opt_loss_diff = abs(float(fast["loss_last_per_group"][0]) - l_ref)
    opt_param_diff = float(max((fast["r"][0] - rp).abs().max().item(), (fast["b"][0] - bp).abs().max().item(), (fast["w"][0] - wp).abs().max().item()))
    assert opt_loss_diff < 1e-5 and opt_param_diff < 1e-4, f"fast opt mismatch: l={opt_loss_diff}, p={opt_param_diff}"

    # 4. Positive controls (incl. PC5 marginal cost!), chunk invariance & hub-star trap check
    pcs = _run_distillation_positive_controls(dev)
    c1_fit = _fit_student_groups_rank1(hs, fs, es, rt, bt, wt, mt, [(0, 1), (0, 2), (1, 2)], lwt, lbt, 1e-5, steps=10, lr=1e-3, chunk_size=1, seed=0)
    c3_fit = _fit_student_groups_rank1(hs, fs, es, rt, bt, wt, mt, [(0, 1), (0, 2), (1, 2)], lwt, lbt, 1e-5, steps=10, lr=1e-3, chunk_size=3, seed=0)
    chunk_inv_diff = float(max(
        (c1_fit["r"] - c3_fit["r"]).abs().max().item(),
        (c1_fit["b"] - c3_fit["b"]).abs().max().item(),
        (c1_fit["w"] - c3_fit["w"]).abs().max().item(),
    ))
    assert chunk_inv_diff < 1e-5, f"chunk_size invariance violated: {chunk_inv_diff}"

    c_test = np.random.default_rng(0).random((20, 20))
    c_test = 0.5 * (c_test + c_test.T)
    v20 = ~np.eye(20, dtype=bool)
    assert len(_propose_candidates(c_test, v20, 50, min_matching=8)) == 50
    assert len(_propose_hybrid_candidates(c_test, 1.0 - c_test, v20, 50, min_matching=8)) == 50

    c_trap = 0.5 + np.random.default_rng(1).random((20, 20))
    c_trap = 0.5 * (c_trap + c_trap.T)
    c_trap[0, :] = c_trap[:, 0] = 0.0
    c_trap[1, :] = c_trap[:, 1] = 0.0
    np.fill_diagonal(c_trap, 0.0)
    e_trap_single = _propose_candidates(c_trap, v20, 30, min_matching=8)
    e_trap_hybrid = _propose_hybrid_candidates(c_trap, 1.0 - c_trap, v20, 30, min_matching=8)
    assert len(e_trap_single) == 30 and len(e_trap_hybrid) == 30
    for e_trap in (e_trap_single, e_trap_hybrid):
        v_sub = np.zeros((20, 20), dtype=bool)
        for i, j in e_trap:
            v_sub[i, j] = v_sub[j, i] = True
        g_trap = _capacity_match(c_trap, v_sub, 12)
        assert sum(1 for i, j in g_trap if i != j) == 8

    payload = {
        "status": "PASS",
        "device": str(dev),
        "encoder_params": int(sum(p.numel() for p in enc.parameters())),
        "zero_delta_max_z": zero_max,
        "batch_invariance_max_abs": bi_err,
        "alignment_scale_invariance_err": scale_inv_err,
        "alignment_aligned_loss": round(float(l_aligned), 6),
        "alignment_random_loss": round(float(l_rand), 6),
        "fast_rank1_opt_loss_diff": opt_loss_diff,
        "fast_rank1_opt_param_diff": opt_param_diff,
        "chunk_size_invariance_param_diff": chunk_inv_diff,
        "hub_star_trap_feasibility": "PASS",
        "distill_pos_controls": pcs,
    }
    print(json.dumps(payload, indent=2, allow_nan=False, default=_json_default), flush=True)


# ---------------------------------------------------------------------------
# 6. Main Training & Evaluation Pipeline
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

    pos_ctrl = _run_distillation_positive_controls(device)
    print("[pos_ctrl] all 5 positive controls passed (incl. PC5 marginal cost)", flush=True)

    data = build_native_data(args, device)
    tail = ExpertTailEvaluator(args, data, device)
    print(f"[tail_oracle] verified end-to-end CLIP tail parity: {tail.oracle}", flush=True)

    tr_ctx, tr_qry = _split_partition_by_physical_image(data.parts["train"], frac_a=2.0 / 3.0, seed=args.seed + 1)
    data.parts["train_ctx"] = tr_ctx
    data.parts["train_qry"] = tr_qry
    assert not (set(tr_ctx.image.tolist()) & set(tr_qry.image.tolist()))

    splits, cov = _pick_atoms(data, min_ctx=2 * args.context, min_qry=4, seed=args.seed + 2)
    print(f"[data] ready in {time.time() - t0:.1f}s | train={len(splits['train'])} val={len(splits['val'])} unseen={len(splits['unseen'])}", flush=True)
    _save_json(out / "splits.json", {
        "provenance": data.provenance,
        "train_coverage": cov,
        "splits_global_ids": {k: data.atom_ids[v].tolist() for k, v in splits.items()},
        "threshold": data.threshold,
    })
    _save_json(out / "oracle.json", {
        "physical_forward_ablation": data.provenance["physical_forward_ablation_oracle"],
        "clip_tail_logit_parity": tail.oracle,
        "distill_pos_controls": pos_ctrl,
    })

    gpu_parts = {k: (data.parts[k].h.to(device), data.parts[k].full.to(device)) for k in ("train_ctx", "train_qry", "val_ctx", "val_qry")}
    df_tr = _stable_pair_banks(data, gpu_parts, "train_qry", splits["train"], q_max=args.dfunc_q, seed=args.seed + 10, log_every=256)
    precheck = {
        "full_train_retest_spearman": df_tr["retest_spearman"],
        "full_train_retest_distance_mse": df_tr["retest_distance_mse"],
        "retest_common_evidenced_directed_pairs": df_tr["retest_evidenced_directed_pairs"],
        "n_train_atoms": int(len(splits["train"])),
    }
    _save_json(out / "teacher_relation_precheck.json", precheck)
    if df_tr["retest_spearman"] <= 0:
        raise RuntimeError("No positive cross-image retest correlation")
    tr_summary = _dfunc_summary(df_tr, data.kind[splits["train"]], margin=args.margin)
    print(f"[D_func train] retest_sp={precheck['full_train_retest_spearman']:+.4f} mse={precheck['full_train_retest_distance_mse']:.2e} ev={tr_summary['all_pairs']['evidenced_frac']:.3f}", flush=True)

    val_seen_atoms = _balanced_subset(data, splits["train"], per_kind=32, seed=args.seed + 15)
    df_val_seen = compute_bidirectional_dfunc(data, gpu_parts, "val_qry", val_seen_atoms, q_max=args.dfunc_q, min_co_count=2, seed=args.seed + 16)
    df_val_unseen = compute_bidirectional_dfunc(data, gpu_parts, "val_qry", splits["val"], q_max=args.dfunc_q, min_co_count=2, seed=args.seed + 17)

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

    def _align_df(df_orig, orig_atoms, kept):
        idx = np.asarray([int(np.flatnonzero(orig_atoms == x)[0]) for x in kept], dtype=np.int64)
        out_d = {"d_func": df_orig["d_func"][np.ix_(idx, idx)], "valid_bidir": df_orig["valid_bidir"][np.ix_(idx, idx)]}
        if "positive_weight" in df_orig:
            out_d["positive_weight"] = df_orig["positive_weight"][np.ix_(idx, idx)]
        return out_d

    # Epoch 0 validation (saved separately, NEVER overwrites trained best!)
    k_vs0, z_vs0, za_vs0, zb_vs0 = _encode_atoms_from_part(enc_step0, data, gpu_parts, "val_ctx", val_seen_atoms, args.context, args.seed + 30)
    k_vu0, z_vu0, za_vu0, zb_vu0 = _encode_atoms_from_part(enc_step0, data, gpu_parts, "val_ctx", splits["val"], args.context, args.seed + 31)
    vs0 = _eval_relation_metrics(z_vs0, za_vs0, zb_vs0, _align_df(df_val_seen, val_seen_atoms, k_vs0), data.kind[k_vs0], args.margin)
    vu0 = _eval_relation_metrics(z_vu0, za_vu0, zb_vu0, _align_df(df_val_unseen, splits["val"], k_vu0), data.kind[k_vu0], args.margin)
    step0_val = {
        "step0_val_seen_rel_loss": round(vs0["relation_loss"], 6),
        "step0_val_seen_align_omega": round(vs0["align_omega"], 6),
        "step0_val_unseen_rel_loss": round(vu0["relation_loss"], 6),
        "step0_val_unseen_align_omega": round(vu0["align_omega"], 6),
        "step0_val_unseen_align_uniform": round(vu0["align_uniform"], 6),
    }
    _save_json(out / "step0_validation.json", step0_val)
    print(
        f"[F5] ep   0 (step0) | seen loss={vs0['relation_loss']:.4f} al={vs0['align_omega']:+.4f} sp={vs0['all_pairs']['spearman_neg_dfunc']:+.3f} "
        f"xp={vs0['cross_private_cars_x_mnist']['spearman_neg_dfunc']:+.3f} | unseen loss={vu0['relation_loss']:.4f} al={vu0['align_omega']:+.4f} "
        f"sp={vu0['all_pairs']['spearman_neg_dfunc']:+.3f} xp={vu0['cross_private_cars_x_mnist']['spearman_neg_dfunc']:+.3f} rank={vu0['spectrum']['participation_rank']:.1f}",
        flush=True,
    )

    valid_anchors = np.flatnonzero(df_tr["valid_bidir"].any(axis=1))
    steps_per_epoch = math.ceil(len(valid_anchors) / args.batch_anchors)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, args.warmup_epochs * steps_per_epoch)

    def _lr_for_step(st: int) -> float:
        if st <= warmup_steps:
            return args.lr * (float(st) / float(warmup_steps))
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    opt = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed + 20)
    tr_atoms_g = splits["train"]
    tr_p = data.parts["train_ctx"]
    best_trained = float("inf")
    best_ep = -1
    step = 0

    # NO early stopping! Run all 40 epochs and keep best_trained.pt strictly among epochs >= 1.
    for epoch in range(1, args.epochs + 1):
        encoder.train()
        order = rng.permutation(valid_anchors)
        ep_vals = []
        for s in range(0, len(order), args.batch_anchors):
            anc_b = order[s : s + args.batch_anchors]
            pos_partners = []
            for i in anc_b:
                ev = np.flatnonzero(df_tr["valid_bidir"][i])
                pw = df_tr["positive_weight"][i, ev].astype(np.float64)
                p_norm = pw / pw.sum() if pw.sum() > 0 else None
                pos_partners.append(int(rng.choice(ev, p=p_norm)))
            uniq_loc = np.unique(np.r_[anc_b, np.asarray(pos_partners, dtype=np.int64)])
            ix_m = np.ix_(uniq_loc, uniq_loc)
            v_sub = df_tr["valid_bidir"][ix_m]
            p_sub = df_tr["positive_weight"][ix_m]
            q_sub = np.where(v_sub, 1.0 - df_tr["d_func"][ix_m], 0.0).astype(np.float32)
            w_sub = _evidence_pair_weights(v_sub, pos_mat=p_sub)

            g_ids = tr_atoms_g[uniq_loc]
            rows_a, rows_b = [], []
            for a in g_ids:
                sel = choose_rows(tr_p, int(a), 2 * args.context, rng)
                rows_a.append(sel[: args.context])
                rows_b.append(sel[args.context :])
            oa = _observe_gpu(data, gpu_parts, "train_ctx", g_ids, np.stack(rows_a))
            ob = _observe_gpu(data, gpu_parts, "train_ctx", g_ids, np.stack(rows_b))

            step += 1
            cur_lr = _lr_for_step(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            z1, z2 = encoder(oa), encoder(ob)
            zj = F.normalize(0.5 * (z1 + z2), p=2, dim=-1, eps=1e-8)
            rel_loss, align_val = _relation_alignment_loss_torch(zj, w_sub, q_sub)
            same_cos = (z1 * z2).sum(dim=-1)
            loss = rel_loss + args.consistency * (1.0 - same_cos).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            ep_vals.append((float(loss.detach()), float(rel_loss.detach()), float(align_val.detach()), float(same_cos.detach().mean()), float(gn), int(len(uniq_loc))))

        avg = np.mean(np.asarray(ep_vals), axis=0)
        entry = {
            "epoch": epoch,
            "step": step,
            "train_loss": round(float(avg[0]), 5),
            "train_rel_loss": round(float(avg[1]), 5),
            "train_align_omega": round(float(avg[2]), 5),
            "same_view_cos": round(float(avg[3]), 5),
            "grad_norm": round(float(avg[4]), 4),
            "mean_uniq_atoms": round(float(avg[5]), 1),
            "lr": opt.param_groups[0]["lr"],
            "elapsed_s": round(time.time() - t0, 1),
        }
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            k_vs, z_vs, za_vs, zb_vs = _encode_atoms_from_part(encoder, data, gpu_parts, "val_ctx", val_seen_atoms, args.context, args.seed + 30)
            k_vu, z_vu, za_vu, zb_vu = _encode_atoms_from_part(encoder, data, gpu_parts, "val_ctx", splits["val"], args.context, args.seed + 31)
            vs_m = _eval_relation_metrics(z_vs, za_vs, zb_vs, _align_df(df_val_seen, val_seen_atoms, k_vs), data.kind[k_vs], args.margin)
            vu_m = _eval_relation_metrics(z_vu, za_vu, zb_vu, _align_df(df_val_unseen, splits["val"], k_vu), data.kind[k_vu], args.margin)
            score = vu_m["relation_loss"]
            entry["val_score_rel_loss"] = round(score, 6)
            entry["val_seen"] = vs_m
            entry["val_unseen"] = vu_m
            if score < best_trained:
                best_trained = score
                best_ep = epoch
                _save_pt(out / "best_trained.pt", {
                    "state_dict": encoder.state_dict(),
                    "epoch": epoch,
                    "val_score_rel_loss": score,
                    "config": vars(args),
                    "dictionary_reference": data.provenance["dictionary_ckpt"],
                })
                shutil.copy2(out / "best_trained.pt", out / "best.pt")
            print(
                f"[F5] ep {epoch:2d}/{args.epochs} ({entry['elapsed_s']:5.1f}s) | tr_al={avg[2]:+.3f} same={avg[3]:.3f} | "
                f"seen al={vs_m['align_omega']:+.3f} sp={vs_m['all_pairs']['spearman_neg_dfunc']:+.3f} xp={vs_m['cross_private_cars_x_mnist']['spearman_neg_dfunc']:+.3f} | "
                f"unseen al={vu_m['align_omega']:+.3f} u_al={vu_m['align_uniform']:+.3f} sp={vu_m['all_pairs']['spearman_neg_dfunc']:+.3f} "
                f"xp={vu_m['cross_private_cars_x_mnist']['spearman_neg_dfunc']:+.3f} rk={vu_m['spectrum']['participation_rank']:.1f} false={vu_m['cross_cos_gt_0_9_and_dfunc_gt_0_95']} | "
                f"best_tr={best_trained:.4f}@{best_ep}",
                flush=True,
            )
        with (out / "history.jsonl").open("a") as fp:
            fp.write(json.dumps(entry, allow_nan=False, default=_json_default) + "\n")

    ckpt = torch.load(out / "best_trained.pt", map_location=device, weights_only=True)
    encoder.load_state_dict(ckpt["state_dict"])
    return _finalize_blind_test_and_fusion(
        args, out, device, data, gpu_parts, tail, splits,
        encoder, enc_step0, n_params, pos_ctrl, precheck, tr_summary, step0_val,
        best_ep, best_trained, t0,
    )


def _finalize_blind_test_and_fusion(
    args,
    out: Path,
    device: torch.device,
    data: NativeData,
    gpu_parts: dict,
    tail: ExpertTailEvaluator,
    splits: dict,
    encoder: DirectFunctionEncoder,
    enc_step0: DirectFunctionEncoder,
    n_params: int,
    pos_ctrl: dict,
    precheck: dict,
    tr_summary: dict,
    step0_val: dict,
    best_ep: int,
    best_trained: float,
    t0: float,
) -> Path:
    encoder.eval()
    enc_step0.eval()
    beat_step0 = bool(best_trained < step0_val["step0_val_unseen_rel_loss"])
    print(f"[best_trained] epoch {best_ep} val_rel_loss={best_trained:.5f} vs step0={step0_val['step0_val_unseen_rel_loss']:.5f} (beat_step0={beat_step0})", flush=True)

    for s in ("test_ctx", "test_qry"):
        screen_active(data, s, args.screen_images, args.screen_atoms)
        gpu_parts[s] = (data.parts[s].h.to(device), data.parts[s].full.to(device))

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
        m_tr = _eval_relation_metrics(zt, zat, zbt, df_al, data.kind[kt], args.margin)
        m_0 = _eval_relation_metrics(z0, za0, zb0, df_al, data.kind[kt], args.margin)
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
            co_count=df_te["co_count"][np.ix_(pos, pos)],
            anchor_probe_count=df_te["anchor_probe_count"][pos],
            d_dir_err=df_te["d_dir_err"][np.ix_(pos, pos)],
        )
        _save_pt(out / f"test_coordinates_{name}.pt", {"z": zt.cpu(), "z_step0": z0.cpu(), "atom_ids": torch.from_numpy(data.atom_ids[kt]), "kind": torch.from_numpy(data.kind[kt])})
        test_audits[name] = {"requested": int(len(atoms_p)), "evaluated": int(len(kt)), "dfunc_summary": _dfunc_summary(df_al, data.kind[kt], margin=args.margin), "trained": m_tr, "untrained_step0": m_0}
        per_atom_eval[f"test_{name}"] = [{"global_atom_id": int(data.atom_ids[kt[i]]), "kind": int(data.kind[kt[i]]), "context_cos": float((zat[i] * zbt[i]).sum().item())} for i in range(len(kt))]
        if name == "unseen":
            test_unseen_bundle = (kt, sim_tr, sim_0)

    # Strict 4-partition marginal-cost fusion on blind test.unseen
    kt_u, sim_tr_u, sim_0_u = test_unseen_bundle
    df_ctx_u = compute_bidirectional_dfunc(data, gpu_parts, "test_ctx", kt_u, q_max=args.dfunc_q, min_co_count=2, seed=args.seed + 202)
    fusion = run_marginal_cost_fusion_suite(data, gpu_parts, tail, kt_u, sim_tr_u, sim_0_u, df_ctx_u, args.seed + 201)

    all_tr_pool = np.arange(len(data.atom_ids), dtype=np.int64)
    ke, ze, _, _ = _encode_atoms_from_part(encoder, data, gpu_parts, "train_ctx", all_tr_pool, args.context, args.seed + 301)
    _, ze0, _, _ = _encode_atoms_from_part(enc_step0, data, gpu_parts, "train_ctx", all_tr_pool, args.context, args.seed + 301)
    _save_pt(out / "functional_coordinates.pt", {"z": ze.cpu(), "z_step0": ze0.cpu(), "atom_ids": torch.from_numpy(data.atom_ids[ke]), "kind": torch.from_numpy(data.kind[ke])})
    _save_json(out / "per_atom_evaluation.json", per_atom_eval)

    report = {
        "method": "F5: Functional Relation Alignment Loss + Candidate-Proposed Marginal-Cost Native RW Fusion",
        "config": vars(args),
        "encoder_params": int(n_params),
        "decoder_params": 0,
        "physical_forward_ablation": data.provenance["physical_forward_ablation_oracle"],
        "clip_tail_logit_parity": tail.oracle,
        "distill_positive_controls": pos_ctrl,
        "teacher_relation_precheck": precheck,
        "train_dfunc_summary": tr_summary,
        "step0_validation": step0_val,
        "best_trained_epoch": int(best_ep),
        "best_trained_val_score_rel_loss": round(float(best_trained), 6),
        "beat_step0_on_val_unseen": beat_step0,
        "test": test_audits,
        "marginal_cost_fusion": fusion,
        "coordinate_export": {"exported": int(len(ke)), "requested": int(len(data.atom_ids)), "z_trained_stats": _coord_stats(ze), "z_step0_stats": _coord_stats(ze0)},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    _save_json(out / "report.json", report)
    print(f"Saved F5 artifacts to {out} in {report['elapsed_seconds']}s", flush=True)
    return out


def run_fusion_only(args) -> Path:
    out = Path(args.output)
    saved_cfg = json.loads((out / "config.json").read_text())
    saved_splits = json.loads((out / "splits.json").read_text())
    precheck = json.loads((out / "teacher_relation_precheck.json").read_text())
    step0_val = json.loads((out / "step0_validation.json").read_text())
    history_lines = [ln for ln in (out / "history.jsonl").read_text().splitlines() if ln.strip()]
    train_args = argparse.Namespace(**saved_cfg)
    train_args.device = args.device
    train_args.output = str(out)
    assert len(history_lines) == train_args.epochs, f"expected {train_args.epochs} history epochs, got {len(history_lines)}"

    torch.manual_seed(train_args.seed)
    np.random.seed(train_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = torch.device(args.device)
    t0 = time.time()
    pos_ctrl = _run_distillation_positive_controls(device)
    print("[fusion-only] all 5 positive controls passed (incl. PC5 marginal cost)", flush=True)

    data = build_native_data(train_args, device)
    tail = ExpertTailEvaluator(train_args, data, device)
    print(f"[tail_oracle] verified end-to-end CLIP tail parity: {tail.oracle}", flush=True)

    tr_ctx, tr_qry = _split_partition_by_physical_image(data.parts["train"], frac_a=2.0 / 3.0, seed=train_args.seed + 1)
    data.parts["train_ctx"] = tr_ctx
    data.parts["train_qry"] = tr_qry
    assert not (set(tr_ctx.image.tolist()) & set(tr_qry.image.tolist()))

    splits, _ = _pick_atoms(data, min_ctx=2 * train_args.context, min_qry=4, seed=train_args.seed + 2)
    rebuilt_gids = {k: data.atom_ids[v].tolist() for k, v in splits.items()}
    assert rebuilt_gids == saved_splits["splits_global_ids"], "splits_global_ids mismatch on fusion-only rebuild"
    print(f"[fusion-only] verified exact splits_global_ids match ({time.time() - t0:.1f}s)", flush=True)

    gpu_parts = {k: (data.parts[k].h.to(device), data.parts[k].full.to(device)) for k in ("train_ctx", "train_qry", "val_ctx", "val_qry")}
    df_tr = _stable_pair_banks(data, gpu_parts, "train_qry", splits["train"], q_max=train_args.dfunc_q, seed=train_args.seed + 10, log_every=512)
    assert abs(df_tr["retest_spearman"] - precheck["full_train_retest_spearman"]) < 1e-6, (
        f"retest_spearman mismatch: {df_tr['retest_spearman']} vs {precheck['full_train_retest_spearman']}"
    )
    tr_summary = _dfunc_summary(df_tr, data.kind[splits["train"]], margin=train_args.margin)
    print(f"[fusion-only] verified train retest_spearman={df_tr['retest_spearman']:+.4f}", flush=True)

    encoder = DirectFunctionEncoder(
        d_model=data.r.shape[-1],
        tokens=data.parts["train_ctx"].h.shape[1],
        key_dim=train_args.key_dim,
        n_queries=train_args.n_queries,
        set_width=train_args.set_width,
        sphere_dim=64,
        set_heads=8,
        delta_gain=train_args.delta_gain,
    ).to(device)
    enc_step0 = copy.deepcopy(encoder).to(device)
    ckpt = torch.load(out / "best_trained.pt", map_location=device, weights_only=True)
    ckpt0 = torch.load(out / "untrained_step0_encoder.pt", map_location=device, weights_only=True)
    encoder.load_state_dict(ckpt["state_dict"])
    enc_step0.load_state_dict(ckpt0["state_dict"])
    n_params = sum(p.numel() for p in encoder.parameters())

    return _finalize_blind_test_and_fusion(
        train_args, out, device, data, gpu_parts, tail, splits,
        encoder, enc_step0, n_params, pos_ctrl, precheck, tr_summary, step0_val,
        int(ckpt["epoch"]), float(ckpt["val_score_rel_loss"]), t0,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="F5 Functional Relation Alignment + Marginal-Cost Fusion")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    f = sub.add_parser("fusion-only")
    f.add_argument("--output", required=True)
    f.add_argument("--device", default="cuda")
    r = sub.add_parser("train")
    r.add_argument("--work-dir", default="/root/autodl-tmp/native_mlp/outputs/native_mlp")
    r.add_argument("--dictionary-ckpt", default=None)
    r.add_argument("--output", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--layer", type=int, default=10)
    r.add_argument("--seed", type=int, default=4042)
    r.add_argument("--max-shared", type=int, default=384)
    r.add_argument("--max-private", type=int, default=832)
    r.add_argument("--train-images", type=int, default=192)
    r.add_argument("--val-images", type=int, default=64)
    r.add_argument("--test-images", type=int, default=64)
    r.add_argument("--active-threshold", type=float, default=0.15)
    r.add_argument("--context", type=int, default=4)
    r.add_argument("--dfunc-q", type=int, default=8)
    r.add_argument("--margin", type=float, default=0.05)
    r.add_argument("--batch-anchors", type=int, default=24)
    r.add_argument("--epochs", type=int, default=40)
    r.add_argument("--warmup-epochs", type=int, default=1)
    r.add_argument("--lr", type=float, default=3e-5)
    r.add_argument("--weight-decay", type=float, default=1e-4)
    r.add_argument("--consistency", type=float, default=0.05)
    r.add_argument("--key-dim", type=int, default=128)
    r.add_argument("--n-queries", type=int, default=8)
    r.add_argument("--set-width", type=int, default=256)
    r.add_argument("--delta-gain", type=float, default=32.0)
    r.add_argument("--capture-batch", type=int, default=1)
    r.add_argument("--screen-images", type=int, default=4)
    r.add_argument("--screen-atoms", type=int, default=32)
    r.add_argument("--eval-every", type=int, default=2)
    args = p.parse_args()
    if args.command == "selftest":
        run_selftest()
    elif args.command == "fusion-only":
        run_fusion_only(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
