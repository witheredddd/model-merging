"""Spherical Functional Set Encoder & Relation Alignment (`stage3_spherical_space/functional_set_encoder.py`).

  - `DirectFunctionEncoder`: Exact 2,799,744-parameter attention set encoder (`Delta == 0 => z == 0`,
    all 197 tokens, zero Decoder, zero Gaussian/vMF, zero orthogonality penalty), state_dict-identical
    to `layer_B{01..12}_encoder.pt`.
  - Exact rank-1 LayerNorm bidirectional functional distance `D_func` & two-bank evidence weighting.
  - Weighted Functional Relation Alignment Loss `L_rel`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.architecture import quick_gelu_exact as quick_gelu


# --- 1. Native Post-LN Observation Containers & Exact Functional Primitives ---

def ln_effect(
    background: torch.Tensor,
    effect: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact post-LayerNorm functional delta `LN(B + e) - LN(B)`."""
    dtype = torch.float64 if background.dtype == torch.float64 else torch.float32
    b, e = background.to(dtype), effect.to(dtype)
    w, bi = weight.to(dtype), bias.to(dtype)
    return F.layer_norm(b + e, (b.shape[-1],), w, bi, eps) - F.layer_norm(b, (b.shape[-1],), w, bi, eps)


def native_effect(h: torch.Tensor, r: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Single-primitive native MLP effect: `QuickGELU(h @ r + b) * w` (`h:[N,T,D], r/w:[N,D], b:[N]`)."""
    g = quick_gelu(torch.einsum("ntd,nd->nt", h, r) + b[:, None])
    return g[..., None] * w[:, None, :]


@dataclass
class Observation:
    """Paired `(h, ablated_background, post_LN_delta)` tensor bundle over all 197 tokens."""

    h: torch.Tensor
    background: torch.Tensor
    delta: torch.Tensor

    def reshape(self, *leading: int) -> "Observation":
        tail = self.h.shape[-2:]
        return Observation(*(x.reshape(*leading, *tail) for x in (self.h, self.background, self.delta)))

    def __getitem__(self, idx: Any) -> "Observation":
        return Observation(self.h[idx], self.background[idx], self.delta[idx])


@dataclass
class Partition:
    """Captured per-layer `(h, full_residual)` states across expert environments."""

    h: torch.Tensor                   # CPU FP32 [N_rows, 197, 768]
    full: torch.Tensor                # CPU FP32 [N_rows, 197, 768]
    env: np.ndarray                   # [N_rows] expert environment index
    image: np.ndarray                 # [N_rows] physical image ID
    active: Optional[np.ndarray] = None  # [N_rows, K_atoms] bool


@dataclass
class NativeData:
    """Layer-level native primitive pool and captured image partitions for F5 encoder training."""

    parts: Dict[str, Partition]
    r: torch.Tensor
    b: torch.Tensor
    w: torch.Tensor
    membership: np.ndarray            # [E, N_l] bool from Stage-2 shared dictionary
    atom_ids: np.ndarray
    kind: np.ndarray
    ln_weight: torch.Tensor
    ln_bias: torch.Tensor
    ln_eps: float
    threshold: float
    provenance: Dict[str, Any]

    @property
    def device(self) -> torch.device:
        return self.r.device


def active_image_count(p: Partition, atom: int) -> int:
    assert p.active is not None
    return len(np.unique(p.image[np.flatnonzero(p.active[:, atom])]))


def choose_rows(
    p: Partition,
    atom: int,
    count: int,
    rng: np.random.Generator,
    exclude: Tuple[int, ...] = (),
    include: Optional[int] = None,
) -> np.ndarray:
    """Uniform random active observations for `atom`, at most one per physical image."""
    assert p.active is not None
    rows = np.flatnonzero(p.active[:, atom])
    blocked = set(int(x) for x in exclude)
    picked = []
    if include is not None:
        inc = int(include)
        if not p.active[inc, atom] or int(p.image[inc]) in blocked:
            raise ValueError("invalid shared query anchor")
        picked.append(inc)
        blocked.add(int(p.image[inc]))
    for row in rng.permutation(rows):
        if len(picked) >= count:
            break
        key = int(p.image[row])
        if key not in blocked:
            picked.append(int(row))
            blocked.add(key)
    if len(picked) != count:
        raise ValueError(f"insufficient distinct active images: atom={atom}, need={count}, got={len(picked)}")
    return np.asarray(picked, dtype=np.int64)


# --- 2. Exact F5 DirectFunctionEncoder Architecture (2,799,744 Parameters -> S^63) ---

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
    """Maps a set of real post-LN functional deltas `[B, C, 197, 768]` onto unit sphere `S^{63}`."""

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


# --- 3. Exact Rank-1 LayerNorm Bidirectional D_func & Relation Alignment Loss ---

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


def _coord_stats(z: torch.Tensor) -> Dict[str, float]:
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


def _spectrum(sim: np.ndarray) -> Dict[str, float]:
    ev = np.linalg.eigvalsh(sim.astype(np.float64))[::-1].clip(0)
    ev /= max(float(ev.sum()), 1e-30)
    return {
        "participation_rank": float(1.0 / max(float(ev @ ev), 1e-30)),
        "top6_energy": float(ev[:6].sum()),
        "top16_energy": float(ev[:16].sum()),
    }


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        rc, bc, vc = r_all[ks:ke], b_all[ks:ke], v_all[ks:ke]
        wc, g22 = w_centered_all[ks:ke], g22_all[ks:ke]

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
    gpu_parts: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    part_name: str,
    atom_indices: np.ndarray,
    *,
    allowed_rows: Optional[np.ndarray] = None,
    q_max: int = 8,
    min_co_count: int = 2,
    seed: int = 0,
    k_chunk: int = 512,
    log_every: int = 0,
) -> Dict[str, Any]:
    t0 = time.time()
    p = data.parts[part_name]
    assert p.active is not None
    gh, gfull = gpu_parts[part_name]
    atoms = np.asarray(atom_indices, dtype=np.int64)
    n = len(atoms)
    ix = torch.as_tensor(atoms, dtype=torch.long, device=data.device)
    r_all, b_all, w_all = data.r[ix].float(), data.b[ix].float(), data.w[ix].float()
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
            gh.index_select(0, idx_t), gfull.index_select(0, idx_t),
            r_all[i], b_all[i], w_all[i], r_all, b_all, v_all, w_cent, g22_all,
            data.ln_weight.float(), data.ln_bias.float(), data.ln_eps, active_sq, k_chunk=k_chunk,
        )
        cnt_np = cnt_s.cpu().numpy().astype(np.int32)
        cnt_dir[i] = cnt_np
        ok = cnt_np > 0
        e_np, c_np = e_s.cpu().numpy(), c_s.cpu().numpy()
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


def _split_partition_by_physical_image(part: Partition, frac_a: float, seed: int) -> Tuple[Partition, Partition]:
    uniq = np.unique(part.image)
    perm = np.random.default_rng(seed).permutation(uniq)
    n_a = int(round(frac_a * len(perm)))
    imgs_a = set(perm[:n_a].tolist())
    mask_a = np.asarray([int(x) in imgs_a for x in part.image], dtype=bool)
    mask_b = ~mask_a

    def _sub(m: np.ndarray) -> Partition:
        idx = torch.from_numpy(np.flatnonzero(m))
        return Partition(
            part.h.index_select(0, idx),
            part.full.index_select(0, idx),
            part.env[m],
            part.image[m],
            part.active[m] if part.active is not None else None,
        )

    return _sub(mask_a), _sub(mask_b)


def _merge_evidence(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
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


def _stable_pair_banks(
    data: NativeData,
    gpu_parts: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    part_name: str,
    atoms: np.ndarray,
    q_max: int,
    seed: int,
    log_every: int = 0,
) -> Dict[str, Any]:
    part = data.parts[part_name]
    images = np.unique(part.image)
    perm = np.random.default_rng(seed).permutation(images)
    aa = np.flatnonzero(np.isin(part.image, perm[: len(perm) // 2]))
    bb = np.flatnonzero(np.isin(part.image, perm[len(perm) // 2 :]))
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


def _evidence_pair_weights(
    valid_mat: np.ndarray,
    pos_mat: Optional[np.ndarray] = None,
    q_mat: Optional[np.ndarray] = None,
) -> np.ndarray:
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`L_rel = 1 - (sum w_ij S_ij Q_ij) / (sqrt(sum w_ij S_ij^2) * sqrt(sum w_ij Q_ij^2) + eps)`."""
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


def _full_relation_alignment_eval(sim: np.ndarray, df: Dict[str, Any], eps: float = 1e-12) -> Dict[str, Any]:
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


def _full_triplet_diagnostic(sim: np.ndarray, d: np.ndarray, v: np.ndarray, margin: float) -> Tuple[Optional[float], int]:
    num = correct = 0
    for i in range(len(sim)):
        js = np.flatnonzero(v[i])
        if len(js) < 2:
            continue
        di, si = d[i, js], sim[i, js]
        ok = (di[None, :] - di[:, None]) >= margin
        num += int(ok.sum())
        correct += int(((si[:, None] > si[None, :]) & ok).sum())
    return (correct / num if num else None), num


def _observe_gpu(
    data: NativeData,
    gpu_parts: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    part: str,
    atoms: np.ndarray,
    rows: np.ndarray,
) -> Observation:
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


@torch.no_grad()
def _encode_atoms_from_part(
    encoder: DirectFunctionEncoder,
    data: NativeData,
    gpu_parts: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    part_name: str,
    atoms: np.ndarray,
    ctx: int,
    seed: int,
    batch_size: int = 16,
) -> Tuple[np.ndarray, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    encoder.eval()
    p = data.parts[part_name]
    rng = np.random.default_rng(seed)
    rows_a, rows_b, kept = [], [], []
    for a in atoms:
        if active_image_count(p, int(a)) < 2 * ctx:
            continue
        sel = choose_rows(p, int(a), 2 * ctx, rng)
        kept.append(int(a))
        rows_a.append(sel[:ctx])
        rows_b.append(sel[ctx:])
    kept_arr = np.asarray(kept, dtype=np.int64)
    if not len(kept_arr):
        return kept_arr, None, None, None
    za_l, zb_l = [], []
    for s in range(0, len(kept_arr), batch_size):
        sl = slice(s, s + batch_size)
        oa = _observe_gpu(data, gpu_parts, part_name, kept_arr[sl], np.stack(rows_a[sl]))
        ob = _observe_gpu(data, gpu_parts, part_name, kept_arr[sl], np.stack(rows_b[sl]))
        za_l.append(encoder(oa))
        zb_l.append(encoder(ob))
    za = torch.cat(za_l, dim=0)
    zb = torch.cat(zb_l, dim=0)
    z = F.normalize(0.5 * (za + zb), p=2, dim=-1, eps=1e-8)
    return kept_arr, z, za, zb


def _eval_relation_metrics(
    z: torch.Tensor,
    za: torch.Tensor,
    zb: torch.Tensor,
    df: Dict[str, Any],
    kinds: np.ndarray,
    margin: float,
) -> Dict[str, Any]:
    sim = (z @ z.T).cpu().numpy()
    d = df["d_func"]
    v = df["valid_bidir"]
    n = len(z)
    alignment = _full_relation_alignment_eval(sim, df)
    trip_acc, n_tr = _full_triplet_diagnostic(sim, d, v, margin)

    ti, tj = np.triu_indices(n, k=1)
    vm = v[ti, tj]
    if vm.sum() >= 3:
        sv, dv = sim[ti[vm], tj[vm]], d[ti[vm], tj[vm]]
        all_pairs_info: Dict[str, Any] = {
            "n_evidenced": int(vm.sum()),
            "spearman_neg_dfunc": round(_spearman(sv, -dv), 4),
        }
    else:
        all_pairs_info = {"n_evidenced": int(vm.sum()), "spearman_neg_dfunc": 0.0}

    return {
        "n_atoms": int(n),
        **alignment,
        "spectrum": _spectrum(sim),
        "triplet_acc": round(trip_acc, 4) if trip_acc is not None else None,
        "n_triplets_eval": int(n_tr),
        "context_cos": round(float((za * zb).sum(dim=-1).mean().item()), 5),
        "coord_cos": _coord_stats(z),
        "all_pairs": all_pairs_info,
    }
