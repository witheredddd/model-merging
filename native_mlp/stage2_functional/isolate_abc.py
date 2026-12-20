"""Three-stage causal isolation (A / B / C) on 32 real CLIP ViT-B/16 B10 primitives.

Reuses F1's verified data pipeline (core.py & data.py) WITHOUT modifying any existing file:
  - A: Direct per-atom native RW optimization (no Encoder, no 64D bottleneck)
       A1_f1_lr80:   F1 initial scale, AdamW lr=3e-4, 80 epochs
       A2_direct_rw: O(1) calibrated scale, AdamW lr=1e-2, 800 epochs
  - B: Free spherical coordinates z_k in S^63 + F1 NativeObserver (no Encoder)
       B1_f1_default: F1 NativeObserver default init, lr=3e-4, 800 epochs
       B2_calibrated: F1 NativeObserver w*=0.25, z_lr=5e-3 dec_lr=1e-3, 800 epochs
  - C: Encoder + Decoder on the exact same 32 primitives (+ 16 held-out unseen primitives)
       C1_frozen: Verbatim F1 FunctionEncoder + frozen verified_B Decoder
       C1_joint:  Verbatim F1 FunctionalModel jointly from scratch
       C2_frozen: DeltaGatedFunctionEncoder (zero silent-token bg leak) + frozen verified_B Decoder
       C2_joint:  DeltaGatedFunctionEncoder + calibrated F1 NativeObserver jointly from scratch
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
    FunctionEncoder,
    FunctionalModel,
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
    build_native_data,
    choose_rows,
    eval_plan,
    train_episode,
)


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


class DeltaGatedFunctionEncoder(nn.Module):
    """Background-leak-free multiplicative Delta-gated encoder.

    Same forward interface as F1's FunctionEncoder: Observation([B,C,T,D]) -> z [B,64].
    Retains BOTH H and B^-_k operating point, uses zero BatchNorm, zero ln_weight
    buffers, zero LayerNorm inversion, and zero handcrafted RW stats.

    Because all linear maps touching d_rel or (ctx * td_g) are bias-free, any silent
    token (delta_t == 0) produces k_t == 0 and v_t == 0 identically: unmodified
    background H / B^-_k cannot leak into Attention Values.
    """

    def __init__(
        self,
        d_model: int = 768,
        tokens: int = 197,
        width: int = 128,
        sphere_dim: int = 64,
        heads: int = 4,
        n_tok_q: int = 8,
        delta_gain: float = 32.0,
    ) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.d_model = int(d_model)
        self.tokens = int(tokens)
        self.width = int(width)
        self.sphere_dim = int(sphere_dim)
        self.heads = int(heads)
        self.head_dim = self.width // self.heads
        self.n_tok_q = int(n_tok_q)
        self.delta_gain = float(delta_gain)

        # Operating-point context retains BOTH H and B^-_k
        self.norm_h = nn.LayerNorm(self.d_model)
        self.norm_b = nn.LayerNorm(self.d_model)
        self.ctx_proj = nn.Linear(self.d_model * 2, self.width)
        self.pos = nn.Parameter(torch.randn(1, self.tokens, self.width) * 0.02)

        # Bias-free Delta projections: delta_t == 0 => td_v=td_g=td_k=0 => inter=0 => k_t=v_t=0
        self.proj_d_val = nn.Linear(self.d_model, self.width, bias=False)
        self.proj_d_gate = nn.Linear(self.d_model, self.width, bias=False)
        self.proj_d_key = nn.Linear(self.d_model, self.width, bias=False)
        self.k_fuse = nn.Linear(self.width * 2, self.width, bias=False)
        self.v_fuse = nn.Linear(self.width * 2, self.width, bias=False)

        self.tok_queries = nn.Parameter(
            torch.randn(1, self.n_tok_q, self.width) * (self.width ** -0.5)
        )

        set_dim = self.width * 2
        self.img_mlp = nn.Sequential(
            nn.LayerNorm(self.n_tok_q * self.width + 2),
            nn.Linear(self.n_tok_q * self.width + 2, set_dim),
            nn.GELU(),
            nn.Linear(set_dim, set_dim),
        )
        self.set_ln1 = nn.LayerNorm(set_dim)
        self.set_mha = nn.MultiheadAttention(set_dim, self.heads, batch_first=True)
        self.set_ln2 = nn.LayerNorm(set_dim)
        self.set_ff = nn.Sequential(
            nn.Linear(set_dim, set_dim * 2),
            nn.GELU(),
            nn.Linear(set_dim * 2, set_dim),
        )

        self.skip_proj = nn.Linear(self.n_tok_q * self.width, self.sphere_dim, bias=False)
        nn.init.orthogonal_(self.skip_proj.weight)
        self.set_head = nn.Sequential(
            nn.LayerNorm(set_dim),
            nn.Linear(set_dim, self.sphere_dim, bias=False),
        )
        nn.init.zeros_(self.set_head[-1].weight)

    def _compute_kv(self, h_f: torch.Tensor, bg_f: torch.Tensor, d_rel: torch.Tensor):
        t = h_f.shape[1]
        ctx = self.ctx_proj(torch.cat((self.norm_h(h_f), self.norm_b(bg_f)), dim=-1)) + self.pos[:, :t, :]
        td_v = self.proj_d_val(d_rel)
        td_g = torch.tanh(self.proj_d_gate(d_rel))
        td_k = self.proj_d_key(d_rel)
        inter = ctx * td_g
        k = self.k_fuse(torch.cat((td_k, inter), dim=-1))
        v = self.v_fuse(torch.cat((td_v, inter), dim=-1))
        return k, v

    def forward(self, obs: Observation) -> torch.Tensor:
        if obs.delta.ndim != 4 or obs.delta.shape != obs.h.shape or obs.h.shape != obs.background.shape:
            raise ValueError("expected matched [B,C,T,D] observation tensors")
        b, c, t, d = obs.delta.shape
        if (t, d) != (self.tokens, self.d_model):
            raise ValueError(f"expected all {self.tokens} tokens of width {self.d_model}")
        with torch.autocast(device_type=obs.delta.device.type, enabled=False):
            d_scaled = obs.delta.float() * self.delta_gain
            # Preserve per-image relative amplitude across the context set via scalar RMS
            set_rms = torch.sqrt(d_scaled.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
            d_rel = (d_scaled / set_rms).reshape(b * c, t, d)
            log_set_rms = torch.log(set_rms.reshape(b, 1).expand(b, c).reshape(b * c, 1))
            img_rms = torch.sqrt(d_scaled.reshape(b * c, t, d).square().mean(dim=(1, 2), keepdim=True) + 1e-8)
            img_log_rms = torch.log(img_rms).reshape(b * c, 1)

            h_f = obs.h.reshape(b * c, t, d).float()
            bg_f = obs.background.reshape(b * c, t, d).float()
            k_lin, v_lin = self._compute_kv(h_f, bg_f, d_rel)

            k = k_lin.reshape(b * c, t, self.heads, self.head_dim).transpose(1, 2)
            v = v_lin.reshape(b * c, t, self.heads, self.head_dim).transpose(1, 2)
            q = (
                self.tok_queries.expand(b * c, -1, -1)
                .reshape(b * c, self.n_tok_q, self.heads, self.head_dim)
                .transpose(1, 2)
            )
            att = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5), dim=-1)
            pooled = torch.matmul(att, v).transpose(1, 2).reshape(b * c, self.n_tok_q * self.width)
            pooled_set = pooled.reshape(b, c, -1)

            e_img = self.img_mlp(torch.cat((pooled, log_set_rms, img_log_rms), dim=-1)).reshape(b, c, -1)
            sn = self.set_ln1(e_img)
            sa, _ = self.set_mha(sn, sn, sn, need_weights=False)
            s = e_img + sa
            s = s + self.set_ff(self.set_ln2(s))

            raw_z = self.skip_proj(pooled_set.mean(dim=1)) + self.set_head(s.mean(dim=1))
            return F.normalize(raw_z.float(), p=2, dim=-1, eps=1e-8)


@torch.no_grad()
def selfcheck_delta_gated_encoder(device: torch.device, tokens: int = 197, d_model: int = 768) -> dict:
    enc = DeltaGatedFunctionEncoder(d_model=d_model, tokens=tokens).to(device).eval()
    bn_count = sum(1 for m in enc.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)))
    ln_bufs = [n for n, _ in enc.named_buffers() if "ln" in n.lower()]
    assert bn_count == 0, f"found {bn_count} BatchNorm modules"
    assert len(ln_bufs) == 0, f"found ln buffers {ln_bufs}"

    g = torch.Generator(device=device).manual_seed(0)
    h1 = torch.randn(2, 4, tokens, d_model, device=device, generator=g)
    bg1 = torch.randn(2, 4, tokens, d_model, device=device, generator=g)
    d1 = torch.randn(2, 4, tokens, d_model, device=device, generator=g) * 0.05
    z_pair = enc(Observation(h1, bg1, d1))
    z_single = enc(Observation(h1[:1], bg1[:1], d1[:1]))
    batch_inv_err = float((z_pair[:1] - z_single).abs().max().item())
    assert batch_inv_err < 1e-5, f"batch invariance failed: {batch_inv_err}"

    # Silent-token zero background leak check
    d_mask = d1.clone()
    d_mask[:, :, 10:, :] = 0.0
    h2 = h1.clone()
    bg2 = bg1.clone()
    h2[:, :, 10:, :] += 50.0 * torch.randn_like(h2[:, :, 10:, :])
    bg2[:, :, 10:, :] += 50.0 * torch.randn_like(bg2[:, :, 10:, :])
    d_rel = d_mask.reshape(8, tokens, d_model)
    k1, v1 = enc._compute_kv(h1.reshape(8, tokens, d_model), bg1.reshape(8, tokens, d_model), d_rel)
    k2, v2 = enc._compute_kv(h2.reshape(8, tokens, d_model), bg2.reshape(8, tokens, d_model), d_rel)
    silent_v_max = float(v1[:, 10:, :].abs().max().item())
    silent_k_max = float(k1[:, 10:, :].abs().max().item())
    silent_v_diff = float((v1[:, 10:, :] - v2[:, 10:, :]).abs().max().item())
    silent_k_diff = float((k1[:, 10:, :] - k2[:, 10:, :]).abs().max().item())
    assert silent_v_max == 0.0 and silent_k_max == 0.0 and silent_v_diff == 0.0 and silent_k_diff == 0.0, (
        f"silent token leak: v_max={silent_v_max} k_max={silent_k_max} v_diff={silent_v_diff} k_diff={silent_k_diff}"
    )

    out = {
        "bn_count": bn_count,
        "ln_buffers": ln_bufs,
        "batch_invariance_max_abs": batch_inv_err,
        "silent_v_max": silent_v_max,
        "silent_k_max": silent_k_max,
        "silent_v_diff": silent_v_diff,
        "silent_k_diff": silent_k_diff,
        "status": "PASS",
    }
    print("[selfcheck DeltaGatedFunctionEncoder]", out, flush=True)
    return out


def make_train_plan(data: NativeData, atoms: np.ndarray, ctx: int, qry: int, seed: int) -> dict:
    """Deterministic disjoint ctx_a / ctx_b / qry plan inside data.parts['train']."""
    rng = np.random.default_rng(seed)
    p = data.parts["train"]
    ids, a, b, q, skipped = [], [], [], [], []
    need = 2 * ctx + qry
    for atom in np.asarray(atoms, dtype=np.int64):
        if active_image_count(p, int(atom)) < need:
            skipped.append(int(atom))
            continue
        sel = choose_rows(p, int(atom), need, rng)
        assert len(np.unique(p.image[sel])) == need
        ids.append(int(atom))
        a.append(sel[:ctx])
        b.append(sel[ctx : 2 * ctx])
        q.append(sel[2 * ctx :])
    return {
        "prefix": "train",
        "atoms": np.asarray(ids, dtype=np.int64),
        "a": a,
        "b": b,
        "q": q,
        "requested": len(atoms),
        "skipped_atoms": skipped,
    }


def _coord_stats(z: torch.Tensor) -> dict:
    zf = F.normalize(z.detach().float(), p=2, dim=-1)
    n = zf.shape[0]
    if n < 2:
        return {"mean": 0.0, "median": 0.0, "q90": 0.0, "q10": 0.0}
    sim = zf @ zf.T
    tri = sim[torch.triu(torch.ones((n, n), dtype=torch.bool, device=zf.device), diagonal=1)]
    qs = torch.quantile(tri, torch.tensor([0.1, 0.5, 0.9], device=zf.device))
    return {
        "mean": round(float(tri.mean().item()), 5),
        "q10": round(float(qs[0].item()), 5),
        "median": round(float(qs[1].item()), 5),
        "q90": round(float(qs[2].item()), 5),
    }


@torch.no_grad()
def _rw_align_stats(data: NativeData, atoms: np.ndarray, r_hat: torch.Tensor, b_hat: torch.Tensor, w_hat: torch.Tensor) -> dict:
    ix = torch.as_tensor(atoms, dtype=torch.long, device=data.device)
    r_t, b_t, w_t = data.r[ix].float(), data.b[ix].float(), data.w[ix].float()
    r_cos = F.cosine_similarity(r_hat.float(), r_t, dim=-1, eps=1e-8)
    w_cos = F.cosine_similarity(w_hat.float(), w_t, dim=-1, eps=1e-8)
    return {
        "r_cos_mean": round(float(r_cos.mean().item()), 5),
        "r_abs_cos_mean": round(float(r_cos.abs().mean().item()), 5),
        "w_cos_mean": round(float(w_cos.mean().item()), 5),
        "w_abs_cos_mean": round(float(w_cos.abs().mean().item()), 5),
        "r_norm_mean": round(float(r_hat.float().norm(dim=-1).mean().item()), 5),
        "r_true_norm_mean": round(float(r_t.norm(dim=-1).mean().item()), 5),
        "w_norm_mean": round(float(w_hat.float().norm(dim=-1).mean().item()), 5),
        "w_true_norm_mean": round(float(w_t.norm(dim=-1).mean().item()), 5),
        "b_hat_mean": round(float(b_hat.float().mean().item()), 5),
        "b_true_mean": round(float(b_t.mean().item()), 5),
    }


@torch.no_grad()
def _summarize_pred_metrics(pred: torch.Tensor, target: torch.Tensor, swapped_pred: torch.Tensor) -> dict:
    # pred/target: [N, Q, T, D]
    n, q = pred.shape[:2]
    m = metrics(pred.reshape(n * q, *pred.shape[2:]), target.reshape(n * q, *target.shape[2:]))
    ms = metrics(swapped_pred.reshape(n * q, *swapped_pred.shape[2:]), target.reshape(n * q, *target.shape[2:]))
    rel_per_atom = m["rel"].reshape(n, q).mean(dim=1)
    return {
        "n_atoms": int(n),
        "rel": round(float(rel_per_atom.mean().item()), 5),
        "rel_median": round(float(rel_per_atom.median().item()), 5),
        "cos": round(float(m["cos"].mean().item()), 5),
        "optimal_positive_scale_rel": round(float(m["optimal_positive_scale_rel"].mean().item()), 5),
        "energy_ratio": round(float(m["energy_ratio"].mean().item()), 5),
        "swapped_rel": round(float(ms["rel"].mean().item()), 5),
        "swapped_cos": round(float(ms["cos"].mean().item()), 5),
    }


def _observe_gpu(data: NativeData, gpu_parts: dict, part: str, atoms, rows, *, need_delta: bool = True) -> Observation:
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
    ) if need_delta else torch.empty_like(h)
    return Observation(h, bg, d).reshape(n, c)


def _fast_episode(data: NativeData, gpu_parts: dict, atoms, ctx: int, qry: int, rng, *, need_ctx: bool = True):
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
    need = qry + (2 * ctx if need_ctx else 0)
    for atom, anchor in zip(atoms, anchors):
        sel = choose_rows(p, int(atom), need, rng, include=anchor)
        q_rows.append(sel[:qry])
        if need_ctx:
            a_rows.append(sel[qry : qry + ctx])
            b_rows.append(sel[qry + ctx :])
    oq = _observe_gpu(data, gpu_parts, "train", atoms, np.stack(q_rows))
    if not need_ctx:
        return None, None, oq
    oa = _observe_gpu(data, gpu_parts, "train", atoms, np.stack(a_rows))
    ob = _observe_gpu(data, gpu_parts, "train", atoms, np.stack(b_rows))
    return oa, ob, oq


def _observe_plan_query(data: NativeData, gpu_parts: dict, plan: dict, batch_size: int = 8):
    """Generator yielding (sl, atoms_sl, obs_qry) cleanly from GPU cache."""
    prefix = plan.get("prefix", "val")
    q_part = "train" if prefix == "train" else f"{prefix}_qry"
    atoms = plan["atoms"]
    for start in range(0, len(atoms), batch_size):
        sl = slice(start, start + batch_size)
        q_rows = np.stack(plan["q"][sl])
        yield sl, atoms[sl], _observe_gpu(data, gpu_parts, q_part, atoms[sl], q_rows)


@torch.no_grad()
def eval_direct_rw(data: NativeData, gpu_parts: dict, plan: dict, r_all: torch.Tensor, b_all: torch.Tensor, w_all: torch.Tensor,
                   atom_to_local: dict[int, int]) -> dict:
    atoms = plan["atoms"]
    locs = torch.tensor([atom_to_local[int(a)] for a in atoms], dtype=torch.long, device=data.device)
    r = r_all[locs]
    b = b_all[locs]
    w = w_all[locs]
    r_sw, b_sw, w_sw = r.roll(1, 0), b.roll(1, 0), w.roll(1, 0)

    preds, sws, tgts = [], [], []
    for sl, _a_sl, oq in _observe_plan_query(data, gpu_parts, plan, batch_size=8):
        with torch.autocast(device_type=data.device.type, enabled=False):
            h, bg = oq.h.float(), oq.background.float()
            a = quick_gelu(torch.einsum("bqtd,bd->bqt", h, r[sl]) + b[sl][:, None, None])
            p = ln_effect(bg, a[..., None] * w[sl][:, None, None, :], data.ln_weight, data.ln_bias, data.ln_eps)
            a_s = quick_gelu(torch.einsum("bqtd,bd->bqt", h, r_sw[sl]) + b_sw[sl][:, None, None])
            ps = ln_effect(bg, a_s[..., None] * w_sw[sl][:, None, None, :], data.ln_weight, data.ln_bias, data.ln_eps)
        preds.append(p.cpu())
        sws.append(ps.cpu())
        tgts.append(oq.delta.cpu())
    res = _summarize_pred_metrics(torch.cat(preds), torch.cat(tgts), torch.cat(sws))
    res["rw_align"] = _rw_align_stats(data, atoms, r, b, w)
    return res


@torch.no_grad()
def eval_free_z(data: NativeData, gpu_parts: dict, plan: dict, observer: NativeObserver, z_all: torch.Tensor,
                atom_to_local: dict[int, int]) -> dict:
    observer.eval()
    atoms = plan["atoms"]
    locs = torch.tensor([atom_to_local[int(a)] for a in atoms], dtype=torch.long, device=data.device)
    z = F.normalize(z_all[locs].float(), p=2, dim=-1, eps=1e-8)
    z_sw = z.roll(1, 0)
    preds, sws, tgts = [], [], []
    for sl, _a_sl, oq in _observe_plan_query(data, gpu_parts, plan, batch_size=8):
        preds.append(observer(z[sl], oq.h, oq.background).cpu())
        sws.append(observer(z_sw[sl], oq.h, oq.background).cpu())
        tgts.append(oq.delta.cpu())
    res = _summarize_pred_metrics(torch.cat(preds), torch.cat(tgts), torch.cat(sws))
    r_hat, b_hat, w_hat = observer.params_from_z(z)
    res["rw_align"] = _rw_align_stats(data, atoms, r_hat, b_hat, w_hat)
    res["coord_cos"] = _coord_stats(z)
    return res


@torch.no_grad()
def eval_enc_dec(
    data: NativeData,
    gpu_parts: dict,
    plan: dict,
    encoder: nn.Module,
    observer: NativeObserver,
    z_ref_map: dict[int, torch.Tensor] | None = None,
    batch_size: int = 8,
) -> tuple[dict, torch.Tensor]:
    encoder.eval()
    observer.eval()
    prefix = plan.get("prefix", "val")
    c_part = "train" if prefix == "train" else f"{prefix}_ctx"
    atoms = plan["atoms"]
    za_list, zb_list, z_list, preds, sws, tgts = [], [], [], [], [], []
    for start in range(0, len(atoms), batch_size):
        sl = slice(start, start + batch_size)
        a_sl = atoms[sl]
        oa = _observe_gpu(data, gpu_parts, c_part, a_sl, np.stack(plan["a"][sl]))
        ob = _observe_gpu(data, gpu_parts, c_part, a_sl, np.stack(plan["b"][sl]))
        za = encoder(oa)
        zb = encoder(ob)
        z = F.normalize(0.5 * (za + zb), p=2, dim=-1, eps=1e-8)
        za_list.append(za)
        zb_list.append(zb)
        z_list.append(z)
    za_all = torch.cat(za_list)
    zb_all = torch.cat(zb_list)
    z_all = torch.cat(z_list)
    z_sw_all = z_all.roll(1, 0)
    for sl, _a_sl, oq in _observe_plan_query(data, gpu_parts, plan, batch_size=batch_size):
        preds.append(observer(z_all[sl], oq.h, oq.background).cpu())
        sws.append(observer(z_sw_all[sl], oq.h, oq.background).cpu())
        tgts.append(oq.delta.cpu())
    res = _summarize_pred_metrics(torch.cat(preds), torch.cat(tgts), torch.cat(sws))
    res["context_cos"] = round(float((za_all * zb_all).sum(dim=-1).mean().item()), 5)
    res["coord_cos"] = _coord_stats(z_all)
    r_hat, b_hat, w_hat = observer.params_from_z(z_all)
    res["rw_align"] = _rw_align_stats(data, atoms, r_hat, b_hat, w_hat)
    if z_ref_map is not None and all(int(a) in z_ref_map for a in atoms):
        z_ref = torch.stack([z_ref_map[int(a)] for a in atoms]).to(z_all.device)
        res["cos_to_verified_B_z"] = round(float((z_all * z_ref).sum(dim=-1).mean().item()), 5)
    return res, z_all.detach()


def _fmt(name: str, tr: dict, val: dict, un: dict | None = None) -> str:
    s = (
        f"  [{name:16s}] "
        f"TR rel={tr['rel']:.4f} cos={tr['cos']:.4f} opt={tr['optimal_positive_scale_rel']:.4f} er={tr['energy_ratio']:.4f} | "
        f"VAL_IMG rel={val['rel']:.4f} cos={val['cos']:.4f} opt={val['optimal_positive_scale_rel']:.4f} er={val['energy_ratio']:.4f} "
        f"sw={val['swapped_rel']:.4f}"
    )
    if "coord_cos" in val:
        s += f" z_med={val['coord_cos']['median']:.3f}"
    if "context_cos" in val:
        s += f" ctx={val['context_cos']:.3f}"
    if "cos_to_verified_B_z" in val:
        s += f" cosB={val['cos_to_verified_B_z']:.3f}"
    if un is not None:
        s += f" | UNSEEN16 rel={un['rel']:.4f} cos={un['cos']:.4f} opt={un['optimal_positive_scale_rel']:.4f} er={un['energy_ratio']:.4f}"
    return s


def run_exp_A(
    name: str,
    data: NativeData,
    gpu_parts: dict,
    atoms_32: np.ndarray,
    atom_to_local: dict[int, int],
    plan_tr: dict,
    plan_val: dict,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    use_cosine: bool,
    r_scale: float,
    w_scale: float,
    seed: int,
    snaps: tuple[int, ...],
) -> dict:
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    k, d = len(atoms_32), data.r.shape[-1]
    r_p = nn.Parameter(torch.randn(k, d, device=data.device) * (1.0 if r_scale != 1.0 else (0.8 / math.sqrt(d))))
    w_p = nn.Parameter(torch.randn(k, d, device=data.device) * (1.0 if w_scale != 1.0 else (0.8 / math.sqrt(d))))
    b_p = nn.Parameter(torch.full((k,), -0.4, device=data.device))
    opt = torch.optim.AdamW([r_p, b_p, w_p], lr=lr, weight_decay=weight_decay)
    total_steps = epochs * math.ceil(k / 8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05) if use_cosine else None

    history = {}
    for ep in range(1, epochs + 1):
        order = rng.permutation(atoms_32)
        ep_loss = []
        for i in range(0, len(order), 8):
            ids = order[i : i + 8]
            _a, _b, oq = _fast_episode(data, gpu_parts, ids, 4, 4, rng, need_ctx=False)
            locs = torch.tensor([atom_to_local[int(a)] for a in ids], dtype=torch.long, device=data.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=data.device.type, enabled=False):
                h, bg = oq.h.float(), oq.background.float()
                r = r_p[locs] * r_scale
                w = w_p[locs] * w_scale
                b = b_p[locs]
                act = quick_gelu(torch.einsum("bqtd,bd->bqt", h, r) + b[:, None, None])
                pred = ln_effect(bg, act[..., None] * w[:, None, None, :], data.ln_weight, data.ln_bias, data.ln_eps)
            loss = prediction_loss(pred, oq.delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r_p, b_p, w_p], 2.0, error_if_nonfinite=True)
            opt.step()
            if sched is not None:
                sched.step()
            ep_loss.append(float(loss.detach()))
        if ep in snaps or ep == epochs:
            tr_m = eval_direct_rw(data, gpu_parts, plan_tr, r_p * r_scale, b_p, w_p * w_scale, atom_to_local)
            va_m = eval_direct_rw(data, gpu_parts, plan_val, r_p * r_scale, b_p, w_p * w_scale, atom_to_local)
            history[str(ep)] = {"loss": round(float(np.mean(ep_loss)), 5), "train": tr_m, "val_img": va_m}
            print(_fmt(f"{name}@{ep}", tr_m, va_m), flush=True)

    return {
        "name": name,
        "epochs": epochs,
        "lr": lr,
        "elapsed_s": round(time.time() - t0, 2),
        "snapshots": history,
        "final": history[str(epochs)],
    }


def run_exp_B(
    name: str,
    data: NativeData,
    gpu_parts: dict,
    atoms_32: np.ndarray,
    atom_to_local: dict[int, int],
    plan_tr: dict,
    plan_val: dict,
    *,
    epochs: int,
    z_lr: float,
    dec_lr: float,
    dec_wd: float,
    w_init_mult: float,
    use_cosine: bool,
    seed: int,
    snaps: tuple[int, ...],
) -> tuple[dict, NativeObserver, torch.Tensor]:
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    k = len(atoms_32)
    observer = NativeObserver(data.ln_weight, data.ln_bias, data.ln_eps, sphere_dim=64, width=256).to(data.device)
    if w_init_mult != 1.0:
        with torch.no_grad():
            observer.w.weight.mul_(w_init_mult)
    raw_z = nn.Parameter(torch.randn(k, 64, device=data.device))
    opt = torch.optim.AdamW(
        [
            {"params": [raw_z], "lr": z_lr, "weight_decay": 0.0},
            {"params": list(observer.parameters()), "lr": dec_lr, "weight_decay": dec_wd},
        ]
    )
    total_steps = epochs * math.ceil(k / 8)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=min(z_lr, dec_lr) * 0.05)
        if use_cosine
        else None
    )

    history = {}
    for ep in range(1, epochs + 1):
        observer.train()
        order = rng.permutation(atoms_32)
        ep_loss = []
        for i in range(0, len(order), 8):
            ids = order[i : i + 8]
            _a, _b, oq = _fast_episode(data, gpu_parts, ids, 4, 4, rng, need_ctx=False)
            locs = torch.tensor([atom_to_local[int(a)] for a in ids], dtype=torch.long, device=data.device)
            opt.zero_grad(set_to_none=True)
            z = F.normalize(raw_z[locs].float(), p=2, dim=-1, eps=1e-8)
            pred = observer(z, oq.h, oq.background)
            loss = prediction_loss(pred, oq.delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(observer.parameters()) + [raw_z], 2.0, error_if_nonfinite=True)
            opt.step()
            if sched is not None:
                sched.step()
            ep_loss.append(float(loss.detach()))
        if ep in snaps or ep == epochs:
            tr_m = eval_free_z(data, gpu_parts, plan_tr, observer, raw_z, atom_to_local)
            va_m = eval_free_z(data, gpu_parts, plan_val, observer, raw_z, atom_to_local)
            history[str(ep)] = {"loss": round(float(np.mean(ep_loss)), 5), "train": tr_m, "val_img": va_m}
            print(_fmt(f"{name}@{ep}", tr_m, va_m), flush=True)

    z_final = F.normalize(raw_z.detach().float(), p=2, dim=-1, eps=1e-8)
    return (
        {
            "name": name,
            "epochs": epochs,
            "z_lr": z_lr,
            "dec_lr": dec_lr,
            "w_init_mult": w_init_mult,
            "elapsed_s": round(time.time() - t0, 2),
            "snapshots": history,
            "final": history[str(epochs)],
        },
        observer,
        z_final,
    )


def run_exp_C(
    name: str,
    data: NativeData,
    gpu_parts: dict,
    atoms_32: np.ndarray,
    plan_tr: dict,
    plan_val: dict,
    plan_unseen: dict,
    *,
    encoder_kind: str,
    frozen_observer: NativeObserver | None,
    z_ref_map: dict[int, torch.Tensor] | None,
    epochs: int,
    lr: float,
    weight_decay: float,
    consistency: float,
    w_init_mult: float,
    use_cosine: bool,
    seed: int,
    snaps: tuple[int, ...],
) -> dict:
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokens = data.parts["train"].h.shape[1]
    d_model = data.r.shape[-1]

    if encoder_kind == "f1":
        encoder = FunctionEncoder(d_model=d_model, tokens=tokens, width=128, sphere_dim=64, heads=4, delta_gain=32.0).to(data.device)
    elif encoder_kind == "delta_gated":
        encoder = DeltaGatedFunctionEncoder(d_model=d_model, tokens=tokens, width=128, sphere_dim=64, heads=4, n_tok_q=8, delta_gain=32.0).to(data.device)
    else:
        raise ValueError(encoder_kind)

    if frozen_observer is not None:
        observer = copy.deepcopy(frozen_observer).to(data.device)
        for p in observer.parameters():
            p.requires_grad_(False)
        observer.eval()
        train_params = list(encoder.parameters())
    else:
        observer = NativeObserver(data.ln_weight, data.ln_bias, data.ln_eps, sphere_dim=64, width=256).to(data.device)
        if w_init_mult != 1.0:
            with torch.no_grad():
                observer.w.weight.mul_(w_init_mult)
        train_params = list(encoder.parameters()) + list(observer.parameters())

    model_wrap = SimpleNamespace(encoder=encoder, observer=observer)
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=weight_decay)
    total_steps = epochs * math.ceil(len(atoms_32) / 8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05) if use_cosine else None

    history = {}
    for ep in range(1, epochs + 1):
        encoder.train()
        if frozen_observer is None:
            observer.train()
        order = rng.permutation(atoms_32)
        ep_loss, ep_pred, ep_same, ep_gn = [], [], [], []
        for i in range(0, len(order), 8):
            ids = order[i : i + 8]
            oa, ob, oq = _fast_episode(data, gpu_parts, ids, 4, 4, rng, need_ctx=True)
            opt.zero_grad(set_to_none=True)
            loss, det = train_objective(model_wrap, oa, ob, oq, consistency_weight=consistency)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(train_params, 2.0, error_if_nonfinite=True)
            opt.step()
            if sched is not None:
                sched.step()
            ep_loss.append(float(loss.detach()))
            ep_pred.append(float(det["prediction"]))
            ep_same.append(float(det["same_view_cos"]))
            ep_gn.append(float(gn))
        if ep in snaps or ep == epochs:
            tr_m, _ = eval_enc_dec(data, gpu_parts, plan_tr, encoder, observer, z_ref_map=z_ref_map)
            va_m, _ = eval_enc_dec(data, gpu_parts, plan_val, encoder, observer, z_ref_map=z_ref_map)
            un_m, _ = eval_enc_dec(data, gpu_parts, plan_unseen, encoder, observer, z_ref_map=None)
            history[str(ep)] = {
                "loss": round(float(np.mean(ep_loss)), 5),
                "pred_loss": round(float(np.mean(ep_pred)), 5),
                "same_view_cos": round(float(np.mean(ep_same)), 5),
                "grad_norm_mean": round(float(np.mean(ep_gn)), 5),
                "train": tr_m,
                "val_img": va_m,
                "unseen16": un_m,
            }
            print(_fmt(f"{name}@{ep}", tr_m, va_m, un_m), flush=True)

    return {
        "name": name,
        "encoder_kind": encoder_kind,
        "frozen_decoder": frozen_observer is not None,
        "epochs": epochs,
        "lr": lr,
        "consistency": consistency,
        "w_init_mult": w_init_mult,
        "elapsed_s": round(time.time() - t0, 2),
        "snapshots": history,
        "final": history[str(epochs)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="A/B/C causal isolation on 32 real B10 primitives")
    p.add_argument("--work-dir", default="/root/autodl-tmp/native_mlp/outputs/native_mlp")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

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

    enc_check = selfcheck_delta_gated_encoder(device)

    data_args = SimpleNamespace(
        work_dir=args.work_dir,
        dictionary_ckpt=None,
        layer=10,
        seed=args.seed,
        max_shared=24,
        max_private=36,
        train_images=128,
        val_images=64,
        test_images=16,
        active_threshold=0.15,
        capture_batch=1,
        screen_images=4,
        screen_atoms=32,
    )
    t_start = time.time()
    data = build_native_data(data_args, device)
    print(f"[data] built in {time.time() - t_start:.1f}s | physical_oracle={len(data.provenance['physical_forward_ablation_oracle'])} checks passed", flush=True)
    gpu_parts = {
        k: (data.parts[k].h.to(device, non_blocking=False), data.parts[k].full.to(device, non_blocking=False))
        for k in ("train", "val_ctx", "val_qry")
    }
    mb = sum((h.numel() + f.numel()) * 4 for h, f in gpu_parts.values()) / (1024 ** 2)
    print(f"[gpu_cache] cached train/val_ctx/val_qry on {device} ({mb:.1f} MiB)", flush=True)

    # Strictly random uniform sampling within train-eligible atoms (NO w_cos filtering!)
    rng = np.random.default_rng(args.seed)
    sel_32, sel_u16 = [], []
    need_32 = (8, 12, 12)
    need_u16 = (4, 6, 6)
    kind_stats = {}
    for k_id, (n32, nu) in enumerate(zip(need_32, need_u16)):
        pool = np.flatnonzero(data.kind == k_id)
        elig = np.asarray([a for a in pool if active_image_count(data.parts["train"], int(a)) >= 16], dtype=np.int64)
        kind_stats[str(k_id)] = {"candidate": int(len(pool)), "eligible_train_16": int(len(elig))}
        if len(elig) < n32 + nu:
            raise RuntimeError(f"kind {k_id}: need {n32+nu} eligible atoms, got {len(elig)}")
        perm = rng.permutation(elig)
        sel_32.extend(perm[:n32].tolist())
        sel_u16.extend(perm[n32 : n32 + nu].tolist())

    atoms_32 = np.asarray(sel_32, dtype=np.int64)
    atoms_u16 = np.asarray(sel_u16, dtype=np.int64)
    assert not (set(atoms_32.tolist()) & set(atoms_u16.tolist()))
    atom_to_local = {int(a): i for i, a in enumerate(atoms_32)}

    plan_tr = make_train_plan(data, atoms_32, ctx=4, qry=8, seed=args.seed + 10)
    plan_val = eval_plan(data, atoms_32, "val", ctx=4, qry=8, seed=args.seed + 11)
    plan_val["prefix"] = "val"
    plan_u16 = eval_plan(data, atoms_u16, "val", ctx=4, qry=8, seed=args.seed + 12)
    plan_u16["prefix"] = "val"
    print(
        f"[plans] train32={len(plan_tr['atoms'])}/{len(atoms_32)} (skip={len(plan_tr['skipped_atoms'])}) | "
        f"val_img32={len(plan_val['atoms'])}/{len(atoms_32)} (skip={len(plan_val['skipped_atoms'])}) | "
        f"unseen16={len(plan_u16['atoms'])}/{len(atoms_u16)} (skip={len(plan_u16['skipped_atoms'])})",
        flush=True,
    )
    if len(plan_val["atoms"]) < 24 or len(plan_u16["atoms"]) < 12:
        raise RuntimeError("too many atoms skipped in val plans; increase val_images")

    d = data.r.shape[-1]
    snaps_a = (1, 20, 80, 200, 400, 800)
    snaps_b = (1, 20, 80, 200, 400, 800)
    snaps_c = (1, 20, 80, 200, 400, 600)

    print("\n=== EXPERIMENT A: Direct Per-Atom Native RW (no Encoder, no 64D) ===", flush=True)
    res_a1 = run_exp_A(
        "A1_f1_lr80", data, gpu_parts, atoms_32, atom_to_local, plan_tr, plan_val,
        epochs=80, lr=3e-4, weight_decay=0.0, use_cosine=False,
        r_scale=1.0, w_scale=1.0, seed=args.seed + 20, snaps=(1, 20, 80),
    )
    res_a2 = run_exp_A(
        "A2_direct_rw", data, gpu_parts, atoms_32, atom_to_local, plan_tr, plan_val,
        epochs=800, lr=1e-2, weight_decay=0.0, use_cosine=True,
        r_scale=0.8 / math.sqrt(d), w_scale=0.2 / math.sqrt(d), seed=args.seed + 21, snaps=snaps_a,
    )

    print("\n=== EXPERIMENT B: Free z in S^63 + F1 NativeObserver (no Encoder) ===", flush=True)
    res_b1, obs_b1, z_b1 = run_exp_B(
        "B1_f1_default", data, gpu_parts, atoms_32, atom_to_local, plan_tr, plan_val,
        epochs=800, z_lr=3e-4, dec_lr=3e-4, dec_wd=1e-4, w_init_mult=1.0,
        use_cosine=False, seed=args.seed + 30, snaps=snaps_b,
    )
    res_b2, obs_b2, z_b2 = run_exp_B(
        "B2_calibrated", data, gpu_parts, atoms_32, atom_to_local, plan_tr, plan_val,
        epochs=800, z_lr=5e-3, dec_lr=1e-3, dec_wd=1e-4, w_init_mult=0.25,
        use_cosine=True, seed=args.seed + 31, snaps=snaps_b,
    )

    if res_b2["final"]["val_img"]["rel"] <= res_b1["final"]["val_img"]["rel"]:
        verified_name, verified_obs, verified_z, verified_rel = "B2_calibrated", obs_b2, z_b2, res_b2["final"]["val_img"]["rel"]
    else:
        verified_name, verified_obs, verified_z, verified_rel = "B1_f1_default", obs_b1, z_b1, res_b1["final"]["val_img"]["rel"]
    print(f"[verified_B] selected {verified_name} (val_img rel={verified_rel:.4f})", flush=True)
    z_ref_map = {int(a): verified_z[i].detach() for i, a in enumerate(atoms_32)}

    print("\n=== EXPERIMENT C: Encoder + Decoder (C1 F1 vs C2 DeltaGated) ===", flush=True)
    res_c1_fr = run_exp_C(
        "C1_frozen", data, gpu_parts, atoms_32, plan_tr, plan_val, plan_u16,
        encoder_kind="f1", frozen_observer=verified_obs, z_ref_map=z_ref_map,
        epochs=600, lr=3e-4, weight_decay=1e-4, consistency=0.05, w_init_mult=1.0,
        use_cosine=False, seed=args.seed + 40, snaps=snaps_c,
    )
    res_c1_jt = run_exp_C(
        "C1_joint", data, gpu_parts, atoms_32, plan_tr, plan_val, plan_u16,
        encoder_kind="f1", frozen_observer=None, z_ref_map=None,
        epochs=600, lr=3e-4, weight_decay=1e-4, consistency=0.05, w_init_mult=1.0,
        use_cosine=False, seed=args.seed + 41, snaps=snaps_c,
    )
    res_c2_fr = run_exp_C(
        "C2_frozen", data, gpu_parts, atoms_32, plan_tr, plan_val, plan_u16,
        encoder_kind="delta_gated", frozen_observer=verified_obs, z_ref_map=z_ref_map,
        epochs=600, lr=1e-3, weight_decay=1e-4, consistency=0.0, w_init_mult=1.0,
        use_cosine=True, seed=args.seed + 42, snaps=snaps_c,
    )
    res_c2_jt = run_exp_C(
        "C2_joint", data, gpu_parts, atoms_32, plan_tr, plan_val, plan_u16,
        encoder_kind="delta_gated", frozen_observer=None, z_ref_map=None,
        epochs=600, lr=1e-3, weight_decay=1e-4, consistency=0.0, w_init_mult=0.25,
        use_cosine=True, seed=args.seed + 43, snaps=snaps_c,
    )

    report = {
        "seed": args.seed,
        "elapsed_total_s": round(time.time() - t_start, 2),
        "delta_gated_selfcheck": enc_check,
        "physical_forward_ablation": data.provenance["physical_forward_ablation_oracle"],
        "kind_stats": kind_stats,
        "atoms_32_global_ids": data.atom_ids[atoms_32].tolist(),
        "atoms_32_kinds": data.kind[atoms_32].tolist(),
        "atoms_u16_global_ids": data.atom_ids[atoms_u16].tolist(),
        "atoms_u16_kinds": data.kind[atoms_u16].tolist(),
        "plan_coverage": {
            "train32": {"eval": len(plan_tr["atoms"]), "req": len(atoms_32), "skipped": plan_tr["skipped_atoms"]},
            "val_img32": {"eval": len(plan_val["atoms"]), "req": len(atoms_32), "skipped": plan_val["skipped_atoms"]},
            "unseen16": {"eval": len(plan_u16["atoms"]), "req": len(atoms_u16), "skipped": plan_u16["skipped_atoms"]},
        },
        "verified_B": verified_name,
        "experiments": {
            "A1_f1_lr80": res_a1,
            "A2_direct_rw": res_a2,
            "B1_f1_default": res_b1,
            "B2_calibrated": res_b2,
            "C1_frozen": res_c1_fr,
            "C1_joint": res_c1_jt,
            "C2_frozen": res_c2_fr,
            "C2_joint": res_c2_jt,
        },
    }
    _save_json(out / "report.json", report)
    print(f"\nSaved isolate_abc report to {out / 'report.json'} in {report['elapsed_total_s']}s", flush=True)


if __name__ == "__main__":
    main()
