"""Three supplementary C2/B2 audits requested after A/B/C isolation.

1. Frozen-Decoder multi-restart Free-z optimization on UNSEEN16 (dev_diagnostic_set)
   and Seen-32 (positive control), optimizing strictly on val_ctx and evaluating on
   globally disjoint val_qry.
2. Exact FP64 SVD & subspace projection residual audit of NativeObserver output
   matrices (W_w, W_r), empirical net outputs over S^63, and teacher-32 span across
   all 5,504 Stage-1 B10 dictionary atoms (Seen-32 / Unseen-16 / Rest-5456).
3. Untrained Step-0 C2 vs Trained C2_frozen vs Trained C2_joint (+ B2_free_z on Seen-32)
   exhaustive same-pool native donor substitution and pairwise functional/gate geometry
   correlation audit.

Zero modifications to existing F1 files or Stage-1 checkpoints.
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
    NativeObserver,
    Observation,
    ln_effect,
    metrics,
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
)
from .isolate_abc import (
    DeltaGatedFunctionEncoder,
    _coord_stats,
    _fast_episode,
    _observe_gpu,
    _observe_plan_query,
    _rw_align_stats,
    _save_json,
    _summarize_pred_metrics,
    eval_enc_dec,
    make_train_plan,
    run_exp_B,
)


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-tie ranks (scipy-free)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = r
        i = j + 1
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return 0.0
    rx, ry = _rankdata(x), _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 1e-12 else 0.0


def _per_atom_pred_loss(pred: torch.Tensor, target: torch.Tensor, min_energy: float = 1e-12) -> torch.Tensor:
    """Exact F1 prediction_loss per atom [B], averaged over Q images."""
    p, y = pred.float().flatten(-2), target.float().flatten(-2)
    energy = y.square().sum(-1)
    rel = (p - y).square().sum(-1) / energy.clamp_min(min_energy)
    direction = 1.0 - F.cosine_similarity(p, y, dim=-1, eps=1e-8)
    log_ratio = 0.5 * (p.square().sum(-1).clamp_min(1e-12).log() - energy.clamp_min(min_energy).log())
    amp = F.smooth_l1_loss(log_ratio, torch.zeros_like(log_ratio), reduction="none")
    return (rel + direction + 0.25 * amp).mean(dim=-1)


def train_c2(
    name: str,
    data: NativeData,
    gpu_parts: dict,
    atoms_32: np.ndarray,
    plan_tr: dict,
    plan_val: dict,
    plan_unseen: dict,
    *,
    frozen_observer: NativeObserver | None,
    z_ref_map: dict[int, torch.Tensor] | None,
    epochs: int,
    lr: float,
    weight_decay: float,
    w_init_mult: float,
    seed: int,
) -> tuple[dict, DeltaGatedFunctionEncoder, NativeObserver]:
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokens = data.parts["train"].h.shape[1]
    d_model = data.r.shape[-1]

    encoder = DeltaGatedFunctionEncoder(
        d_model=d_model, tokens=tokens, width=128, sphere_dim=64, heads=4, n_tok_q=8, delta_gain=32.0
    ).to(data.device)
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    for _ep in range(1, epochs + 1):
        encoder.train()
        if frozen_observer is None:
            observer.train()
        order = rng.permutation(atoms_32)
        for i in range(0, len(order), 8):
            ids = order[i : i + 8]
            oa, ob, oq = _fast_episode(data, gpu_parts, ids, 4, 4, rng, need_ctx=True)
            opt.zero_grad(set_to_none=True)
            loss, _det = train_objective(model_wrap, oa, ob, oq, consistency_weight=0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()

    tr_m, _ = eval_enc_dec(data, gpu_parts, plan_tr, encoder, observer, z_ref_map=z_ref_map)
    va_m, _ = eval_enc_dec(data, gpu_parts, plan_val, encoder, observer, z_ref_map=z_ref_map)
    un_m, _ = eval_enc_dec(data, gpu_parts, plan_unseen, encoder, observer, z_ref_map=None)
    summary = {
        "name": name,
        "epochs": epochs,
        "elapsed_s": round(time.time() - t0, 2),
        "train": tr_m,
        "val_img": va_m,
        "unseen16": un_m,
    }
    print(
        f"[repro {name}] TR rel={tr_m['rel']:.4f} cos={tr_m['cos']:.4f} | "
        f"VAL_IMG rel={va_m['rel']:.4f} cos={va_m['cos']:.4f} | "
        f"UNSEEN16 rel={un_m['rel']:.4f} cos={un_m['cos']:.4f}",
        flush=True,
    )
    return summary, encoder.eval(), observer.eval()


# ---------------------------------------------------------------------------
# Audit 1: Frozen-Decoder Multi-Restart Free-z Optimization
# ---------------------------------------------------------------------------
def audit_frozen_decoder_free_z(
    label: str,
    data: NativeData,
    gpu_parts: dict,
    observer: NativeObserver,
    plan: dict,
    *,
    restarts: int = 8,
    steps: int = 500,
    lr: float = 3e-2,
    seed: int = 1000,
    z_ref: torch.Tensor | None = None,
) -> dict:
    t0 = time.time()
    obs_f = copy.deepcopy(observer).to(data.device).eval()
    for p in obs_f.parameters():
        p.requires_grad_(False)

    atoms = plan["atoms"]
    n = len(atoms)
    ctx_rows = np.concatenate([np.stack(plan["a"]), np.stack(plan["b"])], axis=1)  # [N, 8]
    qry_rows = np.stack(plan["q"])  # [N, 8]
    ctx_obs = _observe_gpu(data, gpu_parts, "val_ctx", atoms, ctx_rows)
    qry_obs = _observe_gpu(data, gpu_parts, "val_qry", atoms, qry_rows)

    all_z = []
    all_ctx_loss = []
    all_ctx_rel = []
    for r_idx in range(restarts):
        gen = torch.Generator(device=data.device).manual_seed(seed + r_idx * 97)
        raw_z = nn.Parameter(torch.randn((n, 64), device=data.device, generator=gen))
        opt = torch.optim.Adam([raw_z], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-3)
        for _st in range(steps):
            opt.zero_grad(set_to_none=True)
            z = F.normalize(raw_z.float(), p=2, dim=-1, eps=1e-8)
            pred = obs_f(z, ctx_obs.h, ctx_obs.background)
            loss_vec = _per_atom_pred_loss(pred, ctx_obs.delta)
            loss_vec.mean().backward()
            torch.nn.utils.clip_grad_norm_([raw_z], 5.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
        with torch.no_grad():
            zf = F.normalize(raw_z.detach().float(), p=2, dim=-1, eps=1e-8)
            p_ctx = obs_f(zf, ctx_obs.h, ctx_obs.background)
            l_ctx = _per_atom_pred_loss(p_ctx, ctx_obs.delta)
            m_ctx = metrics(p_ctx.reshape(n * 8, *p_ctx.shape[2:]), ctx_obs.delta.reshape(n * 8, *ctx_obs.delta.shape[2:]))
            r_ctx = m_ctx["rel"].reshape(n, 8).mean(dim=1)
            all_z.append(zf)
            all_ctx_loss.append(l_ctx)
            all_ctx_rel.append(r_ctx)

    # [R, N]
    loss_mat = torch.stack(all_ctx_loss, dim=0)
    rel_mat = torch.stack(all_ctx_rel, dim=0)
    z_mat = torch.stack(all_z, dim=0)  # [R, N, 64]
    # Select best restart per atom strictly using val_ctx loss (ZERO val_qry access)
    best_r = loss_mat.argmin(dim=0)  # [N]
    z_best = z_mat[best_r, torch.arange(n, device=data.device)]  # [N, 64]
    z_sw = z_best.roll(1, 0)

    with torch.no_grad():
        pc = obs_f(z_best, ctx_obs.h, ctx_obs.background)
        pcs = obs_f(z_sw, ctx_obs.h, ctx_obs.background)
        pq = obs_f(z_best, qry_obs.h, qry_obs.background)
        pqs = obs_f(z_sw, qry_obs.h, qry_obs.background)
        ctx_m = _summarize_pred_metrics(pc.cpu(), ctx_obs.delta.cpu(), pcs.cpu())
        qry_m = _summarize_pred_metrics(pq.cpu(), qry_obs.delta.cpu(), pqs.cpu())
        r_hat, b_hat, w_hat = obs_f.params_from_z(z_best)
        rw_m = _rw_align_stats(data, atoms, r_hat, b_hat, w_hat)
        # Also per-atom restart stability
        ctx_rel_atom_best = rel_mat[best_r, torch.arange(n, device=data.device)]
        res = {
            "label": label,
            "n_atoms": int(n),
            "restarts": int(restarts),
            "steps": int(steps),
            "elapsed_s": round(time.time() - t0, 2),
            "restart_ctx_loss_mean": round(float(loss_mat.mean().item()), 5),
            "restart_ctx_loss_best_mean": round(float(loss_mat.min(dim=0).values.mean().item()), 5),
            "restart_ctx_rel_mean": round(float(rel_mat.mean().item()), 5),
            "restart_ctx_rel_worst_atom_mean": round(float(rel_mat.max(dim=0).values.mean().item()), 5),
            "restart_ctx_rel_best_atom_mean": round(float(ctx_rel_atom_best.mean().item()), 5),
            "restart_ctx_rel_std_across_restarts": round(float(rel_mat.std(dim=0).mean().item()), 5),
            "val_ctx": ctx_m,
            "val_qry": qry_m,
            "coord_cos": _coord_stats(z_best),
            "rw_align": rw_m,
        }
        if z_ref is not None:
            zr = F.normalize(z_ref.detach().float().to(data.device), p=2, dim=-1)
            cos_ref = (z_best * zr).sum(dim=-1)
            res["cos_to_ref_z_mean"] = round(float(cos_ref.mean().item()), 5)
            res["cos_to_ref_z_median"] = round(float(cos_ref.median().item()), 5)
            res["cos_to_ref_z_min"] = round(float(cos_ref.min().item()), 5)
    print(
        f"[Audit1 {label:22s}] ctx_rel={ctx_m['rel']:.4f} (cos={ctx_m['cos']:.4f}) | "
        f"QRY rel={qry_m['rel']:.4f} (med={qry_m['rel_median']:.4f}) cos={qry_m['cos']:.4f} "
        f"opt={qry_m['optimal_positive_scale_rel']:.4f} er={qry_m['energy_ratio']:.4f} sw={qry_m['swapped_rel']:.4f} | "
        f"w_cos={rw_m['w_cos_mean']:.4f} r_cos={rw_m['r_cos_mean']:.4f}"
        + (f" cosB={res['cos_to_ref_z_mean']:.4f}" if z_ref is not None else ""),
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Audit 2: Exact FP64 SVD & Subspace Projection Audit across all 5,504 atoms
# ---------------------------------------------------------------------------
def _spectrum_stats(s: torch.Tensor) -> dict:
    s2 = s.square()
    total = float(s2.sum().item())
    if total <= 0:
        return {"rank": 0, "pr_eff_rank": 0.0, "ent_eff_rank": 0.0, "cum": {}}
    p = s2 / total
    p_nz = p[p > 0]
    pr = float((s2.sum().square() / s2.square().sum()).item())
    ent = float(torch.exp(-(p_nz * p_nz.log()).sum()).item())
    tol = float(s.max().item()) * 1e-10
    cum = {str(k): round(float(p[: min(k, len(p))].sum().item()), 6) for k in (16, 32, 64, 128, 256)}
    return {
        "matrix_rank": int((s > tol).sum().item()),
        "pr_eff_rank": round(pr, 3),
        "ent_eff_rank": round(ent, 3),
        "sigma_max": round(float(s[0].item()), 6),
        "sigma_32": round(float(s[min(31, len(s) - 1)].item()), 6),
        "sigma_min": round(float(s[-1].item()), 6),
        "cum_energy": cum,
    }


def _proj_energy(V: torch.Tensor, Q: torch.Tensor) -> dict:
    """V: [N, D] FP64, Q: [D, r] orthonormal columns FP64."""
    v_sq = V.square().sum(dim=1).clamp_min(1e-24)
    coef = V @ Q  # [N, r]
    p_sq = coef.square().sum(dim=1).clamp_max(v_sq)
    frac = p_sq / v_sq
    max_cos = frac.clamp_min(0.0).sqrt()
    return {
        "mean_proj_energy": round(float(frac.mean().item()), 5),
        "median_proj_energy": round(float(frac.median().item()), 5),
        "q10_proj_energy": round(float(torch.quantile(frac, 0.1).item()), 5),
        "q90_proj_energy": round(float(torch.quantile(frac, 0.9).item()), 5),
        "mean_max_cos": round(float(max_cos.mean().item()), 5),
        "mean_rel_residual_sq": round(float((1.0 - frac).mean().item()), 5),
    }


def _affine_lstsq_residual(V: torch.Tensor, W: torch.Tensor, b: torch.Tensor, scale: float) -> dict:
    """Exact affine least-squares residual: min_u ||scale*(W u + b) - v||^2 / ||v||^2."""
    # V: [N, 768], W: [768, 256], b: [768]
    rhs = (V / scale - b[None, :]).T  # [768, N]
    sol = torch.linalg.lstsq(W, rhs).solution  # [256, N]
    pred = scale * (W @ sol + b[:, None])  # [768, N]
    err_sq = (pred.T - V).square().sum(dim=1)
    v_sq = V.square().sum(dim=1).clamp_min(1e-24)
    rel = err_sq / v_sq
    cos = F.cosine_similarity(pred.T, V, dim=-1, eps=1e-12)
    return {
        "mean_rel_residual_sq": round(float(rel.mean().item()), 6),
        "median_rel_residual_sq": round(float(rel.median().item()), 6),
        "mean_max_cos": round(float(cos.mean().item()), 6),
    }


def _orthonormal_basis_from_rows(X: torch.Tensor, tol_ratio: float = 1e-10) -> tuple[torch.Tensor, torch.Tensor]:
    # X: [M, D] FP64
    _u, s, vh = torch.linalg.svd(X, full_matrices=False)
    keep = s > (s[0] * tol_ratio)
    return vh[keep].T.contiguous(), s


@torch.no_grad()
def audit_subspace_svd(
    data: NativeData,
    observers: dict[str, NativeObserver],
    seen_global: np.ndarray,
    unseen_global: np.ndarray,
    *,
    n_samples: int = 4096,
    seed: int = 2026,
) -> dict:
    from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary

    ckpt = data.provenance["dictionary_ckpt"]
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location="cpu")
    layer = dictionary.layers[data.provenance["layer"] - 1]
    r_all = layer.r.detach().double()
    w_all = layer.w.detach().double()
    n_total = w_all.shape[0]
    seen_idx = torch.as_tensor(seen_global, dtype=torch.long)
    unseen_idx = torch.as_tensor(unseen_global, dtype=torch.long)
    used_mask = torch.zeros(n_total, dtype=torch.bool)
    used_mask[seen_idx] = True
    used_mask[unseen_idx] = True
    rest_idx = torch.nonzero(~used_mask, as_tuple=False).squeeze(-1)

    groups_true = {
        "w": {
            "seen_32": w_all[seen_idx],
            "unseen_16_dev": w_all[unseen_idx],
            "rest_all": w_all[rest_idx],
        },
        "r": {
            "seen_32": r_all[seen_idx],
            "unseen_16_dev": r_all[unseen_idx],
            "rest_all": r_all[rest_idx],
        },
    }
    teacher_basis = {}
    for role in ("w", "r"):
        qt, st = _orthonormal_basis_from_rows(groups_true[role]["seen_32"])
        teacher_basis[role] = (qt, st)

    # Sample uniform Z on S^63
    gen = torch.Generator(device=data.device).manual_seed(seed)
    z_samp = F.normalize(torch.randn((n_samples, 64), device=data.device, generator=gen), p=2, dim=-1)

    out = {
        "n_total_b10_atoms": int(n_total),
        "n_seen": int(len(seen_idx)),
        "n_unseen_dev": int(len(unseen_idx)),
        "n_rest": int(len(rest_idx)),
        "teacher32_true_spectrum": {
            role: _spectrum_stats(teacher_basis[role][1]) for role in ("w", "r")
        },
        "teacher32_span_projections": {
            role: {
                gname: _proj_energy(vecs, teacher_basis[role][0])
                for gname, vecs in groups_true[role].items()
            }
            for role in ("w", "r")
        },
        "observers": {},
    }

    for obs_name, obs in observers.items():
        # Run BOTH net and final 768x256 linear head in true FP64 so FP32 roundoff
        # never inflates centered empirical output rank above 256.
        obs_64 = copy.deepcopy(obs).to(data.device).double().eval()
        z_samp64 = z_samp.double()
        u_hidden = obs_64.net(z_samp64 * math.sqrt(64.0)).detach().cpu()
        _, su, _ = torch.linalg.svd(u_hidden - u_hidden.mean(dim=0, keepdim=True), full_matrices=False)
        r_out = ((u_hidden @ obs_64.r.weight.detach().double().cpu().T) + obs_64.r.bias.detach().double().cpu()) * float(obs_64.head_scale)
        w_out = ((u_hidden @ obs_64.w.weight.detach().double().cpu().T) + obs_64.w.bias.detach().double().cpu()) * float(obs_64.head_scale)
        emp_outputs = {"w": w_out, "r": r_out}
        obs_cpu = obs_64

        rec = {"hidden_u_centered_spectrum": _spectrum_stats(su), "heads": {}}
        for role in ("w", "r"):
            head = getattr(obs_cpu, role)
            W = head.weight.detach().double().cpu()  # [768, 256]
            b = head.bias.detach().double().cpu()    # [768]
            scale = float(obs_cpu.head_scale)
            U_w, S_w, _Vh_w = torch.linalg.svd(W, full_matrices=False)
            Q_col256 = U_w[:, :256]
            Q_top32 = U_w[:, :32]
            Q_emp, S_emp = _orthonormal_basis_from_rows(emp_outputs[role])
            Q_emp_c, S_emp_c = _orthonormal_basis_from_rows(emp_outputs[role] - emp_outputs[role].mean(dim=0, keepdim=True))
            # Alignment between top-32 singular subspace of W and teacher-32 true span
            pc_vals = torch.linalg.svdvals(Q_top32.T @ teacher_basis[role][0])

            proj = {}
            for gname, vecs in groups_true[role].items():
                proj[gname] = {
                    "col_W_256": _proj_energy(vecs, Q_col256),
                    "affine_lstsq_W_b": _affine_lstsq_residual(vecs, W, b, scale),
                    "top32_svd_W": _proj_energy(vecs, Q_top32),
                    "empirical_net_span": _proj_energy(vecs, Q_emp),
                    "teacher32_span": _proj_energy(vecs, teacher_basis[role][0]),
                }
            rec["heads"][role] = {
                "W_spectrum": _spectrum_stats(S_w),
                "bias_norm": round(float(b.norm().item()), 6),
                "head_scale": round(scale, 8),
                "empirical_output_spectrum": _spectrum_stats(S_emp),
                "empirical_output_centered_spectrum": _spectrum_stats(S_emp_c),
                "empirical_output_rank": int(Q_emp.shape[1]),
                "top32_svd_vs_teacher32_mean_sq_cos": round(float(pc_vals.square().mean().item()), 5),
                "projections": proj,
            }
            print(
                f"[Audit2 {obs_name:16s} {role}] rank(W)={rec['heads'][role]['W_spectrum']['matrix_rank']} "
                f"pr={rec['heads'][role]['W_spectrum']['pr_eff_rank']:.1f} "
                f"pr_emp_c={rec['heads'][role]['empirical_output_centered_spectrum']['pr_eff_rank']:.1f} | "
                f"col256 proj(seen/unseen/rest)="
                f"{proj['seen_32']['col_W_256']['mean_proj_energy']:.3f}/"
                f"{proj['unseen_16_dev']['col_W_256']['mean_proj_energy']:.3f}/"
                f"{proj['rest_all']['col_W_256']['mean_proj_energy']:.3f} | "
                f"top32(seen/unseen/rest)="
                f"{proj['seen_32']['top32_svd_W']['mean_proj_energy']:.3f}/"
                f"{proj['unseen_16_dev']['top32_svd_W']['mean_proj_energy']:.3f}/"
                f"{proj['rest_all']['top32_svd_W']['mean_proj_energy']:.3f} | "
                f"teacher32(unseen/rest)="
                f"{proj['unseen_16_dev']['teacher32_span']['mean_proj_energy']:.3f}/"
                f"{proj['rest_all']['teacher32_span']['mean_proj_energy']:.3f}",
                flush=True,
            )
        out["observers"][obs_name] = rec
    return out


# ---------------------------------------------------------------------------
# Audit 3: Untrained Step-0 C2 vs Trained C2 / B2 Neighbor & Donor Substitution
# ---------------------------------------------------------------------------
@torch.no_grad()
def _encode_pool_val_ctx(data: NativeData, gpu_parts: dict, encoder: nn.Module, plan: dict) -> torch.Tensor:
    encoder.eval()
    atoms = plan["atoms"]
    zs = []
    for start in range(0, len(atoms), 16):
        sl = slice(start, start + 16)
        oa = _observe_gpu(data, gpu_parts, "val_ctx", atoms[sl], np.stack(plan["a"][sl]))
        ob = _observe_gpu(data, gpu_parts, "val_ctx", atoms[sl], np.stack(plan["b"][sl]))
        za = encoder(oa)
        zb = encoder(ob)
        zs.append(F.normalize(0.5 * (za + zb), p=2, dim=-1, eps=1e-8))
    return torch.cat(zs, dim=0)


@torch.no_grad()
def _exhaustive_donor_matrices(data: NativeData, gpu_parts: dict, plan: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full [N, N] (target i, donor j) matrices on target i's 8 disjoint val_qry images."""
    atoms = plan["atoms"]
    n = len(atoms)
    rel_mat = np.full((n, n), np.nan, dtype=np.float64)
    cos_mat = np.full((n, n), np.nan, dtype=np.float64)
    opt_mat = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        ti = int(atoms[i])
        oq = _observe_gpu(data, gpu_parts, "val_qry", np.array([ti]), np.stack([plan["q"][i]]))  # [1, Q, T, D]
        q_h = oq.h.expand(n, -1, -1, -1)
        q_bg = oq.background.expand(n, -1, -1, -1)
        q_d = oq.delta.expand(n, -1, -1, -1)
        donor_idx = torch.as_tensor(atoms, dtype=torch.long, device=data.device)
        # Chunk donor forward to keep VRAM modest
        rels, coss, opts = [], [], []
        for s in range(0, n, 16):
            sl = slice(s, min(s + 16, n))
            d_sl = donor_idx[sl]
            r, b, w = data.r[d_sl], data.b[d_sl], data.w[d_sl]
            a = quick_gelu(torch.einsum("bqtd,bd->bqt", q_h[sl], r) + b[:, None, None])
            dp = ln_effect(q_bg[sl], a[..., None] * w[:, None, None, :], data.ln_weight, data.ln_bias, data.ln_eps)
            m = metrics(dp.reshape(-1, *dp.shape[2:]), q_d[sl].reshape(-1, *q_d.shape[2:]))
            q_cnt = oq.h.shape[1]
            rels.append(m["rel"].reshape(len(d_sl), q_cnt).mean(dim=1).cpu().numpy())
            coss.append(m["cos"].reshape(len(d_sl), q_cnt).mean(dim=1).cpu().numpy())
            opts.append(m["optimal_positive_scale_rel"].reshape(len(d_sl), q_cnt).mean(dim=1).cpu().numpy())
        rel_mat[i] = np.concatenate(rels)
        cos_mat[i] = np.concatenate(coss)
        opt_mat[i] = np.concatenate(opts)
    return rel_mat, cos_mat, opt_mat


def _summarize_donor_for_z(
    z: torch.Tensor,
    atoms: np.ndarray,
    data: NativeData,
    rel_mat: np.ndarray,
    cos_mat: np.ndarray,
    opt_mat: np.ndarray,
    mode: str,
) -> dict:
    zf = F.normalize(z.detach().float(), p=2, dim=-1).cpu().numpy()
    sim = zf @ zf.T
    n = len(atoms)
    nn_rel, nn_cos, nn_opt = [], [], []
    p_rel, p_cos, p_opt = [], [], []
    b_rel, b_cos, b_opt = [], [], []
    beat_rand, top3_hit = [], []
    for i in range(n):
        ti = int(atoms[i])
        tk = int(data.kind[ti])
        if mode == "same_membership":
            cands = [j for j in range(n) if j != i and bool((data.membership[:, ti] & data.membership[:, int(atoms[j])]).any())]
        elif mode == "cross_private":
            if tk == 0:
                continue
            opp = 2 if tk == 1 else 1
            cands = [j for j in range(n) if int(data.kind[int(atoms[j])]) == opp]
        else:
            raise ValueError(mode)
        if len(cands) < 2:
            continue
        c_arr = np.asarray(cands, dtype=np.int64)
        j_nn = int(c_arr[np.argmax(sim[i, c_arr])])
        r_c = rel_mat[i, c_arr]
        c_c = cos_mat[i, c_arr]
        o_c = opt_mat[i, c_arr]
        j_best_pos = np.argsort(r_c)[: min(3, len(c_arr))]
        nn_rel.append(float(rel_mat[i, j_nn]))
        nn_cos.append(float(cos_mat[i, j_nn]))
        nn_opt.append(float(opt_mat[i, j_nn]))
        p_rel.append(float(r_c.mean()))
        p_cos.append(float(c_c.mean()))
        p_opt.append(float(o_c.mean()))
        b_rel.append(float(r_c.min()))
        b_cos.append(float(c_c.max()))
        b_opt.append(float(o_c.min()))
        beat_rand.append(float(rel_mat[i, j_nn] < r_c.mean()))
        top3_hit.append(float(j_nn in c_arr[j_best_pos]))
    if not nn_rel:
        return {"n": 0}
    return {
        "n": int(len(nn_rel)),
        "nn_rel": round(float(np.mean(nn_rel)), 4),
        "pool_mean_rel": round(float(np.mean(p_rel)), 4),
        "pool_best_rel": round(float(np.mean(b_rel)), 4),
        "nn_true_cos": round(float(np.mean(nn_cos)), 4),
        "pool_mean_cos": round(float(np.mean(p_cos)), 4),
        "pool_best_cos": round(float(np.mean(b_cos)), 4),
        "nn_opt_scale_rel": round(float(np.mean(nn_opt)), 4),
        "pool_mean_opt_scale_rel": round(float(np.mean(p_opt)), 4),
        "pool_best_opt_scale_rel": round(float(np.mean(b_opt)), 4),
        "nn_beat_random_frac": round(float(np.mean(beat_rand)), 4),
        "nn_top3_oracle_hit": round(float(np.mean(top3_hit)), 4),
    }


@torch.no_grad()
def _pairwise_geometry_correlations(
    data: NativeData,
    gpu_parts: dict,
    atoms: np.ndarray,
    zs_dict: dict[str, torch.Tensor],
) -> dict:
    """Compute Spearman correlations between z_i^T z_j and true read-gate cos & co-active Delta cos."""
    n = len(atoms)
    pv = data.parts["val_qry"]
    gh, gfull = gpu_parts["val_qry"]
    # Pre-LN read gate over ALL val_qry rows (common physical pictures across both experts)
    gates = []
    ix = torch.as_tensor(atoms, dtype=torch.long, device=data.device)
    r_sub, b_sub = data.r[ix], data.b[ix]
    for h_ch in gh.split(32):
        g = quick_gelu(F.linear(h_ch, r_sub, b_sub))  # [chunk, T, N]
        gates.append(g.permute(2, 0, 1).reshape(n, -1).cpu())
    g_flat = torch.cat(gates, dim=1)  # [N, N_q*T]
    g_norm = F.normalize(g_flat, p=2, dim=-1)
    gate_cos = (g_norm @ g_norm.T).numpy()

    # Exact w_cos (diagnostic only, never trained on)
    w_norm = F.normalize(data.w[ix].float(), p=2, dim=-1)
    w_cos = (w_norm @ w_norm.T).cpu().numpy()

    # Exact co-active Delta cosine across shared active val_qry rows
    active_v = pv.active[:, atoms]  # [N_q, N]
    # Precompute delta vectors ONLY on each atom's active rows? Simpler: pick up to 8 co-active rows per pair with common active mask
    tri_i, tri_j = np.triu_indices(n, k=1)
    delta_cos_pairs = np.full(len(tri_i), np.nan, dtype=np.float64)
    abs_delta_cos_pairs = np.full(len(tri_i), np.nan, dtype=np.float64)
    # Build per-atom normalized residual-free? Wait: compute exact LN deltas in chunks over up to 24 physical rows where both active
    n_pairs = len(tri_i)
    # Cache per-row delta norm-normalized? Memory: N_q=256, N=96 -> batch per row!
    # Accumulate dot product and norms on co-active rows exactly:
    dot_sum = np.zeros((n, n), dtype=np.float64)
    cnt_mat = np.zeros((n, n), dtype=np.int64)
    for row_i in range(len(pv.h)):
        act_atoms = np.flatnonzero(active_v[row_i])
        if len(act_atoms) < 2:
            continue
        m_a = len(act_atoms)
        ga = torch.as_tensor(atoms[act_atoms], dtype=torch.long, device=data.device)
        hr = gh[row_i : row_i + 1].expand(m_a, -1, -1)
        fr = gfull[row_i : row_i + 1].expand(m_a, -1, -1)
        eff = native_effect_row(hr, data.r[ga], data.b[ga], data.w[ga])
        bg = fr - eff
        dm = (
            F.layer_norm(fr, (fr.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps)
            - F.layer_norm(bg, (bg.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps)
        ).flatten(1)
        du = F.normalize(dm, p=2, dim=-1, eps=1e-12)
        cmat = (du @ du.T).cpu().numpy()
        ix_grid = np.ix_(act_atoms, act_atoms)
        dot_sum[ix_grid] += cmat
        cnt_mat[ix_grid] += 1

    valid_pairs = cnt_mat[tri_i, tri_j] > 0
    delta_cos_pairs[valid_pairs] = dot_sum[tri_i[valid_pairs], tri_j[valid_pairs]] / cnt_mat[tri_i[valid_pairs], tri_j[valid_pairs]]
    abs_delta_cos_pairs[valid_pairs] = np.abs(delta_cos_pairs[valid_pairs])
    gate_pairs = gate_cos[tri_i, tri_j]
    w_pairs = w_cos[tri_i, tri_j]

    out = {
        "n_atoms": int(n),
        "n_total_pairs": int(n_pairs),
        "n_coactive_pairs": int(valid_pairs.sum()),
        "oracle_gate_cos_nn": round(float((gate_cos - 2.0 * np.eye(n)).max(axis=1).mean()), 4),
        "oracle_w_cos_nn": round(float((w_cos - 2.0 * np.eye(n)).max(axis=1).mean()), 4),
        "methods": {},
    }
    for name, z in zs_dict.items():
        zf = F.normalize(z.detach().float(), p=2, dim=-1).cpu().numpy()
        sim = zf @ zf.T
        sim_pairs = sim[tri_i, tri_j]
        nn_idx = np.argmax(sim - 2.0 * np.eye(n), axis=1)
        nn_g = float(gate_cos[np.arange(n), nn_idx].mean())
        nn_w = float(w_cos[np.arange(n), nn_idx].mean())
        nn_dc_vals = []
        for i in range(n):
            j = int(nn_idx[i])
            if cnt_mat[i, j] > 0:
                nn_dc_vals.append(dot_sum[i, j] / cnt_mat[i, j])
        out["methods"][name] = {
            "coord_cos": _coord_stats(z),
            "spearman_gate_cos": round(_spearman(sim_pairs, gate_pairs), 4),
            "spearman_coactive_delta_cos": round(_spearman(sim_pairs, delta_cos_pairs), 4),
            "spearman_coactive_abs_delta_cos": round(_spearman(sim_pairs, abs_delta_cos_pairs), 4),
            "spearman_w_cos_diag": round(_spearman(sim_pairs, w_pairs), 4),
            "nn1_mean_gate_cos": round(nn_g, 4),
            "nn1_mean_coactive_delta_cos": round(float(np.mean(nn_dc_vals)) if nn_dc_vals else 0.0, 4),
            "nn1_mean_w_cos_diag": round(nn_w, 4),
        }
    return out


def native_effect_row(h: torch.Tensor, r: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    g = quick_gelu(torch.einsum("ntd,nd->nt", h, r) + b[:, None])
    return g[..., None] * w[:, None, :]


def main() -> None:
    p = argparse.ArgumentParser(description="Supplementary C2/B2 audits (Free-z, SVD subspace, Untrained vs Trained neighbors)")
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

    t0 = time.time()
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
    data = build_native_data(data_args, device)
    gpu_parts = {
        k: (data.parts[k].h.to(device), data.parts[k].full.to(device))
        for k in ("train", "val_ctx", "val_qry")
    }

    # Exact same seed-42 atom split as isolate_abc.py
    rng = np.random.default_rng(args.seed)
    sel_32, sel_u16 = [], []
    for k_id, (n32, nu) in enumerate(zip((8, 12, 12), (4, 6, 6))):
        pool = np.flatnonzero(data.kind == k_id)
        elig = np.asarray([a for a in pool if active_image_count(data.parts["train"], int(a)) >= 16], dtype=np.int64)
        perm = rng.permutation(elig)
        sel_32.extend(perm[:n32].tolist())
        sel_u16.extend(perm[n32 : n32 + nu].tolist())
    atoms_32 = np.asarray(sel_32, dtype=np.int64)
    atoms_u16 = np.asarray(sel_u16, dtype=np.int64)
    atom_to_local = {int(a): i for i, a in enumerate(atoms_32)}

    plan_tr = make_train_plan(data, atoms_32, ctx=4, qry=8, seed=args.seed + 10)
    plan_val = eval_plan(data, atoms_32, "val", ctx=4, qry=8, seed=args.seed + 11)
    plan_val["prefix"] = "val"
    plan_u16 = eval_plan(data, atoms_u16, "val", ctx=4, qry=8, seed=args.seed + 12)
    plan_u16["prefix"] = "val"

    # Untrained Step-0 reference modules
    torch.manual_seed(args.seed + 42)
    enc_step0 = DeltaGatedFunctionEncoder(
        d_model=data.r.shape[-1], tokens=data.parts["train"].h.shape[1], width=128, sphere_dim=64, heads=4, n_tok_q=8, delta_gain=32.0
    ).to(device).eval()
    torch.manual_seed(args.seed + 31)
    obs_step0 = NativeObserver(data.ln_weight, data.ln_bias, data.ln_eps, sphere_dim=64, width=256).to(device).eval()

    print("\n=== Reproducing B2_calibrated, C2_frozen, C2_joint (seed=42) ===", flush=True)
    res_b2, obs_b2, z_b2 = run_exp_B(
        "B2_calibrated", data, gpu_parts, atoms_32, atom_to_local, plan_tr, plan_val,
        epochs=800, z_lr=5e-3, dec_lr=1e-3, dec_wd=1e-4, w_init_mult=0.25,
        use_cosine=True, seed=args.seed + 31, snaps=(800,),
    )
    z_ref_map = {int(a): z_b2[i].detach() for i, a in enumerate(atoms_32)}
    res_c2_fr, enc_c2_fr, _ = train_c2(
        "C2_frozen", data, gpu_parts, atoms_32, plan_tr, plan_val, plan_u16,
        frozen_observer=obs_b2, z_ref_map=z_ref_map, epochs=600, lr=1e-3, weight_decay=1e-4, w_init_mult=1.0, seed=args.seed + 42,
    )
    res_c2_jt, enc_c2_jt, obs_c2_jt = train_c2(
        "C2_joint", data, gpu_parts, atoms_32, plan_tr, plan_val, plan_u16,
        frozen_observer=None, z_ref_map=None, epochs=600, lr=1e-3, weight_decay=1e-4, w_init_mult=0.25, seed=args.seed + 43,
    )

    # ------------------------------------------------------------------
    # AUDIT 1: Frozen-Decoder Multi-Restart Free-z Optimization
    # ------------------------------------------------------------------
    print("\n=== AUDIT 1: Frozen-Decoder 8-Restart Free-z Optimization (opt on val_ctx, eval on val_qry) ===", flush=True)
    audit1 = {
        "B2_decoder_on_Seen32": audit_frozen_decoder_free_z(
            "B2_dec->Seen32", data, gpu_parts, obs_b2, plan_val, restarts=8, steps=500, lr=3e-2, seed=1001, z_ref=z_b2
        ),
        "B2_decoder_on_Unseen16_dev": audit_frozen_decoder_free_z(
            "B2_dec->Unseen16", data, gpu_parts, obs_b2, plan_u16, restarts=8, steps=500, lr=3e-2, seed=1002
        ),
        "C2joint_decoder_on_Seen32": audit_frozen_decoder_free_z(
            "C2jt_dec->Seen32", data, gpu_parts, obs_c2_jt, plan_val, restarts=8, steps=500, lr=3e-2, seed=1003
        ),
        "C2joint_decoder_on_Unseen16_dev": audit_frozen_decoder_free_z(
            "C2jt_dec->Unseen16", data, gpu_parts, obs_c2_jt, plan_u16, restarts=8, steps=500, lr=3e-2, seed=1004
        ),
    }

    # ------------------------------------------------------------------
    # AUDIT 2: Exact FP64 SVD & Subspace Projection Audit (5,504 atoms)
    # ------------------------------------------------------------------
    print("\n=== AUDIT 2: Exact FP64 SVD & Subspace Projection Audit across 5,504 B10 Atoms ===", flush=True)
    audit2 = audit_subspace_svd(
        data,
        {"untrained_step0": obs_step0, "B2_calibrated": obs_b2, "C2_joint": obs_c2_jt},
        data.atom_ids[atoms_32],
        data.atom_ids[atoms_u16],
        n_samples=4096,
        seed=2026,
    )

    # ------------------------------------------------------------------
    # AUDIT 3: Untrained Step-0 vs Trained C2 / B2 Neighbor & Donor Audit
    # ------------------------------------------------------------------
    print("\n=== AUDIT 3: Untrained Step-0 vs Trained C2 / B2 Functional Neighbor & Donor Substitution ===", flush=True)
    heldout_pool = np.setdiff1d(np.arange(len(data.atom_ids), dtype=np.int64), atoms_32)
    plan_heldout_all = eval_plan(data, heldout_pool, "val", ctx=4, qry=8, seed=args.seed + 51)
    plan_heldout_all["prefix"] = "val"
    plan_all = eval_plan(data, np.arange(len(data.atom_ids), dtype=np.int64), "val", ctx=4, qry=8, seed=args.seed + 52)
    plan_all["prefix"] = "val"

    audit3 = {}
    pool_specs = [
        ("seen_32", plan_val, True),
        ("unseen_16_dev", plan_u16, False),
        ("heldout_candidates", plan_heldout_all, False),
        ("all_supported", plan_all, False),
    ]
    for pool_name, pl, include_b2 in pool_specs:
        atoms_p = pl["atoms"]
        zs = {
            "C2_untrained_step0": _encode_pool_val_ctx(data, gpu_parts, enc_step0, pl),
            "C2_frozen_ep600": _encode_pool_val_ctx(data, gpu_parts, enc_c2_fr, pl),
            "C2_joint_ep600": _encode_pool_val_ctx(data, gpu_parts, enc_c2_jt, pl),
        }
        if include_b2:
            locs = torch.tensor([atom_to_local[int(a)] for a in atoms_p], dtype=torch.long, device=data.device)
            zs["B2_free_z"] = F.normalize(z_b2[locs].float(), p=2, dim=-1)

        rel_mat, cos_mat, opt_mat = _exhaustive_donor_matrices(data, gpu_parts, pl)
        donor = {}
        for mode in ("same_membership", "cross_private"):
            donor[mode] = {
                mname: _summarize_donor_for_z(z, atoms_p, data, rel_mat, cos_mat, opt_mat, mode)
                for mname, z in zs.items()
            }
        geom = _pairwise_geometry_correlations(data, gpu_parts, atoms_p, zs)
        audit3[pool_name] = {
            "requested": int(pl["requested"]),
            "evaluated": int(len(atoms_p)),
            "skipped": len(pl["skipped_atoms"]),
            "donor_substitution": donor,
            "pairwise_geometry": geom,
        }
        print(f"[Audit3 pool={pool_name} n={len(atoms_p)}/{pl['requested']}]", flush=True)
        for mname in zs:
            sm = donor["same_membership"][mname]
            gm = geom["methods"][mname]
            print(
                f"  {mname:18s} | same_mem nn_rel={sm.get('nn_rel')} (pool={sm.get('pool_mean_rel')}, best={sm.get('pool_best_rel')}, "
                f"beat={sm.get('nn_beat_random_frac')}) | spearman gate={gm['spearman_gate_cos']:+.3f} "
                f"d_cos={gm['spearman_coactive_delta_cos']:+.3f} |d_cos|={gm['spearman_coactive_abs_delta_cos']:+.3f} "
                f"w_cos={gm['spearman_w_cos_diag']:+.3f} | nn1 gate={gm['nn1_mean_gate_cos']:.3f} d_cos={gm['nn1_mean_coactive_delta_cos']:.3f}",
                flush=True,
            )

    report = {
        "seed": args.seed,
        "elapsed_total_s": round(time.time() - t0, 2),
        "roles": {"UNSEEN16": "dev_diagnostic_set"},
        "physical_forward_ablation": data.provenance["physical_forward_ablation_oracle"],
        "reproduction": {
            "B2_calibrated": res_b2["final"],
            "C2_frozen": res_c2_fr,
            "C2_joint": res_c2_jt,
        },
        "audit1_frozen_decoder_free_z": audit1,
        "audit2_subspace_svd": audit2,
        "audit3_neighbors_and_donors": audit3,
    }
    _save_json(out / "report.json", report)
    print(f"\nSaved audit report to {out / 'report.json'} in {report['elapsed_total_s']}s", flush=True)


if __name__ == "__main__":
    main()
