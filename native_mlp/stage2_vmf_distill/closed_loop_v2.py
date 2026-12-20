"""Stage-2 v2 Closed-Loop Deterministic Functional Space & 4-Gate (G1-G4) Evaluation Suite.

Key properties:
- Observations & evaluations use TRUE native expert computational states:
    B_{e,-k}(x) = B_e(x) - f_k(H_e(x))
    Delta_{e,k}(x) = LN_shared(B_e(x)) - LN_shared(B_{e,-k}(x))
- Deterministic spherical functional coordinates z_k = E_theta(C_k) in S^63 (early vMF paused).
- Zero BatchNorm, zero Task/Layer/Primitive ID, zero raw RW parameter input to Encoder/Predictor.
- Three controlled arms:
    Arm 0 (pred_only):       qset_dir_energy, lambda_geo = 0.0, lambda_same = 0.0, lambda_bi = 0.0
    Arm A (qset_rel+geo):    user exact qset_rel, lambda_geo = 2.0, lambda_same = 0.2, lambda_bi = 0.5
    Arm B (dir_energy+geo):  scale-stabilized exact-LN11 dir+energy, lambda_geo = 2.0, lambda_same = 0.2, lambda_bi = 0.5
- Reference ceilings on the exact same native states:
    64D Raw-RW PCA, 64D Func-PCA (Sigma_H^{1/2}-whitened), Free-z-32, Free-z-Full.
- Four strict gates on official Test-512 native expert states:
    G1 (Seen Functional Learnability)
    G2 (Unseen Primitive Generalization + Bilingual Shared Cross-Expert Transfer)
    G3 (Spatial Validity on Disjoint Co-Active Test-512 Pairs)
    G4 (C6 Sanity + 32-Anchor Expert-Masked 4->2 Native RW Distillation)
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon
import torch
import torch.nn as nn
from torch.nn import functional as F

from ..common.model_io import load_frozen_base_bundle
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision, quick_gelu_exact
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .models import (
    ClosedLoopFunctionalModel,
    FunctionalPredictor,
    collect_step_telemetry,
    compute_coactive_geo_loss,
    compute_query_set_prediction_loss,
)
from .probe_cache import (
    B10NativeAblationCache,
    apply_ln11_intervention,
    build_b10_native_ablation_cache,
    compute_expert_masked_group_delta,
    compute_native_ablation_deltas_batch,
    split_ctx_qry_full_range,
    split_full_range_contexts,
)


def _warmup_cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int = 150, min_frac: float = 0.1) -> float:
    if step <= warmup:
        return base_lr * float(step) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total_steps - warmup, 1))
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _fetch_native_episode(
    cache: B10NativeAblationCache,
    ctx_imgs: np.ndarray,
    qry_imgs: np.ndarray,
    atom_ids: np.ndarray,
    *,
    H_source: Optional[torch.Tensor] = None,
    B_source: Optional[torch.Tensor] = None,
    is_cars_source: Optional[torch.Tensor] = None,
):
    B, n_ctx = ctx_imgs.shape
    n_qry = qry_imgs.shape[1]
    hc, bc, ac, _ec, sc, dc = compute_native_ablation_deltas_batch(
        cache,
        torch.from_numpy(ctx_imgs.reshape(-1)).long(),
        torch.from_numpy(np.repeat(atom_ids, n_ctx)).long(),
        H_source=H_source, B_source=B_source, is_cars_source=is_cars_source,
    )
    hq, bq, aq, _eq, sq, dq = compute_native_ablation_deltas_batch(
        cache,
        torch.from_numpy(qry_imgs.reshape(-1)).long(),
        torch.from_numpy(np.repeat(atom_ids, n_qry)).long(),
        H_source=H_source, B_source=B_source, is_cars_source=is_cars_source,
    )
    T, D = int(hc.shape[1]), int(hc.shape[2])
    return (
        hc.reshape(B, n_ctx, T, D), bc.reshape(B, n_ctx, T, D), dc.reshape(B, n_ctx, T, D),
        ac.reshape(B, n_ctx, T), sc.reshape(B, n_ctx),
        hq.reshape(B, n_qry, T, D), bq.reshape(B, n_qry, T, D), dq.reshape(B, n_qry, T, D),
        aq.reshape(B, n_qry, T), sq.reshape(B, n_qry),
    )


def _sample_coactive_training_step(
    cache: B10NativeAblationCache,
    rng: np.random.Generator,
    *,
    n_anchors: int = 4,
    per_anchor: int = 6,
    n_ctx: int = 8,
    n_qry: int = 4,
    z_bank: Optional[torch.Tensor] = None,
    use_hard_mining: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample co-active training batch with zero raw RW access.

    Returns (ctx_imgs [B, n_ctx], qry_imgs [B, n_qry], atom_ids [B], pos_ids [B], anchor_ids [B]).
    """
    c_imgs = [i for i in cache.train_img_ids[:352] if len(cache.train_img_to_train_pos.get(int(i), [])) >= per_anchor]
    m_imgs = [i for i in cache.train_img_ids[352:] if len(cache.train_img_to_train_pos.get(int(i), [])) >= per_anchor]
    picked_anchors: List[int] = []
    n_c = max(1, n_anchors // 2)
    n_m = n_anchors - n_c
    if len(c_imgs) >= n_c:
        picked_anchors.extend([int(x) for x in rng.choice(c_imgs, size=n_c, replace=False)])
    if len(m_imgs) >= n_m:
        picked_anchors.extend([int(x) for x in rng.choice(m_imgs, size=n_m, replace=False)])

    used_pos: set[int] = set()
    chosen_pos: List[int] = []
    chosen_anc: List[int] = []
    for anc in picked_anchors:
        avail = [p for p in cache.train_img_to_train_pos[anc] if p not in used_pos]
        if len(avail) < per_anchor:
            continue
        if use_hard_mining and z_bank is not None:
            half = max(1, per_anchor // 2)
            base = [int(x) for x in rng.choice(avail, size=half, replace=False)]
            picked = list(base)
            rem = [p for p in avail if p not in set(base)]
            if rem:
                z_base = z_bank[base]
                z_rem = z_bank[rem]
                sim = (z_base @ z_rem.T).max(dim=0).values
                k_take = min(per_anchor - len(picked), len(rem))
                top_loc = torch.topk(sim, k=min(k_take * 3, len(rem))).indices.cpu().numpy()
                chosen_hard = rng.choice(top_loc, size=k_take, replace=False)
                for idx_h in chosen_hard:
                    picked.append(rem[int(idx_h)])
            if len(picked) < per_anchor:
                left = [p for p in avail if p not in set(picked)]
                picked.extend([int(x) for x in rng.choice(left, size=per_anchor - len(picked), replace=False)])
        else:
            picked = [int(x) for x in rng.choice(avail, size=per_anchor, replace=False)]
        for p in picked:
            chosen_pos.append(p)
            chosen_anc.append(anc)
            used_pos.add(p)

    # Top up if needed
    need_tot = n_anchors * per_anchor
    if len(chosen_pos) < need_tot:
        rem_all = [int(p) for p in cache.train_pos if int(p) not in used_pos]
        rng.shuffle(rem_all)
        for p in rem_all[:need_tot - len(chosen_pos)]:
            pool = cache.atom_train_pool[p]
            chosen_pos.append(p)
            chosen_anc.append(int(pool[int(rng.integers(0, len(pool)))]))

    B = len(chosen_pos)
    ctx_imgs = np.empty((B, n_ctx), dtype=np.int64)
    qry_imgs = np.empty((B, n_qry), dtype=np.int64)
    atom_ids = np.empty((B,), dtype=np.int64)
    pos_arr = np.array(chosen_pos, dtype=np.int64)
    anc_arr = np.array(chosen_anc, dtype=np.int64)

    am_np = cache.active_mask_1024.numpy()
    for i, (pos, anc) in enumerate(zip(chosen_pos, chosen_anc)):
        aid = int(cache.selected_atom_ids[pos])
        pool = cache.atom_train_pool[pos]
        other = pool[pool != anc]
        if len(other) < n_ctx + n_qry - 1:
            # Restrict to matching expert train images where active
            kind = int(cache.atom_kind[pos])
            if kind == 2:
                fb = cache.train_img_ids[:352]
            elif kind == 3:
                fb = cache.train_img_ids[352:]
            else:
                fb = cache.train_img_ids
            full_act = fb[am_np[fb, aid]]
            other = full_act[full_act != anc]
        if len(other) < n_ctx + n_qry - 1:
            other = np.resize(other if len(other) > 0 else np.array([anc]), n_ctx + n_qry - 1)
        perm = rng.permutation(other)
        qry_imgs[i, 0] = anc
        qry_imgs[i, 1:] = perm[:n_qry - 1]
        ctx_imgs[i] = perm[n_qry - 1:n_qry - 1 + n_ctx]
        atom_ids[i] = aid
    return ctx_imgs, qry_imgs, atom_ids, pos_arr, anc_arr


@torch.no_grad()
def _infer_coords_batched(
    model: ClosedLoopFunctionalModel,
    cache: B10NativeAblationCache,
    atom_positions: np.ndarray,
    pools: Sequence[np.ndarray],
    *,
    H_source: torch.Tensor,
    B_source: torch.Tensor,
    is_cars_source: torch.Tensor,
    n_uniform: int = 8,
    slot: int = 0,
    batch_atoms: int = 16,
) -> torch.Tensor:
    model.eval()
    zs = []
    for s0 in range(0, len(atom_positions), batch_atoms):
        sub = atom_positions[s0:s0 + batch_atoms]
        b = len(sub)
        img_rows = np.empty((b, n_uniform), dtype=np.int64)
        aids = np.empty((b,), dtype=np.int64)
        for i, pos in enumerate(sub):
            p_i = int(pos)
            pl = pools[p_i] if not isinstance(pools, dict) else pools[p_i]
            if len(pl) >= 2 * n_uniform:
                c1, c2 = split_full_range_contexts(pl, n_uniform=n_uniform)
                img_rows[i] = c1 if slot == 0 else c2
            else:
                # Safe evenly spaced fallback for small bilingual pools
                idx = np.linspace(0, len(pl) - 1, n_uniform).round().astype(np.int64)
                img_rows[i] = pl[idx]
            aids[i] = int(cache.selected_atom_ids[p_i])
        hc, bc, _ac, _ec, _sc, dc = compute_native_ablation_deltas_batch(
            cache,
            torch.from_numpy(img_rows.reshape(-1)).long(),
            torch.from_numpy(np.repeat(aids, n_uniform)).long(),
            H_source=H_source, B_source=B_source, is_cars_source=is_cars_source,
        )
        T, D = int(hc.shape[1]), int(hc.shape[2])
        zs.append(model.encode(hc.reshape(b, n_uniform, T, D), bc.reshape(b, n_uniform, T, D), dc.reshape(b, n_uniform, T, D)))
    return torch.cat(zs, dim=0)


@torch.no_grad()
def _compute_pca_64d_baselines(
    cache: B10NativeAblationCache,
    seen_pos: np.ndarray,
    unseen_pos: np.ndarray,
    device: torch.device,
) -> Dict[str, object]:
    """Exact linear 64D rate-distortion ceilings (32r + 32w) fit ONLY on train_pos RW params."""
    tr_aids = cache.selected_atom_ids[cache.train_pos]
    r_tr = cache.r_all[torch.from_numpy(tr_aids).to(device)]
    w_tr = cache.w_all[torch.from_numpy(tr_aids).to(device)]
    mr = r_tr.mean(0, keepdim=True)
    mw = w_tr.mean(0, keepdim=True)
    _, _, Vh_r = torch.linalg.svd(r_tr - mr, full_matrices=False)
    _, _, Vh_w = torch.linalg.svd(w_tr - mw, full_matrices=False)

    # Functional-weighted Sigma_H^{1/2} computed strictly from train_img_ids
    h_sub = cache.H_1024[torch.from_numpy(cache.train_img_ids[::4]).to(cache.H_1024.device)].to(device, dtype=torch.float32)
    hf = h_sub.reshape(-1, 768)
    hf_c = hf - hf.mean(0, keepdim=True)
    sig_h = (hf_c.T @ hf_c) / float(hf_c.shape[0]) + 1e-2 * torch.eye(768, device=device)
    evals, evecs = torch.linalg.eigh(sig_h)
    sig_half = evecs @ torch.diag(evals.clamp_min(1e-6).sqrt()) @ evecs.T
    sig_inv_half = evecs @ torch.diag(evals.clamp_min(1e-6).rsqrt()) @ evecs.T
    _, _, Vh_rf = torch.linalg.svd((r_tr - mr) @ sig_half, full_matrices=False)

    k_each = 32
    Br, Bw, Brf = Vh_r[:k_each], Vh_w[:k_each], Vh_rf[:k_each]

    def _eval_split(pos_arr: np.ndarray, func_weighted: bool) -> Dict[str, float]:
        pos_s = pos_arr[:128]
        q_coss, img_coss, rels, opt_rels, tok_coss = [], [], [], [], []
        for pos in pos_s:
            aid = int(cache.selected_atom_ids[int(pos)])
            r0 = cache.r_all[aid:aid + 1]; b0 = cache.b1_all[aid:aid + 1]; w0 = cache.w_all[aid:aid + 1]
            if func_weighted:
                rh = ((((r0 - mr) @ sig_half) @ Brf.T) @ Brf) @ sig_inv_half + mr
            else:
                rh = ((r0 - mr) @ Br.T) @ Br + mr
            wh = ((w0 - mw) @ Bw.T) @ Bw + mw
            _c, q_ids = split_ctx_qry_full_range(cache.atom_test_pool[int(pos)], n_ctx=8, n_qry=8)
            hq, bm, _aq, _eq, _sq, dq = compute_native_ablation_deltas_batch(
                cache, torch.from_numpy(q_ids).long(), torch.full((len(q_ids),), aid, dtype=torch.long),
                H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars,
            )
            ap = quick_gelu_exact(torch.einsum('ntd,d->nt', hq, rh[0]) + b0[0])
            ep = ap.unsqueeze(-1) * wh[0][None, None, :]
            dp, _, _, _ = apply_ln11_intervention(bm, ep, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
            dhf, dtf = dp.reshape(1, -1), dq.reshape(1, -1)
            cq = float(F.cosine_similarity(dhf, dtf, dim=-1, eps=1e-8).item())
            q_coss.append(cq)
            img_coss.append(float(F.cosine_similarity(dp.flatten(1), dq.flatten(1), dim=-1, eps=1e-8).mean().item()))
            rels.append(float(((dhf - dtf).square().sum() / (dtf.square().sum() + 1e-6)).item()))
            opt_rels.append(1.0 - max(0.0, cq) ** 2)
            tok_coss.append(float(F.cosine_similarity(dp.norm(dim=-1), dq.norm(dim=-1), dim=-1, eps=1e-8).mean().item()))
        return {
            'qset_cos_F': round(float(np.mean(q_coss)), 4),
            'per_img_cos_F': round(float(np.mean(img_coss)), 4),
            'qset_rel_raw': round(float(np.mean(rels)), 4),
            'qset_rel_opt_scale': round(float(np.mean(opt_rels)), 4),
            'tok_norm_cos': round(float(np.mean(tok_coss)), 4),
        }

    # Also build 64D Raw-RW PCA unit vectors for G3 reference
    def _raw_rw_pca_z(pos_arr: np.ndarray) -> torch.Tensor:
        aids_t = torch.from_numpy(cache.selected_atom_ids[pos_arr]).to(device)
        cr = ((cache.r_all[aids_t] - mr) @ Br.T)
        cw = ((cache.w_all[aids_t] - mw) @ Bw.T)
        return F.normalize(torch.cat([cr, cw], dim=-1), p=2, dim=-1, eps=1e-8)

    return {
        'raw_pca_64d': {'seen': _eval_split(seen_pos, False), 'unseen': _eval_split(unseen_pos, False)},
        'func_pca_64d': {'seen': _eval_split(seen_pos, True), 'unseen': _eval_split(unseen_pos, True)},
        'raw_pca_64d_z_seen': _raw_rw_pca_z(seen_pos),
        'raw_pca_64d_z_unseen': _raw_rw_pca_z(unseen_pos),
    }


def _eval_g1_g2_split(
    model: ClosedLoopFunctionalModel,
    cache: B10NativeAblationCache,
    atom_positions: np.ndarray,
    *,
    n_ctx: int = 8,
    n_qry: int = 8,
    seed: int = 900,
) -> Dict[str, object]:
    """Evaluate functional prediction (ctx=8 vs ctx=1 vs random z), cross-context stability, and 2-way swap."""
    model.eval()
    rng = np.random.default_rng(seed)
    q_cos8, q_cos1, q_cosr = [], [], []
    img_cos8, q_rel8, q_opt8, tok_cos8, tok_cosr = [], [], [], [], []
    ls_t_all, ls_p_all, stab_all = [], [], []

    with torch.no_grad():
        for s0 in range(0, len(atom_positions), 8):
            sub = atom_positions[s0:s0 + 8]
            b = len(sub)
            c_np = np.empty((b, n_ctx), dtype=np.int64)
            q_np = np.empty((b, n_qry), dtype=np.int64)
            aids = np.empty((b,), dtype=np.int64)
            for i, pos in enumerate(sub):
                pl = cache.atom_test_pool[int(pos)]
                if len(pl) >= n_ctx + n_qry:
                    ci, qi = split_ctx_qry_full_range(pl, n_ctx=n_ctx, n_qry=n_qry, rng=rng)
                else:
                    perm = rng.permutation(pl)
                    nc = min(n_ctx, max(1, len(pl) // 2))
                    ci = np.resize(perm[:nc], n_ctx)
                    qi = np.resize(perm[nc:], n_qry)
                c_np[i] = ci; q_np[i] = qi
                aids[i] = int(cache.selected_atom_ids[int(pos)])

            hc, bc, dc, _ac, _sc, hq, bq, dq, _aq, sq = _fetch_native_episode(
                cache, c_np, q_np, aids,
                H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars,
            )
            z8 = model.encode(hc, bc, dc)
            z1 = model.encode(hc[:, :1], bc[:, :1], dc[:, :1])
            zr = F.normalize(torch.randn_like(z8), p=2, dim=-1, eps=1e-8)
            z_b = model.encode(hc[:, n_ctx // 2:], bc[:, n_ctx // 2:], dc[:, n_ctx // 2:])
            z_a = model.encode(hc[:, :n_ctx // 2], bc[:, :n_ctx // 2], dc[:, :n_ctx // 2])
            stab_all.append((z_a * z_b).sum(-1).cpu())

            T, D = int(hq.shape[2]), int(hq.shape[3])
            hq_f, bq_f, dq_f = hq.reshape(b * n_qry, T, D), bq.reshape(b * n_qry, T, D), dq.reshape(b * n_qry, T, D)
            dh8, _, sh8 = model.predict(hq_f, bq_f, z8.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))
            dh1, _, _ = model.predict(hq_f, bq_f, z1.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))
            dhr, _, _ = model.predict(hq_f, bq_f, zr.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))

            dh8_q, dq_q = dh8.reshape(b, -1), dq_f.reshape(b, -1)
            dh1_q, dhr_q = dh1.reshape(b, -1), dhr.reshape(b, -1)
            c8 = F.cosine_similarity(dh8_q, dq_q, dim=-1, eps=1e-8)
            c1 = F.cosine_similarity(dh1_q, dq_q, dim=-1, eps=1e-8)
            cr = F.cosine_similarity(dhr_q, dq_q, dim=-1, eps=1e-8)
            q_cos8.append(c8.cpu()); q_cos1.append(c1.cpu()); q_cosr.append(cr.cpu())
            img_cos8.append(F.cosine_similarity(dh8.flatten(1), dq_f.flatten(1), dim=-1, eps=1e-8).cpu())
            q_rel8.append(((dh8_q - dq_q).square().sum(-1) / (dq_q.square().sum(-1) + 1e-6)).cpu())
            q_opt8.append((1.0 - c8.clamp_min(0.0).square()).cpu())
            tok_cos8.append(F.cosine_similarity(dh8.norm(dim=-1), dq_f.norm(dim=-1), dim=-1, eps=1e-8).cpu())
            tok_cosr.append(F.cosine_similarity(dhr.norm(dim=-1), dq_f.norm(dim=-1), dim=-1, eps=1e-8).cpu())
            ls_t_all.append(torch.log(sq.reshape(-1).clamp_min(1e-6)).cpu())
            ls_p_all.append(torch.log(sh8.clamp_min(1e-6)).cpu())

        # 2-way swap test on co-active Test-512 pairs
        am_te = cache.active_mask_test[:, cache.selected_atom_ids[atom_positions]].numpy()
        imgs_ok = np.nonzero(am_te.sum(axis=1) >= 2)[0]
        rng.shuffle(imgs_ok)
        swap_hits = []
        for img_q in imgs_ok:
            locs = np.nonzero(am_te[img_q])[0]
            if len(locs) < 2:
                continue
            l1, l2 = [int(x) for x in rng.choice(locs, size=2, replace=False)]
            p1, p2 = int(atom_positions[l1]), int(atom_positions[l2])
            a1, a2 = int(cache.selected_atom_ids[p1]), int(cache.selected_atom_ids[p2])
            pl1 = cache.atom_test_pool[p1]; pl1 = pl1[pl1 != img_q]
            pl2 = cache.atom_test_pool[p2]; pl2 = pl2[pl2 != img_q]
            if len(pl1) < n_ctx or len(pl2) < n_ctx:
                continue
            c1_i = rng.choice(pl1, size=n_ctx, replace=False)
            c2_i = rng.choice(pl2, size=n_ctx, replace=False)
            h1c, b1c, _, _, _, d1c = compute_native_ablation_deltas_batch(cache, torch.from_numpy(c1_i).long(), torch.full((n_ctx,), a1, dtype=torch.long), H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars)
            h2c, b2c, _, _, _, d2c = compute_native_ablation_deltas_batch(cache, torch.from_numpy(c2_i).long(), torch.full((n_ctx,), a2, dtype=torch.long), H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars)
            z1_sw = model.encode(h1c.unsqueeze(0), b1c.unsqueeze(0), d1c.unsqueeze(0))
            z2_sw = model.encode(h2c.unsqueeze(0), b2c.unsqueeze(0), d2c.unsqueeze(0))
            hq1, bq1, _, _, _, dq1 = compute_native_ablation_deltas_batch(cache, torch.tensor([int(img_q)]), torch.tensor([a1]), H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars)
            hq2, bq2, _, _, _, dq2 = compute_native_ablation_deltas_batch(cache, torch.tensor([int(img_q)]), torch.tensor([a2]), H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars)
            dh11, _, _ = model.predict(hq1, bq1, z1_sw); dh21, _, _ = model.predict(hq1, bq1, z2_sw)
            dh22, _, _ = model.predict(hq2, bq2, z2_sw); dh12, _, _ = model.predict(hq2, bq2, z1_sw)
            s11 = float(F.cosine_similarity(dh11.flatten(1), dq1.flatten(1), dim=-1, eps=1e-8))
            s21 = float(F.cosine_similarity(dh21.flatten(1), dq1.flatten(1), dim=-1, eps=1e-8))
            s22 = float(F.cosine_similarity(dh22.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8))
            s12 = float(F.cosine_similarity(dh12.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8))
            swap_hits.append(1.0 if (s11 + s22) > (s21 + s12) else 0.0)
            if len(swap_hits) >= 128:
                break

    yt = torch.cat(ls_t_all).numpy(); yp = torch.cat(ls_p_all).numpy()
    log_sr = float(pearsonr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-6 else 0.0
    return {
        'n_primitives': int(len(atom_positions)),
        'qset_cos_F_ctx8': round(float(torch.cat(q_cos8).mean()), 4),
        'qset_cos_F_ctx1': round(float(torch.cat(q_cos1).mean()), 4),
        'qset_cos_F_rand_z': round(float(torch.cat(q_cosr).mean()), 4),
        'per_img_cos_F_ctx8': round(float(torch.cat(img_cos8).mean()), 4),
        'qset_rel_raw': round(float(torch.cat(q_rel8).mean()), 4),
        'qset_rel_opt_scale': round(float(torch.cat(q_opt8).mean()), 4),
        'tok_norm_cos_ctx8': round(float(torch.cat(tok_cos8).mean()), 4),
        'tok_norm_cos_rand_z': round(float(torch.cat(tok_cosr).mean()), 4),
        'log_s_pearson_r': round(log_sr, 4),
        'cross_ctx_cos_4v4': round(float(torch.cat(stab_all).mean()), 4),
        'swap_2way_acc': round(float(np.mean(swap_hits)), 4) if swap_hits else 0.0,
        'swap_n_pairs': len(swap_hits),
    }


@torch.no_grad()
def _eval_g2_cross_expert_shared(
    model: ClosedLoopFunctionalModel,
    cache: B10NativeAblationCache,
    shared_bi_pos: np.ndarray,
) -> Dict[str, object]:
    """Cross-environment transfer on bilingual shared primitives (Cars ctx -> MNIST qry & vice versa)."""
    if len(shared_bi_pos) == 0:
        return {'n_shared_bi': 0}
    model.eval()
    zc = _infer_coords_batched(model, cache, shared_bi_pos, cache.shared_cars_test_pool, H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars, n_uniform=8, slot=0)
    zm = _infer_coords_batched(model, cache, shared_bi_pos, cache.shared_mnist_test_pool, H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars, n_uniform=8, slot=0)
    cos_cm_z = (zc * zm).sum(-1).cpu().numpy()
    c2m_cos, m2c_cos, c2m_r, m2c_r = [], [], [], []
    for li, pos in enumerate(shared_bi_pos):
        p_i = int(pos); aid = int(cache.selected_atom_ids[p_i])
        q_c = cache.shared_cars_test_pool[p_i][-8:]
        q_m = cache.shared_mnist_test_pool[p_i][-8:]
        hc, bc, _, _, _, dc = compute_native_ablation_deltas_batch(cache, torch.from_numpy(q_c).long(), torch.full((len(q_c),), aid, dtype=torch.long), H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars)
        hm, bm, _, _, _, dm = compute_native_ablation_deltas_batch(cache, torch.from_numpy(q_m).long(), torch.full((len(q_m),), aid, dtype=torch.long), H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars)
        dh_c2m, _, _ = model.predict(hm, bm, zc[li:li + 1].expand(len(q_m), -1))
        dh_m2c, _, _ = model.predict(hc, bc, zm[li:li + 1].expand(len(q_c), -1))
        zr = F.normalize(torch.randn_like(zc[li:li + 1]), dim=-1)
        dr_m, _, _ = model.predict(hm, bm, zr.expand(len(q_m), -1))
        dr_c, _, _ = model.predict(hc, bc, zr.expand(len(q_c), -1))
        c2m_cos.append(float(F.cosine_similarity(dh_c2m.reshape(1, -1), dm.reshape(1, -1), dim=-1, eps=1e-8)))
        m2c_cos.append(float(F.cosine_similarity(dh_m2c.reshape(1, -1), dc.reshape(1, -1), dim=-1, eps=1e-8)))
        c2m_r.append(float(F.cosine_similarity(dr_m.reshape(1, -1), dm.reshape(1, -1), dim=-1, eps=1e-8)))
        m2c_r.append(float(F.cosine_similarity(dr_c.reshape(1, -1), dc.reshape(1, -1), dim=-1, eps=1e-8)))
    return {
        'n_shared_bi': int(len(shared_bi_pos)),
        'coord_cos_cars_vs_mnist': round(float(cos_cm_z.mean()), 4),
        'coord_cos_cars_vs_mnist_median': round(float(np.median(cos_cm_z)), 4),
        'cars_ctx_to_mnist_qry_cos_F': round(float(np.mean(c2m_cos)), 4),
        'cars_ctx_to_mnist_qry_rand_z': round(float(np.mean(c2m_r)), 4),
        'mnist_ctx_to_cars_qry_cos_F': round(float(np.mean(m2c_cos)), 4),
        'mnist_ctx_to_cars_qry_rand_z': round(float(np.mean(m2c_r)), 4),
    }


@torch.no_grad()
def _compute_disjoint_test_sij_matrix(
    cache: B10NativeAblationCache,
    atom_positions: np.ndarray,
    *,
    n_probe_per_task: int = 24,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute true mean co-active s_ij on disjoint Test-512 images (using indices [0..23] Cars & [256..279] MNIST).

    Returns (s_mean [N, N], coact_count [N, N]). Pairs with coact_count < 2 are strictly masked out.
    """
    dev = cache.r_all.device
    aids = cache.selected_atom_ids[atom_positions]
    N = len(atom_positions)
    # Use fixed official test probe images (first n_probe_per_task of each expert)
    img_ids = np.concatenate([
        np.arange(0, n_probe_per_task, dtype=np.int64),
        np.arange(256, 256 + n_probe_per_task, dtype=np.int64),
    ])
    s_sum = torch.zeros((N, N), device=dev, dtype=torch.float32)
    c_cnt = torch.zeros((N, N), device=dev, dtype=torch.float32)
    aids_t = torch.from_numpy(aids).long()
    for img_i in img_ids:
        ii = int(img_i)
        act_m = cache.active_mask_test[ii, aids].to(device=dev, dtype=torch.bool)
        idx_a = torch.nonzero(act_m, as_tuple=True)[0]
        if len(idx_a) < 2:
            continue
        _h, _b, _a, _e, _s, dlt = compute_native_ablation_deltas_batch(
            cache,
            torch.full((len(idx_a),), ii, dtype=torch.long),
            aids_t[idx_a.cpu()],
            H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars,
        )
        df = dlt.reshape(len(idx_a), -1)
        en = df.square().sum(dim=-1)
        s_sub = (2.0 * (df @ df.T)) / (en[:, None] + en[None, :] + 1e-8)
        s_sum[idx_a[:, None], idx_a[None, :]] += s_sub
        c_cnt[idx_a[:, None], idx_a[None, :]] += 1.0
    s_mean = (s_sum / c_cnt.clamp_min(1.0)).cpu().numpy()
    return s_mean, c_cnt.cpu().numpy()


def _eval_g3_from_coords(
    z_mat: torch.Tensor,
    s_mean: np.ndarray,
    coact_cnt: np.ndarray,
    *,
    min_shared: int = 2,
) -> Dict[str, float]:
    N = int(z_mat.shape[0])
    C_z = (z_mat.float() @ z_mat.float().T).cpu().numpy()
    iu = np.triu_indices(N, k=1)
    valid = coact_cnt[iu] >= float(min_shared)
    n_pairs = int(valid.sum())
    if n_pairs < 10:
        return {'n_valid_pairs': n_pairs, 'spearman_rho': 0.0, 'pearson_r': 0.0}
    zx = C_z[iu][valid]; sy = s_mean[iu][valid]
    sp_r = float(spearmanr(zx, sy)[0]) if np.std(zx) > 1e-7 else 0.0
    pe_r = float(pearsonr(zx, sy)[0]) if np.std(zx) > 1e-7 else 0.0

    # Top-1 / Top-5 NN true s_ij over co-active peers vs random co-active pair vs oracle max
    nn1, nn5, r_mean, or_max = [], [], [], []
    for i in range(N):
        peers = np.nonzero((coact_cnt[i] >= float(min_shared)) & (np.arange(N) != i))[0]
        if len(peers) < 5:
            continue
        ord_p = peers[np.argsort(C_z[i, peers])[::-1]]
        s_p = s_mean[i, peers]
        nn1.append(float(s_mean[i, ord_p[0]]))
        nn5.append(float(s_mean[i, ord_p[:5]].mean()))
        r_mean.append(float(s_p.mean()))
        or_max.append(float(s_p.max()))
    return {
        'n_atoms_eval': int(len(nn1)),
        'n_valid_pairs': n_pairs,
        'spearman_rho': round(sp_r, 4),
        'pearson_r': round(pe_r, 4),
        'nn1_true_s_ij': round(float(np.mean(nn1)), 5) if nn1 else 0.0,
        'nn5_true_s_ij': round(float(np.mean(nn5)), 5) if nn5 else 0.0,
        'random_pair_s_ij': round(float(np.mean(r_mean)), 5) if r_mean else 0.0,
        'oracle_best_nn_s_ij': round(float(np.mean(or_max)), 5) if or_max else 0.0,
        'pw_z_offdiag_mean': round(float(C_z[iu].mean()), 4),
    }


def _distill_4to2_stable(
    cache: B10NativeAblationCache,
    group_global_ids: List[int],
    *,
    is_cars_group: bool,
    steps: int = 250,
    seed: int = 42,
    optimize: bool = True,
) -> Dict[str, float]:
    """Expert-masked 4->2 native RW distillation with closed-form ridge LS init & best-loss checkpointing."""
    dev = cache.r_all.device
    torch.manual_seed(seed)
    g_t = torch.tensor(group_global_ids, dtype=torch.long, device=dev)
    r_tea = cache.r_all.index_select(0, g_t)
    b_tea = cache.b1_all.index_select(0, g_t)
    w_tea = cache.w_all.index_select(0, g_t)
    inc_t = cache.mask_cars[group_global_ids]
    inm_t = cache.mask_mnist[group_global_ids]

    # Fit on 128 native-expert train probe states of matching task
    base_tr = cache.train_img_ids[:352] if is_cars_group else cache.train_img_ids[352:]
    am_g = cache.active_mask_1024[base_tr][:, group_global_ids].any(dim=1).numpy()
    act_tr = base_tr[am_g]
    rng_f = np.random.default_rng(seed)
    if len(act_tr) >= 128:
        fit_idx = rng_f.choice(act_tr, size=128, replace=False)
    else:
        fit_idx = rng_f.choice(base_tr, size=min(128, len(base_tr)), replace=False)
    fit_t = torch.from_numpy(fit_idx).to(device=cache.H_1024.device, dtype=torch.long)
    H_fit = cache.H_1024.index_select(0, fit_t).to(device=dev, dtype=torch.float32)
    B_fit = cache.B_1024.index_select(0, fit_t).to(device=dev, dtype=torch.float32)
    ic_fit = cache.img_is_cars[fit_idx].to(device=dev)

    # Test evaluation on all 256 official test states of matching expert
    te_idx = np.arange(0, 256, dtype=np.int64) if is_cars_group else np.arange(256, 512, dtype=np.int64)
    te_t = torch.from_numpy(te_idx).to(device=cache.H_test.device, dtype=torch.long)
    H_te = cache.H_test.index_select(0, te_t).to(device=dev, dtype=torch.float32)
    B_te = cache.B_test.index_select(0, te_t).to(device=dev, dtype=torch.float32)
    ic_te = cache.test_is_cars[te_idx].to(device=dev)

    with torch.no_grad():
        D_tea_fit, _, _ = compute_expert_masked_group_delta(
            H_fit, B_fit, ic_fit, r_tea, b_tea, w_tea, inc_t, inm_t,
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        t_e_fit = D_tea_fit.flatten(1).square().sum(dim=1).mean().clamp_min(1e-8)

        # Native teacher effect E_tea for closed-form LS write init
        act_tea = quick_gelu_exact(F.linear(H_fit, r_tea, b_tea))
        eff_tea = F.linear(act_tea, w_tea.t())  # [N_fit, T, D]
        B_minus_fit = B_fit - eff_tea
        # Re-anchor teacher delta strictly on B_{e,-g}
        D_tea_fit, _, _ = compute_expert_masked_group_delta(
            H_fit, B_minus_fit, ic_fit, r_tea, b_tea, w_tea, inc_t, inm_t,
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        t_e_fit = D_tea_fit.flatten(1).square().sum(dim=1).mean().clamp_min(1e-8)

        slot_e = []
        for ii in range(4):
            ai_s = quick_gelu_exact(F.linear(H_fit, r_tea[ii:ii + 1], b_tea[ii:ii + 1]))
            ei_s = ai_s * w_tea[ii][None, None, :]
            di_s, _, _, _ = apply_ln11_intervention(B_minus_fit, ei_s, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
            slot_e.append(float(di_s.square().sum()))
        top2 = np.argsort(slot_e)[::-1][:2].copy()
        r0 = r_tea[top2].clone(); b0 = b_tea[top2].clone()
        inc_s = inc_t[top2]; inm_s = inm_t[top2]

        # Option 1: unmodified top-2 writes
        w_trunc = w_tea[top2].clone()
        d_tr, _, _ = compute_expert_masked_group_delta(H_fit, B_minus_fit, ic_fit, r0, b0, w_trunc, inc_s, inm_s, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
        l_tr = float(((d_tr - D_tea_fit).flatten(1).square().sum(dim=1).mean() / t_e_fit).item())

        # Option 2: closed-form ridge LS writes
        A_s = quick_gelu_exact(F.linear(H_fit, r0, b0)).reshape(-1, 2)  # [N*T, 2]
        E_flat = eff_tea.reshape(-1, 768)
        G_aa = A_s.T @ A_s + 1e-4 * torch.eye(2, device=dev)
        w_ls = torch.linalg.solve(G_aa, A_s.T @ E_flat)  # [2, 768]
        d_ls, _, _ = compute_expert_masked_group_delta(H_fit, B_minus_fit, ic_fit, r0, b0, w_ls, inc_s, inm_s, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
        l_ls = float(((d_ls - D_tea_fit).flatten(1).square().sum(dim=1).mean() / t_e_fit).item())

        if l_ls < l_tr:
            w0, best_fit_l = w_ls.clone(), l_ls
        else:
            w0, best_fit_l = w_trunc.clone(), l_tr

    r_s = nn.Parameter(r0.clone())
    b_s = nn.Parameter(b0.clone())
    w_s = nn.Parameter(w0.clone())
    best_p = (r_s.detach().clone(), b_s.detach().clone(), w_s.detach().clone())

    if optimize and best_fit_l > 1e-9 and steps > 0:
        opt = torch.optim.AdamW([
            {'params': [r_s], 'lr': 1.5e-4},
            {'params': [b_s], 'lr': 5.0e-4},
            {'params': [w_s], 'lr': 1.5e-3},
        ], weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            Ds, _, _ = compute_expert_masked_group_delta(
                H_fit, B_minus_fit, ic_fit, r_s, b_s, w_s, inc_s, inm_s,
                cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
            )
            loss = (Ds - D_tea_fit).flatten(1).square().sum(dim=1).mean() / t_e_fit
            lv = float(loss.detach().item())
            if lv < best_fit_l:
                best_fit_l = lv
                best_p = (r_s.detach().clone(), b_s.detach().clone(), w_s.detach().clone())
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r_s, b_s, w_s], 2.0)
            opt.step(); sched.step()
        with torch.no_grad():
            r_s.copy_(best_p[0]); b_s.copy_(best_p[1]); w_s.copy_(best_p[2])

    with torch.no_grad():
        eff_tea_te = F.linear(quick_gelu_exact(F.linear(H_te, r_tea, b_tea)), w_tea.t())
        B_minus_te = B_te - eff_tea_te
        D_tea_te, _, _ = compute_expert_masked_group_delta(
            H_te, B_minus_te, ic_te, r_tea, b_tea, w_tea, inc_t, inm_t,
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        D_stu_te, _, _ = compute_expert_masked_group_delta(
            H_te, B_minus_te, ic_te, r_s, b_s, w_s, inc_s, inm_s,
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        err_sq = (D_stu_te - D_tea_te).flatten(1).square().sum(dim=1)
        tea_sq = D_tea_te.flatten(1).square().sum(dim=1)
        nz = tea_sq > 1e-6
        rel_act = float(err_sq[nz].sum() / tea_sq[nz].sum().clamp_min(1e-8)) if bool(nz.any()) else 0.0
        cos_act = float(F.cosine_similarity(D_stu_te[nz].flatten(1), D_tea_te[nz].flatten(1), dim=-1, eps=1e-8).mean()) if bool(nz.any()) else 0.0
    return {'test_rel_active': rel_act, 'test_cos_active': cos_act, 'init_ls_rel': l_ls, 'init_trunc_rel': l_tr}


def _train_free_z_baseline(
    cache: B10NativeAblationCache,
    atom_positions: np.ndarray,
    *,
    steps: int,
    device: torch.device,
    tag: str,
    seed: int = 42,
) -> Dict[str, object]:
    """Train free spherical coordinates z_k in S^63 (no Encoder) to contrast 32-atom memorization vs full dict."""
    torch.manual_seed(seed)
    K = len(atom_positions)
    z_raw = nn.Parameter(torch.randn(K, 64, device=device))
    pred = FunctionalPredictor(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, sphere_dim=64, hidden_dim=512, num_rank=1,
    ).to(device)
    with torch.no_grad():
        pred.r_scale_head.bias.fill_(-1.0)
        pred.b_head.bias.fill_(-0.40)
        pred.w_scale_head.bias.fill_(-2.0)
    opt = torch.optim.AdamW([z_raw, *pred.parameters()], lr=1.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    rng = np.random.default_rng(seed + 7)
    aids_all = cache.selected_atom_ids[atom_positions]
    t0 = time.time()
    for st in range(1, steps + 1):
        pred.train(); opt.zero_grad(set_to_none=True)
        bs = min(32, K)
        loc = rng.choice(K, size=bs, replace=False)
        img_q = np.array([rng.choice(cache.atom_train_pool[int(atom_positions[i])], size=4, replace=False) for i in loc], dtype=np.int64)
        hq, bm, _aq, _eq, _sq, dq = compute_native_ablation_deltas_batch(
            cache, torch.from_numpy(img_q.reshape(-1)).long(), torch.from_numpy(np.repeat(aids_all[loc], 4)).long(),
        )
        zk = F.normalize(z_raw[torch.from_numpy(loc).to(device)], dim=-1, eps=1e-8)
        dh, _, _ = pred(hq, bm, zk.unsqueeze(1).expand(bs, 4, -1).reshape(bs * 4, 64))
        loss, _m = compute_query_set_prediction_loss(dh.reshape(bs, 4, 197, 768), dq.reshape(bs, 4, 197, 768), mode='qset_dir_energy')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([z_raw, *pred.parameters()], 2.0)
        opt.step(); sch.step()

    pred.eval()
    zf = F.normalize(z_raw.detach(), dim=-1, eps=1e-8)
    eval_n = min(128, K)
    q_coss, img_coss, q_rels, q_opts = [], [], [], []
    with torch.no_grad():
        for li in range(eval_n):
            pos = int(atom_positions[li]); aid = int(aids_all[li])
            _c, qi = split_ctx_qry_full_range(cache.atom_test_pool[pos], n_ctx=8, n_qry=8)
            hq, bm, _aq, _eq, _sq, dq = compute_native_ablation_deltas_batch(
                cache, torch.from_numpy(qi).long(), torch.full((len(qi),), aid, dtype=torch.long),
                H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars,
            )
            dh, _, _ = pred(hq, bm, zf[li:li + 1].expand(len(qi), -1))
            dhf, dtf = dh.reshape(1, -1), dq.reshape(1, -1)
            cq = float(F.cosine_similarity(dhf, dtf, dim=-1, eps=1e-8))
            q_coss.append(cq)
            img_coss.append(float(F.cosine_similarity(dh.flatten(1), dq.flatten(1), dim=-1, eps=1e-8).mean()))
            q_rels.append(float(((dhf - dtf).square().sum() / (dtf.square().sum() + 1e-6)).item()))
            q_opts.append(1.0 - max(0.0, cq) ** 2)
    print(f'  [{tag}] K={K} steps={steps} ({time.time()-t0:.1f}s) | qset_cos_F={np.mean(q_coss):.4f} per_img_cos={np.mean(img_coss):.4f} opt_rel={np.mean(q_opts):.4f}', flush=True)
    return {
        'tag': tag,
        'K': K,
        'steps': steps,
        'elapsed_sec': round(time.time() - t0, 1),
        'qset_cos_F': round(float(np.mean(q_coss)), 4),
        'per_img_cos_F': round(float(np.mean(img_coss)), 4),
        'qset_rel_raw': round(float(np.mean(q_rels)), 4),
        'qset_rel_opt_scale': round(float(np.mean(q_opts)), 4),
        'z_eval': zf[:eval_n].detach(),
    }


def _train_closed_loop_arm(
    cache: B10NativeAblationCache,
    *,
    arm_name: str,
    pred_mode: str,
    lambda_geo: float,
    lambda_same: float,
    lambda_bi: float,
    total_steps: int,
    device: torch.device,
    seed: int = 42,
    lr: float = 1e-3,
    val_every: int = 400,
) -> Tuple[ClosedLoopFunctionalModel, Dict[str, object]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 101)
    model = ClosedLoopFunctionalModel(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, sphere_dim=64, pred_hidden_dim=512, num_rank=1,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n_sel = len(cache.selected_atom_ids)
    z_bank = F.normalize(torch.randn(n_sel, 64, device=device), dim=-1)
    z_seen = np.zeros(n_sel, dtype=bool)
    sh_bi_tr = cache.shared_bi_train_pos

    hist, val_hist, tele_log = [], [], []
    best_score = -1e9
    best_step = 0
    best_state = None
    t0 = time.time()

    print(f'[{arm_name}] Training {total_steps} steps | pred_mode={pred_mode} lam_geo={lambda_geo} lam_same={lambda_same} lam_bi={lambda_bi}', flush=True)
    for st in range(1, total_steps + 1):
        model.train()
        cur_lr = _warmup_cosine_lr(st, total_steps, lr, warmup=150, min_frac=0.1)
        for pg in opt.param_groups:
            pg['lr'] = cur_lr
        opt.zero_grad(set_to_none=True)

        use_hard = (st > 200) and (lambda_geo > 0.0) and (z_seen.sum() > 256)
        c_np, q_np, a_np, p_np, anc_np = _sample_coactive_training_step(
            cache, rng, n_anchors=4, per_anchor=6, n_ctx=8, n_qry=4,
            z_bank=z_bank if use_hard else None, use_hard_mining=use_hard,
        )
        hc, bc, dc, _ac, _sc, hq, bq, dq, aq, _sq = _fetch_native_episode(cache, c_np, q_np, a_np)
        B_cur, n_q, T, D = hq.shape
        z_k = model.encode(hc, bc, dc)

        hq_f = hq.reshape(B_cur * n_q, T, D)
        bq_f = bq.reshape(B_cur * n_q, T, D)
        dh, _, _ = model.predict(hq_f, bq_f, z_k.unsqueeze(1).expand(B_cur, n_q, -1).reshape(B_cur * n_q, 64))
        l_pred, p_met = compute_query_set_prediction_loss(dh.reshape(B_cur, n_q, T, D), dq, mode=pred_mode, amp_weight=0.25)

        # Co-active L_geo on shared anchor query state x_a = qry[:, 0] (plus other co-active qry states)
        l_geo = torch.zeros((), device=device)
        s_std_avg = 0.0
        n_pairs_tot = 0
        if lambda_geo > 0.0:
            uniq_anc = np.unique(anc_np)
            g_terms = []
            for anc_i in uniq_anc:
                idxs = np.nonzero(anc_np == anc_i)[0]
                if len(idxs) < 2:
                    continue
                idx_t = torch.from_numpy(idxs).to(device)
                aids_anc = a_np[idxs]
                act_anc = cache.active_mask_1024[int(anc_i), aids_anc].to(device)
                lg_a, s_std_a, np_a = compute_coactive_geo_loss(z_k[idx_t], dq[idx_t, 0], act_anc)
                if np_a > 0:
                    g_terms.append(lg_a)
                    s_std_avg += s_std_a
                    n_pairs_tot += np_a
            if g_terms:
                l_geo = torch.stack(g_terms).mean()
                s_std_avg /= float(len(g_terms))

        # STL cross-context consistency (i = j = k -> s_kk = 1)
        l_same = torch.zeros((), device=device)
        same_cos = 0.0
        if lambda_same > 0.0:
            za = model.encode(hc[:, :4], bc[:, :4], dc[:, :4])
            zb = model.encode(hc[:, 4:], bc[:, 4:], dc[:, 4:])
            sc_v = (za * zb).sum(-1)
            l_same = (1.0 - sc_v).square().mean()
            same_cos = float(sc_v.detach().mean().item())

        # Bilingual shared cross-expert consistency (Cars native vs MNIST native, NO Task ID!)
        l_bi = torch.zeros((), device=device)
        bi_cos = 0.0
        if lambda_bi > 0.0 and len(sh_bi_tr) >= 4:
            bp = rng.choice(sh_bi_tr, size=4, replace=False)
            bc_i = np.stack([rng.choice(cache.shared_cars_train_pool[int(p)], size=6, replace=False) for p in bp], axis=0)
            bm_i = np.stack([rng.choice(cache.shared_mnist_train_pool[int(p)], size=6, replace=False) for p in bp], axis=0)
            ba = cache.selected_atom_ids[bp]
            hbc, bbc, _, _, _, dbc = compute_native_ablation_deltas_batch(cache, torch.from_numpy(bc_i.reshape(-1)).long(), torch.from_numpy(np.repeat(ba, 6)).long())
            hbm, bbm, _, _, _, dbm = compute_native_ablation_deltas_batch(cache, torch.from_numpy(bm_i.reshape(-1)).long(), torch.from_numpy(np.repeat(ba, 6)).long())
            z_bc = model.encode(hbc.reshape(4, 6, T, D), bbc.reshape(4, 6, T, D), dbc.reshape(4, 6, T, D))
            z_bm = model.encode(hbm.reshape(4, 6, T, D), bbm.reshape(4, 6, T, D), dbm.reshape(4, 6, T, D))
            b_v = (z_bc * z_bm).sum(-1)
            l_bi = (1.0 - b_v).square().mean()
            bi_cos = float(b_v.detach().mean().item())

        total = l_pred + lambda_geo * l_geo + lambda_same * l_same + lambda_bi * l_bi
        total.backward()

        if st in (1, 100, 400, 800, 1200, 1600, total_steps):
            tele = collect_step_telemetry(model, z_k, aq.reshape(-1, T), dq.reshape(-1, T, D), hq_f, dh)
            tele['step'] = st
            tele['lr'] = round(cur_lr, 6)
            tele['loss_total'] = round(float(total.detach().item()), 4)
            tele['l_pred'] = round(float(l_pred.detach().item()), 4)
            tele['l_geo'] = round(float(l_geo.detach().item()), 5)
            tele['l_same'] = round(float(l_same.detach().item()), 5)
            tele['l_bi'] = round(float(l_bi.detach().item()), 5)
            tele['qset_cos'] = round(float(p_met['qset_cos'].item()), 4)
            tele['qset_rel'] = round(float(p_met['qset_rel'].item()), 4)
            tele['qset_opt_rel'] = round(float(p_met['qset_rel_opt_scale'].item()), 4)
            tele['s_ij_std_batch'] = round(s_std_avg, 4)
            tele['n_coact_pairs'] = n_pairs_tot
            tele['same_cos'] = round(same_cos, 4)
            tele['bi_cos'] = round(bi_cos, 4)
            tele_log.append(tele)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()

        # Update detached running spherical bank for zero-RW hard neighbor mining
        with torch.no_grad():
            z_bank[torch.from_numpy(p_np).to(device)] = z_k.detach()
            z_seen[p_np] = True

        if st == 1 or st % 200 == 0 or st == total_steps:
            hist.append({
                'step': st,
                'loss_total': round(float(total.detach().item()), 4),
                'l_pred': round(float(l_pred.detach().item()), 4),
                'l_geo': round(float(l_geo.detach().item()), 5),
                'qset_cos': round(float(p_met['qset_cos'].item()), 4),
                'qset_rel': round(float(p_met['qset_rel'].item()), 4),
                'same_cos': round(same_cos, 4),
                'bi_cos': round(bi_cos, 4),
            })

        if st % val_every == 0 or st == total_steps:
            v_pos_sub = cache.val_pos[:128]
            z_v = _infer_coords_batched(model, cache, v_pos_sub, cache.atom_val_pool, H_source=cache.H_1024, B_source=cache.B_1024, is_cars_source=cache.img_is_cars, n_uniform=8, slot=0)
            # Quick val functional cosine on val images
            vc_l = []
            with torch.no_grad():
                for li in range(0, len(v_pos_sub), 8):
                    sp = v_pos_sub[li:li + 8]
                    bs_v = len(sp)
                    qi = np.stack([cache.atom_val_pool[int(p)][-4:] for p in sp], axis=0)
                    ai = cache.selected_atom_ids[sp]
                    hqv, bqv, _, _, _, dqv = compute_native_ablation_deltas_batch(cache, torch.from_numpy(qi.reshape(-1)).long(), torch.from_numpy(np.repeat(ai, 4)).long())
                    dhv, _, _ = model.predict(hqv, bqv, z_v[li:li + bs_v].unsqueeze(1).expand(bs_v, 4, -1).reshape(bs_v * 4, 64))
                    vc_l.append(F.cosine_similarity(dhv.reshape(bs_v, -1), dqv.reshape(bs_v, -1), dim=-1, eps=1e-8).cpu())
            val_cos = float(torch.cat(vc_l).mean().item())
            # Score balances prediction cosine + (if geo arm) cross-context stability proxy
            val_score = val_cos
            val_hist.append({'step': st, 'val_qset_cos_F': round(val_cos, 4), 'val_score': round(val_score, 4)})
            if val_score >= best_score:
                best_score = val_score
                best_step = st
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f'  [{arm_name}] step {st:4d}/{total_steps} ({time.time()-t0:.1f}s) | '
                f'cos_tr={p_met["qset_cos"].item():.4f} rel={p_met["qset_rel"].item():.4f} '
                f'L_geo={l_geo.item():.4f} bi={bi_cos:.4f} | val_cos={val_cos:.4f}',
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        'arm_name': arm_name,
        'pred_mode': pred_mode,
        'lambda_geo': lambda_geo,
        'lambda_same': lambda_same,
        'lambda_bi': lambda_bi,
        'best_step': best_step,
        'best_val_cos_F': round(best_score, 4),
        'elapsed_sec': round(time.time() - t0, 1),
        'history': hist,
        'val_history': val_hist,
        'telemetry': tele_log,
    }


def _save_v2_plot(report: Dict[str, object], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=140)
        fig.suptitle('Stage-2 v2 Closed-Loop Deterministic Functional Space (Cars+MNIST B10 Native Ablation)', fontsize=12)

        # Panel 1: Training trajectories (qset_cos & L_geo)
        ax = axes[0, 0]
        colors = {'arm0_pred_only': 'tab:gray', 'armA_qset_rel_geo': 'tab:orange', 'armB_dir_energy_geo': 'tab:blue'}
        for ak, col in colors.items():
            h = report['arms'][ak]['train_info']['history']
            ax.plot([r['step'] for r in h], [r['qset_cos'] for r in h], color=col, lw=1.8, label=f'{ak} cos_tr')
        ax.axhline(report['baselines']['func_pca_64d']['unseen']['qset_cos_F'], ls='--', color='tab:green', lw=1.2, label='64D Func-PCA Unseen Ceiling')
        ax.set_title('Training qset cos_F (vs 64D Func-PCA Unseen Ceiling)')
        ax.set_xlabel('Step'); ax.set_ylabel('Query-Set cos_F'); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

        # Panel 2: G1 & G2 Functional Prediction Comparison
        ax = axes[0, 1]
        cats = ['64D Func\nPCA', 'Free-z\n(32)', 'Free-z\n(Full)', 'Arm 0\n(λ=0)', 'Arm A\n(rel+geo)', 'Arm B\n(dir+geo)']
        seen_vals = [
            report['baselines']['func_pca_64d']['seen']['qset_cos_F'],
            report['baselines']['free_z_32']['qset_cos_F'],
            report['baselines']['free_z_full']['qset_cos_F'],
            report['arms']['arm0_pred_only']['G1_seen']['qset_cos_F_ctx8'],
            report['arms']['armA_qset_rel_geo']['G1_seen']['qset_cos_F_ctx8'],
            report['arms']['armB_dir_energy_geo']['G1_seen']['qset_cos_F_ctx8'],
        ]
        unseen_vals = [
            report['baselines']['func_pca_64d']['unseen']['qset_cos_F'],
            0.0,
            0.0,
            report['arms']['arm0_pred_only']['G2_unseen_all']['qset_cos_F_ctx8'],
            report['arms']['armA_qset_rel_geo']['G2_unseen_all']['qset_cos_F_ctx8'],
            report['arms']['armB_dir_energy_geo']['G2_unseen_all']['qset_cos_F_ctx8'],
        ]
        x = np.arange(len(cats)); w = 0.36
        ax.bar(x - w / 2, seen_vals, w, label='G1 Seen (Test-512)', color='tab:blue')
        ax.bar(x + w / 2, unseen_vals, w, label='G2 Unseen (Test-512)', color='tab:cyan')
        for i in range(len(cats)):
            ax.text(i - w / 2, seen_vals[i] + 0.008, f'{seen_vals[i]:.3f}', ha='center', fontsize=6.5)
            if unseen_vals[i] > 0:
                ax.text(i + w / 2, unseen_vals[i] + 0.008, f'{unseen_vals[i]:.3f}', ha='center', fontsize=6.5)
        ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.5)
        ax.set_title('G1 & G2: Functional Prediction qset cos_F (Native Expert Test-512)')
        ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=7.5)

        # Panel 3: G3 Spatial Validity (Spearman rho on Disjoint Test-512)
        ax = axes[1, 0]
        g3_cats = ['Raw-RW\nPCA-64', 'Arm 0\n(λ=0)', 'Arm A\n(rel+geo)', 'Arm B\n(dir+geo)']
        g3_s = [
            report['G3_raw_rw_pca_64d']['seen']['spearman_rho'],
            report['arms']['arm0_pred_only']['G3_seen']['spearman_rho'],
            report['arms']['armA_qset_rel_geo']['G3_seen']['spearman_rho'],
            report['arms']['armB_dir_energy_geo']['G3_seen']['spearman_rho'],
        ]
        g3_u = [
            report['G3_raw_rw_pca_64d']['unseen']['spearman_rho'],
            report['arms']['arm0_pred_only']['G3_unseen']['spearman_rho'],
            report['arms']['armA_qset_rel_geo']['G3_unseen']['spearman_rho'],
            report['arms']['armB_dir_energy_geo']['G3_unseen']['spearman_rho'],
        ]
        x3 = np.arange(len(g3_cats))
        ax.bar(x3 - w / 2, g3_s, w, label='Seen Disjoint Test-512', color='tab:green')
        ax.bar(x3 + w / 2, g3_u, w, label='Unseen Disjoint Test-512', color='tab:olive')
        for i in range(len(g3_cats)):
            ax.text(i - w / 2, g3_s[i] + 0.008, f'{g3_s[i]:.3f}', ha='center', fontsize=7)
            ax.text(i + w / 2, g3_u[i] + 0.008, f'{g3_u[i]:.3f}', ha='center', fontsize=7)
        ax.set_xticks(x3); ax.set_xticklabels(g3_cats, fontsize=8)
        ax.set_title('G3: Spherical Distance vs True s_ij (Spearman ρ, Co-Active Test-512)')
        ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=7.5)

        # Panel 4: G4 Native RW 4->2 Distillation Relative Error (Lower = Better)
        ax = axes[1, 1]
        g4_s = report['G4_distillation_4to2']['methods']
        m_keys = ['unopt_top2_trunc', 'matched_random', 'arm0_pred_only_nn', 'armA_qset_rel_geo_nn', 'armB_dir_energy_geo_nn', 'signed_raw_rw_nn']
        m_lbls = ['Top-2\nTrunc', 'Matched\nRand', 'Arm 0\nNN', 'Arm A\nNN', 'Arm B\nNN', 'Raw-RW\nNN']
        m_vals = [g4_s[k]['test_rel_active_mean'] for k in m_keys]
        bar_c = ['gray', 'tab:red', 'tab:purple', 'tab:orange', 'tab:blue', 'tab:green']
        x4 = np.arange(len(m_keys))
        ax.bar(x4, m_vals, color=bar_c, alpha=0.88)
        for i, v in enumerate(m_vals):
            ax.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=7)
        ax.set_xticks(x4); ax.set_xticklabels(m_lbls, fontsize=7.5)
        ax.set_title('G4: Expert-Masked 4→2 Native RW Distillation Rel Err (Lower = Better)')
        ax.set_ylabel('Mean Test-512 Active Relative L2 Error'); ax.grid(True, axis='y', alpha=0.3)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[v2 plot] warning: {exc}', flush=True)


def run_v2_closedloop(
    work_dir: str = '/root/autodl-tmp/native_mlp/outputs/native_mlp',
    total_steps: int = 2000,
    run_tag: str = 'v2_closedloop',
    seed: int = 42,
) -> Dict[str, object]:
    t_all = time.time()
    configure_precision(disable_tf32=False, seed=seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = native_mlp_default_config(work_dir=work_dir)
    bundle = load_frozen_base_bundle(cfg, ['cars', 'mnist'], device=device)
    bundle.base_vision.requires_grad_(False).eval()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(cfg.resolve_stage1_dictionary_ckpt(), map_location=device)
    dictionary.requires_grad_(False).eval()

    print('[V2] Building TRUE native-expert-state FP32 B10 ablation cache...', flush=True)
    cache = build_b10_native_ablation_cache(cfg, bundle, dictionary, device, cache_dtype=torch.float32, seed=seed)
    cov = cache.coverage_summary
    print(f'[V2] Cache built in {cache.build_sec:.1f}s | selected={cov["selected_counts"]} | splits={cov["split_counts"]} | iface_diff={cov["interface_identity_max_abs_diff"]:.3e}', flush=True)

    # Check shared bilingual availability
    n_bi_tot = int(cov['eligible_counts']['shared_bilingual'])
    print(f'[V2] Shared bilingual threshold audit: {cov["shared_bilingual_threshold_audit"]}', flush=True)

    # Prepare seen/unseen eval splits
    seen_eval_pos = cache.train_pos[:256]
    unseen_all_pos = cache.test_unseen_pos
    unseen_cp_pos = unseen_all_pos[cache.atom_kind[unseen_all_pos] == 2]
    unseen_mp_pos = unseen_all_pos[cache.atom_kind[unseen_all_pos] == 3]
    unseen_sh_bi_pos = cache.shared_bi_test_unseen_pos

    # ---- Reference Baselines ----
    print('[V2] Computing 64D Raw-RW / Func-PCA baselines & Free-z-32 vs Free-z-Full...', flush=True)
    pca_res = _compute_pca_64d_baselines(cache, seen_eval_pos, unseen_all_pos, device)
    print(f'  [PCA-64D] Func-PCA Seen={pca_res["func_pca_64d"]["seen"]["qset_cos_F"]:.4f} Unseen={pca_res["func_pca_64d"]["unseen"]["qset_cos_F"]:.4f} | Raw-PCA Unseen={pca_res["raw_pca_64d"]["unseen"]["qset_cos_F"]:.4f}', flush=True)

    rng_fz = np.random.default_rng(seed + 55)
    pos32_fz = np.sort(rng_fz.choice(cache.train_pos, size=32, replace=False))
    fz32 = _train_free_z_baseline(cache, pos32_fz, steps=1000, device=device, tag='Free-z-32', seed=seed)
    fz_full = _train_free_z_baseline(cache, cache.train_pos, steps=1200, device=device, tag='Free-z-Full', seed=seed)

    # Precompute disjoint Test-512 co-active s_ij matrices for G3
    print('[V2] Computing disjoint official Test-512 co-active s_ij matrices for G3...', flush=True)
    s_seen, c_seen = _compute_disjoint_test_sij_matrix(cache, seen_eval_pos, n_probe_per_task=24)
    s_unseen, c_unseen = _compute_disjoint_test_sij_matrix(cache, unseen_all_pos, n_probe_per_task=24)
    g3_raw_seen = _eval_g3_from_coords(pca_res['raw_pca_64d_z_seen'], s_seen, c_seen)
    g3_raw_unseen = _eval_g3_from_coords(pca_res['raw_pca_64d_z_unseen'], s_unseen, c_unseen)
    s_fz32, c_fz32 = _compute_disjoint_test_sij_matrix(cache, pos32_fz, n_probe_per_task=24)
    g3_fz32 = _eval_g3_from_coords(fz32['z_eval'], s_fz32, c_fz32)
    s_fzf, c_fzf = _compute_disjoint_test_sij_matrix(cache, cache.train_pos[:128], n_probe_per_task=24)
    g3_fzfull = _eval_g3_from_coords(fz_full['z_eval'], s_fzf, c_fzf)
    print(f'  [G3 Ref] Raw-RW PCA-64 Seen ρ={g3_raw_seen["spearman_rho"]:.4f} Unseen ρ={g3_raw_unseen["spearman_rho"]:.4f} | Free-z-32 ρ={g3_fz32["spearman_rho"]:.4f} | Free-z-Full ρ={g3_fzfull["spearman_rho"]:.4f}', flush=True)

    # ---- Train 3 Controlled Neural Arms ----
    arm_cfgs = [
        ('arm0_pred_only', 'qset_dir_energy', 0.0, 0.0, 0.0),
        ('armA_qset_rel_geo', 'qset_rel', 2.0, 0.2, 0.5),
        ('armB_dir_energy_geo', 'qset_dir_energy', 2.0, 0.2, 0.5),
    ]
    models_map: Dict[str, ClosedLoopFunctionalModel] = {}
    arms_out: Dict[str, object] = {}
    g4_coords_cars: Dict[str, torch.Tensor] = {}
    g4_coords_mnist: Dict[str, torch.Tensor] = {}

    # Candidate pools for G4 distillation (up to 256 train+unseen Cars & MNIST atoms)
    cand_c_pos = np.concatenate([
        cache.train_pos[cache.atom_kind[cache.train_pos] == 2][:192],
        unseen_cp_pos[:64],
    ])
    cand_m_pos = np.concatenate([
        cache.train_pos[cache.atom_kind[cache.train_pos] == 3][:192],
        unseen_mp_pos[:64],
    ])

    for arm_name, pmode, lg, ls, lb in arm_cfgs:
        model, tinfo = _train_closed_loop_arm(
            cache, arm_name=arm_name, pred_mode=pmode,
            lambda_geo=lg, lambda_same=ls, lambda_bi=lb,
            total_steps=total_steps, device=device, seed=seed,
        )
        models_map[arm_name] = model
        g1 = _eval_g1_g2_split(model, cache, seen_eval_pos, n_ctx=8, n_qry=8, seed=901)
        g2_all = _eval_g1_g2_split(model, cache, unseen_all_pos, n_ctx=8, n_qry=8, seed=902)
        g2_cp = _eval_g1_g2_split(model, cache, unseen_cp_pos, n_ctx=8, n_qry=8, seed=903)
        g2_mp = _eval_g1_g2_split(model, cache, unseen_mp_pos, n_ctx=8, n_qry=8, seed=904)
        g2_bi = _eval_g2_cross_expert_shared(model, cache, unseen_sh_bi_pos)

        z_seen_g3 = _infer_coords_batched(model, cache, seen_eval_pos, cache.atom_test_pool, H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars, n_uniform=8, slot=1)
        z_unseen_g3 = _infer_coords_batched(model, cache, unseen_all_pos, cache.atom_test_pool, H_source=cache.H_test, B_source=cache.B_test, is_cars_source=cache.test_is_cars, n_uniform=8, slot=1)
        g3_s = _eval_g3_from_coords(z_seen_g3, s_seen, c_seen)
        g3_u = _eval_g3_from_coords(z_unseen_g3, s_unseen, c_unseen)

        # Infer train-probe coordinates for G4 group formation (zero Test-512 leakage into grouping!)
        g4_coords_cars[arm_name] = _infer_coords_batched(model, cache, cand_c_pos, cache.atom_train_pool, H_source=cache.H_1024, B_source=cache.B_1024, is_cars_source=cache.img_is_cars, n_uniform=8, slot=0)
        g4_coords_mnist[arm_name] = _infer_coords_batched(model, cache, cand_m_pos, cache.atom_train_pool, H_source=cache.H_1024, B_source=cache.B_1024, is_cars_source=cache.img_is_cars, n_uniform=8, slot=0)

        print(
            f'  [Gates {arm_name}] G1 cos_F={g1["qset_cos_F_ctx8"]:.4f} swap={g1["swap_2way_acc"]:.3f} | '
            f'G2 cos_F={g2_all["qset_cos_F_ctx8"]:.4f} bi_z={g2_bi.get("coord_cos_cars_vs_mnist", 0.0):.3f} | '
            f'G3 ρ(S/U)={g3_s["spearman_rho"]:.4f}/{g3_u["spearman_rho"]:.4f} NN1_s(U)={g3_u["nn1_true_s_ij"]:.5f} (rand={g3_u["random_pair_s_ij"]:.5f})',
            flush=True,
        )
        arms_out[arm_name] = {
            'train_info': tinfo,
            'G1_seen': g1,
            'G2_unseen_all': g2_all,
            'G2_unseen_cars_priv': g2_cp,
            'G2_unseen_mnist_priv': g2_mp,
            'G2_unseen_shared_cross_expert': g2_bi,
            'G3_seen': g3_s,
            'G3_unseen': g3_u,
        }

    # ---- G4: C6 Sanity + 32-Anchor Expert-Masked 4->2 Native RW Distillation ----
    print('[V2] Running G4: C6 distillation sanity + 32 matched 4->2 native RW distillations...', flush=True)
    from .contract_tests import _run_distill_eval
    c6_sanity = {}
    aid_c0 = int(cache.selected_atom_ids[cand_c_pos[0]])
    fit_c_t = torch.from_numpy(cache.train_img_ids[:64]).to(device)
    te_c_t = torch.arange(0, 128, device=device)
    rt2 = cache.r_all[[aid_c0, aid_c0]]; bt2 = cache.b1_all[[aid_c0, aid_c0]]; wt2 = cache.w_all[[aid_c0, aid_c0]]
    inc2 = torch.tensor([True, True]); inm2 = torch.tensor([False, False])
    for cname, wmult in (('dup_exact_2w', 2.0), ('dup_2to1_1w', 1.0)):
        c6_sanity[cname] = _run_distill_eval(
            cache.H_1024[fit_c_t], cache.B_1024[fit_c_t], cache.img_is_cars[fit_c_t.cpu()],
            cache.H_test[te_c_t], cache.B_test[te_c_t], cache.test_is_cars[te_c_t.cpu()],
            rt2, bt2, wt2, inc2, inm2, rt2[:1], bt2[:1], wt2[:1] * wmult, inc2[:1], inm2[:1],
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps, steps=300, lr=1e-3,
        )
    print(f'  [G4 C6 Sanity] dup_exact={c6_sanity["dup_exact_2w"]["final_rel_err"]:.3e} dup_2to1={c6_sanity["dup_2to1_1w"]["final_rel_err"]:.3e}', flush=True)

    def _raw_rw_sim_mat(pos_arr: np.ndarray) -> np.ndarray:
        aids_t = torch.from_numpy(cache.selected_atom_ids[pos_arr]).to(device)
        wr = F.normalize(cache.w_all[aids_t], dim=-1)
        rr = F.normalize(cache.r_all[aids_t], dim=-1)
        return ((wr @ wr.T) * (rr @ rr.T).clamp_min(0.0)).cpu().numpy()

    g4_rng = np.random.default_rng(seed + 404)
    methods_keys = ['unopt_top2_trunc', 'matched_random', 'arm0_pred_only_nn', 'armA_qset_rel_geo_nn', 'armB_dir_energy_geo_nn', 'signed_raw_rw_nn']
    per_method: Dict[str, List[Dict[str, float]]] = {k: [] for k in methods_keys}

    for is_cars_g, cand_pos, coords_map in ((True, cand_c_pos, g4_coords_cars), (False, cand_m_pos, g4_coords_mnist)):
        M_c = len(cand_pos)
        aids_c = cache.selected_atom_ids[cand_pos]
        tr_slice = cache.train_img_ids[:352] if is_cars_g else cache.train_img_ids[352:]
        am_c = cache.active_mask_1024[tr_slice][:, aids_c].numpy().astype(np.float32)  # [352, M_c]
        inter = am_c.T @ am_c
        sums = am_c.sum(axis=0)
        jacc = inter / np.maximum(sums[:, None] + sums[None, :] - inter, 1.0)
        raw_sim = _raw_rw_sim_mat(cand_pos)
        anc_locs = g4_rng.choice(M_c, size=min(16, M_c), replace=False)

        for anc_l in anc_locs:
            ai_l = int(anc_l)
            # Pick 3 nearest neighbors in each representation
            def _pick_nn(sim_row: np.ndarray) -> List[int]:
                sr = sim_row.copy(); sr[ai_l] = -1e9
                peers = np.argsort(sr)[::-1][:3]
                return [int(aids_c[ai_l])] + [int(aids_c[int(p)]) for p in peers]

            # Build Arm B first to compute target Jaccard overlap for matched random
            zb_sim = (coords_map['armB_dir_energy_geo'][ai_l:ai_l + 1] @ coords_map['armB_dir_energy_geo'].T).squeeze(0).cpu().numpy()
            za_sim = (coords_map['armA_qset_rel_geo'][ai_l:ai_l + 1] @ coords_map['armA_qset_rel_geo'].T).squeeze(0).cpu().numpy()
            z0_sim = (coords_map['arm0_pred_only'][ai_l:ai_l + 1] @ coords_map['arm0_pred_only'].T).squeeze(0).cpu().numpy()
            grp_b = _pick_nn(zb_sim)
            grp_a = _pick_nn(za_sim)
            grp_0 = _pick_nn(z0_sim)
            grp_rw = _pick_nn(raw_sim[ai_l])

            # Matched-Jaccard random peers (closest Jaccard overlap to Arm B peers, excluding Arm B)
            b_locs = np.argsort(np.where(np.arange(M_c) == ai_l, -1e9, zb_sim))[::-1][:3]
            target_j = float(jacc[ai_l, b_locs].mean())
            j_dist = np.abs(jacc[ai_l] - target_j)
            j_dist[ai_l] = 1e9
            for bl in b_locs:
                j_dist[int(bl)] = 1e9
            cand_rj = np.argsort(j_dist)[:12]
            r_locs = g4_rng.choice(cand_rj, size=3, replace=False)
            grp_rand = [int(aids_c[ai_l])] + [int(aids_c[int(p)]) for p in r_locs]

            per_method['unopt_top2_trunc'].append(_distill_4to2_stable(cache, grp_b, is_cars_group=is_cars_g, steps=0, seed=seed + ai_l, optimize=False))
            per_method['matched_random'].append(_distill_4to2_stable(cache, grp_rand, is_cars_group=is_cars_g, steps=250, seed=seed + ai_l, optimize=True))
            per_method['arm0_pred_only_nn'].append(_distill_4to2_stable(cache, grp_0, is_cars_group=is_cars_g, steps=250, seed=seed + ai_l, optimize=True))
            per_method['armA_qset_rel_geo_nn'].append(_distill_4to2_stable(cache, grp_a, is_cars_group=is_cars_g, steps=250, seed=seed + ai_l, optimize=True))
            per_method['armB_dir_energy_geo_nn'].append(_distill_4to2_stable(cache, grp_b, is_cars_group=is_cars_g, steps=250, seed=seed + ai_l, optimize=True))
            per_method['signed_raw_rw_nn'].append(_distill_4to2_stable(cache, grp_rw, is_cars_group=is_cars_g, steps=250, seed=seed + ai_l, optimize=True))

    g4_summary = {}
    rand_rels = np.array([x['test_rel_active'] for x in per_method['matched_random']])
    for mk in methods_keys:
        rels = np.array([x['test_rel_active'] for x in per_method[mk]])
        coss = np.array([x['test_cos_active'] for x in per_method[mk]])
        win = float((rels < rand_rels).mean()) if mk != 'matched_random' else 0.5
        pval = float(wilcoxon(rels, rand_rels).pvalue) if (mk != 'matched_random' and np.any(rels != rand_rels)) else 1.0
        g4_summary[mk] = {
            'n_groups': len(rels),
            'test_rel_active_mean': round(float(rels.mean()), 4),
            'test_rel_active_median': round(float(np.median(rels)), 4),
            'test_cos_active_mean': round(float(coss.mean()), 4),
            'win_rate_vs_matched_random': round(win, 4),
            'wilcoxon_p_vs_matched_random': round(pval, 5),
        }
        print(f'  [G4 {mk:22s}] rel_mean={rels.mean():.4f} cos_mean={coss.mean():.4f} win_vs_rand={win:.3f} p={pval:.4f}', flush=True)

    # Save artifacts
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == 'cuda' else 0.0
    report = {
        'stage': 'stage2_vmf_b10_v2_closedloop',
        'run_tag': run_tag,
        'total_steps': total_steps,
        'total_elapsed_sec': round(time.time() - t_all, 1),
        'peak_vram_mb': round(peak_mb, 1),
        'coverage_summary': cov,
        'baselines': {
            'raw_pca_64d': pca_res['raw_pca_64d'],
            'func_pca_64d': pca_res['func_pca_64d'],
            'free_z_32': {k: v for k, v in fz32.items() if k != 'z_eval'},
            'free_z_full': {k: v for k, v in fz_full.items() if k != 'z_eval'},
        },
        'G3_raw_rw_pca_64d': {'seen': g3_raw_seen, 'unseen': g3_raw_unseen},
        'G3_free_z': {'free_z_32': g3_fz32, 'free_z_full': g3_fzfull},
        'arms': arms_out,
        'G4_distillation_4to2': {
            'c6_sanity': c6_sanity,
            'methods': g4_summary,
        },
        'ec_status': 'not_run',
    }
    report_path = cfg.reports_path / f'stage2_vmf_b10_{run_tag}.json'
    plot_path = cfg.reports_path / f'stage2_vmf_b10_{run_tag}.png'
    ckpt_path = cfg.checkpoints_path / f'stage2_vmf_b10_{run_tag}.pt'
    atomic_write_json(report_path, report)
    _save_v2_plot(report, plot_path)
    atomic_torch_save(ckpt_path, {
        'run_tag': run_tag,
        'armB_state_dict': models_map['armB_dir_energy_geo'].state_dict(),
        'armA_state_dict': models_map['armA_qset_rel_geo'].state_dict(),
    })
    return {
        'report': str(report_path),
        'plot': str(plot_path),
        'checkpoint': str(ckpt_path),
        'total_elapsed_sec': report['total_elapsed_sec'],
        'peak_vram_mb': report['peak_vram_mb'],
        'n_bilingual_shared_eligible': n_bi_tot,
        'ec_status': 'not_run',
    }
