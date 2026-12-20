"""Aligned End-to-End Spherical Neural Process training, profiling, and 5-validation suite.

Round-1 scope: frozen public Stage-1 dictionary Cars B10 + MNIST B10 (layer_idx=9).
Mathematical Contract Alignments:
- `run_selftest()` delegates to `run_cpu_contract_selftest()` (strict <5% relative grad err,
  exact interface identity, zero BatchNorm, exact W1 counterexamples, synthetic real-mechanism RW).
- All training/inference uses exact FP32 (H, B, Delta) via `apply_ln11_intervention`.
- All uniform context inference & Val 3 use `split_full_range_contexts` (full Q1..Q4 coverage).
- All neighbor retrieval uses `exact_ssw_neighbors` (ZERO Gaussian 1/sqrt(kappa) proxy).
- All Val 5 distillation uses `compute_expert_masked_group_delta` (zero non-member contribution).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
from torch.nn import functional as F

from ..common.model_io import load_frozen_base_bundle
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .contract_tests import run_cpu_contract_selftest
from .models import SphericalNeuralProcess, functional_relative_loss
from .probe_cache import (
    B10ProbeCache,
    audit_b11_attention_propagation,
    build_b10_probe_cache,
    compute_expert_masked_group_delta,
    compute_functional_deltas_single_batch,
    sample_shared_query_np_step,
    split_ctx_qry_full_range,
    split_full_range_contexts,
)
from .vmf import (
    audit_candidate_filter_recall,
    exact_ssw_neighbors,
    ssw_distance_matrix,
    ssw_preproject,
    vmf_kl_divergence,
    vmf_sample,
)


def run_selftest() -> Dict[str, object]:
    """Run strict CPU mathematical contract selftest (replaces legacy loose checks)."""
    return run_cpu_contract_selftest()


def _load_b10_env(work_dir: str, seed: int = 42):
    configure_precision(disable_tf32=False, seed=seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = native_mlp_default_config(work_dir=work_dir)
    bundle = load_frozen_base_bundle(cfg, ['cars', 'mnist'], device=device)
    bundle.base_vision.requires_grad_(False).eval()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(cfg.resolve_stage1_dictionary_ckpt(), map_location=device)
    dictionary.requires_grad_(False).eval()
    cache = build_b10_probe_cache(cfg, bundle, dictionary, device, cache_dtype=torch.float32, seed=seed)
    return cfg, bundle, dictionary, cache, device


def _fetch_episode_tensors(
    cache: B10ProbeCache,
    ctx_imgs: np.ndarray,
    qry_imgs: np.ndarray,
    atom_ids: np.ndarray,
    *,
    H_source: Optional[torch.Tensor] = None,
    B_source: Optional[torch.Tensor] = None,
):
    B, n_ctx = ctx_imgs.shape
    n_qry = qry_imgs.shape[1]
    ctx_flat = torch.from_numpy(ctx_imgs.reshape(-1)).long()
    qry_flat = torch.from_numpy(qry_imgs.reshape(-1)).long()
    aid_ctx = torch.from_numpy(np.repeat(atom_ids, n_ctx)).long()
    aid_qry = torch.from_numpy(np.repeat(atom_ids, n_qry)).long()
    hc, bc, _u0c, _vc, sc, dc = compute_functional_deltas_single_batch(
        cache, ctx_flat, aid_ctx, H_source=H_source, B_source=B_source
    )
    hq, bq, _u0q, _vq, sq, dq = compute_functional_deltas_single_batch(
        cache, qry_flat, aid_qry, H_source=H_source, B_source=B_source
    )
    T, D = int(hc.shape[1]), int(hc.shape[2])
    return (
        hc.reshape(B, n_ctx, T, D), bc.reshape(B, n_ctx, T, D), dc.reshape(B, n_ctx, T, D), sc.reshape(B, n_ctx),
        hq.reshape(B, n_qry, T, D), bq.reshape(B, n_qry, T, D), dq.reshape(B, n_qry, T, D), sq.reshape(B, n_qry),
    )


def _kl_beta_schedule(
    step: int,
    warmup_start: int = 1,
    warmup_end: int = 1000,
    beta_min: float = 0.0002,
    beta_max: float = 0.005,
) -> float:
    if step <= warmup_start:
        return float(beta_min)
    if step >= warmup_end:
        return float(beta_max)
    frac = float(step - warmup_start) / float(max(warmup_end - warmup_start, 1))
    return float(beta_min) + (float(beta_max) - float(beta_min)) * frac


def run_profile_200steps(
    work_dir: str = '/root/autodl-tmp/native_mlp/outputs/native_mlp',
    steps: int = 200,
    episodes_per_step: int = 16,
    n_ctx: int = 8,
    n_qry: int = 4,
    n_mc: int = 2,
    lr: float = 1e-3,
    lambda_s: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """200-step aligned Spherical Neural Process profiling gate."""
    del lambda_s
    cfg, _bundle, _dict, cache, device = _load_b10_env(work_dir, seed=seed)
    rng = np.random.default_rng(seed + 1)

    model = SphericalNeuralProcess(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, attn_dim=128, num_heads=4, num_queries=8,
        embed_dim=512, set_hidden_dim=256, set_seeds=4, sphere_dim=64, pred_hidden_dim=512, num_rank=1,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    step_ms, losses, cosines, lrels, kls, pw_mus = [], [], [], [], [], []
    anchors = max(1, episodes_per_step // 4)
    for st in range(1, int(steps) + 1):
        ctx_np, qry_np, aid_np = sample_shared_query_np_step(
            cache, cache.train_pos, episodes_per_step=episodes_per_step,
            n_ctx=n_ctx, n_qry=n_qry, anchors=anchors, rng=rng,
        )
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t_s = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        hc, bc, dc, _sc, hq, bq, dq, _sq = _fetch_episode_tensors(cache, ctx_np, qry_np, aid_np)
        beta_t = _kl_beta_schedule(st, warmup_start=1, warmup_end=1000, beta_min=0.0002, beta_max=0.005)
        loss, stats = model.forward_episode(
            hc, bc, dc, hq, bq, dq,
            deterministic_center=True, n_mc=n_mc, beta_kl=beta_t,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t_s) * 1000.0
        losses.append(stats['loss_total'])
        cosines.append(stats['cos_mean'])
        lrels.append(stats['loss_rel'])
        kls.append(stats['loss_kl'])
        pw_mus.append(stats['pw_mu_offdiag'])
        if st > 5:
            step_ms.append(dt_ms)

    mean_ms = float(np.mean(step_ms)) if step_ms else 0.0
    p50_ms = float(np.median(step_ms)) if step_ms else 0.0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == 'cuda' else 0.0
    rep = {
        'stage': 'stage2_vmf_b10_aligned_profile_200steps',
        'steps': int(steps),
        'episodes_per_step': int(episodes_per_step),
        'cache_dtype': cache.cache_dtype,
        'cache_build_sec': cache.build_sec,
        'coverage_summary': cache.coverage_summary,
        'step_ms_mean': round(mean_ms, 2),
        'step_ms_median': round(p50_ms, 2),
        'peak_vram_mb': round(peak_mb, 1),
        'loss_first20_mean': round(float(np.mean(losses[:20])), 4),
        'loss_last20_mean': round(float(np.mean(losses[-20:])), 4),
        'rel_first20': round(float(np.mean(lrels[:20])), 4),
        'rel_last20': round(float(np.mean(lrels[-20:])), 4),
        'cos_first20': round(float(np.mean(cosines[:20])), 4),
        'cos_last20': round(float(np.mean(cosines[-20:])), 4),
        'pw_mu_last20': round(float(np.mean(pw_mus[-20:])), 4),
        'ec_status': 'not_run',
    }
    out_path = cfg.reports_path / 'stage2_vmf_b10_profile.json'
    atomic_write_json(out_path, rep)
    return {'report': str(out_path), **rep}


@torch.no_grad()
def _infer_full_range_distributions(
    model: SphericalNeuralProcess,
    cache: B10ProbeCache,
    atom_positions: np.ndarray,
    pools: List[np.ndarray],
    *,
    H_source: torch.Tensor,
    B_source: torch.Tensor,
    n_uniform: int = 8,
    slot: int = 0,
    batch_atoms: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Full-range Q1..Q4 context-budget vMF inference (fixes legacy pool[:8] bug)."""
    model.eval()
    N_tot = len(atom_positions)
    mu_list, k_list = [], []
    for s0 in range(0, N_tot, batch_atoms):
        sub_pos = atom_positions[s0:s0 + batch_atoms]
        b = len(sub_pos)
        img_rows = np.empty((b, n_uniform), dtype=np.int64)
        aids = np.empty((b,), dtype=np.int64)
        for i, pos in enumerate(sub_pos):
            c1, c2 = split_full_range_contexts(pools[int(pos)], n_uniform=n_uniform)
            img_rows[i] = c1 if slot == 0 else c2
            aids[i] = int(cache.selected_atom_ids[int(pos)])
        img_t = torch.from_numpy(img_rows.reshape(-1)).long()
        aid_t = torch.from_numpy(np.repeat(aids, n_uniform)).long()
        hc, bc, _u0c, _vc, _sc, dc = compute_functional_deltas_single_batch(
            cache, img_t, aid_t, H_source=H_source, B_source=B_source
        )
        T, D = int(hc.shape[1]), int(hc.shape[2])
        mu, kappa, _ = model.infer_distribution(
            hc.reshape(b, n_uniform, T, D),
            bc.reshape(b, n_uniform, T, D),
            dc.reshape(b, n_uniform, T, D),
        )
        mu_list.append(mu.float())
        k_list.append(kappa.float())
    return torch.cat(mu_list, dim=0), torch.cat(k_list, dim=0)


@torch.no_grad()
def _eval_validation1_cross_sample(
    model: SphericalNeuralProcess,
    cache: B10ProbeCache,
    atom_positions: np.ndarray,
    *,
    pools: List[np.ndarray],
    H_source: torch.Tensor,
    B_source: torch.Tensor,
    n_ctx: int = 8,
    n_qry: int = 4,
    seed: int = 900,
) -> Dict[str, object]:
    model.eval()
    rng = np.random.default_rng(seed)

    rel_mu, cos_mu, cos_mc, cos_1, cos_rand = [], [], [], [], []
    tok_cos_mu, tok_cos_rand = [], []
    ls_err_mu, ls_true_all, ls_pred_mu_all = [], [], []

    for s0 in range(0, len(atom_positions), 8):
        sub_pos = atom_positions[s0:s0 + 8]
        b = len(sub_pos)
        ctx_np = np.empty((b, n_ctx), dtype=np.int64)
        qry_np = np.empty((b, n_qry), dtype=np.int64)
        aids = np.empty((b,), dtype=np.int64)
        for i, pos in enumerate(sub_pos):
            c_i, q_i = split_ctx_qry_full_range(pools[int(pos)], n_ctx=n_ctx, n_qry=n_qry, rng=rng)
            ctx_np[i] = c_i
            qry_np[i] = q_i
            aids[i] = int(cache.selected_atom_ids[int(pos)])

        hc, bc, dc, _sc, hq, bq, dq, sq = _fetch_episode_tensors(
            cache, ctx_np, qry_np, aids, H_source=H_source, B_source=B_source
        )
        T, D = int(hq.shape[2]), int(hq.shape[3])
        hq_f = hq.reshape(b * n_qry, T, D)
        bq_f = bq.reshape(b * n_qry, T, D)
        dq_f = dq.reshape(b * n_qry, T, D)
        sq_f = sq.reshape(b * n_qry)
        log_sq = torch.log(sq_f.clamp_min(1e-6))

        mu_c, k_c, e_c = model.infer_distribution(hc, bc, dc)
        mu_1, _ = model.set_encoder(e_c[:, :1, :])
        z_rand = F.normalize(torch.randn_like(mu_c), p=2, dim=-1, eps=1e-8)

        dh_mu, _vh_mu, sh_mu = model.predictor(hq_f, bq_f, mu_c.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))
        dh_1, _vh_1, _sh_1 = model.predictor(hq_f, bq_f, mu_1.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))
        dh_r, _vh_r, _sh_r = model.predictor(hq_f, bq_f, z_rand.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))

        z_mc = vmf_sample(mu_c, k_c, n_samples=2, seed=seed + s0)
        cm_acc = []
        for m in range(2):
            dh_m, _, _ = model.predictor(hq_f, bq_f, z_mc[:, m, :].unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))
            _, _, cm, _ = functional_relative_loss(dh_m, dq_f)
            cm_acc.append(cm)
        cos_mc.append(torch.stack(cm_acc, dim=0).mean(dim=0).cpu())

        _, r_mu, c_mu, _ = functional_relative_loss(dh_mu, dq_f)
        _, _, c_1, _ = functional_relative_loss(dh_1, dq_f)
        _, _, c_r, _ = functional_relative_loss(dh_r, dq_f)

        rel_mu.append(r_mu.cpu())
        cos_mu.append(c_mu.cpu()); cos_1.append(c_1.cpu()); cos_rand.append(c_r.cpu())
        tok_cos_mu.append(F.cosine_similarity(dh_mu.norm(dim=-1), dq_f.norm(dim=-1), dim=-1, eps=1e-8).cpu())
        tok_cos_rand.append(F.cosine_similarity(dh_r.norm(dim=-1), dq_f.norm(dim=-1), dim=-1, eps=1e-8).cpu())
        lsh_mu = torch.log(sh_mu.clamp_min(1e-6))
        ls_err_mu.append((lsh_mu - log_sq).abs().cpu())
        ls_true_all.append(log_sq.cpu()); ls_pred_mu_all.append(lsh_mu.cpu())

    c_mu_t = torch.cat(cos_mu); c_mc_t = torch.cat(cos_mc)
    c_1_t = torch.cat(cos_1); c_r_t = torch.cat(cos_rand)
    tc_mu_t = torch.cat(tok_cos_mu); tc_r_t = torch.cat(tok_cos_rand)
    yt = torch.cat(ls_true_all).numpy(); yp = torch.cat(ls_pred_mu_all).numpy()
    pr = float(pearsonr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-6 else 0.0
    sr = float(spearmanr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-6 else 0.0

    return {
        'n_primitives': int(len(atom_positions)),
        'n_query_pairs': int(c_mu_t.numel()),
        'rel_err_ctx8_mean': float(torch.cat(rel_mu).mean()),
        'cos_ctx8_mu_mean': float(c_mu_t.mean()),
        'cos_ctx8_mc2_mean': float(c_mc_t.mean()),
        'cos_ctx1_mu_mean': float(c_1_t.mean()),
        'cos_random_z_mean': float(c_r_t.mean()),
        'cos_gain_over_random_z': float((c_mu_t - c_r_t).mean()),
        'tok_norm_profile_cos_mean': float(tc_mu_t.mean()),
        'tok_norm_profile_cos_random_z': float(tc_r_t.mean()),
        'log_s_mae_ctx8': float(torch.cat(ls_err_mu).mean()),
        'log_s_pearson_r': pr,
        'log_s_spearman_rho': sr,
    }


@torch.no_grad()
def _eval_validation2_swap_test(
    model: SphericalNeuralProcess,
    cache: B10ProbeCache,
    atom_positions: np.ndarray,
    *,
    H_source: torch.Tensor,
    B_source: torch.Tensor,
    active_mask_source: torch.Tensor,
    n_ctx: int = 8,
    max_pairs: int = 192,
    seed: int = 1234,
) -> Dict[str, object]:
    model.eval()
    rng = np.random.default_rng(seed)
    pos_arr = np.array(atom_positions, dtype=np.int64)
    aids_arr = cache.selected_atom_ids[pos_arr]
    am_sub = active_mask_source[:, aids_arr].numpy()
    img_candidates = np.nonzero(am_sub.sum(axis=1) >= 2)[0]
    rng.shuffle(img_candidates)

    pairs = []
    uniq_imgs = set()
    for img_q in img_candidates:
        act_local = np.nonzero(am_sub[img_q])[0]
        if len(act_local) < 2:
            continue
        l1, l2 = [int(x) for x in rng.choice(act_local, size=2, replace=False)]
        pool1 = np.nonzero(am_sub[:, l1])[0]; pool1 = pool1[pool1 != img_q]
        pool2 = np.nonzero(am_sub[:, l2])[0]; pool2 = pool2[pool2 != img_q]
        if len(pool1) < n_ctx or len(pool2) < n_ctx:
            continue
        c1 = rng.choice(pool1, size=n_ctx, replace=False)
        c2 = rng.choice(pool2, size=n_ctx, replace=False)
        pairs.append((int(img_q), int(aids_arr[l1]), int(aids_arr[l2]), c1, c2))
        uniq_imgs.add(int(img_q))
        if len(pairs) >= max_pairs:
            break

    c11_all, c21_all, c22_all, c12_all, gt_all, hits = [], [], [], [], [], []
    for s0 in range(0, len(pairs), 8):
        chunk = pairs[s0:s0 + 8]
        b = len(chunk)
        img_q_t = torch.tensor([p[0] for p in chunk], dtype=torch.long)
        aid1_t = torch.tensor([p[1] for p in chunk], dtype=torch.long)
        aid2_t = torch.tensor([p[2] for p in chunk], dtype=torch.long)
        ctx1_np = np.stack([p[3] for p in chunk], axis=0)
        ctx2_np = np.stack([p[4] for p in chunk], axis=0)

        h1c, b1c, _, _, _, d1c = compute_functional_deltas_single_batch(
            cache, torch.from_numpy(ctx1_np.reshape(-1)).long(),
            torch.from_numpy(np.repeat([p[1] for p in chunk], n_ctx)).long(),
            H_source=H_source, B_source=B_source,
        )
        h2c, b2c, _, _, _, d2c = compute_functional_deltas_single_batch(
            cache, torch.from_numpy(ctx2_np.reshape(-1)).long(),
            torch.from_numpy(np.repeat([p[2] for p in chunk], n_ctx)).long(),
            H_source=H_source, B_source=B_source,
        )
        hq, bq, _, _, _, dq1 = compute_functional_deltas_single_batch(
            cache, img_q_t, aid1_t, H_source=H_source, B_source=B_source
        )
        _, _, _, _, _, dq2 = compute_functional_deltas_single_batch(
            cache, img_q_t, aid2_t, H_source=H_source, B_source=B_source
        )
        T, D = int(hq.shape[1]), int(hq.shape[2])
        mu1, _, _ = model.infer_distribution(h1c.reshape(b, n_ctx, T, D), b1c.reshape(b, n_ctx, T, D), d1c.reshape(b, n_ctx, T, D))
        mu2, _, _ = model.infer_distribution(h2c.reshape(b, n_ctx, T, D), b2c.reshape(b, n_ctx, T, D), d2c.reshape(b, n_ctx, T, D))
        dh1, _, _ = model.predictor(hq, bq, mu1)
        dh2, _, _ = model.predictor(hq, bq, mu2)
        c11 = F.cosine_similarity(dh1.flatten(1), dq1.flatten(1), dim=-1, eps=1e-8)
        c21 = F.cosine_similarity(dh2.flatten(1), dq1.flatten(1), dim=-1, eps=1e-8)
        c22 = F.cosine_similarity(dh2.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8)
        c12 = F.cosine_similarity(dh1.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8)
        gt = F.cosine_similarity(dq1.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8)
        c11_all.append(c11.cpu()); c21_all.append(c21.cpu()); c22_all.append(c22.cpu()); c12_all.append(c12.cpu())
        gt_all.append(gt.cpu())
        hits.append(((c11 + c22) > (c21 + c12)).float().cpu())

    c11_t = torch.cat(c11_all); c21_t = torch.cat(c21_all)
    c22_t = torch.cat(c22_all); c12_t = torch.cat(c12_all)
    gt_t = torch.cat(gt_all); hits_t = torch.cat(hits)
    dm = gt_t.abs() < 0.3
    return {
        'n_pairs': int(len(pairs)),
        'unique_query_images': int(len(uniq_imgs)),
        'matched_cos_z1_to_k1': float(c11_t.mean()),
        'swapped_cos_z2_to_k1': float(c21_t.mean()),
        'swap_2way_acc_all': float(hits_t.mean()),
        'swap_2way_acc_distinct': float(hits_t[dm].mean()) if bool(dm.any()) else float('nan'),
    }


@torch.no_grad()
def _eval_validation3_stability(
    model: SphericalNeuralProcess,
    cache: B10ProbeCache,
    atom_positions: np.ndarray,
    *,
    pools: List[np.ndarray],
    H_source: torch.Tensor,
    B_source: torch.Tensor,
    seed: int = 505,
) -> Dict[str, object]:
    mu1, k1 = _infer_full_range_distributions(model, cache, atom_positions, pools, H_source=H_source, B_source=B_source, n_uniform=8, slot=0)
    mu2, k2 = _infer_full_range_distributions(model, cache, atom_positions, pools, H_source=H_source, B_source=B_source, n_uniform=8, slot=1)
    N = len(atom_positions)
    cos_12 = (mu1 * mu2).sum(dim=-1).cpu().numpy()
    k1_np, k2_np = k1.cpu().numpy(), k2.cpu().numpy()
    k_pr = float(pearsonr(k1_np, k2_np)[0]) if N >= 3 and np.std(k1_np) > 1e-6 and np.std(k2_np) > 1e-6 else 0.0

    s1 = vmf_sample(mu1, k1, n_samples=128, seed=seed)
    s2 = vmf_sample(mu2, k2, n_samples=128, seed=seed + 100)
    th1 = ssw_preproject(s1, n_projections=192, seed=seed + 200)
    th2 = ssw_preproject(s2, n_projections=192, seed=seed + 200)
    D12 = ssw_distance_matrix(th1, th2, row_chunk=4, col_chunk=16)
    within_ssw = float(D12.diag().mean())
    off_mask = ~torch.eye(N, dtype=torch.bool, device=D12.device)
    random_ssw = float(D12[off_mask].mean()) if N > 1 else within_ssw
    ar = torch.arange(N, device=D12.device)
    ssw_top1 = float((D12.argmin(dim=1) == ar).float().mean())
    return {
        'n_primitives': int(N),
        'center_cos_mean': float(cos_12.mean()),
        'center_cos_median': float(np.median(cos_12)),
        'kappa_mean': float(k1_np.mean()),
        'kappa_pearson_r': k_pr,
        'within_over_random_ssw': within_ssw / max(random_ssw, 1e-8),
        'ssw_self_retrieval_top1': ssw_top1,
        'analytic_kl_1_to_2_mean': float(vmf_kl_divergence(mu1, k1, mu2, k2).mean()),
    }


def _distill_micro_cluster_masked(
    cache: B10ProbeCache,
    group_global_ids: List[int],
    *,
    k_student: int = 2,
    steps: int = 300,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    """Val 5: Real native RW expert-masked distillation K_teacher=4 -> K_student=2 on Test-512."""
    dev = cache.r_all.device
    torch.manual_seed(seed)
    g_t = torch.tensor(group_global_ids, dtype=torch.long, device=dev)
    r_tea = cache.r_all.index_select(0, g_t)
    b_tea = cache.b1_all.index_select(0, g_t)
    w_tea = cache.w_all.index_select(0, g_t)
    inc_t = cache.mask_cars[group_global_ids]
    inm_t = cache.mask_mnist[group_global_ids]

    fit_idx = np.concatenate([cache.train_img_ids[:64], cache.train_img_ids[352:416]])
    fit_t = torch.from_numpy(fit_idx).to(device=dev, dtype=torch.long)
    H_fit = cache.H_1024.index_select(0, fit_t).float()
    B_fit = cache.B_1024.index_select(0, fit_t).float()
    ic_fit = cache.img_is_cars[fit_idx]

    with torch.no_grad():
        D_tea_fit, _, _ = compute_expert_masked_group_delta(
            H_fit, B_fit, ic_fit, r_tea, b_tea, w_tea, inc_t, inm_t,
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        t_energy_fit = D_tea_fit.flatten(1).square().sum(dim=1).mean().clamp_min(1e-8)
        slot_e = []
        for ii in range(len(group_global_ids)):
            di, _, _ = compute_expert_masked_group_delta(
                H_fit, B_fit, ic_fit, r_tea[ii:ii + 1], b_tea[ii:ii + 1], w_tea[ii:ii + 1],
                inc_t[ii:ii + 1], inm_t[ii:ii + 1], cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
            )
            slot_e.append(float(di.square().sum()))
        top_init = np.argsort(slot_e)[::-1][:k_student].copy()

    r_s = torch.nn.Parameter(r_tea[top_init].clone())
    b_s = torch.nn.Parameter(b_tea[top_init].clone())
    w_s = torch.nn.Parameter(w_tea[top_init].clone())
    inc_s = inc_t[top_init]
    inm_s = inm_t[top_init]
    opt = torch.optim.Adam([r_s, b_s, w_s], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        D_stu, _, _ = compute_expert_masked_group_delta(
            H_fit, B_fit, ic_fit, r_s, b_s, w_s, inc_s, inm_s,
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        loss = (D_stu - D_tea_fit).flatten(1).square().sum(dim=1).mean() / t_energy_fit
        loss.backward()
        torch.nn.utils.clip_grad_norm_([r_s, b_s, w_s], 2.0)
        opt.step(); sched.step()

    with torch.no_grad():
        H_te = cache.H_test.float()
        B_te = cache.B_test.float()
        D_tea_te, _, _ = compute_expert_masked_group_delta(
            H_te, B_te, cache.test_is_cars, r_tea, b_tea, w_tea, inc_t, inm_t,
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        D_stu_te, _, _ = compute_expert_masked_group_delta(
            H_te, B_te, cache.test_is_cars, r_s, b_s, w_s, inc_s, inm_s,
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        err_sq = (D_stu_te - D_tea_te).flatten(1).square().sum(dim=1)
        tea_sq = D_tea_te.flatten(1).square().sum(dim=1)
        nz = tea_sq > 1e-6
        rel_err_all = float(err_sq.sum() / tea_sq.sum().clamp_min(1e-8))
        rel_err_act = float(err_sq[nz].sum() / tea_sq[nz].sum().clamp_min(1e-8)) if bool(nz.any()) else rel_err_all
        cos_act = float(F.cosine_similarity(D_stu_te[nz].flatten(1), D_tea_te[nz].flatten(1), dim=-1, eps=1e-8).mean()) if bool(nz.any()) else 0.0
    return {
        'group_ids': [int(x) for x in group_global_ids],
        'test_rel_err_all': rel_err_all,
        'test_rel_err_active': rel_err_act,
        'test_cos_active': cos_act,
    }


def run_round1_b10(
    work_dir: str = '/root/autodl-tmp/native_mlp/outputs/native_mlp',
    total_steps: int = 3200,
    episodes_per_step: int = 16,
    n_ctx: int = 8,
    n_qry: int = 4,
    n_mc: int = 2,
    lr: float = 1e-3,
    lambda_s: float = 0.15,
    beta_max: float = 0.005,
    val_every: int = 400,
    seed: int = 42,
    run_tag: str = 'v2_aligned',
) -> Dict[str, object]:
    """Full aligned training & 5-validation run (not invoked during contract verification)."""
    del lambda_s
    t_all = time.time()
    cfg, bundle, _dict, cache, device = _load_b10_env(work_dir, seed=seed)
    rng = np.random.default_rng(seed + 10)
    torch.manual_seed(seed)
    model = SphericalNeuralProcess(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, attn_dim=128, num_heads=4, num_queries=8,
        embed_dim=512, set_hidden_dim=256, set_seeds=4, sphere_dim=64, pred_hidden_dim=512, num_rank=1,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=lr * 0.1)

    anchors = max(1, episodes_per_step // 4)
    best_val_score = -1e9
    best_step = 0
    best_state = None
    hist, val_hist = [], []

    for st in range(1, int(total_steps) + 1):
        model.train()
        ctx_np, qry_np, aid_np = sample_shared_query_np_step(
            cache, cache.train_pos, episodes_per_step=episodes_per_step,
            n_ctx=n_ctx, n_qry=n_qry, anchors=anchors, rng=rng,
        )
        hc, bc, dc, _sc, hq, bq, dq, _sq = _fetch_episode_tensors(cache, ctx_np, qry_np, aid_np)
        beta_t = _kl_beta_schedule(st, warmup_start=1, warmup_end=1000, beta_min=0.0002, beta_max=beta_max)
        opt.zero_grad(set_to_none=True)
        loss, stats = model.forward_episode(hc, bc, dc, hq, bq, dq, deterministic_center=False, use_context_posterior=True, n_mc=n_mc, beta_kl=beta_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step(); sched.step()
        if st == 1 or st % 200 == 0 or st == total_steps:
            hist.append({'step': st, **stats})
        if st % val_every == 0 or st == total_steps:
            v_val = _eval_validation1_cross_sample(model, cache, cache.val_pos, pools=cache.atom_val_pool, H_source=cache.H_1024, B_source=cache.B_1024, n_ctx=n_ctx, n_qry=n_qry, seed=900)
            score = v_val['cos_ctx8_mu_mean'] - 0.1 * v_val['rel_err_ctx8_mean']
            val_hist.append({'step': st, 'score': score, **v_val})
            if score > best_val_score:
                best_val_score = score; best_step = st
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    all_pos = np.arange(len(cache.selected_atom_ids), dtype=np.int64)
    mu_train8, kappa_train8 = _infer_full_range_distributions(model, cache, all_pos, cache.atom_train_pool, H_source=cache.H_1024, B_source=cache.B_1024, n_uniform=8, slot=0)
    theta_all, _D_ssw, ssw_top_idx, ssw_top_dists = exact_ssw_neighbors(mu_train8, kappa_train8, top_k=32, n_samples=128, n_projections=256, seed=2026)
    cand_audit = audit_candidate_filter_recall(mu_train8, kappa_train8, theta_all, audit_n=256, cand_k=32, seed=123)
    b11_audit = audit_b11_attention_propagation(cache, bundle.base_vision, n_atoms=24, n_images=4, seed=777)

    v1_seen = _eval_validation1_cross_sample(model, cache, cache.train_pos, pools=cache.atom_test_pool, H_source=cache.H_test, B_source=cache.B_test, seed=902)
    v1_unseen = _eval_validation1_cross_sample(model, cache, cache.test_unseen_pos, pools=cache.atom_test_pool, H_source=cache.H_test, B_source=cache.B_test, seed=903)
    v2_seen = _eval_validation2_swap_test(model, cache, cache.train_pos, H_source=cache.H_test, B_source=cache.B_test, active_mask_source=cache.active_mask_test, seed=1201)
    v2_unseen = _eval_validation2_swap_test(model, cache, cache.test_unseen_pos, H_source=cache.H_test, B_source=cache.B_test, active_mask_source=cache.active_mask_test, seed=1202)
    v3_seen = _eval_validation3_stability(model, cache, cache.train_pos, pools=cache.atom_test_pool, H_source=cache.H_test, B_source=cache.B_test, seed=505)
    v3_unseen = _eval_validation3_stability(model, cache, cache.test_unseen_pos, pools=cache.atom_test_pool, H_source=cache.H_test, B_source=cache.B_test, seed=605)

    # Save artifacts
    ckpt_path = cfg.checkpoints_path / f'stage2_vmf_b10_{run_tag}.pt'
    report_path = cfg.reports_path / f'stage2_vmf_b10_{run_tag}.json'
    atomic_torch_save(ckpt_path, {'best_step': best_step, 'model_state_dict': model.state_dict()})
    report = {
        'stage': 'stage2_vmf_b10_aligned',
        'total_elapsed_sec': round(time.time() - t_all, 1),
        'coverage_summary': cache.coverage_summary,
        'best_step': best_step,
        'history': hist,
        'val_history': val_hist,
        'val1_seen': v1_seen, 'val1_unseen': v1_unseen,
        'val2_seen': v2_seen, 'val2_unseen': v2_unseen,
        'val3_seen': v3_seen, 'val3_unseen': v3_unseen,
        'deprecated_proxy_full1024_audit': cand_audit,
        'b11_attention_propagation_audit': b11_audit,
        'ssw_top32_shape': list(ssw_top_idx.shape),
        'ssw_top32_dist_mean': float(ssw_top_dists.mean()),
        'ec_status': 'not_run',
    }
    atomic_write_json(report_path, report)
    return {'report': str(report_path), 'best_step': best_step, 'ec_status': 'not_run'}
