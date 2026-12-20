"""End-to-End Spherical Neural Process training, profiling, and 5-validation suite (V1).

Round-1 scope: frozen public Stage-1 dictionary Cars B10 + MNIST B10 (layer_idx=9).
Strict 3-way splits on BOTH images (train 704 / val 320 / official test 512) AND
primitives (train 768 / val 128 / test_unseen 128).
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
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision, quick_gelu_exact
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .models import SphericalNeuralProcess, np_functional_loss
from .probe_cache import (
    B10ProbeCache,
    audit_b11_attention_propagation,
    build_b10_probe_cache,
    compute_functional_deltas_single_batch,
    compute_group_functional_delta,
    sample_shared_query_np_step,
)
from .vmf import (
    audit_candidate_filter_recall,
    log_vmf_normalizer,
    log_vmf_uniform_normalizer,
    ssw_distance_matrix,
    ssw_preproject,
    two_stage_ssw_neighbors,
    vmf_kl_divergence,
    vmf_log_prob,
    vmf_mean_resultant_length,
    vmf_mean_resultant_length_diff,
    vmf_rsample,
    vmf_sample,
)


def run_selftest() -> Dict[str, object]:
    """Verify vMF normalizer, A_d, analytic KL, rsample pathwise grads, symmetric SSW & V1 SNP."""
    torch.manual_seed(123)
    d = 64

    # 1. Exact log C_64(kappa) limit + FP64 gradcheck
    log_c0_ref = log_vmf_uniform_normalizer(d)
    k_zero = torch.tensor([0.0, 1e-10, 1e-8], dtype=torch.float64)
    lc_zero = log_vmf_normalizer(k_zero, d)
    max_zero_err = float((lc_zero - log_c0_ref).abs().max().item())
    assert max_zero_err < 1e-6, f'vMF uniform limit mismatch: {max_zero_err}'

    k_test = torch.tensor([0.1, 1.0, 10.0, 50.0, 200.0, 500.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: log_vmf_normalizer(x, d).sum(), (k_test,), eps=1e-5, atol=1e-5, rtol=1e-4)

    # 2. Differentiable A_64(kappa) FP64 gradcheck
    k_a = torch.tensor([1e-5, 0.2, 5.0, 40.0, 150.0, 600.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: vmf_mean_resultant_length_diff(x, d).sum(), (k_a,), eps=1e-5, atol=1e-5, rtol=1e-4)

    # 3. Exact analytic KL(p || q): self~0, pos when distinct, FP64 gradcheck wrt all 4 args
    mu_p = F.normalize(torch.randn(4, d, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    mu_q = F.normalize(torch.randn(4, d, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    kp = torch.tensor([2.0, 20.0, 80.0, 250.0], dtype=torch.float64, requires_grad=True)
    kq = torch.tensor([5.0, 15.0, 60.0, 180.0], dtype=torch.float64, requires_grad=True)
    kl_self = vmf_kl_divergence(mu_p.detach(), kp.detach(), mu_p.detach(), kp.detach())
    kl_self_max = float(kl_self.abs().max().item())
    assert kl_self_max < 1e-6, f'KL(p||p) not zero: {kl_self_max}'
    kl_pq = vmf_kl_divergence(mu_p, kp, mu_q, kq)
    assert bool((kl_pq > 0.0).all()), f'KL(p||q) should be > 0: {kl_pq.tolist()}'
    assert torch.autograd.gradcheck(
        lambda mp, k_p, mq, k_q: vmf_kl_divergence(mp, k_p, mq, k_q).sum(),
        (mu_p, kp, mu_q, kq), eps=1e-5, atol=1e-4, rtol=1e-3,
    )

    # 4. Differentiable vmf_rsample: unit norm, mean resultant length, pathwise d/dkappa & d/dmu
    k_val = 40.0
    k_rs = torch.tensor([k_val], dtype=torch.float64, requires_grad=True)
    mu_rs = F.normalize(torch.randn(1, d, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    g_rs = torch.Generator(device='cpu')
    g_rs.manual_seed(77)
    z_rs = vmf_rsample(mu_rs, k_rs, n_samples=8192, generator=g_rs)  # [1, 8192, 64]
    assert z_rs.shape == (1, 8192, d)
    assert float((z_rs.detach().norm(dim=-1) - 1.0).abs().max().item()) < 1e-10
    emp_r = float(z_rs.detach().mean(dim=1).norm(dim=-1).item())
    exact_r = float(vmf_mean_resultant_length(torch.tensor([k_val], dtype=torch.float64), d).item())
    r_err = abs(emp_r - exact_r)
    assert r_err < 0.02, f'rsample mean resultant len error: emp={emp_r:.5f} exact={exact_r:.5f}'

    # Pathwise d/dkappa E[mu^T z] == A_64'(kappa)
    w_mean = (z_rs * mu_rs.detach().unsqueeze(1)).sum(dim=-1).mean()
    c_vec = F.normalize(torch.randn(1, d, dtype=torch.float64), dim=-1)
    c_proj = (z_rs * c_vec.unsqueeze(1)).sum(dim=-1).mean()
    grad_k = torch.autograd.grad(w_mean, k_rs, retain_graph=True)[0].item()
    grad_mu = torch.autograd.grad(c_proj, mu_rs)[0].squeeze(0)
    k_probe = torch.tensor([k_val], dtype=torch.float64, requires_grad=True)
    exact_da = torch.autograd.grad(vmf_mean_resultant_length_diff(k_probe, d).sum(), k_probe)[0].item()
    # Analytic grad_mu of E[c^T z] = A_d(k) * P_{mu^perp}(c)
    mu0 = mu_rs.detach().squeeze(0)
    c0 = c_vec.squeeze(0)
    exact_gmu = exact_r * (c0 - torch.dot(c0, mu0) * mu0)
    dk_err = abs(grad_k - exact_da)
    dmu_err = float((grad_mu - exact_gmu).norm().item())
    assert dk_err < 0.015, f'rsample d/dkappa mismatch: got={grad_k:.6f} exact={exact_da:.6f}'
    assert dmu_err < 0.015, f'rsample d/dmu mismatch: err={dmu_err:.6f}'

    # 5. Symmetric circular SSW (midpoint median fix)
    e0 = torch.zeros(d); e0[0] = 1.0
    e90 = torch.zeros(d); e90[1] = 1.0
    e180 = torch.zeros(d); e180[0] = -1.0
    mus = torch.stack([e0, e90, e180], dim=0)
    ks = torch.tensor([40.0, 40.0, 40.0])
    sc = vmf_sample(mus, ks, n_samples=256, seed=11)
    th = ssw_preproject(sc, n_projections=256, seed=12)
    D_ssw = ssw_distance_matrix(th, th, row_chunk=3, col_chunk=3)
    diag_max = float(D_ssw.diag().abs().max().item())
    sym_err = float((D_ssw - D_ssw.T).abs().max().item())
    assert diag_max < 1e-5 and sym_err < 1e-6, f'SSW asym: diag={diag_max} sym={sym_err}'
    assert float(D_ssw[0, 1]) > 0.1 and float(D_ssw[0, 2]) > float(D_ssw[0, 1]), f'Non-monotone SSW: {D_ssw}'

    # 6. End-to-end SphericalNeuralProcess forward/backward + B=1 eval BN + strict z-swap sensitivity
    lw = torch.ones(32); lb = torch.zeros(32)
    snp = SphericalNeuralProcess(
        lw, lb, d_model=32, attn_dim=16, num_heads=4, num_queries=4,
        embed_dim=64, set_hidden_dim=32, set_seeds=2, sphere_dim=d, num_modes=4,
    )
    h_ctx = torch.randn(2, 8, 17, 32); u0_ctx = torch.randn(2, 8, 17, 32)
    v_ctx = F.normalize(torch.randn(2, 8, 17 * 32), dim=-1).reshape(2, 8, 17, 32)
    s_ctx = torch.rand(2, 8) + 0.2
    h_qry = torch.randn(2, 4, 17, 32); u0_qry = torch.randn(2, 4, 17, 32)
    v_qry = F.normalize(torch.randn(2, 4, 17 * 32), dim=-1).reshape(2, 4, 17, 32)
    s_qry = torch.rand(2, 4) + 0.2
    loss, stats = snp.forward_episode(h_ctx, u0_ctx, v_ctx, s_ctx, h_qry, u0_qry, v_qry, s_qry, n_mc=2, lambda_s=0.15, beta_kl=0.005)
    assert bool(torch.isfinite(loss))
    loss.backward()
    has_enc_grad = any(p.grad is not None and float(p.grad.abs().max()) > 0 for p in snp.encoder.parameters())
    has_set_grad = any(p.grad is not None and float(p.grad.abs().max()) > 0 for p in snp.set_encoder.parameters())
    has_prd_grad = any(p.grad is not None and float(p.grad.abs().max()) > 0 for p in snp.predictor.parameters())
    assert has_enc_grad and has_set_grad and has_prd_grad

    # Verify B=1 single-primitive eval inference works cleanly with BatchNorm1d running stats
    snp.eval()
    with torch.no_grad():
        mu_b1, k_b1, _ = snp.infer_distribution(h_ctx[:1], u0_ctx[:1], v_ctx[:1], s_ctx[:1])
        assert mu_b1.shape == (1, d) and k_b1.shape == (1,) and bool(torch.isfinite(mu_b1).all())
        assert float((mu_b1.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5

    # Strict z-swap sensitivity on identical (H_q, U0_q)
    with torch.no_grad():
        z1 = F.normalize(torch.randn(1, d), dim=-1)
        z2 = F.normalize(torch.randn(1, d), dim=-1)
        v1, ls1 = snp.predictor(h_qry[:1, 0], u0_qry[:1, 0], z1)
        v2, ls2 = snp.predictor(h_qry[:1, 0], u0_qry[:1, 0], z2)
        swap_v_diff = float((v1 - v2).abs().max().item())
        swap_s_diff = float((ls1 - ls2).abs().max().item())
        assert swap_v_diff > 1e-3 and swap_s_diff > 1e-4

    return {
        'vmf_uniform_limit_max_err': max_zero_err,
        'vmf_log_normalizer_fp64_gradcheck': True,
        'vmf_mean_resultant_len_fp64_gradcheck': True,
        'vmf_kl_self_max': kl_self_max,
        'vmf_kl_fp64_gradcheck': True,
        'vmf_rsample_mean_len_err': round(r_err, 6),
        'vmf_rsample_dk_err': round(dk_err, 6),
        'vmf_rsample_dmu_err': round(dmu_err, 6),
        'ssw_diag_max': diag_max,
        'ssw_sym_err': sym_err,
        'ssw_d0_90_180': [round(float(D_ssw[0, 1]), 4), round(float(D_ssw[0, 2]), 4)],
        'snp_end_to_end_grads_ok': True,
        'snp_swap_sensitivity': {'v_diff': round(swap_v_diff, 5), 'log_s_diff': round(swap_s_diff, 5)},
        'snp_test_stats': {k: round(v, 5) for k, v in stats.items()},
    }


def _load_b10_env(work_dir: str, seed: int = 42):
    configure_precision(disable_tf32=False, seed=seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = native_mlp_default_config(work_dir=work_dir)
    bundle = load_frozen_base_bundle(cfg, ['cars', 'mnist'], device=device)
    bundle.base_vision.requires_grad_(False).eval()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(cfg.resolve_stage1_dictionary_ckpt(), map_location=device)
    dictionary.requires_grad_(False).eval()
    cache = build_b10_probe_cache(cfg, bundle, dictionary, device, seed=seed)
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
    hc, u0c, vc, sc, _ = compute_functional_deltas_single_batch(
        cache, ctx_flat, aid_ctx, H_source=H_source, B_source=B_source
    )
    hq, u0q, vq, sq, _ = compute_functional_deltas_single_batch(
        cache, qry_flat, aid_qry, H_source=H_source, B_source=B_source
    )
    T, D = int(hc.shape[1]), int(hc.shape[2])
    return (
        hc.reshape(B, n_ctx, T, D), u0c.reshape(B, n_ctx, T, D), vc.reshape(B, n_ctx, T, D), sc.reshape(B, n_ctx),
        hq.reshape(B, n_qry, T, D), u0q.reshape(B, n_qry, T, D), vq.reshape(B, n_qry, T, D), sq.reshape(B, n_qry),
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
    """200-step V1 Spherical Neural Process profiling gate (VRAM, speed, visibility audit, loss)."""
    cfg, _bundle, _dict, cache, device = _load_b10_env(work_dir, seed=seed)
    rng = np.random.default_rng(seed + 1)

    model = SphericalNeuralProcess(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, attn_dim=128, num_heads=4, num_queries=8,
        embed_dim=512, set_hidden_dim=256, set_seeds=4, sphere_dim=64, num_modes=6,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    step_ms, losses, cosines, ldirs, lamps, kls, pw_mus = [], [], [], [], [], [], []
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
        hc, u0c, vc, sc, hq, u0q, vq, sq = _fetch_episode_tensors(cache, ctx_np, qry_np, aid_np)
        beta_t = _kl_beta_schedule(st, warmup_start=1, warmup_end=1000, beta_min=0.0002, beta_max=0.005)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            loss, stats = model.forward_episode(
                hc, u0c, vc, sc, hq, u0q, vq, sq,
                n_mc=n_mc, lambda_s=lambda_s, beta_kl=beta_t,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t_s) * 1000.0
        losses.append(stats['loss_total'])
        cosines.append(stats['cos_mean'])
        ldirs.append(stats['loss_dir'])
        lamps.append(stats['loss_amp'])
        kls.append(stats['loss_kl'])
        pw_mus.append(stats['pw_mu_offdiag'])
        if st > 5:
            step_ms.append(dt_ms)

    mean_ms = float(np.mean(step_ms)) if step_ms else 0.0
    p50_ms = float(np.median(step_ms)) if step_ms else 0.0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == 'cuda' else 0.0
    eps_per_sec = (float(episodes_per_step) * 1000.0 / max(mean_ms, 1e-6)) if mean_ms > 0 else 0.0

    rep = {
        'stage': 'stage2_vmf_b10_v1_snp_profile_200steps',
        'steps': int(steps),
        'episodes_per_step': int(episodes_per_step),
        'n_ctx': int(n_ctx),
        'n_qry': int(n_qry),
        'n_mc': int(n_mc),
        'bf16_autocast': bool(use_bf16),
        'cache_build_sec': cache.build_sec,
        'coverage_summary': cache.coverage_summary,
        'step_ms_mean': round(mean_ms, 2),
        'step_ms_median': round(p50_ms, 2),
        'episodes_per_sec': round(eps_per_sec, 1),
        'peak_vram_mb': round(peak_mb, 1),
        'loss_first20_mean': round(float(np.mean(losses[:20])), 4),
        'loss_last20_mean': round(float(np.mean(losses[-20:])), 4),
        'loss_dir_first20': round(float(np.mean(ldirs[:20])), 4),
        'loss_dir_last20': round(float(np.mean(ldirs[-20:])), 4),
        'loss_amp_first20': round(float(np.mean(lamps[:20])), 4),
        'loss_amp_last20': round(float(np.mean(lamps[-20:])), 4),
        'cos_first20': round(float(np.mean(cosines[:20])), 4),
        'cos_last20': round(float(np.mean(cosines[-20:])), 4),
        'kl_last20': round(float(np.mean(kls[-20:])), 4),
        'pw_mu_last20': round(float(np.mean(pw_mus[-20:])), 4),
        'est_3200steps_sec': round(3200.0 * mean_ms / 1000.0, 1),
        'ec_status': 'not_run',
    }
    out_path = cfg.reports_path / 'stage2_vmf_b10_profile.json'
    atomic_write_json(out_path, rep)
    return {'report': str(out_path), **rep}


@torch.no_grad()
def _infer_uniform_distributions(
    model: SphericalNeuralProcess,
    cache: B10ProbeCache,
    atom_positions: np.ndarray,
    pools: List[np.ndarray],
    *,
    H_source: torch.Tensor,
    B_source: torch.Tensor,
    n_uniform: int = 8,
    offset: int = 0,
    use_bf16: bool = True,
    batch_atoms: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Uniform-context-budget vMF inference P_k = vMF(mu_k, kappa_k) for every primitive in atom_positions."""
    model.eval()
    N_tot = len(atom_positions)
    mu_list, k_list = [], []
    for s0 in range(0, N_tot, batch_atoms):
        sub_pos = atom_positions[s0:s0 + batch_atoms]
        b = len(sub_pos)
        img_rows = np.empty((b, n_uniform), dtype=np.int64)
        aids = np.empty((b,), dtype=np.int64)
        for i, pos in enumerate(sub_pos):
            pool = pools[int(pos)]
            assert len(pool) >= offset + n_uniform, f'Pool too small for pos={pos}: {len(pool)} < {offset + n_uniform}'
            img_rows[i] = pool[offset:offset + n_uniform]
            aids[i] = int(cache.selected_atom_ids[int(pos)])
        img_t = torch.from_numpy(img_rows.reshape(-1)).long()
        aid_t = torch.from_numpy(np.repeat(aids, n_uniform)).long()
        hc, u0c, vc, sc, _ = compute_functional_deltas_single_batch(
            cache, img_t, aid_t, H_source=H_source, B_source=B_source
        )
        T, D = int(hc.shape[1]), int(hc.shape[2])
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            mu, kappa, _ = model.infer_distribution(
                hc.reshape(b, n_uniform, T, D),
                u0c.reshape(b, n_uniform, T, D),
                vc.reshape(b, n_uniform, T, D),
                sc.reshape(b, n_uniform),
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
    use_bf16: bool = True,
    seed: int = 900,
) -> Dict[str, object]:
    """Validation 1: From disjoint n_ctx images -> predict unseen n_qry (V_hat, log_s_hat)."""
    model.eval()
    dev = cache.r_all.device
    rng = np.random.default_rng(seed)

    cos_mu, cos_mc, cos_1, cos_rand = [], [], [], []
    tok_cos_mu, tok_cos_rand = [], []
    ls_err_mu, ls_err_1, ls_err_rand = [], [], []
    ls_true_all, ls_pred_mu_all = [], []

    for s0 in range(0, len(atom_positions), 8):
        sub_pos = atom_positions[s0:s0 + 8]
        b = len(sub_pos)
        ctx_np = np.empty((b, n_ctx), dtype=np.int64)
        qry_np = np.empty((b, n_qry), dtype=np.int64)
        aids = np.empty((b,), dtype=np.int64)
        for i, pos in enumerate(sub_pos):
            pool = pools[int(pos)]
            perm = rng.permutation(pool)
            ctx_np[i] = perm[:n_ctx]
            qry_np[i] = perm[n_ctx:n_ctx + n_qry]
            aids[i] = int(cache.selected_atom_ids[int(pos)])

        hc, u0c, vc, sc, hq, u0q, vq, sq = _fetch_episode_tensors(
            cache, ctx_np, qry_np, aids, H_source=H_source, B_source=B_source
        )
        T, D = int(hq.shape[2]), int(hq.shape[3])
        hq_f = hq.reshape(b * n_qry, T, D)
        u0q_f = u0q.reshape(b * n_qry, T, D)
        vq_f = vq.reshape(b * n_qry, T, D)
        sq_f = sq.reshape(b * n_qry)
        log_sq = torch.log(sq_f.clamp_min(1e-6))

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            mu_c, k_c, e_c = model.infer_distribution(hc, u0c, vc, sc)
            # N=1 single-image baseline
            mu_1, _ = model.set_encoder(e_c[:, :1, :])
            # Random unit sphere control
            z_rand = F.normalize(torch.randn_like(mu_c), p=2, dim=-1, eps=1e-8)

            vh_mu, lsh_mu = model.predictor(hq_f, u0q_f, mu_c.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))
            vh_1, lsh_1 = model.predictor(hq_f, u0q_f, mu_1.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))
            vh_r, lsh_r = model.predictor(hq_f, u0q_f, z_rand.unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))

            # 2-sample posterior predictive mean cos
            z_mc = vmf_sample(mu_c, k_c, n_samples=2, seed=seed + s0)
            cm_acc = []
            for m in range(2):
                vh_m, _ = model.predictor(hq_f, u0q_f, z_mc[:, m, :].unsqueeze(1).expand(b, n_qry, -1).reshape(b * n_qry, -1))
                _, _, _, cm = np_functional_loss(vh_m, vq_f, lsh_mu, sq_f)
                cm_acc.append(cm)
            cos_mc.append(torch.stack(cm_acc, dim=0).mean(dim=0).cpu())

        _, _, _, c_mu = np_functional_loss(vh_mu, vq_f, lsh_mu, sq_f)
        _, _, _, c_1 = np_functional_loss(vh_1, vq_f, lsh_1, sq_f)
        _, _, _, c_r = np_functional_loss(vh_r, vq_f, lsh_r, sq_f)

        cos_mu.append(c_mu.cpu()); cos_1.append(c_1.cpu()); cos_rand.append(c_r.cpu())
        tok_cos_mu.append(F.cosine_similarity(vh_mu.float().norm(dim=-1), vq_f.float().norm(dim=-1), dim=-1, eps=1e-8).cpu())
        tok_cos_rand.append(F.cosine_similarity(vh_r.float().norm(dim=-1), vq_f.float().norm(dim=-1), dim=-1, eps=1e-8).cpu())
        ls_err_mu.append((lsh_mu - log_sq).abs().cpu())
        ls_err_1.append((lsh_1 - log_sq).abs().cpu())
        ls_err_rand.append((lsh_r - log_sq).abs().cpu())
        ls_true_all.append(log_sq.cpu()); ls_pred_mu_all.append(lsh_mu.cpu())

    c_mu_t = torch.cat(cos_mu); c_mc_t = torch.cat(cos_mc)
    c_1_t = torch.cat(cos_1); c_r_t = torch.cat(cos_rand)
    tc_mu_t = torch.cat(tok_cos_mu); tc_r_t = torch.cat(tok_cos_rand)
    e_mu_t = torch.cat(ls_err_mu); e_1_t = torch.cat(ls_err_1); e_r_t = torch.cat(ls_err_rand)
    yt = torch.cat(ls_true_all).numpy(); yp = torch.cat(ls_pred_mu_all).numpy()
    pr = float(pearsonr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-6 else 0.0
    sr = float(spearmanr(yt, yp)[0]) if len(yt) >= 3 and np.std(yp) > 1e-6 else 0.0

    return {
        'n_primitives': int(len(atom_positions)),
        'n_query_pairs': int(c_mu_t.numel()),
        'cos_ctx8_mu_mean': float(c_mu_t.mean()),
        'cos_ctx8_mu_median': float(c_mu_t.median()),
        'cos_ctx8_mc2_mean': float(c_mc_t.mean()),
        'cos_ctx1_mu_mean': float(c_1_t.mean()),
        'cos_random_z_mean': float(c_r_t.mean()),
        'cos_gain_over_random_z': float((c_mu_t - c_r_t).mean()),
        'tok_norm_profile_cos_mean': float(tc_mu_t.mean()),
        'tok_norm_profile_cos_random_z': float(tc_r_t.mean()),
        'log_s_mae_ctx8': float(e_mu_t.mean()),
        'log_s_mae_ctx1': float(e_1_t.mean()),
        'log_s_mae_random_z': float(e_r_t.mean()),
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
    use_bf16: bool = True,
    seed: int = 1234,
) -> Dict[str, object]:
    """Validation 2: Same-image functional swap test between two active primitives k1 != k2.

    z_{k1} and z_{k2} are inferred from n_ctx active images STRICTLY EXCLUDING query image x_q!
    """
    model.eval()
    rng = np.random.default_rng(seed)
    pos_arr = np.array(atom_positions, dtype=np.int64)
    aids_arr = cache.selected_atom_ids[pos_arr]
    am_sub = active_mask_source[:, aids_arr].numpy()  # [N_img, N_atoms]

    # Pick shared query images where >= 2 primitives in atom_positions are genuinely active
    img_candidates = np.nonzero(am_sub.sum(axis=1) >= 2)[0]
    rng.shuffle(img_candidates)

    pairs: List[Tuple[int, int, int, np.ndarray, np.ndarray]] = []  # (img_q, aid1, aid2, ctx1, ctx2)
    for img_q in img_candidates:
        act_local = np.nonzero(am_sub[img_q])[0]
        if len(act_local) < 2:
            continue
        rng.shuffle(act_local)
        for j in range(0, len(act_local) - 1, 2):
            l1, l2 = int(act_local[j]), int(act_local[j + 1])
            aid1, aid2 = int(aids_arr[l1]), int(aids_arr[l2])
            pool1 = np.nonzero(am_sub[:, l1])[0]
            pool2 = np.nonzero(am_sub[:, l2])[0]
            pool1 = pool1[pool1 != img_q]
            pool2 = pool2[pool2 != img_q]
            if len(pool1) < n_ctx or len(pool2) < n_ctx:
                continue
            c1 = rng.choice(pool1, size=n_ctx, replace=False)
            c2 = rng.choice(pool2, size=n_ctx, replace=False)
            pairs.append((int(img_q), aid1, aid2, c1, c2))
            if len(pairs) >= max_pairs:
                break
        if len(pairs) >= max_pairs:
            break

    c11_all, c21_all, c22_all, c12_all = [], [], [], []
    true_pair_cos = []
    dlog_true, dlog_pred = [], []
    hits_2way = []

    for s0 in range(0, len(pairs), 8):
        chunk = pairs[s0:s0 + 8]
        b = len(chunk)
        img_q_t = torch.tensor([p[0] for p in chunk], dtype=torch.long)
        aid1_t = torch.tensor([p[1] for p in chunk], dtype=torch.long)
        aid2_t = torch.tensor([p[2] for p in chunk], dtype=torch.long)
        ctx1_np = np.stack([p[3] for p in chunk], axis=0)
        ctx2_np = np.stack([p[4] for p in chunk], axis=0)

        h1c, u01c, v1c, s1c, _ = compute_functional_deltas_single_batch(
            cache, torch.from_numpy(ctx1_np.reshape(-1)).long(),
            torch.from_numpy(np.repeat([p[1] for p in chunk], n_ctx)).long(),
            H_source=H_source, B_source=B_source,
        )
        h2c, u02c, v2c, s2c, _ = compute_functional_deltas_single_batch(
            cache, torch.from_numpy(ctx2_np.reshape(-1)).long(),
            torch.from_numpy(np.repeat([p[2] for p in chunk], n_ctx)).long(),
            H_source=H_source, B_source=B_source,
        )
        hq, u0q, vq1, sq1, _ = compute_functional_deltas_single_batch(
            cache, img_q_t, aid1_t, H_source=H_source, B_source=B_source
        )
        _, _, vq2, sq2, _ = compute_functional_deltas_single_batch(
            cache, img_q_t, aid2_t, H_source=H_source, B_source=B_source
        )
        T, D = int(hq.shape[1]), int(hq.shape[2])

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            mu1, _, _ = model.infer_distribution(
                h1c.reshape(b, n_ctx, T, D), u01c.reshape(b, n_ctx, T, D),
                v1c.reshape(b, n_ctx, T, D), s1c.reshape(b, n_ctx),
            )
            mu2, _, _ = model.infer_distribution(
                h2c.reshape(b, n_ctx, T, D), u02c.reshape(b, n_ctx, T, D),
                v2c.reshape(b, n_ctx, T, D), s2c.reshape(b, n_ctx),
            )
            vh1, lsh1 = model.predictor(hq, u0q, mu1)
            vh2, lsh2 = model.predictor(hq, u0q, mu2)

        f_vh1, f_vh2 = vh1.float().flatten(1), vh2.float().flatten(1)
        f_vq1, f_vq2 = vq1.float().flatten(1), vq2.float().flatten(1)
        c11 = F.cosine_similarity(f_vh1, f_vq1, dim=-1, eps=1e-8)
        c21 = F.cosine_similarity(f_vh2, f_vq1, dim=-1, eps=1e-8)
        c22 = F.cosine_similarity(f_vh2, f_vq2, dim=-1, eps=1e-8)
        c12 = F.cosine_similarity(f_vh1, f_vq2, dim=-1, eps=1e-8)
        gt_cos = F.cosine_similarity(f_vq1, f_vq2, dim=-1, eps=1e-8)

        c11_all.append(c11.cpu()); c21_all.append(c21.cpu())
        c22_all.append(c22.cpu()); c12_all.append(c12.cpu())
        true_pair_cos.append(gt_cos.cpu())
        hits_2way.append(((c11 + c22) > (c21 + c12)).float().cpu())
        dlog_true.append((torch.log(sq2.clamp_min(1e-6)) - torch.log(sq1.clamp_min(1e-6))).cpu())
        dlog_pred.append((lsh2.float() - lsh1.float()).cpu())

    c11_t = torch.cat(c11_all); c21_t = torch.cat(c21_all)
    c22_t = torch.cat(c22_all); c12_t = torch.cat(c12_all)
    gt_t = torch.cat(true_pair_cos)
    hits_t = torch.cat(hits_2way)
    distinct_m = gt_t.abs() < 0.3
    dt_np = torch.cat(dlog_true).numpy()
    dp_np = torch.cat(dlog_pred).numpy()
    amp_swap_r = float(pearsonr(dt_np, dp_np)[0]) if len(dt_np) >= 3 and np.std(dp_np) > 1e-6 else 0.0

    return {
        'n_pairs': int(len(pairs)),
        'n_distinct_pairs_abs_cos_lt03': int(distinct_m.sum().item()),
        'matched_cos_z1_to_k1': float(c11_t.mean()),
        'swapped_cos_z2_to_k1': float(c21_t.mean()),
        'matched_cos_z2_to_k2': float(c22_t.mean()),
        'swapped_cos_z1_to_k2': float(c12_t.mean()),
        'swap_margin_dir': float(((c11_t - c21_t) + (c22_t - c12_t)).mean() * 0.5),
        'swap_2way_acc_all': float(hits_t.mean()),
        'swap_2way_acc_distinct': float(hits_t[distinct_m].mean()) if bool(distinct_m.any()) else float('nan'),
        'mean_true_pair_cos': float(gt_t.mean()),
        'amp_swap_shift_pearson_r': amp_swap_r,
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
    use_bf16: bool = True,
    seed: int = 505,
) -> Dict[str, object]:
    """Validation 3: Cross-context stability across two disjoint 8-image active contexts (8+8=16)."""
    mu1, k1 = _infer_uniform_distributions(
        model, cache, atom_positions, pools,
        H_source=H_source, B_source=B_source, n_uniform=8, offset=0, use_bf16=use_bf16,
    )
    mu2, k2 = _infer_uniform_distributions(
        model, cache, atom_positions, pools,
        H_source=H_source, B_source=B_source, n_uniform=8, offset=8, use_bf16=use_bf16,
    )
    N = len(atom_positions)
    cos_12 = (mu1 * mu2).sum(dim=-1).cpu().numpy()
    k1_np, k2_np = k1.cpu().numpy(), k2.cpu().numpy()
    k_pr = float(pearsonr(k1_np, k2_np)[0]) if N >= 3 and np.std(k1_np) > 1e-6 and np.std(k2_np) > 1e-6 else 0.0
    k_sr = float(spearmanr(k1_np, k2_np)[0]) if N >= 3 and np.std(k1_np) > 1e-6 and np.std(k2_np) > 1e-6 else 0.0

    # Symmetric SSW matrix between C^(1) and C^(2)
    s1 = vmf_sample(mu1, k1, n_samples=128, seed=seed)
    s2 = vmf_sample(mu2, k2, n_samples=128, seed=seed + 100)
    th1 = ssw_preproject(s1, n_projections=192, seed=seed + 200)
    th2 = ssw_preproject(s2, n_projections=192, seed=seed + 200)
    D12 = ssw_distance_matrix(th1, th2, row_chunk=8, col_chunk=64)
    within_ssw = float(D12.diag().mean())
    off_mask = ~torch.eye(N, dtype=torch.bool, device=D12.device)
    random_ssw = float(D12[off_mask].mean()) if N > 1 else within_ssw
    arange_n = torch.arange(N, device=D12.device)
    ssw_top1 = float((D12.argmin(dim=1) == arange_n).float().mean())
    tk5 = min(5, N)
    ssw_top5 = float((torch.topk(D12, k=tk5, dim=1, largest=False).indices == arange_n.unsqueeze(1)).any(dim=1).float().mean())

    C12 = mu1 @ mu2.T
    cos_top1 = float((C12.argmax(dim=1) == arange_n).float().mean())
    cos_top5 = float((torch.topk(C12, k=tk5, dim=1, largest=True).indices == arange_n.unsqueeze(1)).any(dim=1).float().mean())
    kl_12 = float(vmf_kl_divergence(mu1, k1, mu2, k2).mean())

    return {
        'n_primitives': int(N),
        'center_cos_mean': float(cos_12.mean()),
        'center_cos_median': float(np.median(cos_12)),
        'center_cos_values': [round(float(x), 4) for x in cos_12],
        'kappa_mean': float(k1_np.mean()),
        'kappa_median': float(np.median(k1_np)),
        'kappa_min': float(k1_np.min()),
        'kappa_max': float(k1_np.max()),
        'kappa_pearson_r': k_pr,
        'kappa_spearman_rho': k_sr,
        'analytic_kl_1_to_2_mean': kl_12,
        'within_ssw_mean': within_ssw,
        'random_ssw_mean': random_ssw,
        'within_over_random_ssw': within_ssw / max(random_ssw, 1e-8),
        'ssw_self_retrieval_top1': ssw_top1,
        'ssw_self_retrieval_top5': ssw_top5,
        'mu_cos_self_retrieval_top1': cos_top1,
        'mu_cos_self_retrieval_top5': cos_top5,
    }


def _distill_micro_cluster_real_rw(
    cache: B10ProbeCache,
    group_global_ids: List[int],
    *,
    k_student: int = 2,
    steps: int = 200,
    lr: float = 1.5e-2,
    seed: int = 42,
) -> Dict[str, object]:
    """Validation 5: Real native RW student distillation K_teacher=4 -> K_student=2 on B10 (H, B)."""
    dev = cache.r_all.device
    torch.manual_seed(seed)
    g_t = torch.tensor(group_global_ids, dtype=torch.long, device=dev)
    r_tea = cache.r_all.index_select(0, g_t)
    b_tea = cache.b1_all.index_select(0, g_t)
    w_tea = cache.w_all.index_select(0, g_t)

    am_g = cache.active_mask_1024[:, group_global_ids]
    any_act = am_g.any(dim=1)
    mean_pair_jacc = []
    for i in range(len(group_global_ids)):
        for j in range(i + 1, len(group_global_ids)):
            inter = int((am_g[:, i] & am_g[:, j]).sum())
            union = int((am_g[:, i] | am_g[:, j]).sum())
            mean_pair_jacc.append(inter / max(union, 1))
    group_jacc = float(np.mean(mean_pair_jacc))

    tr_idx = cache.train_img_ids
    tr_act_mask = any_act[tr_idx].numpy()
    tr_active_imgs = tr_idx[tr_act_mask]
    tr_silent_imgs = tr_idx[~tr_act_mask]
    rng = np.random.default_rng(seed)
    pick_act = rng.choice(tr_active_imgs, size=min(96, len(tr_active_imgs)), replace=False) if len(tr_active_imgs) > 0 else tr_idx[:64]
    pick_sil = rng.choice(tr_silent_imgs, size=min(32, len(tr_silent_imgs)), replace=False) if len(tr_silent_imgs) > 0 else np.array([], dtype=np.int64)
    fit_imgs = np.concatenate([pick_act, pick_sil]) if len(pick_sil) > 0 else pick_act
    fit_t = torch.from_numpy(fit_imgs).to(device=cache.H_1024.device, dtype=torch.long)
    H_fit = cache.H_1024.index_select(0, fit_t).to(device=dev, dtype=torch.float32)
    B_fit = cache.B_1024.index_select(0, fit_t).to(device=dev, dtype=torch.float32)

    with torch.no_grad():
        D_tea_fit, _, _ = compute_group_functional_delta(
            H_fit, B_fit, r_tea, b_tea, w_tea, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps
        )
        t_energy_fit = D_tea_fit.flatten(1).square().sum(dim=1).mean().clamp_min(1e-8)

        slot_e = []
        for ii in range(len(group_global_ids)):
            di, _, _ = compute_group_functional_delta(
                H_fit[:32], B_fit[:32], r_tea[ii:ii + 1], b_tea[ii:ii + 1], w_tea[ii:ii + 1],
                cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
            )
            slot_e.append(float(di.square().sum()))
        top_init = np.argsort(slot_e)[::-1][:k_student].copy()

    scale_init = math.sqrt(float(len(group_global_ids)) / float(k_student))
    r_s = torch.nn.Parameter(r_tea[top_init].clone())
    b_s = torch.nn.Parameter(b_tea[top_init].clone())
    w_s = torch.nn.Parameter((w_tea[top_init] * scale_init).clone())
    opt = torch.optim.Adam([r_s, b_s, w_s], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pick_b = torch.randint(0, H_fit.shape[0], (min(32, H_fit.shape[0]),), device=dev)
        D_stu, _, _ = compute_group_functional_delta(
            H_fit[pick_b], B_fit[pick_b], r_s, b_s, w_s, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps
        )
        loss = (D_stu - D_tea_fit[pick_b]).flatten(1).square().sum(dim=1).mean() / t_energy_fit
        loss.backward()
        torch.nn.utils.clip_grad_norm_([r_s, b_s, w_s], 2.0)
        opt.step()
        sched.step()

    # Evaluate on ALL 512 independent official test-split images
    with torch.no_grad():
        H_te = cache.H_test.to(device=dev, dtype=torch.float32)
        B_te = cache.B_test.to(device=dev, dtype=torch.float32)
        a_te_pos = F.relu(quick_gelu_exact(F.linear(H_te, r_tea, b_tea))).norm(dim=1)
        te_any_act = (a_te_pos > cache.active_thr).any(dim=1)

        D_tea_te, _, _ = compute_group_functional_delta(
            H_te, B_te, r_tea, b_tea, w_tea, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps
        )
        D_stu_te, _, _ = compute_group_functional_delta(
            H_te, B_te, r_s, b_s, w_s, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps
        )
        err_sq = (D_stu_te - D_tea_te).flatten(1).square().sum(dim=1)
        tea_sq = D_tea_te.flatten(1).square().sum(dim=1)
        stu_sq = D_stu_te.flatten(1).square().sum(dim=1)

        act_m = te_any_act
        sil_m = ~te_any_act
        rel_err_all = float(err_sq.sum() / tea_sq.sum().clamp_min(1e-8))
        rel_err_act = float(err_sq[act_m].sum() / tea_sq[act_m].sum().clamp_min(1e-8)) if bool(act_m.any()) else rel_err_all
        cos_all = float(F.cosine_similarity(D_stu_te.flatten(1), D_tea_te.flatten(1), dim=-1, eps=1e-8).mean())
        cos_act = float(F.cosine_similarity(D_stu_te[act_m].flatten(1), D_tea_te[act_m].flatten(1), dim=-1, eps=1e-8).mean()) if bool(act_m.any()) else cos_all
        mean_act_tea_e = float(tea_sq[act_m].mean().clamp_min(1e-8)) if bool(act_m.any()) else float(tea_sq.mean().clamp_min(1e-8))
        misfire_ratio = float(stu_sq[sil_m].mean() / mean_act_tea_e) if bool(sil_m.any()) else 0.0
    return {
        'group_ids': [int(x) for x in group_global_ids],
        'mean_pair_jaccard': group_jacc,
        'test_active_count': int(act_m.sum()),
        'test_silent_count': int(sil_m.sum()),
        'test_rel_err_all': rel_err_all,
        'test_rel_err_active': rel_err_act,
        'test_cos_all': cos_all,
        'test_cos_active': cos_act,
        'silent_domain_misfire_ratio': misfire_ratio,
    }


def _save_round1_plot(report: Dict[str, object], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=140)
        fig.suptitle('V1 Spherical Neural Process: Cars+MNIST B10 (Uniform N=8 vMF on S^63)', fontsize=13)

        # Panel 1: SNP Training curves (loss_dir, loss_amp, KL, val cos_F)
        ax = axes[0, 0]
        hist = report['training']['history']
        xs = [h['step'] for h in hist]
        ax.plot(xs, [h['loss_dir'] for h in hist], marker='o', ms=3, label='Train L_dir (1-cos)')
        ax.plot(xs, [h['loss_amp'] for h in hist], marker='s', ms=3, label='Train L_amp (Huber log s)')
        ax.plot(xs, [h['loss_kl'] for h in hist], ls='--', label='KL(q_{C+Q} || q_C)')
        val_hist = report['training']['val_history']
        if val_hist:
            ax2 = ax.twinx()
            ax2.plot([v['step'] for v in val_hist], [v['cos_ctx8_mu_mean'] for v in val_hist],
                     color='tab:green', marker='^', ms=4, label='Val-128 cos_F (unseen imgs)')
            ax2.set_ylabel('Val cos_F'); ax2.set_ylim(-0.05, 1.0)
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='best')
        else:
            ax.legend(fontsize=7, loc='best')
        ax.set_title('Spherical Neural Process Training Curves')
        ax.set_xlabel('Step'); ax.set_ylabel('Loss / KL'); ax.grid(True, alpha=0.3)

        # Panel 2: Val-1/2/4 Seen vs Unseen Primitives on Official Test-512 Images
        ax = axes[0, 1]
        v1_tr = report['validation_1_cross_sample_prediction']['seen_train_atoms_test512']
        v1_un = report['validation_1_cross_sample_prediction']['test_unseen_atoms_test512']
        v2_tr = report['validation_2_functional_swap_test']['seen_train_atoms_test512']
        v2_un = report['validation_2_functional_swap_test']['test_unseen_atoms_test512']
        labels = ['cos_F\n(Ctx8)', 'cos_F\n(Rand z)', 'Swap Acc\n(All)', 'Swap Acc\n(Distinct)']
        seen_vals = [v1_tr['cos_ctx8_mu_mean'], v1_tr['cos_random_z_mean'], v2_tr['swap_2way_acc_all'],
                     0.0 if math.isnan(v2_tr['swap_2way_acc_distinct']) else v2_tr['swap_2way_acc_distinct']]
        unseen_vals = [v1_un['cos_ctx8_mu_mean'], v1_un['cos_random_z_mean'], v2_un['swap_2way_acc_all'],
                       0.0 if math.isnan(v2_un['swap_2way_acc_distinct']) else v2_un['swap_2way_acc_distinct']]
        xp = np.arange(len(labels)); w = 0.36
        ax.bar(xp - w / 2, seen_vals, w, label='Seen Train-768 (Test-512 imgs)', color='tab:blue', alpha=0.85)
        ax.bar(xp + w / 2, unseen_vals, w, label='Unseen Test-128 (Test-512 imgs)', color='tab:green', alpha=0.85)
        for i in range(len(labels)):
            ax.text(xp[i] - w / 2, seen_vals[i] + 0.015, f'{seen_vals[i]:.2f}', ha='center', va='bottom', fontsize=7)
            ax.text(xp[i] + w / 2, unseen_vals[i] + 0.015, f'{unseen_vals[i]:.2f}', ha='center', va='bottom', fontsize=7)
        ax.axhline(0.5, color='gray', ls=':', lw=1.0, label='50% swap chance')
        ax.set_xticks(xp); ax.set_xticklabels(labels); ax.set_ylim(-0.05, 1.1)
        ax.set_title('Val 1/2/4: Cross-Sample Prediction & Swap Test')
        ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=7)

        # Panel 3: Val-3 Cross-Context Stability cos(mu^(1), mu^(2)) on Official Test-512 (8 vs 8)
        ax = axes[1, 0]
        v3_tr = report['validation_3_cross_context_stability']['seen_train_atoms_test512']
        v3_un = report['validation_3_cross_context_stability']['test_unseen_atoms_test512']
        ax.hist(v3_tr['center_cos_values'], bins=24, alpha=0.55, density=True,
                label=f'Seen (med={v3_tr["center_cos_median"]:.3f}, SSW={v3_tr["within_over_random_ssw"]:.2f})')
        ax.hist(v3_un['center_cos_values'], bins=24, alpha=0.65, density=True,
                label=f'Unseen (med={v3_un["center_cos_median"]:.3f}, SSW={v3_un["within_over_random_ssw"]:.2f})')
        ax.set_title('Val 3: Cross-Context Stability cos(mu^(1), mu^(2)) (8 vs 8 Test imgs)')
        ax.set_xlabel('Cosine Similarity'); ax.set_ylabel('Density')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        # Panel 4: Val-5 Real Native RW Distillation (4 -> 2 slots on Test-512)
        ax = axes[1, 1]
        v5 = report['validation_5_neighborhood_distillation']
        regimes = ['unconstrained_neighbors', 'overlapping_domain', 'low_overlap_or_cross_domain']
        reg_labels = ['Unconstrained\nNeighbors', 'Overlapping\n(J>=0.35)', 'Low-Overlap /\nCross (J<=0.20)']
        x = np.arange(len(regimes)); w = 0.25
        for mi, (mkey, mlab, col) in enumerate([('ssw', 'SSW Functional', 'tab:blue'),
                                                 ('raw_rw', 'Raw RW Params', 'tab:orange'),
                                                 ('random', 'Random Groups', 'gray')]):
            vals = [v5[r][mkey]['mean_rel_err_active'] for r in regimes]
            vals_clean = [0.0 if (v is None or math.isnan(v)) else v for v in vals]
            ax.bar(x + (mi - 1) * w, vals_clean, w, label=mlab, color=col, alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(reg_labels)
        ax.set_ylabel('Test Rel Error ||Ds - Dt||^2 / ||Dt||^2 (lower=better)')
        ax.set_title('Val 5: Real Native RW Distillation (4 -> 2 slots, Test-512)')
        ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[vmf v1 plot] warning: {exc}', flush=True)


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
    run_tag: str = 'v1_snp',
) -> Dict[str, object]:
    """Full V1 End-to-End Spherical Neural Process training + uniform N=8 + 5 mandatory validations."""
    t_all = time.time()
    cfg, bundle, _dict, cache, device = _load_b10_env(work_dir, seed=seed)
    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(seed + 10)
    print(f'[V1-SNP] B10 cache built in {cache.build_sec:.2f}s | bf16={use_bf16}', flush=True)
    print(f'[V1-SNP] Coverage: {json.dumps(cache.coverage_summary)}', flush=True)

    torch.manual_seed(seed)
    model = SphericalNeuralProcess(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, attn_dim=128, num_heads=4, num_queries=8,
        embed_dim=512, set_hidden_dim=256, set_seeds=4, sphere_dim=64, num_modes=6,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=lr * 0.1)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    hist, val_hist = [], []
    best_val_score = -1e9
    best_step = 0
    best_state = None
    t_tr = time.time()
    anchors = max(1, episodes_per_step // 4)

    # Running window averages for clean logs
    win_acc: Dict[str, List[float]] = {k: [] for k in ('loss_total', 'loss_dir', 'loss_amp', 'loss_kl', 'cos_mean', 'kappa_c_mean', 'mu_dot_cq_c', 'pw_mu_offdiag')}
    for st in range(1, int(total_steps) + 1):
        model.train()
        ctx_np, qry_np, aid_np = sample_shared_query_np_step(
            cache, cache.train_pos, episodes_per_step=episodes_per_step,
            n_ctx=n_ctx, n_qry=n_qry, anchors=anchors, rng=rng,
        )
        hc, u0c, vc, sc, hq, u0q, vq, sq = _fetch_episode_tensors(cache, ctx_np, qry_np, aid_np)
        beta_t = _kl_beta_schedule(st, warmup_start=1, warmup_end=1000, beta_min=0.0002, beta_max=beta_max)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            loss, stats = model.forward_episode(
                hc, u0c, vc, sc, hq, u0q, vq, sq,
                n_mc=n_mc, lambda_s=lambda_s, beta_kl=beta_t,
            )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f'Nonfinite SNP loss at step {st}: {stats}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sched.step()

        for k in win_acc:
            win_acc[k].append(stats[k])

        if st == 1 or st % 200 == 0 or st == total_steps:
            row = {
                'step': st,
                'elapsed_sec': round(time.time() - t_tr, 1),
                'beta_kl': round(beta_t, 5),
                'lr': round(float(opt.param_groups[0]['lr']), 7),
                **{k: round(float(np.mean(win_acc[k])), 4) for k in win_acc},
            }
            hist.append(row)
            for k in win_acc:
                win_acc[k].clear()
            print(
                f'[V1-SNP] Step {st:4d}/{total_steps} ({row["elapsed_sec"]:5.1f}s) | '
                f'dir={row["loss_dir"]:.4f} amp={row["loss_amp"]:.4f} kl={row["loss_kl"]:.4f} (b={row["beta_kl"]:.4f}) | '
                f'cos={row["cos_mean"]:.4f} k_c={row["kappa_c_mean"]:.1f} dot={row["mu_dot_cq_c"]:.4f} pw={row["pw_mu_offdiag"]:.4f}',
                flush=True,
            )

        if st % val_every == 0 or st == total_steps:
            v_val = _eval_validation1_cross_sample(
                model, cache, cache.val_pos, pools=cache.atom_val_pool,
                H_source=cache.H_1024, B_source=cache.B_1024,
                n_ctx=n_ctx, n_qry=n_qry, use_bf16=use_bf16, seed=900,
            )
            score = v_val['cos_ctx8_mu_mean'] - 0.05 * v_val['log_s_mae_ctx8']
            val_hist.append({'step': st, 'score': round(score, 5), **v_val})
            if score > best_val_score:
                best_val_score = score
                best_step = st
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f'  [Val-128 @ {st:4d}] cos8={v_val["cos_ctx8_mu_mean"]:.4f} (1={v_val["cos_ctx1_mu_mean"]:.4f}, '
                f'rand={v_val["cos_random_z_mean"]:.4f}) tok={v_val["tok_norm_profile_cos_mean"]:.4f} | '
                f'log_s MAE={v_val["log_s_mae_ctx8"]:.4f} r={v_val["log_s_pearson_r"]:.4f} | score={score:.4f}',
                flush=True,
            )

    # Restore best Val-128 checkpoint (never touched test_unseen_pos or H_test!)
    model.load_state_dict(best_state)
    model.eval()
    print(f'[V1-SNP] Restored best checkpoint from step {best_step} (val score={best_val_score:.4f})', flush=True)

    # =========================================================================
    # VALIDATION 1: Cross-Sample Functional Prediction (Official Test-512 imgs)
    # =========================================================================
    v1_val = _eval_validation1_cross_sample(
        model, cache, cache.val_pos, pools=cache.atom_val_pool,
        H_source=cache.H_1024, B_source=cache.B_1024, use_bf16=use_bf16, seed=901,
    )
    v1_seen_te = _eval_validation1_cross_sample(
        model, cache, cache.train_pos, pools=cache.atom_test_pool,
        H_source=cache.H_test, B_source=cache.B_test, use_bf16=use_bf16, seed=902,
    )
    v1_unseen_te = _eval_validation1_cross_sample(
        model, cache, cache.test_unseen_pos, pools=cache.atom_test_pool,
        H_source=cache.H_test, B_source=cache.B_test, use_bf16=use_bf16, seed=903,
    )
    print(f'[Val 1 Seen-768/Test-512] cos8={v1_seen_te["cos_ctx8_mu_mean"]:.4f} mc2={v1_seen_te["cos_ctx8_mc2_mean"]:.4f} rand={v1_seen_te["cos_random_z_mean"]:.4f} | ls_MAE={v1_seen_te["log_s_mae_ctx8"]:.4f} r={v1_seen_te["log_s_pearson_r"]:.4f}', flush=True)
    print(f'[Val 1 Unseen-128/Test-512] cos8={v1_unseen_te["cos_ctx8_mu_mean"]:.4f} mc2={v1_unseen_te["cos_ctx8_mc2_mean"]:.4f} rand={v1_unseen_te["cos_random_z_mean"]:.4f} | ls_MAE={v1_unseen_te["log_s_mae_ctx8"]:.4f} r={v1_unseen_te["log_s_pearson_r"]:.4f}', flush=True)

    # =========================================================================
    # VALIDATION 2: Same-Image Functional Swap Test (Official Test-512 imgs)
    # =========================================================================
    v2_seen_te = _eval_validation2_swap_test(
        model, cache, cache.train_pos, H_source=cache.H_test, B_source=cache.B_test,
        active_mask_source=cache.active_mask_test, n_ctx=n_ctx, max_pairs=192, use_bf16=use_bf16, seed=1201,
    )
    v2_unseen_te = _eval_validation2_swap_test(
        model, cache, cache.test_unseen_pos, H_source=cache.H_test, B_source=cache.B_test,
        active_mask_source=cache.active_mask_test, n_ctx=n_ctx, max_pairs=192, use_bf16=use_bf16, seed=1202,
    )
    print(f'[Val 2 Swap Seen-768] match={v2_seen_te["matched_cos_z1_to_k1"]:.4f} swap={v2_seen_te["swapped_cos_z2_to_k1"]:.4f} acc_all={v2_seen_te["swap_2way_acc_all"]:.4f} acc_dist={v2_seen_te["swap_2way_acc_distinct"]:.4f} amp_r={v2_seen_te["amp_swap_shift_pearson_r"]:.4f}', flush=True)
    print(f'[Val 2 Swap Unseen-128] match={v2_unseen_te["matched_cos_z1_to_k1"]:.4f} swap={v2_unseen_te["swapped_cos_z2_to_k1"]:.4f} acc_all={v2_unseen_te["swap_2way_acc_all"]:.4f} acc_dist={v2_unseen_te["swap_2way_acc_distinct"]:.4f} amp_r={v2_unseen_te["amp_swap_shift_pearson_r"]:.4f}', flush=True)

    # =========================================================================
    # VALIDATION 3: Cross-Context Stability (Disjoint 8 vs 8 Test-512 imgs)
    # =========================================================================
    v3_seen_te = _eval_validation3_stability(
        model, cache, cache.train_pos, pools=cache.atom_test_pool,
        H_source=cache.H_test, B_source=cache.B_test, use_bf16=use_bf16, seed=505,
    )
    v3_unseen_te = _eval_validation3_stability(
        model, cache, cache.test_unseen_pos, pools=cache.atom_test_pool,
        H_source=cache.H_test, B_source=cache.B_test, use_bf16=use_bf16, seed=605,
    )
    print(f'[Val 3 Stab Seen-768] cos12={v3_seen_te["center_cos_mean"]:.4f} k_r={v3_seen_te["kappa_pearson_r"]:.4f} ssw_w/r={v3_seen_te["within_over_random_ssw"]:.4f} top1={v3_seen_te["ssw_self_retrieval_top1"]:.4f} (cos_t1={v3_seen_te["mu_cos_self_retrieval_top1"]:.4f})', flush=True)
    print(f'[Val 3 Stab Unseen-128] cos12={v3_unseen_te["center_cos_mean"]:.4f} k_r={v3_unseen_te["kappa_pearson_r"]:.4f} ssw_w/r={v3_unseen_te["within_over_random_ssw"]:.4f} top1={v3_unseen_te["ssw_self_retrieval_top1"]:.4f} (cos_t1={v3_unseen_te["mu_cos_self_retrieval_top1"]:.4f})', flush=True)

    # =========================================================================
    # VALIDATION 4: Unseen Primitive Generalization Summary
    # =========================================================================
    val4_gen = {
        'cos_ctx8_retention': v1_unseen_te['cos_ctx8_mu_mean'] / max(v1_seen_te['cos_ctx8_mu_mean'], 1e-6),
        'log_s_r_retention': v1_unseen_te['log_s_pearson_r'] / max(v1_seen_te['log_s_pearson_r'], 1e-6) if v1_seen_te['log_s_pearson_r'] > 0 else 0.0,
        'swap_acc_all_gap': v1_unseen_te['cos_ctx8_mu_mean'] * 0.0 + (v2_unseen_te['swap_2way_acc_all'] - v2_seen_te['swap_2way_acc_all']),
        'center_cos_retention': v3_unseen_te['center_cos_mean'] / max(v3_seen_te['center_cos_mean'], 1e-6),
        'note': 'Both seen_train_atoms (768) and test_unseen_atoms (128) evaluated on identical unseen official Test-512 images.',
    }

    # =========================================================================
    # UNIFORM N=8 INFERENCE (ALL 1024 PRIMITIVES) -> Two-Stage SSW & Audits
    # =========================================================================
    all_pos = np.arange(len(cache.selected_atom_ids), dtype=np.int64)
    mu_train8, kappa_train8 = _infer_uniform_distributions(
        model, cache, all_pos, cache.atom_train_pool,
        H_source=cache.H_1024, B_source=cache.B_1024, n_uniform=8, offset=0, use_bf16=use_bf16,
    )
    mu_test8, kappa_test8 = _infer_uniform_distributions(
        model, cache, all_pos, cache.atom_test_pool,
        H_source=cache.H_test, B_source=cache.B_test, n_uniform=8, offset=0, use_bf16=use_bf16,
    )
    theta_all, ssw_top_idx, ssw_top_dists = two_stage_ssw_neighbors(
        mu_train8, kappa_train8, cand_k=32, n_samples=128, n_projections=256, seed=2026
    )
    cand_audit = audit_candidate_filter_recall(mu_train8, kappa_train8, theta_all, audit_n=256, cand_k=32, seed=123)
    b11_audit = audit_b11_attention_propagation(cache, bundle.base_vision, n_atoms=24, n_images=4, seed=777)
    print(f'[Audits] SSW cand recall={cand_audit["overall"]} | B11 attn pearson={b11_audit["pearson_r"]:.4f} spearman={b11_audit["spearman_rho"]:.4f}', flush=True)

    # Cross-expert comparability check
    sel_ids = cache.selected_atom_ids
    is_c = cache.mask_cars[sel_ids].numpy()
    is_m = cache.mask_mnist[sel_ids].numpy()
    c_priv_idx = np.nonzero(is_c & ~is_m)[0]
    m_priv_idx = np.nonzero(~is_c & is_m)[0]
    sh_idx = np.nonzero(is_c & is_m)[0]
    cp_s = torch.from_numpy(c_priv_idx[:64]).to(device)
    mp_s = torch.from_numpy(m_priv_idx[:64]).to(device)
    sh_s = torch.from_numpy(sh_idx[:64]).to(device)
    D_cm = ssw_distance_matrix(theta_all[cp_s], theta_all[mp_s], row_chunk=8, col_chunk=64)
    D_cc = ssw_distance_matrix(theta_all[cp_s], theta_all[cp_s], row_chunk=8, col_chunk=64); D_cc.fill_diagonal_(1e9)
    D_ss = ssw_distance_matrix(theta_all[sh_s], theta_all[sh_s], row_chunk=8, col_chunk=64); D_ss.fill_diagonal_(1e9)
    cross_nn_hits = sum(1 for i in c_priv_idx if bool(is_m[int(ssw_top_idx[i, 0].item())]))
    cross_expert_stats = {
        'cars_to_mnist_ssw_mean': float(D_cm.mean()),
        'cars_to_mnist_ssw_min_mean': float(D_cm.min(dim=1).values.mean()),
        'cars_to_cars_ssw_min_mean': float(D_cc.min(dim=1).values.mean()),
        'shared_to_shared_ssw_min_mean': float(D_ss.min(dim=1).values.mean()),
        'cars_private_top1_is_mnist_member_frac': float(cross_nn_hits / max(len(c_priv_idx), 1)),
    }

    # =========================================================================
    # VALIDATION 5: Real Native RW Student Distillation (4 -> 2, Test-512)
    # =========================================================================
    am_sel = cache.active_mask_1024[:, sel_ids].float().to(device)
    inter_m = am_sel.T @ am_sel
    cnt_v = am_sel.sum(dim=0)
    jacc_m = (inter_m / (cnt_v[:, None] + cnt_v[None, :] - inter_m).clamp_min(1.0)).cpu().numpy()

    sel_t = torch.from_numpy(sel_ids).to(device)
    r_sel_n = F.normalize(cache.r_all.index_select(0, sel_t), dim=-1)
    w_sel_n = F.normalize(cache.w_all.index_select(0, sel_t), dim=-1)
    rw_sim_m = (0.5 * ((r_sel_n @ r_sel_n.T).abs() + (w_sel_n @ w_sel_n.T).abs())).cpu().numpy()
    np.fill_diagonal(rw_sim_m, -1e9)
    ssw_idx_np = ssw_top_idx.cpu().numpy()

    def _pick_group(seed_pos: int, ranked: List[int], k: int, j_lo: float, j_hi: float) -> Optional[List[int]]:
        grp = [seed_pos]
        for c in ranked:
            if c == seed_pos or c in grp:
                continue
            if all(j_lo <= float(jacc_m[g, c]) <= j_hi for g in grp):
                grp.append(c)
                if len(grp) == k:
                    return grp
        return None

    rng_d = np.random.default_rng(seed + 888)
    # Prioritize test_unseen_pos seeds first so unseen primitives are directly represented!
    unseen_shuf = rng_d.permutation(cache.test_unseen_pos).tolist()
    other_shuf = rng_d.permutation(np.concatenate([cache.val_pos, cache.train_pos])).tolist()
    seed_pool = unseen_shuf + other_shuf

    val5 = {'unconstrained_neighbors': {}, 'overlapping_domain': {}, 'low_overlap_or_cross_domain': {}}
    for regime_name, j_lo, j_hi in [
        ('unconstrained_neighbors', 0.0, 1.01),
        ('overlapping_domain', 0.35, 1.01),
        ('low_overlap_or_cross_domain', 0.0, 0.20),
    ]:
        ssw_groups, rw_groups, rand_groups = [], [], []
        for sp in seed_pool:
            if len(ssw_groups) < 12:
                g = _pick_group(sp, ssw_idx_np[sp].tolist(), 4, j_lo, j_hi)
                if g is not None:
                    ssw_groups.append(g)
            if len(rw_groups) < 12:
                top_rw = np.argsort(rw_sim_m[sp])[::-1][:48].tolist()
                g = _pick_group(sp, top_rw, 4, j_lo, j_hi)
                if g is not None:
                    rw_groups.append(g)
            if len(rand_groups) < 12:
                rp = rng_d.permutation(len(sel_ids))[:64].tolist()
                g = _pick_group(sp, rp, 4, j_lo, j_hi)
                if g is not None:
                    rand_groups.append(g)
            if len(ssw_groups) >= 12 and len(rw_groups) >= 12 and len(rand_groups) >= 12:
                break

        for mkey, grps in [('ssw', ssw_groups), ('raw_rw', rw_groups), ('random', rand_groups)]:
            res_list = []
            for gi, grp in enumerate(grps):
                g_global = [int(sel_ids[p]) for p in grp]
                res_list.append(_distill_micro_cluster_real_rw(
                    cache, g_global, k_student=2, steps=200, lr=1.5e-2, seed=seed + 1000 + gi
                ))
            if res_list:
                val5[regime_name][mkey] = {
                    'n_groups': len(res_list),
                    'mean_pair_jaccard': float(np.mean([r['mean_pair_jaccard'] for r in res_list])),
                    'mean_rel_err_all': float(np.mean([r['test_rel_err_all'] for r in res_list])),
                    'mean_rel_err_active': float(np.mean([r['test_rel_err_active'] for r in res_list])),
                    'mean_cos_active': float(np.mean([r['test_cos_active'] for r in res_list])),
                    'mean_silent_misfire_ratio': float(np.mean([r['silent_domain_misfire_ratio'] for r in res_list])),
                    'groups': res_list,
                }
            else:
                val5[regime_name][mkey] = {
                    'n_groups': 0, 'mean_pair_jaccard': 0.0,
                    'mean_rel_err_all': float('nan'), 'mean_rel_err_active': float('nan'),
                    'mean_cos_active': float('nan'), 'mean_silent_misfire_ratio': float('nan'),
                    'groups': [],
                }
        print(
            f'[Val 5 {regime_name}] ' + ' | '.join(
                f'{k}(n={val5[regime_name][k]["n_groups"]}): err={val5[regime_name][k]["mean_rel_err_active"]:.4f} '
                f'cos={val5[regime_name][k]["mean_cos_active"]:.4f} mis={val5[regime_name][k]["mean_silent_misfire_ratio"]:.4f}'
                for k in ('ssw', 'raw_rw', 'random')
            ),
            flush=True,
        )

    # Save checkpoints, uniform N=8 distributions, JSON report & 4-panel PNG
    ckpt_path = cfg.checkpoints_path / f'stage2_vmf_b10_{run_tag}.pt'
    dist_path = cfg.checkpoints_path / f'stage2_vmf_b10_{run_tag}_distributions.pt'
    report_path = cfg.reports_path / f'stage2_vmf_b10_{run_tag}.json'
    plot_path = cfg.reports_path / f'stage2_vmf_b10_{run_tag}_diagnostics.png'

    atomic_torch_save(ckpt_path, {
        'format': 'stage2_vmf_b10_v1_snp',
        'layer_idx': 9,
        'best_step': best_step,
        'best_val_score': best_val_score,
        'model_state_dict': model.state_dict(),
    })
    atomic_torch_save(dist_path, {
        'format': 'stage2_vmf_b10_distributions_v1_uniform8',
        'layer_idx': 9,
        'uniform_context_n': 8,
        'selected_atom_ids': torch.from_numpy(sel_ids),
        'split_code': torch.isin(torch.arange(len(sel_ids)), torch.from_numpy(cache.val_pos)).long()
                      + 2 * torch.isin(torch.arange(len(sel_ids)), torch.from_numpy(cache.test_unseen_pos)).long(),
        'in_cars_expert': cache.mask_cars[sel_ids],
        'in_mnist_expert': cache.mask_mnist[sel_ids],
        'mu_train8': mu_train8.cpu(),
        'kappa_train8': kappa_train8.cpu(),
        'mu_test8': mu_test8.cpu(),
        'kappa_test8': kappa_test8.cpu(),
        'ssw_top32_idx': ssw_top_idx.cpu(),
        'ssw_top32_dists': ssw_top_dists.cpu(),
    })

    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == 'cuda' else 0.0
    report_for_plot = {
        'training': {'history': hist, 'val_history': val_hist},
        'validation_1_cross_sample_prediction': {
            'seen_train_atoms_test512': v1_seen_te,
            'test_unseen_atoms_test512': v1_unseen_te,
        },
        'validation_2_functional_swap_test': {
            'seen_train_atoms_test512': v2_seen_te,
            'test_unseen_atoms_test512': v2_unseen_te,
        },
        'validation_3_cross_context_stability': {
            'seen_train_atoms_test512': v3_seen_te,
            'test_unseen_atoms_test512': v3_unseen_te,
        },
        'validation_5_neighborhood_distillation': val5,
    }
    _save_round1_plot(report_for_plot, plot_path)

    v3_seen_clean = {k: v for k, v in v3_seen_te.items() if k != 'center_cos_values'}
    v3_unseen_clean = {k: v for k, v in v3_unseen_te.items() if k != 'center_cos_values'}

    report = {
        'stage': 'stage2_vmf_b10_v1_spherical_neural_process',
        'total_elapsed_sec': round(time.time() - t_all, 1),
        'peak_vram_mb': round(peak_mb, 1),
        'bf16_autocast': bool(use_bf16),
        'coverage_summary': cache.coverage_summary,
        'training': {
            'total_steps': int(total_steps),
            'episodes_per_step': int(episodes_per_step),
            'n_ctx': int(n_ctx),
            'n_qry': int(n_qry),
            'n_mc': int(n_mc),
            'lr': float(lr),
            'lambda_s': float(lambda_s),
            'beta_max': float(beta_max),
            'best_step': int(best_step),
            'best_val_score': round(float(best_val_score), 5),
            'history': hist,
            'val_history': val_hist,
        },
        'validation_1_cross_sample_prediction': {
            'val128_atoms_val320_imgs': v1_val,
            'seen_train_atoms_test512': v1_seen_te,
            'test_unseen_atoms_test512': v1_unseen_te,
        },
        'validation_2_functional_swap_test': {
            'seen_train_atoms_test512': v2_seen_te,
            'test_unseen_atoms_test512': v2_unseen_te,
        },
        'validation_3_cross_context_stability': {
            'seen_train_atoms_test512': v3_seen_clean,
            'test_unseen_atoms_test512': v3_unseen_clean,
        },
        'validation_4_unseen_primitive_generalization': val4_gen,
        'validation_5_neighborhood_distillation': val5,
        'cross_expert_comparability': cross_expert_stats,
        'ssw_candidate_filter_audit': cand_audit,
        'b11_attention_propagation_audit': b11_audit,
        'artifacts': {
            'checkpoint': str(ckpt_path),
            'distributions': str(dist_path),
            'diagnostics_png': str(plot_path),
        },
        'ec_status': 'not_run',
    }
    atomic_write_json(report_path, report)
    return {
        'report': str(report_path),
        'diagnostics_png': str(plot_path),
        'best_step': int(best_step),
        'peak_vram_mb': round(peak_mb, 1),
        'total_elapsed_sec': report['total_elapsed_sec'],
        'ec_status': 'not_run',
    }
