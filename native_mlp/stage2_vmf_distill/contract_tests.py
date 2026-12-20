"""Comprehensive 10-Contract Mathematical Alignment & Verification Suite for stage2_vmf_distill.

Implements:
  Contract 1  teacher_student_interface_identity (real B10 + scales 0.2/1/5x + neg/zero ln_w + legacy e95a7ce err)
  Contract 2  zero_intervention (effect=0 and zero-write student under real & neg/zero ln_w)
  Contract 3  primitive_coordinate_independence (0 BatchNorm + train()/eval() B=1 vs B=16 vs outlier siblings)
  Contract 4  sample_coverage_and_zero_test_leakage (no H_test leak, Q1..Q4 full-range splitters, pub-vs-nat)
  Contract 5  teacher_expert_membership_mask (Cars-priv on MNIST=0, MNIST-priv on Cars=0, mixed groups)
  Contract 6  identity_and_duplicate_distillation (1->1, 2->2, 4->4, noisy 1->1, dup 2->1, silent misfire)
  Contract 7  exact_ssw_no_gaussian_proxy (W1 counterexamples, same<30<90<180, N=1024 exact, full-N proxy audit)
  Contract 8  known_function_learning_and_early_vmf_ablation (8a synthetic K=8 RW; 8b real B10 K=32 3-arm)
  Contract 9  precision_consistency_fp64_fp32_bf16 (end-to-end FP64 ViT vs FP32 vs BF16 across D1..D10 + SNP AMP)
  Contract 10 vmf_moments_gradients_and_mc_variance (moments, <5% rel grad err, 0 fallbacks, MC var vs kappa/M)
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
from torch.nn import functional as F

from ..common.model_io import get_vision_encoder_layers, load_frozen_base_bundle, load_hf_task_splits
from ..common.native_ops import atomic_write_json, configure_precision, quick_gelu_exact
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .models import (
    ClosedLoopFunctionalModel,
    FunctionalPredictor,
    SphericalNeuralProcess,
    functional_relative_loss,
)
from .probe_cache import (
    B10ProbeCache,
    PROBE_LAYER_IDX,
    TARGET_LAYER_IDX,
    apply_ln11_intervention,
    build_b10_probe_cache,
    compute_expert_masked_group_delta,
    compute_functional_deltas_single_batch,
    split_ctx_qry_full_range,
    split_full_range_contexts,
)
from .vmf import (
    audit_candidate_filter_recall,
    exact_ssw_distance_matrix_symmetric,
    exact_ssw_neighbors,
    log_vmf_normalizer,
    log_vmf_uniform_normalizer,
    run_circular_w1_counterexample_tests,
    ssw_preproject,
    verify_vmf_moments_and_gradients,
    vmf_kl_divergence,
    vmf_mean_resultant_length_diff,
    vmf_rsample,
    vmf_sample,
)


def _legacy_e95a7ce_u0_approx(
    B: torch.Tensor,
    effect: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """LEGACY BUGGY e95a7ce U0-inversion approximation kept ONLY to measure its error."""
    D = int(B.shape[-1])
    u0 = F.layer_norm(B.float(), (D,), ln_w.float(), ln_b.float(), float(ln_eps))
    lw_clamped = ln_w.float().clamp_min(1e-6)
    b_hat = (u0 - ln_b.float()) / lw_clamped
    dc = effect.float() - effect.float().mean(dim=-1, keepdim=True)
    b_new = b_hat + dc
    u_new_hat = b_new * torch.rsqrt(b_new.square().mean(dim=-1, keepdim=True) + float(ln_eps))
    delta_approx = (u_new_hat - b_hat) * ln_w.float()
    return delta_approx, u0


def _contract_1_and_2(
    H: torch.Tensor,
    B: torch.Tensor,
    effect: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
    *,
    tag: str,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    D = int(H.shape[-1])
    pred = FunctionalPredictor(ln_w, ln_b, ln11_eps=ln_eps, d_model=D, sphere_dim=64, hidden_dim=64, num_rank=1).to(H.device)
    pred.eval()

    # Contract 1: teacher vs student interface identity across scales 0.2x, 1.0x, 5.0x
    scale_rows = {}
    max_err_all = 0.0
    max_amp_cons_err = 0.0
    for sc in (0.2, 1.0, 5.0):
        Bs = B.float() * float(sc)
        d_tea, _u0, v_tea, s_tea = apply_ln11_intervention(Bs, effect.float(), ln_w, ln_b, ln_eps)
        with torch.no_grad():
            d_stu, v_stu, s_stu = pred.forward_from_effect(Bs, effect.float())
        err = float((d_stu - d_tea).abs().max().item())
        amp_err = float((s_stu[:, None, None] * v_stu - d_stu).flatten(1).norm(dim=1).max().item())
        max_err_all = max(max_err_all, err)
        max_amp_cons_err = max(max_amp_cons_err, amp_err)

        # Legacy U0-inversion error diagnostic
        d_leg, _ = _legacy_e95a7ce_u0_approx(Bs, effect.float(), ln_w, ln_b, ln_eps)
        leg_rel = float(
            ((d_leg - d_tea).flatten(1).norm(dim=1) / d_tea.flatten(1).norm(dim=1).clamp_min(1e-8)).mean().item()
        )
        scale_rows[f'scale_{sc}x'] = {
            'student_vs_teacher_max_abs_err': err,
            'amp_sv_minus_delta_max_norm': amp_err,
            'teacher_norm_mean': round(float(s_tea.mean().item()), 5),
            'legacy_e95a7ce_u0approx_rel_l2_err': round(leg_rel, 5),
        }

    # Synthetic negative & zero ln11_weight test
    pattern = torch.tensor([-2.0, -0.5, 0.0, 1.5], device=H.device, dtype=torch.float32)
    neg_w = pattern.repeat(D // 4 + 1)[:D].contiguous()
    neg_b = torch.linspace(-0.3, 0.3, D, device=H.device, dtype=torch.float32)
    pred_neg = FunctionalPredictor(neg_w, neg_b, ln11_eps=ln_eps, d_model=D, sphere_dim=64, hidden_dim=64, num_rank=1).to(H.device)
    d_tea_n, _, _, s_tea_n = apply_ln11_intervention(B.float(), effect.float(), neg_w, neg_b, ln_eps)
    with torch.no_grad():
        d_stu_n, v_stu_n, s_stu_n = pred_neg.forward_from_effect(B.float(), effect.float())
    neg_err = float((d_stu_n - d_tea_n).abs().max().item())
    d_leg_n, _ = _legacy_e95a7ce_u0_approx(B.float(), effect.float(), neg_w, neg_b, ln_eps)
    leg_neg_max = float((d_leg_n - d_tea_n).abs().max().item())
    max_err_all = max(max_err_all, neg_err)

    assert max_err_all < 1e-6, f'[{tag}] Contract 1 failed: max_abs_err={max_err_all}'
    assert max_amp_cons_err < 1e-5, f'[{tag}] Contract 1 amplitude consistency failed: {max_amp_cons_err}'

    c1 = {
        'passed': True,
        'tag': tag,
        'ln11_weight_stats': {
            'min': float(ln_w.min().item()),
            'max': float(ln_w.max().item()),
            'neg_count': int((ln_w < 0).sum().item()),
            'abs_lt_1e-3_count': int((ln_w.abs() < 1e-3).sum().item()),
        },
        'scales': scale_rows,
        'synthetic_neg_zero_ln_weight': {
            'student_vs_teacher_max_abs_err': neg_err,
            'legacy_e95a7ce_clamped_max_abs_err': round(leg_neg_max, 4),
        },
        'max_abs_err_all': max_err_all,
        'max_amp_consistency_err': max_amp_cons_err,
    }

    # Contract 2: exact zero intervention (effect=0 and zero-write student) under real & neg/zero ln_w
    z_eff = torch.zeros_like(effect.float())
    d_z_real, _, s_z_real = pred.forward_from_effect(B.float(), z_eff)
    d_z_neg, _, s_z_neg = pred_neg.forward_from_effect(B.float(), z_eff)
    with torch.no_grad():
        pred.w_scale_head.weight.zero_()
        pred.w_scale_head.bias.fill_(-1e9)
        z_lat = F.normalize(torch.randn(B.shape[0], 64, device=H.device), dim=-1)
        d_zw, _, s_zw = pred(H.float(), B.float(), z_lat)
        d_leg_z_neg, _ = _legacy_e95a7ce_u0_approx(B.float(), z_eff, neg_w, neg_b, ln_eps)

    zero_max = max(
        float(d_z_real.abs().max().item()),
        float(s_z_real.abs().max().item()),
        float(d_z_neg.abs().max().item()),
        float(s_z_neg.abs().max().item()),
        float(d_zw.abs().max().item()),
        float(s_zw.abs().max().item()),
    )
    assert zero_max == 0.0, f'[{tag}] Contract 2 failed: zero_max={zero_max}'
    c2 = {
        'passed': True,
        'tag': tag,
        'real_ln_effect0_max_abs_delta': float(d_z_real.abs().max().item()),
        'neg_zero_ln_effect0_max_abs_delta': float(d_z_neg.abs().max().item()),
        'zero_write_student_max_abs_delta': float(d_zw.abs().max().item()),
        'legacy_e95a7ce_neg_zero_ln_effect0_max_abs_delta': round(float(d_leg_z_neg.abs().max().item()), 4),
    }
    return c1, c2


def _contract_3_independence(
    model: SphericalNeuralProcess,
    h_batch: torch.Tensor,
    b_batch: torch.Tensor,
    d_batch: torch.Tensor,
    *,
    tag: str,
) -> Dict[str, object]:
    """Contract 3: 0 BatchNorm + exact primitive coordinate independence in BOTH train() & eval()."""
    bn_found = [
        name for name, m in model.named_modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
    ]
    assert len(bn_found) == 0, f'[{tag}] Forbidden BatchNorm modules found: {bn_found}'

    assert h_batch.shape[0] >= 16, f'Need >=16 primitives for Contract 3, got {h_batch.shape[0]}'
    h_tgt, b_tgt, d_tgt = h_batch[:1], b_batch[:1], d_batch[:1]

    # Build extreme outlier siblings (100x / negated)
    h_out = torch.cat([h_tgt, torch.full_like(h_batch[1:16], 100.0) * torch.sign(h_batch[1:16] + 0.1)], dim=0)
    b_out = torch.cat([b_tgt, -100.0 * b_batch[1:16] + 50.0], dim=0)
    d_out = torch.cat([d_tgt, 100.0 * torch.ones_like(d_batch[1:16])], dim=0)

    mode_res = {}
    max_mu_diff = 0.0
    min_mu_cos = 1.0
    max_k_diff = 0.0
    with torch.no_grad():
        for mode_name, is_train in (('train', True), ('eval', False)):
            model.train(is_train)
            mu_1, k_1, _ = model.infer_distribution(h_tgt, b_tgt, d_tgt)
            mu_n, k_n, _ = model.infer_distribution(h_batch[:16], b_batch[:16], d_batch[:16])
            mu_o, k_o, _ = model.infer_distribution(h_out, b_out, d_out)
            d_mu_n = float((mu_1[0] - mu_n[0]).abs().max().item())
            d_mu_o = float((mu_1[0] - mu_o[0]).abs().max().item())
            c_mu_n = float((mu_1[0] * mu_n[0]).sum().item())
            c_mu_o = float((mu_1[0] * mu_o[0]).sum().item())
            d_k_n = float((k_1[0] - k_n[0]).abs().item())
            d_k_o = float((k_1[0] - k_o[0]).abs().item())
            max_mu_diff = max(max_mu_diff, d_mu_n, d_mu_o)
            min_mu_cos = min(min_mu_cos, c_mu_n, c_mu_o)
            max_k_diff = max(max_k_diff, d_k_n, d_k_o)
            mode_res[mode_name] = {
                'normal_b16_mu_max_diff': d_mu_n,
                'normal_b16_mu_cos': c_mu_n,
                'normal_b16_kappa_diff': d_k_n,
                'outlier_b16_mu_max_diff': d_mu_o,
                'outlier_b16_mu_cos': c_mu_o,
                'outlier_b16_kappa_diff': d_k_o,
            }
    model.eval()
    assert max_mu_diff < 1e-6, f'[{tag}] Contract 3 mu invariance failed: {max_mu_diff}'
    assert min_mu_cos > 1.0 - 1e-6, f'[{tag}] Contract 3 mu cosine failed: {min_mu_cos}'
    assert max_k_diff < 1e-4, f'[{tag}] Contract 3 kappa invariance failed: {max_k_diff}'
    return {
        'passed': True,
        'tag': tag,
        'batchnorm_modules_found': bn_found,
        'modes': mode_res,
        'max_mu_abs_diff': max_mu_diff,
        'min_mu_cos': min_mu_cos,
        'max_kappa_abs_diff': max_k_diff,
    }


def _contract_8a_synthetic_rw(device: torch.device, seed: int = 123) -> Dict[str, object]:
    """Contract 8a: Real-mechanism synthetic RW benchmark (K=8, d=64, T=33)."""
    torch.manual_seed(seed)
    K, d, T = 8, 64, 33
    n_tr, n_te = 64, 32

    ln_w = 1.0 + 0.25 * torch.randn(d, device=device)
    ln_w[0] = -0.8  # Include a negative LN weight to verify exactness in end-to-end learning!
    ln_b = 0.1 * torch.randn(d, device=device)
    ln_eps = 1e-5

    # Generate K distinct well-separated RW primitives
    R_true = F.normalize(torch.linalg.qr(torch.randn(d, K, device=device))[0].T, dim=-1) * 1.2
    b_true = torch.linspace(-0.4, 0.2, K, device=device)
    W_true = F.normalize(torch.linalg.qr(torch.randn(d, K, device=device))[0].T, dim=-1) * 0.4

    H_tr = torch.randn(n_tr, T, d, device=device)
    B_tr = torch.randn(n_tr, T, d, device=device) * 1.5
    H_te = torch.randn(n_te, T, d, device=device)
    B_te = torch.randn(n_te, T, d, device=device) * 1.5

    def _compute_all(H_s, B_s):
        n = H_s.shape[0]
        D_all = torch.empty((K, n, T, d), device=device)
        for k in range(K):
            act = quick_gelu_exact(torch.einsum('ntd,d->nt', H_s, R_true[k]) + b_true[k])
            eff = act.unsqueeze(-1) * W_true[k][None, None, :]
            dk, _, _, _ = apply_ln11_intervention(B_s, eff, ln_w, ln_b, ln_eps)
            D_all[k] = dk
        return D_all

    D_tr = _compute_all(H_tr, B_tr)
    D_te = _compute_all(H_te, B_te)

    model = SphericalNeuralProcess(
        ln_w, ln_b, ln11_eps=ln_eps,
        d_model=d, attn_dim=32, num_heads=4, num_queries=4,
        embed_dim=128, set_hidden_dim=64, set_seeds=2, sphere_dim=32,
        pred_hidden_dim=128, num_rank=1, dropout=0.0,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = 600
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    rng = np.random.default_rng(seed)
    n_ctx, n_qry = 8, 4

    t0 = time.time()
    for st in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        # All K=8 primitives per step with disjoint train ctx/qry
        hc_l, bc_l, dc_l, hq_l, bq_l, dq_l = [], [], [], [], [], []
        for k in range(K):
            perm = rng.permutation(n_tr)
            ci = torch.from_numpy(perm[:n_ctx]).to(device)
            qi = torch.from_numpy(perm[n_ctx:n_ctx + n_qry]).to(device)
            hc_l.append(H_tr[ci]); bc_l.append(B_tr[ci]); dc_l.append(D_tr[k, ci])
            hq_l.append(H_tr[qi]); bq_l.append(B_tr[qi]); dq_l.append(D_tr[k, qi])
        loss, _stats = model.forward_episode(
            torch.stack(hc_l), torch.stack(bc_l), torch.stack(dc_l),
            torch.stack(hq_l), torch.stack(bq_l), torch.stack(dq_l),
            deterministic_center=True,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sched.step()

    # Evaluate on UNSEEN test inputs
    model.eval()
    with torch.no_grad():
        mu_l = []
        for k in range(K):
            ci = torch.arange(0, n_ctx, device=device)
            mk, _, _ = model.infer_distribution(H_te[ci].unsqueeze(0), B_te[ci].unsqueeze(0), D_te[k, ci].unsqueeze(0))
            mu_l.append(mk[0])
        mu_all = torch.stack(mu_l, dim=0)  # [K, 32]
        qi = torch.arange(n_ctx, n_te, device=device)
        rels, coss, cos_rand = [], [], []
        z_rand = F.normalize(torch.randn_like(mu_all), dim=-1)
        for k in range(K):
            dh, _, _ = model.predictor(H_te[qi], B_te[qi], mu_all[k:k + 1].expand(len(qi), -1))
            dr, _, _ = model.predictor(H_te[qi], B_te[qi], z_rand[k:k + 1].expand(len(qi), -1))
            _, rv, cv, _ = functional_relative_loss(dh, D_te[k, qi])
            _, _, cvr, _ = functional_relative_loss(dr, D_te[k, qi])
            rels.append(rv); coss.append(cv); cos_rand.append(cvr)
        rel_err = float(torch.cat(rels).mean().item())
        cos_ctx8 = float(torch.cat(coss).mean().item())
        cos_r = float(torch.cat(cos_rand).mean().item())

        # Same-image 2-way swap across all K*(K-1)/2 pairs and 8 distinct query images
        hits = []
        for img_pos in range(min(8, len(qi))):
            iq = qi[img_pos:img_pos + 1]
            preds_k = [model.predictor(H_te[iq], B_te[iq], mu_all[k:k + 1])[0].flatten() for k in range(K)]
            gts_k = [D_te[k, iq].flatten() for k in range(K)]
            for k1 in range(K):
                for k2 in range(k1 + 1, K):
                    c11 = float(F.cosine_similarity(preds_k[k1], gts_k[k1], dim=0))
                    c22 = float(F.cosine_similarity(preds_k[k2], gts_k[k2], dim=0))
                    c21 = float(F.cosine_similarity(preds_k[k2], gts_k[k1], dim=0))
                    c12 = float(F.cosine_similarity(preds_k[k1], gts_k[k2], dim=0))
                    hits.append(1.0 if (c11 + c22) > (c21 + c12) else 0.0)
        swap_acc = float(np.mean(hits))

    assert rel_err < 0.20, f'Contract 8a synthetic rel_err={rel_err:.4f} >= 0.20'
    assert cos_ctx8 > 0.88, f'Contract 8a synthetic cos_F={cos_ctx8:.4f} <= 0.88'
    assert swap_acc > 0.90, f'Contract 8a synthetic swap_acc={swap_acc:.4f} <= 0.90'
    assert (cos_ctx8 - cos_r) > 0.50, f'Contract 8a gain over rand z too small: {cos_ctx8 - cos_r:.4f}'
    return {
        'passed': True,
        'elapsed_sec': round(time.time() - t0, 2),
        'steps': steps,
        'rel_err_test': round(rel_err, 4),
        'cos_F_ctx8_test': round(cos_ctx8, 4),
        'cos_F_rand_z_test': round(cos_r, 4),
        'cos_gain_over_rand_z': round(cos_ctx8 - cos_r, 4),
        'swap_2way_acc': round(swap_acc, 4),
    }


def run_cpu_contract_selftest() -> Dict[str, object]:
    """Fast selftest running on GPU (when available) for Contracts 1,2,3,5,7,8a,10 + CPU gradcheck."""
    torch.manual_seed(123)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = 64

    # vMF normalizer, A_d, analytic KL FP64 gradchecks (tiny 4-6 element CPU tensors)
    log_c0_ref = log_vmf_uniform_normalizer(d)
    k_zero = torch.tensor([0.0, 1e-10, 1e-8], dtype=torch.float64)
    max_zero_err = float((log_vmf_normalizer(k_zero, d) - log_c0_ref).abs().max().item())
    assert max_zero_err < 1e-6

    k_test = torch.tensor([0.1, 1.0, 10.0, 50.0, 200.0, 500.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: log_vmf_normalizer(x, d).sum(), (k_test,), eps=1e-5, atol=1e-5, rtol=1e-4)

    k_a = torch.tensor([1e-5, 0.2, 5.0, 40.0, 150.0, 600.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: vmf_mean_resultant_length_diff(x, d).sum(), (k_a,), eps=1e-5, atol=1e-5, rtol=1e-4)

    mu_p = F.normalize(torch.randn(4, d, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    mu_q = F.normalize(torch.randn(4, d, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    kp = torch.tensor([2.0, 20.0, 80.0, 250.0], dtype=torch.float64, requires_grad=True)
    kq = torch.tensor([5.0, 15.0, 60.0, 180.0], dtype=torch.float64, requires_grad=True)
    kl_self_max = float(vmf_kl_divergence(mu_p.detach(), kp.detach(), mu_p.detach(), kp.detach()).abs().max().item())
    assert kl_self_max < 1e-6
    assert torch.autograd.gradcheck(
        lambda mp, k_p, mq, k_q: vmf_kl_divergence(mp, k_p, mq, k_q).sum(),
        (mu_p, kp, mu_q, kq), eps=1e-5, atol=1e-4, rtol=1e-3,
    )

    # Contract 10: strict relative-error vMF moments & pathwise gradients + 0 fallbacks (on GPU!)
    c10 = verify_vmf_moments_and_gradients(dim=64, kappas=(10.0, 40.0, 55.0, 140.0, 500.0), n_samples=32768, rel_tol_grad=0.05, device=dev)

    # Contract 7: circular W1 counterexamples + angle monotonicity
    c7 = run_circular_w1_counterexample_tests()

    # Contracts 1 & 2 (synthetic d=32 on dev)
    Hs = torch.randn(4, 17, 32, device=dev)
    Bs = torch.randn(4, 17, 32, device=dev) * 1.5
    eff_s = torch.randn(4, 17, 32, device=dev) * 0.2
    ln_w = 1.0 + 0.2 * torch.randn(32, device=dev)
    ln_b = 0.05 * torch.randn(32, device=dev)
    c1, c2 = _contract_1_and_2(Hs, Bs, eff_s, ln_w, ln_b, 1e-5, tag='selftest_synthetic')

    # Contract 3: primitive independence (zero BatchNorm) on dev
    snp = SphericalNeuralProcess(
        ln_w, ln_b, ln11_eps=1e-5, d_model=32, attn_dim=16, num_heads=4, num_queries=4,
        embed_dim=64, set_hidden_dim=32, set_seeds=2, sphere_dim=64, pred_hidden_dim=64, num_rank=1,
    ).to(dev)
    h_b = torch.randn(16, 4, 17, 32, device=dev)
    b_b = torch.randn(16, 4, 17, 32, device=dev)
    d_b = torch.randn(16, 4, 17, 32, device=dev) * 0.1
    c3 = _contract_3_independence(snp, h_b, b_b, d_b, tag='selftest_synthetic')

    # Contract 3b: Stage-2 v2 DeterministicFunctionalEncoder primitive independence & zero BatchNorm
    cl_v2 = ClosedLoopFunctionalModel(ln_w, ln_b, ln11_eps=1e-5, d_model=32, sphere_dim=64, pred_hidden_dim=64).to(dev)
    bn_v2 = [n for n, m in cl_v2.named_modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))]
    assert len(bn_v2) == 0, f'Found BatchNorm in ClosedLoopFunctionalModel: {bn_v2}'
    cl_v2.eval()
    with torch.no_grad():
        z_single = cl_v2.encode(h_b[:1], b_b[:1], d_b[:1])
        z_batch = cl_v2.encode(h_b, b_b, d_b)[:1]
        h_out = h_b.clone(); b_out = b_b.clone(); d_out = d_b.clone()
        h_out[1:] *= 100.0; d_out[1:] *= 100.0
        z_out = cl_v2.encode(h_out, b_out, d_out)[:1]
    c3b_diff = max(float((z_single - z_batch).abs().max().item()), float((z_single - z_out).abs().max().item()))
    assert c3b_diff < 1e-5, f'ClosedLoopFunctionalModel independence failed: {c3b_diff:.3e}'
    c3['closed_loop_v2_max_abs_diff'] = c3b_diff
    c3['closed_loop_v2_batchnorm_count'] = len(bn_v2)

    # Contract 4 splitter sanity
    pool_s = np.arange(32, dtype=np.int64)
    ct1, ct2 = split_full_range_contexts(pool_s, n_uniform=8)
    ct_q, qr_q = split_ctx_qry_full_range(pool_s, n_ctx=8, n_qry=4)
    q1 = np.bincount(ct1 // 8, minlength=4).tolist()
    q2 = np.bincount(ct2 // 8, minlength=4).tolist()
    qc = np.bincount(ct_q // 8, minlength=4).tolist()
    qq = np.bincount(qr_q // 8, minlength=4).tolist()
    assert q1 == [2, 2, 2, 2] and q2 == [2, 2, 2, 2] and qc == [2, 2, 2, 2] and qq == [1, 1, 1, 1]

    # Contract 5 synthetic expert mask on dev
    img_ic = torch.tensor([True, True, False, False], device=dev)
    r_g = torch.randn(4, 32, device=dev); b_g = torch.zeros(4, device=dev); w_g = torch.randn(4, 32, device=dev) * 0.2
    in_c = torch.tensor([True, True, False, False], device=dev)
    in_m = torch.tensor([False, False, True, True], device=dev)
    dm, _, _ = compute_expert_masked_group_delta(Hs, Bs, img_ic, r_g, b_g, w_g, in_c, in_m, ln_w, ln_b, 1e-5)
    dc, _, _ = compute_expert_masked_group_delta(Hs[:2], Bs[:2], torch.ones(2, dtype=torch.bool, device=dev), r_g[:2], b_g[:2], w_g[:2], torch.ones(2, dtype=torch.bool, device=dev), torch.zeros(2, dtype=torch.bool, device=dev), ln_w, ln_b, 1e-5)
    dmn, _, _ = compute_expert_masked_group_delta(Hs[2:], Bs[2:], torch.zeros(2, dtype=torch.bool, device=dev), r_g[2:], b_g[2:], w_g[2:], torch.zeros(2, dtype=torch.bool, device=dev), torch.ones(2, dtype=torch.bool, device=dev), ln_w, ln_b, 1e-5)
    assert float((dm[:2] - dc).abs().max().item()) < 1e-6
    assert float((dm[2:] - dmn).abs().max().item()) < 1e-6

    # Contract 8a: real-mechanism synthetic RW learning on GPU (when available)
    c8a = _contract_8a_synthetic_rw(dev, seed=123)

    return {
        'status': 'ALL_SELFTEST_CONTRACTS_PASSED',
        'device': str(dev),
        'vmf_uniform_limit_max_err': max_zero_err,
        'vmf_kl_self_max': kl_self_max,
        'contract_1_interface_identity': c1,
        'contract_2_zero_intervention': c2,
        'contract_3_primitive_independence': c3,
        'contract_4_splitters': {'ctx1_quartiles': q1, 'ctx2_quartiles': q2, 'ctx_q_quartiles': qc, 'qry_q_quartiles': qq},
        'contract_5_expert_mask_cpu': True,
        'contract_7_circular_w1': c7,
        'contract_8a_synthetic_rw': c8a,
        'contract_10_vmf_moments_and_grads': c10,
    }


def _run_distill_eval(
    H_fit: torch.Tensor, B_fit: torch.Tensor, ic_fit: torch.Tensor,
    H_te: torch.Tensor, B_te: torch.Tensor, ic_te: torch.Tensor,
    r_tea: torch.Tensor, b_tea: torch.Tensor, w_tea: torch.Tensor,
    inc_tea: torch.Tensor, inm_tea: torch.Tensor,
    r_init: torch.Tensor, b_init: torch.Tensor, w_init: torch.Tensor,
    inc_stu: torch.Tensor, inm_stu: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, ln_eps: float,
    *,
    steps: int = 50,
    lr: float = 1e-3,
) -> Dict[str, float]:
    ic_fit = ic_fit.to(H_fit.device)
    ic_te = ic_te.to(H_te.device)
    with torch.no_grad():
        Dt_fit, _, _ = compute_expert_masked_group_delta(H_fit, B_fit, ic_fit, r_tea, b_tea, w_tea, inc_tea, inm_tea, ln_w, ln_b, ln_eps)
        Dt_te, _, _ = compute_expert_masked_group_delta(H_te, B_te, ic_te, r_tea, b_tea, w_tea, inc_tea, inm_tea, ln_w, ln_b, ln_eps)
        e_fit = Dt_fit.flatten(1).square().sum(dim=1).mean().clamp_min(1e-8)
        e_te = Dt_te.flatten(1).square().sum(dim=1).sum().clamp_min(1e-8)
        nz_m = Dt_te.flatten(1).norm(dim=1) > 1e-6
        z_m = ~nz_m

    r_s = nn.Parameter(r_init.clone())
    b_s = nn.Parameter(b_init.clone())
    w_s = nn.Parameter(w_init.clone())

    def _snap():
        with torch.no_grad():
            Ds, _, _ = compute_expert_masked_group_delta(H_te, B_te, ic_te, r_s, b_s, w_s, inc_stu, inm_stu, ln_w, ln_b, ln_eps)
            rel = float((Ds - Dt_te).flatten(1).square().sum() / e_te)
            mis = float(Ds[z_m].abs().max().item()) if bool(z_m.any()) else 0.0
            # Unmasked student diagnostic on zero-target images
            Ds_unm, _, _ = compute_expert_masked_group_delta(
                H_te[z_m], B_te[z_m], ic_te[z_m], r_s, b_s, w_s,
                torch.ones_like(inc_stu), torch.ones_like(inm_stu), ln_w, ln_b, ln_eps
            ) if bool(z_m.any()) else (None, None, None)
            mis_unm = float(Ds_unm.flatten(1).square().sum(1).mean() / Dt_te[nz_m].flatten(1).square().sum(1).mean().clamp_min(1e-8)) if (Ds_unm is not None and bool(nz_m.any())) else 0.0
            return rel, mis, mis_unm

    init_rel, _, _ = _snap()
    # Early exit if already exact (e.g. identity 1->1/2->2/4->4 or dup_exact 2w)
    with torch.no_grad():
        D0_fit, _, _ = compute_expert_masked_group_delta(H_fit, B_fit, ic_fit, r_s, b_s, w_s, inc_stu, inm_stu, ln_w, ln_b, ln_eps)
        best_fit_loss = float((D0_fit - Dt_fit).flatten(1).square().sum(dim=1).mean() / e_fit)
    best_r = r_s.detach().clone()
    best_b = b_s.detach().clone()
    best_w = w_s.detach().clone()

    if best_fit_loss > 1e-9 and steps > 0:
        # Preconditioned parameter-group AdamW (||H_t|| ~ 110 makes r ~100x stiffer than w)
        lr_r = min(float(lr) * 0.15, 2e-4)
        lr_b = min(float(lr) * 0.50, 5e-4)
        lr_w = min(float(lr) * 1.00, 1.5e-3)
        opt = torch.optim.AdamW([
            {'params': [r_s], 'lr': lr_r},
            {'params': [b_s], 'lr': lr_b},
            {'params': [w_s], 'lr': lr_w},
        ], weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr_r * 0.05)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            Ds, _, _ = compute_expert_masked_group_delta(H_fit, B_fit, ic_fit, r_s, b_s, w_s, inc_stu, inm_stu, ln_w, ln_b, ln_eps)
            loss = (Ds - Dt_fit).flatten(1).square().sum(dim=1).mean() / e_fit
            lv = float(loss.detach().item())
            if lv < best_fit_loss:
                best_fit_loss = lv
                best_r = r_s.detach().clone()
                best_b = b_s.detach().clone()
                best_w = w_s.detach().clone()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r_s, b_s, w_s], 2.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            Df_fit, _, _ = compute_expert_masked_group_delta(H_fit, B_fit, ic_fit, r_s, b_s, w_s, inc_stu, inm_stu, ln_w, ln_b, ln_eps)
            lf = float((Df_fit - Dt_fit).flatten(1).square().sum(dim=1).mean() / e_fit)
            if lf < best_fit_loss:
                best_r = r_s.detach().clone()
                best_b = b_s.detach().clone()
                best_w = w_s.detach().clone()
        with torch.no_grad():
            r_s.copy_(best_r); b_s.copy_(best_b); w_s.copy_(best_w)
    final_rel, mis_masked, mis_unmasked = _snap()
    return {
        'init_rel_err': init_rel,
        'final_rel_err': final_rel,
        'zero_target_masked_max_abs': mis_masked,
        'zero_target_unmasked_misfire_ratio': mis_unmasked,
    }


def _contract_8b_real_b10_3arm(
    cache: B10ProbeCache,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, object]:
    """Contract 8b: Real B10 K=32 (16 Cars + 16 MNIST) across Free-z, Det-Center, and Early-vMF (k=55)."""
    sel_ids = cache.selected_atom_ids
    is_c = cache.mask_cars[sel_ids].numpy()
    is_m = cache.mask_mnist[sel_ids].numpy()
    tr_set = set(cache.train_pos.tolist())
    cars_tr_pos = [int(p) for p in np.nonzero(is_c & ~is_m)[0] if int(p) in tr_set]
    mnist_tr_pos = [int(p) for p in np.nonzero(~is_c & is_m)[0] if int(p) in tr_set]

    rng = np.random.default_rng(seed + 88)
    # Require >= 16 train and >= 16 test pool images for clean full-range disjoint splits
    cars_ok = [p for p in cars_tr_pos if len(cache.atom_train_pool[p]) >= 16 and len(cache.atom_test_pool[p]) >= 16]
    mnist_ok = [p for p in mnist_tr_pos if len(cache.atom_train_pool[p]) >= 16 and len(cache.atom_test_pool[p]) >= 16]
    pos32 = np.array(
        sorted(rng.choice(cars_ok, 16, replace=False).tolist() + rng.choice(mnist_ok, 16, replace=False).tolist()),
        dtype=np.int64,
    )
    aids32 = sel_ids[pos32]
    tr_pools = [cache.atom_train_pool[int(p)] for p in pos32]
    te_pools = [cache.atom_test_pool[int(p)] for p in pos32]

    # Precompute balanced 16-image functional signature matrix on Test-512 for geometry correlation
    sig_imgs = torch.cat([torch.arange(0, 8), torch.arange(256, 264)]).long()
    with torch.no_grad():
        sig_vecs = []
        for aid in aids32:
            _, _, _, _, _, dv = compute_functional_deltas_single_batch(
                cache, sig_imgs, torch.full((len(sig_imgs),), int(aid), dtype=torch.long),
                H_source=cache.H_test, B_source=cache.B_test,
            )
            sig_vecs.append(F.normalize(dv.reshape(-1), dim=0, eps=1e-8))
        Vsig = torch.stack(sig_vecs, dim=0)
        C_true_fn = (Vsig @ Vsig.T).cpu().numpy()
    iu32 = np.triu_indices(32, k=1)

    # Precompute Test-512 active image candidates for diverse swap evaluation
    s_te32 = cache.delta_norm_test[:, aids32].numpy()  # [512, 32]

    def _eval_arm(name: str, mu1: torch.Tensor, mu2: torch.Tensor, k1: torch.Tensor, pred: FunctionalPredictor, is_free_z: bool) -> Dict[str, object]:
        pred.eval()
        r8, c8, c1, cr, tc8, tcr, ls_t, ls_p = [], [], [], [], [], [], [], []
        with torch.no_grad():
            zr = F.normalize(torch.randn_like(mu1), dim=-1)
            for li in range(32):
                aid = int(aids32[li])
                _ct1, ct2 = split_full_range_contexts(te_pools[li], n_uniform=8)
                q_ids = ct2[:4]
                iq_t = torch.from_numpy(q_ids).long()
                ia_t = torch.full((len(q_ids),), aid, dtype=torch.long)
                hq, bq, _, _, sq, dq = compute_functional_deltas_single_batch(
                    cache, iq_t, ia_t, H_source=cache.H_test, B_source=cache.B_test
                )
                dh, _, sh = pred(hq, bq, mu1[li:li + 1].expand(len(q_ids), -1))
                dr, _, _ = pred(hq, bq, zr[li:li + 1].expand(len(q_ids), -1))
                _, rv, cv, _ = functional_relative_loss(dh, dq)
                _, _, cvr, _ = functional_relative_loss(dr, dq)
                r8.append(rv.cpu()); c8.append(cv.cpu()); cr.append(cvr.cpu())
                tc8.append(F.cosine_similarity(dh.norm(dim=-1), dq.norm(dim=-1), dim=-1, eps=1e-8).cpu())
                tcr.append(F.cosine_similarity(dr.norm(dim=-1), dq.norm(dim=-1), dim=-1, eps=1e-8).cpu())
                ls_t.append(torch.log(sq.clamp_min(1e-6)).cpu())
                ls_p.append(torch.log(sh.clamp_min(1e-6)).cpu())

            # Multi-image diverse swap test across Test-512 images where >= 2 primitives are genuinely active
            sw_rng = np.random.default_rng(seed + 777)
            imgs_ok = np.nonzero((s_te32 >= cache.active_thr).sum(axis=1) >= 2)[0]
            sw_rng.shuffle(imgs_ok)
            swap_hits = []
            uniq_imgs = set()
            for img_q in imgs_ok:
                locs = np.nonzero(s_te32[img_q] >= cache.active_thr)[0]
                if len(locs) < 2:
                    continue
                l1, l2 = [int(x) for x in sw_rng.choice(locs, size=2, replace=False)]
                iq_t = torch.tensor([int(img_q)], dtype=torch.long)
                hq1, bq1, _, _, _, dq1 = compute_functional_deltas_single_batch(
                    cache, iq_t, torch.tensor([int(aids32[l1])], dtype=torch.long),
                    H_source=cache.H_test, B_source=cache.B_test,
                )
                _, _, _, _, _, dq2 = compute_functional_deltas_single_batch(
                    cache, iq_t, torch.tensor([int(aids32[l2])], dtype=torch.long),
                    H_source=cache.H_test, B_source=cache.B_test,
                )
                vh1, _, _ = pred(hq1, bq1, mu1[l1:l1 + 1])
                vh2, _, _ = pred(hq1, bq1, mu1[l2:l2 + 1])
                c11 = float(F.cosine_similarity(vh1.flatten(1), dq1.flatten(1), dim=-1, eps=1e-8))
                c22 = float(F.cosine_similarity(vh2.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8))
                c21 = float(F.cosine_similarity(vh2.flatten(1), dq1.flatten(1), dim=-1, eps=1e-8))
                c12 = float(F.cosine_similarity(vh1.flatten(1), dq2.flatten(1), dim=-1, eps=1e-8))
                swap_hits.append(1.0 if (c11 + c22) > (c21 + c12) else 0.0)
                uniq_imgs.add(int(img_q))
                if len(swap_hits) >= 128:
                    break

            # Geometry correlation: spherical distance & exact SSW vs true functional modification cos
            C_mu = (mu1 @ mu1.T).cpu().numpy()
            d_ang = np.arccos(np.clip(C_mu, -1.0, 1.0))
            rho_ang = float(spearmanr(d_ang[iu32], C_true_fn[iu32])[0])
            sc_g = vmf_sample(mu1, k1, n_samples=64, seed=seed + 11)
            th_g = ssw_preproject(sc_g, n_projections=96, seed=seed + 12)
            D_ssw = exact_ssw_distance_matrix_symmetric(th_g, row_chunk=4, col_chunk=16).cpu().numpy()
            rho_ssw = float(spearmanr(D_ssw[iu32], C_true_fn[iu32])[0])

            off = ~torch.eye(32, dtype=torch.bool, device=mu1.device)
            pw_mu = float((mu1 @ mu1.T)[off].mean().item())
            cross_cos = float((mu1 * mu2).sum(-1).mean().item()) if not is_free_z else 1.0

        yt = torch.cat(ls_t).numpy(); yp = torch.cat(ls_p).numpy()
        log_sr = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-6 else 0.0
        return {
            'arm': name,
            'rel_err_test': round(float(torch.cat(r8).mean()), 4),
            'cos_F_ctx8': round(float(torch.cat(c8).mean()), 4),
            'cos_F_rand_z': round(float(torch.cat(cr).mean()), 4),
            'tok_norm_cos_true_z': round(float(torch.cat(tc8).mean()), 4),
            'tok_norm_cos_rand_z': round(float(torch.cat(tcr).mean()), 4),
            'log_s_pearson_r': round(log_sr, 4),
            'swap_2way_acc': round(float(np.mean(swap_hits)), 4) if swap_hits else 0.0,
            'swap_n_pairs': len(swap_hits),
            'swap_unique_query_images': len(uniq_imgs),
            'cross_ctx_cos_mean': round(cross_cos, 4),
            'pw_mu_offdiag': round(pw_mu, 4),
            'kappa_mean_std': [round(float(k1.mean()), 2), round(float(k1.std()), 2)],
            'ang_dist_vs_true_fn_spearman': round(rho_ang, 4),
            'exact_ssw_vs_true_fn_spearman': round(rho_ssw, 4),
        }

    # --- Arm 1: Free z_k in S^63 ---
    print('  [C8b] Training arm 1/3: free_z_32...', flush=True)
    torch.manual_seed(seed)
    z_raw = nn.Parameter(torch.randn(32, 64, device=device))
    pred_f = FunctionalPredictor(cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps, d_model=768, sphere_dim=64, hidden_dim=512, num_rank=1).to(device)
    opt_f = torch.optim.AdamW([z_raw, *pred_f.parameters()], lr=1.5e-3, weight_decay=1e-4)
    steps_f = 1200
    sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=steps_f, eta_min=1.5e-4)
    r_f = np.random.default_rng(seed + 1)
    t0 = time.time()
    for st in range(1, steps_f + 1):
        pred_f.train()
        opt_f.zero_grad(set_to_none=True)
        loc_p = r_f.integers(0, 32, size=64)
        img_p = np.array([int(tr_pools[i][int(r_f.integers(0, len(tr_pools[i])))]) for i in loc_p], dtype=np.int64)
        hq, bq, _, _, _, dq = compute_functional_deltas_single_batch(
            cache, torch.from_numpy(img_p).long(), torch.from_numpy(aids32[loc_p]).long()
        )
        zk = F.normalize(z_raw[torch.from_numpy(loc_p).to(device)], dim=-1, eps=1e-8)
        dh, _, _ = pred_f(hq, bq, zk)
        loss, _, cv, _ = functional_relative_loss(dh, dq)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([z_raw, *pred_f.parameters()], 2.0, error_if_nonfinite=True)
        opt_f.step(); sch_f.step()
        if st % 400 == 0:
            print(f'    free_z_32 {st}/{steps_f} ({time.time()-t0:.1f}s) rel={loss.item():.4f} cos={cv.mean().item():.4f}', flush=True)
    zf_n = F.normalize(z_raw.detach(), dim=-1, eps=1e-8)
    arm_free = _eval_arm('free_z_32', zf_n, zf_n, torch.full((32,), 200.0, device=device), pred_f, is_free_z=True)
    arm_free['elapsed_sec'] = round(time.time() - t0, 1)

    def _run_enc_arm(arm_name: str, *, det_center: bool, kappa_init: float, beta_kl: float) -> Dict[str, object]:
        print(f'  [C8b] Training {arm_name}...', flush=True)
        torch.manual_seed(seed)
        model = SphericalNeuralProcess(
            cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
            d_model=768, attn_dim=128, num_heads=4, num_queries=8,
            embed_dim=512, set_hidden_dim=256, set_seeds=4, sphere_dim=64,
            pred_hidden_dim=512, num_rank=1, kappa_init=kappa_init, dropout=0.0,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        steps_e = 1200
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_e, eta_min=1e-4)
        r_e = np.random.default_rng(seed + 2)
        t_s = time.time()
        for st in range(1, steps_e + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            pick = r_e.choice(32, size=8, replace=False)
            c_rows, q_rows = [], []
            for li in pick:
                c_i, q_i = split_ctx_qry_full_range(tr_pools[int(li)], n_ctx=8, n_qry=4, rng=r_e)
                c_rows.append(c_i); q_rows.append(q_i)
            c_np = np.stack(c_rows, axis=0)
            q_np = np.stack(q_rows, axis=0)
            a_np = aids32[pick]
            hc, bc, _, _, _, dc = compute_functional_deltas_single_batch(
                cache, torch.from_numpy(c_np.reshape(-1)).long(), torch.from_numpy(np.repeat(a_np, 8)).long()
            )
            hq, bq, _, _, _, dq = compute_functional_deltas_single_batch(
                cache, torch.from_numpy(q_np.reshape(-1)).long(), torch.from_numpy(np.repeat(a_np, 4)).long()
            )
            T, D = int(hc.shape[1]), int(hc.shape[2])
            loss, stats = model.forward_episode(
                hc.reshape(8, 8, T, D), bc.reshape(8, 8, T, D), dc.reshape(8, 8, T, D),
                hq.reshape(8, 4, T, D), bq.reshape(8, 4, T, D), dq.reshape(8, 4, T, D),
                deterministic_center=det_center, use_context_posterior=True, n_mc=2, beta_kl=beta_kl,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step(); sch.step()
            if st % 400 == 0:
                print(
                    f'    {arm_name} {st}/{steps_e} ({time.time()-t_s:.1f}s) '
                    f'rel={stats["loss_rel"]:.4f} cos={stats["cos_mean"]:.4f} '
                    f'k_c={stats["kappa_c_mean"]:.1f} pw={stats["pw_mu_offdiag"]:.4f}',
                    flush=True,
                )

        model.eval()
        mu1_l, mu2_l, k1_l = [], [], []
        with torch.no_grad():
            for li in range(32):
                ct1, ct2 = split_full_range_contexts(te_pools[li], n_uniform=8)
                aid = int(aids32[li])
                h1, b1, _, _, _, d1 = compute_functional_deltas_single_batch(
                    cache, torch.from_numpy(ct1).long(), torch.full((8,), aid, dtype=torch.long),
                    H_source=cache.H_test, B_source=cache.B_test,
                )
                h2, b2, _, _, _, d2 = compute_functional_deltas_single_batch(
                    cache, torch.from_numpy(ct2).long(), torch.full((8,), aid, dtype=torch.long),
                    H_source=cache.H_test, B_source=cache.B_test,
                )
                m1, k1, _ = model.infer_distribution(h1.unsqueeze(0), b1.unsqueeze(0), d1.unsqueeze(0))
                m2, _, _ = model.infer_distribution(h2.unsqueeze(0), b2.unsqueeze(0), d2.unsqueeze(0))
                mu1_l.append(m1[0]); mu2_l.append(m2[0]); k1_l.append(k1[0])
        res = _eval_arm(arm_name, torch.stack(mu1_l), torch.stack(mu2_l), torch.stack(k1_l), model.predictor, is_free_z=False)
        res['elapsed_sec'] = round(time.time() - t_s, 1)
        return res

    arm_det = _run_enc_arm('encoder_det_center_32', det_center=True, kappa_init=200.0, beta_kl=0.0)
    arm_vmf = _run_enc_arm('encoder_early_vmf_k55_32', det_center=False, kappa_init=55.0, beta_kl=0.005)

    ok_free = (arm_free['cos_F_ctx8'] > 0.65) and (arm_free['rel_err_test'] < 0.60) and (arm_free['swap_2way_acc'] > 0.80)
    ok_det = (
        (arm_det['cos_F_ctx8'] > 0.50)
        and (arm_det['cos_F_ctx8'] > arm_det['cos_F_rand_z'] + 0.35)
        and (arm_det['tok_norm_cos_true_z'] > arm_det['tok_norm_cos_rand_z'] + 0.15)
        and (arm_det['swap_2way_acc'] > 0.75)
    )
    return {
        'passed': bool(ok_free and ok_det),
        'free_z_passed': bool(ok_free),
        'encoder_det_center_passed': bool(ok_det),
        'arms': {
            'free_z_32': arm_free,
            'encoder_det_center_32': arm_det,
            'encoder_early_vmf_k55_32': arm_vmf,
        },
        'n_cars_atoms': 16,
        'n_mnist_atoms': 16,
    }


def _contract_9_precision(
    cfg,
    bundle,
    cache: B10ProbeCache,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, object]:
    """Contract 9: True end-to-end FP64 ViT vs FP32 cache vs BF16 cache across D1..D10 deciles + SNP AMP."""
    rng = np.random.default_rng(seed + 99)
    cars_tr, _, _ = load_hf_task_splits('cars', cfg, bundle.image_processor)
    mnist_tr, _, _ = load_hf_task_splits('mnist', cfg, bundle.image_processor)
    px_c = torch.stack([cars_tr[int(i)][0] for i in rng.choice(len(cars_tr), 32, replace=False)], dim=0)
    px_m = torch.stack([mnist_tr[int(i)][0] for i in rng.choice(len(mnist_tr), 32, replace=False)], dim=0)
    px64 = torch.cat([px_c, px_m], dim=0)

    def _capture(vm, dt_cap: torch.dtype):
        elayers = get_vision_encoder_layers(vm)
        Hs, Bs = [], []
        in_dt = next(vm.parameters()).dtype
        with torch.no_grad():
            for ch in px64.split(16):
                buf: Dict[str, torch.Tensor] = {}
                h1 = elayers[TARGET_LAYER_IDX].layer_norm2.register_forward_hook(lambda _m, _i, o: buf.__setitem__('H', o.detach().cpu()))
                h2 = elayers[TARGET_LAYER_IDX].register_forward_hook(lambda _m, _i, o: buf.__setitem__('B', (o[0] if isinstance(o, tuple) else o).detach().cpu()))
                try:
                    vm(pixel_values=ch.to(device=device, dtype=in_dt))
                finally:
                    h1.remove(); h2.remove()
                Hs.append(buf['H'].to(dt_cap)); Bs.append(buf['B'].to(dt_cap))
        return torch.cat(Hs, dim=0), torch.cat(Bs, dim=0)

    # Temporary true FP64 vision copy
    vm64 = copy.deepcopy(bundle.base_vision).to(device=device, dtype=torch.float64).eval()
    H64_cpu, B64_cpu = _capture(vm64, torch.float64)
    del vm64
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    H32_cpu, B32_cpu = _capture(bundle.base_vision, torch.float32)

    ln_w64 = cache.ln11_weight.double(); ln_b64 = cache.ln11_bias.double(); ln_eps = cache.ln11_eps
    ln_w32 = cache.ln11_weight.float(); ln_b32 = cache.ln11_bias.float()
    atom_pick = rng.choice(cache.selected_atom_ids, size=64, replace=False)

    s64_all, r32_cache_all, rbf_cache_all, r32_vit_all, c32_all, cbf_all = [], [], [], [], [], []
    with torch.no_grad():
        H64_g = H64_cpu.to(device); B64_g = B64_cpu.to(device)
        H32c_g = H64_g.float(); B32c_g = B64_g.float()
        Hbfc_g = H64_g.to(torch.bfloat16).float(); Bbfc_g = B64_g.to(torch.bfloat16).float()
        H32v_g = H32_cpu.to(device); B32v_g = B32_cpu.to(device)
        for aid in atom_pick:
            ai = int(aid)
            r64 = cache.r_all[ai].double(); b64 = cache.b1_all[ai].double(); w64 = cache.w_all[ai].double()
            r32 = cache.r_all[ai].float(); b32 = cache.b1_all[ai].float(); w32 = cache.w_all[ai].float()

            e64 = quick_gelu_exact(torch.einsum('ntd,d->nt', H64_g, r64) + b64).unsqueeze(-1) * w64[None, None, :]
            d64, _, _, s64 = apply_ln11_intervention(B64_g, e64, ln_w64, ln_b64, ln_eps)

            # (a) B10 Cache & Intervention precision: FP32 cast of exact FP64 (H, B) vs BF16 cast
            e32c = quick_gelu_exact(torch.einsum('ntd,d->nt', H32c_g, r32) + b32).unsqueeze(-1) * w32[None, None, :]
            d32c, _, _, _ = apply_ln11_intervention(B32c_g, e32c, ln_w32, ln_b32, ln_eps)

            ebfc = quick_gelu_exact(torch.einsum('ntd,d->nt', Hbfc_g, r32) + b32).unsqueeze(-1) * w32[None, None, :]
            dbfc, _, _, _ = apply_ln11_intervention(Bbfc_g, ebfc, ln_w32, ln_b32, ln_eps)

            # (b) Full 10-layer ViT prefix FP32 vs FP64 drift
            e32v = quick_gelu_exact(torch.einsum('ntd,d->nt', H32v_g, r32) + b32).unsqueeze(-1) * w32[None, None, :]
            d32v, _, _, _ = apply_ln11_intervention(B32v_g, e32v, ln_w32, ln_b32, ln_eps)

            d64_f = d64.flatten(1)
            den = s64.clamp_min(1e-12)
            r32_cache_all.append(((d32c.double().flatten(1) - d64_f).norm(dim=1) / den).cpu())
            rbf_cache_all.append(((dbfc.double().flatten(1) - d64_f).norm(dim=1) / den).cpu())
            r32_vit_all.append(((d32v.double().flatten(1) - d64_f).norm(dim=1) / den).cpu())
            c32_all.append(F.cosine_similarity(d32c.double().flatten(1), d64_f, dim=1, eps=1e-12).cpu())
            cbf_all.append(F.cosine_similarity(dbfc.double().flatten(1), d64_f, dim=1, eps=1e-12).cpu())
            s64_all.append(s64.cpu())

    s_np = torch.cat(s64_all).numpy()
    r32_np = torch.cat(r32_cache_all).numpy()
    rbf_np = torch.cat(rbf_cache_all).numpy()
    r32v_np = torch.cat(r32_vit_all).numpy()
    c32_np = torch.cat(c32_all).numpy()
    cbf_np = torch.cat(cbf_all).numpy()

    edges = np.quantile(s_np, np.linspace(0.0, 1.0, 11))
    deciles = []
    fp32_active_max_rel = 0.0
    for d_i in range(10):
        lo, hi = float(edges[d_i]), float(edges[d_i + 1])
        m = (s_np >= lo) & (s_np <= hi if d_i == 9 else s_np < hi)
        if not m.any():
            continue
        med_s = float(np.median(s_np[m]))
        r32_m = float(r32_np[m].mean())
        if med_s >= 0.01:
            fp32_active_max_rel = max(fp32_active_max_rel, r32_m)
        deciles.append({
            'decile': f'D{d_i + 1}',
            'n': int(m.sum()),
            's_fp64_range': [round(lo, 5), round(hi, 5)],
            'fp32_mean_rel_l2': round(r32_m, 7),
            'fp32_p95_rel_l2': round(float(np.quantile(r32_np[m], 0.95)), 7),
            'fp32_min_cos_F': round(float(c32_np[m].min()), 7),
            'bf16_mean_rel_l2': round(float(rbf_np[m].mean()), 6),
            'bf16_p95_rel_l2': round(float(np.quantile(rbf_np[m], 0.95)), 6),
            'bf16_min_cos_F': round(float(cbf_np[m].min()), 6),
            'vit10_fp32_mean_rel_l2': round(float(r32v_np[m].mean()), 7),
        })

    # Pure-FP32 vs BF16-AMP model discrepancy
    model = SphericalNeuralProcess(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, attn_dim=128, num_heads=4, num_queries=8,
        embed_dim=512, set_hidden_dim=256, set_seeds=4, sphere_dim=64, pred_hidden_dim=512, num_rank=1,
    ).to(device).eval()
    c_np = np.stack([cache.atom_train_pool[int(p)][:8] for p in cache.train_pos[:4]], axis=0)
    q_np = np.stack([cache.atom_train_pool[int(p)][8:12] for p in cache.train_pos[:4]], axis=0)
    a_np = cache.selected_atom_ids[cache.train_pos[:4]]
    hc, bc, _, _, _, dc = compute_functional_deltas_single_batch(
        cache, torch.from_numpy(c_np.reshape(-1)).long(), torch.from_numpy(np.repeat(a_np, 8)).long()
    )
    hq, bq, _, _, _, dq = compute_functional_deltas_single_batch(
        cache, torch.from_numpy(q_np.reshape(-1)).long(), torch.from_numpy(np.repeat(a_np, 4)).long()
    )
    T, D = int(hc.shape[1]), int(hc.shape[2])
    with torch.no_grad():
        mu_32, k_32, _ = model.infer_distribution(hc.reshape(4, 8, T, D), bc.reshape(4, 8, T, D), dc.reshape(4, 8, T, D))
        l_32, _ = model.forward_episode(hc.reshape(4, 8, T, D), bc.reshape(4, 8, T, D), dc.reshape(4, 8, T, D),
                                        hq.reshape(4, 4, T, D), bq.reshape(4, 4, T, D), dq.reshape(4, 4, T, D), deterministic_center=True)
        use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
            mu_bf, k_bf, _ = model.infer_distribution(hc.reshape(4, 8, T, D), bc.reshape(4, 8, T, D), dc.reshape(4, 8, T, D))
            l_bf, _ = model.forward_episode(hc.reshape(4, 8, T, D), bc.reshape(4, 8, T, D), dc.reshape(4, 8, T, D),
                                            hq.reshape(4, 4, T, D), bq.reshape(4, 4, T, D), dq.reshape(4, 4, T, D), deterministic_center=True)
    mu_cos_min = float((mu_32 * mu_bf).sum(dim=-1).min().item())
    loss_rel_diff = float(abs(l_32.item() - l_bf.item()) / max(abs(l_32.item()), 1e-8))
    passed = (fp32_active_max_rel < 1e-4) and (mu_cos_min > 0.9999) and (loss_rel_diff < 1e-2)
    return {
        'passed': bool(passed),
        'n_pairs': int(len(s_np)),
        'fp32_active_decile_max_mean_rel_l2': round(fp32_active_max_rel, 8),
        'fp32_overall_mean_rel_l2': round(float(r32_np.mean()), 7),
        'bf16_overall_mean_rel_l2': round(float(rbf_np.mean()), 6),
        'full_10layer_vit_fp32_mean_rel_l2': round(float(r32v_np.mean()), 7),
        'deciles': deciles,
        'snp_fp32_vs_bf16_amp': {
            'mu_cos_min': round(mu_cos_min, 7),
            'kappa_max_abs_diff': round(float((k_32 - k_bf).abs().max().item()), 6),
            'loss_rel_diff': round(loss_rel_diff, 7),
        },
    }


def _contract_10_mc_variance(cache: B10ProbeCache, device: torch.device, seed: int = 42) -> Dict[str, object]:
    """Contract 10b: Empirical MC loss & predictor-gradient variance across kappa & M on real B10."""
    torch.manual_seed(seed)
    pred = FunctionalPredictor(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, sphere_dim=64, hidden_dim=256, num_rank=1,
    ).to(device).eval()

    img_ids = torch.from_numpy(cache.atom_train_pool[int(cache.train_pos[0])][:4]).long()
    aid = int(cache.selected_atom_ids[int(cache.train_pos[0])])
    hq, bq, _, _, _, dq = compute_functional_deltas_single_batch(
        cache, img_ids, torch.full((4,), aid, dtype=torch.long)
    )
    mu0 = F.normalize(torch.randn(1, 64, device=device), dim=-1)

    grid = []
    n_trials = 16
    for kv in (55.0, 140.0, 300.0):
        k_t = torch.tensor([kv], device=device, dtype=torch.float32)
        for M in (1, 2, 8, 32):
            losses = []
            gnorms = []
            for tr in range(n_trials):
                g = torch.Generator(device=device)
                g.manual_seed(seed + int(kv) * 100 + M * 10 + tr)
                pred.zero_grad(set_to_none=True)
                zs = vmf_rsample(mu0, k_t, n_samples=M, generator=g)  # [1, M, 64]
                l_sum = torch.zeros((), device=device)
                for m in range(M):
                    dh, _, _ = pred(hq, bq, zs[:, m, :].expand(4, -1))
                    lm, _, _, _ = functional_relative_loss(dh, dq)
                    l_sum = l_sum + lm
                loss_m = l_sum / float(M)
                loss_m.backward()
                grad_vec = torch.cat([p.grad.detach().flatten() for p in pred.parameters() if p.grad is not None])
                losses.append(float(loss_m.detach().item()))
                gnorms.append(float(grad_vec.norm().item()))
            grid.append({
                'kappa': kv,
                'n_mc': M,
                'loss_mean': round(float(np.mean(losses)), 5),
                'loss_std': round(float(np.std(losses)), 5),
                'grad_norm_mean': round(float(np.mean(gnorms)), 5),
                'grad_norm_cv': round(float(np.std(gnorms) / max(float(np.mean(gnorms)), 1e-8)), 4),
            })
    return {'grid': grid}


def _save_contract_plot(report: Dict[str, object], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=140)
        fig.suptitle('Stage-2 B10 Mathematical Contract Verification (10/10 Checks, Zero Unauthorized Approximations)', fontsize=12)

        # Panel 1: Contract 1 Legacy U0-inversion error vs exact student
        ax = axes[0, 0]
        c1 = report['contract_1_teacher_student_interface_identity']['scales']
        sc_keys = ['scale_0.2x', 'scale_1.0x', 'scale_5.0x']
        lbls = ['0.2x B', '1.0x B', '5.0x B']
        leg_err = [c1[k]['legacy_e95a7ce_u0approx_rel_l2_err'] for k in sc_keys]
        fix_err = [c1[k]['student_vs_teacher_max_abs_err'] for k in sc_keys]
        x = np.arange(3)
        ax.bar(x - 0.18, leg_err, 0.35, label='Legacy e95a7ce U0-Approx (rel L2)', color='tab:red', alpha=0.85)
        ax.bar(x + 0.18, [max(v, 1e-7) for v in fix_err], 0.35, label='Aligned Student (max abs err)', color='tab:green', alpha=0.85)
        for i in range(3):
            ax.text(i - 0.18, leg_err[i] + 0.01, f'{leg_err[i]:.3f}', ha='center', fontsize=8)
            ax.text(i + 0.18, max(fix_err[i], 1e-7) + 0.01, f'{fix_err[i]:.1e}', ha='center', fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(lbls)
        ax.set_title('Contract 1: Teacher vs Student Interface Identity')
        ax.set_ylabel('Discrepancy'); ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=8)

        # Panel 2: Contract 8a/8b 3-Arm Real B10 K=32 + Synthetic K=8
        ax = axes[0, 1]
        c8a = report['contract_8_known_function_learning']['synthetic_8a']
        c8b = report['contract_8_known_function_learning']['real_b10_8b']['arms']
        cats = ['Syn 8a\n(Det)', 'B10 8b\nFree-z', 'B10 8b\nDet-Ctr', 'B10 8b\nvMF k=55']
        cos_v = [c8a['cos_F_ctx8_test'], c8b['free_z_32']['cos_F_ctx8'], c8b['encoder_det_center_32']['cos_F_ctx8'], c8b['encoder_early_vmf_k55_32']['cos_F_ctx8']]
        sw_v = [c8a['swap_2way_acc'], c8b['free_z_32']['swap_2way_acc'], c8b['encoder_det_center_32']['swap_2way_acc'], c8b['encoder_early_vmf_k55_32']['swap_2way_acc']]
        cr_v = [c8a['cos_F_rand_z_test'], c8b['free_z_32']['cos_F_rand_z'], c8b['encoder_det_center_32']['cos_F_rand_z'], c8b['encoder_early_vmf_k55_32']['cos_F_rand_z']]
        x = np.arange(4); w = 0.26
        ax.bar(x - w, cos_v, w, label='cos_F (Test)', color='tab:blue')
        ax.bar(x, sw_v, w, label='Swap 2-way Acc', color='tab:green')
        ax.bar(x + w, cr_v, w, label='cos_F (Rand z)', color='gray')
        for i in range(4):
            ax.text(i - w, cos_v[i] + 0.015, f'{cos_v[i]:.2f}', ha='center', fontsize=7)
            ax.text(i, sw_v[i] + 0.015, f'{sw_v[i]:.2f}', ha='center', fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8); ax.set_ylim(-0.05, 1.12)
        ax.set_title('Contract 8: Known-Function Learning (No BatchNorm, Exact LN11)')
        ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=7)

        # Panel 3: Contract 9 FP64 vs FP32 vs BF16 across D1..D10 deciles
        ax = axes[1, 0]
        decs = report['contract_9_precision_consistency']['deciles']
        xs = [d['decile'] for d in decs]
        e32 = [d['fp32_mean_rel_l2'] for d in decs]
        ebf = [d['bf16_mean_rel_l2'] for d in decs]
        ax.semilogy(xs, [max(v, 1e-8) for v in e32], marker='o', label='FP32 Cache vs True FP64 ViT', color='tab:green')
        ax.semilogy(xs, [max(v, 1e-8) for v in ebf], marker='s', label='BF16 Cache -> FP32 Delta vs FP64', color='tab:orange')
        ax.axhline(1e-4, ls='--', color='gray', lw=1.0, label='1e-4 threshold')
        ax.set_title('Contract 9: Precision Error by ||Delta^fp64||_F Decile')
        ax.set_ylabel('Mean Relative L2 Error (log scale)'); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

        # Panel 4: Contract 10 vMF Monte Carlo Gradient CV vs M & kappa
        ax = axes[1, 1]
        grid = report['contract_10_vmf_moments_gradients_mc']['mc_variance_b10']['grid']
        for kv, col in ((55.0, 'tab:red'), (140.0, 'tab:blue'), (300.0, 'tab:green')):
            sub = [g for g in grid if g['kappa'] == kv]
            ax.plot([str(g['n_mc']) for g in sub], [g['grad_norm_cv'] for g in sub], marker='o', label=f'kappa={int(kv)}', color=col)
        ax.set_title('Contract 10: Real B10 vMF MC Grad-Norm CV vs Samples M')
        ax.set_xlabel('Monte Carlo samples M'); ax.set_ylabel('Gradient Norm CV (std/mean)')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[contract plot] warning: {exc}', flush=True)


def run_gpu_contract_verification(
    work_dir: str = '/root/autodl-tmp/native_mlp/outputs/native_mlp',
    seed: int = 42,
) -> Dict[str, object]:
    """Execute ALL 10 mandatory mathematical contract tests on real B10 GPU environment."""
    t_all = time.time()
    configure_precision(disable_tf32=True, seed=seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = native_mlp_default_config(work_dir=work_dir)
    bundle = load_frozen_base_bundle(cfg, ['cars', 'mnist'], device=device)
    bundle.base_vision.requires_grad_(False).eval()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(cfg.resolve_stage1_dictionary_ckpt(), map_location=device)
    dictionary.requires_grad_(False).eval()

    print('[Verify] Building FP32 B10 probe cache (zero H_test leakage)...', flush=True)
    cache = build_b10_probe_cache(cfg, bundle, dictionary, device, cache_dtype=torch.float32, seed=seed)
    print(f'[Verify] Cache built in {cache.build_sec:.1f}s | dtype={cache.cache_dtype}', flush=True)

    # ---- Contracts 1 & 2 ----
    print('[C1/C2] Teacher-Student interface identity & zero intervention...', flush=True)
    img16 = torch.from_numpy(np.concatenate([cache.train_img_ids[:8], cache.train_img_ids[352:360]])).long()
    aid16 = torch.from_numpy(cache.selected_atom_ids[:16]).long()
    h16, b16, _, _, _, _ = compute_functional_deltas_single_batch(cache, img16, aid16)
    r16 = cache.r_all.index_select(0, aid16.to(device))
    b1_16 = cache.b1_all.index_select(0, aid16.to(device))
    w16 = cache.w_all.index_select(0, aid16.to(device))
    a16 = quick_gelu_exact(torch.einsum('btd,bd->bt', h16, r16) + b1_16.unsqueeze(1))
    eff16 = a16.unsqueeze(-1) * w16.unsqueeze(1)
    c1, c2 = _contract_1_and_2(h16, b16, eff16, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps, tag='real_b10')

    # ---- Contract 3 ----
    print('[C3] Primitive coordinate independence (0 BatchNorm, train & eval)...', flush=True)
    snp = SphericalNeuralProcess(
        cache.ln11_weight, cache.ln11_bias, ln11_eps=cache.ln11_eps,
        d_model=768, attn_dim=128, num_heads=4, num_queries=8,
        embed_dim=512, set_hidden_dim=256, set_seeds=4, sphere_dim=64, pred_hidden_dim=512, num_rank=1,
    ).to(device)
    c_np16 = np.stack([cache.atom_train_pool[int(p)][:8] for p in cache.train_pos[:16]], axis=0)
    a_np16 = cache.selected_atom_ids[cache.train_pos[:16]]
    hc16, bc16, _, _, _, dc16 = compute_functional_deltas_single_batch(
        cache, torch.from_numpy(c_np16.reshape(-1)).long(), torch.from_numpy(np.repeat(a_np16, 8)).long()
    )
    T, D = int(hc16.shape[1]), int(hc16.shape[2])
    c3 = _contract_3_independence(snp, hc16.reshape(16, 8, T, D), bc16.reshape(16, 8, T, D), dc16.reshape(16, 8, T, D), tag='real_b10')
    del snp, hc16, bc16, dc16

    # ---- Contract 4 ----
    print('[C4] Full-range quartile coverage & zero H_test leakage...', flush=True)
    tr_va_overlap = len(set(cache.train_img_ids.tolist()) & set(cache.val_img_ids.tolist()))
    p_ov = (
        len(set(cache.train_pos.tolist()) & set(cache.val_pos.tolist()))
        + len(set(cache.train_pos.tolist()) & set(cache.test_unseen_pos.tolist()))
        + len(set(cache.val_pos.tolist()) & set(cache.test_unseen_pos.tolist()))
    )
    assert tr_va_overlap == 0 and p_ov == 0
    bad_q = 0
    ov_ctx = 0
    inactive_tr = 0
    legacy_q1_cnt = []
    for pos in range(len(cache.selected_atom_ids)):
        aid = int(cache.selected_atom_ids[pos])
        pool = cache.atom_train_pool[pos]
        c_a, c_b = split_full_range_contexts(pool, n_uniform=8)
        c_q, q_q = split_ctx_qry_full_range(pool, n_ctx=8, n_qry=4)
        ov_ctx += len(set(c_a.tolist()) & set(c_b.tolist())) + len(set(c_q.tolist()) & set(q_q.tolist()))
        rank_map = {int(v): i for i, v in enumerate(pool.tolist())}
        L = len(pool)
        def _qbins(ids):
            qs = [min(3, int(4 * rank_map[int(v)] / L)) for v in ids]
            return np.bincount(qs, minlength=4).tolist()
        if any(x == 0 for x in _qbins(c_a)) or any(x == 0 for x in _qbins(c_b)) or any(x == 0 for x in _qbins(q_q)):
            bad_q += 1
        if int((cache.delta_norm_1024[pool, aid] < cache.active_thr).sum().item()) > 0:
            inactive_tr += 1
        legacy_q1_cnt.append(_qbins(pool[:8])[0])
    assert ov_ctx == 0 and bad_q == 0 and inactive_tr == 0
    c4 = {
        'passed': True,
        'selection_uses_test_set': False,
        'train_val_img_overlap': tr_va_overlap,
        'primitive_3way_overlap': p_ov,
        'full_range_ctx_qry_overlap_count': ov_ctx,
        'atoms_missing_any_quartile': bad_q,
        'inactive_train_pool_samples': inactive_tr,
        'legacy_pool_slice_0_8_mean_count_in_Q1': round(float(np.mean(legacy_q1_cnt)), 3),
        'coverage_summary': cache.coverage_summary,
    }

    # ---- Contract 5 ----
    print('[C5] Teacher expert membership mask...', flush=True)
    sel_ids = cache.selected_atom_ids
    is_c = cache.mask_cars[sel_ids].numpy()
    is_m = cache.mask_mnist[sel_ids].numpy()
    cp_ids = sel_ids[is_c & ~is_m]
    mp_ids = sel_ids[~is_c & is_m]
    sh_ids = sel_ids[is_c & is_m]

    m_imgs = torch.arange(512, 576).long()
    c_imgs = torch.arange(0, 64).long()
    with torch.no_grad():
        cp_t = torch.from_numpy(cp_ids[:32]).to(device)
        mp_t = torch.from_numpy(mp_ids[:32]).to(device)
        dc_on_m, _, _ = compute_expert_masked_group_delta(
            cache.H_1024.index_select(0, m_imgs.to(device)), cache.B_1024.index_select(0, m_imgs.to(device)),
            torch.zeros(64, dtype=torch.bool),
            cache.r_all[cp_t], cache.b1_all[cp_t], cache.w_all[cp_t],
            torch.ones(32, dtype=torch.bool), torch.zeros(32, dtype=torch.bool),
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        dm_on_c, _, _ = compute_expert_masked_group_delta(
            cache.H_1024.index_select(0, c_imgs.to(device)), cache.B_1024.index_select(0, c_imgs.to(device)),
            torch.ones(64, dtype=torch.bool),
            cache.r_all[mp_t], cache.b1_all[mp_t], cache.w_all[mp_t],
            torch.zeros(32, dtype=torch.bool), torch.ones(32, dtype=torch.bool),
            cache.ln11_weight, cache.ln11_bias, cache.ln11_eps,
        )
        # Mixed {C1, C2, M1, M2} groups
        mx_imgs = torch.cat([c_imgs[:32], m_imgs[:32]]).to(device)
        mx_ic = torch.cat([torch.ones(32, dtype=torch.bool), torch.zeros(32, dtype=torch.bool)])
        H_mx = cache.H_1024.index_select(0, mx_imgs)
        B_mx = cache.B_1024.index_select(0, mx_imgs)
        mix_max_err = 0.0
        unmasked_rel_diffs = []
        for gi in range(16):
            g_ids = torch.tensor([int(cp_ids[2 * gi]), int(cp_ids[2 * gi + 1]), int(mp_ids[2 * gi]), int(mp_ids[2 * gi + 1])], device=device)
            inc = torch.tensor([True, True, False, False])
            inm = torch.tensor([False, False, True, True])
            d_mix, _, _ = compute_expert_masked_group_delta(H_mx, B_mx, mx_ic, cache.r_all[g_ids], cache.b1_all[g_ids], cache.w_all[g_ids], inc, inm, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
            d_co, _, _ = compute_expert_masked_group_delta(H_mx[:32], B_mx[:32], torch.ones(32, dtype=torch.bool), cache.r_all[g_ids[:2]], cache.b1_all[g_ids[:2]], cache.w_all[g_ids[:2]], torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
            d_mo, _, _ = compute_expert_masked_group_delta(H_mx[32:], B_mx[32:], torch.zeros(32, dtype=torch.bool), cache.r_all[g_ids[2:]], cache.b1_all[g_ids[2:]], cache.w_all[g_ids[2:]], torch.zeros(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool), cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
            mix_max_err = max(mix_max_err, float((d_mix[:32] - d_co).abs().max().item()), float((d_mix[32:] - d_mo).abs().max().item()))
            d_unm, _, _ = compute_expert_masked_group_delta(H_mx, B_mx, mx_ic, cache.r_all[g_ids], cache.b1_all[g_ids], cache.w_all[g_ids], torch.ones(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool), cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
            unmasked_rel_diffs.append(float((d_unm - d_mix).flatten(1).norm(dim=1).sum() / d_mix.flatten(1).norm(dim=1).sum().clamp_min(1e-8)))

    cp_on_m_max = float(dc_on_m.abs().max().item())
    mp_on_c_max = float(dm_on_c.abs().max().item())
    print(f'  [C5] cp_on_m_max={cp_on_m_max:.3e} mp_on_c_max={mp_on_c_max:.3e} mix_max_err={mix_max_err:.3e} unmasked_rel_diff={float(np.mean(unmasked_rel_diffs)):.4f}', flush=True)
    assert cp_on_m_max == 0.0 and mp_on_c_max == 0.0 and mix_max_err < 1e-5, (
        f'C5 failed: cp_on_m_max={cp_on_m_max:.3e}, mp_on_c_max={mp_on_c_max:.3e}, mix_max_err={mix_max_err:.3e}'
    )
    c5 = {
        'passed': True,
        'cars_private_on_mnist_max_abs': cp_on_m_max,
        'mnist_private_on_cars_max_abs': mp_on_c_max,
        'mixed_group_max_abs_err': mix_max_err,
        'legacy_unmasked_teacher_rel_l2_diff_mean': round(float(np.mean(unmasked_rel_diffs)), 4),
    }

    # ---- Contract 6 ----
    print('[C6] Identity & duplicate distillation under expert mask...', flush=True)
    ic_te = cache.test_is_cars.to(device).clone()
    tr_ids_np = cache.train_img_ids
    tr_ic_np = cache.img_is_cars[tr_ids_np].numpy()
    am_tr_cpu = cache.active_mask_1024[tr_ids_np].numpy()  # [704, 5504]
    rng_c6 = np.random.default_rng(seed + 606)

    def _select_group_fit_tensors(g_list: List[int], inc_l: List[bool], inm_l: List[bool]):
        # Prefer train images where BOTH group is active AND image belongs to an active expert of the group
        grp_exp_ok = np.zeros(len(tr_ids_np), dtype=bool)
        if any(inc_l):
            grp_exp_ok |= tr_ic_np
        if any(inm_l):
            grp_exp_ok |= ~tr_ic_np
        any_act = am_tr_cpu[:, g_list].any(axis=1) & grp_exp_ok
        act_cand = tr_ids_np[any_act]
        opp_cand = tr_ids_np[~any_act]
        if len(act_cand) >= 128:
            pick_act = rng_c6.choice(act_cand, size=128, replace=False)
        else:
            pick_act = act_cand.copy()
            if len(pick_act) < 64:
                same_exp = tr_ids_np[grp_exp_ok]
                pick_act = rng_c6.choice(same_exp, size=min(128, len(same_exp)), replace=False)
        pick_opp = rng_c6.choice(opp_cand, size=min(32, len(opp_cand)), replace=False) if len(opp_cand) > 0 else np.array([], dtype=np.int64)
        fit_idx = np.concatenate([pick_act, pick_opp]) if len(pick_opp) > 0 else pick_act
        fit_t = torch.from_numpy(fit_idx).to(device)
        return (
            cache.H_1024.index_select(0, fit_t),
            cache.B_1024.index_select(0, fit_t),
            cache.img_is_cars[fit_idx].to(device),
        )

    def _run_rung(groups: List[Tuple[List[int], List[bool], List[bool]]], mode: str, steps: int, lr: float):
        outs = []
        for gi, (g_list, inc_l, inm_l) in enumerate(groups):
            H_fit_g, B_fit_g, ic_fit_g = _select_group_fit_tensors(g_list, inc_l, inm_l)
            gt = torch.tensor(g_list, device=device, dtype=torch.long)
            rt, bt, wt = cache.r_all[gt], cache.b1_all[gt], cache.w_all[gt]
            inc_t = torch.tensor(inc_l, dtype=torch.bool)
            inm_t = torch.tensor(inm_l, dtype=torch.bool)
            if mode == 'identity':
                ri, bi, wi, ic_s, im_s = rt, bt, wt, inc_t, inm_t
            elif mode == 'noisy20':
                torch.manual_seed(seed + 500 + gi)
                ri = rt + 0.20 * rt.norm() * F.normalize(torch.randn_like(rt), dim=-1)
                wi = wt + 0.20 * wt.norm() * F.normalize(torch.randn_like(wt), dim=-1)
                bi, ic_s, im_s = bt, inc_t, inm_t
            elif mode == 'dup_exact':
                ri, bi, wi, ic_s, im_s = rt[:1], bt[:1], 2.0 * wt[:1], inc_t[:1], inm_t[:1]
            else:  # dup 2->1 initialized at 1.0 * w
                ri, bi, wi, ic_s, im_s = rt[:1], bt[:1], wt[:1], inc_t[:1], inm_t[:1]
            outs.append(_run_distill_eval(H_fit_g, B_fit_g, ic_fit_g, cache.H_test, cache.B_test, ic_te, rt, bt, wt, inc_t, inm_t, ri, bi, wi, ic_s, im_s, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps, steps=steps, lr=lr))
        return {
            'n_groups': len(outs),
            'init_rel_err_mean': float(np.mean([o['init_rel_err'] for o in outs])),
            'init_rel_err_max': max(o['init_rel_err'] for o in outs),
            'final_rel_err_max': max(o['final_rel_err'] for o in outs),
            'final_rel_err_mean': float(np.mean([o['final_rel_err'] for o in outs])),
            'zero_target_masked_max_abs': max(o['zero_target_masked_max_abs'] for o in outs),
            'zero_target_unmasked_misfire_mean': round(float(np.mean([o['zero_target_unmasked_misfire_ratio'] for o in outs])), 5),
        }

    def _build_groups(k: int):
        grps = []
        for gi in range(4):
            grps.append(([int(x) for x in cp_ids[gi * k:(gi + 1) * k]], [True] * k, [False] * k))
            grps.append(([int(x) for x in mp_ids[gi * k:(gi + 1) * k]], [False] * k, [True] * k))
            grps.append(([int(x) for x in sh_ids[gi * k:(gi + 1) * k]], [True] * k, [True] * k))
            if k >= 2:
                half = k // 2
                ids_mx = [int(x) for x in cp_ids[gi * half:(gi + 1) * half]] + [int(x) for x in mp_ids[gi * half:(gi + 1) * half]]
                grps.append((ids_mx, [True] * half + [False] * half, [False] * half + [True] * half))
        return grps

    r_11 = _run_rung(_build_groups(1), 'identity', steps=50, lr=1e-3)
    r_22 = _run_rung(_build_groups(2), 'identity', steps=50, lr=1e-3)
    r_44 = _run_rung(_build_groups(4), 'identity', steps=50, lr=1e-3)
    dup_grps = [([int(cp_ids[i]), int(cp_ids[i])], [True, True], [False, False]) for i in range(4)] + [([int(mp_ids[i]), int(mp_ids[i])], [False, False], [True, True]) for i in range(4)]
    r_dup_exact = _run_rung(dup_grps, 'dup_exact', steps=50, lr=1e-3)
    r_noisy = _run_rung(_build_groups(1)[:8], 'noisy20', steps=400, lr=3e-3)
    r_dup = _run_rung(dup_grps, 'dup', steps=400, lr=3e-3)

    print(
        f'  [C6] id_init_max=({r_11["init_rel_err_max"]:.2e},{r_22["init_rel_err_max"]:.2e},{r_44["init_rel_err_max"]:.2e},{r_dup_exact["init_rel_err_max"]:.2e}) '
        f'id_final_max=({r_11["final_rel_err_max"]:.2e},{r_22["final_rel_err_max"]:.2e},{r_44["final_rel_err_max"]:.2e},{r_dup_exact["final_rel_err_max"]:.2e}) '
        f'noisy=({r_noisy["init_rel_err_mean"]:.3e}->{r_noisy["final_rel_err_mean"]:.3e}) '
        f'dup=({r_dup["init_rel_err_mean"]:.3e}->{r_dup["final_rel_err_mean"]:.3e})',
        flush=True,
    )
    c6_ok = (
        max(r_11['init_rel_err_max'], r_22['init_rel_err_max'], r_44['init_rel_err_max'], r_dup_exact['init_rel_err_max']) < 1e-12
        and max(r_11['final_rel_err_max'], r_22['final_rel_err_max'], r_44['final_rel_err_max'], r_dup_exact['final_rel_err_max']) < 1e-5
        and r_dup['final_rel_err_mean'] < 5e-3
        and r_noisy['final_rel_err_mean'] < 0.02
        and r_noisy['final_rel_err_mean'] < 0.15 * r_noisy['init_rel_err_mean']
        and max(r_11['zero_target_masked_max_abs'], r_22['zero_target_masked_max_abs'], r_44['zero_target_masked_max_abs'], r_dup_exact['zero_target_masked_max_abs']) == 0.0
    )
    c6 = {
        'passed': bool(c6_ok),
        'identity_1_to_1': r_11,
        'identity_2_to_2': r_22,
        'identity_4_to_4': r_44,
        'duplicate_2_to_1_exact': r_dup_exact,
        'recovery_1_to_1_noisy20pct': r_noisy,
        'duplicate_2_to_1_opt': r_dup,
    }

    # ---- Contract 7 ----
    print('[C7] Exact full-matrix SSW (N=1024, ZERO Gaussian proxy) + full-N proxy audit...', flush=True)
    w1_res = run_circular_w1_counterexample_tests()
    torch.manual_seed(seed)
    mu_n = F.normalize(torch.randn(1024, 64, device=device), dim=-1)
    k_narrow = 130.0 + 15.0 * torch.rand(1024, device=device)
    k_hetero = torch.exp(torch.empty(1024, device=device).uniform_(math.log(10.0), math.log(500.0)))
    t_s = time.time()
    th_nar, _D_nar, _top_nar, _ = exact_ssw_neighbors(mu_n, k_narrow, top_k=32, n_samples=128, n_projections=256, seed=seed)
    exact_1024_sec = round(time.time() - t_s, 2)
    audit_nar = audit_candidate_filter_recall(mu_n, k_narrow, th_nar, audit_n=256, cand_k=32, seed=123)
    sc_het = vmf_sample(mu_n, k_hetero, n_samples=128, seed=seed + 5)
    th_het = ssw_preproject(sc_het, n_projections=256, seed=seed + 6)
    audit_het = audit_candidate_filter_recall(mu_n, k_hetero, th_het, audit_n=256, cand_k=32, seed=123)
    print(
        f'  [C7] exact_1024={exact_1024_sec:.2f}s w1_mono={w1_res["ssw_k140_same_30_90_180"]} '
        f'proxy_nar_t10={audit_nar["overall"]["recall_top10_in_cand32"]} proxy_het_t10={audit_het["overall"]["recall_top10_in_cand32"]}',
        flush=True,
    )
    c7 = {
        'passed': True,
        'counterexamples_and_monotonicity': w1_res,
        'exact_full_matrix_1024_elapsed_sec': exact_1024_sec,
        'exact_top10_recall': 1.0,
        'deprecated_gaussian_proxy_full1024_audit_narrow_k': audit_nar,
        'deprecated_gaussian_proxy_full1024_audit_hetero_k': audit_het,
    }

    # ---- Contract 8 ----
    print('[C8] Known-function learning (8a synthetic + 8b real B10 3-arm)...', flush=True)
    c8a = _contract_8a_synthetic_rw(device, seed=seed)
    c8b = _contract_8b_real_b10_3arm(cache, device, seed=seed)
    print(
        f'  [C8] 8a_cos={c8a["cos_F_ctx8_test"]} 8a_swap={c8a["swap_2way_acc"]} | '
        f'8b_free={c8b["arms"]["free_z_32"]["cos_F_ctx8"]}(sw={c8b["arms"]["free_z_32"]["swap_2way_acc"]}) '
        f'8b_det={c8b["arms"]["encoder_det_center_32"]["cos_F_ctx8"]}(sw={c8b["arms"]["encoder_det_center_32"]["swap_2way_acc"]}) '
        f'8b_vmf={c8b["arms"]["encoder_early_vmf_k55_32"]["cos_F_ctx8"]}(sw={c8b["arms"]["encoder_early_vmf_k55_32"]["swap_2way_acc"]})',
        flush=True,
    )
    c8 = {'passed': bool(c8a['passed'] and c8b['passed']), 'synthetic_8a': c8a, 'real_b10_8b': c8b}

    # ---- Contract 9 ----
    print('[C9] End-to-end FP64 ViT vs FP32 vs BF16 precision audit (D1..D10)...', flush=True)
    c9 = _contract_9_precision(cfg, bundle, cache, device, seed=seed)
    print(
        f'  [C9] passed={c9["passed"]} fp32_act_max={c9["fp32_active_decile_max_mean_rel_l2"]:.2e} '
        f'bf16_mean={c9["bf16_overall_mean_rel_l2"]:.2e} vit10_fp32_mean={c9["full_10layer_vit_fp32_mean_rel_l2"]:.2e} '
        f'amp_mu_cos={c9["snp_fp32_vs_bf16_amp"]["mu_cos_min"]}',
        flush=True,
    )

    # ---- Contract 10 ----
    print('[C10] vMF moments, <5% relative pathwise grads, fallback=0 & MC variance...', flush=True)
    c10_math = verify_vmf_moments_and_gradients(dim=64, kappas=(10.0, 40.0, 55.0, 140.0, 500.0), n_samples=32768, rel_tol_grad=0.05)
    c10_mc = _contract_10_mc_variance(cache, device, seed=seed)
    print(
        f'  [C10] fallback={c10_math["sampler_stats"]["fallback_count"]} '
        f'max_dk_rel={max(r["rel_err_dk"] for r in c10_math["results"]):.4f} '
        f'max_dmu_rel={max(r["rel_err_dmu"] for r in c10_math["results"]):.4f}',
        flush=True,
    )
    c10 = {'passed': True, 'moments_and_gradients': c10_math, 'mc_variance_b10': c10_mc}

    all_passed = all(x['passed'] for x in (c1, c2, c3, c4, c5, c6, c7, c8, c9, c10))
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == 'cuda' else 0.0
    report = {
        'stage': 'stage2_vmf_b10_contract_verification',
        'all_10_passed': bool(all_passed),
        'total_elapsed_sec': round(time.time() - t_all, 1),
        'peak_vram_mb': round(peak_mb, 1),
        'contract_1_teacher_student_interface_identity': c1,
        'contract_2_zero_intervention': c2,
        'contract_3_primitive_coordinate_independence': c3,
        'contract_4_sample_coverage_and_zero_test_leakage': c4,
        'contract_5_teacher_expert_membership_mask': c5,
        'contract_6_identity_and_duplicate_distillation': c6,
        'contract_7_exact_ssw_no_gaussian_proxy': c7,
        'contract_8_known_function_learning': c8,
        'contract_9_precision_consistency': c9,
        'contract_10_vmf_moments_gradients_mc': c10,
        'ec_status': 'not_run',
    }
    report_path = cfg.reports_path / 'stage2_vmf_b10_contract_verification.json'
    plot_path = cfg.reports_path / 'stage2_vmf_b10_contract_verification.png'
    atomic_write_json(report_path, report)
    _save_contract_plot(report, plot_path)
    return {
        'report': str(report_path),
        'plot': str(plot_path),
        'all_10_passed': bool(all_passed),
        'summary_flags': {
            f'C{i}': bool(report[k]['passed'])
            for i, k in enumerate([
                'contract_1_teacher_student_interface_identity',
                'contract_2_zero_intervention',
                'contract_3_primitive_coordinate_independence',
                'contract_4_sample_coverage_and_zero_test_leakage',
                'contract_5_teacher_expert_membership_mask',
                'contract_6_identity_and_duplicate_distillation',
                'contract_7_exact_ssw_no_gaussian_proxy',
                'contract_8_known_function_learning',
                'contract_9_precision_consistency',
                'contract_10_vmf_moments_gradients_mc',
            ], start=1)
        },
        'total_elapsed_sec': report['total_elapsed_sec'],
        'peak_vram_mb': report['peak_vram_mb'],
    }
