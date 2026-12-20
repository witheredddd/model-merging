"""Stage 0 — 12-Layer Sparsity, Global Richness I(X;U), and Combinatorial Structure (`stage0_diagnosis/analyze_sparsity.py`).

Analyzes extracted B1..B12 response tensors across three dimensions:
1. Individual Sparsity: Patch-token, CLS-token, and Whole-image K_90, N_eff, zero_response_fraction,
   and cumulative sorted energy curves.
2. Global Richness: N_local = exp(E_x H(p(x))), N_global = exp(H(E_x p(x))), and mutual information
   I(X; U) = log(N_global / N_local).
3. Combinatorial Regularity:
   - Split-half Top-16 within-layer co-activation neighbor reproducibility vs. random baseline;
   - Same-class vs. same-task-diff-class vs. cross-task image response profile cosine similarity;
   - 11 adjacent-layer (B_l -> B_{l+1}) Ridge Regression R^2 and mean-centered cosine with BOTH
     `within_class_shuffle` and `global_shuffle` controls.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn.functional as F

from ..common.native_ops import (
    atomic_write_json,
    entropy_effective_count,
    summarize_energy_sparsity,
)
from ..config import UnifiedExperimentConfig, layer_label


def _cumulative_energy_curve(energy_rows: torch.Tensor) -> Dict[str, float]:
    ks = (16, 32, 64, 128, 256, 512, 1024, 2048, 3072)
    e = energy_rows.double().clamp_min(0.0)
    tot = e.sum(dim=-1, keepdim=True)
    nz = tot.squeeze(-1) > 1e-30
    if not bool(nz.any()):
        return {f"top_{k}": 0.0 for k in ks}
    e_nz = e[nz]
    sorted_e, _ = torch.sort(e_nz, dim=-1, descending=True)
    csum = torch.cumsum(sorted_e, dim=-1) / sorted_e.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    width = int(sorted_e.shape[-1])
    return {f"top_{k}": round(float(csum[:, min(k, width) - 1].mean().item()), 5) for k in ks}


def _local_vs_global_richness(energy_rows: torch.Tensor) -> Dict[str, float]:
    e = energy_rows.double().clamp_min(0.0)
    tot = e.sum(dim=-1, keepdim=True)
    nz = tot.squeeze(-1) > 1e-30
    if not bool(nz.any()):
        return {"n_local": 0.0, "n_global": 0.0, "mi_nats": 0.0, "mi_bits": 0.0}
    e_nz = e[nz]
    p_x = e_nz / e_nz.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    log_p = torch.where(p_x > 1e-30, torch.log(p_x.clamp_min(1e-30)), torch.zeros_like(p_x))
    mean_h_local = float((-(p_x * log_p).sum(dim=-1)).mean().item())
    n_local = math.exp(mean_h_local)

    p_bar = p_x.mean(dim=0, keepdim=True)
    n_global = float(entropy_effective_count(p_bar).item())
    mi_nats = max(math.log(max(n_global, 1e-30)) - mean_h_local, 0.0)
    return {
        "n_local": round(n_local, 2),
        "n_global": round(n_global, 2),
        "global_to_local_ratio": round(n_global / max(n_local, 1e-12), 3),
        "mi_nats": round(mi_nats, 5),
        "mi_bits": round(mi_nats / math.log(2.0), 5),
    }


def _split_half_top16_reproducibility(sqrt_e: torch.Tensor, top_k: int = 16) -> Dict[str, float]:
    """Splits images into two disjoint halves and measures Top-16 co-activation neighbor overlap."""
    n_img, width = int(sqrt_e.shape[0]), int(sqrt_e.shape[1])
    if n_img < 8:
        return {"split_half_top16_overlap": 0.0, "random_baseline_overlap": round(top_k / max(width - 1, 1), 5)}
    mid = n_img // 2

    def _corr_top_neighbors(mat: torch.Tensor) -> torch.Tensor:
        centered = mat.float() - mat.float().mean(dim=0, keepdim=True)
        normed = F.normalize(centered, p=2, dim=0)
        corr = normed.t() @ normed  # [3072, 3072]
        corr.fill_diagonal_(-2.0)
        return torch.topk(corr, k=top_k, dim=-1, largest=True).indices  # [3072, 16]

    nn_a = _corr_top_neighbors(sqrt_e[:mid]).numpy()
    nn_b = _corr_top_neighbors(sqrt_e[mid : 2 * mid]).numpy()
    overlaps = [len(set(nn_a[i].tolist()).intersection(set(nn_b[i].tolist()))) / float(top_k) for i in range(width)]
    return {
        "split_half_top16_overlap": round(float(np.mean(overlaps)), 5),
        "random_baseline_overlap": round(float(top_k) / float(max(width - 1, 1)), 5),
    }


def _image_pair_similarity(
    energy_same_task: torch.Tensor,
    labels_same_task: torch.Tensor,
    cross_task_energy_list: List[torch.Tensor],
    seed: int = 42,
) -> Dict[str, float]:
    p_same = F.normalize(torch.sqrt(energy_same_task.float().clamp_min(0.0)), p=2, dim=-1)
    n = int(p_same.shape[0])
    sim = p_same @ p_same.t()
    iu, ju = torch.triu_indices(n, n, offset=1)
    same_cls = labels_same_task[iu] == labels_same_task[ju]
    diff_cls = ~same_cls

    same_cls_cos = float(sim[iu[same_cls], ju[same_cls]].mean().item()) if bool(same_cls.any()) else 0.0
    diff_cls_cos = float(sim[iu[diff_cls], ju[diff_cls]].mean().item()) if bool(diff_cls.any()) else 0.0

    cross_vals = []
    for c_e in cross_task_energy_list:
        p_cross = F.normalize(torch.sqrt(c_e.float().clamp_min(0.0)), p=2, dim=-1)
        cross_vals.append(float((p_same[:128] @ p_cross[:128].t()).mean().item()))

    return {
        "same_task_same_class_cos": round(same_cls_cos, 5),
        "same_task_diff_class_cos": round(diff_cls_cos, 5),
        "cross_task_fixed_weights_cos": round(float(np.mean(cross_vals)), 5) if cross_vals else None,
    }


def _ridge_adjacent_layer_predictability(
    x_prev: np.ndarray,
    y_next: np.ndarray,
    labels: np.ndarray,
    ridge_alpha: float = 10.0,
    pca_rank: int = 64,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Fits Ridge Regression l -> l+1 on 80% train images and evaluates on 20% held-out images
    under `true`, `within_class_shuffle`, and `global_shuffle` controls.
    """
    n = x_prev.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_trn = max(int(round(0.8 * n)), 4)
    trn_idx, tst_idx = perm[:n_trn], perm[n_trn:]
    if len(tst_idx) < 4:
        return {}

    x_mean = x_prev[trn_idx].mean(axis=0, keepdims=True)
    xc_trn = x_prev[trn_idx] - x_mean
    xc_tst = x_prev[tst_idx] - x_mean
    u_svd, s_svd, vt_svd = np.linalg.svd(xc_trn, full_matrices=False)
    r_eff = min(pca_rank, vt_svd.shape[0])
    basis = vt_svd[:r_eff].T  # [3072, r_eff]
    z_trn = xc_trn @ basis
    z_tst = xc_tst @ basis

    def _fit_and_eval(y_target: np.ndarray) -> Dict[str, float]:
        y_trn = y_target[trn_idx]
        y_tst = y_target[tst_idx]
        y_mean = y_trn.mean(axis=0, keepdims=True)
        yc_trn = y_trn - y_mean
        yc_tst = y_tst - y_mean

        gram = z_trn.T @ z_trn + ridge_alpha * np.eye(r_eff, dtype=np.float64)
        w_reg = np.linalg.solve(gram, z_trn.T @ yc_trn)
        yc_pred = z_tst @ w_reg

        err_sq = float(np.sum((yc_tst - yc_pred) ** 2))
        tot_sq = max(float(np.sum(yc_tst ** 2)), 1e-15)
        var_weighted_r2 = 1.0 - (err_sq / tot_sq)

        num = np.sum(yc_pred * yc_tst, axis=-1)
        den = np.maximum(np.linalg.norm(yc_pred, axis=-1) * np.linalg.norm(yc_tst, axis=-1), 1e-15)
        mc_cos = float(np.mean(num / den))
        return {
            "variance_weighted_r2": round(var_weighted_r2, 5),
            "mean_centered_cosine": round(mc_cos, 5),
        }

    # Build within-class shuffled Y and global shuffled Y
    y_within = y_next.copy()
    for cls_v in np.unique(labels):
        cls_pos = np.nonzero(labels == cls_v)[0]
        if len(cls_pos) > 1:
            y_within[cls_pos] = y_next[rng.permutation(cls_pos)]
    y_global = y_next[rng.permutation(n)]

    return {
        "true": _fit_and_eval(y_next),
        "within_class_shuffle": _fit_and_eval(y_within),
        "global_shuffle": _fit_and_eval(y_global),
    }


def run_analyze_sparsity(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Computes full 12-layer Stage 0 sparsity, richness, and combinatorial metrics."""
    cache_dir = cfg.work_path / "stage0_caches"
    summary: Dict[str, Any] = {"tasks": {}}

    for task in cfg.stage0.tasks:
        cross_pt = cache_dir / f"{task}_cross_task_probe_responses.pt"
        cross_packs = torch.load(cross_pt, map_location="cpu", weights_only=False) if cross_pt.exists() else {}

        task_res: Dict[str, Any] = {}
        for traj in cfg.stage0.trajectories:
            pt_file = cache_dir / f"{task}_{traj}_12layer_responses.pt"
            if not pt_file.exists():
                raise FileNotFoundError(f"Missing extracted Stage 0 cache {pt_file}; run `--step extract` first.")
            pack = torch.load(pt_file, map_location="cpu", weights_only=False)
            labels_t: torch.Tensor = pack["labels"]
            labels_np = labels_t.numpy()

            traj_out: Dict[str, Any] = {
                "non_mlp_identical_check": pack.get("non_mlp_identical_check", {}),
                "param_modification_stats": pack.get("param_modification_stats", {}),
                "observables": {},
            }

            for obs in cfg.stage0.observables:
                whole_e = pack["whole_image_energy"][obs]  # [12, N_img, 3072]
                cls_e = pack["cls_token_energy"][obs]      # [12, N_img, 3072]
                patch_sum = pack["patch_token_sparsity"][obs]

                per_layer_obs: Dict[str, Any] = {}
                for ell in range(cfg.num_layers):
                    lbl = layer_label(ell)
                    w_l = whole_e[ell]
                    c_l = cls_e[ell]
                    sqrt_w = torch.sqrt(w_l.float().clamp_min(0.0))

                    cross_list = []
                    if traj == "expert" and obs in ("native_contrib", "ft_mod"):
                        key_c = f"whole_image_{obs}"
                        cross_list = [cp[key_c][ell] for cp in cross_packs.values() if key_c in cp]

                    per_layer_obs[lbl] = {
                        "patch_token_sparsity": patch_sum[lbl],
                        "cls_token_sparsity": summarize_energy_sparsity(c_l),
                        "whole_image_sparsity": summarize_energy_sparsity(w_l),
                        "whole_image_cumulative_energy": _cumulative_energy_curve(w_l),
                        "local_vs_global_richness": _local_vs_global_richness(w_l),
                        "coactivation_reproducibility": _split_half_top16_reproducibility(sqrt_w),
                        "image_pair_profile_similarity": _image_pair_similarity(w_l, labels_t, cross_list, seed=ell + 1),
                    }

                # 11 adjacent-layer Ridge predictability pairs (B1->B2 ... B11->B12)
                adjacent_ridge: Dict[str, Any] = {}
                if obs in ("native_contrib", "ft_mod"):
                    for ell in range(cfg.num_layers - 1):
                        pair_key = f"{layer_label(ell)}->{layer_label(ell + 1)}"
                        x_np = np.sqrt(np.maximum(whole_e[ell].double().numpy(), 0.0))
                        y_np = np.sqrt(np.maximum(whole_e[ell + 1].double().numpy(), 0.0))
                        adjacent_ridge[pair_key] = _ridge_adjacent_layer_predictability(
                            x_np, y_np, labels_np, seed=cfg.stage0.seed + ell
                        )

                traj_out["observables"][obs] = {
                    "per_layer": per_layer_obs,
                    "adjacent_layer_ridge_11pairs": adjacent_ridge,
                }
            task_res[traj] = traj_out
        summary["tasks"][task] = task_res

    out_json = cfg.reports_path / "stage0_12layer_sparsity_and_structure.json"
    atomic_write_json(out_json, summary)
    return {"analysis_json": str(out_json), "tasks_analyzed": list(summary["tasks"].keys())}
