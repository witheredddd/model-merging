"""Stage III B5 Multi-Expert Function-Preserving Nonlinear Sparse Neuron Recovery Benchmark.

Benchmarks 7 methods (A, B, C1/C2, D RegMean, E ZipIt!, F1 Sparse Recovery, F2 G1/G2-Guided Sparse
Recovery, G0/G 6144 Upper Bounds) across all 3 pairs at B5 (`(Cars, DTD)`, `(MNIST, Cars)`,
`(MNIST, DTD)`), plus a K-budget sparsity capacity curve at K in {1536, 2048, 2560, 3072}, under
strict 4-way split isolation and zero access to `test_dataset` (`test_dataset_loads == 0`).
"""
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_pre_ec.provenance_v82 import (
    check_disk_budget,
    compute_transitive_stage_provenance,
    verify_four_way_split_isolation,
)
from stage2_slim.sparse_native_solver import get_ls2_vec
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    load_experts,
    load_v71_probe,
)
from stage2_v83 import B512_CACHE_DIR, V83_CACHE_DIR
from stage2_v84 import V84_ARTIFACTS_DIR
from stage2_v84.step1_v84_region_decoder_train import manifold_dist_matrix
from stage3_b5_sparse_recovery import (
    REPORTS_DIR,
    TARGET_BLOCK_NAME,
    TARGET_CLIP_BLOCK_IDX,
    TARGET_GLOB_L,
)

TASK_PAIRS = ((1, 2), (0, 1), (0, 2))  # (Cars, DTD), (MNIST, Cars), (MNIST, DTD)
BUDGET_CURVE_PAIR = (1, 2)             # (Cars, DTD)
BUDGET_CURVE_KS = (1536, 2048, 2560, 3072)


# ---------------------------------------------------------------------------
# Fast Chunked B5 Execution & Split Data Preparation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_b5_mlp_phys(
    h_cpu_or_gpu: torch.Tensor,
    gelu_fn: nn.Module,
    ls2: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2_raw: torch.Tensor,
    b2_raw: torch.Tensor,
    chunk_tok: int = 8192,
) -> torch.Tensor:
    """Evaluate exact B5 physical MLP output `ls2 * (W2_raw @ QuickGELU(W1 h + b1) + b2_raw)` on GPU."""
    n = int(h_cpu_or_gpu.shape[0])
    out = torch.empty((n, 768), device=h_cpu_or_gpu.device, dtype=torch.float32)
    W1_g = W1.to(DEVICE).float()
    b1_g = b1.to(DEVICE).float()
    W2_g = W2_raw.to(DEVICE).float()
    b2_g = b2_raw.to(DEVICE).float()
    ls2_g = ls2.to(DEVICE).float()
    for p0 in range(0, n, chunk_tok):
        p1 = min(n, p0 + chunk_tok)
        h_b = h_cpu_or_gpu[p0:p1].to(DEVICE).float()
        y = F.linear(gelu_fn(F.linear(h_b, W1_g, b1_g)), W2_g, b2_g) * ls2_g
        out[p0:p1] = y.to(out.dtype)
    return out


@torch.no_grad()
def prepare_b5_split_data(wrapper: sup.FrozenCLIPMLPWrapper, probe: dict, probes: dict, experts: dict) -> dict:
    """Compute exact full-197-token B5 inputs (`h_ln2`), `x_mid` (for audit3_int), and native targets."""
    v = wrapper.visual
    b_clip = wrapper.block_indices[TARGET_GLOB_L]
    assert int(b_clip) == TARGET_CLIP_BLOCK_IDX, f"Expected CLIP block 4 for B5, got {b_clip}"
    blk4 = v.transformer.resblocks[b_clip]
    ls2 = get_ls2_vec(blk4, DEVICE)
    ls2_inv = torch.where(ls2.abs() > 1e-6, 1.0 / ls2, torch.zeros_like(ls2))

    mlp = blk4.mlp
    W1_0 = mlp.c_fc.weight.detach().float().to(DEVICE)
    b1_0 = mlp.c_fc.bias.detach().float().to(DEVICE)
    W2_0 = mlp.c_proj.weight.detach().float().to(DEVICE)
    b2_0 = mlp.c_proj.bias.detach().float().to(DEVICE)

    dW1, db1 = experts["dW1"], experts["db1"]
    dW2, db2 = experts["dW2"], experts["db2"]

    expert_params = {}
    for t_idx in range(3):
        expert_params[t_idx] = {
            "W1": (W1_0 + dW1[t_idx, TARGET_GLOB_L].float().to(DEVICE)).contiguous(),
            "b1": (b1_0 + db1[t_idx, TARGET_GLOB_L].float().to(DEVICE)).contiguous(),
            "W2": (W2_0 + dW2[t_idx, TARGET_GLOB_L].float().to(DEVICE)).contiguous(),
            "b2": (b2_0 + db2[t_idx, TARGET_GLOB_L].float().to(DEVICE)).contiguous(),
        }

    # Verify Base CLIP vs Expert delta equality on a tiny slice
    base_params = {"W1": W1_0, "b1": b1_0, "W2": W2_0, "b2": b2_0}

    split_data: Dict[str, dict] = {}
    for sname in ("train_fp_a", "train_fp_b", "val_b_fp", "audit3_int"):
        meta = probes["splits"][sname]
        gidx = meta["global_indices"]
        tids = meta["task_ids"]
        lbls = meta["labels"]
        per_task = {}
        for t_idx in range(3):
            sel = torch.where(tids == t_idx)[0]
            gi_t = gidx[sel]
            lbl_t = lbls[sel].clone()
            n_img = int(gi_t.numel())
            x_mid_all = torch.empty((197, n_img, 768), dtype=torch.float32)
            h_all = torch.empty((n_img, 197, 768), dtype=torch.float32)
            for p0 in range(0, n_img, 64):
                p1 = min(n_img, p0 + 64)
                xb = probe["hb4"][:, gi_t[p0:p1]].to(DEVICE).float()
                xm = xb + blk4.ls_1(blk4.attention(blk4.ln_1(xb)))
                hl = blk4.ln_2(xm)
                x_mid_all[:, p0:p1] = xm.cpu()
                h_all[p0:p1] = hl.permute(1, 0, 2).cpu()
            h_flat = h_all.reshape(-1, 768).contiguous()
            y_exp = eval_b5_mlp_phys(
                h_flat, mlp.gelu, ls2,
                expert_params[t_idx]["W1"], expert_params[t_idx]["b1"],
                expert_params[t_idx]["W2"], expert_params[t_idx]["b2"],
            ).cpu()
            entry = {"h": h_flat, "y_exp": y_exp, "n_img": n_img, "labels": lbl_t}
            if sname == "audit3_int":
                y_base = eval_b5_mlp_phys(
                    h_flat, mlp.gelu, ls2, W1_0, b1_0, W2_0, b2_0,
                ).cpu()
                entry["y_base"] = y_base
                entry["x_mid"] = x_mid_all
            per_task[t_idx] = entry
        split_data[sname] = per_task

    # Merge train_fp_a + train_fp_b into train_fit
    train_fit = {}
    for t_idx in range(3):
        train_fit[t_idx] = {
            "h": torch.cat([split_data["train_fp_a"][t_idx]["h"], split_data["train_fp_b"][t_idx]["h"]], dim=0).contiguous(),
            "y_exp": torch.cat([split_data["train_fp_a"][t_idx]["y_exp"], split_data["train_fp_b"][t_idx]["y_exp"]], dim=0).contiguous(),
            "n_img": split_data["train_fp_a"][t_idx]["n_img"] + split_data["train_fp_b"][t_idx]["n_img"],
        }

    return {
        "blk4": blk4,
        "gelu": mlp.gelu,
        "ls2": ls2,
        "ls2_inv": ls2_inv,
        "base_params": base_params,
        "expert_params": expert_params,
        "splits": {
            "train_fit": train_fit,
            "val_b_fp": split_data["val_b_fp"],
            "audit3_int": split_data["audit3_int"],
        },
    }


@torch.no_grad()
def evaluate_mlp_mse_on_split(
    split_dict: dict,
    tA: int,
    tB: int,
    b5_ctx: dict,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2_raw: torch.Tensor,
    b2_raw: torch.Tensor,
) -> float:
    """Balanced MSE across task A & B tokens in physical ls2 output space."""
    gelu_fn = b5_ctx["gelu"]
    ls2 = b5_ctx["ls2"]
    mses = []
    for t_idx in (tA, tB):
        h_t = split_dict[t_idx]["h"]
        y_t = split_dict[t_idx]["y_exp"]
        n = int(h_t.shape[0])
        sse = 0.0
        W1_g, b1_g = W1.to(DEVICE).float(), b1.to(DEVICE).float()
        W2_g, b2_g = W2_raw.to(DEVICE).float(), b2_raw.to(DEVICE).float()
        for p0 in range(0, n, 8192):
            p1 = min(n, p0 + 8192)
            hb = h_t[p0:p1].to(DEVICE).float()
            yb = y_t[p0:p1].to(DEVICE).float()
            yp = F.linear(gelu_fn(F.linear(hb, W1_g, b1_g)), W2_g, b2_g) * ls2
            sse += float((yp - yb).square().sum().item())
        mses.append(sse / float(n * 768))
    return 0.5 * (mses[0] + mses[1])


# ---------------------------------------------------------------------------
# Baseline Mergers: Task Arithmetic, RegMean, ZipIt!
# ---------------------------------------------------------------------------

def make_task_arithmetic(tA: int, tB: int, alpha: float, b5_ctx: dict, experts: dict) -> dict:
    bp = b5_ctx["base_params"]
    dW1, db1 = experts["dW1"], experts["db1"]
    dW2, db2 = experts["dW2"], experts["db2"]
    return {
        "W1": (bp["W1"] + alpha * (dW1[tA, TARGET_GLOB_L].to(DEVICE) + dW1[tB, TARGET_GLOB_L].to(DEVICE))).float(),
        "b1": (bp["b1"] + alpha * (db1[tA, TARGET_GLOB_L].to(DEVICE) + db1[tB, TARGET_GLOB_L].to(DEVICE))).float(),
        "W2": (bp["W2"] + alpha * (dW2[tA, TARGET_GLOB_L].to(DEVICE) + dW2[tB, TARGET_GLOB_L].to(DEVICE))).float(),
        "b2": (bp["b2"] + alpha * (db2[tA, TARGET_GLOB_L].to(DEVICE) + db2[tB, TARGET_GLOB_L].to(DEVICE))).float(),
        "n_active": 3072,
        "origin_counts": {"from_A": None, "from_B": None, "from_midpoint": 0},
    }


@torch.no_grad()
def fit_regmean(tA: int, tB: int, b5_ctx: dict) -> Tuple[dict, float]:
    """Jin et al. (ICLR 2023) closed-form linear RegMean on c_fc & c_proj with tuned shrinkage."""
    gelu_fn = b5_ctx["gelu"]
    epA, epB = b5_ctx["expert_params"][tA], b5_ctx["expert_params"][tB]
    tr = b5_ctx["splits"]["train_fit"]
    val = b5_ctx["splits"]["val_b_fp"]

    # Accumulate FP64 augmented input Grams G1_t (769x769) and G2_t (3073x3073)
    def _gram_aug(t_idx: int, ep: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h_all = tr[t_idx]["h"]
        n = int(h_all.shape[0])
        W1, b1 = ep["W1"], ep["b1"]
        g1 = torch.zeros((769, 769), device=DEVICE, dtype=torch.float64)
        g2 = torch.zeros((3073, 3073), device=DEVICE, dtype=torch.float64)
        for p0 in range(0, n, 4096):
            p1 = min(n, p0 + 4096)
            hb = h_all[p0:p1].to(DEVICE).float()
            ones = torch.ones((p1 - p0, 1), device=DEVICE, dtype=torch.float32)
            h_aug = torch.cat([hb, ones], dim=1).double()
            g1.add_(h_aug.T @ h_aug)
            z = gelu_fn(F.linear(hb, W1, b1))
            z_aug = torch.cat([z, ones], dim=1).double()
            g2.add_(z_aug.T @ z_aug)
        return g1 / float(n), g2 / float(n)

    g1_A, g2_A = _gram_aug(tA, epA)
    g1_B, g2_B = _gram_aug(tB, epB)

    W1_A_aug = torch.cat([epA["W1"], epA["b1"][:, None]], dim=1).double().T  # [769, 3072]
    W1_B_aug = torch.cat([epB["W1"], epB["b1"][:, None]], dim=1).double().T
    W2_A_aug = torch.cat([epA["W2"], epA["b2"][:, None]], dim=1).double().T  # [3073, 768]
    W2_B_aug = torch.cat([epB["W2"], epB["b2"][:, None]], dim=1).double().T

    def _shrink(G: torch.Tensor, alpha_rm: float) -> torch.Tensor:
        d = torch.diag(torch.diag(G))
        return alpha_rm * G + (1.0 - alpha_rm) * d

    best_alpha, best_mse, best_cand = 1.0, float("inf"), None
    for alpha_rm in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
        g1A_s, g1B_s = _shrink(g1_A, alpha_rm), _shrink(g1_B, alpha_rm)
        g2A_s, g2B_s = _shrink(g2_A, alpha_rm), _shrink(g2_B, alpha_rm)

        G1_sum = g1A_s + g1B_s + 1e-6 * torch.eye(769, device=DEVICE, dtype=torch.float64)
        R1_sum = g1A_s @ W1_A_aug + g1B_s @ W1_B_aug
        W1_aug_sol = torch.linalg.solve(G1_sum, R1_sum).float().T  # [3072, 769]

        G2_sum = g2A_s + g2B_s + 1e-6 * torch.eye(3073, device=DEVICE, dtype=torch.float64)
        R2_sum = g2A_s @ W2_A_aug + g2B_s @ W2_B_aug
        W2_aug_sol = torch.linalg.solve(G2_sum, R2_sum).float().T  # [768, 3073]

        cand = {
            "W1": W1_aug_sol[:, :768].contiguous(),
            "b1": W1_aug_sol[:, 768].contiguous(),
            "W2": W2_aug_sol[:, :3072].contiguous(),
            "b2": W2_aug_sol[:, 3072].contiguous(),
            "n_active": 3072,
            "origin_counts": {"from_A": None, "from_B": None, "from_midpoint": 0},
        }
        mse = evaluate_mlp_mse_on_split(val, tA, tB, b5_ctx, cand["W1"], cand["b1"], cand["W2"], cand["b2"])
        if mse < best_mse:
            best_mse, best_alpha, best_cand = mse, alpha_rm, cand

    return best_cand, best_alpha


@torch.no_grad()
def _zipit_merge_from_corr(
    corr_np: np.ndarray,
    W1_A: torch.Tensor,
    b1_A: torch.Tensor,
    W2_A: torch.Tensor,
    b2_A: torch.Tensor,
    W1_B: torch.Tensor,
    b1_B: torch.Tensor,
    W2_B: torch.Tensor,
    b2_B: torch.Tensor,
    beta_zip: float,
) -> dict:
    """Greedy agglomerative ZipIt! merge from 6144 -> 3072 clusters on correlation matrix `corr_np`."""
    # Upper-triangle edges sorted descending by beta_zip-weighted score
    # Cross-model pairs (i < 3072, j >= 3072) weight = 1.0 (+1e-9 tiebreak for exact self-merge).
    # Intra-model pairs (same side) weight = beta_zip.
    n = 6144
    score = corr_np.copy()
    np.fill_diagonal(score, -1e9)
    if beta_zip <= 0.0:
        score[:3072, :3072] = -1e9
        score[3072:, 3072:] = -1e9
    else:
        score[:3072, :3072] *= beta_zip
        score[3072:, 3072:] *= beta_zip
    # Tiny cross-model tiebreak so exact W0 + W0 strictly matches (i, 3072+i) first
    score[:3072, 3072:] += 1e-7

    iu, ju = np.triu_indices(n, k=1)
    edge_scores = score[iu, ju]
    # Filter impossible intra-edges when beta_zip == 0, keep top edges by argsort
    valid = edge_scores > -1e8
    iu_v, ju_v, sc_v = iu[valid], ju[valid], edge_scores[valid]
    order = np.argsort(-sc_v, kind="mergesort")

    # Standard disjoint pairwise matching / agglomerative union up to 3072 merges?
    # Note: ZipIt! greedy matching merges pairs of unmatched units; if beta_zip > 0 allows chains
    # or only pairwise disjoint matching? Agglomerative union-find stops when n_clusters == 3072!
    parent = list(range(n))
    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_clusters = n
    # For single-level ZipIt! greedy matching, first prefer unmerged units, or general union-find to 3072 clusters.
    # For self-merge (W0 + W0), the first 3072 edges are literally (i, 3072+i) at score 1.0 + 1e-7!
    for idx in order:
        if n_clusters <= 3072:
            break
        u_root = _find(int(iu_v[idx]))
        v_root = _find(int(ju_v[idx]))
        if u_root != v_root:
            if u_root < v_root:
                parent[v_root] = u_root
            else:
                parent[u_root] = v_root
            n_clusters -= 1

    clusters: Dict[int, List[int]] = {}
    for m in range(n):
        r = _find(m)
        clusters.setdefault(r, []).append(m)
    assert len(clusters) == 3072, f"Expected 3072 clusters in ZipIt!, got {len(clusters)}"

    W1_cat = torch.cat([W1_A, W1_B], dim=0)
    b1_cat = torch.cat([b1_A, b1_B], dim=0)
    W2_cat = torch.cat([W2_A, W2_B], dim=1)

    W1_new = torch.empty((3072, 768), device=DEVICE, dtype=torch.float32)
    b1_new = torch.empty((3072,), device=DEVICE, dtype=torch.float32)
    W2_new = torch.empty((768, 3072), device=DEVICE, dtype=torch.float32)

    n_both, n_onlyA, n_onlyB = 0, 0, 0
    for c_idx, members in enumerate(clusters.values()):
        idx_t = torch.tensor(members, device=DEVICE, dtype=torch.long)
        W1_new[c_idx] = W1_cat[idx_t].mean(dim=0)
        b1_new[c_idx] = b1_cat[idx_t].mean()
        memA = [m for m in members if m < 3072]
        memB = [m for m in members if m >= 3072]
        wA = W2_cat[:, memA].sum(dim=1) if memA else None
        wB = W2_cat[:, memB].sum(dim=1) if memB else None
        if wA is not None and wB is not None:
            W2_new[:, c_idx] = 0.5 * (wA + wB)
            n_both += 1
        elif wA is not None:
            W2_new[:, c_idx] = wA
            n_onlyA += 1
        else:
            W2_new[:, c_idx] = wB
            n_onlyB += 1

    b2_new = 0.5 * (b2_A + b2_B)
    return {
        "W1": W1_new, "b1": b1_new, "W2": W2_new, "b2": b2_new,
        "n_active": 3072,
        "origin_counts": {"shared_clusters": n_both, "onlyA_clusters": n_onlyA, "onlyB_clusters": n_onlyB},
    }


@torch.no_grad()
def compute_6144_activation_corr(
    W1_cand: torch.Tensor,
    b1_cand: torch.Tensor,
    h_A: torch.Tensor,
    h_B: torch.Tensor,
    gelu_fn: nn.Module,
) -> torch.Tensor:
    """Compute exact balanced [M, M] Pearson correlation matrix on GPU in FP64 accumulation."""
    M = int(W1_cand.shape[0])
    W1_g, b1_g = W1_cand.to(DEVICE).float(), b1_cand.to(DEVICE).float()
    nA, nB = int(h_A.shape[0]), int(h_B.shape[0])

    s1 = torch.zeros((M,), device=DEVICE, dtype=torch.float64)
    s2 = torch.zeros((M, M), device=DEVICE, dtype=torch.float64)

    for h_t, w_t in ((h_A, 0.5 / float(nA)), (h_B, 0.5 / float(nB))):
        n_t = int(h_t.shape[0])
        for p0 in range(0, n_t, 4096):
            p1 = min(n_t, p0 + 4096)
            phi = gelu_fn(F.linear(h_t[p0:p1].to(DEVICE).float(), W1_g, b1_g))
            s1.add_(phi.sum(dim=0, dtype=torch.float64) * w_t)
            s2.add_((phi.T @ phi).double() * w_t)

    cov = s2 - torch.outer(s1, s1)
    diag_cov = torch.diag(cov)
    live = diag_cov > 1e-11
    std = torch.sqrt(diag_cov.clamp_min(1e-11))
    corr = cov / (std[:, None] * std[None, :])
    if not bool(live.all()):
        wb = torch.cat([W1_g, b1_g[:, None]], dim=1)
        wb_n = F.normalize(wb, dim=1)
        cos_param = (wb_n @ wb_n.T).double()
        dead = ~live
        dead_2d = dead[:, None] | dead[None, :]
        corr = torch.where(dead_2d, cos_param, corr)
    corr.fill_diagonal_(1.0)
    return corr.clamp(-1.0, 1.0).float().cpu()


@torch.no_grad()
def fit_zipit(tA: int, tB: int, b5_ctx: dict) -> Tuple[dict, float, dict]:
    """Stoica et al. (ICLR 2024) ZipIt! neuron merge with W0 + W0 self-merge invariance test."""
    epA, epB = b5_ctx["expert_params"][tA], b5_ctx["expert_params"][tB]
    tr = b5_ctx["splits"]["train_fit"]
    val = b5_ctx["splits"]["val_b_fp"]
    gelu_fn = b5_ctx["gelu"]

    # Mandatory self-merge invariance check on first pair: W_A + W_A -> W_A
    corr_self = compute_6144_activation_corr(
        torch.cat([epA["W1"], epA["W1"]], dim=0),
        torch.cat([epA["b1"], epA["b1"]], dim=0),
        tr[tA]["h"], tr[tA]["h"], gelu_fn,
    ).numpy()
    self_m = _zipit_merge_from_corr(
        corr_self,
        epA["W1"], epA["b1"], epA["W2"], epA["b2"],
        epA["W1"], epA["b1"], epA["W2"], epA["b2"],
        beta_zip=1.0,
    )
    # Match cluster order invariance: evaluate functional & direct index-by-index Frobenius error vs epA
    h_val = val[tA]["h"][:4096].to(DEVICE).float()
    y_ref = b5_ctx["ls2"] * F.linear(gelu_fn(F.linear(h_val, epA["W1"], epA["b1"])), epA["W2"], epA["b2"])
    y_slf = b5_ctx["ls2"] * F.linear(gelu_fn(F.linear(h_val, self_m["W1"], self_m["b1"])), self_m["W2"], self_m["b2"])
    self_out_err = float((y_ref - y_slf).abs().max().item())
    max_w_diff = max(
        float((epA["W1"] - self_m["W1"]).abs().max().item()),
        float((epA["b1"] - self_m["b1"]).abs().max().item()),
        float((epA["W2"] - self_m["W2"]).abs().max().item()),
        float((epA["b2"] - self_m["b2"]).abs().max().item()),
    )
    assert max_w_diff < 1e-5 and self_out_err < 1e-5, (
        f"ZipIt self-merge invariance failed: max_w_diff={max_w_diff}, self_out_err={self_out_err}"
    )

    corr_ab = compute_6144_activation_corr(
        torch.cat([epA["W1"], epB["W1"]], dim=0),
        torch.cat([epA["b1"], epB["b1"]], dim=0),
        tr[tA]["h"], tr[tB]["h"], gelu_fn,
    ).numpy()

    best_beta, best_mse, best_cand = 0.0, float("inf"), None
    for beta_zip in (0.0, 0.25, 0.5, 1.0):
        cand = _zipit_merge_from_corr(
            corr_ab,
            epA["W1"], epA["b1"], epA["W2"], epA["b2"],
            epB["W1"], epB["b1"], epB["W2"], epB["b2"],
            beta_zip=beta_zip,
        )
        mse = evaluate_mlp_mse_on_split(val, tA, tB, b5_ctx, cand["W1"], cand["b1"], cand["W2"], cand["b2"])
        if mse < best_mse:
            best_mse, best_beta, best_cand = mse, beta_zip, cand

    self_check = {"self_merge_max_weight_diff": max_w_diff, "self_merge_max_out_diff": self_out_err, "passed": True}
    return best_cand, best_beta, self_check


# ---------------------------------------------------------------------------
# Methods F1 & F2: Centered FP64 Gram + FISTA Group-Lasso + Refit + Stage 2 Polish
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_centered_fp64_gram(
    W1_cand: torch.Tensor,
    b1_cand: torch.Tensor,
    tA: int,
    tB: int,
    b5_ctx: dict,
) -> dict:
    """Build exact pooled-mean-centered FP64 Gram G and target R for balanced (tA, tB)."""
    gelu_fn = b5_ctx["gelu"]
    tr = b5_ctx["splits"]["train_fit"]
    M = int(W1_cand.shape[0])
    W1_g, b1_g = W1_cand.to(DEVICE).float(), b1_cand.to(DEVICE).float()

    hA, yA = tr[tA]["h"], tr[tA]["y_exp"]
    hB, yB = tr[tB]["h"], tr[tB]["y_exp"]
    nA, nB = int(hA.shape[0]), int(hB.shape[0])

    # Pass 1: Pooled balanced mean (mu_phi, mu_y)
    sum_phi_A = torch.zeros((M,), device=DEVICE, dtype=torch.float64)
    sum_phi_B = torch.zeros((M,), device=DEVICE, dtype=torch.float64)
    for h_t, acc in ((hA, sum_phi_A), (hB, sum_phi_B)):
        nt = int(h_t.shape[0])
        for p0 in range(0, nt, 4096):
            p1 = min(nt, p0 + 4096)
            phi = gelu_fn(F.linear(h_t[p0:p1].to(DEVICE).float(), W1_g, b1_g))
            acc.add_(phi.sum(dim=0, dtype=torch.float64))

    mu_phi = 0.5 * (sum_phi_A / float(nA) + sum_phi_B / float(nB))
    mu_y = 0.5 * (yA.mean(dim=0, dtype=torch.float64) + yB.mean(dim=0, dtype=torch.float64)).to(DEVICE)

    # Pass 2: Accumulate centered G [M, M] and R [M, 768] in FP64
    G = torch.zeros((M, M), device=DEVICE, dtype=torch.float64)
    R = torch.zeros((M, 768), device=DEVICE, dtype=torch.float64)
    mu_phi_f32 = mu_phi.float()
    mu_y_f32 = mu_y.float()

    for h_t, y_t, wt in ((hA, yA, 0.5 / float(nA)), (hB, yB, 0.5 / float(nB))):
        nt = int(h_t.shape[0])
        for p0 in range(0, nt, 4096):
            p1 = min(nt, p0 + 4096)
            phi_c = gelu_fn(F.linear(h_t[p0:p1].to(DEVICE).float(), W1_g, b1_g)) - mu_phi_f32
            y_c = y_t[p0:p1].to(DEVICE).float() - mu_y_f32
            G.add_((phi_c.T @ phi_c).double() * wt)
            R.add_((phi_c.T @ y_c).double() * wt)

    G = 0.5 * (G + G.T)
    diag_g = torch.diag(G)
    live_mask = diag_g > 1e-8
    omega = torch.sqrt(diag_g.clamp_min(1e-8))
    inv_omega = torch.where(live_mask, 1.0 / omega, torch.zeros_like(omega))

    G_tilde = (G * (inv_omega[:, None] * inv_omega[None, :])).float()
    R_tilde = (R * inv_omega[:, None]).float()

    # Exact power iteration for top eigenvalue of G_tilde
    v = torch.ones((M,), device=DEVICE, dtype=torch.float32) / math.sqrt(M)
    for _ in range(18):
        v_next = G_tilde @ v
        nrm = float(v_next.norm().item())
        if nrm > 1e-12:
            v = v_next / nrm
    lam_max = float(torch.dot(v, G_tilde @ v).item())

    return {
        "G_tilde_32": G_tilde,
        "R_tilde_32": R_tilde,
        "G_64": G,
        "R_64": R,
        "mu_phi": mu_phi,
        "mu_y": mu_y,
        "omega": omega,
        "inv_omega": inv_omega,
        "live_mask": live_mask,
        "lam_max": max(lam_max, 1e-6),
    }


@torch.no_grad()
def _run_fista_group_lasso(
    G: torch.Tensor,
    R: torch.Tensor,
    L_lip: float,
    lam: float,
    pen_mult: torch.Tensor,
    live_mask: torch.Tensor,
    n_iters: int = 120,
    gamma0: float = 1e-5,
    V_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    step = 1.0 / (L_lip + gamma0)
    thresh = (step * lam * pen_mult)[:, None]
    X = torch.zeros_like(R) if V_init is None else V_init.clone()
    Y = X.clone()
    t = 1.0
    for _ in range(n_iters):
        grad = (G @ Y) - R + gamma0 * Y
        Z = Y - step * grad
        norms = Z.norm(dim=1, keepdim=True)
        shrink = (1.0 - thresh / norms.clamp_min(1e-12)).clamp_min(0.0)
        X_next = Z * shrink
        X_next[~live_mask] = 0.0
        # O'Donoghue-Candes gradient adaptive restart
        if float(((Y - X_next) * (X_next - X)).sum().item()) > 0.0:
            Y = X_next.clone()
            t_next = 1.0
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            Y = X_next + ((t - 1.0) / t_next) * (X_next - X)
        X, t = X_next, t_next
    n_act = int((X.norm(dim=1) > 1e-7).sum().item())
    return X, n_act


@torch.no_grad()
def _refit_support_to_clip_weights(
    support_idx: torch.Tensor,
    W1_cand: torch.Tensor,
    b1_cand: torch.Tensor,
    gram: dict,
    b5_ctx: dict,
    gamma_refit: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve exact FP64 debiased Ridge on centered support S and recover raw CLIP (W1, b1, W2, b2)."""
    s = support_idx.to(DEVICE)
    G_s = gram["G_tilde_32"][s][:, s].double()
    R_s = gram["R_tilde_32"][s].double()
    k = int(s.numel())
    eye_s = torch.eye(k, device=DEVICE, dtype=torch.float64)
    V_tilde_s = torch.linalg.solve(G_s + gamma_refit * eye_s, R_s)
    inv_om_s = gram["inv_omega"][s]
    V_phys_s = (V_tilde_s * inv_om_s[:, None]).float()  # [k, 768]
    b2_phys = (gram["mu_y"] - V_phys_s.double().T @ gram["mu_phi"][s]).float()  # [768]

    ls2_inv = b5_ctx["ls2_inv"]
    W1_s = W1_cand[s].clone()
    b1_s = b1_cand[s].clone()
    W2_raw = (V_phys_s * ls2_inv[None, :]).T.contiguous()  # [768, k]
    b2_raw = (b2_phys * ls2_inv).contiguous()              # [768]
    return W1_s, b1_s, W2_raw, b2_raw


@torch.no_grad()
def solve_group_lasso_and_refit(
    W1_cand: torch.Tensor,
    b1_cand: torch.Tensor,
    pen_mult: torch.Tensor,
    origin_tags: Optional[List[str]],
    gram: dict,
    tA: int,
    tB: int,
    b5_ctx: dict,
    target_k: int = 3072,
) -> dict:
    """Bisection search for lambda achieving |S| <= target_k + best val_b_fp debiased Ridge refit."""
    G = gram["G_tilde_32"]
    R = gram["R_tilde_32"]
    L_lip = gram["lam_max"]
    live = gram["live_mask"]
    val = b5_ctx["splits"]["val_b_fp"]

    lam_hi = float((R.norm(dim=1) / pen_mult.clamp_min(1e-6)).max().item()) * 1.05
    lam_lo = lam_hi * 1e-6

    # Check if live_mask itself already <= target_k
    n_live = int(live.sum().item())
    best_le_V, best_le_lam, best_le_cnt = None, lam_hi, 0
    best_gt_V, best_gt_lam, best_gt_cnt = None, lam_lo, n_live

    if n_live <= target_k:
        best_le_V, _ = _run_fista_group_lasso(G, R, L_lip, 0.0, pen_mult, live, n_iters=400)
        best_le_cnt = int((best_le_V.norm(dim=1) > 1e-7).sum().item())
    else:
        V_warm = torch.zeros_like(R)
        for step_b in range(14):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            V_sol, n_act = _run_fista_group_lasso(G, R, L_lip, lam_mid, pen_mult, live, n_iters=180, V_init=V_warm)
            if n_act <= target_k:
                best_le_V, best_le_lam, best_le_cnt = V_sol, lam_mid, n_act
                lam_hi = lam_mid
                V_warm = V_sol
            else:
                best_gt_V, best_gt_lam, best_gt_cnt = V_sol, lam_mid, n_act
                lam_lo = lam_mid
        # Polish tight feasible lambda with 400 iterations
        if best_le_V is not None:
            V_pol, n_pol = _run_fista_group_lasso(G, R, L_lip, best_le_lam, pen_mult, live, n_iters=400, V_init=best_le_V)
            if n_pol <= target_k:
                best_le_V, best_le_cnt = V_pol, n_pol

    cand_supports = []
    if best_le_V is not None and best_le_cnt > 0:
        s_le = torch.where(best_le_V.norm(dim=1) > 1e-7)[0]
        if int(s_le.numel()) <= target_k:
            cand_supports.append(("bisection_exact", s_le, int(s_le.numel())))
    if best_gt_V is not None and (best_le_cnt < int(0.88 * target_k)):
        V_pol_gt, n_gt = _run_fista_group_lasso(G, R, L_lip, best_gt_lam, pen_mult, live, n_iters=400, V_init=best_gt_V)
        norms_gt = V_pol_gt.norm(dim=1)
        nz_gt = torch.where(norms_gt > 1e-7)[0]
        if int(nz_gt.numel()) > target_k:
            top_local = torch.argsort(norms_gt[nz_gt], descending=True)[:target_k]
            s_top = nz_gt[top_local]
        else:
            s_top = nz_gt
        cand_supports.append((f"top{target_k}_from_{int(n_gt)}", s_top, int(n_gt)))

    assert len(cand_supports) > 0, "No valid active support found in Group-Lasso!"

    best_mse, best_res = float("inf"), None
    for s_tag, sup_idx, raw_cnt in cand_supports:
        for gamma_refit in (1e-5, 1e-4, 1e-3, 1e-2):
            W1_s, b1_s, W2_s, b2_s = _refit_support_to_clip_weights(sup_idx, W1_cand, b1_cand, gram, b5_ctx, gamma_refit)
            mse = evaluate_mlp_mse_on_split(val, tA, tB, b5_ctx, W1_s, b1_s, W2_s, b2_s)
            if mse < best_mse:
                n_act = int(sup_idx.numel())
                origins = {"from_A": 0, "from_B": 0, "from_midpoint": 0}
                if origin_tags is not None:
                    for idx_i in sup_idx.tolist():
                        tg = origin_tags[idx_i]
                        origins[tg] = origins.get(tg, 0) + 1
                best_mse = mse
                best_res = {
                    "W1": W1_s, "b1": b1_s, "W2": W2_s, "b2": b2_s,
                    "n_active": n_act,
                    "raw_active_before_cap": raw_cnt,
                    "support_tag": s_tag,
                    "gamma_refit": gamma_refit,
                    "lam_fista": best_le_lam,
                    "val_mse": mse,
                    "origin_counts": origins,
                }
    assert best_res["n_active"] <= target_k, f"Budget violated: {best_res['n_active']} > {target_k}"
    return best_res


def run_stage2_joint_polish(
    stage1_res: dict,
    tA: int,
    tB: int,
    b5_ctx: dict,
    steps: int = 300,
    batch_tok: int = 4096,
    seed: int = 2026,
) -> dict:
    """300-step balanced AdamW polish on unselected-zero-masked B5 MLP, keeping best val_b_fp ckpt (incl. step 0)."""
    gelu_fn = b5_ctx["gelu"]
    ls2 = b5_ctx["ls2"]
    tr = b5_ctx["splits"]["train_fit"]
    val = b5_ctx["splits"]["val_b_fp"]
    hA, yA = tr[tA]["h"], tr[tA]["y_exp"]
    hB, yB = tr[tB]["h"], tr[tB]["y_exp"]
    nA, nB = int(hA.shape[0]), int(hB.shape[0])

    W1_p = nn.Parameter(stage1_res["W1"].detach().clone().to(DEVICE))
    b1_p = nn.Parameter(stage1_res["b1"].detach().clone().to(DEVICE))
    W2_p = nn.Parameter(stage1_res["W2"].detach().clone().to(DEVICE))
    b2_p = nn.Parameter(stage1_res["b2"].detach().clone().to(DEVICE))

    # Step 0 exact baseline
    best_mse = evaluate_mlp_mse_on_split(val, tA, tB, b5_ctx, W1_p.detach(), b1_p.detach(), W2_p.detach(), b2_p.detach())
    best_step = 0
    best_state = (W1_p.detach().clone(), b1_p.detach().clone(), W2_p.detach().clone(), b2_p.detach().clone())

    opt = torch.optim.AdamW(
        [
            {"params": [W1_p, b1_p], "lr": 3e-4, "weight_decay": 1e-4},
            {"params": [W2_p, b2_p], "lr": 1e-3, "weight_decay": 1e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for step_idx in range(1, steps + 1):
        idxA = torch.randint(0, nA, (batch_tok,), generator=gen)
        idxB = torch.randint(0, nB, (batch_tok,), generator=gen)
        hbA, ybA = hA[idxA].to(DEVICE).float(), yA[idxA].to(DEVICE).float()
        hbB, ybB = hB[idxB].to(DEVICE).float(), yB[idxB].to(DEVICE).float()

        opt.zero_grad(set_to_none=True)
        ypA = F.linear(gelu_fn(F.linear(hbA, W1_p, b1_p)), W2_p, b2_p) * ls2
        ypB = F.linear(gelu_fn(F.linear(hbB, W1_p, b1_p)), W2_p, b2_p) * ls2
        loss = 0.5 * (F.mse_loss(ypA, ybA) + F.mse_loss(ypB, ybB))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([W1_p, b1_p, W2_p, b2_p], 1.0)
        opt.step()
        sched.step()

        if (step_idx % 25 == 0) or (step_idx == steps):
            cur_mse = evaluate_mlp_mse_on_split(val, tA, tB, b5_ctx, W1_p.detach(), b1_p.detach(), W2_p.detach(), b2_p.detach())
            if cur_mse < best_mse:
                best_mse = cur_mse
                best_step = step_idx
                best_state = (W1_p.detach().clone(), b1_p.detach().clone(), W2_p.detach().clone(), b2_p.detach().clone())

    return {
        "W1": best_state[0], "b1": best_state[1], "W2": best_state[2], "b2": best_state[3],
        "n_active": stage1_res["n_active"],
        "origin_counts": stage1_res["origin_counts"],
        "stage2_best_step": best_step,
        "stage2_val_mse": best_mse,
        "stage1_val_mse": stage1_res["val_mse"],
    }


# ---------------------------------------------------------------------------
# Method F2 Helpers: Frozen B5 G1/G2 Cross-Task Isolation + Aligned Midpoints
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_f2_g1_g2_candidates_and_priors(
    tA: int,
    tB: int,
    b5_ctx: dict,
    mb_pack: dict,
    phys: dict,
    v84_ckpt: dict,
    max_midpoints: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str], dict]:
    """Map frozen B5 V8.4 Lorentz G1/G2 factor cross-task proximity to candidate native neurons."""
    epA, epB = b5_ctx["expert_params"][tA], b5_ctx["expert_params"][tB]
    gelu_fn = b5_ctx["gelu"]
    tr = b5_ctx["splits"]["train_fit"]

    catalog = mb_pack["catalog"]
    fids_b5 = mb_pack["micro"]["fids_by_block"][5]
    z_anchor = v84_ckpt["regions"]["lorentz"]["z_anchor"].to(DEVICE).float()

    fids_A = [fid for fid in fids_b5 if catalog[fid]["task_idx"] == tA]
    fids_B = [fid for fid in fids_b5 if catalog[fid]["task_idx"] == tB]
    D_AB = manifold_dist_matrix(z_anchor[fids_A], z_anchor[fids_B], "lorentz")  # [n_fA, n_fB]
    dmin_A = D_AB.min(dim=1).values
    dmin_B = D_AB.min(dim=0).values
    all_dmin = torch.cat([dmin_A, dmin_B], dim=0)
    d_lo, d_hi = float(all_dmin.min().item()), float(all_dmin.max().item())
    denom = max(d_hi - d_lo, 1e-6)
    # q_cross in [0, 1]: 1.0 = closest cross-task neighbor in H^64, 0.0 = most task-isolated
    q_factor_A = (1.0 - (dmin_A - d_lo) / denom).clamp(0.0, 1.0)
    q_factor_B = (1.0 - (dmin_B - d_lo) / denom).clamp(0.0, 1.0)

    # Project B5 G1 factors' Stage-I scalar trigger energy s_f(h) onto 3072 native neurons per task
    gen = torch.Generator(device="cpu").manual_seed(2026)
    def _project_q(t_idx: int, ep: dict, fids_t: List[int], q_fac_t: torch.Tensor) -> torch.Tensor:
        h_t = tr[t_idx]["h"]
        sub_idx = torch.randperm(int(h_t.shape[0]), generator=gen)[:4096]
        hb = h_t[sub_idx].to(DEVICE).float()
        phi_abs = gelu_fn(F.linear(hb, ep["W1"], ep["b1"])).abs()  # [4096, 3072]
        phi_norm = phi_abs / phi_abs.norm(dim=0, keepdim=True).clamp_min(1e-8)

        th = phys["thetas"][(5, t_idx)].to(DEVICE).float()
        r_th, b_th, tau_th, w_th = th[:, :768], th[:, 768], th[:, 769], th[:, 770:]
        pre = F.linear(hb, r_th, b_th)
        af = pre * (pre > tau_th)  # [4096, 8192]

        S_f = torch.empty((4096, len(fids_t)), device=DEVICE, dtype=torch.float32)
        for fi, fid in enumerate(fids_t):
            it = catalog[fid]
            pids = it["prim_ids"].to(DEVICE)
            pw = it["prim_weights"].to(DEVICE).float() * float(it["gamma"])
            y_f = (af[:, pids] * pw[None, :]) @ w_th[pids]
            S_f[:, fi] = y_f.norm(dim=1)
        S_norm = S_f / S_f.norm(dim=0, keepdim=True).clamp_min(1e-8)
        sim = (phi_norm.T @ S_norm).clamp_min(0.0).square()  # [3072, n_f]
        w_sum = sim.sum(dim=1, keepdim=True)
        q_nat = torch.where(
            w_sum.squeeze(1) > 1e-8,
            (sim @ q_fac_t) / w_sum.squeeze(1).clamp_min(1e-8),
            torch.zeros((3072,), device=DEVICE),
        )
        return q_nat.clamp(0.0, 1.0)

    q_nat_A = _project_q(tA, epA, fids_A, q_factor_A)
    q_nat_B = _project_q(tB, epB, fids_B, q_factor_B)

    # Cross-expert midpoint neurons: corr(phi_A, phi_B) >= 0.90 AND cos(w1_A, w1_B) >= 0.85
    corr_full = compute_6144_activation_corr(
        torch.cat([epA["W1"], epB["W1"]], dim=0),
        torch.cat([epA["b1"], epB["b1"]], dim=0),
        tr[tA]["h"], tr[tB]["h"], gelu_fn,
    ).to(DEVICE)
    corr_AB = corr_full[:3072, 3072:]  # [3072, 3072]
    w1A_n = F.normalize(epA["W1"], dim=1)
    w1B_n = F.normalize(epB["W1"], dim=1)
    cos_w1_AB = w1A_n @ w1B_n.T
    elig = (corr_AB >= 0.90) & (cos_w1_AB >= 0.85)
    n_elig_pairs = int(elig.sum().item())

    # Greedy / top unique-ish selection up to max_midpoints sorted by corr_AB
    mid_W1_list, mid_b1_list, mid_q_list = [], [], []
    if n_elig_pairs > 0:
        cand_scores = torch.where(elig, corr_AB, torch.full_like(corr_AB, -1.0))
        flat_vals, flat_idx = torch.topk(cand_scores.reshape(-1), k=min(max_midpoints, n_elig_pairs))
        rows = flat_idx // 3072
        cols = flat_idx % 3072
        mid_W1 = 0.5 * (epA["W1"][rows] + epB["W1"][cols])
        mid_b1 = 0.5 * (epA["b1"][rows] + epB["b1"][cols])
        mid_q = (0.5 + 0.25 * (q_nat_A[rows] + q_nat_B[cols])).clamp(0.0, 1.0)
        W1_cand = torch.cat([epA["W1"], epB["W1"], mid_W1], dim=0)
        b1_cand = torch.cat([epA["b1"], epB["b1"], mid_b1], dim=0)
        q_all = torch.cat([q_nat_A, q_nat_B, mid_q], dim=0)
        n_mid = int(mid_W1.shape[0])
    else:
        W1_cand = torch.cat([epA["W1"], epB["W1"]], dim=0)
        b1_cand = torch.cat([epA["b1"], epB["b1"]], dim=0)
        q_all = torch.cat([q_nat_A, q_nat_B], dim=0)
        n_mid = 0

    pen_mult = (1.0 - 0.25 * q_all).clamp(0.75, 1.0)
    origins = ["from_A"] * 3072 + ["from_B"] * 3072 + ["from_midpoint"] * n_mid
    meta = {
        "n_b5_factors_pair": len(fids_A) + len(fids_B),
        "n_eligible_cross_pairs_corr090_cos085": n_elig_pairs,
        "n_midpoints_added": n_mid,
        "q_nat_A_mean": round(float(q_nat_A.mean().item()), 4),
        "q_nat_B_mean": round(float(q_nat_B.mean().item()), 4),
    }
    return W1_cand, b1_cand, pen_mult, origins, meta


# ---------------------------------------------------------------------------
# Methods G0 & G: Unconstrained 6144 Capacity Upper Bounds
# ---------------------------------------------------------------------------

def make_g0_6144_average(tA: int, tB: int, b5_ctx: dict) -> dict:
    epA, epB = b5_ctx["expert_params"][tA], b5_ctx["expert_params"][tB]
    return {
        "W1": torch.cat([epA["W1"], epB["W1"]], dim=0),
        "b1": torch.cat([epA["b1"], epB["b1"]], dim=0),
        "W2": torch.cat([0.5 * epA["W2"], 0.5 * epB["W2"]], dim=1),
        "b2": 0.5 * (epA["b2"] + epB["b2"]),
        "n_active": 6144,
        "origin_counts": {"from_A": 3072, "from_B": 3072, "from_midpoint": 0},
    }


@torch.no_grad()
def fit_g_6144_optimal_ridge(W1_6144: torch.Tensor, b1_6144: torch.Tensor, gram_6144: dict, tA: int, tB: int, b5_ctx: dict) -> dict:
    val = b5_ctx["splits"]["val_b_fp"]
    all_idx = torch.arange(6144, device=DEVICE, dtype=torch.long)
    best_mse, best_res = float("inf"), None
    for gamma_r in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        W1_s, b1_s, W2_s, b2_s = _refit_support_to_clip_weights(all_idx, W1_6144, b1_6144, gram_6144, b5_ctx, gamma_r)
        mse = evaluate_mlp_mse_on_split(val, tA, tB, b5_ctx, W1_s, b1_s, W2_s, b2_s)
        if mse < best_mse:
            best_mse = mse
            best_res = {
                "W1": W1_s, "b1": b1_s, "W2": W2_s, "b2": b2_s,
                "n_active": 6144,
                "gamma_ridge": gamma_r,
                "origin_counts": {"from_A": 3072, "from_B": 3072, "from_midpoint": 0},
            }
    return best_res


# ---------------------------------------------------------------------------
# Blind Audit Gates 1-5 on `audit3_int`
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_clip_tail_logits(
    wrapper: sup.FrozenCLIPMLPWrapper,
    heads: dict,
    experts: dict,
    b5_ctx: dict,
    x_mid_aud: torch.Tensor,
    h_aud: torch.Tensor,
    W1_b5: torch.Tensor,
    b1_b5: torch.Tensor,
    W2_b5: torch.Tensor,
    b2_b5: torch.Tensor,
    target_task_idx: int,
    tail_mode: str,
    pair_tA: int,
    pair_tB: int,
) -> torch.Tensor:
    """Propagate exact full-197-token B5 candidate output through B6..B12 -> Task Head."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1 = experts["dW1"], experts["db1"]
    dW2, db2 = experts["dW2"], experts["db2"]
    n_img = int(x_mid_aud.shape[1])

    y_b5 = eval_b5_mlp_phys(h_aud, b5_ctx["gelu"], b5_ctx["ls2"], W1_b5, b1_b5, W2_b5, b2_b5)
    x = x_mid_aud.to(DEVICE).float() + y_b5.to(DEVICE).float().reshape(n_img, 197, 768).permute(1, 0, 2)

    for l in range(TARGET_GLOB_L + 1, len(blocks)):
        blk = v.transformer.resblocks[blocks[l]]
        mlp = blk.mlp
        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
        h_l = blk.ln_2(x)
        if tail_mode == "protocol1_native":
            dw1_l, d_b1_l = dW1[target_task_idx, l].to(DEVICE).float(), db1[target_task_idx, l].to(DEVICE).float()
            dw2_l, d_b2_l = dW2[target_task_idx, l].to(DEVICE).float(), db2[target_task_idx, l].to(DEVICE).float()
        elif tail_mode == "protocol2_ta05":
            dw1_l = 0.5 * (dW1[pair_tA, l].to(DEVICE).float() + dW1[pair_tB, l].to(DEVICE).float())
            d_b1_l = 0.5 * (db1[pair_tA, l].to(DEVICE).float() + db1[pair_tB, l].to(DEVICE).float())
            dw2_l = 0.5 * (dW2[pair_tA, l].to(DEVICE).float() + dW2[pair_tB, l].to(DEVICE).float())
            d_b2_l = 0.5 * (db2[pair_tA, l].to(DEVICE).float() + db2[pair_tB, l].to(DEVICE).float())
        else:
            raise ValueError(f"Unknown tail_mode: {tail_mode}")

        u = F.linear(h_l, mlp.c_fc.weight.float() + dw1_l, mlp.c_fc.bias.float() + d_b1_l)
        y = F.linear(mlp.gelu(u), mlp.c_proj.weight.float() + dw2_l, mlp.c_proj.bias.float() + d_b2_l)
        x = x + blk.ls_2(y).float()

    xf = x.permute(1, 0, 2)
    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
    xf = v.ln_post(xf)
    if v.proj is not None:
        xf = xf @ v.proj.float()
    return heads[TASKS[target_task_idx]](xf).cpu()


def _acc_and_kl(logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, float]:
    acc = 100.0 * float((logits.argmax(dim=-1) == labels).float().mean().item())
    p_t = F.softmax(teacher_logits, dim=-1).clamp_min(1e-8)
    log_p_s = F.log_softmax(logits, dim=-1)
    kl = float((p_t * (torch.log(p_t) - log_p_s)).sum(dim=-1).mean().item())
    return acc, kl


@torch.no_grad()
def build_gate5_token_regimes(tA: int, tB: int, b5_ctx: dict) -> dict:
    """Partition pooled audit3_int tokens into shared / task-specific / conflicting Delta-F regimes."""
    aud = b5_ctx["splits"]["audit3_int"]
    h_pool = torch.cat([aud[tA]["h"], aud[tB]["h"]], dim=0)
    y0_pool = torch.cat([aud[tA]["y_base"], aud[tB]["y_base"]], dim=0)
    epA, epB = b5_ctx["expert_params"][tA], b5_ctx["expert_params"][tB]
    gelu_fn, ls2 = b5_ctx["gelu"], b5_ctx["ls2"]

    yA_all = eval_b5_mlp_phys(h_pool, gelu_fn, ls2, epA["W1"], epA["b1"], epA["W2"], epA["b2"]).cpu()
    yB_all = eval_b5_mlp_phys(h_pool, gelu_fn, ls2, epB["W1"], epB["b1"], epB["W2"], epB["b2"]).cpu()
    dA = yA_all - y0_pool
    dB = yB_all - y0_pool
    nA = dA.norm(dim=1)
    nB = dB.norm(dim=1)
    active = (nA > 1e-3) & (nB > 1e-3)
    cos_ab = torch.sum(dA * dB, dim=1) / (nA * nB).clamp_min(1e-8)

    shared_mask = active & (cos_ab >= 0.50)
    spec_mask = active & (cos_ab.abs() < 0.20)
    conflict_mask = active & (cos_ab <= -0.20)
    return {
        "h_pool": h_pool,
        "y0_pool": y0_pool,
        "yA_all": yA_all,
        "yB_all": yB_all,
        "dA": dA,
        "dB": dB,
        "shared_mask": shared_mask,
        "spec_mask": spec_mask,
        "conflict_mask": conflict_mask,
        "counts": {
            "total_pool_tokens": int(h_pool.shape[0]),
            "active_both_gt_1e3": int(active.sum().item()),
            "shared_cos_ge_050": int(shared_mask.sum().item()),
            "specific_abs_cos_lt_020": int(spec_mask.sum().item()),
            "conflict_cos_le_neg020": int(conflict_mask.sum().item()),
        },
    }


@torch.no_grad()
def evaluate_five_gates(
    cand: dict,
    tA: int,
    tB: int,
    wrapper: sup.FrozenCLIPMLPWrapper,
    heads: dict,
    experts: dict,
    b5_ctx: dict,
    teacher_logits: dict,
    gate5_ctx: dict,
    compute_dup: bool = True,
) -> dict:
    """Evaluate all 5 mandatory blind audit gates on `audit3_int` (+ Gate 4 split gap)."""
    W1, b1, W2, b2 = cand["W1"], cand["b1"], cand["W2"], cand["b2"]
    gelu_fn, ls2 = b5_ctx["gelu"], b5_ctx["ls2"]
    splits = b5_ctx["splits"]

    # Gate 1: Full output FVU & Delta F FVU on audit3_int
    aud = splits["audit3_int"]
    g1_res = {}
    for label, t_idx in (("A", tA), ("B", tB)):
        h_t = aud[t_idx]["h"]
        y_exp = aud[t_idx]["y_exp"]
        y_base = aud[t_idx]["y_base"]
        y_pred = eval_b5_mlp_phys(h_t, gelu_fn, ls2, W1, b1, W2, b2).cpu()

        err_sse = float((y_pred - y_exp).square().sum().item())
        y_var = float((y_exp - y_exp.mean(dim=0, keepdim=True)).square().sum().item())
        df_exp = y_exp - y_base
        df_pred = y_pred - y_base
        df_energy = float(df_exp.square().sum().item())
        df_cos = float(F.cosine_similarity(df_pred.reshape(-1), df_exp.reshape(-1), dim=0).item())

        g1_res[f"fvu_full_{label}"] = round(err_sse / max(y_var, 1e-12), 5)
        g1_res[f"fvu_delta_{label}"] = round(err_sse / max(df_energy, 1e-12), 5)
        g1_res[f"cos_delta_{label}"] = round(df_cos, 5)
    g1_res["fvu_full_mean"] = round(0.5 * (g1_res["fvu_full_A"] + g1_res["fvu_full_B"]), 5)
    g1_res["fvu_delta_mean"] = round(0.5 * (g1_res["fvu_delta_A"] + g1_res["fvu_delta_B"]), 5)
    g1_res["cos_delta_mean"] = round(0.5 * (g1_res["cos_delta_A"] + g1_res["cos_delta_B"]), 5)

    # Gate 2: Native 8-block CLIP Accuracy & KL under Protocol 1 and Protocol 2
    g2_res = {}
    for p_name, tail_mode in (("protocol1_native_tail", "protocol1_native"), ("protocol2_shared_ta05_tail", "protocol2_ta05")):
        l_A = compute_clip_tail_logits(wrapper, heads, experts, b5_ctx, aud[tA]["x_mid"], aud[tA]["h"], W1, b1, W2, b2, tA, tail_mode, tA, tB)
        l_B = compute_clip_tail_logits(wrapper, heads, experts, b5_ctx, aud[tB]["x_mid"], aud[tB]["h"], W1, b1, W2, b2, tB, tail_mode, tA, tB)
        accA, klA = _acc_and_kl(l_A, teacher_logits[tA], aud[tA]["labels"])
        accB, klB = _acc_and_kl(l_B, teacher_logits[tB], aud[tB]["labels"])
        g2_res[p_name] = {
            "acc_A": round(accA, 3), "acc_B": round(accB, 3), "acc_mean": round(0.5 * (accA + accB), 3),
            "kl_A": round(klA, 6), "kl_B": round(klB, 6), "kl_mean": round(0.5 * (klA + klB), 6),
        }

    # Gate 3: Active neuron budget <= 3072
    w1_nz = (W1.abs().max(dim=1).values > 0)
    w2_nz = (W2.abs().max(dim=0).values > 0)
    n_act_real = int((w1_nz & w2_nz).sum().item())
    g3_res = {
        "n_active_neurons": n_act_real,
        "budget_ok_le_3072": bool(n_act_real <= 3072),
        "origin_counts": cand.get("origin_counts", {}),
    }

    # Gate 4: Generalization gap across train_fit / val_b_fp / audit3_int (full MLP FVU)
    def _split_fvu(sname: str) -> float:
        fvus = []
        for t_idx in (tA, tB):
            ht = splits[sname][t_idx]["h"]
            ye = splits[sname][t_idx]["y_exp"]
            yp = eval_b5_mlp_phys(ht, gelu_fn, ls2, W1, b1, W2, b2).cpu()
            err = float((yp - ye).square().sum().item())
            var = float((ye - ye.mean(dim=0, keepdim=True)).square().sum().item())
            fvus.append(err / max(var, 1e-12))
        return 0.5 * (fvus[0] + fvus[1])

    fvu_tr = _split_fvu("train_fit")
    fvu_va = _split_fvu("val_b_fp")
    fvu_au = g1_res["fvu_full_mean"]
    g4_res = {
        "train_fit_fvu_full": round(fvu_tr, 5),
        "val_b_fp_fvu_full": round(fvu_va, 5),
        "audit3_int_fvu_full": round(fvu_au, 5),
        "gap_audit_minus_train": round(fvu_au - fvu_tr, 5),
        "gap_audit_minus_val": round(fvu_au - fvu_va, 5),
    }

    # Gate 5: Shared vs task-specific capability retention + internal duplicate neurons
    y_pool_pred = eval_b5_mlp_phys(gate5_ctx["h_pool"], gelu_fn, ls2, W1, b1, W2, b2).cpu()
    dP = y_pool_pred - gate5_ctx["y0_pool"]

    def _regime_retention(mask: torch.Tensor) -> dict:
        cnt = int(mask.sum().item())
        if cnt == 0:
            return {"n_tokens": 0, "dual_retention": None, "mean_cos_A": None, "mean_cos_B": None}
        num = float(((dP[mask] - gate5_ctx["dA"][mask]).square().sum() + (dP[mask] - gate5_ctx["dB"][mask]).square().sum()).item())
        den = float((gate5_ctx["dA"][mask].square().sum() + gate5_ctx["dB"][mask].square().sum()).clamp_min(1e-12).item())
        cosA = float(F.cosine_similarity(dP[mask], gate5_ctx["dA"][mask], dim=1).mean().item())
        cosB = float(F.cosine_similarity(dP[mask], gate5_ctx["dB"][mask], dim=1).mean().item())
        return {
            "n_tokens": cnt,
            "dual_retention": round(1.0 - num / den, 5),
            "mean_cos_A": round(cosA, 4),
            "mean_cos_B": round(cosB, 4),
        }

    # Domain-conditioned orthogonal retention: task-A tokens where |cos| < 0.20 (compare vs A), and task-B tokens where |cos| < 0.20 (compare vs B)
    nA_tok = int(aud[tA]["h"].shape[0])
    spec_mask = gate5_ctx["spec_mask"]
    spec_A_only = spec_mask[:nA_tok]
    spec_B_only = spec_mask[nA_tok:]
    def _single_domain_delta_fvu(d_pred_sub: torch.Tensor, d_true_sub: torch.Tensor) -> Optional[float]:
        if int(d_pred_sub.shape[0]) == 0:
            return None
        return round(float((d_pred_sub - d_true_sub).square().sum().item() / max(float(d_true_sub.square().sum().item()), 1e-12)), 5)

    spec_own_fvu_A = _single_domain_delta_fvu(dP[:nA_tok][spec_A_only], gate5_ctx["dA"][:nA_tok][spec_A_only])
    spec_own_fvu_B = _single_domain_delta_fvu(dP[nA_tok:][spec_B_only], gate5_ctx["dB"][nA_tok:][spec_B_only])

    # Internal duplicate neurons: corr(phi_i, phi_j) > 0.95 & cos(w2_i, w2_j) > 0.90
    dup_info = {"n_duplicate_pairs": None, "duplicate_neuron_pct": None}
    if compute_dup and W1.shape[0] <= 6144:
        corr_int = compute_6144_activation_corr(
            W1, b1,
            splits["train_fit"][tA]["h"][:4096],
            splits["train_fit"][tB]["h"][:4096],
            gelu_fn,
        ).to(DEVICE)
        w2_n = F.normalize(W2.to(DEVICE).float(), dim=0)
        cos_w2 = w2_n.T @ w2_n
        M_cur = int(W1.shape[0])
        iu_t, ju_t = torch.triu_indices(M_cur, M_cur, offset=1, device=DEVICE)
        dup_mask = (corr_int[iu_t, ju_t] > 0.95) & (cos_w2[iu_t, ju_t] > 0.90)
        n_dup_pairs = int(dup_mask.sum().item())
        involved = torch.zeros((M_cur,), dtype=torch.bool, device=DEVICE)
        if n_dup_pairs > 0:
            involved[iu_t[dup_mask]] = True
            involved[ju_t[dup_mask]] = True
        dup_info = {
            "n_duplicate_pairs": n_dup_pairs,
            "n_neurons_with_duplicate": int(involved.sum().item()),
            "duplicate_neuron_pct": round(100.0 * float(involved.float().mean().item()), 3),
        }

    g5_res = {
        "shared_regime_cos_ge_050": _regime_retention(gate5_ctx["shared_mask"]),
        "specific_regime_abs_cos_lt_020": {
            **_regime_retention(spec_mask),
            "own_domain_delta_fvu_A": spec_own_fvu_A,
            "own_domain_delta_fvu_B": spec_own_fvu_B,
        },
        "conflict_regime_cos_le_neg020": _regime_retention(gate5_ctx["conflict_mask"]),
        "internal_redundancy": dup_info,
    }

    return {
        "gate1_mlp_fvu": g1_res,
        "gate2_clip_eval": g2_res,
        "gate3_budget": g3_res,
        "gate4_gen_gap": g4_res,
        "gate5_capability_audit": g5_res,
    }


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    sup.disable_tf32()
    free_tmp = check_disk_budget("/tmp")
    free_data = check_disk_budget("/root/autodl-tmp")
    print(f"[Stage3-B5] Free disk: /tmp={free_tmp:.2f} GiB, /root/autodl-tmp={free_data:.2f} GiB", flush=True)

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).to(DEVICE).eval().requires_grad_(False)
    experts = load_experts(device=DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    isolation = verify_four_way_split_isolation(probe, probes)
    assert isolation["test_dataset_loads"] == 0, "Protocol violation: test_dataset was loaded!"

    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    phys = torch.load(B512_CACHE_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    v84_ckpt = torch.load(V84_ARTIFACTS_DIR / "v84_region_decoders.pt", map_location="cpu", weights_only=False)

    b5_ctx = prepare_b5_split_data(wrapper, probe, probes, experts)
    aud = b5_ctx["splits"]["audit3_int"]

    # Precompute true native expert teacher logits (Expert t B5 + Expert t B6..B12 + head_t)
    teacher_logits = {}
    base_clip_p1_acc = {}
    for t_idx in range(3):
        ep = b5_ctx["expert_params"][t_idx]
        teacher_logits[t_idx] = compute_clip_tail_logits(
            wrapper, heads, experts, b5_ctx, aud[t_idx]["x_mid"], aud[t_idx]["h"],
            ep["W1"], ep["b1"], ep["W2"], ep["b2"], t_idx, "protocol1_native", t_idx, t_idx,
        )
        bp = b5_ctx["base_params"]
        l_base = compute_clip_tail_logits(
            wrapper, heads, experts, b5_ctx, aud[t_idx]["x_mid"], aud[t_idx]["h"],
            bp["W1"], bp["b1"], bp["W2"], bp["b2"], t_idx, "protocol1_native", t_idx, t_idx,
        )
        acc_nat = 100.0 * float((teacher_logits[t_idx].argmax(dim=-1) == aud[t_idx]["labels"]).float().mean().item())
        acc_b, kl_b = _acc_and_kl(l_base, teacher_logits[t_idx], aud[t_idx]["labels"])
        base_clip_p1_acc[TASKS[t_idx]] = {
            "native_expert_acc_pp": round(acc_nat, 3),
            "base_clip_at_b5_p1_acc_pp": round(acc_b, 3),
            "base_clip_at_b5_p1_kl": round(kl_b, 6),
        }
    print(f"[Stage3-B5] Teacher & Base CLIP Refs: {base_clip_p1_acc}", flush=True)

    pairs_report = {}
    budget_curve_report = {}
    zipit_self_merge_check = None

    for pair_idx, (tA, tB) in enumerate(TASK_PAIRS):
        pair_key = f"{TASKS[tA]}+{TASKS[tB]}"
        t_pair = time.time()
        print(f"\n[Stage3-B5] === Evaluating Pair {pair_idx+1}/3: {pair_key} ===", flush=True)
        epA, epB = b5_ctx["expert_params"][tA], b5_ctx["expert_params"][tB]
        bp = b5_ctx["base_params"]
        gate5_ctx = build_gate5_token_regimes(tA, tB, b5_ctx)

        # Protocol 2 reference: Base-CLIP-at-B5 + TA-0.5 B6..B12
        bp_cand = {"W1": bp["W1"], "b1": bp["b1"], "W2": bp["W2"], "b2": bp["b2"], "n_active": 3072, "origin_counts": {"base": 3072}}
        l_bp_p2_A = compute_clip_tail_logits(wrapper, heads, experts, b5_ctx, aud[tA]["x_mid"], aud[tA]["h"], bp["W1"], bp["b1"], bp["W2"], bp["b2"], tA, "protocol2_ta05", tA, tB)
        l_bp_p2_B = compute_clip_tail_logits(wrapper, heads, experts, b5_ctx, aud[tB]["x_mid"], aud[tB]["h"], bp["W1"], bp["b1"], bp["W2"], bp["b2"], tB, "protocol2_ta05", tA, tB)
        acc_bp2A, kl_bp2A = _acc_and_kl(l_bp_p2_A, teacher_logits[tA], aud[tA]["labels"])
        acc_bp2B, kl_bp2B = _acc_and_kl(l_bp_p2_B, teacher_logits[tB], aud[tB]["labels"])

        methods_out = {}

        # A: Expert A, B: Expert B
        methods_out["A_expert_A"] = evaluate_five_gates(
            {**epA, "n_active": 3072, "origin_counts": {"from_A": 3072, "from_B": 0, "from_midpoint": 0}},
            tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx,
        )
        methods_out["B_expert_B"] = evaluate_five_gates(
            {**epB, "n_active": 3072, "origin_counts": {"from_A": 0, "from_B": 3072, "from_midpoint": 0}},
            tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx,
        )

        # C1: TA-0.5 & C2: TA-Tuned on val_b_fp
        ta05 = make_task_arithmetic(tA, tB, 0.5, b5_ctx, experts)
        methods_out["C1_ta_05"] = evaluate_five_gates(ta05, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx)
        best_ta_a, best_ta_mse, best_ta_cand = 0.5, float("inf"), None
        for a_ta in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
            cand_ta = make_task_arithmetic(tA, tB, a_ta, b5_ctx, experts)
            mse_ta = evaluate_mlp_mse_on_split(b5_ctx["splits"]["val_b_fp"], tA, tB, b5_ctx, cand_ta["W1"], cand_ta["b1"], cand_ta["W2"], cand_ta["b2"])
            if mse_ta < best_ta_mse:
                best_ta_mse, best_ta_a, best_ta_cand = mse_ta, a_ta, cand_ta
        methods_out["C2_ta_tuned"] = {
            **evaluate_five_gates(best_ta_cand, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx),
            "tuned_alpha": best_ta_a,
        }

        # D: RegMean
        rm_cand, rm_alpha = fit_regmean(tA, tB, b5_ctx)
        methods_out["D_regmean"] = {
            **evaluate_five_gates(rm_cand, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx),
            "tuned_alpha_rm": rm_alpha,
        }

        # E: ZipIt!
        zip_cand, zip_beta, zip_self = fit_zipit(tA, tB, b5_ctx)
        if zipit_self_merge_check is None:
            zipit_self_merge_check = zip_self
        methods_out["E_zipit"] = {
            **evaluate_five_gates(zip_cand, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx),
            "tuned_beta_zip": zip_beta,
        }

        # Build 6144 centered Gram (reused by F1 and G!)
        W1_6144 = torch.cat([epA["W1"], epB["W1"]], dim=0)
        b1_6144 = torch.cat([epA["b1"], epB["b1"]], dim=0)
        gram_6144 = build_centered_fp64_gram(W1_6144, b1_6144, tA, tB, b5_ctx)
        pen_ones = torch.ones((6144,), device=DEVICE, dtype=torch.float32)
        origins_6144 = ["from_A"] * 3072 + ["from_B"] * 3072

        # F1 Stage 1 & Stage 2 (K = 3072)
        f1_s1 = solve_group_lasso_and_refit(W1_6144, b1_6144, pen_ones, origins_6144, gram_6144, tA, tB, b5_ctx, target_k=3072)
        methods_out["F1_stage1_dictionary"] = {
            **evaluate_five_gates(f1_s1, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx),
            "hyperparams": {"gamma_refit": f1_s1["gamma_refit"], "lam_fista": round(f1_s1["lam_fista"], 6), "support_tag": f1_s1["support_tag"]},
        }
        f1_s2 = run_stage2_joint_polish(f1_s1, tA, tB, b5_ctx, steps=300, seed=2026 + pair_idx)
        methods_out["F1_stage2_joint"] = {
            **evaluate_five_gates(f1_s2, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx),
            "stage2_best_step": f1_s2["stage2_best_step"],
        }

        # Sparsity Budget Capacity Curve on primary pair (Cars + DTD)
        if (tA, tB) == BUDGET_CURVE_PAIR:
            print(f"[Stage3-B5] Running K-budget capacity curve on {pair_key}: {BUDGET_CURVE_KS}", flush=True)
            for k_cap in BUDGET_CURVE_KS:
                if k_cap == 3072:
                    s1_k, s2_k = f1_s1, f1_s2
                    res_s1, res_s2 = methods_out["F1_stage1_dictionary"], methods_out["F1_stage2_joint"]
                else:
                    s1_k = solve_group_lasso_and_refit(W1_6144, b1_6144, pen_ones, origins_6144, gram_6144, tA, tB, b5_ctx, target_k=k_cap)
                    res_s1 = evaluate_five_gates(s1_k, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx)
                    s2_k = run_stage2_joint_polish(s1_k, tA, tB, b5_ctx, steps=300, seed=3000 + k_cap)
                    res_s2 = {
                        **evaluate_five_gates(s2_k, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx),
                        "stage2_best_step": s2_k["stage2_best_step"],
                    }
                budget_curve_report[str(k_cap)] = {"F1_stage1": res_s1, "F1_stage2": res_s2}

        # F2: G1/G2-Guided Sparse Recovery
        W1_f2, b1_f2, pen_f2, orig_f2, f2_meta = build_f2_g1_g2_candidates_and_priors(
            tA, tB, b5_ctx, mb_pack, phys, v84_ckpt, max_midpoints=1024,
        )
        gram_f2 = build_centered_fp64_gram(W1_f2, b1_f2, tA, tB, b5_ctx)
        f2_s1 = solve_group_lasso_and_refit(W1_f2, b1_f2, pen_f2, orig_f2, gram_f2, tA, tB, b5_ctx, target_k=3072)
        methods_out["F2_stage1_dictionary"] = {
            **evaluate_five_gates(f2_s1, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx),
            "g1_g2_meta": f2_meta,
            "hyperparams": {"gamma_refit": f2_s1["gamma_refit"], "lam_fista": round(f2_s1["lam_fista"], 6), "support_tag": f2_s1["support_tag"]},
        }
        f2_s2 = run_stage2_joint_polish(f2_s1, tA, tB, b5_ctx, steps=300, seed=4026 + pair_idx)
        methods_out["F2_stage2_joint"] = {
            **evaluate_five_gates(f2_s2, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx),
            "g1_g2_meta": f2_meta,
            "stage2_best_step": f2_s2["stage2_best_step"],
        }

        # G0 & G: 6144 Unconstrained Upper Bounds
        g0_cand = make_g0_6144_average(tA, tB, b5_ctx)
        methods_out["G0_6144_half_avg"] = evaluate_five_gates(g0_cand, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx, compute_dup=True)
        g_cand = fit_g_6144_optimal_ridge(W1_6144, b1_6144, gram_6144, tA, tB, b5_ctx)
        methods_out["G_6144_optimal_ridge"] = {
            **evaluate_five_gates(g_cand, tA, tB, wrapper, heads, experts, b5_ctx, teacher_logits, gate5_ctx, compute_dup=True),
            "gamma_ridge": g_cand["gamma_ridge"],
        }

        pairs_report[pair_key] = {
            "base_clip_references": {
                "protocol1_base_at_b5": {TASKS[tA]: base_clip_p1_acc[TASKS[tA]], TASKS[tB]: base_clip_p1_acc[TASKS[tB]]},
                "protocol2_base_at_b5_with_ta05_tail": {
                    "acc_A": round(acc_bp2A, 3), "acc_B": round(acc_bp2B, 3),
                    "acc_mean": round(0.5 * (acc_bp2A + acc_bp2B), 3),
                    "kl_mean": round(0.5 * (kl_bp2A + kl_bp2B), 6),
                },
            },
            "gate5_regime_token_counts": gate5_ctx["counts"],
            "methods": methods_out,
            "pair_runtime_sec": round(time.time() - t_pair, 2),
        }
        del gram_6144, gram_f2
        torch.cuda.empty_cache()

        print(
            f"  -> {pair_key} done in {time.time()-t_pair:.1f}s | "
            f"C1 ΔFVU={methods_out['C1_ta_05']['gate1_mlp_fvu']['fvu_delta_mean']:.4f} "
            f"D ΔFVU={methods_out['D_regmean']['gate1_mlp_fvu']['fvu_delta_mean']:.4f} "
            f"E ΔFVU={methods_out['E_zipit']['gate1_mlp_fvu']['fvu_delta_mean']:.4f} "
            f"F1-S1 ΔFVU={methods_out['F1_stage1_dictionary']['gate1_mlp_fvu']['fvu_delta_mean']:.4f} "
            f"F1-S2 ΔFVU={methods_out['F1_stage2_joint']['gate1_mlp_fvu']['fvu_delta_mean']:.4f} "
            f"F2-S2 ΔFVU={methods_out['F2_stage2_joint']['gate1_mlp_fvu']['fvu_delta_mean']:.4f} "
            f"G ΔFVU={methods_out['G_6144_optimal_ridge']['gate1_mlp_fvu']['fvu_delta_mean']:.4f}",
            flush=True,
        )

    prov = compute_transitive_stage_provenance(
        "Stage3_B5_Multi_Expert_Nonlinear_Sparse_Recovery",
        Path(__file__),
        data_hashes={"v71_probe_path": V71_CACHE_PATH},
        weight_hashes={},
        config_obj={
            "target_block": TARGET_BLOCK_NAME,
            "target_clip_block_idx": TARGET_CLIP_BLOCK_IDX,
            "task_pairs": [f"{TASKS[a]}+{TASKS[b]}" for a, b in TASK_PAIRS],
            "budget_curve_ks": list(BUDGET_CURVE_KS),
            "stage2_steps": 300,
            "ec_loop_executed": False,
        },
    )
    report = {
        "benchmark": "Stage3_B5_Function_Preserving_Nonlinear_Sparse_Neuron_Recovery",
        "block": {"name": TARGET_BLOCK_NAME, "glob_l": TARGET_GLOB_L, "clip_resblock_idx": TARGET_CLIP_BLOCK_IDX},
        "data_split_isolation": isolation,
        "zipit_self_merge_invariance_test": zipit_self_merge_check,
        "pairs": pairs_report,
        "cars_dtd_sparsity_budget_curve": budget_curve_report,
        "provenance": prov,
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    out_path = REPORTS_DIR / "b5_nonlinear_sparse_recovery_report.json"
    atomic_json(report, out_path)
    print(f"\n[Stage3-B5] ALL COMPLETE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
