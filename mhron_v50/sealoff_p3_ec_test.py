import argparse
import gc
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from diag_oracle_and_read import load_phase0_bundle
from diag_v50_org_and_conflict import load_ckpt_and_route
from mhron40_data import MERGING_FR_ROOT, TASKS_3, disable_tf32
from rw_crosscoder import TARGET_BLOCKS
from sealoff_p2_causal import (
    bh_fdr,
    build_full_dev_hb4,
    exact_binom_sf,
    exact_stratified_boot_delta_mean,
)
from src.datasets.registry import get_dataset
from train_mhron50_stage2 import load_full_expert_deltas


@torch.no_grad()
def eval_merged_delta_batched(
    wrapper,
    heads: Sequence[torch.nn.Module],
    hb4_list: Sequence[torch.Tensor],
    lbl_list: Sequence[torch.Tensor],
    dW1: Optional[torch.Tensor],
    db1: Optional[torch.Tensor],
    dW2: Optional[torch.Tensor],
    db2: Optional[torch.Tensor],
    bs: int = 2048,
    task_indices: Optional[Sequence[int]] = None,
) -> dict:
    """Evaluate merged BF16 MLP weights cleanly per task on pre-extracted hb4 tensors."""
    v = wrapper.visual
    first_active = min(wrapper.block_indices)
    total_blocks = len(v.transformer.resblocks)

    if dW1 is not None:
        w1_l, b1_l, w2_l, b2_l = [], [], [], []
        for idx in range(first_active, total_blocks):
            blk = v.transformer.resblocks[idx]
            mlp = blk.mlp
            if idx in wrapper.block_set:
                slot = wrapper.block_set[idx]
                w1_l.append((mlp.c_fc.weight.float() + dW1[slot].float()).to(torch.bfloat16))
                b1_l.append((mlp.c_fc.bias.float() + db1[slot].float()).to(torch.bfloat16))
                w2_l.append((mlp.c_proj.weight.float() + dW2[slot].float()).to(torch.bfloat16))
                b2_l.append((mlp.c_proj.bias.float() + db2[slot].float()).to(torch.bfloat16))
            else:
                w1_l.append(mlp.c_fc.weight.to(torch.bfloat16))
                b1_l.append(mlp.c_fc.bias.to(torch.bfloat16))
                w2_l.append(mlp.c_proj.weight.to(torch.bfloat16))
                b2_l.append(mlp.c_proj.bias.to(torch.bfloat16))
    else:
        w1_l = [v.transformer.resblocks[idx].mlp.c_fc.weight.to(torch.bfloat16) for idx in range(first_active, total_blocks)]
        b1_l = [v.transformer.resblocks[idx].mlp.c_fc.bias.to(torch.bfloat16) for idx in range(first_active, total_blocks)]
        w2_l = [v.transformer.resblocks[idx].mlp.c_proj.weight.to(torch.bfloat16) for idx in range(first_active, total_blocks)]
        b2_l = [v.transformer.resblocks[idx].mlp.c_proj.bias.to(torch.bfloat16) for idx in range(first_active, total_blocks)]

    t_ids = list(range(len(TASKS_3))) if task_indices is None else list(task_indices)
    dev = next(wrapper.parameters()).device
    accs = {}
    corr_list = []
    for pos, t_idx in enumerate(t_ids):
        hb4 = hb4_list[pos]
        lbl = lbl_list[pos]
        hd = heads[pos]
        N = hb4.shape[1]
        corrs = []
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
            for s0 in range(0, N, bs):
                s1 = min(N, s0 + bs)
                x = hb4[:, s0:s1].to(dev, non_blocking=True)
                for step_i, idx in enumerate(range(first_active, total_blocks)):
                    blk = v.transformer.resblocks[idx]
                    x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    xl = blk.ln_2(x)
                    hm = blk.mlp.gelu(F.linear(xl, w1_l[step_i], b1_l[step_i]))
                    x = x + blk.ls_2(F.linear(hm, w2_l[step_i], b2_l[step_i]))
                xf = x.permute(1, 0, 2)
                xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                xf = v.ln_post(xf)
                if v.proj is not None:
                    xf = xf @ v.proj
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    lg = hd(xf.float())
                corrs.append((lg.argmax(dim=-1) == lbl[s0:s1]).to(torch.uint8))
        ct = torch.cat(corrs)
        corr_list.append(ct)
        accs[TASKS_3[t_idx]] = 100.0 * float(ct.float().mean().item())

    return {"mean": sum(accs.values()) / max(1, len(accs)), "per_task": accs, "corr_list": corr_list}


@torch.no_grad()
def eval_merged_delta_concat(
    wrapper,
    heads: Sequence[torch.nn.Module],
    hb4_cat: torch.Tensor,
    slices: Sequence[Tuple[int, int]],
    lbl_list: Sequence[torch.Tensor],
    dW1: torch.Tensor,
    db1: torch.Tensor,
    dW2: torch.Tensor,
    db2: torch.Tensor,
    bs: int = 2500,
) -> dict:
    """Fast concatenated evaluation matching Unit Check A (all tasks stacked along N)."""
    v = wrapper.visual
    first_active = min(wrapper.block_indices)
    total_blocks = len(v.transformer.resblocks)
    w1_l, b1_l, w2_l, b2_l = [], [], [], []
    for idx in range(first_active, total_blocks):
        blk = v.transformer.resblocks[idx]
        mlp = blk.mlp
        if idx in wrapper.block_set:
            slot = wrapper.block_set[idx]
            w1_l.append((mlp.c_fc.weight.float() + dW1[slot].float()).to(torch.bfloat16))
            b1_l.append((mlp.c_fc.bias.float() + db1[slot].float()).to(torch.bfloat16))
            w2_l.append((mlp.c_proj.weight.float() + dW2[slot].float()).to(torch.bfloat16))
            b2_l.append((mlp.c_proj.bias.float() + db2[slot].float()).to(torch.bfloat16))
        else:
            w1_l.append(mlp.c_fc.weight.to(torch.bfloat16))
            b1_l.append(mlp.c_fc.bias.to(torch.bfloat16))
            w2_l.append(mlp.c_proj.weight.to(torch.bfloat16))
            b2_l.append(mlp.c_proj.bias.to(torch.bfloat16))

    dev = next(wrapper.parameters()).device
    N = int(hb4_cat.shape[1])
    feats_parts = []
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
        for s0 in range(0, N, bs):
            s1 = min(N, s0 + bs)
            x = hb4_cat[:, s0:s1].contiguous()
            for step_i, idx in enumerate(range(first_active, total_blocks)):
                blk = v.transformer.resblocks[idx]
                x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                xl = blk.ln_2(x)
                hm = blk.mlp.gelu(F.linear(xl, w1_l[step_i], b1_l[step_i]))
                x = x + blk.ls_2(F.linear(hm, w2_l[step_i], b2_l[step_i]))
            xf = x.permute(1, 0, 2)
            xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
            xf = v.ln_post(xf)
            if v.proj is not None:
                xf = xf @ v.proj
            feats_parts.append(xf)
    feats_all = torch.cat(feats_parts, dim=0).float()

    accs = {}
    corr_list = []
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        for t, (a0, a1) in enumerate(slices):
            lg = heads[t](feats_all[a0:a1])
            ct = (lg.argmax(dim=-1) == lbl_list[t]).to(torch.uint8)
            corr_list.append(ct)
            accs[TASKS_3[t]] = 100.0 * float(ct.float().mean().item())
    return {"mean": sum(accs.values()) / len(TASKS_3), "per_task": accs, "corr_list": corr_list}


def compute_basis_redundancy(basis_list: Sequence[Tuple[torch.Tensor, ...]]) -> dict:
    """Measure pairwise cosine correlation & effective rank PR across the D control blocks."""
    D = len(basis_list)
    dw1_0, db1_0, dw2_0, _ = basis_list[0]
    n1 = int(dw1_0.numel())
    n2 = n1 + int(db1_0.numel())
    p_tot = n2 + int(dw2_0.numel())
    V = torch.empty((D, p_tot), device=dw1_0.device, dtype=torch.float32)
    for j, (dw1_j, db1_j, dw2_j, _) in enumerate(basis_list):
        row = V[j]
        row[:n1].copy_(dw1_j.reshape(-1))
        row[n1:n2].copy_(db1_j.reshape(-1))
        row[n2:].copy_(dw2_j.reshape(-1))
        row.div_(row.norm().clamp_min(1e-12))
    C = (V @ V.t()).clamp(-1.0, 1.0)
    del V
    if D > 1:
        ti, tj = torch.triu_indices(D, D, offset=1, device=C.device)
        off_abs = C[ti, tj].abs()
        mean_abs_cos = float(off_abs.mean().item())
        max_abs_cos = float(off_abs.max().item())
    else:
        mean_abs_cos, max_abs_cos = 0.0, 0.0
    lam = torch.linalg.eigvalsh(C).clamp_min(0.0)
    tot = lam.sum().clamp_min(1e-12)
    pr = float(((tot * tot) / (lam * lam).sum().clamp_min(1e-24)).item())
    return {
        "dim": int(D),
        "mean_offdiag_abs_cos": mean_abs_cos,
        "max_offdiag_abs_cos": max_abs_cos,
        "basis_effective_rank_PR": pr,
    }


def apply_budget_and_assemble(
    dW1_ta: torch.Tensor,
    db1_ta: torch.Tensor,
    dW2_ta: torch.Tensor,
    db2_ta: torch.Tensor,
    basis_list: Sequence[Tuple[torch.Tensor, ...]],
    lam_vec: torch.Tensor,
    alpha_star: float,
    ta_frob_norm: float,
    eps_budget: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, bool]:
    """
    Assemble dW = dW_TA + sum_j (lam_j - alpha*) * P_j, optionally projecting radially
    to satisfy ||dW - dW_TA||_F / (||dW_TA||_F + eps) <= eps_budget.
    Guarantees BIT-EXACT equivalence with Uniform TA when lam == alpha*.
    """
    p_w1 = torch.zeros_like(dW1_ta)
    p_b1 = torch.zeros_like(db1_ta)
    p_w2 = torch.zeros_like(dW2_ta)
    p_b2 = torch.zeros_like(db2_ta)
    has_pb2 = False
    for j, (dw1_j, db1_j, dw2_j, db2_j) in enumerate(basis_list):
        c = float(lam_vec[j].item()) - alpha_star
        if abs(c) > 1e-7:
            p_w1.add_(dw1_j, alpha=c)
            p_b1.add_(db1_j, alpha=c)
            p_w2.add_(dw2_j, alpha=c)
            if db2_j is not None:
                p_b2.add_(db2_j, alpha=c)
                has_pb2 = True

    sq_sum = (p_w1 * p_w1).sum() + (p_b1 * p_b1).sum() + (p_w2 * p_w2).sum()
    if has_pb2:
        sq_sum = sq_sum + (p_b2 * p_b2).sum()
    rel_pert = float(torch.sqrt(sq_sum).item()) / (ta_frob_norm + 1e-12)
    lam_proj = lam_vec.float().clone()
    projected = False
    if eps_budget is not None and rel_pert > eps_budget + 1e-9:
        scale = eps_budget / rel_pert
        p_w1.mul_(scale)
        p_b1.mul_(scale)
        p_w2.mul_(scale)
        if has_pb2:
            p_b2.mul_(scale)
        lam_proj = alpha_star + scale * (lam_proj - alpha_star)
        rel_pert = float(eps_budget)
        projected = True

    return (
        dW1_ta + p_w1,
        db1_ta + p_b1,
        dW2_ta + p_w2,
        (db2_ta + p_b2) if has_pb2 else db2_ta,
        lam_proj,
        rel_pert,
        projected,
    )


def run_elitist_de(
    eval_inner_fn,
    eval_full_fn,
    dim: int,
    alpha_star: float,
    seeds_init: List[torch.Tensor],
    seed_rng: int = 2026,
    mu: int = 6,
    pop_lam: int = 12,
    n_gens: int = 12,
    reg_coef: float = 0.05,
    lam_max: float = 1.25,
) -> dict:
    """
    Fixed-budget (mu=6, lambda=12, 12 gens) Elitist Differential Evolution with strict
    Full-Dev selection + Uniform TA fallback rule:
      - Requires full-dev macro accuracy >= Uniform TA full-dev macro accuracy
      - Maximizes J_dev(lam) = Acc_macro(lam) - 0.05 * mean((lam - alpha*)^2) among qualifying candidates
      - Falls back strictly to Uniform TA if no candidate qualifies or improves J_dev.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed_rng)

    def _fit_inner(x: torch.Tensor) -> Tuple[float, torch.Tensor, dict]:
        r = eval_inner_fn(x)
        xp = r.get("lam_proj", x)
        pen = reg_coef * float(((xp - alpha_star) ** 2).mean().item())
        return r["mean"] - pen, xp, r

    init_pop: List[torch.Tensor] = [torch.full((dim,), alpha_star, dtype=torch.float32)]
    for s in seeds_init:
        if len(init_pop) < pop_lam:
            init_pop.append(s.clamp(0.0, lam_max).float().clone())
    while len(init_pop) < pop_lam:
        noise = torch.randn(dim, generator=gen) * 0.22
        init_pop.append((alpha_star + noise).clamp(0.0, lam_max))

    evaluated_archive: List[Tuple[float, torch.Tensor]] = []
    pop_scores: List[float] = []
    pop_proj: List[torch.Tensor] = []
    for x in init_pop:
        f_val, xp, _ = _fit_inner(x)
        pop_scores.append(f_val)
        pop_proj.append(xp.clone())
        evaluated_archive.append((f_val, xp.clone()))

    order = sorted(range(len(init_pop)), key=lambda i: pop_scores[i], reverse=True)
    parents = [pop_proj[i].clone() for i in order[:mu]]
    parent_scores = [pop_scores[i] for i in order[:mu]]

    for g in range(n_gens):
        sigma = 0.20 * (1.0 - 0.65 * (g / max(1, n_gens - 1)))
        offspring: List[torch.Tensor] = []
        for k in range(pop_lam):
            p_base = parents[k % mu]
            i1 = int(torch.randint(0, mu, (1,), generator=gen).item())
            i2 = int(torch.randint(0, mu, (1,), generator=gen).item())
            F_de = 0.5 + 0.3 * float(torch.rand(1, generator=gen).item())
            cand = p_base + F_de * (parents[0] - p_base) + F_de * (parents[i1] - parents[i2])
            if float(torch.rand(1, generator=gen).item()) < 0.7:
                cand = cand + torch.randn(dim, generator=gen) * sigma
            cr_mask = torch.rand(dim, generator=gen) < 0.65
            if not bool(cr_mask.any().item()):
                cr_mask[int(torch.randint(0, dim, (1,), generator=gen).item())] = True
            trial = torch.where(cr_mask, cand, p_base).clamp(0.0, lam_max)
            offspring.append(trial)

        off_scores, off_proj = [], []
        for x in offspring:
            f_val, xp, _ = _fit_inner(x)
            off_scores.append(f_val)
            off_proj.append(xp.clone())
            evaluated_archive.append((f_val, xp.clone()))

        comb_x = parents + off_proj
        comb_s = parent_scores + off_scores
        c_ord = sorted(range(len(comb_x)), key=lambda i: comb_s[i], reverse=True)
        parents = [comb_x[i].clone() for i in c_ord[:mu]]
        parent_scores = [comb_s[i] for i in c_ord[:mu]]

    # Deduplicate archive and take Top-10 elites + alpha* + seeds for Full-Dev selection
    evaluated_archive.sort(key=lambda t: t[0], reverse=True)
    x_ta = torch.full((dim,), alpha_star, dtype=torch.float32)
    lock_cands: List[torch.Tensor] = [x_ta] + [s.clamp(0.0, lam_max).float() for s in seeds_init]
    for _, x in evaluated_archive:
        if all(float((x - ex).abs().max().item()) > 1e-4 for ex in lock_cands):
            lock_cands.append(x)
        if len(lock_cands) >= 12:
            break

    r_ta_full = eval_full_fn(x_ta)
    ta_full_acc = r_ta_full["mean"]
    best_full_obj = ta_full_acc
    best_full_res = r_ta_full
    best_x = x_ta.clone()
    best_rel_pert = 0.0
    best_projected = False
    fell_back_to_ta = True

    for x in lock_cands[1:]:
        r_full = eval_full_fn(x)
        xp = r_full.get("lam_proj", x)
        if r_full["mean"] < ta_full_acc - 1e-9:
            continue
        pen = reg_coef * float(((xp - alpha_star) ** 2).mean().item())
        obj = r_full["mean"] - pen
        if obj > best_full_obj + 1e-9:
            best_full_obj = obj
            best_full_res = r_full
            best_x = xp.clone()
            best_rel_pert = float(r_full.get("rel_pert_norm", 0.0))
            best_projected = bool(r_full.get("was_budget_projected", False))
            fell_back_to_ta = False

    return {
        "best_x": best_x,
        "best_full_obj": best_full_obj,
        "best_full_dev": {"mean": best_full_res["mean"], "per_task": best_full_res["per_task"]},
        "rel_pert_norm": best_rel_pert,
        "was_budget_projected": best_projected,
        "fell_back_to_ta": fell_back_to_ta,
        "best_inner_obj": evaluated_archive[0][0],
        "n_inner_evals": len(evaluated_archive),
        "n_full_evals": len(lock_cands),
    }


def make_block_perturbation_eval(
    wrapper,
    heads,
    hb4_data,
    lbl_list,
    dW1_ta,
    db1_ta,
    dW2_ta,
    db2_ta,
    basis_list,
    alpha_star: float,
    ta_frob_norm: float,
    eps_budget: Optional[float] = None,
    bs: int = 2048,
    slices_concat: Optional[Sequence[Tuple[int, int]]] = None,
):
    def _eval(lam_vec: torch.Tensor) -> dict:
        w1, b1, w2, b2, lam_proj, rel_pert, projected = apply_budget_and_assemble(
            dW1_ta, db1_ta, dW2_ta, db2_ta, basis_list, lam_vec, alpha_star, ta_frob_norm, eps_budget=eps_budget
        )
        if slices_concat is not None:
            res = eval_merged_delta_concat(wrapper, heads, hb4_data, slices_concat, lbl_list, w1, b1, w2, b2, bs=bs)
        else:
            res = eval_merged_delta_batched(wrapper, heads, hb4_data, lbl_list, w1, b1, w2, b2, bs=bs)
        res["lam_proj"] = lam_proj
        res["rel_pert_norm"] = rel_pert
        res["was_budget_projected"] = projected
        return res
    return _eval


@torch.no_grad()
def build_official_test_hb4(wrapper, heads: dict, val_preprocess, device: torch.device) -> dict:
    """
    Load 100% FULL OFFICIAL TEST SETS (DTD: 1880, Cars: 8041, MNIST: 10000 -> 19,921 images).
    Called ONLY ONCE in Phase B after all dev solutions are strictly locked.
    """
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    expected_n = {"DTD": 1880, "Cars": 8041, "MNIST": 10000}
    hb4_list, lbl_list = [], []
    for task in TASKS_3:
        ds_obj = get_dataset(task, val_preprocess, location=data_loc, batch_size=256, num_workers=4)
        ds = ds_obj.test_dataset
        n_tot = len(ds)
        assert n_tot == expected_n[task], f"Official test size mismatch for {task}: got {n_tot}, expected {expected_n[task]}"
        loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, num_workers=4)
        lbls, hb4s = [], []
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                b_img, b_lbl = batch[0].to(device), batch[1].long().to(device)
            else:
                b_img, b_lbl = batch["images"].to(device), batch["labels"].long().to(device)
            hb4s.append(wrapper.extract_b4(b_img, use_bf16=True).cpu())
            lbls.append(b_lbl)
        hb4_t = torch.cat(hb4s, dim=1).to(torch.bfloat16)
        lbl_t = torch.cat(lbls, dim=0)
        assert hb4_t.shape[1] == expected_n[task] and int(lbl_t.numel()) == expected_n[task]
        hb4_list.append(hb4_t)
        lbl_list.append(lbl_t)
    return {"heads": [heads[t] for t in TASKS_3], "hb4_list": hb4_list, "lbl_list": lbl_list}


def paired_test_vs_ref(cand_corr: Sequence[torch.Tensor], ref_corr: Sequence[torch.Tensor], n_per_task: Sequence[int]) -> dict:
    T = len(TASKS_3)
    per_task = {}
    n10_l, n01_l = [], []
    for t in range(T):
        cc = cand_corr[t]
        rc = ref_corr[t]
        n10 = int(((rc == 1) & (cc == 0)).sum().item())  # ref right, cand wrong (cand drop)
        n01 = int(((rc == 0) & (cc == 1)).sum().item())  # ref wrong, cand right (cand gain)
        n10_l.append(n10)
        n01_l.append(n01)
        nd = n10 + n01
        p_mc = min(1.0, 2.0 * exact_binom_sf(max(n10, n01), nd)) if nd > 0 else 1.0
        delta_t = 100.0 * (n01 - n10) / float(n_per_task[t])
        per_task[TASKS_3[t]] = {"delta_pp": delta_t, "n10_drop": n10, "n01_gain": n01, "p_mcnemar": p_mc}
    boot = exact_stratified_boot_delta_mean(n10_l, n01_l, n_per_task, B=5000, seed=2026)
    return {"per_task": per_task, "macro_bootstrap": boot}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[
            "/root/autodl-tmp/mhron_v50/results/lor_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results_diag_unshackled/lor_16d_unshackled_64x32_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/euc_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/nogeom_cc_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/rand_part_checkpoint.pt",
        ],
    )
    parser.add_argument("--rankings", type=str, default="/root/autodl-tmp/mhron_v50/results/p2_rankings.pt")
    parser.add_argument("--out_locked", type=str, default="/root/autodl-tmp/mhron_v50/results/p3_dev_locked_solutions.pt")
    parser.add_argument("--out", type=str, default="/root/autodl-tmp/mhron_v50/results/v50_sealoff_p3_ec_test.json")
    parser.add_argument("--eps_budget", type=float, default=0.35)
    parser.add_argument("--bs", type=int, default=1536)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_phase0_bundle(device=device)
    deltas = load_full_expert_deltas(bundle, device=device)
    wrapper = bundle["wrapper"]
    T, L = len(TASKS_3), len(TARGET_BLOCKS)

    ranks_data = torch.load(args.rankings, map_location="cpu", weights_only=False)
    alpha_star = float(ranks_data["alpha_star_dev"])
    assert 0.0 <= alpha_star <= 1.25, f"alpha_star={alpha_star} must be inside [0.0, 1.25]"

    heads = {}
    for task in TASKS_3:
        hp = f"/root/autodl-tmp/mhron_v40/cache/heads/head_{task}Val.pt"
        heads[task] = torch.load(hp, map_location=device, weights_only=False)
        heads[task].eval()

    # =========================================================================
    # PHASE A: STRICTLY DEV-ONLY EC OPTIMIZATION & SOLUTION LOCKING
    # =========================================================================
    print(f"PHASE A: Loading Full Dev (excluding DTD dup -> 6,189 imgs), alpha*={alpha_star:.2f}, eps_budget={args.eps_budget:.2f}...", flush=True)
    dev_probe = build_full_dev_hb4(wrapper, heads, bundle["val_preprocess"], device)
    dtd_excluded_dups = dev_probe["dtd_excluded_dups"]
    hb4_full_list = [dev_probe["hb4_all"][:, s0:s1] for s0, s1 in dev_probe["slices"]]
    lbl_full_list = dev_probe["lbl_list"]
    head_list = dev_probe["heads"]

    # Deterministic class-stratified inner-dev slice shared with Pillar 2: DTD 375 + Cars 814 + 100/class MNIST 1,000 = 2,189 imgs
    mnist_strat_idx = ranks_data["mnist_strat_idx"].to(device)
    hb4_inner_list = [hb4_full_list[0], hb4_full_list[1], hb4_full_list[2][:, mnist_strat_idx]]
    lbl_inner_list = [lbl_full_list[0], lbl_full_list[1], lbl_full_list[2][mnist_strat_idx]]
    hb4_inner_cat = torch.cat(hb4_inner_list, dim=1).contiguous()
    n_in = [int(x.numel()) for x in lbl_inner_list]
    slices_inner = [(0, n_in[0]), (n_in[0], n_in[0] + n_in[1]), (n_in[0] + n_in[1], sum(n_in))]
    bs_inner = 2500

    dW1_ta = alpha_star * deltas["exp_dW1"].sum(dim=0)
    db1_ta = alpha_star * deltas["exp_db1"].sum(dim=0)
    dW2_ta = alpha_star * deltas["exp_dW2"].sum(dim=0)
    db2_ta = alpha_star * deltas["exp_db2"].sum(dim=0)
    ta_frob_norm = float(torch.sqrt((dW1_ta ** 2).sum() + (db1_ta ** 2).sum() + (dW2_ta ** 2).sum() + (db2_ta ** 2).sum()).item())

    act_dW1 = (deltas["exp_dW1"] - deltas["res_dW1"]).float()
    act_db1 = (deltas["exp_db1"] - deltas["res_db1"]).float()
    act_dW2 = (deltas["exp_dW2"] - deltas["res_dW2"]).float()
    tot_act_energy = float((act_dW1 ** 2).sum().item() + (act_db1 ** 2).sum().item() + (act_dW2 ** 2).sum().item())

    os.makedirs(os.path.dirname(os.path.abspath(args.out_locked)), exist_ok=True)
    locked_deltas: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    phaseA_log = {
        "alpha_star_dev": alpha_star,
        "eps_rel_pert_budget": float(args.eps_budget),
        "dtd_dev_excluded_dups": dtd_excluded_dups,
        "full_dev_selection_note": "Full Dev (6,189 imgs) re-ranking is model selection, not independent validation; Official Test (19,921 imgs) is the sole independent generalization test.",
        "fairness_protocol": "Fair controls and per-model region/layer-region reweighting ALL operate strictly on attributed/active MLP updates (W1, b1, W2) with residual, Null (where applicable), and db2 locked at alpha*, under identical relative Frobenius perturbation budget eps=0.35. Unconstrained full-delta TaskScalar is isolated separately under reference_unconstrained.",
        "reference_unconstrained": {},
        "fair_controls": {},
        "models": {},
    }
    if args.resume and os.path.exists(args.out_locked):
        ckpt_res = torch.load(args.out_locked, map_location="cpu", weights_only=False)
        phaseA_log = ckpt_res.get("phaseA_log", phaseA_log)
        locked_deltas = ckpt_res.get("locked_deltas", locked_deltas)
        del ckpt_res
        print(f"[RESUME] Loaded {len(locked_deltas)} locked solutions from {args.out_locked}", flush=True)

    # Baseline Uniform TA on Full Dev
    if args.resume and "Uniform_TA" in locked_deltas and "Uniform_TA" in phaseA_log.get("fair_controls", {}):
        ta_dev_res = phaseA_log["fair_controls"]["Uniform_TA"]["dev"]
        print(f"  [RESUME] Uniform_TA: {ta_dev_res['mean']:.3f}%", flush=True)
    else:
        ta_dev_res = eval_merged_delta_batched(wrapper, head_list, hb4_full_list, lbl_full_list, dW1_ta, db1_ta, dW2_ta, db2_ta, bs=args.bs)
        locked_deltas["Uniform_TA"] = (dW1_ta.cpu(), db1_ta.cpu(), dW2_ta.cpu(), db2_ta.cpu())
        phaseA_log["fair_controls"]["Uniform_TA"] = {"dev": {"mean": ta_dev_res["mean"], "per_task": ta_dev_res["per_task"]}, "rel_pert_norm": 0.0}
        print(f"  [Dev] Uniform_TA: {ta_dev_res['mean']:.3f}% {ta_dev_res['per_task']}", flush=True)

    # Separate Unconstrained Reference: Ref_TaskScalar_Unconstrained (D = 3, full exp incl. db2, eps=None)
    if args.resume and "Ref_TaskScalar_Unconstrained" in locked_deltas and "Ref_TaskScalar_Unconstrained" in phaseA_log.get("reference_unconstrained", {}):
        ref_ts_x = torch.tensor(phaseA_log["reference_unconstrained"]["Ref_TaskScalar_Unconstrained"]["best_x"], dtype=torch.float32)
        print(f"  [RESUME] Ref_TaskScalar_Unconstrained: {phaseA_log['reference_unconstrained']['Ref_TaskScalar_Unconstrained']['dev']['mean']:.3f}%", flush=True)
    else:
        ref_ts_basis = [
            (deltas["exp_dW1"][t].float(), deltas["exp_db1"][t].float(), deltas["exp_dW2"][t].float(), deltas["exp_db2"][t].float())
            for t in range(T)
        ]
        ref_ts_res = run_elitist_de(
            make_block_perturbation_eval(wrapper, head_list, hb4_inner_cat, lbl_inner_list, dW1_ta, db1_ta, dW2_ta, db2_ta, ref_ts_basis, alpha_star, ta_frob_norm, eps_budget=None, bs=bs_inner, slices_concat=slices_inner),
            make_block_perturbation_eval(wrapper, head_list, hb4_full_list, lbl_full_list, dW1_ta, db1_ta, dW2_ta, db2_ta, ref_ts_basis, alpha_star, ta_frob_norm, eps_budget=None, bs=args.bs),
            dim=len(ref_ts_basis), alpha_star=alpha_star, seeds_init=[], seed_rng=2026,
        )
        w1_rts, b1_rts, w2_rts, b2_rts, _, rts_rel, _ = apply_budget_and_assemble(
            dW1_ta, db1_ta, dW2_ta, db2_ta, ref_ts_basis, ref_ts_res["best_x"], alpha_star, ta_frob_norm, eps_budget=None
        )
        locked_deltas["Ref_TaskScalar_Unconstrained"] = (w1_rts.cpu(), b1_rts.cpu(), w2_rts.cpu(), b2_rts.cpu())
        phaseA_log["reference_unconstrained"]["Ref_TaskScalar_Unconstrained"] = {
            "dim": len(ref_ts_basis), "best_x": ref_ts_res["best_x"].tolist(),
            "carrier": "full_expert_delta_incl_residual_and_db2", "eps_budget": None,
            "rel_pert_norm": rts_rel, "fell_back_to_ta": ref_ts_res["fell_back_to_ta"], "dev": ref_ts_res["best_full_dev"],
        }
        ref_ts_x = ref_ts_res["best_x"]
        print(f"  [Dev][Ref] Ref_TaskScalar_Unconstrained (D=3, full, unconst, rel={rts_rel:.3f}): {ref_ts_res['best_full_dev']['mean']:.3f}% {ref_ts_res['best_full_dev']['per_task']}", flush=True)
        del ref_ts_basis
        torch.cuda.empty_cache()

    # Fair Control 1: Fair_TaskScalar_Active (D = 3, act_dW1/db1/dW2 only, res & db2 locked at alpha*, eps_budget = 0.35)
    if args.resume and "Fair_TaskScalar_Active" in locked_deltas and "Fair_TaskScalar_Active" in phaseA_log.get("fair_controls", {}):
        fts_best_x = torch.tensor(phaseA_log["fair_controls"]["Fair_TaskScalar_Active"]["best_x"], dtype=torch.float32)
        print(f"  [RESUME] Fair_TaskScalar_Active: {phaseA_log['fair_controls']['Fair_TaskScalar_Active']['dev']['mean']:.3f}%", flush=True)
    else:
        fts_basis = [(act_dW1[t], act_db1[t], act_dW2[t], None) for t in range(T)]
        fts_red = compute_basis_redundancy(fts_basis)
        fts_res = run_elitist_de(
            make_block_perturbation_eval(wrapper, head_list, hb4_inner_cat, lbl_inner_list, dW1_ta, db1_ta, dW2_ta, db2_ta, fts_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=bs_inner, slices_concat=slices_inner),
            make_block_perturbation_eval(wrapper, head_list, hb4_full_list, lbl_full_list, dW1_ta, db1_ta, dW2_ta, db2_ta, fts_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=args.bs),
            dim=len(fts_basis), alpha_star=alpha_star, seeds_init=[ref_ts_x.clone()], seed_rng=2026,
        )
        w1_fts, b1_fts, w2_fts, b2_fts, _, fts_rel, _ = apply_budget_and_assemble(
            dW1_ta, db1_ta, dW2_ta, db2_ta, fts_basis, fts_res["best_x"], alpha_star, ta_frob_norm, eps_budget=args.eps_budget
        )
        locked_deltas["Fair_TaskScalar_Active"] = (w1_fts.cpu(), b1_fts.cpu(), w2_fts.cpu(), b2_fts.cpu())
        phaseA_log["fair_controls"]["Fair_TaskScalar_Active"] = {
            "dim": len(fts_basis), "controlled_energy_frac": 1.0, "basis_redundancy": fts_red,
            "carrier": "active_W1_b1_W2_only__res_db2_locked", "eps_budget": float(args.eps_budget),
            "best_x": fts_res["best_x"].tolist(), "rel_pert_norm": fts_rel,
            "was_budget_projected": fts_res["was_budget_projected"],
            "fell_back_to_ta": fts_res["fell_back_to_ta"], "dev": fts_res["best_full_dev"],
        }
        fts_best_x = fts_res["best_x"]
        print(f"  [Dev][Fair] Fair_TaskScalar_Active (D=3, e_frac=1.000, rel={fts_rel:.3f}, proj={fts_res['was_budget_projected']}): {fts_res['best_full_dev']['mean']:.3f}% {fts_res['best_full_dev']['per_task']}", flush=True)
        del fts_basis
        torch.cuda.empty_cache()

    # Fair Control 2: Fair_LayerTask_Active (D = 24, act_dW1/db1/dW2 only, res & db2 locked at alpha*, eps_budget = 0.35)
    if args.resume and "Fair_LayerTask_Active" in locked_deltas and "Fair_LayerTask_Active" in phaseA_log.get("fair_controls", {}):
        flt_best_x = torch.tensor(phaseA_log["fair_controls"]["Fair_LayerTask_Active"]["best_x"], dtype=torch.float32)
        print(f"  [RESUME] Fair_LayerTask_Active: {phaseA_log['fair_controls']['Fair_LayerTask_Active']['dev']['mean']:.3f}%", flush=True)
    else:
        flt_basis = []
        for t in range(T):
            for l in range(L):
                z1 = torch.zeros_like(dW1_ta); z1[l] = act_dW1[t, l]
                zb1 = torch.zeros_like(db1_ta); zb1[l] = act_db1[t, l]
                z2 = torch.zeros_like(dW2_ta); z2[l] = act_dW2[t, l]
                flt_basis.append((z1, zb1, z2, None))
        flt_red = compute_basis_redundancy(flt_basis)
        flt_seeds = [torch.cat([torch.full((L,), fts_best_x[t].item()) for t in range(T)])]
        flt_res = run_elitist_de(
            make_block_perturbation_eval(wrapper, head_list, hb4_inner_cat, lbl_inner_list, dW1_ta, db1_ta, dW2_ta, db2_ta, flt_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=bs_inner, slices_concat=slices_inner),
            make_block_perturbation_eval(wrapper, head_list, hb4_full_list, lbl_full_list, dW1_ta, db1_ta, dW2_ta, db2_ta, flt_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=args.bs),
            dim=len(flt_basis), alpha_star=alpha_star, seeds_init=flt_seeds, seed_rng=2026,
        )
        w1_flt, b1_flt, w2_flt, b2_flt, _, flt_rel, _ = apply_budget_and_assemble(
            dW1_ta, db1_ta, dW2_ta, db2_ta, flt_basis, flt_res["best_x"], alpha_star, ta_frob_norm, eps_budget=args.eps_budget
        )
        locked_deltas["Fair_LayerTask_Active"] = (w1_flt.cpu(), b1_flt.cpu(), w2_flt.cpu(), b2_flt.cpu())
        phaseA_log["fair_controls"]["Fair_LayerTask_Active"] = {
            "dim": len(flt_basis), "controlled_energy_frac": 1.0, "basis_redundancy": flt_red,
            "carrier": "active_W1_b1_W2_only__res_db2_locked", "eps_budget": float(args.eps_budget),
            "best_x": flt_res["best_x"].tolist(), "rel_pert_norm": flt_rel,
            "was_budget_projected": flt_res["was_budget_projected"],
            "fell_back_to_ta": flt_res["fell_back_to_ta"], "dev": flt_res["best_full_dev"],
        }
        flt_best_x = flt_res["best_x"]
        print(f"  [Dev][Fair] Fair_LayerTask_Active (D=24, e_frac=1.000, rel={flt_rel:.3f}, proj={flt_res['was_budget_projected']}): {flt_res['best_full_dev']['mean']:.3f}% {flt_res['best_full_dev']['per_task']}", flush=True)
        del flt_basis
        torch.cuda.empty_cache()
        torch.save({"phaseA_log": phaseA_log, "locked_deltas": locked_deltas}, args.out_locked)

    # All 5 Models: Matched Fair Non-Null Task/LayerTask Controls, Causal-Prune-Only, EC-Region (t,u), EC-LayerRegion (t,l,u)
    model_tags: List[str] = []
    for cp in args.ckpts:
        cp_meta = torch.load(cp, map_location="cpu", weights_only=False)
        tag_probe = cp_meta.get("args", {}).get("tag", os.path.basename(cp))
        del cp_meta
        model_tags.append(tag_probe)
        req_keys = (
            f"{tag_probe}__Fair_TaskScalar_NonNull",
            f"{tag_probe}__Fair_LayerTask_NonNull",
            f"{tag_probe}__CausalPrune",
            f"{tag_probe}__EC_Region",
            f"{tag_probe}__EC_LayerRegion",
        )
        if args.resume and tag_probe in phaseA_log.get("models", {}) and all(k in locked_deltas for k in req_keys):
            print(f"\n[RESUME] Skipping completed model [{tag_probe}]", flush=True)
            continue

        tm = time.time()
        model = load_ckpt_and_route(cp, bundle, device)
        tag = model["tag"]
        a_hard = model["as_ev"]["a_hard_reg"].float().view(T, L, 3072, -1).clone()
        a_null = model["as_ev"]["a_hard_null"].float().view(T, L, 3072).clone()
        del model
        torch.cuda.empty_cache()
        cons_err = float((a_hard.sum(dim=-1) + a_null - 1.0).abs().max().item())
        assert cons_err < 1e-5, f"Additive partition conservation violated for {tag}: {cons_err}"
        m_rank = ranks_data["models"][tag]
        print(f"\n[Dev EC] [{tag}] (partition cons_err={cons_err:.2e})...", flush=True)

        attr_mass = a_hard.sum(dim=-1).clamp(0.0, 1.0)  # [T, L, 3072] == 1 - a_null on active neurons
        zero_null_carrier = float(a_null[bundle["act_mask"].bool().view(T, L, 3072)].abs().max().item()) < 1e-4

        # Matched Fair TaskScalar (D=3) & LayerTask (D=24) on exact non-null attributed active carrier (res, null, db2 locked at alpha*)
        if zero_null_carrier:
            locked_deltas[f"{tag}__Fair_TaskScalar_NonNull"] = locked_deltas["Fair_TaskScalar_Active"]
            locked_deltas[f"{tag}__Fair_LayerTask_NonNull"] = locked_deltas["Fair_LayerTask_Active"]
            fts_nn_log = dict(phaseA_log["fair_controls"]["Fair_TaskScalar_Active"])
            fts_nn_log["reused_fair_active_zero_null"] = True
            flt_nn_log = dict(phaseA_log["fair_controls"]["Fair_LayerTask_Active"])
            flt_nn_log["reused_fair_active_zero_null"] = True
            print(f"  [{tag}] Matched NonNull TaskScalar/LayerTask: exact zero-Null match -> reused Fair_Active", flush=True)
        else:
            nn_ts_basis = []
            nn_ts_e = 0.0
            for t in range(T):
                am = attr_mass[t]
                z1 = am.unsqueeze(-1) * act_dW1[t]
                zb1 = am * act_db1[t]
                z2 = am.unsqueeze(1) * act_dW2[t]
                nn_ts_basis.append((z1, zb1, z2, None))
                nn_ts_e += float((z1 ** 2).sum().item() + (zb1 ** 2).sum().item() + (z2 ** 2).sum().item())
            nn_ts_red = compute_basis_redundancy(nn_ts_basis)
            nn_ts_res = run_elitist_de(
                make_block_perturbation_eval(wrapper, head_list, hb4_inner_cat, lbl_inner_list, dW1_ta, db1_ta, dW2_ta, db2_ta, nn_ts_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=bs_inner, slices_concat=slices_inner),
                make_block_perturbation_eval(wrapper, head_list, hb4_full_list, lbl_full_list, dW1_ta, db1_ta, dW2_ta, db2_ta, nn_ts_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=args.bs),
                dim=len(nn_ts_basis), alpha_star=alpha_star, seeds_init=[fts_best_x.clone()], seed_rng=2026,
            )
            w1_nnt, b1_nnt, w2_nnt, b2_nnt, _, nnt_rel, _ = apply_budget_and_assemble(
                dW1_ta, db1_ta, dW2_ta, db2_ta, nn_ts_basis, nn_ts_res["best_x"], alpha_star, ta_frob_norm, eps_budget=args.eps_budget
            )
            locked_deltas[f"{tag}__Fair_TaskScalar_NonNull"] = (w1_nnt.cpu(), b1_nnt.cpu(), w2_nnt.cpu(), b2_nnt.cpu())
            fts_nn_log = {
                "dim": len(nn_ts_basis), "controlled_energy_frac": nn_ts_e / max(tot_act_energy, 1e-12),
                "basis_redundancy": nn_ts_red, "reused_fair_active_zero_null": False,
                "best_x": nn_ts_res["best_x"].tolist(), "rel_pert_norm": nnt_rel,
                "was_budget_projected": nn_ts_res["was_budget_projected"],
                "fell_back_to_ta": nn_ts_res["fell_back_to_ta"], "dev": nn_ts_res["best_full_dev"],
            }
            print(f"  [{tag}] Fair_TaskScalar_NonNull (D=3, e_frac={fts_nn_log['controlled_energy_frac']:.3f}, rel={nnt_rel:.3f}): {nn_ts_res['best_full_dev']['mean']:.3f}%", flush=True)
            del nn_ts_basis
            torch.cuda.empty_cache()

            nn_lt_basis = []
            nn_lt_e = 0.0
            for t in range(T):
                for l in range(L):
                    am = attr_mass[t, l]
                    z1 = torch.zeros_like(dW1_ta); z1[l] = am.unsqueeze(-1) * act_dW1[t, l]
                    zb1 = torch.zeros_like(db1_ta); zb1[l] = am * act_db1[t, l]
                    z2 = torch.zeros_like(dW2_ta); z2[l] = am.unsqueeze(0) * act_dW2[t, l]
                    nn_lt_basis.append((z1, zb1, z2, None))
                    nn_lt_e += float((z1 ** 2).sum().item() + (zb1 ** 2).sum().item() + (z2 ** 2).sum().item())
            nn_lt_red = compute_basis_redundancy(nn_lt_basis)
            nn_lt_seeds = [
                torch.cat([torch.full((L,), nn_ts_res["best_x"][t].item()) for t in range(T)]),
                flt_best_x.clone(),
            ]
            nn_lt_res = run_elitist_de(
                make_block_perturbation_eval(wrapper, head_list, hb4_inner_cat, lbl_inner_list, dW1_ta, db1_ta, dW2_ta, db2_ta, nn_lt_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=bs_inner, slices_concat=slices_inner),
                make_block_perturbation_eval(wrapper, head_list, hb4_full_list, lbl_full_list, dW1_ta, db1_ta, dW2_ta, db2_ta, nn_lt_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=args.bs),
                dim=len(nn_lt_basis), alpha_star=alpha_star, seeds_init=nn_lt_seeds, seed_rng=2026,
            )
            w1_nnl, b1_nnl, w2_nnl, b2_nnl, _, nnl_rel, _ = apply_budget_and_assemble(
                dW1_ta, db1_ta, dW2_ta, db2_ta, nn_lt_basis, nn_lt_res["best_x"], alpha_star, ta_frob_norm, eps_budget=args.eps_budget
            )
            locked_deltas[f"{tag}__Fair_LayerTask_NonNull"] = (w1_nnl.cpu(), b1_nnl.cpu(), w2_nnl.cpu(), b2_nnl.cpu())
            flt_nn_log = {
                "dim": len(nn_lt_basis), "controlled_energy_frac": nn_lt_e / max(tot_act_energy, 1e-12),
                "basis_redundancy": nn_lt_red, "reused_fair_active_zero_null": False,
                "best_x": nn_lt_res["best_x"].tolist(), "rel_pert_norm": nnl_rel,
                "was_budget_projected": nn_lt_res["was_budget_projected"],
                "fell_back_to_ta": nn_lt_res["fell_back_to_ta"], "dev": nn_lt_res["best_full_dev"],
            }
            print(f"  [{tag}] Fair_LayerTask_NonNull (D=24, e_frac={flt_nn_log['controlled_energy_frac']:.3f}, rel={nnl_rel:.3f}): {nn_lt_res['best_full_dev']['mean']:.3f}%", flush=True)
            del nn_lt_basis
            torch.cuda.empty_cache()

        # Zero-search Causal-Prune-Only on Full Dev: prune (t, l, u) with cat in {true_conflict, harmful_to_merge}
        best_prune_obj = -1e9
        best_prune_rule = "none"
        best_prune_deltas = (dW1_ta, db1_ta, dW2_ta, db2_ta)
        best_prune_dev = {"mean": ta_dev_res["mean"], "per_task": ta_dev_res["per_task"]}
        best_prune_rel = 0.0
        prune_details = {}
        for lvl_name, cat_key in (("bh10", "cat_bh10"), ("raw05", "cat_raw")):
            dw1_p, db1_p, dw2_p = dW1_ta.clone(), db1_ta.clone(), dW2_ta.clone()
            n_pruned = 0
            for r in m_rank["tlu_ranked"]:
                if r[cat_key] in ("true_conflict", "harmful_to_merge"):
                    bt, bl, bu = r["t"], r["l"], r["u"]
                    au = a_hard[bt, bl, :, bu]
                    dw1_p[bl] = dw1_p[bl] - alpha_star * (au.unsqueeze(-1) * act_dW1[bt, bl])
                    db1_p[bl] = db1_p[bl] - alpha_star * (au * act_db1[bt, bl])
                    dw2_p[bl] = dw2_p[bl] - alpha_star * (au.unsqueeze(0) * act_dW2[bt, bl])
                    n_pruned += 1
            rel_p = float(torch.sqrt(((dw1_p - dW1_ta) ** 2).sum() + ((db1_p - db1_ta) ** 2).sum() + ((dw2_p - dW2_ta) ** 2).sum()).item()) / (ta_frob_norm + 1e-12)
            r_p = eval_merged_delta_batched(wrapper, head_list, hb4_full_list, lbl_full_list, dw1_p, db1_p, dw2_p, db2_ta, bs=args.bs)
            prune_details[lvl_name] = {"n_pruned": n_pruned, "rel_pert_norm": rel_p, "mean": r_p["mean"], "per_task": r_p["per_task"]}
            if r_p["mean"] > best_prune_obj:
                best_prune_obj = r_p["mean"]
                best_prune_rule = lvl_name
                best_prune_deltas = (dw1_p, db1_p, dw2_p, db2_ta)
                best_prune_dev = {"mean": r_p["mean"], "per_task": r_p["per_task"]}
                best_prune_rel = rel_p

        locked_deltas[f"{tag}__CausalPrune"] = tuple(x.cpu() for x in best_prune_deltas)
        print(f"  [{tag}] Causal-Prune-Only ({best_prune_rule}, rel={best_prune_rel:.3f}): {best_prune_dev['mean']:.3f}%", flush=True)

        # 1) EC-Region (t, u), strictly D = 32 unique capability blocks
        tu_top = m_rank["tu_ranked"][:32]
        assert len({(r["t"], r["u"]) for r in tu_top}) == len(tu_top) == 32, f"Expected 32 unique (t,u) blocks for {tag}"
        tu_basis = []
        seed_a_tu, seed_b_tu = [], []
        tu_energy_ctrl = 0.0
        for r in tu_top:
            bt, bu = r["t"], r["u"]
            au = a_hard[bt, :, :, bu]  # [L, 3072]
            z1 = au.unsqueeze(-1) * act_dW1[bt]
            zb1 = au * act_db1[bt]
            z2 = au.unsqueeze(1) * act_dW2[bt]
            tu_basis.append((z1, zb1, z2, None))
            tu_energy_ctrl += float((z1 ** 2).sum().item() + (zb1 ** 2).sum().item() + (z2 ** 2).sum().item())
            if r["cat_raw"] in ("true_conflict", "harmful_to_merge"):
                seed_a_tu.append(0.0); seed_b_tu.append(0.25)
            elif r["cat_raw"] in ("source_beneficial", "shared_beneficial"):
                seed_a_tu.append(0.85); seed_b_tu.append(0.85)
            else:
                seed_a_tu.append(alpha_star); seed_b_tu.append(alpha_star)

        tu_red = compute_basis_redundancy(tu_basis)
        ec_tu_res = run_elitist_de(
            make_block_perturbation_eval(wrapper, head_list, hb4_inner_cat, lbl_inner_list, dW1_ta, db1_ta, dW2_ta, db2_ta, tu_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=bs_inner, slices_concat=slices_inner),
            make_block_perturbation_eval(wrapper, head_list, hb4_full_list, lbl_full_list, dW1_ta, db1_ta, dW2_ta, db2_ta, tu_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=args.bs),
            dim=len(tu_basis), alpha_star=alpha_star,
            seeds_init=[torch.tensor(seed_a_tu), torch.tensor(seed_b_tu)],
            seed_rng=2026,
        )
        w1_tu, b1_tu, w2_tu, b2_tu, _, rel_tu_chk, _ = apply_budget_and_assemble(
            dW1_ta, db1_ta, dW2_ta, db2_ta, tu_basis, ec_tu_res["best_x"], alpha_star, ta_frob_norm, eps_budget=args.eps_budget
        )
        locked_deltas[f"{tag}__EC_Region"] = (w1_tu.cpu(), b1_tu.cpu(), w2_tu.cpu(), b2_tu.cpu())
        tu_efrac = tu_energy_ctrl / max(tot_act_energy, 1e-12)
        tu_dim = len(tu_basis)
        print(
            f"  [{tag}] EC-Region (D={tu_dim}, e_frac={tu_efrac:.3f}, rel={rel_tu_chk:.3f}, "
            f"PR={tu_red['basis_effective_rank_PR']:.1f}, fb={ec_tu_res['fell_back_to_ta']}): "
            f"{ec_tu_res['best_full_dev']['mean']:.3f}% {ec_tu_res['best_full_dev']['per_task']}",
            flush=True,
        )
        del tu_basis
        torch.cuda.empty_cache()

        # 2) EC-LayerRegion (t, l, u), strictly D = 32 unique capability blocks
        tlu_top = m_rank["tlu_ranked"][:32]
        assert len({(r["t"], r["l"], r["u"]) for r in tlu_top}) == len(tlu_top) == 32, f"Expected 32 unique (t,l,u) blocks for {tag}"
        tlu_basis = []
        seed_a_tlu, seed_b_tlu = [], []
        tlu_energy_ctrl = 0.0
        for r in tlu_top:
            bt, bl, bu = r["t"], r["l"], r["u"]
            au = a_hard[bt, bl, :, bu]
            z1 = torch.zeros_like(dW1_ta); z1[bl] = au.unsqueeze(-1) * act_dW1[bt, bl]
            zb1 = torch.zeros_like(db1_ta); zb1[bl] = au * act_db1[bt, bl]
            z2 = torch.zeros_like(dW2_ta); z2[bl] = au.unsqueeze(0) * act_dW2[bt, bl]
            tlu_basis.append((z1, zb1, z2, None))
            tlu_energy_ctrl += float((z1 ** 2).sum().item() + (zb1 ** 2).sum().item() + (z2 ** 2).sum().item())
            if r["cat_raw"] in ("true_conflict", "harmful_to_merge"):
                seed_a_tlu.append(0.0); seed_b_tlu.append(0.25)
            elif r["cat_raw"] in ("source_beneficial", "shared_beneficial"):
                seed_a_tlu.append(0.85); seed_b_tlu.append(0.85)
            else:
                seed_a_tlu.append(alpha_star); seed_b_tlu.append(alpha_star)

        tlu_red = compute_basis_redundancy(tlu_basis)
        ec_tlu_res = run_elitist_de(
            make_block_perturbation_eval(wrapper, head_list, hb4_inner_cat, lbl_inner_list, dW1_ta, db1_ta, dW2_ta, db2_ta, tlu_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=bs_inner, slices_concat=slices_inner),
            make_block_perturbation_eval(wrapper, head_list, hb4_full_list, lbl_full_list, dW1_ta, db1_ta, dW2_ta, db2_ta, tlu_basis, alpha_star, ta_frob_norm, eps_budget=args.eps_budget, bs=args.bs),
            dim=len(tlu_basis), alpha_star=alpha_star,
            seeds_init=[torch.tensor(seed_a_tlu), torch.tensor(seed_b_tlu)],
            seed_rng=2026,
        )
        w1_tlu, b1_tlu, w2_tlu, b2_tlu, _, rel_tlu_chk, _ = apply_budget_and_assemble(
            dW1_ta, db1_ta, dW2_ta, db2_ta, tlu_basis, ec_tlu_res["best_x"], alpha_star, ta_frob_norm, eps_budget=args.eps_budget
        )
        locked_deltas[f"{tag}__EC_LayerRegion"] = (w1_tlu.cpu(), b1_tlu.cpu(), w2_tlu.cpu(), b2_tlu.cpu())
        tlu_efrac = tlu_energy_ctrl / max(tot_act_energy, 1e-12)
        tlu_dim = len(tlu_basis)
        print(
            f"  [{tag}] EC-LayerRegion (D={tlu_dim}, e_frac={tlu_efrac:.3f}, rel={rel_tlu_chk:.3f}, "
            f"PR={tlu_red['basis_effective_rank_PR']:.1f}, fb={ec_tlu_res['fell_back_to_ta']}): "
            f"{ec_tlu_res['best_full_dev']['mean']:.3f}% ({time.time()-tm:.1f}s)",
            flush=True,
        )

        phaseA_log["models"][tag] = {
            "partition_cons_err": cons_err,
            "method_role": "Capability-region parameter reweighting (top-32 causal-impact blocks; not full capability hybridization)",
            "fair_task_scalar_non_null": fts_nn_log,
            "fair_layer_task_non_null": flt_nn_log,
            "causal_prune": {"selected_rule": best_prune_rule, "rel_pert_norm": best_prune_rel, "rules": prune_details, "dev": best_prune_dev},
            "ec_region": {
                "dim": tu_dim, "controlled_energy_frac": tu_efrac,
                "basis_redundancy": tu_red,
                "rel_pert_norm": rel_tu_chk, "was_budget_projected": ec_tu_res["was_budget_projected"],
                "fell_back_to_ta": ec_tu_res["fell_back_to_ta"],
                "best_x": ec_tu_res["best_x"].tolist(), "dev": ec_tu_res["best_full_dev"],
            },
            "ec_layer_region": {
                "dim": tlu_dim, "controlled_energy_frac": tlu_efrac,
                "basis_redundancy": tlu_red,
                "rel_pert_norm": rel_tlu_chk, "was_budget_projected": ec_tlu_res["was_budget_projected"],
                "fell_back_to_ta": ec_tlu_res["fell_back_to_ta"],
                "best_x": ec_tlu_res["best_x"].tolist(), "dev": ec_tlu_res["best_full_dev"],
            },
        }
        del tlu_basis, a_hard, a_null
        gc.collect()
        torch.cuda.empty_cache()
        torch.save({"phaseA_log": phaseA_log, "locked_deltas": locked_deltas}, args.out_locked)

    torch.save({"phaseA_log": phaseA_log, "locked_deltas": locked_deltas}, args.out_locked)
    print(f"\nPHASE A LOCKED & SAVED -> {args.out_locked} ({time.time()-t0:.1f}s)", flush=True)

    # Free dev GPU & Phase 0 fingerprint tensors cleanly before loading Full Official Test (19,921 imgs)
    n_dev_per_task = list(dev_probe["n_per_task"])
    del hb4_full_list, hb4_inner_list, hb4_inner_cat, dev_probe, act_dW1, act_db1, act_dW2
    for bk in ("A_fp", "B_fp_bf16", "H0_mid", "H0_last", "cache"):
        if bk in bundle:
            del bundle[bk]
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE B: SINGLE LOCKED EVALUATION ON FULL OFFICIAL TEST (19,921 IMAGES)
    # =========================================================================
    print("\nPHASE B: Loading 100% FULL OFFICIAL TEST (DTD:1880, Cars:8041, MNIST:10000 -> 19,921 imgs)...", flush=True)
    test_probe = build_official_test_hb4(wrapper, heads, bundle["val_preprocess"], device)
    hb4_test = test_probe["hb4_list"]
    lbl_test = test_probe["lbl_list"]
    n_test = [int(x.numel()) for x in lbl_test]
    print(f"Official Test loaded: n_per_task={n_test} (total={sum(n_test)})", flush=True)

    test_metrics: Dict[str, dict] = {}
    test_corr: Dict[str, List[torch.Tensor]] = {}

    # Zero-Shot & Own Experts
    zs_res = eval_merged_delta_batched(wrapper, head_list, hb4_test, lbl_test, None, None, None, None, bs=args.bs)
    test_metrics["ZeroShot"] = {"mean": zs_res["mean"], "per_task": zs_res["per_task"]}
    test_corr["ZeroShot"] = zs_res["corr_list"]

    exp_accs = {}
    for t in range(T):
        er = eval_merged_delta_batched(
            wrapper, [head_list[t]], [hb4_test[t]], [lbl_test[t]],
            deltas["exp_dW1"][t], deltas["exp_db1"][t], deltas["exp_dW2"][t], deltas["exp_db2"][t],
            bs=args.bs, task_indices=[t],
        )
        exp_accs[TASKS_3[t]] = er["per_task"][TASKS_3[t]]
    test_metrics["SingleTaskExperts"] = {"mean": sum(exp_accs.values()) / T, "per_task": exp_accs}

    # Evaluate every locked solution ONCE
    for key, (dw1_c, db1_c, dw2_c, db2_c) in locked_deltas.items():
        rt = eval_merged_delta_batched(
            wrapper, head_list, hb4_test, lbl_test,
            dw1_c.to(device), db1_c.to(device), dw2_c.to(device), db2_c.to(device),
            bs=args.bs,
        )
        test_metrics[key] = {"mean": rt["mean"], "per_task": rt["per_task"]}
        test_corr[key] = rt["corr_list"]
        print(f"  [TEST] {key:36s}: {rt['mean']:.3f}% | {rt['per_task']}", flush=True)

    # Exact paired McNemar & Stratified Bootstrap statistical tests on Official Test
    sig_vs_ta = {}
    sig_vs_fair_taskscalar = {}
    sig_vs_fair_layertask = {}
    sig_matched_nonnull = {}
    for key in locked_deltas.keys():
        if key not in ("Uniform_TA", "Ref_TaskScalar_Unconstrained"):
            sig_vs_ta[key] = paired_test_vs_ref(test_corr[key], test_corr["Uniform_TA"], n_test)
        if key not in ("Uniform_TA", "Ref_TaskScalar_Unconstrained", "Fair_TaskScalar_Active"):
            sig_vs_fair_taskscalar[key] = paired_test_vs_ref(test_corr[key], test_corr["Fair_TaskScalar_Active"], n_test)
        if key not in ("Uniform_TA", "Ref_TaskScalar_Unconstrained", "Fair_TaskScalar_Active", "Fair_LayerTask_Active"):
            sig_vs_fair_layertask[key] = paired_test_vs_ref(test_corr[key], test_corr["Fair_LayerTask_Active"], n_test)

    ref_unconstrained_tests = {
        "Ref_TaskScalar_Unconstrained__vs__Uniform_TA": paired_test_vs_ref(test_corr["Ref_TaskScalar_Unconstrained"], test_corr["Uniform_TA"], n_test),
        "Ref_TaskScalar_Unconstrained__vs__Fair_TaskScalar_Active": paired_test_vs_ref(test_corr["Ref_TaskScalar_Unconstrained"], test_corr["Fair_TaskScalar_Active"], n_test),
    }

    # Exact carrier-matched tests per model: Region / LayerRegion vs same-model NonNull TaskScalar & LayerTask
    for tag in model_tags:
        for fam in ("EC_Region", "EC_LayerRegion"):
            fk = f"{tag}__{fam}"
            sig_matched_nonnull[f"{fk}__vs__Fair_TaskScalar_NonNull"] = paired_test_vs_ref(
                test_corr[fk], test_corr[f"{tag}__Fair_TaskScalar_NonNull"], n_test
            )
            sig_matched_nonnull[f"{fk}__vs__Fair_LayerTask_NonNull"] = paired_test_vs_ref(
                test_corr[fk], test_corr[f"{tag}__Fair_LayerTask_NonNull"], n_test
            )

    # BH-FDR over the 5 models vs Uniform TA (separately for EC_Region and EC_LayerRegion)
    for fam in ("EC_Region", "EC_LayerRegion", "CausalPrune"):
        fkeys = [f"{t}__{fam}" for t in model_tags]
        pvals = [sig_vs_ta[fk]["macro_bootstrap"]["p_two_sided"] for fk in fkeys]
        qvals = bh_fdr(pvals)
        for fk, qv in zip(fkeys, qvals):
            sig_vs_ta[fk]["bh_q_across_5_models"] = qv

    # Pairwise model comparisons on Official Test
    pairwise_models = {}
    for ma, mb in (
        ("lor_16d", "euc_16d"),
        ("lor_16d", "rand_part"),
        ("lor_16d", "nogeom_cc"),
        ("lor_16d_unshackled_64x32", "euc_16d"),
        ("lor_16d_unshackled_64x32", "rand_part"),
    ):
        for fam in ("EC_Region", "EC_LayerRegion"):
            ka, kb = f"{ma}__{fam}", f"{mb}__{fam}"
            if ka in test_corr and kb in test_corr:
                pairwise_models[f"{ka}__vs__{kb}"] = paired_test_vs_ref(test_corr[ka], test_corr[kb], n_test)

    out_payload = {
        "n_dev_per_task": n_dev_per_task,
        "dtd_dev_excluded_dups": dtd_excluded_dups,
        "eps_rel_pert_budget": float(args.eps_budget),
        "n_test_per_task": n_test,
        "phaseA_dev_locked": phaseA_log,
        "phaseB_official_test": {
            "metrics": test_metrics,
            "significance_vs_Uniform_TA": sig_vs_ta,
            "significance_vs_Fair_TaskScalar_Active": sig_vs_fair_taskscalar,
            "significance_vs_Fair_LayerTask_Active": sig_vs_fair_layertask,
            "significance_matched_nonnull_carrier": sig_matched_nonnull,
            "reference_unconstrained_tests": ref_unconstrained_tests,
            "pairwise_model_tests": pairwise_models,
        },
        "elapsed_sec": time.time() - t0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"SAVED PILLAR 3 -> {args.out} ({time.time()-t0:.1f}s)", flush=True)

    # Combine Pillars 0 + 1 + 2 + 3 into a compact consolidated summary JSON
    out_dir = os.path.dirname(os.path.abspath(args.out))
    p0_path = os.path.join(out_dir, "v50_param_attribution_ledger.json")
    p1_path = os.path.join(out_dir, "v50_sealoff_p1_org.json")
    p2_path = os.path.join(out_dir, "v50_sealoff_p2_causal.json")
    sum_path = os.path.join(out_dir, "v50_final_sealoff_summary.json")
    summary = {
        "n_dev_per_task": n_dev_per_task,
        "dtd_dev_excluded_dups": dtd_excluded_dups,
        "eps_rel_pert_budget": float(args.eps_budget),
        "n_test_per_task": n_test,
        "alpha_star_dev": alpha_star,
        "pillar3_dev_summary": phaseA_log,
        "pillar3_test_metrics": test_metrics,
        "pillar3_sig_vs_Uniform_TA": sig_vs_ta,
        "pillar3_sig_vs_Fair_TaskScalar_Active": sig_vs_fair_taskscalar,
        "pillar3_sig_vs_Fair_LayerTask_Active": sig_vs_fair_layertask,
        "pillar3_sig_matched_nonnull_carrier": sig_matched_nonnull,
        "pillar3_reference_unconstrained_tests": ref_unconstrained_tests,
        "pillar3_pairwise_models": pairwise_models,
    }
    if os.path.exists(p0_path):
        with open(p0_path, "r") as f0:
            p0 = json.load(f0)
        summary["pillar0_param_ledger_highlights"] = {
            tag: {
                "K_active": m["K_active"],
                "conservation_checks": m["conservation_checks"],
                "global_energy_accounting": m["global_energy_accounting"],
            }
            for tag, m in p0.get("models", {}).items()
        }
    if os.path.exists(p1_path):
        with open(p1_path, "r") as f1:
            p1 = json.load(f1)
        summary["pillar1_highlights"] = {
            tag: {
                "B5_B11_xt": m["pillar_1A_cross_task_retrieval"]["B5_B11"]["methods_xt"],
                "local_tangent_rank": m["pillar_1B_local_tangent_and_multimem"]["local_tangent_rank_summary"],
                "multimem": m["pillar_1B_local_tangent_and_multimem"]["multi_membership_profile"],
                "natural_subgroups": m["pillar_1B_local_tangent_and_multimem"]["natural_subgroups_no_forced_k"]["summary"],
                "partial_spearman_B5_B11": m["pillar_1C_identity_vs_state_independence"]["global_B5_B11_partial_spearman"],
                "partial_spearman_within": m["pillar_1C_identity_vs_state_independence"]["within_region_partial_spearman"],
            }
            for tag, m in p1.get("models", {}).items()
        }
        summary["pillar1_cross_model_bootstrap"] = p1.get("cross_model_paired_bootstrap", {})
    if os.path.exists(p2_path):
        with open(p2_path, "r") as f2:
            p2 = json.load(f2)
        summary["pillar2_highlights"] = {
            tag: {
                "unit_check_b": m.get("unit_check_b", {}),
                "n_tlu_blocks": m["n_tlu_blocks"],
                "n_tu_blocks": m["n_tu_blocks"],
                "tlu_taxonomy_counts": m["tlu_taxonomy_counts"],
                "tu_taxonomy_counts": m["tu_taxonomy_counts"],
                "harmful_strict_ge0_comparison": m.get("harmful_strict_ge0_comparison", {}),
                "cross_layer_consistency": m["cross_layer_consistency"],
            }
            for tag, m in p2.get("models", {}).items()
        }
    with open(sum_path, "w") as fs:
        json.dump(summary, fs, indent=2)
    print(f"SAVED FINAL SUMMARY -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
