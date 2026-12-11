"""
MHRON 8.0 Stage I Trainer & Verifier (v1.1 — Milestone 1: Adaptive Sparse Differential Transcoder).

Faithful to Transcoder (NeurIPS 2024) + JumpReLU SAE (2024):
  - Zero fixed capability groups, zero cross-task/cross-layer/hyperbolic losses.
  - Strict FP32 multi-context training (own 50%, base 25%, other0 12.5%, other1 12.5%) over cached B4 states,
    plus pure end-to-end FP32 (use_bf16=False) Real CLIP Cars Dev evaluation.
  - Exact 2*N_nat (6,144) native differential reference check (Ref 0), zero-training native selection (Ref 1),
    JumpReLU Fidelity-Sparsity (FVU-L0) Pareto sweep incl. lambda_sp=0 (Ref 2), provenance preservation,
    rollback-safe growth/pruning, and single-primitive Real-CLIP causal intervention audit.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRATCH_ROOT = os.path.dirname(_HERE)
_V60_DIR = os.path.join(_SCRATCH_ROOT, "mhron_v60")
_V70_DIR = os.path.join(_SCRATCH_ROOT, "mhron_v70")
for _d in (_HERE, _V60_DIR, _V70_DIR):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

from mhron60_common import (  # noqa: E402
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    disable_tf32,
    get_git_commit,
    load_clip_and_heads,
    load_val_datasets,
    sha256_file,
)
from phase0_probe_ops import load_phase0_experts  # noqa: E402
from train_mhron70_capability import _compute_pre_ln2_stats_and_native_bias, _compute_functional_rw_importance  # noqa: E402
from data_pipeline_v71 import ClassBalancedQueueSampler, build_or_load_probe_b4_v71  # noqa: E402
from stage1_diff_transcoder import (  # noqa: E402
    AdaptiveDiffTranscoder,
    PARAM_NAMES_1D,
    RW_TYPE_NAMES,
    TAU_MIN,
    build_exact_native_differential_reference,
    build_stage1_optimizer,
    sync_optimizer_after_resize_,
)


def _cars_per_class_stats(logits_cars: torch.Tensor, labels_cars: torch.Tensor) -> dict:
    preds = logits_cars.argmax(dim=-1).cpu().numpy()
    lbls = labels_cars.cpu().numpy()
    cls_ids = np.unique(lbls)
    accs = np.array([100.0 * float((preds[lbls == c] == c).mean()) for c in cls_ids], dtype=np.float64)
    return {
        "n_classes": int(cls_ids.size),
        "mean_class_acc_pp": round(float(accs.mean()), 3),
        "std_class_acc_pp": round(float(accs.std()), 3),
        "median_class_acc_pp": round(float(np.median(accs)), 3),
        "p10_class_acc_pp": round(float(np.percentile(accs, 10)), 3),
        "p90_class_acc_pp": round(float(np.percentile(accs, 90)), 3),
        "min_class_acc_pp": round(float(accs.min()), 3),
        "frac_classes_ge_80": round(float((accs >= 80.0).mean()), 4),
        "n_classes_zero_acc": int((accs < 1e-6).sum()),
    }


def _quantiles_summary(vals: np.ndarray) -> Dict[str, float]:
    if vals.size == 0:
        return {"min": 0.0, "p10": 0.0, "med": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": round(float(vals.min()), 6),
        "p10": round(float(np.percentile(vals, 10)), 6),
        "med": round(float(np.median(vals)), 6),
        "p90": round(float(np.percentile(vals, 90)), 6),
        "p99": round(float(np.percentile(vals, 99)), 6),
        "max": round(float(vals.max()), 6),
        "mean": round(float(vals.mean()), 6),
    }


@torch.no_grad()
def forward_to_block_ln2_fp32(
    wrapper: FrozenCLIPMLPWrapper,
    hb4: torch.Tensor,
    experts: Dict[str, object],
    ctx_task_idx: Optional[int],
    target_glob_l: int,
) -> torch.Tensor:
    """Propagate hb4 [197, B, 768] in strict FP32 through CLIP blocks 0..(target_glob_l-1) and return target ln_2 [B, 197, 768]."""
    dev = hb4.device
    v = wrapper.visual
    blocks = wrapper.block_indices
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        x = hb4.float()
        for l in range(target_glob_l):
            blk = v.transformer.resblocks[blocks[l]]
            mlp = blk.mlp
            x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
            h_l = blk.ln_2(x)
            if ctx_task_idx is None:
                y_l = blk.ls_2(mlp(h_l))
            else:
                w1 = mlp.c_fc.weight.float() + experts["dW1"][ctx_task_idx, l].float()
                b1 = mlp.c_fc.bias.float() + experts["db1"][ctx_task_idx, l].float()
                w2 = mlp.c_proj.weight.float() + experts["dW2"][ctx_task_idx, l].float()
                b2 = mlp.c_proj.bias.float() + experts["db2"][ctx_task_idx, l].float()
                y_l = blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2))
            x = x + y_l
        blk_tgt = v.transformer.resblocks[blocks[target_glob_l]]
        x_mid = x + blk_tgt.ls_1(blk_tgt.attention(blk_tgt.ln_1(x)))
        h_ln2_tgt = blk_tgt.ln_2(x_mid)
        return h_ln2_tgt.permute(1, 0, 2).contiguous().float()


@torch.no_grad()
def compute_target_diff_fp32(
    wrapper: FrozenCLIPMLPWrapper,
    h_ln2: torch.Tensor,
    experts: Dict[str, object],
    target_task_idx: int,
    target_glob_l: int,
) -> torch.Tensor:
    """Exact FP32 differential MLP output delta_F = ls2 * (F_expert(h_ln2) - F_base(h_ln2))."""
    dev = h_ln2.device
    blk = wrapper.visual.transformer.resblocks[wrapper.block_indices[target_glob_l]]
    mlp = blk.mlp
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        h32 = h_ln2.float()
        u0 = F.linear(h32, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
        ut = F.linear(
            h32,
            mlp.c_fc.weight.float() + experts["dW1"][target_task_idx, target_glob_l].float(),
            mlp.c_fc.bias.float() + experts["db1"][target_task_idx, target_glob_l].float(),
        )
        y0 = F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())
        yt = F.linear(
            mlp.gelu(ut),
            mlp.c_proj.weight.float() + experts["dW2"][target_task_idx, target_glob_l].float(),
            mlp.c_proj.bias.float() + experts["db2"][target_task_idx, target_glob_l].float(),
        )
        return blk.ls_2(yt - y0).float()


@torch.no_grad()
def build_eval_cache_fp32(
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    split_key: str,
    target_task_idx: int,
    target_glob_l: int,
    device: torch.device,
    batch_imgs: int = 24,
) -> Dict[str, Dict[str, torch.Tensor]]:
    idx_all = probe[split_key]
    dom_all = probe["dom"]
    hb4_all = probe["hb4"]
    own_sel = idx_all[dom_all[idx_all] == target_task_idx]
    other_tasks = [t for t in range(len(TASKS_3)) if t != target_task_idx]

    def _run_subset(g_idx: torch.Tensor, ctx_idx: Optional[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        hs, dfs = [], []
        n = int(g_idx.numel())
        for s0 in range(0, n, batch_imgs):
            s1 = min(n, s0 + batch_imgs)
            hb4_b = hb4_all[:, g_idx[s0:s1]].to(device)
            hl = forward_to_block_ln2_fp32(wrapper, hb4_b, experts, ctx_idx, target_glob_l)
            df = compute_target_diff_fp32(wrapper, hl, experts, target_task_idx, target_glob_l)
            hs.append(hl.cpu())
            dfs.append(df.cpu())
        return torch.cat(hs, dim=0), torch.cat(dfs, dim=0)

    h_own, df_own = _run_subset(own_sel, target_task_idx)
    h_base, df_base = _run_subset(own_sel, None)
    mh_list, mdf_list = [h_own, h_base], [df_own, df_base]
    for ot in other_tasks:
        ot_sel = idx_all[dom_all[idx_all] == ot]
        ho, dfo = _run_subset(ot_sel, ot)
        mh_list.append(ho)
        mdf_list.append(dfo)

    return {
        "in_domain_own": {"h": h_own, "dF": df_own},
        "multi_context": {"h": torch.cat(mh_list, dim=0), "dF": torch.cat(mdf_list, dim=0)},
    }


@torch.no_grad()
def sample_train_contexts_fp32(
    sampler: ClassBalancedQueueSampler,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    target_task_idx: int,
    target_glob_l: int,
    device: torch.device,
    n_own: int = 4,
    n_base: int = 2,
    n_other_each: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    hb4_all = probe["hb4"]
    other_tasks = [t for t in range(len(TASKS_3)) if t != target_task_idx]
    h_parts, df_parts = [], []
    specs: List[Tuple[int, Optional[int], int]] = [
        (target_task_idx, target_task_idx, n_own),
        (target_task_idx, None, n_base),
    ]
    for ot in other_tasks:
        specs.append((ot, ot, n_other_each))

    for img_t, ctx_t, cnt in specs:
        if cnt <= 0:
            continue
        g_idx = torch.tensor([sampler._pop_one(img_t) for _ in range(cnt)], dtype=torch.long)
        hb4_b = hb4_all[:, g_idx].to(device)
        hl = forward_to_block_ln2_fp32(wrapper, hb4_b, experts, ctx_t, target_glob_l)
        df = compute_target_diff_fp32(wrapper, hl, experts, target_task_idx, target_glob_l)
        h_parts.append(hl)
        df_parts.append(df)
    return torch.cat(h_parts, dim=0), torch.cat(df_parts, dim=0)


def run_train_steps(
    model: AdaptiveDiffTranscoder,
    opt: torch.optim.AdamW,
    base_lrs: List[float],
    sampler: ClassBalancedQueueSampler,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    target_task_idx: int,
    target_glob_l: int,
    device: torch.device,
    n_steps: int,
    global_step: int,
    total_warmup_steps: int,
    lambda_sp: float,
    lam_sp_start: Optional[float] = None,
    freeze_first_k: int = 0,
    log_prefix: str = "train",
    log_every: int = 50,
    t0: float = 0.0,
) -> Tuple[int, List[dict]]:
    """Run n_steps of strict FP32 Stage I optimization (L_rec + lambda_sp * L_sparse) with strict frozen-slice protection."""
    history = []
    model.train()
    sp0 = float(lambda_sp if lam_sp_start is None else lam_sp_start)
    sp1 = float(lambda_sp)
    n_steps = int(n_steps)

    for s_loc in range(n_steps):
        global_step += 1
        frac = float(s_loc + 1) / float(max(1, n_steps))
        cur_lam_sp = sp0 + (sp1 - sp0) * frac

        lr_mult = float(global_step) / float(max(1, total_warmup_steps)) if global_step <= total_warmup_steps else 1.0
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        h_b, df_b = sample_train_contexts_fp32(
            sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device
        )

        # Protect BOTH parameter values AND AdamW 1st/2nd moments of frozen [:freeze_first_k]
        old_param_snap = None
        old_opt_snap = None
        if freeze_first_k > 0:
            old_param_snap = {name: getattr(model, name).data[:freeze_first_k].clone() for name in PARAM_NAMES_1D}
            old_opt_snap = {}
            for name in PARAM_NAMES_1D:
                p = getattr(model, name)
                st = opt.state.get(p, None)
                if st:
                    old_opt_snap[name] = {
                        sk: sv[:freeze_first_k].clone()
                        for sk, sv in st.items()
                        if isinstance(sv, torch.Tensor) and sv.ndim >= 1
                    }

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            det = model.forward(h_b, include_bias=True, return_details=True)
            err_sq = ((df_b - det["dF_hat"]) ** 2).mean()
            df_en = (df_b ** 2).mean().clamp_min(1e-8)
            l_rec = err_sq / df_en
            loss = l_rec + cur_lam_sp * det["l0_loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at global_step={global_step}: loss={loss}")
        loss.backward()
        model.project_orthogonal_grads_()
        if freeze_first_k > 0:
            for name in PARAM_NAMES_1D:
                p = getattr(model, name)
                if p.grad is not None:
                    p.grad.data[:freeze_first_k].zero_()
        opt.step()
        if freeze_first_k > 0:
            with torch.no_grad():
                for name in PARAM_NAMES_1D:
                    p = getattr(model, name)
                    p.data[:freeze_first_k].copy_(old_param_snap[name])
                    if name in old_opt_snap and p in opt.state:
                        for sk, sv_bak in old_opt_snap[name].items():
                            opt.state[p][sk][:freeze_first_k].copy_(sv_bak)
        model.project_unit_norms_and_clamp_()

        if (s_loc + 1) % max(1, log_every) == 0 or (s_loc + 1) == n_steps:
            l0_val = float(det["l0"].sum(dim=-1).mean().item())
            fvu_val = float(l_rec.item())
            rec = {
                "step": int(global_step),
                "phase": log_prefix,
                "k_cur": int(model.K_cur),
                "train_fvu": round(fvu_val, 5),
                "l0": round(l0_val, 2),
                "lam_sp": round(cur_lam_sp, 7),
                "t": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  [{log_prefix} step={global_step:4d}] K={model.K_cur:4d} fvu_b={fvu_val:.5f} "
                f"L0={l0_val:.1f} ({l0_val / max(1, model.K_cur):.3f}) lam_sp={cur_lam_sp:.1e} t={time.time()-t0:.1f}s",
                flush=True,
            )
    return global_step, history


@torch.no_grad()
def build_dev_fp32_cache(
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    val_preprocess,
    experts: Dict[str, object],
    target_task_idx: int,
    target_glob_l: int,
    device: torch.device,
    bs: int = 32,
    max_imgs: Optional[int] = None,
) -> Dict[str, object]:
    """
    Extract pure end-to-end FP32 (use_bf16=False even for B1..B4) Real CLIP Dev caches up to target_glob_l,
    plus Native Expert reference logits. Enables fast exact canonical eval AND single-primitive intervention audit.
    """
    task = TASKS_3[target_task_idx]
    val_ds = load_val_datasets(val_preprocess, [task], batch_size=128, num_workers=2)
    ds = val_ds[task].test_dataset
    if max_imgs is not None and int(max_imgs) < len(ds):
        ds = torch.utils.data.Subset(ds, list(range(int(max_imgs))))
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)

    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    head_t = heads[task]

    x_mid_list, h_ln2_list, y_base_list, lg_nat_list, lbl_list = [], [], [], [], []
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                b_img, b_lbl = batch[0].to(device), batch[1].long().to(device)
            else:
                b_img, b_lbl = batch["images"].to(device), batch["labels"].long().to(device)
            lbl_list.append(b_lbl.cpu())
            x = wrapper.extract_b4(b_img.float(), use_bf16=False).float()

            for l in range(target_glob_l):
                blk = v.transformer.resblocks[blocks[l]]
                mlp = blk.mlp
                x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x)
                ut = F.linear(
                    h_l,
                    mlp.c_fc.weight.float() + dW1[target_task_idx, l].float(),
                    mlp.c_fc.bias.float() + db1[target_task_idx, l].float(),
                )
                yt = F.linear(
                    mlp.gelu(ut),
                    mlp.c_proj.weight.float() + dW2[target_task_idx, l].float(),
                    mlp.c_proj.bias.float() + db2[target_task_idx, l].float(),
                )
                x = x + blk.ls_2(yt).float()

            blk_t = v.transformer.resblocks[blocks[target_glob_l]]
            mlp_t = blk_t.mlp
            x_mid = x + blk_t.ls_1(blk_t.attention(blk_t.ln_1(x)))
            h_t = blk_t.ln_2(x_mid)
            u0 = F.linear(h_t, mlp_t.c_fc.weight.float(), mlp_t.c_fc.bias.float())
            y_base = blk_t.ls_2(F.linear(mlp_t.gelu(u0), mlp_t.c_proj.weight.float(), mlp_t.c_proj.bias.float())).float()

            x_mid_list.append(x_mid.permute(1, 0, 2).cpu())
            h_ln2_list.append(h_t.permute(1, 0, 2).cpu())
            y_base_list.append(y_base.permute(1, 0, 2).cpu())

            # Continue native expert through remaining blocks
            ut = F.linear(
                h_t,
                mlp_t.c_fc.weight.float() + dW1[target_task_idx, target_glob_l].float(),
                mlp_t.c_fc.bias.float() + db1[target_task_idx, target_glob_l].float(),
            )
            yt = F.linear(
                mlp_t.gelu(ut),
                mlp_t.c_proj.weight.float() + dW2[target_task_idx, target_glob_l].float(),
                mlp_t.c_proj.bias.float() + db2[target_task_idx, target_glob_l].float(),
            )
            x = x_mid + blk_t.ls_2(yt).float()
            for l in range(target_glob_l + 1, len(blocks)):
                blk = v.transformer.resblocks[blocks[l]]
                mlp = blk.mlp
                x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x)
                ut = F.linear(
                    h_l,
                    mlp.c_fc.weight.float() + dW1[target_task_idx, l].float(),
                    mlp.c_fc.bias.float() + db1[target_task_idx, l].float(),
                )
                yt = F.linear(
                    mlp.gelu(ut),
                    mlp.c_proj.weight.float() + dW2[target_task_idx, l].float(),
                    mlp.c_proj.bias.float() + db2[target_task_idx, l].float(),
                )
                x = x + blk.ls_2(yt).float()
            xf = x.permute(1, 0, 2)
            xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
            xf = v.ln_post(xf)
            if v.proj is not None:
                xf = xf @ v.proj.float()
            lg_nat_list.append(head_t(xf).cpu())

    lnat = torch.cat(lg_nat_list, dim=0)
    lbl = torch.cat(lbl_list, dim=0)
    return {
        "task": task,
        "block": f"B{blocks[target_glob_l] + 1}",
        "target_task_idx": target_task_idx,
        "target_glob_l": target_glob_l,
        "n_images": int(lbl.numel()),
        "x_mid": torch.cat(x_mid_list, dim=0),      # [N, 197, 768]
        "h_ln2": torch.cat(h_ln2_list, dim=0),      # [N, 197, 768]
        "y_base": torch.cat(y_base_list, dim=0),    # [N, 197, 768]
        "logits_native": lnat,
        "labels": lbl,
        "native_acc_pp": round(100.0 * float((lnat.argmax(dim=-1) == lbl).float().mean().item()), 3),
    }


@torch.no_grad()
def eval_clip_from_dev_cache(
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    experts: Dict[str, object],
    dev_cache: dict,
    model: AdaptiveDiffTranscoder,
    device: torch.device,
    bs: int = 32,
    verify_canonical: bool = False,
) -> Dict[str, object]:
    """Run strict FP32 Real CLIP Dev eval from cached target-block states (plus optional canonical verification)."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    t_idx = dev_cache["target_task_idx"]
    g_l = dev_cache["target_glob_l"]
    head_t = heads[dev_cache["task"]]
    N = int(dev_cache["labels"].numel())

    ct = model.export_canonical_theta().to(device) if verify_canonical else None
    c_bias = model.c_bias.to(device)
    ug_mask = model.ungated_mask.to(device)
    eps_tau = model.eps_tau

    logits_tc, logits_can = [], []
    max_can_df_err = 0.0
    model.eval()

    with torch.amp.autocast(device_type=device.type, enabled=False):
        for p0 in range(0, N, bs):
            p1 = min(N, p0 + bs)
            xm = dev_cache["x_mid"][p0:p1].to(device).permute(1, 0, 2).float()
            ht = dev_cache["h_ln2"][p0:p1].to(device).float()
            yb = dev_cache["y_base"][p0:p1].to(device).permute(1, 0, 2).float()

            df_t = model.forward(ht, include_bias=True)

            def _tail_logits(df_in: torch.Tensor) -> torch.Tensor:
                x = xm + yb + df_in.permute(1, 0, 2)
                for l in range(g_l + 1, len(blocks)):
                    blk = v.transformer.resblocks[blocks[l]]
                    mlp = blk.mlp
                    x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    h_l = blk.ln_2(x)
                    ut = F.linear(
                        h_l,
                        mlp.c_fc.weight.float() + dW1[t_idx, l].float(),
                        mlp.c_fc.bias.float() + db1[t_idx, l].float(),
                    )
                    yt = F.linear(
                        mlp.gelu(ut),
                        mlp.c_proj.weight.float() + dW2[t_idx, l].float(),
                        mlp.c_proj.bias.float() + db2[t_idx, l].float(),
                    )
                    x = x + blk.ls_2(yt).float()
                xf = x.permute(1, 0, 2)
                xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                xf = v.ln_post(xf)
                if v.proj is not None:
                    xf = xf @ v.proj.float()
                return head_t(xf).cpu()

            logits_tc.append(_tail_logits(df_t))
            if verify_canonical:
                q_l = model.to_canonical_q(ht)
                df_c, _ = AdaptiveDiffTranscoder.forward_from_canonical_theta(
                    q_l, ct, c_bias=c_bias, ungated_mask=ug_mask, include_bias=True, eps_tau=eps_tau
                )
                max_can_df_err = max(max_can_df_err, float((df_t - df_c).abs().max().item()))
                logits_can.append(_tail_logits(df_c))

    ltc = torch.cat(logits_tc, dim=0)
    lnat = dev_cache["logits_native"]
    lbl = dev_cache["labels"]
    p_nat = F.softmax(lnat, dim=-1).clamp_min(1e-8)
    log_p_tc = F.log_softmax(ltc, dim=-1)
    kl_nat_tc = float((p_nat * (torch.log(p_nat) - log_p_tc)).sum(dim=-1).mean().item())
    agree_pct = 100.0 * float((ltc.argmax(dim=-1) == lnat.argmax(dim=-1)).float().mean().item())
    acc_nat = dev_cache["native_acc_pp"]
    acc_tc = round(100.0 * float((ltc.argmax(dim=-1) == lbl).float().mean().item()), 3)

    out = {
        "task": dev_cache["task"],
        "block": dev_cache["block"],
        "n_images": N,
        "strict_fp32_end_to_end": True,
        "native_acc_pp": acc_nat,
        "transcoder_acc_pp": acc_tc,
        "delta_pp": round(acc_tc - acc_nat, 4),
        "expert_prediction_agreement_pct": round(agree_pct, 3),
        "kl_native_to_transcoder": round(kl_nat_tc, 6),
    }
    if verify_canonical:
        lcan = torch.cat(logits_can, dim=0)
        acc_can = round(100.0 * float((lcan.argmax(dim=-1) == lbl).float().mean().item()), 3)
        out["canonical_theta_acc_pp"] = acc_can
        out["canonical_dF_max_abs_err"] = float(max_can_df_err)
        out["canonical_logit_max_abs_err"] = float((ltc - lcan).abs().max().item())
    if dev_cache["task"] == "Cars":
        out["cars196_native"] = _cars_per_class_stats(lnat, lbl)
        out["cars196_transcoder"] = _cars_per_class_stats(ltc, lbl)
    out["_logits_tc"] = ltc
    return out


@torch.no_grad()
def run_single_primitive_clip_interventions(
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    experts: Dict[str, object],
    dev_cache: dict,
    model: AdaptiveDiffTranscoder,
    ab_val_b: dict,
    logits_base_tc: torch.Tensor,
    device: torch.device,
    bs: int = 32,
) -> List[dict]:
    """
    Zero-ablate individual primitives inside Real CLIP Dev FP32 forward:
      - Top-8 by I_global
      - 4 median by I_global
      - 4 low-frequency (act_rate < 0.05) sorted by I_max_img
    Logs real downstream KL(base_tc || ablated) and accuracy shift.
    """
    ig = ab_val_b["I_global"].numpy()
    im = ab_val_b["I_max_img"].numpy()
    ar = ab_val_b["act_rate"].numpy()
    K = int(model.K_cur)
    order_g = np.argsort(ig)[::-1]

    selected: List[Tuple[int, str]] = []
    seen = set()
    for idx in order_g[:8]:
        ii = int(idx)
        if ii not in seen:
            selected.append((ii, "top8_global"))
            seen.add(ii)
    mid0 = max(0, K // 2 - 2)
    for idx in order_g[mid0 : mid0 + 4]:
        ii = int(idx)
        if ii not in seen:
            selected.append((ii, "median4_global"))
            seen.add(ii)
    low_mask = ar < 0.05
    if low_mask.any():
        low_cand = np.where(low_mask)[0]
        low_ord = low_cand[np.argsort(im[low_cand])[::-1]]
        for idx in low_ord[:4]:
            ii = int(idx)
            if ii not in seen:
                selected.append((ii, "lowfreq_high_maximg"))
                seen.add(ii)

    p_tc = F.softmax(logits_base_tc, dim=-1).clamp_min(1e-8)
    lbl = dev_cache["labels"]
    acc_tc = 100.0 * float((logits_base_tc.argmax(dim=-1) == lbl).float().mean().item())
    pids = model.primitive_id.detach().cpu().numpy()
    sidx = model.source_native_index.detach().cpu().numpy()
    stype = model.source_rw_type.detach().cpu().numpy()

    results = []
    for ii, cat in selected:
        orig_s = float(model.s.data[ii].item())
        model.s.data[ii] = 0.0
        ev = eval_clip_from_dev_cache(wrapper, heads, experts, dev_cache, model, device, bs=bs, verify_canonical=False)
        model.s.data[ii] = orig_s
        l_ab = ev.pop("_logits_tc")
        kl_ab = float((p_tc * (torch.log(p_tc) - F.log_softmax(l_ab, dim=-1))).sum(dim=-1).mean().item())
        acc_ab = 100.0 * float((l_ab.argmax(dim=-1) == lbl).float().mean().item())
        results.append({
            "unit_idx": ii,
            "primitive_id": int(pids[ii]),
            "category": cat,
            "source_native_index": int(sidx[ii]),
            "source_rw_type": RW_TYPE_NAMES.get(int(stype[ii]), "unknown"),
            "act_rate": round(float(ar[ii]), 5),
            "I_global": round(float(ig[ii]), 6),
            "I_max_img": round(float(im[ii]), 6),
            "real_clip_kl_from_tc": round(kl_ab, 7),
            "real_clip_delta_acc_pp": round(acc_ab - acc_tc, 4),
        })
    return results


def make_m1_figure(report: dict, out_png: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=160)
    fig.suptitle(
        f"MHRON 8.0 Stage I v1.1 — M1 ({report['task']} {report['block']} JumpReLU Differential Transcoder)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: Growth & Pruning Trajectory
    ax = axes[0, 0]
    val_hist = report["val_a_trajectory"]
    steps = [v["step"] for v in val_hist]
    fvu_own = [v["in_domain_own"]["fvu_v73_relmse"] for v in val_hist]
    fvu_mul = [v["multi_context"]["fvu_v73_relmse"] for v in val_hist]
    k_vals = [v["k_cur"] for v in val_hist]
    ax.plot(steps, fvu_own, "-o", color="#d95f02", lw=2.0, ms=4, label="val_a In-Dom Own FVU")
    ax.plot(steps, fvu_mul, "-s", color="#1b9e77", lw=1.8, ms=4, label="val_a Multi-Ctx FVU")
    ax.axhline(0.17797, ls="--", color="#e6ab02", lw=1.4, label="7.3 Cars B10 (0.1780)")
    ax.axhline(report["args"]["target_fvu"], ls=":", color="#555555", lw=1.3, label=f"Target ({report['args']['target_fvu']})")
    ax2 = ax.twinx()
    ax2.step(steps, k_vals, where="post", color="#7570b3", alpha=0.55, lw=1.8, label="K_cur")
    ax2.set_ylabel("Capacity K_cur", color="#7570b3")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("val_a_fp FVU (RelMSE)")
    ax.set_title(f"A. Adaptive Trajectory (K_final={report['k_final']}, gate={'PASS' if report['m1_gate_passed'] else 'FAIL'})")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right")

    # Panel B: JumpReLU Fidelity-Sparsity Pareto Sweep (FVU & CLIP Acc vs E[L0])
    ax = axes[0, 1]
    sweep = report.get("sparsity_sweep", [])
    if sweep:
        l0s = [s["l0_mean"] for s in sweep]
        fvu_s = [s["val_b_own_fvu"] for s in sweep]
        accs = [s["real_clip_acc_pp"] for s in sweep]
        ax.plot(l0s, fvu_s, "-o", color="#d95f02", lw=2.0, ms=5, label="val_b Own FVU")
        for s in sweep:
            ax.annotate(f"λ={s['lambda_sp']:.0e}", (s["l0_mean"], s["val_b_own_fvu"]), textcoords="offset points", xytext=(4, 5), fontsize=7.5)
        ax_r = ax.twinx()
        ax_r.plot(l0s, accs, "-^", color="#386cb0", lw=1.8, ms=5, label="Real CLIP Cars (%)")
        ax_r.axhline(report["real_clip_single_layer"]["native_acc_pp"], ls="--", color="#555555", lw=1.2, label="Native FP32")
        ax_r.set_ylabel("Real CLIP Cars Dev Acc (%)", color="#386cb0")
        ax.set_xlabel("Expected Active Units E[L0]")
        ax.set_ylabel("val_b Own FVU", color="#d95f02")
        ax.set_title("B. JumpReLU Fidelity–Sparsity Pareto Curve")
        ax.grid(True, alpha=0.3)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    else:
        ax.text(0.5, 0.5, "No Sparsity Sweep Data", ha="center", va="center")

    # Panel C: Single-Primitive Real CLIP Intervention KL vs Local I_global
    ax = axes[1, 0]
    inter = report.get("single_primitive_interventions", [])
    colors = {"read_shift": "#1b9e77", "write_shift": "#d95f02", "residual_syn": "#7570b3"}
    if inter:
        for rw_t in ("read_shift", "write_shift", "residual_syn"):
            sub = [r for r in inter if r["source_rw_type"] == rw_t]
            if sub:
                ax.scatter(
                    [max(1e-9, r["I_global"]) for r in sub],
                    [max(1e-9, r["real_clip_kl_from_tc"]) for r in sub],
                    c=colors[rw_t], s=50, alpha=0.85, label=rw_t, edgecolors="white",
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Local val_b Leave-1-Out I_global (log)")
        ax.set_ylabel("Real CLIP Dev KL Shift (log)")
        ax.set_title(
            f"C. Single-Primitive Causal Check (CLIP agree={report['real_clip_single_layer']['expert_prediction_agreement_pct']:.1f}%)"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")
    else:
        ax.text(0.5, 0.5, "No Intervention Data", ha="center", va="center")

    # Panel D: Threshold tau = exp(log_tau) & lam_diff Distributions
    ax = axes[1, 1]
    ab_sum = report["final_unit_summary"]
    lam_vals = np.array(ab_sum["lam_diff_vals"], dtype=np.float64)
    tau_vals = np.array(ab_sum["tau_vals"], dtype=np.float64)
    vb_own = report["val_b_final"]["in_domain_own"]
    ax.hist(lam_vals, bins=24, range=(0.0, 1.5), color="#66a61e", alpha=0.72, edgecolor="white", label=f"lam_diff (med={np.median(lam_vals):.3f})")
    ax_t = ax.twinx()
    ax_t.hist(tau_vals, bins=24, range=(0.0, max(0.3, float(tau_vals.max()) + 0.02)), color="#7570b3", alpha=0.45, histtype="stepfilled", label=f"tau=exp(log_tau) (med={np.median(tau_vals):.4f})")
    ax.set_xlabel("Parameter Value")
    ax.set_ylabel("Count (lam_diff)", color="#66a61e")
    ax_t.set_ylabel("Count (tau)", color="#7570b3")
    ax.set_title(
        f"D. Params & Health (dead={vb_own['dead_frac']*100:.2f}%, >90%on={vb_own['always_on_gt90_frac']*100:.2f}%)"
    )
    ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Cars", choices=list(TASKS_3))
    p.add_argument("--block", type=int, default=10)
    p.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v80/results_m1_v11_cars_b10")
    p.add_argument("--probe_cache", type=str, default="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    p.add_argument("--k_init", type=int, default=512)
    p.add_argument("--delta_k", type=int, default=256)
    p.add_argument("--target_fvu", type=float, default=0.03)
    p.add_argument("--k_safety_cap", type=int, default=4096)
    p.add_argument("--lambda_sp", type=float, default=5e-6)
    p.add_argument("--burnin_steps", type=int, default=250)
    p.add_argument("--gated_init_steps", type=int, default=350)
    p.add_argument("--grow_fit_steps", type=int, default=120)
    p.add_argument("--grow_unfreeze_ug_steps", type=int, default=60)
    p.add_argument("--grow_joint_steps", type=int, default=200)
    p.add_argument("--max_grow_rounds", type=int, default=16)
    p.add_argument("--prune_i_global", type=float, default=1e-5)
    p.add_argument("--prune_i_max_img", type=float, default=5e-4)
    p.add_argument("--prune_max_frac", type=float, default=0.08)
    p.add_argument("--prune_recover_steps", type=int, default=120)
    p.add_argument("--max_prune_rounds", type=int, default=4)
    p.add_argument("--run_sparsity_sweep", action="store_true", default=True)
    p.add_argument("--no_sparsity_sweep", action="store_true")
    p.add_argument("--no_interventions", action="store_true")
    p.add_argument("--sweep_steps", type=int, default=220)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        args.k_init = 256
        args.delta_k = 64
        args.burnin_steps = 20
        args.gated_init_steps = 20
        args.grow_fit_steps = 15
        args.grow_unfreeze_ug_steps = 10
        args.grow_joint_steps = 20
        args.max_grow_rounds = 1
        args.prune_recover_steps = 15
        args.max_prune_rounds = 1
        args.sweep_steps = 20

    assert 5 <= int(args.block) <= 12
    target_glob_l = int(args.block) - 5
    target_task_idx = TASKS_3.index(args.task)

    disable_tf32()
    torch.manual_seed(int(args.seed))
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    print(f"[MHRON 8.0 Stage I v1.1] task={args.task} block=B{args.block} (glob_l={target_glob_l}) device={device} smoke={args.smoke}", flush=True)
    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    val_preprocess = enc.val_preprocess
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    wrapper.eval()
    base_mlp = wrapper.get_base_mlp_params(device=device)
    experts = load_phase0_experts(device=device)

    probe = build_or_load_probe_b4_v71(wrapper, val_preprocess, experts, device, cache_path=args.probe_cache)
    sampler = ClassBalancedQueueSampler(probe, split_key="train_rec", seed=args.seed)

    calib = _compute_pre_ln2_stats_and_native_bias(
        wrapper, base_mlp, probe, experts, [target_glob_l], device=device, use_v71_calib=True
    )
    I_read_ltm, I_write_ltm, f_read_lt = _compute_functional_rw_importance(
        wrapper, base_mlp, probe, experts, [target_glob_l], device=device, eval_bs=24
    )

    val_a_cache = build_eval_cache_fp32(wrapper, probe, experts, "val_a_fp", target_task_idx, target_glob_l, device)
    val_b_cache = build_eval_cache_fp32(wrapper, probe, experts, "val_b_fp", target_task_idx, target_glob_l, device)
    dev_cache = build_dev_fp32_cache(
        wrapper, heads, val_preprocess, experts, target_task_idx, target_glob_l, device,
        bs=32, max_imgs=(64 if args.smoke else None),
    )
    print(
        f"[Caches Ready] val_a={tuple(val_a_cache['in_domain_own']['h'].shape)} | "
        f"val_b={tuple(val_b_cache['in_domain_own']['h'].shape)} | "
        f"dev_fp32={dev_cache['n_images']} imgs (Native={dev_cache['native_acc_pp']:.3f}%)",
        flush=True,
    )

    ls2_l = base_mlp["ls2"][target_glob_l].detach().float()
    db2_raw_l = experts["db2"][target_task_idx, target_glob_l].detach().float()

    # ------------------------------------------------------------------
    # Ref 0: Exact 2*N_nat (6,144) Full Native Differential Verification
    # ------------------------------------------------------------------
    ref_full, n_clip_ref6144 = build_exact_native_differential_reference(
        ln2_w=calib["ln2_w"][0],
        ln2_b=calib["ln2_b"][0],
        h_bar_mean=calib["h_bar_means"][0],
        h_bar_rms=calib["h_bar_rms"][0],
        ls2=ls2_l,
        db2_raw=db2_raw_l,
        W1_base=base_mlp["W1"][target_glob_l],
        b1_base=base_mlp["b1"][target_glob_l],
        W2_base=base_mlp["W2"][target_glob_l],
        dW1_task=experts["dW1"][target_task_idx, target_glob_l],
        db1_task=experts["db1"][target_task_idx, target_glob_l],
        dW2_task=experts["dW2"][target_task_idx, target_glob_l],
        source_expert=args.task,
        source_block=f"B{args.block}",
    )
    with torch.no_grad():
        h_ref_v = val_b_cache["in_domain_own"]["h"][:32].to(device)
        df_ref_true = val_b_cache["in_domain_own"]["dF"][:32].to(device)
        df_ref_pred = ref_full.forward(h_ref_v, include_bias=True)
        ref0_max_abs = float((df_ref_true - df_ref_pred).abs().max().item())
        ref0_rel_err = float(((df_ref_true - df_ref_pred).norm() / df_ref_true.norm().clamp_min(1e-8)).item())
    del ref_full
    print(f"[Ref 0: Exact 6,144 Native Diff] max_abs={ref0_max_abs:.2e} rel_err={ref0_rel_err:.2e} would_clip={n_clip_ref6144}", flush=True)

    # ------------------------------------------------------------------
    # Init Model & Calibration + Ref 1 (Zero-Training Init Baseline)
    # ------------------------------------------------------------------
    model = AdaptiveDiffTranscoder(
        k_init=args.k_init,
        d_model=768,
        n_native=int(base_mlp["W1"].shape[1]),
        source_expert=args.task,
        source_block=f"B{args.block}",
    ).to(device)
    init_info = model.init_from_native_rw_(
        ln2_w=calib["ln2_w"][0],
        ln2_b=calib["ln2_b"][0],
        h_bar_mean=calib["h_bar_means"][0],
        h_bar_rms=calib["h_bar_rms"][0],
        ls2=ls2_l,
        db2_raw=db2_raw_l,
        dF_rms=float(calib["dF_vec_rms"][0].item()),
        W1_base=base_mlp["W1"][target_glob_l],
        b1_base=base_mlp["b1"][target_glob_l],
        W2_base=base_mlp["W2"][target_glob_l],
        dW1_task=experts["dW1"][target_task_idx, target_glob_l],
        db1_task=experts["db1"][target_task_idx, target_glob_l],
        dW2_task=experts["dW2"][target_task_idx, target_glob_l],
        I_read_m=I_read_ltm[0, target_task_idx],
        I_write_m=I_write_ltm[0, target_task_idx],
        f_read=float(f_read_lt[0, target_task_idx].item()),
        seed=args.seed,
    )
    tau_calib_init = model.calibrate_tau_and_eps_(val_a_cache["in_domain_own"]["h"][:32])
    ab_ref1_init = model.compute_exact_ablation_scores(val_b_cache["in_domain_own"]["h"], val_b_cache["in_domain_own"]["dF"])
    ref1_init = {"k": int(args.k_init), "val_b_own_fvu": round(ab_ref1_init["fvu_v73_relmse"], 6)}
    print(f"[Init] {init_info} | tau_calib={tau_calib_init} | Ref1(K={args.k_init}) fvu={ref1_init['val_b_own_fvu']}", flush=True)

    opt, lr_spec = build_stage1_optimizer(model)
    base_lrs = [lr for _, lr in lr_spec]
    warmup_steps = 15 if args.smoke else 50
    g_step = 0
    val_a_history: List[dict] = []
    train_history: List[dict] = []
    growth_events: List[dict] = []
    prune_events: List[dict] = []

    def _eval_val(cache: dict, split_tag: str, step_now: int, phase_tag: str) -> dict:
        model.eval()
        own_res = model.compute_exact_ablation_scores(cache["in_domain_own"]["h"], cache["in_domain_own"]["dF"])
        mul_res = model.compute_exact_ablation_scores(cache["multi_context"]["h"], cache["multi_context"]["dF"])
        rec = {
            "step": int(step_now),
            "phase": phase_tag,
            "split": split_tag,
            "k_cur": int(model.K_cur),
            "in_domain_own": {k: own_res[k] for k in ("fvu_v73_relmse", "fvu_centered", "l0_mean", "dead_frac", "always_on_gt90_frac")},
            "multi_context": {k: mul_res[k] for k in ("fvu_v73_relmse", "fvu_centered", "l0_mean", "dead_frac", "always_on_gt90_frac")},
        }
        print(
            f"  [Eval {split_tag} step={step_now:4d} {phase_tag}] K={model.K_cur} "
            f"own_fvu={own_res['fvu_v73_relmse']:.5f}(ctr={own_res['fvu_centered']:.5f}) "
            f"multi_fvu={mul_res['fvu_v73_relmse']:.5f} L0={own_res['l0_mean']:.1f} "
            f"dead={own_res['dead_frac']*100:.2f}% >90%={own_res['always_on_gt90_frac']*100:.1f}%",
            flush=True,
        )
        return rec

    val_a_history.append(_eval_val(val_a_cache, "val_a_fp", 0, "init"))

    # ------------------------------------------------------------------
    # Phase 1: Burn-in (ungated) -> Calibrate JumpReLU log_tau & eps_tau -> Gated Initial Training
    # ------------------------------------------------------------------
    model.ungated_mask.fill_(True)
    g_step, h1 = run_train_steps(
        model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
        n_steps=args.burnin_steps, global_step=g_step, total_warmup_steps=warmup_steps,
        lambda_sp=0.0, lam_sp_start=0.0, log_prefix="p1_burnin", log_every=50, t0=t0,
    )
    train_history.extend(h1)
    val_a_history.append(_eval_val(val_a_cache, "val_a_fp", g_step, "p1_burnin"))

    tau_calib_post_burnin = model.calibrate_tau_and_eps_(val_a_cache["in_domain_own"]["h"][:32])
    print(f"[Calib Post-Burnin] {tau_calib_post_burnin}", flush=True)
    model.ungated_mask.fill_(False)
    g_step, h2 = run_train_steps(
        model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
        n_steps=args.gated_init_steps, global_step=g_step, total_warmup_steps=warmup_steps,
        lambda_sp=args.lambda_sp, lam_sp_start=0.0, log_prefix="p1_gated", log_every=50, t0=t0,
    )
    train_history.extend(h2)
    cur_val = _eval_val(val_a_cache, "val_a_fp", g_step, "p1_gated")
    val_a_history.append(cur_val)

    best_fvu_seen = cur_val["in_domain_own"]["fvu_v73_relmse"]
    best_snap = model.snapshot_state()

    # ------------------------------------------------------------------
    # Phase 2: Adaptive Residual-Driven Growth with Universal Convergence Check & Rollback
    # ------------------------------------------------------------------
    consec_small_gain = 0
    hit_safety_cap = False
    for g_round in range(args.max_grow_rounds):
        cur_fvu = cur_val["in_domain_own"]["fvu_v73_relmse"]
        if cur_fvu <= args.target_fvu:
            print(f"[Growth Stop] val_a own FVU={cur_fvu:.5f} <= target={args.target_fvu}", flush=True)
            break
        if model.K_cur >= args.k_safety_cap:
            hit_safety_cap = True
            print(f"[Growth Stop] reached safety guard line K={model.K_cur} >= {args.k_safety_cap}", flush=True)
            break

        # Universal convergence check before growing (Section VI)
        if not args.smoke and len(val_a_history) >= 2:
            prev_fvu = val_a_history[-2]["in_domain_own"]["fvu_v73_relmse"]
            for _settle in range(2):
                if (prev_fvu - cur_fvu) > 0.004:
                    print(f"  [Pre-Grow Settle] delta={prev_fvu - cur_fvu:.5f} > 0.004; training 150 more steps...", flush=True)
                    prev_fvu = cur_fvu
                    g_step, hs = run_train_steps(
                        model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
                        n_steps=150, global_step=g_step, total_warmup_steps=warmup_steps,
                        lambda_sp=args.lambda_sp, lam_sp_start=args.lambda_sp, log_prefix=f"p2_settle{g_round+1}", log_every=75, t0=t0,
                    )
                    train_history.extend(hs)
                    cur_val = _eval_val(val_a_cache, "val_a_fp", g_step, f"p2_settle{g_round+1}")
                    val_a_history.append(cur_val)
                    cur_fvu = cur_val["in_domain_own"]["fvu_v73_relmse"]
                    if cur_fvu < best_fvu_seen:
                        best_fvu_seen = cur_fvu
                        best_snap = model.snapshot_state()
                else:
                    break

        if cur_fvu <= args.target_fvu:
            break
        add_k = min(int(args.delta_k), int(args.k_safety_cap) - model.K_cur)
        if add_k <= 0:
            hit_safety_cap = True
            break

        pre_grow_snap = model.snapshot_state()
        pre_grow_opt_sd = copy.deepcopy(opt.state_dict())
        pre_grow_fvu = cur_fvu

        with torch.no_grad():
            h_res, df_res = sample_train_contexts_fp32(
                sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
                n_own=12, n_base=6, n_other_each=3,
            )
            model.eval()
            R_res = df_res - model.forward(h_res, include_bias=True)
            old_k, new_k, ginfo = model.grow_from_residual_(
                h_res, R_res,
                W1_base=base_mlp["W1"][target_glob_l],
                b1_base=base_mlp["b1"][target_glob_l],
                W2_base=base_mlp["W2"][target_glob_l],
                dW1_task=experts["dW1"][target_task_idx, target_glob_l],
                db1_task=experts["db1"][target_task_idx, target_glob_l],
                dW2_task=experts["dW2"][target_task_idx, target_glob_l],
                delta_k=add_k,
                seed=args.seed + g_round * 101,
            )
            sync_optimizer_after_resize_(opt, model, old_k, keep_mask=None)
        print(f"[Growth Round {g_round+1}] {ginfo}", flush=True)

        g_step, hg1 = run_train_steps(
            model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
            n_steps=args.grow_fit_steps, global_step=g_step, total_warmup_steps=warmup_steps,
            lambda_sp=0.0, lam_sp_start=0.0, freeze_first_k=old_k,
            log_prefix=f"p2_g{g_round+1}_fitnew", log_every=60, t0=t0,
        )
        train_history.extend(hg1)

        g_step, hg2 = run_train_steps(
            model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
            n_steps=args.grow_unfreeze_ug_steps, global_step=g_step, total_warmup_steps=warmup_steps,
            lambda_sp=0.0, lam_sp_start=0.0, freeze_first_k=0,
            log_prefix=f"p2_g{g_round+1}_ugjoint", log_every=60, t0=t0,
        )
        train_history.extend(hg2)

        model.ungated_mask.fill_(False)
        g_step, hg3 = run_train_steps(
            model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
            n_steps=args.grow_joint_steps, global_step=g_step, total_warmup_steps=warmup_steps,
            lambda_sp=args.lambda_sp, lam_sp_start=0.0, freeze_first_k=0,
            log_prefix=f"p2_g{g_round+1}_joint", log_every=100, t0=t0,
        )
        train_history.extend(hg3)
        post_val = _eval_val(val_a_cache, "val_a_fp", g_step, f"p2_g{g_round+1}_end")
        post_grow_fvu = post_val["in_domain_own"]["fvu_v73_relmse"]
        gain = pre_grow_fvu - post_grow_fvu

        # Growth acceptance gate (Section 5.2): rollback & stop if growth degraded val_a FVU
        if post_grow_fvu > pre_grow_fvu + 1e-4:
            print(f"[Growth Rollback] Round {g_round+1} degraded val_a FVU {pre_grow_fvu:.5f} -> {post_grow_fvu:.5f}; ROLLBACK & stop growth.", flush=True)
            model.restore_state(pre_grow_snap)
            opt, lr_spec = build_stage1_optimizer(model)
            opt.load_state_dict(pre_grow_opt_sd)
            growth_events.append({
                "round": g_round + 1, "status": "rollback", "old_k": old_k, "new_k": new_k,
                "pre_grow_val_a_own_fvu": round(pre_grow_fvu, 6), "post_grow_val_a_own_fvu": round(post_grow_fvu, 6),
                "fvu_reduction": round(gain, 6),
            })
            break

        cur_val = post_val
        val_a_history.append(cur_val)
        if post_grow_fvu < best_fvu_seen:
            best_fvu_seen = post_grow_fvu
            best_snap = model.snapshot_state()
        growth_events.append({
            "round": g_round + 1, "status": "accepted", "old_k": old_k, "new_k": new_k,
            "n_nat_added": ginfo["n_nat_added"], "n_res_added": ginfo["n_res_added"],
            "n_gain_clipped": ginfo["n_gain_clipped"],
            "pre_grow_val_a_own_fvu": round(pre_grow_fvu, 6), "post_grow_val_a_own_fvu": round(post_grow_fvu, 6),
            "fvu_reduction": round(gain, 6),
        })
        if gain < 0.0015:
            consec_small_gain += 1
        else:
            consec_small_gain = 0
        if consec_small_gain >= 2:
            print(f"[Growth Stop] 2 consecutive rounds gain < 0.0015 (gain={gain:.5f}); saturated.", flush=True)
            break

    # Restore best validation checkpoint from Phase 2 if final round ended slightly higher
    if cur_val["in_domain_own"]["fvu_v73_relmse"] > best_fvu_seen + 1e-6:
        print(f"[Restore Best] restoring best_snap with val_a_own={best_fvu_seen:.5f}", flush=True)
        model.restore_state(best_snap)
        opt, lr_spec = build_stage1_optimizer(model)

    # Zero-training Ref 1 at matched final K_cur before pruning
    with torch.no_grad():
        m_ref1_k = AdaptiveDiffTranscoder(k_init=model.K_cur, d_model=768, n_native=int(base_mlp["W1"].shape[1])).to(device)
        m_ref1_k.init_from_native_rw_(
            ln2_w=calib["ln2_w"][0], ln2_b=calib["ln2_b"][0], h_bar_mean=calib["h_bar_means"][0], h_bar_rms=calib["h_bar_rms"][0],
            ls2=ls2_l, db2_raw=db2_raw_l, dF_rms=float(calib["dF_vec_rms"][0].item()),
            W1_base=base_mlp["W1"][target_glob_l], b1_base=base_mlp["b1"][target_glob_l], W2_base=base_mlp["W2"][target_glob_l],
            dW1_task=experts["dW1"][target_task_idx, target_glob_l], db1_task=experts["db1"][target_task_idx, target_glob_l], dW2_task=experts["dW2"][target_task_idx, target_glob_l],
            I_read_m=I_read_ltm[0, target_task_idx], I_write_m=I_write_ltm[0, target_task_idx],
            f_read=float(f_read_lt[0, target_task_idx].item()), seed=args.seed,
        )
        ab_ref1_k = m_ref1_k.compute_exact_ablation_scores(val_b_cache["in_domain_own"]["h"], val_b_cache["in_domain_own"]["dF"])
        ref1_matched_k = {"k": int(model.K_cur), "val_b_own_fvu": round(ab_ref1_k["fvu_v73_relmse"], 6)}
        del m_ref1_k
    print(f"[Ref 1 Matched-K={ref1_matched_k['k']} Zero-Train] val_b own_fvu={ref1_matched_k['val_b_own_fvu']}", flush=True)

    # ------------------------------------------------------------------
    # Phase 3: Small-Batch Exact-Ablation Pruning with Dual-Context Rollback Guard
    # ------------------------------------------------------------------
    model.ungated_mask.fill_(False)
    for p_round in range(args.max_prune_rounds):
        model.eval()
        ab_own = model.compute_exact_ablation_scores(val_a_cache["in_domain_own"]["h"], val_a_cache["in_domain_own"]["dF"])
        ab_mul = model.compute_exact_ablation_scores(val_a_cache["multi_context"]["h"], val_a_cache["multi_context"]["dF"])
        pre_own_fvu = ab_own["fvu_v73_relmse"]
        pre_mul_fvu = ab_mul["fvu_v73_relmse"]
        K_now = model.K_cur
        cand_mask = (
            (ab_own["I_global"] < args.prune_i_global)
            & (ab_own["I_max_img"] < args.prune_i_max_img)
            & (ab_mul["I_global"] < args.prune_i_global)
        )
        n_cand = int(cand_mask.sum().item())
        if n_cand == 0 or K_now <= 1:
            print(f"[Prune Round {p_round+1}] 0 safe candidates; stopping prune.", flush=True)
            break

        max_drop = min(K_now - 1, max(1, int(math.floor(K_now * float(args.prune_max_frac)))))
        cand_idx = torch.nonzero(cand_mask, as_tuple=False).view(-1)
        order = torch.argsort(ab_own["I_global"][cand_idx], descending=False)
        drop_idx = cand_idx[order[:max_drop]]
        keep_mask = torch.ones(K_now, dtype=torch.bool)
        keep_mask[drop_idx] = False

        snap_m = model.snapshot_state()
        snap_opt = copy.deepcopy(opt.state_dict())
        old_k, new_k = model.prune_by_mask_(keep_mask)
        sync_optimizer_after_resize_(opt, model, old_k, keep_mask=keep_mask)

        imm_own = model.compute_exact_ablation_scores(val_a_cache["in_domain_own"]["h"], val_a_cache["in_domain_own"]["dF"])
        imm_mul = model.compute_exact_ablation_scores(val_a_cache["multi_context"]["h"], val_a_cache["multi_context"]["dF"])
        imm_d_own = imm_own["fvu_v73_relmse"] - pre_own_fvu
        imm_d_mul = imm_mul["fvu_v73_relmse"] - pre_mul_fvu
        if imm_d_own > 0.003 or imm_d_mul > 0.004:
            print(f"  [Prune Rollback-Immediate] drop={len(drop_idx)} own={imm_d_own:+.5f} multi={imm_d_mul:+.5f} -> ROLLBACK", flush=True)
            model.restore_state(snap_m)
            opt, lr_spec = build_stage1_optimizer(model)
            opt.load_state_dict(snap_opt)
            prune_events.append({"round": p_round + 1, "status": "rollback_immediate", "n_drop_attempted": len(drop_idx), "imm_delta_own": round(imm_d_own, 6), "imm_delta_multi": round(imm_d_mul, 6)})
            break

        g_step, hp = run_train_steps(
            model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
            n_steps=args.prune_recover_steps, global_step=g_step, total_warmup_steps=warmup_steps,
            lambda_sp=args.lambda_sp, lam_sp_start=args.lambda_sp, log_prefix=f"p3_prune{p_round+1}", log_every=60, t0=t0,
        )
        train_history.extend(hp)
        post_val = _eval_val(val_a_cache, "val_a_fp", g_step, f"p3_prune{p_round+1}")
        post_d_own = post_val["in_domain_own"]["fvu_v73_relmse"] - pre_own_fvu
        post_d_mul = post_val["multi_context"]["fvu_v73_relmse"] - pre_mul_fvu
        if post_d_own > 0.002 or post_d_mul > 0.003:
            print(f"  [Prune Rollback-PostRecover] drop={len(drop_idx)} own={post_d_own:+.5f} multi={post_d_mul:+.5f} -> ROLLBACK", flush=True)
            model.restore_state(snap_m)
            opt, lr_spec = build_stage1_optimizer(model)
            opt.load_state_dict(snap_opt)
            prune_events.append({"round": p_round + 1, "status": "rollback_post", "n_drop_attempted": len(drop_idx), "post_delta_own": round(post_d_own, 6), "post_delta_multi": round(post_d_mul, 6)})
            break

        val_a_history.append(post_val)
        prune_events.append({
            "round": p_round + 1, "status": "accepted", "old_k": old_k, "new_k": new_k,
            "n_dropped": int(len(drop_idx)), "imm_delta_own": round(imm_d_own, 6), "post_delta_own": round(post_d_own, 6),
        })

    # ------------------------------------------------------------------
    # Phase 3B: JumpReLU Fidelity-Sparsity Pareto Sweep (incl. Ref 2 lambda_sp=0)
    # ------------------------------------------------------------------
    sparsity_sweep: List[dict] = []
    if args.run_sparsity_sweep and (not args.no_sparsity_sweep):
        base_m_snap = model.snapshot_state()
        base_opt_sd = copy.deepcopy(opt.state_dict())
        lam_grid = [0.0, 1e-5] if args.smoke else [0.0, 2e-6, 1e-5, 3e-5, 1e-4]
        print(f"[Sparsity Sweep] grid={lam_grid} steps={args.sweep_steps}", flush=True)
        for lam_cand in lam_grid:
            model.restore_state(base_m_snap)
            opt_sw, sw_spec = build_stage1_optimizer(model)
            opt_sw.load_state_dict(base_opt_sd)
            sw_lrs = [lr for _, lr in sw_spec]
            _, _ = run_train_steps(
                model, opt_sw, sw_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
                n_steps=args.sweep_steps, global_step=warmup_steps + 1, total_warmup_steps=warmup_steps,
                lambda_sp=lam_cand, lam_sp_start=lam_cand, log_prefix=f"sw_{lam_cand:.0e}", log_every=args.sweep_steps, t0=t0,
            )
            model.eval()
            ab_sw_own = model.compute_exact_ablation_scores(val_b_cache["in_domain_own"]["h"], val_b_cache["in_domain_own"]["dF"])
            ab_sw_mul = model.compute_exact_ablation_scores(val_b_cache["multi_context"]["h"], val_b_cache["multi_context"]["dF"])
            ev_sw = eval_clip_from_dev_cache(wrapper, heads, experts, dev_cache, model, device, bs=32, verify_canonical=False)
            ev_sw.pop("_logits_tc", None)
            tau_sw = model.effective_tau().detach().cpu().numpy()
            k_active = int((ab_sw_own["act_rate"].numpy() >= 1e-4).sum())
            row = {
                "lambda_sp": float(lam_cand),
                "k_cur": int(model.K_cur),
                "k_active": k_active,
                "l0_mean": round(float(ab_sw_own["l0_mean"]), 3),
                "l0_over_k": round(float(ab_sw_own["l0_mean"]) / max(1, int(model.K_cur)), 5),
                "dead_frac": round(float(ab_sw_own["dead_frac"]), 5),
                "always_on_gt90_frac": round(float(ab_sw_own["always_on_gt90_frac"]), 5),
                "tau_med": round(float(np.median(tau_sw)), 6),
                "val_b_own_fvu": round(float(ab_sw_own["fvu_v73_relmse"]), 6),
                "val_b_multi_fvu": round(float(ab_sw_mul["fvu_v73_relmse"]), 6),
                "real_clip_acc_pp": ev_sw["transcoder_acc_pp"],
                "real_clip_delta_pp": ev_sw["delta_pp"],
                "expert_pred_agreement_pct": ev_sw["expert_prediction_agreement_pct"],
                "real_clip_kl": ev_sw["kl_native_to_transcoder"],
            }
            sparsity_sweep.append(row)
            print(f"  [Sweep lam={lam_cand:.0e}] {row}", flush=True)
        model.restore_state(base_m_snap)
        opt, lr_spec = build_stage1_optimizer(model)
        opt.load_state_dict(base_opt_sd)

    # ------------------------------------------------------------------
    # Phase 4: Freeze, Canonical Export & Verify, Final Audit, & Single-Primitive Interventions
    # ------------------------------------------------------------------
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()

    canonical_theta = model.export_canonical_theta().cpu()
    with torch.no_grad():
        h_vb = val_b_cache["in_domain_own"]["h"].to(device)
        det_vb_m = model.forward(h_vb, include_bias=True, return_details=True)
        df_vb_m = det_vb_m["dF_hat"]
        q_vb = model.to_canonical_q(h_vb)
        df_vb_c, a_vb_c = AdaptiveDiffTranscoder.forward_from_canonical_theta(
            q_vb, canonical_theta.to(device), c_bias=model.c_bias, ungated_mask=model.ungated_mask, include_bias=True, eps_tau=model.eps_tau
        )
        vb_can_max_abs = float((df_vb_m - df_vb_c).abs().max().item())
        vb_can_rel_err = float(((df_vb_m - df_vb_c).norm() / df_vb_m.norm().clamp_min(1e-8)).item())
        flips = (det_vb_m["a"].abs() > 0) != (a_vb_c.abs() > 0)
        vb_gate_match = float((~flips).float().mean().item())
        vb_n_flips = int(flips.sum().item())
        vb_max_flip_margin = (
            float((det_vb_m["r"].abs() - det_vb_m["tau"].view(1, 1, -1)).abs()[flips].max().item())
            if vb_n_flips > 0 else 0.0
        )
        away_tok = ((det_vb_m["r"].abs() - det_vb_m["tau"].view(1, 1, -1)).abs() > 1e-4).all(dim=-1)
        vb_away_max_abs = float((df_vb_m - df_vb_c)[away_tok].abs().max().item()) if bool(away_tok.any().item()) else vb_can_max_abs

    ab_vb_own = model.compute_exact_ablation_scores(val_b_cache["in_domain_own"]["h"], val_b_cache["in_domain_own"]["dF"])
    ab_vb_mul = model.compute_exact_ablation_scores(val_b_cache["multi_context"]["h"], val_b_cache["multi_context"]["dF"])

    clip_eval = eval_clip_from_dev_cache(wrapper, heads, experts, dev_cache, model, device, bs=32, verify_canonical=True)
    logits_base_tc = clip_eval.pop("_logits_tc")
    if args.no_interventions:
        interventions = []
    else:
        interventions = run_single_primitive_clip_interventions(
            wrapper, heads, experts, dev_cache, model, ab_vb_own, logits_base_tc, device, bs=32
        )

    m1_gate_passed = bool(
        ab_vb_own["fvu_v73_relmse"] <= 0.05
        and abs(clip_eval["delta_pp"]) <= 0.3
        and vb_away_max_abs < 1e-4
    )
    print(
        f"[Stage I v1.1 Final] K_final={model.K_cur} prov={model.provenance_summary()} | "
        f"val_b own={ab_vb_own['fvu_v73_relmse']:.5f} multi={ab_vb_mul['fvu_v73_relmse']:.5f} | "
        f"L0={ab_vb_own['l0_mean']:.2f} ({ab_vb_own['l0_mean']/max(1, model.K_cur):.4f}) | "
        f"RealCLIP {clip_eval['task']}={clip_eval['transcoder_acc_pp']:.3f}% (Native={clip_eval['native_acc_pp']:.3f}%, "
        f"delta={clip_eval['delta_pp']:+.4f}pp, agree={clip_eval['expert_prediction_agreement_pct']:.2f}%, kl={clip_eval['kl_native_to_transcoder']:.5f}) | "
        f"gate_passed={m1_gate_passed}",
        flush=True,
    )

    ckpt_path = os.path.join(args.out_dir, f"stage1_primitives_{args.task}_B{args.block}.pt")
    payload = {
        "task": args.task,
        "block": f"B{args.block}",
        "target_task_idx": target_task_idx,
        "target_glob_l": target_glob_l,
        "m1_gate_passed": m1_gate_passed,
        "k_final": int(model.K_cur),
        "state_dict": model.state_dict(),
        "canonical_theta": canonical_theta,
        "c_bias": model.c_bias.detach().cpu(),
        "ln2_w": model.ln2_w.detach().cpu(),
        "ln2_b": model.ln2_b.detach().cpu(),
        "ls2": model.ls2.detach().cpu(),
        "h_bar_mean": model.h_bar_mean.detach().cpu(),
        "h_bar_rms": model.h_bar_rms.detach().cpu(),
        "primitive_id": model.primitive_id.detach().cpu(),
        "source_native_index": model.source_native_index.detach().cpu(),
        "source_rw_type": model.source_rw_type.detach().cpu(),
        "I_global_val_b_own": ab_vb_own["I_global"],
        "I_max_img_val_b_own": ab_vb_own["I_max_img"],
        "act_rate_val_b_own": ab_vb_own["act_rate"],
        "I_global_val_b_multi": ab_vb_mul["I_global"],
        "args": vars(args),
    }
    torch.save(payload, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    lam_np = model.lam_diff.detach().cpu().numpy()
    tau_np = model.effective_tau().detach().cpu().numpy()
    ar_np = ab_vb_own["act_rate"].numpy()
    ig_sorted = np.sort(ab_vb_own["I_global"].numpy())[::-1]
    im_sorted = ab_vb_own["I_max_img"].numpy()[np.argsort(ab_vb_own["I_global"].numpy())[::-1]]

    report = {
        "milestone": "MHRON_8.0_Stage1_v1.1_M1",
        "m1_gate_passed": m1_gate_passed,
        "training_probe_precision": "FP32_over_BF16_B4_cache",
        "clip_dev_eval_precision": "strict_FP32_end_to_end",
        "task": args.task,
        "block": f"B{args.block}",
        "git_commit": get_git_commit(_HERE),
        "ckpt": ckpt_path,
        "ckpt_sha256": ckpt_sha,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3) if torch.cuda.is_available() else 0.0,
        "args": vars(args),
        "init_info": init_info,
        "tau_calibration": {"init": tau_calib_init, "post_burnin": tau_calib_post_burnin},
        "ref0_exact_native_6144": {
            "max_abs_err": ref0_max_abs,
            "rel_err": ref0_rel_err,
            "would_clip_at_005_64": n_clip_ref6144,
        },
        "ref1_zero_training_native_energy": {"init_k": ref1_init, "matched_k": ref1_matched_k},
        "provenance_summary": model.provenance_summary(),
        "hit_safety_cap": bool(hit_safety_cap),
        "k_final": int(model.K_cur),
        "growth_events": growth_events,
        "prune_events": prune_events,
        "val_a_trajectory": val_a_history,
        "val_b_final": {
            "in_domain_own": {k: round(float(ab_vb_own[k]), 6) for k in ("fvu_v73_relmse", "fvu_centered", "l0_mean", "dead_frac", "always_on_gt90_frac")},
            "multi_context": {k: round(float(ab_vb_mul[k]), 6) for k in ("fvu_v73_relmse", "fvu_centered", "l0_mean", "dead_frac", "always_on_gt90_frac")},
            "l0_over_k_final_own": round(float(ab_vb_own["l0_mean"]) / max(1, int(model.K_cur)), 6),
        },
        "act_rate_quantiles_val_b_own": _quantiles_summary(ar_np),
        "sparsity_sweep": sparsity_sweep,
        "single_primitive_interventions": interventions,
        "canonical_verify": {
            "val_b_max_abs_err": vb_can_max_abs,
            "val_b_rel_err": vb_can_rel_err,
            "val_b_gate_match_rate": vb_gate_match,
            "val_b_n_boundary_flips": vb_n_flips,
            "val_b_max_flip_margin": vb_max_flip_margin,
            "val_b_away_from_boundary_max_abs": vb_away_max_abs,
            "clip_dev_fp32_dF_max_abs_err": clip_eval["canonical_dF_max_abs_err"],
            "clip_dev_fp32_logit_max_abs_err": clip_eval["canonical_logit_max_abs_err"],
        },
        "real_clip_single_layer": clip_eval,
        "diff_param_stats": {
            "lam_mean": round(float(lam_np.mean()), 4),
            "lam_med": round(float(np.median(lam_np)), 4),
            "lam_frac_eq_0": round(float((lam_np < 1e-6).mean()), 4),
            "lam_frac_gt_05": round(float((lam_np > 0.5).mean()), 4),
            "tau_quantiles": _quantiles_summary(tau_np),
        },
        "final_unit_summary": {
            "I_global_sorted": [float(x) for x in ig_sorted.tolist()],
            "I_max_img_sorted": [float(x) for x in im_sorted.tolist()],
            "lam_diff_vals": [float(x) for x in lam_np.tolist()],
            "tau_vals": [float(x) for x in tau_np.tolist()],
        },
    }

    json_path = os.path.join(args.out_dir, f"stage1_{args.task}_B{args.block}_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    png_path = os.path.join(args.out_dir, f"stage1_{args.task}_B{args.block}_overview.png")
    make_m1_figure(report, png_path)
    print(f"[DONE] Saved {json_path} and {png_path} | elapsed={report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
