"""
MHRON 8.0 Stage I Trainer & Verifier (Milestone 1: Adaptive Sparse Differential Transcoder, Single-Task Single-Block).

Reuses frozen CLIP ViT-B/16 base + Phase 0 expert deltas and v7.1 stratified B4 probe cache,
running all B5..target_block hidden-state collection, training, exact ablation, canonical export,
and Real CLIP Dev single-layer replacement in strict FP32 (autocast disabled, TF32 disabled).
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
from rw_set_lorentz import native_gelu  # noqa: E402
from train_mhron60_lorentz import _cosine_warmup_lr  # noqa: E402
from train_mhron70_capability import _compute_pre_ln2_stats_and_native_bias, _compute_functional_rw_importance  # noqa: E402
from data_pipeline_v71 import ClassBalancedQueueSampler, build_or_load_probe_b4_v71  # noqa: E402
from stage1_diff_transcoder import (  # noqa: E402
    AdaptiveDiffTranscoder,
    PARAM_NAMES_1D,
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


@torch.no_grad()
def forward_to_block_ln2_fp32(
    wrapper: FrozenCLIPMLPWrapper,
    hb4: torch.Tensor,
    experts: Dict[str, object],
    ctx_task_idx: Optional[int],
    target_glob_l: int,
) -> torch.Tensor:
    """
    Propagate hb4 [197, B, 768] in strict FP32 through CLIP blocks 0..(target_glob_l-1) using either
    base weights (ctx_task_idx=None) or task expert deltas, then return target block ln_2(x_mid) [B, 197, 768].
    """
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
    """
    Build CPU FP32 evaluation cache for split_key ('val_a_fp' or 'val_b_fp'):
      - in_domain_own: target-task images run along own expert trajectory (196 imgs).
      - multi_context: target images along own + base trajectories, plus other-task images along their trajectories.
    """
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
    mh_list = [h_own, h_base]
    mdf_list = [df_own, df_base]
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
    """
    Sample 8 images/step (50% own, 25% base, 12.5% other0, 12.5% other1) with strict FP32 forward & diff target.
    Returns (h_ln2 [B, 197, 768], dF_true [B, 197, 768]) on device.
    """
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
    """Run n_steps of strict FP32 Stage I optimization (L_rec + lambda_sp * L_sparse)."""
    history = []
    model.train()
    sp0 = float(lambda_sp if lam_sp_start is None else lam_sp_start)
    sp1 = float(lambda_sp)
    n_steps = int(n_steps)

    for s_loc in range(n_steps):
        global_step += 1
        frac = float(s_loc + 1) / float(max(1, n_steps))
        cur_lam_sp = sp0 + (sp1 - sp0) * frac

        # Warmup on global_step, gentle decay only after step 1200 to preserve late adaptation
        if global_step <= total_warmup_steps:
            lr_mult = float(global_step) / float(max(1, total_warmup_steps))
        else:
            lr_mult = 1.0
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        h_b, df_b = sample_train_contexts_fp32(
            sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device
        )
        old_snap = None
        if freeze_first_k > 0:
            old_snap = {name: getattr(model, name).data[:freeze_first_k].clone() for name in PARAM_NAMES_1D}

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
        if old_snap is not None:
            with torch.no_grad():
                for name in PARAM_NAMES_1D:
                    getattr(model, name).data[:freeze_first_k].copy_(old_snap[name])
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
def evaluate_real_clip_single_layer_fp32(
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    val_preprocess,
    experts: Dict[str, object],
    target_task_idx: int,
    target_glob_l: int,
    model: AdaptiveDiffTranscoder,
    device: torch.device,
    bs: int = 32,
    max_imgs: Optional[int] = None,
) -> Dict[str, object]:
    """
    End-to-end STRICT FP32 (use_bf16=False even for B1..B4) Real CLIP Dev single-layer replacement eval
    on target_task test_dataset (814 CarsVal images), verifying identical results for AdaptiveDiffTranscoder
    AND exported canonical_theta.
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

    ct = model.export_canonical_theta().to(device)
    c_bias = model.c_bias.to(device)
    ug_mask = model.ungated_mask.to(device)
    eps_tau = model.eps_tau

    logits_native, logits_tc, logits_can, lbls_all = [], [], [], []
    max_canon_h_err = 0.0

    model.eval()
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                b_img, b_lbl = batch[0].to(device), batch[1].long().to(device)
            else:
                b_img, b_lbl = batch["images"].to(device), batch["labels"].long().to(device)
            lbls_all.append(b_lbl.cpu())
            B_now = int(b_img.shape[0])

            # Pure FP32 stem + B1..B4
            hb4 = wrapper.extract_b4(b_img.float(), use_bf16=False).float()

            def _run_clip_from_b4(mode: str) -> torch.Tensor:
                x = hb4.clone()
                h_tgt_cap = None
                for l, blk_idx in enumerate(blocks):
                    blk = v.transformer.resblocks[blk_idx]
                    mlp = blk.mlp
                    x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    h_l = blk.ln_2(x)
                    if mode != "native" and l == target_glob_l:
                        h_tgt_cap = h_l
                        u0 = F.linear(h_l, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                        y_base = blk.ls_2(F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())).float()
                        ht = h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                        if mode == "transcoder":
                            dF_hat = model.forward(ht, include_bias=True)
                        else:
                            q_l = model.to_canonical_q(ht)
                            dF_hat, _ = AdaptiveDiffTranscoder.forward_from_canonical_theta(
                                q_l, ct, c_bias=c_bias, ungated_mask=ug_mask, include_bias=True, eps_tau=eps_tau
                            )
                        x = x + y_base + dF_hat.view(B_now, 197, 768).permute(1, 0, 2)
                    else:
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
                lg = head_t(xf)
                return lg, h_tgt_cap

            lg_nat, _ = _run_clip_from_b4("native")
            lg_tc, h_cap = _run_clip_from_b4("transcoder")
            lg_can, _ = _run_clip_from_b4("canonical")

            ht_chk = h_cap.permute(1, 0, 2).reshape(-1, 768)
            df_t = model.forward(ht_chk, include_bias=True)
            df_c, _ = AdaptiveDiffTranscoder.forward_from_canonical_theta(
                model.to_canonical_q(ht_chk), ct, c_bias=c_bias, ungated_mask=ug_mask, include_bias=True, eps_tau=eps_tau
            )
            max_canon_h_err = max(max_canon_h_err, float((df_t - df_c).abs().max().item()))

            logits_native.append(lg_nat.cpu())
            logits_tc.append(lg_tc.cpu())
            logits_can.append(lg_can.cpu())

    lnat = torch.cat(logits_native, dim=0)
    ltc = torch.cat(logits_tc, dim=0)
    lcan = torch.cat(logits_can, dim=0)
    lbl = torch.cat(lbls_all, dim=0)

    acc_nat = 100.0 * float((lnat.argmax(dim=-1) == lbl).float().mean().item())
    acc_tc = 100.0 * float((ltc.argmax(dim=-1) == lbl).float().mean().item())
    acc_can = 100.0 * float((lcan.argmax(dim=-1) == lbl).float().mean().item())
    logit_max_diff = float((ltc - lcan).abs().max().item())

    out = {
        "task": task,
        "block": f"B{blocks[target_glob_l] + 1}",
        "n_images": int(lbl.numel()),
        "strict_fp32_end_to_end": True,
        "native_acc_pp": round(acc_nat, 3),
        "transcoder_acc_pp": round(acc_tc, 3),
        "canonical_theta_acc_pp": round(acc_can, 3),
        "delta_pp": round(acc_tc - acc_nat, 4),
        "canonical_dF_max_abs_err": float(max_canon_h_err),
        "canonical_logit_max_abs_err": float(logit_max_diff),
    }
    if task == "Cars":
        out["cars196_native"] = _cars_per_class_stats(lnat, lbl)
        out["cars196_transcoder"] = _cars_per_class_stats(ltc, lbl)
    return out


def make_m1_figure(report: dict, out_png: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.suptitle(
        f"MHRON 8.0 Stage I — M1 ({report['task']} {report['block']} Adaptive Sparse Differential Transcoder)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: Training & Adaptive Growth / Prune FVU Trajectory
    ax = axes[0, 0]
    val_hist = report["val_a_trajectory"]
    steps = [v["step"] for v in val_hist]
    fvu_own = [v["in_domain_own"]["fvu_v73_relmse"] for v in val_hist]
    fvu_mul = [v["multi_context"]["fvu_v73_relmse"] for v in val_hist]
    k_vals = [v["k_cur"] for v in val_hist]
    ax.plot(steps, fvu_own, "-o", color="#d95f02", lw=2.0, ms=4, label="val_a In-Dom Own FVU")
    ax.plot(steps, fvu_mul, "-s", color="#1b9e77", lw=1.8, ms=4, label="val_a Multi-Ctx FVU")
    ax.axhline(0.17797, ls="--", color="#e6ab02", lw=1.5, label="7.3 Baseline Cars B10 (0.1780)")
    ax.axhline(report["args"]["target_fvu"], ls=":", color="#555555", lw=1.4, label=f"Target ({report['args']['target_fvu']})")
    ax2 = ax.twinx()
    ax2.step(steps, k_vals, where="post", color="#7570b3", alpha=0.55, lw=1.8, label="K_cur")
    ax2.set_ylabel("Capacity K_cur", color="#7570b3")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("val_a_fp FVU (v7.3 RelMSE)")
    ax.set_title("A. Adaptive Growth & Pruning Trajectory")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    # Panel B: Final val_b_fp & Real CLIP Cars Dev Accuracy Comparison
    ax = axes[0, 1]
    clip_ev = report["real_clip_single_layer"]
    vb_own = report["val_b_final"]["in_domain_own"]
    vb_mul = report["val_b_final"]["multi_context"]
    labels = ["7.3 Cars B10\n(64x64)", "8.0 Stage I\nIn-Dom Own", "8.0 Stage I\nMulti-Ctx"]
    vals = [0.17797, vb_own["fvu_v73_relmse"], vb_mul["fvu_v73_relmse"]]
    bars = ax.bar(labels, vals, color=["#e6ab02", "#d95f02", "#1b9e77"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Independent val_b_fp RelMSE FVU")
    ax.set_title(
        f"B. Independent val_b_fp & Real CLIP FP32\n"
        f"CarsDev={clip_ev['transcoder_acc_pp']:.2f}% (Native={clip_ev['native_acc_pp']:.2f}%, {clip_ev['delta_pp']:+.3f}pp)"
    )
    ax.set_ylim(0, max(vals) * 1.25 + 0.01)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel C: Exact Ablation Importance & Activation Sparsity Distribution
    ax = axes[1, 0]
    ab_sum = report["final_unit_summary"]
    ig = np.array(ab_sum["I_global_sorted"], dtype=np.float64)
    im = np.array(ab_sum["I_max_img_sorted"], dtype=np.float64)
    x_idx = np.arange(len(ig))
    ax.semilogy(x_idx, np.clip(ig, 1e-9, None), color="#386cb0", lw=1.8, label="I_global (leave-1-out)")
    ax.semilogy(x_idx, np.clip(im, 1e-9, None), color="#f0027f", lw=1.4, alpha=0.8, label="I_max_img (peak 1-img)")
    ax.axhline(report["args"]["prune_i_global"], ls="--", color="#386cb0", alpha=0.6, lw=1.0)
    ax.axhline(report["args"]["prune_i_max_img"], ls="--", color="#f0027f", alpha=0.6, lw=1.0)
    ax.set_xlabel(f"Units sorted by I_global (K_final={len(ig)})")
    ax.set_ylabel("Exact Local Ablation Delta-MSE (log)")
    ax.set_title(
        f"C. Unit Contribution Tail (E[L0]={vb_own['l0_mean']:.1f}/{len(ig)}, "
        f"act_ratio={vb_own['l0_mean']/max(1, len(ig)):.3f})"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel D: Differential lam_diff & Two-Sided tau Distributions
    ax = axes[1, 1]
    lam_vals = np.array(ab_sum["lam_diff_vals"], dtype=np.float64)
    tau_vals = np.array(ab_sum["tau_vals"], dtype=np.float64)
    ax.hist(lam_vals, bins=24, range=(0.0, 1.5), color="#66a61e", alpha=0.75, edgecolor="white", label=f"lam_diff (med={np.median(lam_vals):.3f})")
    ax_t = ax.twinx()
    ax_t.hist(tau_vals, bins=24, range=(0.0, max(0.8, float(tau_vals.max()) + 0.05)), color="#7570b3", alpha=0.45, histtype="stepfilled", label=f"tau (med={np.median(tau_vals):.3f})")
    ax.set_xlabel("Parameter Value")
    ax.set_ylabel("Unit Count (lam_diff)", color="#66a61e")
    ax_t.set_ylabel("Unit Count (tau)", color="#7570b3")
    ax.set_title(
        f"D. Differential & Gate Params (lam>0.5: {float((lam_vals > 0.5).mean())*100:.1f}%, dead: {vb_own['dead_frac']*100:.2f}%)"
    )
    ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Cars", choices=list(TASKS_3))
    p.add_argument("--block", type=int, default=10, help="1-indexed ViT block 5..12 (default 10 = B10)")
    p.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v80/results_m1_cars_b10")
    p.add_argument("--probe_cache", type=str, default="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    p.add_argument("--k_init", type=int, default=512)
    p.add_argument("--delta_k", type=int, default=256)
    p.add_argument("--target_fvu", type=float, default=0.03)
    p.add_argument("--k_safety_cap", type=int, default=4096)
    p.add_argument("--lambda_sp", type=float, default=2e-5)
    p.add_argument("--burnin_steps", type=int, default=250)
    p.add_argument("--gated_init_steps", type=int, default=350)
    p.add_argument("--grow_fit_steps", type=int, default=120)
    p.add_argument("--grow_unfreeze_ug_steps", type=int, default=60)
    p.add_argument("--grow_joint_steps", type=int, default=250)
    p.add_argument("--max_grow_rounds", type=int, default=16)
    p.add_argument("--prune_i_global", type=float, default=1e-5)
    p.add_argument("--prune_i_max_img", type=float, default=5e-4)
    p.add_argument("--prune_max_frac", type=float, default=0.08)
    p.add_argument("--prune_recover_steps", type=int, default=120)
    p.add_argument("--max_prune_rounds", type=int, default=4)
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

    assert 5 <= int(args.block) <= 12
    target_glob_l = int(args.block) - 5
    target_task_idx = TASKS_3.index(args.task)

    disable_tf32()
    torch.manual_seed(int(args.seed))
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    print(f"[MHRON 8.0 Stage I M1] task={args.task} block=B{args.block} (glob_l={target_glob_l}) device={device} smoke={args.smoke}", flush=True)
    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    val_preprocess = enc.val_preprocess
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    wrapper.eval()
    base_mlp = wrapper.get_base_mlp_params(device=device)
    experts = load_phase0_experts(device=device)

    probe = build_or_load_probe_b4_v71(wrapper, val_preprocess, experts, device, cache_path=args.probe_cache)
    sampler = ClassBalancedQueueSampler(probe, split_key="train_rec", seed=args.seed)

    # Pre-LN2 calibration + functional Read/Write importance on init_calib (same helper as 7.3)
    calib = _compute_pre_ln2_stats_and_native_bias(
        wrapper, base_mlp, probe, experts, [target_glob_l], device=device, use_v71_calib=True
    )
    I_read_ltm, I_write_ltm, f_read_lt = _compute_functional_rw_importance(
        wrapper, base_mlp, probe, experts, [target_glob_l], device=device, eval_bs=24
    )

    val_a_cache = build_eval_cache_fp32(wrapper, probe, experts, "val_a_fp", target_task_idx, target_glob_l, device)
    val_b_cache = build_eval_cache_fp32(wrapper, probe, experts, "val_b_fp", target_task_idx, target_glob_l, device)
    print(
        f"[Eval Caches FP32] val_a own={tuple(val_a_cache['in_domain_own']['h'].shape)}, "
        f"multi={tuple(val_a_cache['multi_context']['h'].shape)} | "
        f"val_b own={tuple(val_b_cache['in_domain_own']['h'].shape)}, "
        f"f_read={float(f_read_lt[0, target_task_idx].item()):.4f}",
        flush=True,
    )

    ls2_l = base_mlp["ls2"][target_glob_l].detach().float()
    db2_raw_l = experts["db2"][target_task_idx, target_glob_l].detach().float()
    model = AdaptiveDiffTranscoder(k_init=args.k_init, d_model=768, n_native=int(base_mlp["W1"].shape[1]), eps_tau=0.05).to(device)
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
    print(f"[Init] {init_info}", flush=True)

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
            "in_domain_own": {k: own_res[k] for k in ("fvu_v73_relmse", "fvu_centered", "l0_mean", "dead_frac")},
            "multi_context": {k: mul_res[k] for k in ("fvu_v73_relmse", "fvu_centered", "l0_mean", "dead_frac")},
        }
        print(
            f"  [Eval {split_tag} step={step_now:4d} {phase_tag}] K={model.K_cur} "
            f"own_fvu={own_res['fvu_v73_relmse']:.5f}(ctr={own_res['fvu_centered']:.5f}) "
            f"multi_fvu={mul_res['fvu_v73_relmse']:.5f} L0={own_res['l0_mean']:.1f} dead={own_res['dead_frac']*100:.2f}%",
            flush=True,
        )
        return rec

    # Step 0 baseline check
    val_a_history.append(_eval_val(val_a_cache, "val_a_fp", 0, "init"))

    # ------------------------------------------------------------------
    # Phase 1: Burn-in (ungated) -> Gated Initial Training with L0 ramp
    # ------------------------------------------------------------------
    model.ungated_mask.fill_(True)
    g_step, h1 = run_train_steps(
        model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
        n_steps=args.burnin_steps, global_step=g_step, total_warmup_steps=warmup_steps,
        lambda_sp=0.0, lam_sp_start=0.0, log_prefix="p1_burnin", log_every=50, t0=t0,
    )
    train_history.extend(h1)
    val_a_history.append(_eval_val(val_a_cache, "val_a_fp", g_step, "p1_burnin"))

    model.ungated_mask.fill_(False)
    g_step, h2 = run_train_steps(
        model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
        n_steps=args.gated_init_steps, global_step=g_step, total_warmup_steps=warmup_steps,
        lambda_sp=args.lambda_sp, lam_sp_start=0.0, log_prefix="p1_gated", log_every=50, t0=t0,
    )
    train_history.extend(h2)
    cur_val = _eval_val(val_a_cache, "val_a_fp", g_step, "p1_gated")
    val_a_history.append(cur_val)

    # ------------------------------------------------------------------
    # Phase 2: Adaptive Residual-Driven Growth Loop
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

        # Check convergence before growing (only in full mode)
        if not args.smoke and len(val_a_history) >= 2:
            prev_fvu = val_a_history[-2]["in_domain_own"]["fvu_v73_relmse"]
            for _settle in range(2):
                if (prev_fvu - cur_fvu) > 0.005:
                    print(f"  [Pre-Grow Settle] delta={prev_fvu - cur_fvu:.5f} > 0.005; training 150 more steps...", flush=True)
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
                else:
                    break

        if cur_fvu <= args.target_fvu:
            break

        add_k = min(int(args.delta_k), int(args.k_safety_cap) - model.K_cur)
        if add_k <= 0:
            hit_safety_cap = True
            break

        # Gather 24-img residual batch from train_rec (12 own, 6 base, 3 other0, 3 other1)
        with torch.no_grad():
            h_res, df_res = sample_train_contexts_fp32(
                sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
                n_own=12, n_base=6, n_other_each=3,
            )
            model.eval()
            R_res = df_res - model.forward(h_res, include_bias=True)
            pre_grow_fvu = cur_fvu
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

        # Step A: Fit ONLY new units (ungated) against residual while 0..old_k strictly frozen
        g_step, hg1 = run_train_steps(
            model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
            n_steps=args.grow_fit_steps, global_step=g_step, total_warmup_steps=warmup_steps,
            lambda_sp=args.lambda_sp, lam_sp_start=args.lambda_sp, freeze_first_k=old_k,
            log_prefix=f"p2_g{g_round+1}_fitnew", log_every=60, t0=t0,
        )
        train_history.extend(hg1)

        # Step B: Unfreeze all, keep new units ungated briefly
        g_step, hg2 = run_train_steps(
            model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
            n_steps=args.grow_unfreeze_ug_steps, global_step=g_step, total_warmup_steps=warmup_steps,
            lambda_sp=args.lambda_sp, lam_sp_start=args.lambda_sp, freeze_first_k=0,
            log_prefix=f"p2_g{g_round+1}_ugjoint", log_every=60, t0=t0,
        )
        train_history.extend(hg2)

        # Step C: Enable gating on new units + joint L0 sparsity
        model.ungated_mask.fill_(False)
        g_step, hg3 = run_train_steps(
            model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
            n_steps=args.grow_joint_steps, global_step=g_step, total_warmup_steps=warmup_steps,
            lambda_sp=args.lambda_sp, lam_sp_start=args.lambda_sp, freeze_first_k=0,
            log_prefix=f"p2_g{g_round+1}_joint", log_every=125, t0=t0,
        )
        train_history.extend(hg3)
        cur_val = _eval_val(val_a_cache, "val_a_fp", g_step, f"p2_g{g_round+1}_end")
        val_a_history.append(cur_val)
        post_grow_fvu = cur_val["in_domain_own"]["fvu_v73_relmse"]
        gain = pre_grow_fvu - post_grow_fvu
        growth_events.append({
            "round": g_round + 1,
            "old_k": old_k,
            "new_k": new_k,
            "n_nat_added": ginfo["n_nat_added"],
            "n_res_added": ginfo["n_res_added"],
            "pre_grow_val_a_own_fvu": round(pre_grow_fvu, 6),
            "post_grow_val_a_own_fvu": round(post_grow_fvu, 6),
            "fvu_reduction": round(gain, 6),
        })
        if gain < 0.0015:
            consec_small_gain += 1
        else:
            consec_small_gain = 0
        if consec_small_gain >= 2:
            print(f"[Growth Stop] 2 consecutive growth rounds had gain < 0.0015 (gain={gain:.5f}); saturated.", flush=True)
            break

    # ------------------------------------------------------------------
    # Phase 3: Small-Batch Exact-Ablation Pruning with Rollback Guard
    # ------------------------------------------------------------------
    model.ungated_mask.fill_(False)
    for p_round in range(args.max_prune_rounds):
        model.eval()
        ab_own = model.compute_exact_ablation_scores(val_a_cache["in_domain_own"]["h"], val_a_cache["in_domain_own"]["dF"])
        ab_mul = model.compute_exact_ablation_scores(val_a_cache["multi_context"]["h"], val_a_cache["multi_context"]["dF"])
        pre_own_fvu = ab_own["fvu_v73_relmse"]
        K_now = model.K_cur
        cand_mask = (
            (ab_own["I_global"] < args.prune_i_global)
            & (ab_own["I_max_img"] < args.prune_i_max_img)
            & (ab_mul["I_global"] < args.prune_i_global)
        )
        n_cand = int(cand_mask.sum().item())
        if n_cand == 0 or K_now <= 64:
            print(f"[Prune Round {p_round+1}] 0 safe candidates; stopping prune.", flush=True)
            break

        max_drop = max(1, int(math.floor(K_now * float(args.prune_max_frac))))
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
        imm_delta = imm_own["fvu_v73_relmse"] - pre_own_fvu
        if imm_delta > 0.003:
            print(f"  [Prune Rollback-Immediate] drop={len(drop_idx)} imm_delta={imm_delta:+.5f} > 0.003 -> ROLLBACK", flush=True)
            model.restore_state(snap_m)
            opt, lr_spec = build_stage1_optimizer(model)
            opt.load_state_dict(snap_opt)
            prune_events.append({"round": p_round + 1, "status": "rollback_immediate", "n_drop_attempted": len(drop_idx), "imm_delta": round(imm_delta, 6)})
            break

        g_step, hp = run_train_steps(
            model, opt, base_lrs, sampler, wrapper, probe, experts, target_task_idx, target_glob_l, device,
            n_steps=args.prune_recover_steps, global_step=g_step, total_warmup_steps=warmup_steps,
            lambda_sp=args.lambda_sp, lam_sp_start=args.lambda_sp, log_prefix=f"p3_prune{p_round+1}", log_every=60, t0=t0,
        )
        train_history.extend(hp)
        post_val = _eval_val(val_a_cache, "val_a_fp", g_step, f"p3_prune{p_round+1}")
        post_delta = post_val["in_domain_own"]["fvu_v73_relmse"] - pre_own_fvu
        if post_delta > 0.002:
            print(f"  [Prune Rollback-PostRecover] drop={len(drop_idx)} post_delta={post_delta:+.5f} > 0.002 -> ROLLBACK", flush=True)
            model.restore_state(snap_m)
            opt, lr_spec = build_stage1_optimizer(model)
            opt.load_state_dict(snap_opt)
            prune_events.append({"round": p_round + 1, "status": "rollback_post", "n_drop_attempted": len(drop_idx), "post_delta": round(post_delta, 6)})
            break

        val_a_history.append(post_val)
        prune_events.append({
            "round": p_round + 1,
            "status": "accepted",
            "old_k": old_k,
            "new_k": new_k,
            "n_dropped": int(len(drop_idx)),
            "imm_delta": round(imm_delta, 6),
            "post_delta": round(post_delta, 6),
        })

    # ------------------------------------------------------------------
    # Phase 4: Freeze, Canonical Export & Verify, Independent val_b_fp & FP32 CLIP Dev Eval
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
            float((det_vb_m["r"].abs() - model.tau.view(1, 1, -1)).abs()[flips].max().item())
            if vb_n_flips > 0
            else 0.0
        )
        away_tok = ((det_vb_m["r"].abs() - model.tau.view(1, 1, -1)).abs() > 1e-4).all(dim=-1)
        vb_away_max_abs = float((df_vb_m - df_vb_c)[away_tok].abs().max().item()) if bool(away_tok.any().item()) else vb_can_max_abs

    ab_vb_own = model.compute_exact_ablation_scores(val_b_cache["in_domain_own"]["h"], val_b_cache["in_domain_own"]["dF"])
    ab_vb_mul = model.compute_exact_ablation_scores(val_b_cache["multi_context"]["h"], val_b_cache["multi_context"]["dF"])

    clip_eval = evaluate_real_clip_single_layer_fp32(
        wrapper, heads, val_preprocess, experts, target_task_idx, target_glob_l, model, device,
        bs=32, max_imgs=(64 if args.smoke else None),
    )
    print(
        f"[Stage I Final Audit] K_final={model.K_cur} | val_b own_fvu={ab_vb_own['fvu_v73_relmse']:.5f} "
        f"(ctr={ab_vb_own['fvu_centered']:.5f}) multi_fvu={ab_vb_mul['fvu_v73_relmse']:.5f} | "
        f"L0={ab_vb_own['l0_mean']:.2f} ({ab_vb_own['l0_mean']/max(1, model.K_cur):.4f}) | "
        f"RealCLIP {clip_eval['task']}={clip_eval['transcoder_acc_pp']:.3f}% (Native={clip_eval['native_acc_pp']:.3f}%, "
        f"delta={clip_eval['delta_pp']:+.4f}pp) | can_err={vb_can_max_abs:.2e}/{clip_eval['canonical_dF_max_abs_err']:.2e}",
        flush=True,
    )

    ckpt_path = os.path.join(args.out_dir, f"stage1_primitives_{args.task}_B{args.block}.pt")
    payload = {
        "task": args.task,
        "block": f"B{args.block}",
        "target_task_idx": target_task_idx,
        "target_glob_l": target_glob_l,
        "k_final": int(model.K_cur),
        "state_dict": model.state_dict(),
        "canonical_theta": canonical_theta,
        "c_bias": model.c_bias.detach().cpu(),
        "ln2_w": model.ln2_w.detach().cpu(),
        "ln2_b": model.ln2_b.detach().cpu(),
        "ls2": model.ls2.detach().cpu(),
        "h_bar_mean": model.h_bar_mean.detach().cpu(),
        "h_bar_rms": model.h_bar_rms.detach().cpu(),
        "I_global_val_b_own": ab_vb_own["I_global"],
        "I_max_img_val_b_own": ab_vb_own["I_max_img"],
        "act_rate_val_b_own": ab_vb_own["act_rate"],
        "I_global_val_b_multi": ab_vb_mul["I_global"],
        "args": vars(args),
    }
    torch.save(payload, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    lam_np = model.lam_diff.detach().cpu().numpy()
    tau_np = model.tau.detach().cpu().numpy()
    ig_sorted = np.sort(ab_vb_own["I_global"].numpy())[::-1]
    im_sorted = ab_vb_own["I_max_img"].numpy()[np.argsort(ab_vb_own["I_global"].numpy())[::-1]]

    report = {
        "milestone": "MHRON_8.0_Stage1_M1",
        "task": args.task,
        "block": f"B{args.block}",
        "git_commit": get_git_commit(_HERE),
        "ckpt": ckpt_path,
        "ckpt_sha256": ckpt_sha,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3) if torch.cuda.is_available() else 0.0,
        "args": vars(args),
        "init_info": init_info,
        "hit_safety_cap": bool(hit_safety_cap),
        "k_final": int(model.K_cur),
        "growth_events": growth_events,
        "prune_events": prune_events,
        "val_a_trajectory": val_a_history,
        "val_b_final": {
            "in_domain_own": {k: round(float(ab_vb_own[k]), 6) for k in ("fvu_v73_relmse", "fvu_centered", "l0_mean", "dead_frac")},
            "multi_context": {k: round(float(ab_vb_mul[k]), 6) for k in ("fvu_v73_relmse", "fvu_centered", "l0_mean", "dead_frac")},
            "l0_over_k_final_own": round(float(ab_vb_own["l0_mean"]) / max(1, int(model.K_cur)), 6),
        },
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
            "tau_mean": round(float(tau_np.mean()), 4),
            "tau_med": round(float(np.median(tau_np)), 4),
            "tau_p90": round(float(np.percentile(tau_np, 90)), 4),
            "tau_max": round(float(tau_np.max()), 4),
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
