"""Pre-registered 3-way Stanford Cars MLP-only teacher ablation (`stage0_diagnosis/cars_mlp_teacher_ablation.py`).

Strict guarantees:
  1. Keeps all 151 non-MLP tensors (Embeddings, LayerNorms, Self-Attention), visual_projection,
     cars_zeroshot_head.pt, and logit_scale 100% frozen and bit-identical to `base_vision`.
  2. Never overwrites existing `checkpoints/mlp_only_cars_vision` or `reports/mlp_only_training_report.json`.
  3. Identical Stage-0 train/val split (`seed = 42 + sum(ord(c) for c in "cars") = 464`, 7,330 / 814).
  4. Pre-registered checkpoint selection rule: minimum `val_cross_entropy` (tie-break: max `val_accuracy`).
  5. `test_ds` (8,041 images) is loaded and evaluated STRICTLY ONCE after all 3 training runs and selections finish.

Experiments:
  - E1_old_recipe_step400       : exact old Stage-0 recipe stopped at step 400 (global min val_ce of old curve).
  - E2_base_init_improved       : base_vision + RandomResizedCrop/HFlip + wd=0.1(weights)/0.0(bias) + clip=1.0, 2400 steps.
  - E3_public_mlp_graft_improved: base_nonMLP + public_cars_vision MLP graft + exact same improved recipe as E2.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from torchvision.datasets import StanfordCars
from torchvision.transforms import InterpolationMode

from ..common.model_io import (
    LOCAL_DATASETS_ROOT,
    UnifiedCLIPClassifier,
    check_non_mlp_identical_to_base,
    configure_mlp_only_trainable_,
    load_frozen_base_bundle,
    load_trained_vision_checkpoint,
)
from ..common.native_ops import atomic_write_json, configure_precision
from ..config import native_mlp_default_config

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _cosine_lr_with_warmup(step: int, max_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def build_improved_train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=(224, 224),
            scale=(0.8, 1.0),
            ratio=(0.75, 4.0 / 3.0),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def build_mlp_param_groups(clf: UnifiedCLIPClassifier, weight_decay_2d: float = 0.1) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    w_params: List[torch.nn.Parameter] = []
    b_params: List[torch.nn.Parameter] = []
    for name, p in clf.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and name.endswith(".weight"):
            w_params.append(p)
        else:
            b_params.append(p)
    groups = [
        {"params": w_params, "weight_decay": float(weight_decay_2d)},
        {"params": b_params, "weight_decay": 0.0},
    ]
    return groups, {"weight_tensors_wd": len(w_params), "bias_tensors_no_wd": len(b_params)}


def select_min_val_ce(curve: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pre-registered selection: minimum val_cross_entropy, tie-broken by highest val_accuracy."""
    return min(curve, key=lambda r: (float(r["val_cross_entropy"]), -float(r["val_accuracy"])))


class InMemoryPILDataset(Dataset):
    def __init__(self, images_and_labels: List[Tuple[Any, int]], transform) -> None:
        self.items = images_and_labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, lbl = self.items[int(idx)]
        return self.transform(img), int(lbl)


@torch.no_grad()
def eval_tensor_dataset(
    clf: UnifiedCLIPClassifier,
    pixels: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, Any]:
    clf.eval()
    n = int(pixels.shape[0])
    total_correct = 0
    ce_sum = 0.0
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        x = pixels[i0:i1].to(device=device, dtype=torch.float32, non_blocking=True)
        y = labels[i0:i1].to(device=device, dtype=torch.long, non_blocking=True)
        logits = clf(x)
        ce_sum += float(F.cross_entropy(logits, y, reduction="sum").item())
        total_correct += int((logits.argmax(dim=-1) == y).sum().item())
    return {
        "num_samples": n,
        "num_correct": total_correct,
        "accuracy": round(total_correct / max(n, 1), 5),
        "cross_entropy": round(ce_sum / max(n, 1), 6),
    }


def _make_public_mlp_graft(base_vision, public_vision):
    graft = deepcopy(base_vision)
    pub_sd = public_vision.state_dict()
    with torch.no_grad():
        for name, param in graft.named_parameters():
            if ".mlp.fc1." in name or ".mlp.fc2." in name:
                param.copy_(pub_sd[name].to(device=param.device, dtype=param.dtype))
    return graft


def _extract_trainable_state_cpu(vision_model) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in vision_model.named_parameters() if p.requires_grad}


def _restore_state_(vision_model, state_cpu: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in vision_model.named_parameters():
            if n in state_cpu:
                p.copy_(state_cpu[n].to(device=p.device, dtype=p.dtype))


def _preload_split_tensors(tv_ds, indices: List[int], image_processor, label_tag: str) -> Tuple[torch.Tensor, torch.Tensor]:
    t0 = time.time()
    pxs = []
    lbs = []
    for idx in indices:
        pil_img, lbl = tv_ds[int(idx)]
        pil_img = pil_img.convert("RGB")
        px = image_processor(images=pil_img, return_tensors="pt")["pixel_values"].squeeze(0)
        pxs.append(px)
        lbs.append(int(lbl))
    px_t = torch.stack(pxs, dim=0).contiguous()
    lb_t = torch.tensor(lbs, dtype=torch.long)
    print(f"[preload] {label_tag}: {tuple(px_t.shape)} in {time.time() - t0:.1f}s", flush=True)
    return px_t, lb_t


def _preload_pil_items(tv_ds, indices: List[int], label_tag: str) -> List[Tuple[Any, int]]:
    t0 = time.time()
    items = []
    for idx in indices:
        pil_img, lbl = tv_ds[int(idx)]
        rgb = pil_img.convert("RGB")
        rgb.load()
        items.append((rgb, int(lbl)))
    print(f"[preload] {label_tag}: {len(items)} PIL RGB images in {time.time() - t0:.1f}s", flush=True)
    return items


def _run_e1_old_step400(
    base_vision,
    bundle,
    trn_px: torch.Tensor,
    trn_lb: torch.Tensor,
    val_px: torch.Tensor,
    val_lb: torch.Tensor,
    device: torch.device,
    out_dir: Path,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Any]:
    """Exact Stage-0 recipe (no augmentation, wd=0.01 all MLP, lr=1e-5, 4000 cosine schedule) stopped at step 400."""
    print("\n=== E1: old_recipe_step400 (exact Stage-0 reproduction, stopped at step 400) ===", flush=True)
    t0 = time.time()
    configure_precision(disable_tf32=True, seed=seed)
    vision = deepcopy(base_vision).to(device).float()
    clf = UnifiedCLIPClassifier(
        vision, bundle.visual_projection_weight, bundle.heads["cars"], logit_scale=bundle.logit_scale
    ).to(device)
    freeze_scope = configure_mlp_only_trainable_(clf)
    assert freeze_scope["trainable_tensor_count"] == 48 and not freeze_scope["non_mlp_leaked_tensors"]

    trainable = [p for p in clf.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=0.01)

    ds = TensorDataset(trn_px, trn_lb)
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0, drop_last=True)
    it = iter(loader)

    curve: List[Dict[str, Any]] = []
    v0 = eval_tensor_dataset(clf, val_px, val_lb, device)
    curve.append({"step": 0, "lr": 0.0, "train_loss": None, "val_accuracy": v0["accuracy"], "val_cross_entropy": v0["cross_entropy"], "elapsed_sec": round(time.time() - t0, 2)})
    print(f"  [E1] step    0 | val_acc={v0['accuracy']:.5f} val_ce={v0['cross_entropy']:.4f}", flush=True)

    loss_win: List[float] = []
    for step in range(400):
        lr_cur = 1e-5 * _cosine_lr_with_warmup(step, max_steps=4000, warmup_steps=200)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        clf.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _m in range(4):
            try:
                px, lb = next(it)
            except StopIteration:
                it = iter(loader)
                px, lb = next(it)
            px = px.to(device=device, dtype=torch.float32)
            lb = lb.to(device=device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = clf(px)
                loss = F.cross_entropy(logits, lb) / 4.0
            loss.backward()
            step_loss += float(loss.detach().item())
        opt.step()
        loss_win.append(step_loss)

        if (step + 1) in (200, 400):
            vr = eval_tensor_dataset(clf, val_px, val_lb, device)
            avg_l = float(np.mean(loss_win))
            loss_win.clear()
            curve.append({
                "step": step + 1,
                "lr": lr_cur,
                "train_loss": round(avg_l, 6),
                "val_accuracy": vr["accuracy"],
                "val_cross_entropy": vr["cross_entropy"],
                "elapsed_sec": round(time.time() - t0, 2),
            })
            print(f"  [E1] step {step+1:4d} | lr={lr_cur:.3e} tr_loss={avg_l:.4f} val_acc={vr['accuracy']:.5f} val_ce={vr['cross_entropy']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    non_mlp_chk = check_non_mlp_identical_to_base(clf.vision_model, base_vision)
    assert non_mlp_chk["all_non_mlp_bit_identical"], f"E1 non-MLP drifted: {non_mlp_chk}"
    step400_rec = curve[-1]
    repro_diff = abs(float(step400_rec["val_cross_entropy"]) - 0.569144)
    print(f"  [E1] step 400 reproduction check: val_ce={step400_rec['val_cross_entropy']:.5f} (ref=0.56914, |diff|={repro_diff:.5f})", flush=True)
    if repro_diff > 0.02:
        raise RuntimeError(f"E1 failed to reproduce old step 400 val_ce within 0.02: got {step400_rec['val_cross_entropy']} vs 0.569144")

    ckpt_dir = out_dir / "e1_old_step400_vision"
    clf.vision_model.eval().save_pretrained(ckpt_dir)
    info = {
        "name": "E1_old_recipe_step400",
        "init": "base_vision",
        "augmentation": "none (deterministic Resize224+CenterCrop)",
        "optimizer": "AdamW(lr=1e-5, wd=0.01 all 48 MLP, grad_clip=none)",
        "schedule": "4000-step cosine (warmup=200), stopped at step 400",
        "effective_batch_size": 128,
        "selection_rule": "locked_step_400 (global min val_ce of original 4000-step curve)",
        "selected_step": 400,
        "selected_val": step400_rec,
        "repro_abs_diff_vs_0_569144": round(repro_diff, 6),
        "non_mlp_bit_identical_check": non_mlp_chk,
        "freeze_scope": freeze_scope,
        "saved_checkpoint": str(ckpt_dir),
        "training_curve": curve,
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return info, clf.vision_model.cpu().eval()


def _run_improved_experiment(
    name: str,
    init_vision,
    init_tag: str,
    base_vision,
    bundle,
    trn_pil: List[Tuple[Any, int]],
    val_px: torch.Tensor,
    val_lb: torch.Tensor,
    device: torch.device,
    ckpt_dir: Path,
    *,
    max_steps: int = 2400,
    warmup_steps: int = 200,
    eval_every: int = 100,
    lr: float = 1e-5,
    weight_decay_2d: float = 0.1,
    grad_clip: float = 1.0,
    micro_batch_size: int = 64,
    grad_accum: int = 2,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Any]:
    print(f"\n=== {name} (init={init_tag}, steps={max_steps}, lr={lr}, wd2d={weight_decay_2d}, clip={grad_clip}) ===", flush=True)
    t0 = time.time()
    configure_precision(disable_tf32=True, seed=seed)
    vision = deepcopy(init_vision).to(device).float()
    init_chk = check_non_mlp_identical_to_base(vision, base_vision)
    assert init_chk["all_non_mlp_bit_identical"], f"{name} init non-MLP not identical to base: {init_chk}"

    clf = UnifiedCLIPClassifier(
        vision, bundle.visual_projection_weight, bundle.heads["cars"], logit_scale=bundle.logit_scale
    ).to(device)
    freeze_scope = configure_mlp_only_trainable_(clf)
    assert freeze_scope["trainable_tensor_count"] == 48 and not freeze_scope["non_mlp_leaked_tensors"]

    param_groups, pg_counts = build_mlp_param_groups(clf, weight_decay_2d=weight_decay_2d)
    assert pg_counts == {"weight_tensors_wd": 24, "bias_tensors_no_wd": 24}, pg_counts
    opt = torch.optim.AdamW(param_groups, lr=lr)

    tr_ds = InMemoryPILDataset(trn_pil, build_improved_train_transform())
    loader = DataLoader(tr_ds, batch_size=micro_batch_size, shuffle=True, num_workers=num_workers, drop_last=True, pin_memory=(device.type == "cuda"))
    it = iter(loader)

    v0 = eval_tensor_dataset(clf, val_px, val_lb, device)
    curve: List[Dict[str, Any]] = [{
        "step": 0, "lr": 0.0, "train_loss": None,
        "val_accuracy": v0["accuracy"], "val_cross_entropy": v0["cross_entropy"],
        "elapsed_sec": round(time.time() - t0, 2),
    }]
    best_rec = curve[0]
    best_state = _extract_trainable_state_cpu(clf.vision_model)
    print(f"  [{name}] step    0 | val_acc={v0['accuracy']:.5f} val_ce={v0['cross_entropy']:.4f} (best!)", flush=True)

    loss_win: List[float] = []
    for step in range(max_steps):
        lr_cur = lr * _cosine_lr_with_warmup(step, max_steps=max_steps, warmup_steps=warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        clf.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _m in range(grad_accum):
            try:
                px, lb = next(it)
            except StopIteration:
                it = iter(loader)
                px, lb = next(it)
            px = px.to(device=device, dtype=torch.float32, non_blocking=True)
            lb = lb.to(device=device, dtype=torch.long, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = clf(px)
                loss = F.cross_entropy(logits, lb) / float(grad_accum)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss in {name} at step {step+1}")
            loss.backward()
            step_loss += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_([p for p in clf.parameters() if p.requires_grad], grad_clip)
        opt.step()
        loss_win.append(step_loss)

        if (step + 1) % eval_every == 0 or (step + 1) == max_steps:
            vr = eval_tensor_dataset(clf, val_px, val_lb, device)
            avg_l = float(np.mean(loss_win))
            loss_win.clear()
            rec = {
                "step": step + 1,
                "lr": lr_cur,
                "train_loss": round(avg_l, 6),
                "val_accuracy": vr["accuracy"],
                "val_cross_entropy": vr["cross_entropy"],
                "elapsed_sec": round(time.time() - t0, 2),
            }
            curve.append(rec)
            is_better = (float(rec["val_cross_entropy"]), -float(rec["val_accuracy"])) < (
                float(best_rec["val_cross_entropy"]), -float(best_rec["val_accuracy"])
            )
            if is_better:
                best_rec = rec
                best_state = _extract_trainable_state_cpu(clf.vision_model)
            mark = " *BEST_CE*" if is_better else ""
            print(
                f"  [{name}] step {step+1:4d}/{max_steps} | lr={lr_cur:.2e} tr_loss={avg_l:.4f} "
                f"val_acc={vr['accuracy']:.5f} val_ce={vr['cross_entropy']:.4f} "
                f"(best_ce={best_rec['val_cross_entropy']:.4f}@{best_rec['step']}) {time.time()-t0:.1f}s{mark}",
                flush=True,
            )

    _restore_state_(clf.vision_model, best_state)
    sel_check = select_min_val_ce(curve)
    assert sel_check["step"] == best_rec["step"]
    non_mlp_chk = check_non_mlp_identical_to_base(clf.vision_model, base_vision)
    assert non_mlp_chk["all_non_mlp_bit_identical"], f"{name} non-MLP drifted: {non_mlp_chk}"

    clf.vision_model.eval().save_pretrained(ckpt_dir)
    info = {
        "name": name,
        "init": init_tag,
        "augmentation": "RandomResizedCrop(224, scale=(0.8,1.0), ratio=(0.75,1.333), bicubic, aa=True) + RandomHorizontalFlip(0.5)",
        "optimizer": f"AdamW(lr={lr}, wd_2d={weight_decay_2d}, wd_bias=0.0, grad_clip={grad_clip})",
        "param_groups": pg_counts,
        "schedule": f"{max_steps}-step cosine (warmup={warmup_steps})",
        "effective_batch_size": micro_batch_size * grad_accum,
        "selection_rule": "min val_cross_entropy (tie-break: max val_accuracy)",
        "selected_step": int(best_rec["step"]),
        "selected_val": best_rec,
        "max_val_acc_observed": max(curve, key=lambda r: (float(r["val_accuracy"]), -float(r["val_cross_entropy"]))),
        "non_mlp_bit_identical_check": non_mlp_chk,
        "freeze_scope": freeze_scope,
        "saved_checkpoint": str(ckpt_dir),
        "training_curve": curve,
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return info, clf.vision_model.cpu().eval()


def _plot_curves(out_path: Path, exp_infos: List[Dict[str, Any]], old_report_curve: List[Dict[str, Any]] | None) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        colors = {"E1_old_recipe_step400": "#d62728", "E2_base_init_improved": "#1f77b4", "E3_public_mlp_graft_improved": "#2ca02c"}

        if old_report_curve:
            s_o = [r["step"] for r in old_report_curve]
            axes[0].plot(s_o, [r["train_loss"] for r in old_report_curve], ":", color="#999999", alpha=0.8, label="Old Stage-0 (4000s)")
            axes[1].plot(s_o, [r["val_cross_entropy"] for r in old_report_curve], ":", color="#999999", alpha=0.8, label="Old Stage-0 (4000s)")
            axes[2].plot(s_o, [r["val_accuracy"] * 100 for r in old_report_curve], ":", color="#999999", alpha=0.8, label="Old Stage-0 (4000s)")

        for info in exp_infos:
            nm = info["name"]
            c = colors.get(nm, "#333333")
            cv = info["training_curve"]
            s_tr = [r["step"] for r in cv if r["train_loss"] is not None]
            y_tr = [r["train_loss"] for r in cv if r["train_loss"] is not None]
            s_va = [r["step"] for r in cv]
            y_ce = [r["val_cross_entropy"] for r in cv]
            y_ac = [r["val_accuracy"] * 100 for r in cv]
            axes[0].plot(s_tr, y_tr, "o-", markersize=3, color=c, label=nm)
            axes[1].plot(s_va, y_ce, "o-", markersize=3, color=c, label=f"{nm} (sel@{info['selected_step']})")
            axes[2].plot(s_va, y_ac, "o-", markersize=3, color=c, label=f"{nm} (sel@{info['selected_step']})")
            sel = info["selected_val"]
            axes[1].scatter([sel["step"]], [sel["val_cross_entropy"]], s=70, color=c, edgecolor="black", zorder=5)
            axes[2].scatter([sel["step"]], [sel["val_accuracy"] * 100], s=70, color=c, edgecolor="black", zorder=5)

        axes[0].set_title("Cars Train CE Loss")
        axes[0].set_xlabel("Step"); axes[0].set_ylabel("CE Loss"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)
        axes[1].set_title("Cars Val CE Loss (814, pre-reg selector)")
        axes[1].set_xlabel("Step"); axes[1].set_ylabel("Val CE Loss"); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)
        axes[2].set_title("Cars Val Accuracy (814)")
        axes[2].set_xlabel("Step"); axes[2].set_ylabel("Val Acc (%)"); axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=8)
        fig.suptitle("Stanford Cars MLP-Only Teacher Controlled Ablation (Non-MLP 100% Frozen)", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        print(f"[plot] warning: {exc}", flush=True)


def run_selftest() -> None:
    from transformers import CLIPVisionConfig, CLIPVisionModel
    vc = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=16, hidden_act="quick_gelu")
    base = CLIPVisionModel(vc).eval()
    clf = UnifiedCLIPClassifier(deepcopy(base), torch.randn(16, 32), torch.randn(5, 16), logit_scale=100.0)
    fs = configure_mlp_only_trainable_(clf)
    assert fs["trainable_tensor_count"] == 8 and not fs["non_mlp_leaked_tensors"], fs
    pgs, cnt = build_mlp_param_groups(clf, weight_decay_2d=0.1)
    assert cnt == {"weight_tensors_wd": 4, "bias_tensors_no_wd": 4}
    assert pgs[0]["weight_decay"] == 0.1 and pgs[1]["weight_decay"] == 0.0
    chk = check_non_mlp_identical_to_base(clf.vision_model, base)
    assert chk["all_non_mlp_bit_identical"], chk
    from PIL import Image
    x = build_improved_train_transform()(Image.new("RGB", (300, 200), (128, 64, 32)))
    assert tuple(x.shape) == (3, 224, 224) and bool(torch.isfinite(x).all())
    picked = select_min_val_ce([
        {"step": 100, "val_cross_entropy": 0.60, "val_accuracy": 0.84},
        {"step": 200, "val_cross_entropy": 0.52, "val_accuracy": 0.82},
        {"step": 300, "val_cross_entropy": 0.52, "val_accuracy": 0.83},
    ])
    assert picked["step"] == 300, picked
    print(json.dumps({"status": "PASS", "param_groups": cnt, "transform_shape": list(x.shape), "selector_step": picked["step"]}, indent=2), flush=True)


def run_ablation(args) -> Dict[str, Any]:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = args.work_dir
    cfg = native_mlp_default_config(work_dir=work_dir)
    out_dir = cfg.work_path / "cars_mlp_ablation_seed42"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_frozen_base_bundle(cfg, ["cars"], device=device)
    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()

    # Exact Stage-0 train/val split (seed = 42 + sum(ord(c) for c in "cars") = 464, 7330 / 814)
    train_tv = StanfordCars(root=str(LOCAL_DATASETS_ROOT), split="train", download=False)
    n_total = len(train_tv)
    n_val = max(int(round(n_total * cfg.mlp_train.val_split_ratio)), 1)
    split_seed = 42 + sum(ord(c) for c in "cars")
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n_total).tolist()
    val_idx = perm[:n_val]
    trn_idx = perm[n_val:]
    assert n_total == 8144 and len(val_idx) == 814 and len(trn_idx) == 7330

    val_px, val_lb = _preload_split_tensors(train_tv, val_idx, bundle.image_processor, "val_814")
    trn_px, trn_lb = _preload_split_tensors(train_tv, trn_idx, bundle.image_processor, "train_7330_static_for_E1")
    trn_pil = _preload_pil_items(train_tv, trn_idx, "train_7330_PIL_for_E2_E3")

    public_vision = load_trained_vision_checkpoint(cfg.checkpoints_path / "public_cars_vision", cache_dir=cfg.registry.cache_dir, device="cpu").float().eval()
    graft_vision_0 = _make_public_mlp_graft(base_vision.cpu(), public_vision)
    assert check_non_mlp_identical_to_base(graft_vision_0, base_vision.cpu())["all_non_mlp_bit_identical"]

    # --- Run all 3 pre-registered experiments BEFORE touching test_ds ---
    e1_info, e1_vis = _run_e1_old_step400(
        base_vision.cpu(), bundle, trn_px, trn_lb, val_px, val_lb, device, out_dir, seed=42
    )
    del trn_px, trn_lb
    if device.type == "cuda":
        torch.cuda.empty_cache()

    e2_info, e2_vis = _run_improved_experiment(
        "E2_base_init_improved", base_vision.cpu(), "base_vision", base_vision.cpu(), bundle,
        trn_pil, val_px, val_lb, device, out_dir / "e2_base_improved_vision",
        max_steps=args.max_steps, warmup_steps=args.warmup_steps, eval_every=args.eval_every,
        lr=args.lr, weight_decay_2d=args.weight_decay, grad_clip=args.grad_clip,
        micro_batch_size=64, grad_accum=2, num_workers=4, seed=42,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    e3_info, e3_vis = _run_improved_experiment(
        "E3_public_mlp_graft_improved", graft_vision_0, "base_nonMLP + public_cars_vision_MLP", base_vision.cpu(), bundle,
        trn_pil, val_px, val_lb, device, out_dir / "e3_public_graft_improved_vision",
        max_steps=args.max_steps, warmup_steps=args.warmup_steps, eval_every=args.eval_every,
        lr=args.lr, weight_decay_2d=args.weight_decay, grad_clip=args.grad_clip,
        micro_batch_size=64, grad_accum=2, num_workers=4, seed=42,
    )
    del trn_pil
    if device.type == "cuda":
        torch.cuda.empty_cache()

    old_report_curve = None
    old_rpt_p = cfg.reports_path / "mlp_only_training_report.json"
    if old_rpt_p.exists():
        old_report_curve = json.loads(old_rpt_p.read_text()).get("tasks", {}).get("cars", {}).get("training_curve")
    plot_path = cfg.reports_path / "cars_mlp_teacher_ablation_curves.png"
    _plot_curves(plot_path, [e1_info, e2_info, e3_info], old_report_curve)

    # --- FINAL UNTOUCHED OFFICIAL test_ds (8,041 images) — EVALUATED ONCE PER MODEL ---
    print("\n[test] Loading untouched official Cars test_ds (8,041 images) ONCE...", flush=True)
    test_tv = StanfordCars(root=str(LOCAL_DATASETS_ROOT), split="test", download=False)
    test_px, test_lb = _preload_split_tensors(test_tv, list(range(len(test_tv))), bundle.image_processor, "test_8041")
    old_step1400_vis = load_trained_vision_checkpoint(cfg.checkpoints_path / "mlp_only_cars_vision", cache_dir=cfg.registry.cache_dir, device="cpu").float().eval()

    models_to_eval = [
        ("base_zero_shot", base_vision.cpu(), 0),
        ("old_stage0_step1400_max_val_acc", old_step1400_vis, 1400),
        ("E1_old_recipe_step400_min_val_ce", e1_vis, e1_info["selected_step"]),
        ("public_mlp_graft_0step", graft_vision_0, 0),
        ("E2_base_init_improved", e2_vis, e2_info["selected_step"]),
        ("E3_public_mlp_graft_improved", e3_vis, e3_info["selected_step"]),
        ("public_full_ft_tanganke", public_vision, None),
    ]
    eval_table: Dict[str, Any] = {}
    for label, vis_cpu, sel_step in models_to_eval:
        nm_chk = check_non_mlp_identical_to_base(vis_cpu, base_vision.cpu())
        clf = UnifiedCLIPClassifier(
            vis_cpu.to(device), bundle.visual_projection_weight, bundle.heads["cars"], logit_scale=bundle.logit_scale
        ).to(device).eval()
        r_val = eval_tensor_dataset(clf, val_px, val_lb, device, batch_size=128)
        r_test = eval_tensor_dataset(clf, test_px, test_lb, device, batch_size=128)
        eval_table[label] = {
            "selected_step": sel_step,
            "all_non_mlp_bit_identical": nm_chk["all_non_mlp_bit_identical"],
            "val_814": r_val,
            "test_8041": r_test,
        }
        print(
            f"  {label:36s} | step={str(sel_step):>4s} | nonMLP_id={str(nm_chk['all_non_mlp_bit_identical']):5s} | "
            f"val_acc={r_val['accuracy']:.5f} val_ce={r_val['cross_entropy']:.4f} | "
            f"TEST_ACC={r_test['accuracy']:.5f} ({r_test['num_correct']}/{r_test['num_samples']}) TEST_CE={r_test['cross_entropy']:.4f}",
            flush=True,
        )
        del clf
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "experiment": "cars_mlp_teacher_ablation_seed42",
        "split_seed": split_seed,
        "train_val_test_counts": {"train": len(trn_idx), "val": len(val_idx), "test": len(test_lb)},
        "pre_registered_selection_rule": "min val_cross_entropy (tie-break: max val_accuracy)",
        "total_wall_time_sec": round(time.time() - t_all, 2),
        "experiments": {
            "E1_old_recipe_step400": e1_info,
            "E2_base_init_improved": e2_info,
            "E3_public_mlp_graft_improved": e3_info,
        },
        "final_comparison": eval_table,
        "curves_figure": str(plot_path),
    }
    report_path = cfg.reports_path / "cars_mlp_teacher_ablation_report.json"
    atomic_write_json(report_path, report)
    print(f"\n[DONE:cars_mlp_ablation] total_wall={time.time()-t_all:.1f}s -> {report_path}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--work-dir", default="/root/autodl-tmp/native_mlp/outputs/native_mlp")
    r.add_argument("--max-steps", type=int, default=2400)
    r.add_argument("--warmup-steps", type=int, default=200)
    r.add_argument("--eval-every", type=int, default=100)
    r.add_argument("--lr", type=float, default=1e-5)
    r.add_argument("--weight-decay", type=float, default=0.1)
    r.add_argument("--grad-clip", type=float, default=1.0)
    args = p.parse_args()
    if args.cmd == "selftest":
        run_selftest()
    else:
        run_ablation(args)


if __name__ == "__main__":
    main()
