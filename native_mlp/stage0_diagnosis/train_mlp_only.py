"""Train All-12-Layer MLP-Only Experts on Frozen Unified Base (`stage0_diagnosis/train_mlp_only.py`).

Trains `{fc1.weight, fc1.bias, fc2.weight, fc2.bias}` across B1..B12 while keeping Embeddings,
LayerNorms, Self-Attention, `visual_projection`, and zero-shot classification heads strictly frozen.
Selects the best checkpoint on a held-out validation split carved strictly from `train_ds` (never
touching `test_ds`), verifies bit-for-bit non-MLP identity against `base_vision`, and evaluates final
accuracy on `test_ds`.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time
from typing import Any, Dict
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..common.evaluation import evaluate_classifier_accuracy
from ..common.model_io import (
    UnifiedCLIPClassifier,
    check_non_mlp_identical_to_base,
    configure_mlp_only_trainable_,
    load_frozen_base_bundle,
    load_hf_task_splits,
)
from ..common.native_ops import atomic_write_json, configure_precision
from ..config import UnifiedExperimentConfig


def _cosine_lr_with_warmup(step: int, max_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def run_train_mlp_only(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Trains all-12-layer MLP-only experts for `cfg.mlp_train.tasks` (`cars`, `mnist`)."""
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.mlp_train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tasks = list(cfg.mlp_train.tasks)
    base_bundle = load_frozen_base_bundle(cfg, tasks=tasks, device=device)

    grad_accum = max(cfg.mlp_train.effective_batch_size // max(cfg.mlp_train.micro_batch_size, 1), 1)
    use_amp = (cfg.mlp_train.precision == "bf16") and (device.type == "cuda")
    report: Dict[str, Any] = {"device": str(device), "grad_accum_steps": grad_accum, "tasks": {}}

    for task in tasks:
        t0 = time.time()
        train_full, test_ds, _ = load_hf_task_splits(task, cfg, base_bundle.image_processor)

        n_total = len(train_full)
        n_val = max(int(round(n_total * cfg.mlp_train.val_split_ratio)), 1)
        rng = np.random.default_rng(cfg.mlp_train.seed + sum(ord(c) for c in task))
        perm = rng.permutation(n_total).tolist()
        val_ds = Subset(train_full, perm[:n_val])
        trn_ds = Subset(train_full, perm[n_val:])

        vision_student = deepcopy(base_bundle.base_vision).to(device)
        clf = UnifiedCLIPClassifier(
            vision_student,
            base_bundle.visual_projection_weight,
            base_bundle.heads[task],
            logit_scale=base_bundle.logit_scale,
        ).to(device)
        freeze_scope = configure_mlp_only_trainable_(clf)

        trainable_params = [p for p in clf.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params, lr=cfg.mlp_train.lr, weight_decay=cfg.mlp_train.weight_decay
        )
        loader = DataLoader(
            trn_ds,
            batch_size=cfg.mlp_train.micro_batch_size,
            shuffle=True,
            num_workers=cfg.mlp_train.num_workers,
            drop_last=True,
        )
        data_iter = iter(loader)

        best_val_acc = -1.0
        best_step = 0
        best_mlp_state = {n: p.detach().cpu().clone() for n, p in clf.vision_model.named_parameters() if p.requires_grad}
        training_curve = []
        loss_window = []
        print(f"[train-mlp] Starting '{task}': train={len(trn_ds)} val={len(val_ds)} test={len(test_ds)} steps={cfg.mlp_train.max_steps} lr={cfg.mlp_train.lr} grad_accum={grad_accum} amp={use_amp}", flush=True)

        for step in range(cfg.mlp_train.max_steps):
            lr_mult = _cosine_lr_with_warmup(step, cfg.mlp_train.max_steps, cfg.mlp_train.warmup_steps)
            cur_lr = cfg.mlp_train.lr * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            clf.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            for _micro in range(grad_accum):
                try:
                    pixels, labels = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    pixels, labels = next(data_iter)

                pixels = pixels.to(device=device, dtype=torch.float32)
                labels = labels.to(device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = clf(pixels)
                    loss = F.cross_entropy(logits, labels) / float(grad_accum)
                loss.backward()
                step_loss_val += float(loss.detach().item())

            optimizer.step()
            loss_window.append(step_loss_val)

            if ((step + 1) % 100 == 0) and ((step + 1) % cfg.mlp_train.eval_every_steps != 0):
                avg_l = float(np.mean(loss_window[-100:]))
                print(f"[train-mlp][{task}] step {step + 1}/{cfg.mlp_train.max_steps} lr={cur_lr:.3e} train_loss={avg_l:.4f} elapsed={time.time() - t0:.1f}s", flush=True)

            if ((step + 1) % cfg.mlp_train.eval_every_steps == 0) or (step + 1 == cfg.mlp_train.max_steps):
                val_res = evaluate_classifier_accuracy(
                    clf, val_ds, batch_size=cfg.stage0.eval_batch_size,
                    num_workers=cfg.mlp_train.num_workers, device=device,
                )
                if val_res["accuracy"] >= best_val_acc:
                    best_val_acc = val_res["accuracy"]
                    best_step = step + 1
                    best_mlp_state = {
                        n: p.detach().cpu().clone()
                        for n, p in clf.vision_model.named_parameters()
                        if p.requires_grad
                    }
                avg_win_loss = float(np.mean(loss_window)) if loss_window else 0.0
                loss_window.clear()
                training_curve.append({
                    "step": step + 1,
                    "lr": cur_lr,
                    "train_loss": round(avg_win_loss, 6),
                    "val_accuracy": val_res["accuracy"],
                    "val_cross_entropy": val_res["cross_entropy"],
                    "best_val_accuracy": best_val_acc,
                    "elapsed_sec": round(time.time() - t0, 2),
                })
                print(f"[train-mlp][{task}] EVAL step {step + 1}/{cfg.mlp_train.max_steps} lr={cur_lr:.3e} train_loss={avg_win_loss:.4f} val_acc={val_res['accuracy']:.5f} val_ce={val_res['cross_entropy']:.4f} best_val={best_val_acc:.5f} (step {best_step}) elapsed={time.time() - t0:.1f}s", flush=True)

        # Restore best-validation MLP weights and verify bit-for-bit non-MLP identity against base
        with torch.no_grad():
            for n, p in clf.vision_model.named_parameters():
                if n in best_mlp_state:
                    p.copy_(best_mlp_state[n].to(device=p.device, dtype=p.dtype))

        non_mlp_check = check_non_mlp_identical_to_base(clf.vision_model, base_bundle.base_vision)
        test_res = evaluate_classifier_accuracy(
            clf, test_ds, batch_size=cfg.stage0.eval_batch_size,
            num_workers=cfg.mlp_train.num_workers, device=device,
        )

        out_dir = cfg.checkpoints_path / f"mlp_only_{task}_vision"
        clf.vision_model.eval().save_pretrained(out_dir)

        report["tasks"][task] = {
            "saved_checkpoint": str(out_dir),
            "best_val_step": best_step,
            "best_val_accuracy": best_val_acc,
            "final_heldout_test_eval": test_res,
            "reference_accuracies": cfg.registry.reference_accuracies.get(task, {}),
            "non_mlp_bit_identical_check": non_mlp_check,
            "freeze_scope": freeze_scope,
            "training_curve": training_curve,
            "wall_time_sec": round(time.time() - t0, 2),
        }
        print(f"[train-mlp][{task}] DONE best_val={best_val_acc:.5f} (step {best_step}) test_acc={test_res['accuracy']:.5f} non_mlp_identical={non_mlp_check['all_non_mlp_bit_identical']} wall={time.time() - t0:.1f}s", flush=True)
        del clf, vision_student
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_t = max(len(report["tasks"]), 1)
        fig, axes = plt.subplots(2, n_t, figsize=(6.2 * n_t, 7.2), squeeze=False)
        for col, (t_name, t_info) in enumerate(report["tasks"].items()):
            curve = t_info.get("training_curve", [])
            if not curve:
                continue
            steps = [r["step"] for r in curve]
            tr_l = [r["train_loss"] for r in curve]
            va_l = [r["val_cross_entropy"] for r in curve]
            va_a = [r["val_accuracy"] for r in curve]
            ax1 = axes[0, col]
            ax1.plot(steps, tr_l, "o-", label="Train CE Loss")
            ax1.plot(steps, va_l, "s--", label="Val CE Loss")
            ax1.set_title(f"MLP-Only {t_name}: Loss")
            ax1.set_xlabel("Step"); ax1.set_ylabel("Cross-Entropy"); ax1.legend(); ax1.grid(True, alpha=0.3)

            ax2 = axes[1, col]
            ax2.plot(steps, va_a, "o-", color="#2ca02c", label="Val Accuracy")
            te_acc = t_info["final_heldout_test_eval"]["accuracy"]
            ax2.axhline(te_acc, linestyle=":", color="#d62728", label=f"Best Test Acc = {te_acc:.4f}")
            ax2.set_title(f"MLP-Only {t_name}: Accuracy (best step {t_info['best_val_step']})")
            ax2.set_xlabel("Step"); ax2.set_ylabel("Accuracy"); ax2.legend(); ax2.grid(True, alpha=0.3)
        fig.tight_layout()
        cfg.reports_path.mkdir(parents=True, exist_ok=True)
        fig_p = cfg.reports_path / "mlp_only_training_curves.png"
        fig.savefig(fig_p, dpi=180)
        plt.close(fig)
        report["training_curves_figure"] = str(fig_p)
    except Exception as exc:
        print(f"[train-mlp] Plot warning: {exc}", flush=True)
    atomic_write_json(cfg.reports_path / "mlp_only_training_report.json", report)
    return report
