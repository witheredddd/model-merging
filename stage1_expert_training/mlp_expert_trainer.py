"""Stage 1: Frozen Base Preparation & Unified RRC 8-Expert MLP-Only Trainer (`stage1_expert_training/mlp_expert_trainer.py`).

Key capabilities:
  1. `prepare_base_and_zeroshot_heads`: Exports frozen `base_vision`, `frozen_projection.pt`, and all 8
     `{task}_zeroshot_head.pt` from OpenAI CLIP ViT-B/16 with projection & QuickGELU parity checks.
  2. `train_single_mlp_expert`: Single clean MLP-only training loop supporting:
     - All 3 presets (`unified_rrc`, `exact_repro`, `sun397_ablation` SUN-A..D);
     - Dual-selector tracking (`max_val_acc` and `min_val_ce` tracked simultaneously in RAM so early-stopping
       calibration drift vs true accuracy peak is always observable and optionally dual-saved in 1 run);
     - Strict 48-tensor MLP-only gradient isolation & post-training 151-tensor bit-identity audit;
     - Versioned checkpoint directories (`checkpoints/experts_<version_tag>/`) so baseline 92.05% teachers
       are never overwritten.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer, CLIPVisionConfig, CLIPVisionModel

from core.config import (
    NO_HFLIP_TASKS,
    SUN397_ABLATION_SPECS,
    TASKS_8,
    ExpertTrainSpec,
    ProjectConfig,
    build_expert_specs,
)
from core.datasets import (
    build_expert_train_and_val_data,
    build_train_transform,
    load_task_splits,
    make_train_val_indices,
    parse_sun397_class_name,
)
from core.architecture import (
    FrozenBaseBundle,
    TASK_PROMPT_TEMPLATES,
    UnifiedCLIPClassifier,
    atomic_torch_save,
    atomic_write_json,
    build_mlp_param_groups,
    build_openai_clip_image_processor,
    build_zeroshot_head,
    check_non_mlp_identical_to_base,
    check_quick_gelu_vision_model,
    configure_mlp_only_trainable_,
    configure_precision,
    eval_tensor_dataset,
    evaluate_classifier_accuracy,
    extract_rw_bank,
    get_vision_encoder_layers,
    load_frozen_base_bundle,
    load_local_openai_clip_as_hf,
    measure_assembled_vs_writeback_error,
)


def cosine_lr_with_warmup(step: int, max_steps: int, warmup_steps: int) -> float:
    """Linear warmup over `0..warmup_steps-1` followed by cosine decay to 0."""
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def _extract_trainable_mlp_state_cpu(vision_model: CLIPVisionModel) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in vision_model.named_parameters() if p.requires_grad}


def _restore_mlp_state_(vision_model: CLIPVisionModel, state_cpu: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in vision_model.named_parameters():
            if n in state_cpu:
                p.copy_(state_cpu[n].to(device=p.device, dtype=p.dtype))


def _load_clip_tokenizer(cfg: ProjectConfig) -> Any:
    candidates = [
        cfg.cache_dir,
        "/root/autodl-tmp/native_mlp/hf_cache",
        str(cfg.work_path.resolve().parents[1] / "hf_cache"),
    ]
    for c_dir in candidates:
        if Path(c_dir).exists():
            try:
                return CLIPTokenizer.from_pretrained(cfg.base_model_id, cache_dir=c_dir, local_files_only=True)
            except Exception:
                continue
    try:
        return CLIPTokenizer.from_pretrained(cfg.base_model_id, cache_dir=cfg.cache_dir)
    except Exception:
        import open_clip
        from transformers import BatchEncoding

        oc_tok = open_clip.get_tokenizer("ViT-B-16")
        return lambda texts, padding=True, truncation=True, return_tensors="pt": BatchEncoding({"input_ids": oc_tok(texts)})


# --- 1. Frozen Base & 8-Task Zero-Shot Head Preparation ---

def prepare_base_and_zeroshot_heads(
    cfg: ProjectConfig,
    tasks: Sequence[str] = TASKS_8,
    device: Optional[torch.device] = None,
    overwrite_base: bool = False,
) -> Dict[str, Any]:
    """Prepares unified `base_vision`, `frozen_projection.pt`, `image_processor`, and 8 zero-shot heads."""
    t0 = time.time()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_precision(disable_tf32=cfg.disable_tf32, seed=42)

    cfg.checkpoints_path.mkdir(parents=True, exist_ok=True)
    cfg.heads_path.mkdir(parents=True, exist_ok=True)
    cfg.reports_path.mkdir(parents=True, exist_ok=True)

    base_dir = cfg.base_vision_dir()
    proj_path = cfg.projection_path()
    proc_dir = cfg.image_processor_dir()
    missing_heads = [t for t in tasks if not (cfg.heads_path / f"{t}_zeroshot_head.pt").exists()]

    need_clip_full = overwrite_base or (not base_dir.exists()) or (not proj_path.exists()) or bool(missing_heads)
    clip_full: Optional[CLIPModel] = None

    if need_clip_full:
        local_pt = Path(cfg.local_openai_clip_path)
        if local_pt.exists():
            print(f"[stage1-base] Loading local OpenAI CLIP ViT-B/16 from {local_pt}", flush=True)
            clip_full = load_local_openai_clip_as_hf(local_pt)
            image_processor = build_openai_clip_image_processor()
            source_tag = str(local_pt)
        else:
            print(f"[stage1-base] Loading HuggingFace CLIP ViT-B/16 from {cfg.base_model_id}", flush=True)
            clip_full = CLIPModel.from_pretrained(cfg.base_model_id, cache_dir=cfg.cache_dir).float().eval()
            image_processor = CLIPImageProcessor.from_pretrained(cfg.base_model_id, cache_dir=cfg.cache_dir)
            source_tag = cfg.base_model_id

        vis_proj_w = clip_full.visual_projection.weight.detach().float().cpu().clone()
        logit_scale = float(clip_full.logit_scale.detach().exp().item())

        if overwrite_base or not base_dir.exists():
            base_vision = CLIPVisionModel(clip_full.vision_model.config)
            base_vision.vision_model.load_state_dict(deepcopy(clip_full.vision_model.state_dict()), strict=True)
            base_vision.eval().save_pretrained(base_dir)
            print(f"[stage1-base] Saved frozen base_vision -> {base_dir}", flush=True)
        if overwrite_base or not proc_dir.exists():
            image_processor.save_pretrained(proc_dir)
        if overwrite_base or not proj_path.exists():
            atomic_torch_save(proj_path, {"visual_projection_weight": vis_proj_w, "logit_scale": logit_scale})
        else:
            # Verify bit-level projection parity with existing frozen_projection.pt
            existing_proj = torch.load(proj_path, map_location="cpu", weights_only=True)
            proj_diff = float((vis_proj_w - existing_proj["visual_projection_weight"].float()).abs().max().item())
            scale_diff = abs(logit_scale - float(existing_proj["logit_scale"]))
            if proj_diff > 1e-6 or scale_diff > 1e-4:
                raise RuntimeError(f"Projection mismatch vs existing frozen_projection.pt: proj_diff={proj_diff}, scale_diff={scale_diff}")
    else:
        source_tag = "cached_checkpoints"
        image_processor = CLIPImageProcessor.from_pretrained(str(proc_dir)) if proc_dir.exists() else build_openai_clip_image_processor()

    built_heads = []
    if missing_heads and clip_full is not None:
        tokenizer = _load_clip_tokenizer(cfg)
        proj_ck = torch.load(proj_path, map_location="cpu", weights_only=True)
        ref_proj = proj_ck["visual_projection_weight"].float()
        ref_scale = float(proj_ck["logit_scale"])
        for task in missing_heads:
            _tr, _te, class_names = load_task_splits(task, cfg, image_processor)
            head_w = build_zeroshot_head(clip_full, tokenizer, class_names, TASK_PROMPT_TEMPLATES[task], dev)
            head_out = cfg.heads_path / f"{task}_zeroshot_head.pt"
            atomic_torch_save(
                head_out,
                {
                    "task": task,
                    "class_names": class_names,
                    "zeroshot_head_weight": head_w,
                    "visual_projection_weight": ref_proj,
                    "logit_scale": ref_scale,
                },
            )
            built_heads.append({"task": task, "num_classes": len(class_names), "path": str(head_out)})
            print(f"[stage1-base] Built zero-shot head '{task}' ({len(class_names)} classes) -> {head_out.name}", flush=True)

    del clip_full
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    bundle = load_frozen_base_bundle(cfg, tasks=tasks, device="cpu")
    qgelu_audit = check_quick_gelu_vision_model(bundle.base_vision)
    summary = {
        "source": source_tag,
        "base_vision_dir": str(base_dir),
        "projection_path": str(proj_path),
        "logit_scale": bundle.logit_scale,
        "quick_gelu_audit": qgelu_audit,
        "tasks_ready": {t: len(bundle.class_names[t]) for t in tasks},
        "newly_built_heads": built_heads,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(cfg.reports_path / "stage1_base_and_heads_report.json", summary)
    return summary


# --- 2. Unified Single-Task MLP-Only Expert Trainer (Dual-Selector Tracking) ---

def train_single_mlp_expert(
    spec: ExpertTrainSpec,
    cfg: ProjectConfig,
    bundle: FrozenBaseBundle,
    device: torch.device,
    *,
    version_tag: Optional[str],
    overwrite: bool = False,
    evaluate_test: bool = True,
) -> Dict[str, Any]:
    """Trains one 12-layer MLP-only task expert under strict non-MLP bit-identity guarantees."""
    task = spec.task
    ckpt_dir = cfg.resolve_expert_ckpt(task, version_tag=version_tag)

    if not overwrite and (ckpt_dir / "model.safetensors").exists():
        print(f"[stage1-expert] Skipping existing '{task}' at {ckpt_dir} (pass --overwrite to retrain)", flush=True)
        return {"task": task, "status": "skipped_existing", "saved_checkpoint": str(ckpt_dir)}

    t0 = time.time()
    task_seed = int(spec.seed) + sum(ord(c) for c in task)
    configure_precision(disable_tf32=cfg.disable_tf32, seed=task_seed)

    tr_ds, val_px, val_lb, split_meta = build_expert_train_and_val_data(spec, cfg, bundle.image_processor)
    base_vision_cpu = bundle.base_vision.cpu().float().requires_grad_(False).eval()

    vision = deepcopy(base_vision_cpu).to(device).float()
    clf = UnifiedCLIPClassifier(
        vision,
        bundle.visual_projection_weight,
        bundle.heads[task],
        logit_scale=bundle.logit_scale,
    ).to(device)
    freeze_scope = configure_mlp_only_trainable_(clf)
    expected_mlp_tensors = 4 * int(vision.config.num_hidden_layers)
    if freeze_scope["trainable_tensor_count"] != expected_mlp_tensors or freeze_scope["non_mlp_leaked_tensors"]:
        raise RuntimeError(f"MLP-only freeze violation on '{task}': {freeze_scope}")

    param_groups, pg_counts = build_mlp_param_groups(
        clf,
        weight_decay_2d=spec.weight_decay_2d,
        weight_decay_bias=spec.weight_decay_bias,
    )
    optimizer = torch.optim.AdamW(param_groups, lr=spec.lr)

    loader = DataLoader(
        tr_ds,
        batch_size=spec.micro_batch_size,
        shuffle=True,
        num_workers=spec.num_workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
    )
    data_iter = iter(loader)
    use_amp = (spec.precision == "bf16") and (device.type == "cuda")

    # Step 0 zero-shot validation baseline
    v0 = eval_tensor_dataset(clf, val_px, val_lb, device, batch_size=128)
    step0_rec: Dict[str, Any] = {
        "step": 0,
        "lr": 0.0,
        "train_loss": None,
        "val_accuracy": v0["accuracy"],
        "val_cross_entropy": v0["cross_entropy"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    curve: List[Dict[str, Any]] = [step0_rec]

    # Dual-selector tracking in RAM: track BOTH max_val_acc and min_val_ce in a single run
    best_acc_rec = step0_rec
    best_acc_state = _extract_trainable_mlp_state_cpu(clf.vision_model)
    best_ce_rec = step0_rec
    best_ce_state = _extract_trainable_mlp_state_cpu(clf.vision_model)

    print(
        f"\n[stage1-expert] START '{task}' (version={version_tag or 'baseline_root'}, seed={spec.seed}, "
        f"rrc={spec.use_rrc}, hflip={spec.hflip}, split={spec.split_mode}, selector={spec.selector}, "
        f"steps={spec.max_steps}, lr={spec.lr:.1e}, bs={spec.effective_batch_size}) | "
        f"val0_acc={v0['accuracy']:.5f} val0_ce={v0['cross_entropy']:.4f}",
        flush=True,
    )

    loss_window: List[float] = []
    for step in range(spec.max_steps):
        lr_cur = spec.lr * cosine_lr_with_warmup(step, spec.max_steps, spec.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        clf.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _micro in range(spec.grad_accum):
            try:
                px, lb = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                px, lb = next(data_iter)
            px = px.to(device=device, dtype=torch.float32, non_blocking=True)
            lb = lb.to(device=device, dtype=torch.long, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = clf(px)
                loss = F.cross_entropy(logits, lb) / float(spec.grad_accum)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite training loss on '{task}' at step {step + 1}")
            loss.backward()
            step_loss += float(loss.detach().item())

        if spec.grad_clip is not None and spec.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in clf.parameters() if p.requires_grad],
                float(spec.grad_clip),
            )
        optimizer.step()
        loss_window.append(step_loss)

        if ((step + 1) % spec.eval_every_steps == 0) or ((step + 1) == spec.max_steps):
            vr = eval_tensor_dataset(clf, val_px, val_lb, device, batch_size=128)
            avg_tr_loss = float(np.mean(loss_window)) if loss_window else 0.0
            loss_window.clear()
            rec = {
                "step": step + 1,
                "lr": lr_cur,
                "train_loss": round(avg_tr_loss, 6),
                "val_accuracy": vr["accuracy"],
                "val_cross_entropy": vr["cross_entropy"],
                "elapsed_sec": round(time.time() - t0, 2),
            }
            curve.append(rec)

            better_acc = (float(rec["val_accuracy"]), -float(rec["val_cross_entropy"])) > (
                float(best_acc_rec["val_accuracy"]), -float(best_acc_rec["val_cross_entropy"])
            )
            better_ce = (float(rec["val_cross_entropy"]), -float(rec["val_accuracy"])) < (
                float(best_ce_rec["val_cross_entropy"]), -float(best_ce_rec["val_accuracy"])
            )
            if better_acc or better_ce:
                cur_state = _extract_trainable_mlp_state_cpu(clf.vision_model)
                if better_acc:
                    best_acc_rec = rec
                    best_acc_state = cur_state
                if better_ce:
                    best_ce_rec = rec
                    best_ce_state = cur_state

            flags = []
            if better_acc:
                flags.append("*ACC*")
            if better_ce:
                flags.append("*CE*")
            flag_str = (" " + " ".join(flags)) if flags else ""
            print(
                f"  [{task}] step {step + 1:4d}/{spec.max_steps} | lr={lr_cur:.2e} tr={avg_tr_loss:.4f} "
                f"val_acc={vr['accuracy']:.5f} val_ce={vr['cross_entropy']:.4f} "
                f"(best_acc={best_acc_rec['val_accuracy']:.5f}@{best_acc_rec['step']}, "
                f"min_ce={best_ce_rec['val_cross_entropy']:.4f}@{best_ce_rec['step']}){flag_str}",
                flush=True,
            )

    # Select primary checkpoint according to `spec.selector`
    if spec.selector == "max_val_acc":
        primary_rec, primary_state = best_acc_rec, best_acc_state
        alt_name, alt_rec, alt_state = "min_val_ce", best_ce_rec, best_ce_state
    elif spec.selector == "min_val_ce":
        primary_rec, primary_state = best_ce_rec, best_ce_state
        alt_name, alt_rec, alt_state = "max_val_acc", best_acc_rec, best_acc_state
    else:
        raise ValueError(f"Unknown selector '{spec.selector}'")

    _restore_mlp_state_(clf.vision_model, primary_state)
    non_mlp_chk = check_non_mlp_identical_to_base(clf.vision_model, base_vision_cpu)
    if not non_mlp_chk["all_non_mlp_bit_identical"]:
        raise RuntimeError(f"Non-MLP tensor drift detected on '{task}': {non_mlp_chk}")

    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    clf.vision_model.eval().save_pretrained(ckpt_dir)

    test_ds = None
    primary_test_eval: Optional[Dict[str, Any]] = None
    alt_result: Optional[Dict[str, Any]] = None

    if evaluate_test:
        _tr_unused, test_ds, _ = load_task_splits(task, cfg, bundle.image_processor)
        primary_test_eval = evaluate_classifier_accuracy(
            clf, test_ds, batch_size=128, num_workers=spec.num_workers, device=device
        )

    if spec.save_dual_selectors:
        alt_dir = ckpt_dir.parent / f"{ckpt_dir.name}_alt_{alt_name}"
        if int(alt_rec["step"]) == int(primary_rec["step"]):
            alt_result = {
                "selector": alt_name,
                "same_step_as_primary": True,
                "selected_step": int(alt_rec["step"]),
                "selected_val": alt_rec,
                "saved_checkpoint": str(ckpt_dir),
                "final_heldout_test_eval": primary_test_eval,
            }
        else:
            _restore_mlp_state_(clf.vision_model, alt_state)
            alt_nm_chk = check_non_mlp_identical_to_base(clf.vision_model, base_vision_cpu)
            if not alt_nm_chk["all_non_mlp_bit_identical"]:
                raise RuntimeError(f"Non-MLP drift on alternate selector state for '{task}': {alt_nm_chk}")
            clf.vision_model.eval().save_pretrained(alt_dir)
            alt_test_eval = (
                evaluate_classifier_accuracy(clf, test_ds, batch_size=128, num_workers=spec.num_workers, device=device)
                if (evaluate_test and test_ds is not None)
                else None
            )
            alt_result = {
                "selector": alt_name,
                "same_step_as_primary": False,
                "selected_step": int(alt_rec["step"]),
                "selected_val": alt_rec,
                "saved_checkpoint": str(alt_dir),
                "non_mlp_bit_identical": alt_nm_chk["all_non_mlp_bit_identical"],
                "final_heldout_test_eval": alt_test_eval,
            }

    wall_sec = round(time.time() - t0, 2)
    te_acc_str = f"{primary_test_eval['accuracy']:.5f}" if primary_test_eval else "N/A"
    print(
        f"[stage1-expert] DONE '{task}' ({wall_sec:.1f}s) | selector={spec.selector}@{primary_rec['step']} "
        f"val_acc={primary_rec['val_accuracy']:.5f} test_acc={te_acc_str} "
        f"(best_acc@{best_acc_rec['step']}={best_acc_rec['val_accuracy']:.5f}, "
        f"min_ce@{best_ce_rec['step']}={best_ce_rec['val_accuracy']:.5f}) nonMLP_id=True",
        flush=True,
    )

    del clf, vision, optimizer, loader, tr_ds, val_px, val_lb, test_ds
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "task": task,
        "status": "trained",
        "version_tag": version_tag,
        "saved_checkpoint": str(ckpt_dir),
        "spec": asdict(spec),
        "split_audit": split_meta,
        "param_groups": pg_counts,
        "freeze_scope": freeze_scope,
        "zero_shot_val": v0,
        "beat_zero_shot_val": bool(float(primary_rec["val_accuracy"]) > float(v0["accuracy"])),
        "primary_selector": spec.selector,
        "selected_step": int(primary_rec["step"]),
        "selected_val": primary_rec,
        "best_by_val_acc": best_acc_rec,
        "best_by_val_ce": best_ce_rec,
        "selector_step_gap_acc_minus_ce": int(best_acc_rec["step"]) - int(best_ce_rec["step"]),
        "selector_val_acc_gap_acc_minus_ce": round(
            float(best_acc_rec["val_accuracy"]) - float(best_ce_rec["val_accuracy"]), 5
        ),
        "final_heldout_test_eval": primary_test_eval,
        "alternate_selector_eval": alt_result,
        "reference_accuracies": cfg.reference_accuracies.get(task, {}),
        "non_mlp_bit_identical_check": non_mlp_chk,
        "training_curve": curve,
        "wall_time_sec": wall_sec,
    }


# --- 3. Batch 8-Expert Runner & Pre-Registered SUN397 Ablation Suite (SUN-A..D) ---

def run_stage1_train_experts(
    cfg: ProjectConfig,
    *,
    preset: str = "unified_rrc",
    tasks: Optional[Sequence[str]] = None,
    version_tag: Optional[str] = None,
    seed: int = 42,
    sun_variant: str = "SUN-B",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Runs Stage 1 MLP-only expert training for selected tasks under a safe versioned directory."""
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Protect baseline 92.05% checkpoints by defaulting to a versioned folder for non-repro runs
    eff_version = version_tag if version_tag is not None else (cfg.expert_version or (None if preset == "exact_repro" else preset))
    specs_map = build_expert_specs(preset=preset, seed=seed, sun_variant=sun_variant)
    target_tasks = tuple(tasks) if tasks else tuple(specs_map.keys())

    prepare_base_and_zeroshot_heads(cfg, tasks=target_tasks, device=device, overwrite_base=False)
    bundle = load_frozen_base_bundle(cfg, tasks=target_tasks, device="cpu")

    tag_suffix = eff_version or "exact_repro"
    rep_path = cfg.reports_path / f"stage1_expert_training_{tag_suffix}_seed{seed}_report.json"
    report: Dict[str, Any] = (
        json.loads(rep_path.read_text(encoding="utf-8"))
        if (rep_path.exists() and not overwrite)
        else {"preset": preset, "version_tag": eff_version, "seed": seed, "tasks": {}}
    )

    for task in target_tasks:
        if task not in specs_map:
            raise ValueError(f"Task '{task}' not present in preset '{preset}' ({list(specs_map)})")
        res = train_single_mlp_expert(
            specs_map[task],
            cfg,
            bundle,
            device,
            version_tag=eff_version,
            overwrite=overwrite,
        )
        if res.get("status") == "trained" or task not in report["tasks"]:
            report["tasks"][task] = res
        atomic_write_json(rep_path, report)

    trained_accs = [
        info["final_heldout_test_eval"]["accuracy"]
        for info in report["tasks"].values()
        if isinstance(info.get("final_heldout_test_eval"), dict)
    ]
    report["mean_test_accuracy"] = round(float(np.mean(trained_accs)), 5) if trained_accs else None
    report["total_wall_time_sec"] = round(time.time() - t_all, 2)
    atomic_write_json(rep_path, report)
    print(f"\n[DONE:stage1_expert_training] report -> {rep_path} | mean_test_acc={report['mean_test_accuracy']}", flush=True)
    return report


def run_sun397_ablation_suite(
    cfg: ProjectConfig,
    *,
    variants: Sequence[str] = ("SUN-A", "SUN-B", "SUN-C", "SUN-D"),
    seeds: Sequence[int] = (42, 43, 44),
    split_mode: str = "stratified",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Executes the 4-way controlled SUN397 handover ablation (`SUN-A..D`) without touching baseline weights.

    Note: Because `SUN-A` (`min_val_ce`) and `SUN-B` (`max_val_acc`) share identical training dynamics
    for a fixed `(seed, split_mode)`, running `SUN-B` with `save_dual_selectors=True` automatically
    records and evaluates BOTH `SUN-B` (primary `max_val_acc`) and `SUN-A` (alternate `min_val_ce`)
    from the exact same trajectory when both are requested, halving GPU time.
    """
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepare_base_and_zeroshot_heads(cfg, tasks=("sun397",), device=device, overwrite_base=False)
    bundle = load_frozen_base_bundle(cfg, tasks=("sun397",), device="cpu")

    req_set = set(variants)
    results: Dict[str, Dict[str, Any]] = {v: {} for v in variants}

    for v in variants:
        if v == "SUN-A" and "SUN-B" in req_set:
            # Derived directly from SUN-B's dual-selector min_val_ce branch below (identical seed & trajectory!)
            continue
        for sd in seeds:
            spec = build_expert_specs(preset="sun397_ablation", seed=int(sd), sun_variant=v)["sun397"]
            spec = replace(spec, split_mode=split_mode, save_dual_selectors=True)
            v_tag = f"sun397_ablation_{v}_seed{sd}_{split_mode}"
            out = train_single_mlp_expert(spec, cfg, bundle, device, version_tag=v_tag, overwrite=overwrite)
            results[v][f"seed_{sd}"] = out
            if v == "SUN-B" and "SUN-A" in req_set and out.get("status") == "trained":
                alt = out.get("alternate_selector_eval") or {}
                results["SUN-A"][f"seed_{sd}"] = {
                    "derived_from_identical_trajectory": v_tag,
                    "selector": "min_val_ce",
                    "selected_step": alt.get("selected_step"),
                    "selected_val": alt.get("selected_val"),
                    "saved_checkpoint": alt.get("saved_checkpoint"),
                    "final_heldout_test_eval": alt.get("final_heldout_test_eval"),
                }

    summary = {
        "experiment": "sun397_controlled_ablation_suite",
        "split_mode": split_mode,
        "seeds": list(seeds),
        "variants_requested": list(variants),
        "variant_descriptions": {v: SUN397_ABLATION_SPECS[v]["description"] for v in variants if v in SUN397_ABLATION_SPECS},
        "results": results,
        "total_wall_time_sec": round(time.time() - t0, 2),
    }
    out_p = cfg.reports_path / f"stage1_sun397_ablation_{split_mode}_report.json"
    atomic_write_json(out_p, summary)
    print(f"[DONE:sun397_ablation] saved -> {out_p}", flush=True)
    return summary


# --- 4. Fast Offline Contract Self-Test (`python main.py selftest`) ---

def run_stage1_selftest() -> Dict[str, Any]:
    """Verifies MLP-only freeze, RW writeback parity, RRC flip rules, SUN397 parsing & stratified splitting."""
    configure_precision(disable_tf32=True, seed=42)
    device = torch.device("cpu")

    # 1. Tiny 2-layer CLIPVisionModel MLP-only freeze + optimizer step bit-identity test
    vis_cfg = CLIPVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, image_size=32, patch_size=16, hidden_act="quick_gelu",
    )
    base_vis = CLIPVisionModel(vis_cfg).eval()
    clf = UnifiedCLIPClassifier(deepcopy(base_vis), torch.randn(16, 32), torch.randn(5, 16), logit_scale=100.0)
    fs = configure_mlp_only_trainable_(clf)
    assert fs["trainable_tensor_count"] == 8 and not fs["non_mlp_leaked_tensors"], fs

    pgs, pg_cnt = build_mlp_param_groups(clf, weight_decay_2d=0.1, weight_decay_bias=0.0)
    assert pg_cnt == {"weight_tensors_wd": 4, "bias_tensors_wd": 4}, pg_cnt

    opt = torch.optim.AdamW(pgs, lr=1e-3)
    x_dummy = torch.randn(4, 3, 32, 32)
    y_dummy = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    loss = F.cross_entropy(clf(x_dummy), y_dummy)
    loss.backward()
    opt.step()

    nm_chk = check_non_mlp_identical_to_base(clf.vision_model, base_vis)
    assert nm_chk["all_non_mlp_bit_identical"] and nm_chk["mlp_modified_tensor_count"] == 8, nm_chk

    # 2. Native RW assemble vs physical writeback parity
    bank = extract_rw_bank(clf.vision_model, device=device)
    h_probe = torch.randn(2, 5, 32)
    wb_err = measure_assembled_vs_writeback_error(
        get_vision_encoder_layers(base_vis)[0].mlp,
        h_probe, bank[0].r, bank[0].b1, bank[0].w, bank[0].b2,
    )
    assert wb_err["max_abs_err"] < 1e-6, wb_err

    # 3. Unified RRC + semantic hflip rules across all 8 tasks
    u_specs = build_expert_specs("unified_rrc", seed=42)
    dummy_img = Image.new("RGB", (260, 200), (120, 80, 60))
    for t in TASKS_8:
        sp = u_specs[t]
        assert sp.use_rrc is True, f"Expected RRC enabled on '{t}' in unified_rrc"
        tf = build_train_transform(sp)
        has_flip = any(isinstance(op, transforms.RandomHorizontalFlip) for op in tf.transforms)
        expected_flip = t not in NO_HFLIP_TASKS
        assert has_flip == expected_flip, f"hflip mismatch on '{t}': {has_flip} vs {expected_flip}"
        out_t = tf(dummy_img)
        assert tuple(out_t.shape) == (3, 224, 224) and bool(torch.isfinite(out_t).all())

    # 4. SUN397 safe class-name parsing (no fragile [2:] truncation!)
    parsed_cases = {
        "a_abbey": "abbey",
        "/a/abbey": "abbey",
        "b/bedroom": "bedroom",
        "a_apartment_building/outdoor": "apartment building outdoor",
        "abbey": "abbey",
    }
    for raw_k, exp_v in parsed_cases.items():
        got_v = parse_sun397_class_name(raw_k)
        assert got_v == exp_v, f"SUN397 parse failed for '{raw_k}': got '{got_v}' != '{exp_v}'"

    # 5. Stratified vs unstratified SUN397 split balance (397 classes x 50 images = 19,850, val = 1,985)
    sun_labels = np.repeat(np.arange(397, dtype=np.int64), 50).tolist()
    with tempfile.TemporaryDirectory() as tmpd:
        _tr_s, _va_s, meta_strat = make_train_val_indices(
            sun_labels, task="sun397", seed=42, val_count=1985, split_mode="stratified", save_dir=Path(tmpd)
        )
        _tr_u, _va_u, meta_unstrat = make_train_val_indices(
            sun_labels, task="sun397", seed=42, val_count=1985, split_mode="unstratified", save_dir=Path(tmpd)
        )
        assert meta_strat["val_per_class_min"] == 5 and meta_strat["val_per_class_max"] == 5, meta_strat
        assert meta_strat["train_per_class_min"] == 45 and meta_strat["train_per_class_max"] == 45, meta_strat
        assert Path(meta_strat["saved_split_file"]).exists()

    result = {
        "status": "PASS",
        "mlp_only_freeze_tensors": fs["trainable_tensor_count"],
        "non_mlp_bit_identical_after_step": nm_chk["all_non_mlp_bit_identical"],
        "rw_writeback_max_abs_err": wb_err["max_abs_err"],
        "unified_rrc_tasks_checked": list(TASKS_8),
        "sun397_stratified_val_min_max": [meta_strat["val_per_class_min"], meta_strat["val_per_class_max"]],
        "sun397_unstratified_val_min_max": [meta_unstrat["val_per_class_min"], meta_unstrat["val_per_class_max"]],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result
