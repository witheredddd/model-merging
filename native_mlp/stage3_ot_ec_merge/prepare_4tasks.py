"""Stage 0 & Stage 1 Preparation for 4-Task Merging (`cars, mnist, dtd, eurosat`).

1. Build `heads/{dtd,eurosat}_zeroshot_head.pt` from local OpenAI CLIP ViT-B/16 (verifying
   bit-exact parity with `checkpoints/frozen_projection.pt`, never overwriting existing base/heads).
2. Train MLP-only single-task experts `checkpoints/mlp_only_{dtd,eurosat}_vision` (2,000 steps,
   bf16, best checkpoint selected strictly on 10% validation split carved from `train_ds`,
   verifying `all_non_mlp_bit_identical == True`).
3. Build/load teacher caches (`teacher_caches/{cars,mnist,dtd,eurosat}_teacher_cache.pt`).
4. Resume from `checkpoints/shared_dictionary_cars_mnist.pt` (leaving it untouched!) and
   progressively append `dtd` and `eurosat` using exact Stage-1 3-step sharing under
   `val_mse <= 0.005`, verifying native writeback parity `< 1e-4` on all 4 tasks, saving
   `checkpoints/shared_dictionary_cars_mnist_dtd_eurosat.pt`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import CLIPTokenizer

from ..common.evaluation import evaluate_classifier_accuracy
from ..common.model_io import (
    LOCAL_OPENAI_CLIP_PATH,
    TASK_PROMPT_TEMPLATES,
    UnifiedCLIPClassifier,
    build_zeroshot_head,
    load_frozen_base_bundle,
    load_hf_task_splits,
    load_local_openai_clip_as_hf,
    load_trained_vision_checkpoint,
)
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import native_mlp_default_config
from ..stage0_diagnosis.train_mlp_only import run_train_mlp_only
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage1_dictionary.teacher_cache import build_or_load_teacher_cache
from ..stage1_dictionary.train_progressive import (
    CandidateSharePair,
    _fidelity_tolerance,
    _measure_dict_vs_native_writeback,
    _passes_fidelity,
    _validate_entry,
    collect_sharing_candidates,
    evaluate_task_on_val_cache,
)


def _default_work_dir() -> str:
    remote_wd = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote_wd.exists():
        return str(remote_wd)
    return str(Path(__file__).resolve().parents[1] / "outputs" / "native_mlp")


def build_missing_heads(cfg, tasks: Sequence[str], device: torch.device) -> Dict[str, Any]:
    missing = [t for t in tasks if not (cfg.heads_path / f"{t}_zeroshot_head.pt").exists()]
    if not missing:
        print(f"[prep-heads] all heads exist for {list(tasks)}", flush=True)
        return {"built": []}

    proj_ck = torch.load(cfg.resolve_projection_path(), map_location="cpu", weights_only=True)
    ref_proj = proj_ck["visual_projection_weight"].float()
    ref_scale = float(proj_ck["logit_scale"])

    if LOCAL_OPENAI_CLIP_PATH.exists():
        print(f"[prep-heads] loading local OpenAI CLIP from {LOCAL_OPENAI_CLIP_PATH}", flush=True)
        clip_full = load_local_openai_clip_as_hf(LOCAL_OPENAI_CLIP_PATH)
    else:
        from transformers import CLIPModel
        clip_full = CLIPModel.from_pretrained(cfg.registry.base_model_id, cache_dir=cfg.registry.cache_dir)

    # Verify bit-exact parity with frozen_projection.pt
    proj_diff = float((clip_full.visual_projection.weight.detach().float().cpu() - ref_proj).abs().max().item())
    scale_diff = abs(float(clip_full.logit_scale.detach().exp().item()) - ref_scale)
    if proj_diff > 1e-6 or scale_diff > 1e-4:
        raise RuntimeError(f"Projection mismatch vs frozen_projection.pt: proj_diff={proj_diff}, scale_diff={scale_diff}")

    tok_caches = [
        cfg.registry.cache_dir,
        "/root/autodl-tmp/native_mlp/hf_cache",
        str(Path(cfg.registry.work_dir).resolve().parents[1] / "hf_cache"),
    ]
    tokenizer = None
    for tc in tok_caches:
        if Path(tc).exists():
            try:
                tokenizer = CLIPTokenizer.from_pretrained(cfg.registry.base_model_id, cache_dir=tc, local_files_only=True)
                print(f"[prep-heads] loaded local CLIPTokenizer from {tc}", flush=True)
                break
            except Exception:
                continue
    if tokenizer is None:
        import open_clip
        from transformers import BatchEncoding
        oc_tok = open_clip.get_tokenizer("ViT-B-16")
        def _tok_wrapper(texts, padding=True, truncation=True, return_tensors="pt"):
            return BatchEncoding({"input_ids": oc_tok(texts)})
        tokenizer = _tok_wrapper
        print("[prep-heads] using open_clip ViT-B-16 tokenizer wrapper", flush=True)

    proc_dir = cfg.checkpoints_path / "image_processor"
    from transformers import CLIPImageProcessor
    image_processor = CLIPImageProcessor.from_pretrained(
        str(proc_dir) if proc_dir.exists() else cfg.registry.base_model_id,
        cache_dir=cfg.registry.cache_dir,
    )

    built = []
    for task in missing:
        _tr, _te, class_names = load_hf_task_splits(task, cfg, image_processor)
        head_w = build_zeroshot_head(clip_full, tokenizer, class_names, TASK_PROMPT_TEMPLATES[task], device)
        out_p = cfg.heads_path / f"{task}_zeroshot_head.pt"
        atomic_torch_save(out_p, {
            "task": task,
            "class_names": class_names,
            "zeroshot_head_weight": head_w,
            "visual_projection_weight": ref_proj,
            "logit_scale": ref_scale,
        })
        built.append({"task": task, "num_classes": len(class_names), "path": str(out_p)})
        print(f"[prep-heads] saved {out_p.name} ({len(class_names)} classes)", flush=True)

    del clip_full
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"built": built, "proj_max_diff": proj_diff, "scale_diff": scale_diff}


def train_missing_mlp_experts(
    cfg,
    tasks: Tuple[str, ...],
    *,
    max_steps: int = 2000,
    warmup_steps: int = 100,
    eval_every_steps: int = 200,
    lr: float = 1e-5,
) -> Dict[str, Any]:
    missing = tuple(t for t in tasks if not (cfg.checkpoints_path / f"mlp_only_{t}_vision").exists())
    if not missing:
        print(f"[prep-experts] all MLP-only experts already exist for {list(tasks)}", flush=True)
        return {"trained": []}

    sub_cfg = native_mlp_default_config(work_dir=cfg.registry.work_dir)
    sub_cfg.mlp_train.tasks = missing
    sub_cfg.mlp_train.max_steps = int(max_steps)
    sub_cfg.mlp_train.warmup_steps = int(warmup_steps)
    sub_cfg.mlp_train.eval_every_steps = int(eval_every_steps)
    sub_cfg.mlp_train.lr = float(lr)
    sub_cfg.mlp_train.weight_decay = 0.01
    sub_cfg.mlp_train.effective_batch_size = 128
    sub_cfg.mlp_train.micro_batch_size = 32
    sub_cfg.mlp_train.precision = "bf16"
    sub_cfg.mlp_train.num_workers = 4

    # Avoid overwriting the existing 2-task mlp_only_training_report.json!
    orig_report = cfg.reports_path / "mlp_only_training_report.json"
    saved_orig = orig_report.read_text(encoding="utf-8") if orig_report.exists() else None
    try:
        rep = run_train_mlp_only(sub_cfg)
        tag = "_".join(missing)
        out_rep = cfg.reports_path / f"mlp_only_training_{tag}_report.json"
        atomic_write_json(out_rep, rep)
        print(f"[prep-experts] saved {out_rep}", flush=True)
    finally:
        if saved_orig is not None:
            orig_report.write_text(saved_orig, encoding="utf-8")

    # Verify non-MLP bit-identity for every newly trained expert
    for t in missing:
        chk = rep["tasks"][t]["non_mlp_bit_identical_check"]["all_non_mlp_bit_identical"]
        if not chk:
            raise RuntimeError(f"Expert '{t}' modified non-MLP parameters!")
    return rep


def extend_dictionary_to_4tasks(
    cfg,
    all_tasks: Tuple[str, ...],
    device: torch.device,
    *,
    fidelity_eps: float = 0.005,
    share_batch_size: int = 64,
    joint_rw_steps: int = 25,
    max_share_trials: int = 300,
) -> Dict[str, Any]:
    t_start = time.time()
    out_tag = "_".join(all_tasks)
    ckpt_out = cfg.checkpoints_path / f"shared_dictionary_{out_tag}.pt"
    rep_out = cfg.reports_path / f"stage1_train_{out_tag}.json"
    if ckpt_out.exists() and rep_out.exists():
        print(f"[prep-dict] found existing {ckpt_out.name}, skipping rebuild", flush=True)
        return json.loads(rep_out.read_text(encoding="utf-8"))

    src_ckpt = cfg.checkpoints_path / "shared_dictionary_cars_mnist.pt"
    if not src_ckpt.exists():
        raise FileNotFoundError(f"Expected 2-task dictionary at {src_ckpt}")

    cfg.stage1.task_order = all_tasks
    cfg.stage1.fidelity_mse_eps = float(fidelity_eps)
    cfg.stage1.share_batch_size = int(share_batch_size)
    cfg.stage1.joint_rw_steps = int(joint_rw_steps)
    cfg.stage1.max_share_trials = int(max_share_trials)

    base_bundle = load_frozen_base_bundle(cfg, tasks=all_tasks, device=device)
    for p in base_bundle.base_vision.parameters():
        p.requires_grad_(False)
    base_bundle.base_vision.eval()

    caches = {t: build_or_load_teacher_cache(cfg, t, base_bundle, device) for t in all_tasks}

    # Resume strictly from a copy in memory — NEVER overwrite shared_dictionary_cars_mnist.pt!
    dictionary = ProgressiveSharedDictionary.load_checkpoint(src_ckpt, map_location=device)
    if dictionary.registered_tasks != ["cars", "mnist"]:
        raise RuntimeError(f"Unexpected tasks in {src_ckpt}: {dictionary.registered_tasks}")

    for t in dictionary.registered_tasks:
        ev = evaluate_task_on_val_cache(base_bundle, dictionary, t, caches[t], device, cfg.stage1.micro_batch_size)
        _validate_entry(t, ev, cfg)
        print(f"[prep-dict] resumed '{t}' ok: val_mse={ev['val_mse']:.6f} val_acc={ev['student_val_acc']:.5f}", flush=True)

    raw_primitives = sum(3072 * 12 for _ in dictionary.registered_tasks)
    rng = np.random.default_rng(cfg.stage1.seed + 2025)
    phase_logs: List[Dict[str, Any]] = []
    entry_feature_errors: Dict[str, Dict[str, float]] = {}

    for new_task in all_tasks:
        if new_task in dictionary.registered_tasks:
            continue
        p_t0 = time.time()
        expert_vision = load_trained_vision_checkpoint(
            cfg.resolve_expert_ckpt(new_task),
            base_vision_template=base_bundle.base_vision,
            cache_dir=cfg.registry.cache_dir,
            device=device,
        )
        new_ranges = dictionary.append_expert_(expert_vision, new_task)
        raw_primitives += sum(hi - lo for lo, hi in new_ranges)
        del expert_vision
        if device.type == "cuda":
            torch.cuda.empty_cache()

        entry_eval = evaluate_task_on_val_cache(base_bundle, dictionary, new_task, caches[new_task], device, cfg.stage1.micro_batch_size)
        _validate_entry(new_task, entry_eval, cfg)
        entry_feature_errors[new_task] = entry_eval
        print(
            f"[prep-dict] appended '{new_task}': raw={raw_primitives} active={dictionary.total_active_primitives()} "
            f"val_mse={entry_eval['val_mse']:.6f} val_acc={entry_eval['student_val_acc']:.5f}",
            flush=True,
        )

        accepted_counts = {"direct_reuse": 0, "joint_rw": 0}
        rejected_singleton_trials = 0
        consecutive_singleton_rejects = 0
        num_trials = 0
        refresh_count = 0
        rejected_triplets: Set[Tuple[int, int, int]] = set()
        stop_reason = "trial_budget_reached"
        bsz = cfg.stage1.share_batch_size

        while num_trials < cfg.stage1.max_share_trials:
            candidates = collect_sharing_candidates(
                base_bundle, dictionary, caches, new_task, new_ranges, cfg, device,
                rejected_triplets=rejected_triplets,
            )
            refresh_count += 1
            if not candidates:
                stop_reason = "ranked_alternatives_exhausted"
                break

            # 1-to-1 ordered: take lowest rel_dist candidate per (layer_idx, i_shared) first,
            # preserving ascending rel_dist order without pulling high-dist collisions ahead!
            seen_targets: Set[Tuple[int, int]] = set()
            primary_1to1: List[CandidateSharePair] = []
            secondary: List[CandidateSharePair] = []
            for cand in candidates:
                key = (cand.layer_idx, cand.i_shared)
                if key not in seen_targets:
                    seen_targets.add(key)
                    primary_1to1.append(cand)
                else:
                    secondary.append(cand)
            ordered = primary_1to1 + secondary
            pending = [ordered[s : s + bsz] for s in range(0, len(ordered), bsz)][::-1]

            early_stopped = False
            while pending and num_trials < cfg.stage1.max_share_trials:
                batch = pending.pop()
                # Fast exact 0-step direct_reuse (0.0 drift on older experts sitting at val_mse=0.0049994!)
                grouped: Dict[int, Tuple[List[int], List[int]]] = {}
                for item in batch:
                    sh_list, pr_list = grouped.setdefault(item.layer_idx, ([], []))
                    sh_list.append(item.i_shared)
                    pr_list.append(item.j_private)
                trial_masks = {
                    ell: dictionary.layers[ell].build_trial_mask_row(new_task, sorted(set(sh_ids)), pr_ids)
                    for ell, (sh_ids, pr_ids) in grouped.items()
                }
                direct_eval = evaluate_task_on_val_cache(
                    base_bundle, dictionary, new_task, caches[new_task], device,
                    batch_size=cfg.stage1.micro_batch_size, trial_masks=trial_masks, param_overrides=None,
                )
                num_trials += 1
                if _passes_fidelity(new_task, direct_eval, cfg):
                    dictionary.commit_trial_(new_task, trial_masks, param_overrides=None)
                    accepted_counts["direct_reuse"] += len(batch)
                    rejected_triplets.clear()
                    consecutive_singleton_rejects = 0
                    if num_trials % 20 == 0 or len(batch) >= 4:
                        act = dictionary.total_active_primitives()
                        print(
                            f"[prep-dict][{new_task}] trial={num_trials}/{cfg.stage1.max_share_trials} "
                            f"batch={len(batch)} mode=direct_reuse acc=True mse={direct_eval['val_mse']:.6f} "
                            f"active={act}/{raw_primitives} ({time.time()-t_start:.1f}s)",
                            flush=True,
                        )
                elif len(batch) > 1:
                    mid = len(batch) // 2
                    pending.extend([batch[mid:], batch[:mid]])
                else:
                    c0 = batch[0]
                    rejected_triplets.add((c0.layer_idx, c0.i_shared, c0.j_private))
                    rejected_singleton_trials += 1
                    consecutive_singleton_rejects += 1
                    if num_trials % 20 == 0:
                        act = dictionary.total_active_primitives()
                        print(
                            f"[prep-dict][{new_task}] trial={num_trials}/{cfg.stage1.max_share_trials} "
                            f"batch=1 mode=rejected consec={consecutive_singleton_rejects} "
                            f"active={act}/{raw_primitives} ({time.time()-t_start:.1f}s)",
                            flush=True,
                        )
                    if consecutive_singleton_rejects >= 30:
                        stop_reason = "early_stop_30_consecutive_rejects"
                        early_stopped = True
                        break
            if early_stopped:
                break

        pruned = dictionary.prune_all_unreferenced_slots_()
        post_eval = {
            t: evaluate_task_on_val_cache(base_bundle, dictionary, t, caches[t], device, cfg.stage1.micro_batch_size)
            for t in dictionary.registered_tasks
        }
        print(
            f"[prep-dict] DONE '{new_task}' ({time.time()-p_t0:.1f}s): stop={stop_reason} trials={num_trials} "
            f"direct={accepted_counts['direct_reuse']} joint={accepted_counts['joint_rw']} "
            f"rejected={rejected_singleton_trials} active={dictionary.total_active_primitives()}/{raw_primitives}",
            flush=True,
        )
        phase_logs.append({
            "task": new_task,
            "entry_eval": entry_eval,
            "num_trials_run": num_trials,
            "refresh_count": refresh_count,
            "accepted_direct_reuse_pairs": accepted_counts["direct_reuse"],
            "accepted_joint_rw_pairs": accepted_counts["joint_rw"],
            "rejected_singleton_trials": rejected_singleton_trials,
            "sharing_stop_reason": stop_reason,
            "pruned_replaced_temp_slots": pruned,
            "post_phase_val_eval": post_eval,
            "elapsed_s": round(time.time() - p_t0, 2),
        })

    # Verify all 4 Stage-1 fidelity invariants strictly!
    final_val_eval = {
        t: evaluate_task_on_val_cache(base_bundle, dictionary, t, caches[t], device, cfg.stage1.micro_batch_size)
        for t in dictionary.registered_tasks
    }
    for t, ev in final_val_eval.items():
        if ev["val_mse"] > _fidelity_tolerance(t, cfg):
            raise RuntimeError(f"Post-sharing fidelity violated on '{t}': val_mse={ev['val_mse']}")
    wb_err = _measure_dict_vs_native_writeback(base_bundle, dictionary, caches, device)
    for t, we in wb_err.items():
        if we["rel_l2_embed_diff"] >= 1e-4:
            raise RuntimeError(f"Writeback parity violated on '{t}': {we}")

    wall_sec = round(time.time() - t_start, 2)
    dictionary.save_checkpoint(ckpt_out, extra_info={"wall_time_sec": wall_sec, "resumed_from": str(src_ckpt)})
    summary = {
        "task_order": list(all_tasks),
        "resumed_from": str(src_ckpt),
        "dictionary_checkpoint": str(ckpt_out),
        "wall_time_sec": wall_sec,
        "fidelity_mse_eps": float(fidelity_eps),
        "share_batch_size": int(share_batch_size),
        "joint_rw_steps": int(joint_rw_steps),
        "max_share_trials_per_incoming": int(max_share_trials),
        "entry_feature_errors": entry_feature_errors,
        "final_val_eval": final_val_eval,
        "dict_vs_native_writeback_error": wb_err,
        "reuse_summary": dictionary.cross_task_reuse_summary(),
        "phases": phase_logs,
    }
    atomic_write_json(rep_out, summary)
    print(f"[prep-dict] SAVED {ckpt_out} | active={dictionary.total_active_primitives()}/{raw_primitives} ({wall_sec:.1f}s)", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", default=_default_work_dir())
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--expert-max-steps", type=int, default=2000)
    p.add_argument("--expert-lr", type=float, default=1e-5)
    p.add_argument("--fidelity-eps", type=float, default=0.005)
    p.add_argument("--joint-rw-steps", type=int, default=0)
    p.add_argument("--max-share-trials", type=int, default=500)
    p.add_argument("--share-batch-size", type=int, default=64)
    args = p.parse_args()

    configure_precision(disable_tf32=True, seed=42)
    device = torch.device(args.device)
    cfg = native_mlp_default_config(work_dir=args.work_dir)
    all_tasks = ("cars", "mnist", "dtd", "eurosat")

    t0 = time.time()
    build_missing_heads(cfg, all_tasks, device)
    train_missing_mlp_experts(
        cfg, all_tasks, max_steps=args.expert_max_steps, lr=args.expert_lr,
    )
    extend_dictionary_to_4tasks(
        cfg, all_tasks, device,
        fidelity_eps=args.fidelity_eps,
        share_batch_size=args.share_batch_size,
        joint_rw_steps=args.joint_rw_steps,
        max_share_trials=args.max_share_trials,
    )
    print(f"[DONE:prepare_4tasks] total elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
