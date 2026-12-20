"""Progressive native RW dictionary compression under per-expert fidelity constraints.

Each expert enters with its full native MLP. Functional distances order group replacement
proposals. A trial reuses older primitives directly or tunes only the involved RW parameters
with gradients from all affected experts. A successful trial reduces the number of distinct
referenced primitives and is committed only after held-out end-to-end evaluation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from ..common.model_io import (
    FrozenBaseBundle,
    UnifiedCLIPClassifier,
    load_frozen_base_bundle,
    load_trained_vision_checkpoint,
    unwrap_hf_pooled_tensor,
)
from ..common.native_ops import (
    atomic_write_json,
    compute_functional_distance_stats,
    configure_precision,
    stream_mlp_inputs,
)
from ..config import UnifiedExperimentConfig
from .dictionary import LayerParamOverride, ProgressiveSharedDictionary
from .teacher_cache import build_or_load_teacher_cache


@dataclass
class CandidateSharePair:
    """One ranked private-to-shared match that can be tested as part of a group."""

    rel_dist: float
    func_cos: float
    layer_idx: int
    i_shared: int
    j_private: int


@torch.no_grad()
def evaluate_task_on_val_cache(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    task: str,
    cache: Dict[str, Any],
    device: torch.device,
    batch_size: int = 64,
    trial_masks: Optional[Dict[int, torch.Tensor]] = None,
    param_overrides: Optional[Dict[int, LayerParamOverride]] = None,
) -> Dict[str, float]:
    """Evaluates student on held-out validation split ALWAYS against the initial original expert f_t(x)."""
    val_px = cache["val_pixels"]
    val_lbl = cache["val_labels"].to(device)
    tea_emb = cache["val_teacher_embeds"].to(device=device, dtype=torch.float32)
    head_w = F.normalize(base_bundle.heads[task].to(device=device, dtype=torch.float32), p=2, dim=-1)

    stu_chunks: List[torch.Tensor] = []
    with dictionary.bind_to_vision_model(
        base_bundle.base_vision, task, trial_masks=trial_masks, param_overrides=param_overrides
    ) as bound_vision:
        clf = UnifiedCLIPClassifier(
            bound_vision, base_bundle.visual_projection_weight, head_w, logit_scale=base_bundle.logit_scale
        ).to(device)
        clf.eval()
        for i0 in range(0, int(val_px.shape[0]), batch_size):
            px_b = val_px[i0 : i0 + batch_size].to(device=device, dtype=torch.float32)
            stu_chunks.append(clf.forward_image_embeds(px_b))

    stu_emb = torch.cat(stu_chunks, dim=0)
    diff = stu_emb - tea_emb
    sq_l2 = diff.pow(2).sum(dim=-1).mean()
    max_abs = diff.abs().max()
    cos_sim = (stu_emb * tea_emb).sum(dim=-1).mean()

    logits = base_bundle.logit_scale * (stu_emb @ head_w.t())
    stu_acc = float((logits.argmax(dim=-1) == val_lbl).float().mean().item())
    tea_acc = float(cache["val_teacher_acc"])

    return {
        "val_mse": float(sq_l2.item()),
        "max_abs_embed_diff": float(max_abs.item()),
        "val_embed_cos": float(cos_sim.item()),
        "student_val_acc": stu_acc,
        "teacher_val_acc": tea_acc,
        "val_acc_drop": tea_acc - stu_acc,
    }


def _fidelity_tolerance(task: str, cfg: UnifiedExperimentConfig) -> float:
    return cfg.stage1.fidelity_mse_eps_by_task.get(task, cfg.stage1.fidelity_mse_eps)


def _passes_fidelity(task: str, metrics: Dict[str, float], cfg: UnifiedExperimentConfig) -> bool:
    max_acc_drop = cfg.stage1.max_val_acc_drop
    return (
        metrics["val_mse"] <= _fidelity_tolerance(task, cfg)
        and (max_acc_drop is None or metrics["val_acc_drop"] <= max_acc_drop)
    )


def _validate_entry(task: str, metrics: Dict[str, float], cfg: UnifiedExperimentConfig) -> None:
    if not _passes_fidelity(task, metrics, cfg):
        raise ValueError(
            f"Native entry for '{task}' already violates fidelity before sharing: "
            f"squared L2 {metrics['val_mse']:.8g} (tolerance {_fidelity_tolerance(task, cfg):.8g}), "
            f"accuracy drop {metrics['val_acc_drop']:.8g} "
            f"(tolerance {cfg.stage1.max_val_acc_drop}). Check the expert and frozen base."
        )


@torch.no_grad()
def collect_sharing_candidates(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    caches: Dict[str, Dict[str, Any]],
    new_task: str,
    new_ranges: Sequence[Tuple[int, int]],
    cfg: UnifiedExperimentConfig,
    device: torch.device,
    rejected_triplets: Optional[Set[Tuple[int, int, int]]] = None,
) -> List[CandidateSharePair]:
    """Proposes the best untried target per source; later sweeps advance to other targets."""
    rejected_by_layer: Dict[int, Dict[int, List[int]]] = {}
    for ell, target, source in rejected_triplets or ():
        rejected_by_layer.setdefault(ell, {}).setdefault(source, []).append(target)
    per_layer_tokens: List[List[torch.Tensor]] = [[] for _ in dictionary.layers]

    for t in dictionary.registered_tasks:
        probe_px = caches[t]["probe_pixels"].to(device=device, dtype=torch.float32)
        with dictionary.bind_to_vision_model(base_bundle.base_vision, t) as bound_vision:
            for i0 in range(0, int(probe_px.shape[0]), cfg.stage1.micro_batch_size):
                stream_mlp_inputs(
                    bound_vision,
                    probe_px[i0 : i0 + cfg.stage1.micro_batch_size],
                    lambda ell, h: per_layer_tokens[ell].append(h.reshape(-1, h.shape[-1]).float().cpu()),
                )

    rng = np.random.default_rng(cfg.stage1.seed + 101)
    all_candidates: List[CandidateSharePair] = []
    new_tid = dictionary.registered_tasks.index(new_task)

    for ell, layer in enumerate(dictionary.layers):
        h_cat = torch.cat(per_layer_tokens[ell], dim=0)
        if int(h_cat.shape[0]) > cfg.stage1.max_probe_tokens:
            sel = rng.choice(int(h_cat.shape[0]), size=cfg.stage1.max_probe_tokens, replace=False)
            h_cat = h_cat[torch.tensor(sel, dtype=torch.long)]
        h_probe = h_cat.to(device=device, dtype=torch.float32)

        old_cap, new_cap = new_ranges[ell]

        # Existing targets remain eligible even when the new task already uses them.
        # Removing a private primitive still reduces dictionary size in that case.
        existing = layer.mask_matrix[:new_tid, :old_cap].any(dim=0)
        existing_ids = torch.nonzero(existing, as_tuple=False).squeeze(-1)
        private = layer.mask_matrix[new_tid, old_cap:new_cap] & (
            ~layer.mask_matrix[:new_tid, old_cap:new_cap].any(dim=0)
        )
        source_ids = torch.nonzero(private, as_tuple=False).squeeze(-1) + old_cap
        if existing_ids.numel() == 0 or source_ids.numel() == 0:
            continue

        src_rejections = rejected_by_layer.get(ell, {})
        existing_cpu = existing_ids.tolist()
        target_positions = {idx: pos for pos, idx in enumerate(existing_cpu)}
        r_left = layer.r.index_select(0, existing_ids)
        b1_left = layer.b1.index_select(0, existing_ids)
        w_left = layer.w.index_select(0, existing_ids)

        # Chunk the distance computation for memory while considering all available targets.
        for chunk in source_ids.split(512):
            stats = compute_functional_distance_stats(
                h_probe=h_probe, r_left=r_left, b1_left=b1_left, w_left=w_left,
                r_right=layer.r.index_select(0, chunk),
                b1_right=layer.b1.index_select(0, chunk),
                w_right=layer.w.index_select(0, chunk),
            )
            distances = stats["rel_dist"]
            sources = chunk.tolist()
            blocked = [
                (target_positions[target], col)
                for col, source in enumerate(sources)
                for target in src_rejections.get(source, ())
                if target in target_positions
            ]
            if blocked:
                rows, cols = zip(*blocked)
                distances[list(rows), list(cols)] = torch.inf

            best_distances, best_rows = distances.min(dim=0)
            cosines = stats["func_cos"].gather(0, best_rows.unsqueeze(0)).squeeze(0)
            for source, row, distance, cosine in zip(
                sources, best_rows.tolist(), best_distances.tolist(), cosines.tolist()
            ):
                if math.isfinite(distance):
                    all_candidates.append(CandidateSharePair(distance, cosine, ell, existing_cpu[row], source))

    all_candidates.sort(key=lambda c: c.rel_dist)
    return all_candidates


def _try_share_batch(
    batch: Sequence[CandidateSharePair],
    new_task: str,
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    caches: Dict[str, Dict[str, Any]],
    cfg: UnifiedExperimentConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Step 2 (0-step direct reuse -> immediate-backward local RW training) & Step 3 (val check)."""
    grouped: Dict[int, Tuple[List[int], List[int]]] = {}
    for item in batch:
        sh_list, pr_list = grouped.setdefault(item.layer_idx, ([], []))
        sh_list.append(item.i_shared)
        pr_list.append(item.j_private)

    trial_masks: Dict[int, torch.Tensor] = {
        ell: dictionary.layers[ell].build_trial_mask_row(new_task, sorted(set(sh_ids)), pr_ids)
        for ell, (sh_ids, pr_ids) in grouped.items()
    }

    # 1) Direct reuse test (0 gradient steps, no RW averaging -> 0 change to older experts)
    direct_eval = evaluate_task_on_val_cache(
        base_bundle, dictionary, new_task, caches[new_task], device,
        batch_size=cfg.stage1.micro_batch_size, trial_masks=trial_masks, param_overrides=None,
    )
    if _passes_fidelity(new_task, direct_eval, cfg):
        dictionary.commit_trial_(new_task, trial_masks, param_overrides=None)
        return {
            "accepted": True,
            "mode": "direct_reuse",
            "num_pairs": len(batch),
            "affected_tasks": [new_task],
            "eval": {new_task: direct_eval},
        }

    # 2) Scoped joint RW optimization on ONLY involved shared slices (per-task immediate backward!)
    param_overrides: Dict[int, LayerParamOverride] = {
        ell: dictionary.layers[ell].make_param_override(sh_ids)
        for ell, (sh_ids, _pr_ids) in grouped.items()
    }
    affected_tasks = dictionary.affected_tasks_for_overrides(new_task, trial_masks, param_overrides)

    local_params: List[torch.nn.Parameter] = []
    for ov in param_overrides.values():
        local_params.extend([ov.r_sub, ov.b1_sub, ov.w_sub])
    optimizer = torch.optim.Adam(local_params, lr=cfg.stage1.lr_rw, weight_decay=0.0)

    use_amp = (cfg.stage1.precision == "bf16") and (device.type == "cuda")
    proj_w = base_bundle.visual_projection_weight.to(device=device, dtype=torch.float32)

    for _step in range(cfg.stage1.joint_rw_steps):
        optimizer.zero_grad(set_to_none=True)

        for s_task in affected_tasks:
            trn_px = caches[s_task]["train_pixels"]
            trn_tea = caches[s_task]["train_teacher_embeds"]
            n_trn = int(trn_px.shape[0])
            b_idx = rng.choice(n_trn, size=min(cfg.stage1.micro_batch_size, n_trn), replace=False)
            b_idx_t = torch.tensor(b_idx, dtype=torch.long)

            px_b = trn_px.index_select(0, b_idx_t).to(device=device, dtype=torch.float32)
            tea_b = trn_tea.index_select(0, b_idx_t).to(device=device, dtype=torch.float32)
            s_masks = trial_masks if s_task == new_task else None

            with dictionary.bind_to_vision_model(
                base_bundle.base_vision, s_task, trial_masks=s_masks, param_overrides=param_overrides
            ) as bound_vision:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = bound_vision(pixel_values=px_b)
                    pooled = unwrap_hf_pooled_tensor(out).float()
                    stu_b = F.normalize(F.linear(pooled, proj_w), p=2, dim=-1)
                    loss_s = (stu_b - tea_b).pow(2).sum(dim=-1).mean()
                # Immediate per-task backward frees `s_task`'s ViT forward graph right away!
                loss_s.backward()

        optimizer.step()

    # 3) Step 3 — Verify ALL affected experts on held-out validation split against ORIGINAL teachers
    eval_map: Dict[str, Dict[str, float]] = {}
    all_ok = True
    for s_task in affected_tasks:
        s_masks = trial_masks if s_task == new_task else None
        ev = evaluate_task_on_val_cache(
            base_bundle, dictionary, s_task, caches[s_task], device,
            batch_size=cfg.stage1.micro_batch_size, trial_masks=s_masks, param_overrides=param_overrides,
        )
        eval_map[s_task] = ev
        if not _passes_fidelity(s_task, ev, cfg):
            all_ok = False

    if all_ok:
        dictionary.commit_trial_(new_task, trial_masks, param_overrides=param_overrides)
        return {
            "accepted": True,
            "mode": "joint_rw",
            "num_pairs": len(batch),
            "affected_tasks": affected_tasks,
            "eval": eval_map,
        }

    return {
        "accepted": False,
        "mode": "rejected",
        "num_pairs": len(batch),
        "affected_tasks": affected_tasks,
        "eval": eval_map,
    }


@torch.no_grad()
def _measure_dict_vs_native_writeback(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    caches: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Verification #4: Measures discrepancy between dictionary-bound forward and physical CLIPMLP writeback."""
    results: Dict[str, Dict[str, float]] = {}
    for task in dictionary.registered_tasks:
        px = caches[task]["val_pixels"][:32].to(device=device, dtype=torch.float32)
        head_w = base_bundle.heads[task].to(device=device, dtype=torch.float32)

        with dictionary.bind_to_vision_model(base_bundle.base_vision, task) as bound_vision:
            dict_clf = UnifiedCLIPClassifier(
                bound_vision, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
            ).to(device)
            emb_dict = dict_clf.forward_image_embeds(px)

        wb_vision = deepcopy(base_bundle.base_vision).to(device).eval()
        dictionary.writeback_task_to_vision_model_(wb_vision, task)
        wb_clf = UnifiedCLIPClassifier(
            wb_vision, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
        ).to(device)
        emb_wb = wb_clf.forward_image_embeds(px)

        diff = emb_dict.double() - emb_wb.double()
        results[task] = {
            "max_abs_embed_diff": float(diff.abs().max().item()),
            "rel_l2_embed_diff": float(diff.norm().item()) / max(float(emb_wb.double().norm().item()), 1e-15),
        }
        del wb_clf, wb_vision
    return results


def run_train_progressive_dictionary(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Runs the 3-step progressive shared dictionary loop and records the 4 core verifications."""
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage1.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()

    tasks = list(cfg.stage1.task_order)
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Stage 1 requires a nonempty list of distinct tasks")
    if set(cfg.stage1.fidelity_mse_eps_by_task) - set(tasks):
        raise ValueError("Per-task fidelity tolerances must refer to tasks in the Stage 1 task order")
    for task in tasks:
        epsilon = _fidelity_tolerance(task, cfg)
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError(f"Nonnegative finite fidelity tolerance required for '{task}'")
    acc_drop = cfg.stage1.max_val_acc_drop
    if acc_drop is not None and (not math.isfinite(acc_drop) or not 0 <= acc_drop <= 1):
        raise ValueError("Accuracy-drop tolerance must be a fraction in [0, 1]")
    trial_budget = cfg.stage1.max_share_trials
    if cfg.stage1.share_batch_size < 1 or (trial_budget is not None and trial_budget < 0):
        raise ValueError("Stage 1 requires a positive share batch size and a nonnegative trial budget")

    base_bundle = load_frozen_base_bundle(cfg, tasks=tasks, device=device)
    for p in base_bundle.base_vision.parameters():
        p.requires_grad_(False)
    base_bundle.base_vision.eval()

    caches: Dict[str, Dict[str, Any]] = {
        t: build_or_load_teacher_cache(cfg, t, base_bundle, device) for t in tasks
    }

    first_task = tasks[0]
    first_expert = load_trained_vision_checkpoint(
        cfg.resolve_expert_ckpt(first_task),
        base_vision_template=base_bundle.base_vision,
        cache_dir=cfg.registry.cache_dir,
        device=device,
    )
    dictionary = ProgressiveSharedDictionary.from_first_expert(
        first_expert, first_task, native_width=int(base_bundle.base_vision.config.intermediate_size), device=device
    )
    del first_expert
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    first_entry_eval = evaluate_task_on_val_cache(
        base_bundle, dictionary, first_task, caches[first_task], device, cfg.stage1.micro_batch_size
    )
    _validate_entry(first_task, first_entry_eval, cfg)
    capacity_curve: List[Dict[str, Any]] = [
        {
            "event": f"init_{first_task}",
            "total_active_primitives": dictionary.total_active_primitives(),
            "per_layer": dictionary.per_layer_active_capacities(),
        }
    ]
    entry_feature_errors: Dict[str, Dict[str, float]] = {first_task: first_entry_eval}
    raw_primitives = dictionary.total_active_primitives()
    total_trials = 0
    compression_curve: List[Dict[str, Any]] = []

    def record_compression(task: str, event: str, active: int) -> None:
        compression_curve.append({
            "task": task,
            "event": event,
            "trial": total_trials,
            "elapsed_seconds": time.time() - t_start,
            "raw_primitives": raw_primitives,
            "referenced_primitives": active,
            "compression_rate": 1.0 - active / raw_primitives,
        })

    record_compression(first_task, "entry", raw_primitives)
    phase_logs: List[Dict[str, Any]] = [
        {
            "phase_idx": 0,
            "task": first_task,
            "entry_eval": first_entry_eval,
            "per_layer_active_capacities": dictionary.per_layer_active_capacities(),
        }
    ]

    rng = np.random.default_rng(cfg.stage1.seed + 999)

    for phase_idx, new_task in enumerate(tasks[1:], start=1):
        expert_vision = load_trained_vision_checkpoint(
            cfg.resolve_expert_ckpt(new_task),
            base_vision_template=base_bundle.base_vision,
            cache_dir=cfg.registry.cache_dir,
            device=device,
        )
        # Step 1: Append complete native RW primitives of `new_task`
        new_ranges = dictionary.append_expert_(expert_vision, new_task)
        raw_primitives += sum(high - low for low, high in new_ranges)
        active_primitives = dictionary.total_active_primitives()
        del expert_vision
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        entry_eval = evaluate_task_on_val_cache(
            base_bundle, dictionary, new_task, caches[new_task], device, cfg.stage1.micro_batch_size
        )
        _validate_entry(new_task, entry_eval, cfg)
        entry_feature_errors[new_task] = entry_eval
        record_compression(new_task, "entry", active_primitives)
        print(f"[stage1] Phase {phase_idx} '{new_task}' entry: raw={raw_primitives} active={active_primitives} val_mse={entry_eval['val_mse']:.6f} val_acc={entry_eval['student_val_acc']:.5f} elapsed={time.time() - t_start:.1f}s", flush=True)
        capacity_curve.append(
            {
                "event": f"entry_{new_task}_before_sharing",
                "total_active_primitives": dictionary.total_active_primitives(),
                "per_layer": dictionary.per_layer_active_capacities(),
            }
        )

        # A failed group is split down to singleton trials as the compute budget permits.
        # Each failed singleton advances that source to another target on the next sweep.
        accepted_counts = {"direct_reuse": 0, "joint_rw": 0}
        rejected_singleton_trials = 0
        num_trials = 0
        refresh_count = 0
        rejected_triplets: Set[Tuple[int, int, int]] = set()
        stop_reason = "trial_budget_reached"
        bsz = cfg.stage1.share_batch_size

        while trial_budget is None or num_trials < trial_budget:
            candidates = collect_sharing_candidates(
                base_bundle, dictionary, caches, new_task, new_ranges, cfg, device,
                rejected_triplets=rejected_triplets,
            )
            refresh_count += 1
            if not candidates:
                stop_reason = "ranked_alternatives_exhausted"
                break

            # Try candidates sharing a target together when they fall in the same trial batch.
            by_target: Dict[Tuple[int, int], List[CandidateSharePair]] = {}
            for candidate in candidates:
                by_target.setdefault((candidate.layer_idx, candidate.i_shared), []).append(candidate)
            ordered = [candidate for group in by_target.values() for candidate in group]
            pending = [ordered[start:start + bsz] for start in range(0, len(ordered), bsz)][::-1]

            while pending and (trial_budget is None or num_trials < trial_budget):
                batch = pending.pop()
                res = _try_share_batch(batch, new_task, base_bundle, dictionary, caches, cfg, device, rng)
                num_trials += 1
                total_trials += 1
                if res["accepted"]:
                    active_primitives = dictionary.total_active_primitives()
                    accepted_counts[res["mode"]] += res["num_pairs"]
                    # A new feasible state may make previously rejected replacements viable.
                    rejected_triplets.clear()
                    capacity_curve.append(
                        {
                            "event": f"share_{new_task}_trial_{num_trials}_{res['mode']}",
                            "total_active_primitives": dictionary.total_active_primitives(),
                            "per_layer": dictionary.per_layer_active_capacities(),
                        }
                    )
                elif len(batch) > 1:
                    mid = len(batch) // 2
                    pending.extend([batch[mid:], batch[:mid]])
                else:
                    candidate = batch[0]
                    rejected_triplets.add((candidate.layer_idx, candidate.i_shared, candidate.j_private))
                    rejected_singleton_trials += 1
                record_compression(new_task, res["mode"], active_primitives)
                if num_trials % 5 == 0 or res["accepted"]:
                    comp = 1.0 - active_primitives / max(raw_primitives, 1)
                    print(f"[stage1][{new_task}] trial={num_trials} refresh={refresh_count} batch={len(batch)} mode={res['mode']} accepted={res['accepted']} active={active_primitives}/{raw_primitives} comp={comp*100:.2f}% pending={len(pending)} elapsed={time.time() - t_start:.1f}s", flush=True)

        pruned_counts = dictionary.prune_all_unreferenced_slots_()
        record_compression(new_task, "phase_end", dictionary.total_active_primitives())
        capacity_curve.append(
            {
                "event": f"end_{new_task}_after_pruning_replaced_slots",
                "total_active_primitives": dictionary.total_active_primitives(),
                "per_layer": dictionary.per_layer_active_capacities(),
            }
        )

        post_phase_eval = {
            t: evaluate_task_on_val_cache(
                base_bundle, dictionary, t, caches[t], device, cfg.stage1.micro_batch_size
            )
            for t in dictionary.registered_tasks
        }
        print(f"[stage1] Phase {phase_idx} '{new_task}' END: stop={stop_reason} trials={num_trials} direct={accepted_counts['direct_reuse']} joint_rw={accepted_counts['joint_rw']} rejected={rejected_singleton_trials} active={dictionary.total_active_primitives()}/{raw_primitives} elapsed={time.time() - t_start:.1f}s", flush=True)
        phase_logs.append(
            {
                "phase_idx": phase_idx,
                "task": new_task,
                "entry_eval": entry_eval,
                "candidate_refreshes": refresh_count,
                "accepted_direct_reuse_pairs": accepted_counts["direct_reuse"],
                "accepted_joint_rw_pairs": accepted_counts["joint_rw"],
                "rejected_singleton_trials": rejected_singleton_trials,
                "remaining_private_primitives": sum(
                    (high - low) for low, high in new_ranges
                ) - sum(accepted_counts.values()),
                "sharing_stop_reason": stop_reason,
                "pruned_replaced_temp_slots": pruned_counts,
                "post_phase_val_eval": post_phase_eval,
                "per_layer_active_capacities": dictionary.per_layer_active_capacities(),
                "num_trials_run": num_trials,
            }
        )

    final_val_eval = {
        t: evaluate_task_on_val_cache(
            base_bundle, dictionary, t, caches[t], device, cfg.stage1.micro_batch_size
        )
        for t in dictionary.registered_tasks
    }
    wb_discrepancy = _measure_dict_vs_native_writeback(base_bundle, dictionary, caches, device)

    wall_sec = round(time.time() - t_start, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    order_tag = "_".join(tasks)
    ckpt_out = cfg.checkpoints_path / f"shared_dictionary_{order_tag}.pt"
    latest_ckpt = cfg.checkpoints_path / "shared_dictionary_latest.pt"

    four_core_verifications = {
        "1_entry_before_vs_after_feature_error": entry_feature_errors,
        "2_dictionary_capacity_growth_curve": capacity_curve,
        "3_val_accuracy_before_vs_after_sharing": {
            t: {
                "initial_original_expert_val_acc": final_val_eval[t]["teacher_val_acc"],
                "post_sharing_dictionary_val_acc": final_val_eval[t]["student_val_acc"],
                "val_acc_drop": final_val_eval[t]["val_acc_drop"],
                "post_sharing_val_sq_l2": final_val_eval[t]["val_mse"],
            }
            for t in dictionary.registered_tasks
        },
        "4_dict_assembly_vs_native_mlp_writeback_error": wb_discrepancy,
    }

    summary = {
        "task_order": tasks,
        "dictionary_checkpoint": str(ckpt_out),
        "wall_time_sec": wall_sec,
        "peak_gpu_vram_mb": peak_vram_mb,
        "fidelity_squared_l2_tolerance_by_task": {task: _fidelity_tolerance(task, cfg) for task in tasks},
        "optional_validation_accuracy_drop_tolerance": cfg.stage1.max_val_acc_drop,
        "share_trial_budget_per_incoming_expert": trial_budget,
        "four_core_verifications": four_core_verifications,
        "reuse_summary": dictionary.cross_task_reuse_summary(),
        "phases": phase_logs,
        "compression_over_trials_and_time": compression_curve,
    }
    dictionary.save_checkpoint(ckpt_out, extra_info={"wall_time_sec": wall_sec, "peak_gpu_vram_mb": peak_vram_mb})
    dictionary.save_checkpoint(latest_ckpt, extra_info={"wall_time_sec": wall_sec, "peak_gpu_vram_mb": peak_vram_mb})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if compression_curve:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
            trials = [r["trial"] for r in compression_curve]
            active_l = [r["referenced_primitives"] for r in compression_curve]
            raw_l = [r["raw_primitives"] for r in compression_curve]
            comp_l = [r["compression_rate"] * 100.0 for r in compression_curve]
            ax1.plot(trials, active_l, "-", label="Active Shared Primitives")
            ax1.plot(trials, raw_l, "--", color="#7f7f7f", label="Unshared Total")
            ax1.set_xlabel("Trial"); ax1.set_ylabel("Primitives"); ax1.set_title("Stage 1: Dictionary Capacity vs Trials")
            ax1.legend(); ax1.grid(True, alpha=0.3)

            ax2.plot(trials, comp_l, "-", color="#2ca02c", label="Compression Rate (%)")
            ax2.set_xlabel("Trial"); ax2.set_ylabel("Compression (%)"); ax2.set_title("Stage 1: Compression Rate vs Trials")
            ax2.legend(); ax2.grid(True, alpha=0.3)
            fig.tight_layout()
            cfg.reports_path.mkdir(parents=True, exist_ok=True)
            fig_p = cfg.reports_path / "stage1_compression_curve.png"
            fig.savefig(fig_p, dpi=180)
            plt.close(fig)
            summary["compression_curve_figure"] = str(fig_p)
    except Exception as exc:
        print(f"[stage1] Plot warning: {exc}", flush=True)
    atomic_write_json(cfg.reports_path / f"stage1_train_{order_tag}.json", summary)
    return summary
