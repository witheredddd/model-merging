"""Stage 2 Progressive Primitive Merging: Teacher Caches & Shared Native RW Dictionary (`stage2_shared_dictionary/progressive_merging.py`).

Implements 8-task zero-step `direct_reuse` with 1-to-1 primary batching and 30-reject early stopping
(plus optional scoped `joint_rw` fallback), using disjoint Stage-1 train/val splits when
`cache_split_source == "stage1_split"`.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPVisionConfig, CLIPVisionModel

from core.config import ProjectConfig, build_expert_specs
from core.datasets import (
    ProcessorEvalDataset,
    load_resisc45_raw_samples,
    load_task_splits,
    make_train_val_indices,
)
from core.architecture import (
    FrozenBaseBundle,
    UnifiedCLIPClassifier,
    atomic_torch_save,
    atomic_write_json,
    check_non_mlp_identical_to_base,
    compute_functional_distance_stats,
    configure_precision,
    load_frozen_base_bundle,
    load_trained_vision_checkpoint,
    stream_mlp_inputs,
    unwrap_hf_pooled_tensor,
)
from .rw_dictionary import LayerParamOverride, ProgressiveSharedDictionary


@dataclass
class CandidateSharePair:
    """Ranked private-to-existing primitive match `(j_private -> i_shared)` at `layer_idx`."""

    rel_dist: float
    func_cos: float
    layer_idx: int
    i_shared: int
    j_private: int


def fidelity_tolerance_for_task(task: str, cfg: ProjectConfig) -> float:
    return float(cfg.shared_dict.fidelity_mse_eps_by_task.get(task, cfg.shared_dict.fidelity_mse_eps))


def passes_fidelity(task: str, metrics: Dict[str, float], cfg: ProjectConfig) -> bool:
    max_drop = cfg.shared_dict.max_val_acc_drop
    return (
        float(metrics["val_mse"]) <= fidelity_tolerance_for_task(task, cfg)
        and (max_drop is None or float(metrics["val_acc_drop"]) <= float(max_drop))
    )


# --- 1. Version-Safe 8-Expert Visual Feature Cache Builder (Train/Val Disjoint) ---

def _resolve_disjoint_cache_indices(
    task: str,
    train_ds_len: int,
    cfg: ProjectConfig,
    *,
    split_source: str,
    seed: int,
) -> Tuple[List[int], Optional[List[int]], str]:
    """Returns `(train_cache_indices, val_cache_indices_or_None_for_resisc_official, provenance_note)`.

    - `stage1_split`: Uses the exact Stage-1 stratified split file (creating it deterministically if needed)
      so `val_pixels` come strictly from held-out `val_indices` (0% overlap with Stage-1 expert training!).
    - `legacy_rng`: Reproduces the historical `seed + sum(ord(c)) + 101` single-pool draw from `train_ds`.
    """
    n_tr = int(cfg.shared_dict.train_cache_images)
    n_va = int(cfg.shared_dict.val_cache_images)
    rng = np.random.default_rng(int(seed) + sum(ord(c) for c in task) + 101)

    if split_source == "legacy_rng":
        idx = rng.choice(train_ds_len, min(n_tr + n_va, train_ds_len), replace=False)
        n_tr_eff = min(n_tr, len(idx) - 1)
        return idx[:n_tr_eff].tolist(), idx[n_tr_eff:].tolist(), "legacy_rng_from_full_train_ds"

    if split_source != "stage1_split":
        raise ValueError(f"Unknown cache_split_source='{split_source}'")

    # On RESISC45, official `val` split (6,300 images) is already separate from official `train` (18,900 images)
    if task == "resisc45" and (Path(cfg.local_datasets_root) / "resisc45" / "NWPU-RESISC45").exists():
        tr_pick = rng.choice(train_ds_len, min(n_tr, train_ds_len), replace=False).tolist()
        return tr_pick, None, "resisc45_official_train_and_official_val"

    # Load existing Stage-1 split JSON if present; otherwise compute deterministic indices
    spec = build_expert_specs("unified_e2", seed=seed)[task]
    split_json = cfg.splits_path / f"{task}_{spec.split_mode}_seed{seed}.json"
    if split_json.exists():
        sp_data = json.loads(split_json.read_text(encoding="utf-8"))
        avail_trn = list(sp_data["train_indices"])
        avail_val = list(sp_data["val_indices"])
        prov = f"loaded_{split_json.name}"
    else:
        # Fallback unstratified disjoint partition if labels aren't pre-saved yet
        target_val = spec.val_count if spec.val_count is not None else max(int(round(train_ds_len * spec.val_ratio)), 1)
        sp_rng = np.random.default_rng(int(seed) + sum(ord(c) for c in task))
        perm = sp_rng.permutation(train_ds_len).tolist()
        avail_val = perm[:target_val]
        avail_trn = perm[target_val:]
        prov = "carved_disjoint_train_val_fallback"

    tr_pick = rng.choice(avail_trn, min(n_tr, len(avail_trn)), replace=False).tolist()
    va_pick = rng.choice(avail_val, min(n_va, len(avail_val)), replace=False).tolist()
    return tr_pick, va_pick, prov


@torch.no_grad()
def build_or_load_8task_teacher_caches(
    cfg: ProjectConfig,
    bundle: FrozenBaseBundle,
    device: torch.device,
    *,
    tasks: Optional[Sequence[str]] = None,
    version_tag: Optional[str] = None,
    split_source: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Builds or loads cached 512-d L2-normalized teacher visual embeddings `f_t(x)` for all 8 experts."""
    target_tasks = tuple(tasks) if tasks else tuple(cfg.shared_dict.task_order)
    eff_source = split_source or cfg.shared_dict.cache_split_source
    cache_dir = cfg.teacher_caches_dir(version_tag)
    cache_dir.mkdir(parents=True, exist_ok=True)

    n_probe = int(cfg.shared_dict.probe_images_per_task)
    seed = int(cfg.shared_dict.seed)
    caches: Dict[str, Dict[str, Any]] = {}

    for task in target_tasks:
        ckpt_p = cfg.resolve_expert_ckpt(task, version_tag=version_tag)
        cfile = cache_dir / f"{task}_teacher_cache.pt"

        if not overwrite and cfile.exists():
            obj = torch.load(cfile, map_location="cpu", weights_only=False)
            meta = obj.get("meta", {})
            # Accept existing cache if expert checkpoint matches (backward-compatible with baseline caches)
            same_ckpt = (obj.get("expert_ckpt") == str(ckpt_p)) or (meta.get("expert_ckpt") == str(ckpt_p))
            same_src = (meta.get("split_source", "legacy_rng") == eff_source) or (version_tag is None and eff_source == "legacy_rng")
            if same_ckpt and same_src:
                caches[task] = obj
                print(
                    f"[stage2-cache] Loaded '{task}' ({obj['train_pixels'].shape[0]} tr / "
                    f"{obj['val_pixels'].shape[0]} va, val_acc={obj['val_teacher_acc']:.5f})",
                    flush=True,
                )
                continue

        t0 = time.time()
        train_ds, _test_unused, _ = load_task_splits(task, cfg, bundle.image_processor)
        tr_idx, va_idx, prov = _resolve_disjoint_cache_indices(
            task, len(train_ds), cfg, split_source=eff_source, seed=seed
        )

        tr_px = torch.stack([train_ds[int(i)][0] for i in tr_idx], dim=0).float()
        tr_lb = torch.tensor([int(train_ds[int(i)][1]) for i in tr_idx], dtype=torch.long)

        if va_idx is None:
            # RESISC45 official validation split
            va_samples, _ = load_resisc45_raw_samples(Path(cfg.local_datasets_root), "val")
            va_ds = ProcessorEvalDataset(va_samples, bundle.image_processor, is_path_samples=True)
            rng_v = np.random.default_rng(seed + sum(ord(c) for c in task) + 202)
            va_pick = rng_v.choice(len(va_ds), min(int(cfg.shared_dict.val_cache_images), len(va_ds)), replace=False).tolist()
            va_px = torch.stack([va_ds[int(i)][0] for i in va_pick], dim=0).float()
            va_lb = torch.tensor([int(va_ds[int(i)][1]) for i in va_pick], dtype=torch.long)
        else:
            va_px = torch.stack([train_ds[int(i)][0] for i in va_idx], dim=0).float()
            va_lb = torch.tensor([int(train_ds[int(i)][1]) for i in va_idx], dtype=torch.long)

        ev = load_trained_vision_checkpoint(
            ckpt_p, base_vision_template=bundle.base_vision, cache_dir=cfg.cache_dir, device=device
        ).float().eval()
        non_mlp_chk = check_non_mlp_identical_to_base(ev, bundle.base_vision)
        if not non_mlp_chk["all_non_mlp_bit_identical"]:
            raise ValueError(f"Expert '{task}' ({ckpt_p}) modified non-MLP tensors: {non_mlp_chk}")

        clf = UnifiedCLIPClassifier(
            ev, bundle.visual_projection_weight, bundle.heads[task], logit_scale=bundle.logit_scale
        ).to(device).eval()

        def _embed_and_acc(px_all: torch.Tensor, lb_all: torch.Tensor) -> Tuple[torch.Tensor, float]:
            embs = []
            corr = 0
            for s in range(0, len(px_all), 64):
                x = px_all[s : s + 64].to(device=device, dtype=torch.float32)
                e = clf.forward_image_embeds(x)
                embs.append(e.cpu())
                lg = clf.logit_scale * F.linear(e, clf.zeroshot_head_weight)
                corr += int((lg.argmax(dim=-1).cpu() == lb_all[s : s + 64]).sum().item())
            return torch.cat(embs, dim=0).contiguous(), float(corr / max(len(lb_all), 1))

        tr_emb, tr_acc = _embed_and_acc(tr_px, tr_lb)
        va_emb, va_acc = _embed_and_acc(va_px, va_lb)

        obj: Dict[str, Any] = {
            "meta": {
                "task": task,
                "expert_ckpt": str(ckpt_p),
                "split_source": eff_source,
                "provenance": prov,
                "train_n": int(len(tr_px)),
                "val_n": int(len(va_px)),
                "probe_n": min(n_probe, len(tr_px)),
                "seed": seed,
            },
            "task": task,
            "expert_ckpt": str(ckpt_p),
            "non_mlp_audit": non_mlp_chk,
            "train_pixels": tr_px,
            "train_labels": tr_lb,
            "train_teacher_embeds": tr_emb,
            "train_teacher_acc": round(tr_acc, 6),
            "val_pixels": va_px,
            "val_labels": va_lb,
            "val_teacher_embeds": va_emb,
            "val_teacher_acc": round(va_acc, 6),
            "probe_pixels": tr_px[: min(n_probe, len(tr_px))].clone(),
        }
        atomic_torch_save(cfile, obj)
        caches[task] = obj
        print(
            f"[stage2-cache] Built '{task}' ({time.time() - t0:.1f}s, {prov}) | "
            f"tr={len(tr_px)} (acc={tr_acc:.4f}) va={len(va_px)} (acc={va_acc:.4f})",
            flush=True,
        )
        del clf, ev
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return caches


# --- 2. Functional Candidate Proposal, Trial Evaluation & Writeback Parity Audit ---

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
    """Evaluates dictionary-reconstructed expert on `val_cache` strictly against original teacher `f_t(x)`."""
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
        ).to(device).eval()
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


@torch.no_grad()
def collect_sharing_candidates(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    caches: Dict[str, Dict[str, Any]],
    new_task: str,
    new_ranges: Sequence[Tuple[int, int]],
    cfg: ProjectConfig,
    device: torch.device,
    rejected_triplets: Optional[Set[Tuple[int, int, int]]] = None,
) -> List[CandidateSharePair]:
    """Proposes lowest functional-distance untried `(j_private -> i_shared)` replacements across all 12 layers."""
    rejected_by_layer: Dict[int, Dict[int, List[int]]] = {}
    for ell, target, source in rejected_triplets or ():
        rejected_by_layer.setdefault(ell, {}).setdefault(source, []).append(target)

    per_layer_tokens: List[List[torch.Tensor]] = [[] for _ in dictionary.layers]
    bsz = int(cfg.shared_dict.micro_batch_size)

    for t in dictionary.registered_tasks:
        probe_px = caches[t]["probe_pixels"].to(device=device, dtype=torch.float32)
        with dictionary.bind_to_vision_model(base_bundle.base_vision, t) as bound_vision:
            for i0 in range(0, int(probe_px.shape[0]), bsz):
                stream_mlp_inputs(
                    bound_vision,
                    probe_px[i0 : i0 + bsz],
                    lambda ell, h: per_layer_tokens[ell].append(h.reshape(-1, h.shape[-1]).float().cpu()),
                )

    rng = np.random.default_rng(int(cfg.shared_dict.seed) + 101)
    all_candidates: List[CandidateSharePair] = []
    new_tid = dictionary.registered_tasks.index(new_task)
    max_tok = int(cfg.shared_dict.max_probe_tokens)

    for ell, layer in enumerate(dictionary.layers):
        h_cat = torch.cat(per_layer_tokens[ell], dim=0)
        if int(h_cat.shape[0]) > max_tok:
            sel = rng.choice(int(h_cat.shape[0]), size=max_tok, replace=False)
            h_cat = h_cat[torch.tensor(sel, dtype=torch.long)]
        h_probe = h_cat.to(device=device, dtype=torch.float32)

        old_cap, new_cap = new_ranges[ell]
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

        for chunk in source_ids.split(512):
            stats = compute_functional_distance_stats(
                h_probe=h_probe,
                r_left=r_left,
                b1_left=b1_left,
                w_left=w_left,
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
            for source, row, dist_val, cos_val in zip(
                sources, best_rows.tolist(), best_distances.tolist(), cosines.tolist()
            ):
                if math.isfinite(dist_val):
                    all_candidates.append(CandidateSharePair(dist_val, cos_val, ell, existing_cpu[row], source))

    all_candidates.sort(key=lambda c: c.rel_dist)
    return all_candidates


def order_candidates_1to1_first(candidates: Sequence[CandidateSharePair]) -> List[CandidateSharePair]:
    """Places the single lowest-distance match per `(layer_idx, i_shared)` first, deferring target collisions.

    Prevents a high-distance secondary collision on the same shared primitive from polluting an early
    64-pair batch and forcing unnecessary binary splits.
    """
    seen_targets: Set[Tuple[int, int]] = set()
    primary: List[CandidateSharePair] = []
    secondary: List[CandidateSharePair] = []
    for cand in candidates:
        key = (cand.layer_idx, cand.i_shared)
        if key not in seen_targets:
            seen_targets.add(key)
            primary.append(cand)
        else:
            secondary.append(cand)
    return primary + secondary


def _try_share_batch(
    batch: Sequence[CandidateSharePair],
    new_task: str,
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    caches: Dict[str, Dict[str, Any]],
    cfg: ProjectConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Tests 0-step `direct_reuse` first (0.0 drift on older experts); optionally tries `joint_rw` if configured."""
    grouped: Dict[int, Tuple[List[int], List[int]]] = {}
    for item in batch:
        sh_l, pr_l = grouped.setdefault(item.layer_idx, ([], []))
        sh_l.append(item.i_shared)
        pr_l.append(item.j_private)

    trial_masks: Dict[int, torch.Tensor] = {
        ell: dictionary.layers[ell].build_trial_mask_row(new_task, sorted(set(sh_ids)), pr_ids)
        for ell, (sh_ids, pr_ids) in grouped.items()
    }

    # 1. Zero-step direct reuse (default for 8-task: zero mutation of existing RW parameters!)
    direct_eval = evaluate_task_on_val_cache(
        base_bundle,
        dictionary,
        new_task,
        caches[new_task],
        device,
        batch_size=cfg.shared_dict.micro_batch_size,
        trial_masks=trial_masks,
        param_overrides=None,
    )
    if passes_fidelity(new_task, direct_eval, cfg):
        dictionary.commit_trial_(new_task, trial_masks, param_overrides=None)
        return {"accepted": True, "mode": "direct_reuse", "num_pairs": len(batch), "eval": {new_task: direct_eval}}

    if int(cfg.shared_dict.joint_rw_steps) <= 0:
        return {"accepted": False, "mode": "rejected", "num_pairs": len(batch), "eval": {new_task: direct_eval}}

    # 2. Optional scoped joint_rw fine-tuning on ONLY involved shared primitives across affected tasks
    param_overrides: Dict[int, LayerParamOverride] = {
        ell: dictionary.layers[ell].make_param_override(sh_ids)
        for ell, (sh_ids, _pr_ids) in grouped.items()
    }
    affected_tasks = dictionary.affected_tasks_for_overrides(new_task, trial_masks, param_overrides)
    local_params = [p for ov in param_overrides.values() for p in (ov.r_sub, ov.b1_sub, ov.w_sub)]
    optimizer = torch.optim.Adam(local_params, lr=cfg.shared_dict.lr_rw, weight_decay=0.0)
    use_amp = (cfg.shared_dict.precision == "bf16") and (device.type == "cuda")
    proj_w = base_bundle.visual_projection_weight.to(device=device, dtype=torch.float32)

    for _step in range(int(cfg.shared_dict.joint_rw_steps)):
        optimizer.zero_grad(set_to_none=True)
        for s_task in affected_tasks:
            trn_px = caches[s_task]["train_pixels"]
            trn_tea = caches[s_task]["train_teacher_embeds"]
            b_idx = torch.tensor(
                rng.choice(len(trn_px), size=min(cfg.shared_dict.micro_batch_size, len(trn_px)), replace=False),
                dtype=torch.long,
            )
            px_b = trn_px.index_select(0, b_idx).to(device=device, dtype=torch.float32)
            tea_b = trn_tea.index_select(0, b_idx).to(device=device, dtype=torch.float32)
            s_masks = trial_masks if s_task == new_task else None
            with dictionary.bind_to_vision_model(
                base_bundle.base_vision, s_task, trial_masks=s_masks, param_overrides=param_overrides
            ) as bound_vis:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pooled = unwrap_hf_pooled_tensor(bound_vis(pixel_values=px_b)).float()
                    stu_b = F.normalize(F.linear(pooled, proj_w), p=2, dim=-1)
                    loss_s = (stu_b - tea_b).pow(2).sum(dim=-1).mean()
                loss_s.backward()
        optimizer.step()

    eval_map: Dict[str, Dict[str, float]] = {}
    all_ok = True
    for s_task in affected_tasks:
        ev = evaluate_task_on_val_cache(
            base_bundle,
            dictionary,
            s_task,
            caches[s_task],
            device,
            batch_size=cfg.shared_dict.micro_batch_size,
            trial_masks=(trial_masks if s_task == new_task else None),
            param_overrides=param_overrides,
        )
        eval_map[s_task] = ev
        if not passes_fidelity(s_task, ev, cfg):
            all_ok = False

    if all_ok:
        dictionary.commit_trial_(new_task, trial_masks, param_overrides=param_overrides)
        return {"accepted": True, "mode": "joint_rw", "num_pairs": len(batch), "eval": eval_map}
    return {"accepted": False, "mode": "rejected", "num_pairs": len(batch), "eval": eval_map}


@torch.no_grad()
def measure_dict_vs_native_writeback(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    caches: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Measures numerical discrepancy between dictionary-bound forward and physical `CLIPMLP` writeback."""
    results: Dict[str, Dict[str, float]] = {}
    for task in dictionary.registered_tasks:
        px = caches[task]["val_pixels"][:32].to(device=device, dtype=torch.float32)
        head_w = base_bundle.heads[task].to(device=device, dtype=torch.float32)

        with dictionary.bind_to_vision_model(base_bundle.base_vision, task) as bound_vision:
            dict_clf = UnifiedCLIPClassifier(
                bound_vision, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
            ).to(device).eval()
            emb_dict = dict_clf.forward_image_embeds(px)

        wb_vision = deepcopy(base_bundle.base_vision).to(device).eval()
        dictionary.writeback_task_to_vision_model_(wb_vision, task)
        wb_clf = UnifiedCLIPClassifier(
            wb_vision, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
        ).to(device).eval()
        emb_wb = wb_clf.forward_image_embeds(px)

        diff = emb_dict.double() - emb_wb.double()
        results[task] = {
            "max_abs_embed_diff": float(diff.abs().max().item()),
            "rel_l2_embed_diff": float(diff.norm().item()) / max(float(emb_wb.double().norm().item()), 1e-15),
        }
        del wb_clf, wb_vision
    return results


# --- 3. Main Progressive 8-Task Shared Dictionary Pipeline ---

def build_progressive_shared_dictionary(
    cfg: ProjectConfig,
    *,
    version_tag: Optional[str] = None,
    split_source: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Builds the 8-task Progressive Shared Native RW Dictionary (`294,912 -> ~271,725` primitives)."""
    eff_version = version_tag if version_tag is not None else cfg.expert_version
    ckpt_out = cfg.shared_dictionary_path(eff_version)
    tag_suffix = f"_{eff_version}" if eff_version else ""
    rep_out = cfg.reports_path / f"stage2_shared_dictionary_8tasks{tag_suffix}_report.json"

    if not overwrite and ckpt_out.exists() and rep_out.exists():
        print(f"[stage2-dict] Reusing existing {ckpt_out.name} (pass --overwrite to rebuild)", flush=True)
        return json.loads(rep_out.read_text(encoding="utf-8"))

    t_start = time.time()
    configure_precision(disable_tf32=cfg.disable_tf32, seed=cfg.shared_dict.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = tuple(cfg.shared_dict.task_order)

    bundle = load_frozen_base_bundle(cfg, tasks=tasks, device=device)
    bundle.base_vision.eval().requires_grad_(False)
    caches = build_or_load_8task_teacher_caches(
        cfg, bundle, device, tasks=tasks, version_tag=eff_version, split_source=split_source, overwrite=False
    )

    dictionary: Optional[ProgressiveSharedDictionary] = None
    raw_primitives = 0
    phase_logs: List[Dict[str, Any]] = []
    entry_feature_errors: Dict[str, Dict[str, Any]] = {}
    rng = np.random.default_rng(int(cfg.shared_dict.seed) + 999)

    bsz = int(cfg.shared_dict.share_batch_size)
    max_trials = int(cfg.shared_dict.max_share_trials)
    max_consec_rej = int(cfg.shared_dict.early_stop_consecutive_rejects)

    for new_task in tasks:
        p_t0 = time.time()
        ckpt_p = cfg.resolve_expert_ckpt(new_task, version_tag=eff_version)
        ev = load_trained_vision_checkpoint(
            ckpt_p, base_vision_template=bundle.base_vision, cache_dir=cfg.cache_dir, device=device
        )
        if dictionary is None:
            dictionary = ProgressiveSharedDictionary.from_first_expert(
                ev, new_task, native_width=int(bundle.base_vision.config.intermediate_size), device=device
            )
            new_ranges = [(0, int(bundle.base_vision.config.intermediate_size)) for _ in range(len(dictionary.layers))]
            raw_primitives = dictionary.total_active_primitives()
        else:
            new_ranges = dictionary.append_expert_(ev, new_task)
            raw_primitives += sum(hi - lo for lo, hi in new_ranges)
        del ev
        if device.type == "cuda":
            torch.cuda.empty_cache()

        entry_eval = evaluate_task_on_val_cache(
            bundle, dictionary, new_task, caches[new_task], device, cfg.shared_dict.micro_batch_size
        )
        entry_eval["within_fidelity_eps"] = passes_fidelity(new_task, entry_eval, cfg)
        entry_feature_errors[new_task] = entry_eval
        print(
            f"[stage2-dict] Entry '{new_task}': raw={raw_primitives} active={dictionary.total_active_primitives()} "
            f"val_mse={entry_eval['val_mse']:.3e} val_acc={entry_eval['student_val_acc']:.5f}",
            flush=True,
        )

        if len(dictionary.registered_tasks) == 1:
            phase_logs.append({
                "task": new_task,
                "expert_ckpt": str(ckpt_p),
                "entry_eval": entry_eval,
                "accepted_direct_reuse_pairs": 0,
                "accepted_joint_rw_pairs": 0,
                "elapsed_s": round(time.time() - p_t0, 2),
            })
            continue

        accepted_counts = {"direct_reuse": 0, "joint_rw": 0}
        rejected_single = 0
        consec_reject = 0
        num_trials = 0
        rejected_triplets: Set[Tuple[int, int, int]] = set()
        stop_reason = "trial_budget_reached"

        while num_trials < max_trials:
            candidates = collect_sharing_candidates(
                bundle, dictionary, caches, new_task, new_ranges, cfg, device, rejected_triplets=rejected_triplets
            )
            if not candidates:
                stop_reason = "ranked_alternatives_exhausted"
                break

            ordered = order_candidates_1to1_first(candidates)
            pending = [ordered[s : s + bsz] for s in range(0, len(ordered), bsz)][::-1]

            early_stop = False
            while pending and num_trials < max_trials:
                batch = pending.pop()
                res = _try_share_batch(batch, new_task, bundle, dictionary, caches, cfg, device, rng)
                num_trials += 1
                if res["accepted"]:
                    accepted_counts[res["mode"]] += int(res["num_pairs"])
                    rejected_triplets.clear()
                    consec_reject = 0
                elif len(batch) > 1:
                    mid = len(batch) // 2
                    pending.extend([batch[mid:], batch[:mid]])
                else:
                    c0 = batch[0]
                    rejected_triplets.add((c0.layer_idx, c0.i_shared, c0.j_private))
                    rejected_single += 1
                    consec_reject += 1
                    if max_consec_rej > 0 and consec_reject >= max_consec_rej:
                        stop_reason = f"early_stop_{max_consec_rej}_consecutive_rejects"
                        early_stop = True
                        break
            if early_stop:
                break

        pruned = dictionary.prune_all_unreferenced_slots_()
        print(
            f"[stage2-dict] DONE '{new_task}' ({time.time() - p_t0:.1f}s): stop={stop_reason} trials={num_trials} "
            f"direct={accepted_counts['direct_reuse']} joint_rw={accepted_counts['joint_rw']} "
            f"rejected={rejected_single} active={dictionary.total_active_primitives()}/{raw_primitives}",
            flush=True,
        )
        phase_logs.append({
            "task": new_task,
            "expert_ckpt": str(ckpt_p),
            "entry_eval": entry_eval,
            "num_trials_run": num_trials,
            "accepted_direct_reuse_pairs": accepted_counts["direct_reuse"],
            "accepted_joint_rw_pairs": accepted_counts["joint_rw"],
            "rejected_singleton_trials": rejected_single,
            "sharing_stop_reason": stop_reason,
            "pruned_replaced_temp_slots": pruned,
            "elapsed_s": round(time.time() - p_t0, 2),
        })

    assert dictionary is not None
    final_val_eval: Dict[str, Dict[str, Any]] = {}
    for t in dictionary.registered_tasks:
        ev = evaluate_task_on_val_cache(bundle, dictionary, t, caches[t], device, cfg.shared_dict.micro_batch_size)
        ev["fidelity_tolerance"] = fidelity_tolerance_for_task(t, cfg)
        ev["within_fidelity_eps"] = passes_fidelity(t, ev, cfg)
        final_val_eval[t] = ev

    wb_err = measure_dict_vs_native_writeback(bundle, dictionary, caches, device)
    wall_sec = round(time.time() - t_start, 2)

    dictionary.save_checkpoint(
        ckpt_out,
        extra_info={
            "wall_time_sec": wall_sec,
            "version_tag": eff_version,
            "joint_rw_steps": int(cfg.shared_dict.joint_rw_steps),
            "cache_split_source": split_source or cfg.shared_dict.cache_split_source,
        },
    )

    active_total = int(dictionary.total_active_primitives())
    summary = {
        "task_order": list(tasks),
        "version_tag": eff_version,
        "cache_split_source": split_source or cfg.shared_dict.cache_split_source,
        "dictionary_checkpoint": str(ckpt_out),
        "wall_time_sec": wall_sec,
        "fidelity_mse_eps": float(cfg.shared_dict.fidelity_mse_eps),
        "joint_rw_steps": int(cfg.shared_dict.joint_rw_steps),
        "raw_primitives": int(raw_primitives),
        "active_primitives": active_total,
        "reused_primitives_saved": int(raw_primitives - active_total),
        "compression_rate": round(1.0 - active_total / max(raw_primitives, 1), 6),
        "all_tasks_within_fidelity_eps": all(v["within_fidelity_eps"] for v in final_val_eval.values()),
        "max_writeback_rel_l2_diff": max(v["rel_l2_embed_diff"] for v in wb_err.values()),
        "entry_feature_errors": entry_feature_errors,
        "final_val_eval": final_val_eval,
        "dict_vs_native_writeback_error": wb_err,
        "reuse_summary": dictionary.cross_task_reuse_summary(),
        "phases": phase_logs,
    }
    atomic_write_json(rep_out, summary)
    print(
        f"[DONE:stage2_shared_dictionary] Saved {ckpt_out.name} | active={active_total}/{raw_primitives} "
        f"(-{raw_primitives - active_total}, {summary['compression_rate']*100:.2f}%) in {wall_sec:.1f}s",
        flush=True,
    )
    return summary


# --- 4. Offline Stage 2 Dictionary Contract Self-Test ---

def run_stage2_selftest() -> Dict[str, Any]:
    """Verifies progressive entry, 1-to-1 ordering, 0.0-drift direct reuse, pruning, and format_version=2 I/O."""
    configure_precision(disable_tf32=True, seed=42)
    dev = torch.device("cpu")

    vis_cfg = CLIPVisionConfig(
        hidden_size=32, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=4, image_size=32, patch_size=16, hidden_act="quick_gelu",
    )
    base_vis = CLIPVisionModel(vis_cfg).eval()
    exp_a = deepcopy(base_vis).eval()
    exp_b = deepcopy(base_vis).eval()
    # Perturb only the second half of exp_b's MLP slots so first 8 slots per layer are exact matches to exp_a!
    with torch.no_grad():
        for layer in exp_b.vision_model.encoder.layers:
            layer.mlp.fc1.weight[8:].add_(torch.randn_like(layer.mlp.fc1.weight[8:]) * 0.25)
            layer.mlp.fc2.weight[:, 8:].add_(torch.randn_like(layer.mlp.fc2.weight[:, 8:]) * 0.25)

    dict_m = ProgressiveSharedDictionary.from_first_expert(exp_a, "cars", native_width=16, device=dev)
    assert dict_m.total_active_primitives() == 32
    dict_m.append_expert_(exp_b, "mnist")
    assert dict_m.total_active_primitives() == 64

    # Verify duplicate target collision block
    collision_blocked = False
    try:
        dict_m.layers[0].build_trial_mask_row("mnist", [0, 0], [16, 17])
    except ValueError:
        collision_blocked = True
    assert collision_blocked

    # Verify 1-to-1 candidate ordering defers target collisions to secondary tail
    cands = [
        CandidateSharePair(0.01, 0.99, 0, 3, 19),
        CandidateSharePair(0.02, 0.98, 0, 3, 20),  # collides on target 3
        CandidateSharePair(0.05, 0.95, 0, 5, 21),
    ]
    ordered = order_candidates_1to1_first(cands)
    assert [(c.i_shared, c.j_private) for c in ordered] == [(3, 19), (5, 21), (3, 20)]

    # Direct reuse of matching slots 0..7 on layer 0 & 1 -> exact 0.0 drift on 'cars' AND 'mnist'!
    px = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        ref_cars = exp_a(pixel_values=px).pooler_output
        ref_mnist = exp_b(pixel_values=px).pooler_output

    t_masks = {
        0: dict_m.layers[0].build_trial_mask_row("mnist", list(range(8)), list(range(16, 24))),
        1: dict_m.layers[1].build_trial_mask_row("mnist", list(range(8)), list(range(16, 24))),
    }
    dict_m.commit_trial_("mnist", t_masks, param_overrides=None)
    pruned = dict_m.prune_all_unreferenced_slots_()
    assert pruned == {"B1": 8, "B2": 8} and dict_m.total_active_primitives() == 48

    wb_cars = deepcopy(base_vis).eval()
    wb_mnist = deepcopy(base_vis).eval()
    dict_m.writeback_task_to_vision_model_(wb_cars, "cars")
    dict_m.writeback_task_to_vision_model_(wb_mnist, "mnist")
    with torch.no_grad():
        cars_drift = float((wb_cars(pixel_values=px).pooler_output - ref_cars).abs().max().item())
        mnist_drift = float((wb_mnist(pixel_values=px).pooler_output - ref_mnist).abs().max().item())
    assert cars_drift < 1e-6 and mnist_drift < 1e-6, (cars_drift, mnist_drift)

    with tempfile.TemporaryDirectory() as tmpd:
        ck_p = Path(tmpd) / "shared_dictionary_test.pt"
        dict_m.save_checkpoint(ck_p)
        reloaded = ProgressiveSharedDictionary.load_checkpoint(ck_p, map_location="cpu")
        assert reloaded.registered_tasks == ["cars", "mnist"]
        assert reloaded.total_active_primitives() == 48

    res = {
        "status": "PASS",
        "collision_blocked": collision_blocked,
        "1to1_primary_ordering": "PASS",
        "active_primitives_after_direct_reuse": dict_m.total_active_primitives(),
        "cars_writeback_max_abs_drift": cars_drift,
        "mnist_writeback_max_abs_drift": mnist_drift,
        "checkpoint_v2_roundtrip": "PASS",
    }
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return res
