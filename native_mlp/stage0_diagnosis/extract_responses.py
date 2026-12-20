"""Stage 0 — 12-Layer (B1..B12) Dual-Trajectory Image Activation & Response Extraction (`stage0_diagnosis/extract_responses.py`).

Extracts all three cancellation-free closed-form observables across all 12 layers (B1..B12) along
both the trained expert trajectory h_l^t and unified base trajectory h_l^0:
  1. `native_act`:     |a_i^t(h)|^2
  2. `native_contrib`: ||w_i^t * a_i^t(h)||_2^2
  3. `ft_mod`:         ||w_i^t * a_i^t(h) - w_i^0 * a_i^0(h)||_2^2

Saves compact whole-image and CLS-token [12, N_img, 3072] response tensors + streamed token-level
sparsity statistics to `work_dir/stage0_caches/` without any artificial pass/fail threshold gates.
"""
from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..common.model_io import (
    check_non_mlp_identical_to_base,
    load_frozen_base_bundle,
    load_hf_task_splits,
    load_trained_vision_checkpoint,
)
from ..common.native_ops import (
    atomic_torch_save,
    atomic_write_json,
    build_layer_pair_delta_caches,
    compute_layer_observables_closed_form,
    compute_param_modification_stats,
    configure_precision,
    extract_rw_bank,
    stream_mlp_inputs,
    summarize_energy_sparsity,
)
from ..config import UnifiedExperimentConfig, layer_label


@torch.no_grad()
def _extract_single_trajectory(
    traj_model: Any,
    rw_bank_0: Any,
    delta_caches: Any,
    dataset: Any,
    indices: List[int],
    batch_size: int,
    num_workers: int,
    num_layers: int,
    mlp_width: int,
    device: torch.device,
) -> Dict[str, Any]:
    loader = DataLoader(
        Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    obs_keys = ("native_act", "native_contrib", "ft_mod")
    raw_map = {"native_act": "native_act_sq", "native_contrib": "native_contrib_sq", "ft_mod": "ft_mod_sq"}

    whole_img: Dict[str, List[List[torch.Tensor]]] = {k: [[] for _ in range(num_layers)] for k in obs_keys}
    cls_tok: Dict[str, List[List[torch.Tensor]]] = {k: [[] for _ in range(num_layers)] for k in obs_keys}
    patch_tok_samples: Dict[str, List[List[torch.Tensor]]] = {k: [[] for _ in range(num_layers)] for k in obs_keys}
    labels_all: List[torch.Tensor] = []

    for b_idx, (pixels, labels) in enumerate(loader):
        px = pixels.to(device=device, dtype=torch.float32)
        labels_all.append(labels.long().cpu())

        captured_h: Dict[int, torch.Tensor] = {}
        stream_mlp_inputs(traj_model, px, lambda ell, h: captured_h.__setitem__(ell, h.detach()))

        for ell in range(num_layers):
            obs_batch = compute_layer_observables_closed_form(
                captured_h[ell], rw_bank_0[ell], delta_caches[ell], compute_dtype=torch.float32
            )
            for k in obs_keys:
                e_tok = obs_batch[raw_map[k]]                 # [B, 197, 3072]
                cls_tok[k][ell].append(e_tok[:, 0, :].cpu())  # [B, 3072]
                whole_img[k][ell].append(e_tok.sum(dim=1).cpu())  # [B, 3072]
                # Subsample patch tokens from first 4 batches (~50,000 patch tokens) for token-level K90/Neff
                if b_idx < 4:
                    patch_tok_samples[k][ell].append(e_tok[:8, 1:, :].reshape(-1, mlp_width).cpu())

    patch_token_summaries: Dict[str, Dict[str, Any]] = {k: {} for k in obs_keys}
    whole_tensors: Dict[str, torch.Tensor] = {}
    cls_tensors: Dict[str, torch.Tensor] = {}

    for k in obs_keys:
        whole_tensors[k] = torch.stack([torch.cat(whole_img[k][ell], dim=0) for ell in range(num_layers)], dim=0)
        cls_tensors[k] = torch.stack([torch.cat(cls_tok[k][ell], dim=0) for ell in range(num_layers)], dim=0)
        for ell in range(num_layers):
            p_rows = torch.cat(patch_tok_samples[k][ell], dim=0)
            patch_token_summaries[k][layer_label(ell)] = summarize_energy_sparsity(p_rows)

    return {
        "labels": torch.cat(labels_all, dim=0),
        "whole_image_energy": whole_tensors,     # {obs: [12, N_img, 3072]}
        "cls_token_energy": cls_tensors,         # {obs: [12, N_img, 3072]}
        "patch_token_sparsity": patch_token_summaries,
    }


@torch.no_grad()
def run_extract_responses(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Extracts 12-layer B1..B12 image activation & modification responses for all `cfg.stage0.tasks`."""
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage0.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tasks = list(cfg.stage0.tasks)
    base_bundle = load_frozen_base_bundle(cfg, tasks=tasks, device=device)
    bank_0 = extract_rw_bank(base_bundle.base_vision, device=device, dtype=torch.float32)
    bank_0_cpu64 = extract_rw_bank(base_bundle.base_vision, device="cpu", dtype=torch.float64)

    cache_dir = cfg.work_path / "stage0_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.stage0.seed)

    # Pre-sample diagnostic test subsets per task so cross-task probe comparisons share fixed images
    sampled_splits: Dict[str, tuple[Any, List[int]]] = {}
    for task in tasks:
        _trn_ds, test_ds, _ = load_hf_task_splits(task, cfg, base_bundle.image_processor)
        n_pick = min(int(cfg.stage0.diag_images_per_task), len(test_ds))
        pick_ids = sorted(rng.choice(len(test_ds), size=n_pick, replace=False).tolist())
        sampled_splits[task] = (test_ds, pick_ids)

    manifest: Dict[str, Any] = {"tasks": tasks, "num_layers": cfg.num_layers, "saved_files": {}}

    for task in tasks:
        ckpt_path = cfg.resolve_expert_ckpt(task)
        expert_vision = load_trained_vision_checkpoint(
            ckpt_path,
            base_vision_template=base_bundle.base_vision,
            cache_dir=cfg.registry.cache_dir,
            device=device,
        )
        non_mlp_check = check_non_mlp_identical_to_base(expert_vision, base_bundle.base_vision)
        bank_t_cpu64 = extract_rw_bank(expert_vision, device="cpu", dtype=torch.float64)
        param_mod = compute_param_modification_stats(bank_t_cpu64, bank_0_cpu64)
        deltas = build_layer_pair_delta_caches(
            expert_vision, base_bundle.base_vision, device=device, param_dtype=torch.float32
        )

        test_ds, pick_ids = sampled_splits[task]
        task_files: Dict[str, str] = {}

        for traj_name in cfg.stage0.trajectories:
            traj_model = expert_vision if traj_name == "expert" else base_bundle.base_vision
            pack = _extract_single_trajectory(
                traj_model=traj_model,
                rw_bank_0=bank_0,
                delta_caches=deltas,
                dataset=test_ds,
                indices=pick_ids,
                batch_size=cfg.stage0.eval_batch_size,
                num_workers=cfg.mlp_train.num_workers,
                num_layers=cfg.num_layers,
                mlp_width=cfg.mlp_width,
                device=device,
            )
            pack["task"] = task
            pack["trajectory"] = traj_name
            pack["expert_checkpoint"] = str(ckpt_path)
            pack["non_mlp_identical_check"] = non_mlp_check
            pack["param_modification_stats"] = param_mod["per_layer"]

            out_pt = cache_dir / f"{task}_{traj_name}_12layer_responses.pt"
            atomic_torch_save(out_pt, pack)
            task_files[traj_name] = str(out_pt)

        # Also extract cross-task responses (other tasks' images evaluated through fixed `task` expert weights!)
        cross_packs: Dict[str, Any] = {}
        for other_t in tasks:
            if other_t == task:
                continue
            o_ds, o_ids = sampled_splits[other_t]
            o_sub_ids = o_ids[: min(256, len(o_ids))]
            c_pack = _extract_single_trajectory(
                traj_model=expert_vision,
                rw_bank_0=bank_0,
                delta_caches=deltas,
                dataset=o_ds,
                indices=o_sub_ids,
                batch_size=cfg.stage0.eval_batch_size,
                num_workers=cfg.mlp_train.num_workers,
                num_layers=cfg.num_layers,
                mlp_width=cfg.mlp_width,
                device=device,
            )
            cross_packs[other_t] = {
                "labels": c_pack["labels"],
                "whole_image_native_contrib": c_pack["whole_image_energy"]["native_contrib"],
                "whole_image_ft_mod": c_pack["whole_image_energy"]["ft_mod"],
            }
        if cross_packs:
            cross_pt = cache_dir / f"{task}_cross_task_probe_responses.pt"
            atomic_torch_save(cross_pt, cross_packs)
            task_files["cross_task_probes"] = str(cross_pt)

        manifest["saved_files"][task] = task_files
        del expert_vision
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    atomic_write_json(cfg.reports_path / "stage0_extract_manifest.json", manifest)
    return manifest
