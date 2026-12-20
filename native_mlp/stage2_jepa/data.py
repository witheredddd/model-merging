"""Samples frozen RW intervention trajectories and caches their exact forward targets."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, Dict, List, Sequence, Set, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from ..common.model_io import (
    get_vision_encoder_layers,
    FrozenBaseBundle,
    load_hf_task_splits,
    unwrap_hf_pooled_tensor,
)
from ..common.native_ops import (
    atomic_torch_save,
    quick_gelu_exact,
    stream_mlp_inputs,
)
from ..config import UnifiedExperimentConfig, parse_layer_labels
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary


def _hash_binary_support_only(gamma_rows: Dict[int, torch.Tensor]) -> str:
    """Strength-agnostic hash of the selected primitive index sets `{i : gamma_{l, i} > 0}` across active layers."""
    h = hashlib.sha1()
    for ell in sorted(gamma_rows.keys()):
        g = gamma_rows[ell].detach().cpu()
        nz = torch.nonzero(g > 0.0, as_tuple=False).squeeze(-1)
        h.update(f"L{ell}:".encode("utf-8"))
        h.update(nz.numpy().tobytes())
    return h.hexdigest()


def _hash_weighted_combination(gamma_rows: Dict[int, torch.Tensor]) -> str:
    """Strength-aware hash of active primitive indices AND quantized continuous strengths."""
    h = hashlib.sha1()
    for ell in sorted(gamma_rows.keys()):
        g = gamma_rows[ell].detach().cpu()
        nz = torch.nonzero(g > 0.0, as_tuple=False).squeeze(-1)
        vals = torch.round(g.index_select(0, nz) * 1000.0).long()
        h.update(f"L{ell}:".encode("utf-8"))
        h.update(nz.numpy().tobytes())
        h.update(vals.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def _extract_h0_base_tokens(base_vision: Any, pixel_values: torch.Tensor) -> torch.Tensor:
    """Extracts frozen base image token representation H^0(x) [B, 197, 768]."""
    out = base_vision(pixel_values=pixel_values, output_hidden_states=False)
    if hasattr(out, "last_hidden_state") and isinstance(out.last_hidden_state, torch.Tensor):
        return out.last_hidden_state.detach().float()
    return out[0].detach().float()


@torch.no_grad()
def _extract_task_teacher_embeds_on_image(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    pixel_batch: torch.Tensor,
    proj_w_dev: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Computes each Stage 1 expert's 512-d target visual feature f_t(x) [B, 512] (or [512] if B==1)."""
    out_map: Dict[str, torch.Tensor] = {}
    for t in dictionary.registered_tasks:
        with dictionary.bind_to_vision_model(base_bundle.base_vision, t) as bv:
            raw = bv(pixel_values=pixel_batch)
            pooled = unwrap_hf_pooled_tensor(raw).float()
            emb = F.normalize(F.linear(pooled, proj_w_dev), p=2, dim=-1)
            out_map[t] = emb.squeeze(0).detach().cpu() if int(emb.shape[0]) == 1 else emb.detach().cpu()
    return out_map


@torch.no_grad()
def _run_weighted_skeleton_forward(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    pixel_batch: torch.Tensor,
    gamma_rows_dev: Dict[int, torch.Tensor],
    capture_layers: Sequence[int],
    proj_w_dev: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """Runs consistent reference skeleton forward with continuous strengths `gamma_rows_dev`."""
    captured_h: Dict[int, torch.Tensor] = {}
    cap_set = set(int(l) for l in capture_layers)

    with dictionary.bind_weighted_reference_skeleton(
        base_bundle.base_vision, gamma_rows_dev
    ) as bound_vision:
        handles = []
        try:
            for ell in cap_set:
                def _mk_hook(idx: int):
                    def _hk(_m: Any, _inp: Any, out: torch.Tensor) -> None:
                        captured_h[idx] = out.detach().float()
                    return _hk
                handles.append(
                    get_vision_encoder_layers(bound_vision)[ell].layer_norm2.register_forward_hook(_mk_hook(ell))
                )

            out = bound_vision(pixel_values=pixel_batch)
            pooled = unwrap_hf_pooled_tensor(out).float()
            final_emb = F.normalize(F.linear(pooled, proj_w_dev), p=2, dim=-1)
            if int(final_emb.shape[0]) == 1:
                final_emb = final_emb.squeeze(0)
        finally:
            for h in handles:
                h.remove()

    return final_emb, captured_h


def _sample_initial_weighted_combination(
    dictionary: ProgressiveSharedDictionary,
    active_layers: Sequence[int],
    ell_u: int,
    rng: np.random.Generator,
    removal_min_k: int,
    removal_max_k: int,
    gamma_min: float,
    gamma_max: float,
    device: torch.device,
) -> Tuple[str, Dict[int, torch.Tensor], List[int]]:
    """Samples a weighted expert background, with removals in each participating layer."""
    tasks = dictionary.registered_tasks
    target_task = str(rng.choice(tasks))
    rows: Dict[int, torch.Tensor] = {}
    removed_ids: List[int] = []

    for ell in active_layers:
        layer = dictionary.layers[ell]
        mask = layer.mask_matrix[layer.task_id(target_task)]
        row = mask.float()
        other_tasks = [task for task in tasks if task != target_task]
        if other_tasks and rng.random() < 0.65:
            donor = layer.mask_matrix[layer.task_id(str(rng.choice(other_tasks)))]
            available = (donor & ~mask).nonzero(as_tuple=True)[0].tolist()
            replaceable = (mask & ~donor).nonzero(as_tuple=True)[0].tolist()
            n_swap = min(int(rng.integers(removal_min_k, removal_max_k + 1)), len(available), len(replaceable))
            row[rng.choice(replaceable, size=n_swap, replace=False).tolist()] = 0.0
            row[rng.choice(available, size=n_swap, replace=False).tolist()] = float(rng.uniform(gamma_min, gamma_max))

        selected = (row > 0).nonzero(as_tuple=True)[0].tolist()
        n_remove = min(int(rng.integers(removal_min_k, removal_max_k + 1)), len(selected))
        removed = rng.choice(selected, size=n_remove, replace=False).tolist()
        row[removed] = 0.0
        rows[ell] = row.to(device)
        if ell == ell_u:
            removed_ids = removed

    return target_task, rows, removed_ids


def _artifact_fingerprint(tensors: Mapping[str, Any]) -> str:
    """Identifies the tensor contents that generated a cache or checkpoint."""
    digest = hashlib.sha256()
    for name, value in tensors.items():
        digest.update(name.encode())
        if isinstance(value, torch.Tensor):
            cpu = value.detach().cpu().contiguous()
            digest.update(str((cpu.dtype, tuple(cpu.shape))).encode())
            digest.update(memoryview(cpu.reshape(-1).view(torch.uint8).numpy()))
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


@torch.no_grad()
def _generate_rollout_split(
    num_trajectories: int,
    pixel_pool: Sequence[Tuple[str, torch.Tensor]],
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    active_layers: Sequence[int],
    heldout_prims_by_layer: Dict[int, Set[int]],
    is_unseen_eval: bool,
    forbidden_support_hashes: Set[str],
    forbidden_weighted_hashes: Set[str],
    cfg: UnifiedExperimentConfig,
    device: torch.device,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Set[str], Set[str]]:
    rng = np.random.default_rng(seed)
    projection = base_bundle.visual_projection_weight.to(device=device, dtype=torch.float32)
    records: List[Dict[str, Any]] = []
    support_hashes: Set[str] = set()
    weighted_hashes: Set[str] = set()
    active_ids = {
        ell: layer.mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].tolist()
        for ell, layer in enumerate(dictionary.layers)
    }
    if not pixel_pool:
        return records, support_hashes, weighted_hashes

    for traj_id in range(num_trajectories):
        image_task, px = pixel_pool[int(rng.integers(len(pixel_pool)))]
        pixels = px.unsqueeze(0).to(device=device, dtype=torch.float32)
        h0 = _extract_h0_base_tokens(base_bundle.base_vision, pixels).squeeze(0).cpu()
        gamma = float(rng.uniform(cfg.stage2.gamma_min, cfg.stage2.gamma_max))
        target_task, rows, _ = _sample_initial_weighted_combination(
            dictionary, active_layers, active_layers[0], rng, cfg.stage2.removal_min_k,
            cfg.stage2.removal_max_k, cfg.stage2.gamma_min, cfg.stage2.gamma_max, device,
        )

        for step in range(cfg.stage2.rollout_group_steps):
            support_hash = _hash_binary_support_only(rows)
            weighted_hash = _hash_weighted_combination(rows)
            if support_hash in forbidden_support_hashes or weighted_hash in forbidden_weighted_hashes:
                break

            pools = {}
            for ell in active_layers:
                inactive_ids = set((rows[ell] == 0).nonzero(as_tuple=True)[0].tolist())
                heldout = heldout_prims_by_layer[ell]
                available = [idx for idx in active_ids[ell] if idx in inactive_ids and (is_unseen_eval or idx not in heldout)]
                if available:
                    pools[ell] = available
            if not pools:
                break

            ell_u = int(rng.choice(list(pools)))
            available = pools[ell_u]
            heldout = heldout_prims_by_layer[ell_u]
            count = min(cfg.stage2.candidates_per_context, len(available))
            held = [idx for idx in available if idx in heldout]
            n_held = min(len(held), (count + 1) // 2)
            chosen = rng.choice(held, size=n_held, replace=False).tolist()
            sampled = set(chosen)
            remainder = [idx for idx in available if idx not in sampled]
            chosen += rng.choice(remainder, size=count - n_held, replace=False).tolist()

            downstream = [(ell, active_ids[ell]) for ell in range(ell_u + 1, len(dictionary.layers)) if active_ids[ell]]
            probes = []
            for _ in range(cfg.stage2.downstream_probes_per_context if downstream else 0):
                layer_b, ids_b = downstream[int(rng.integers(len(downstream)))]
                probes.append((layer_b, int(rng.choice(ids_b))))
            layers_to_capture = [ell for ell, _ in probes]
            base_emb, base_h = _run_weighted_skeleton_forward(
                base_bundle, dictionary, pixels, rows, layers_to_capture, projection
            )

            def probe_gate(states: Dict[int, torch.Tensor], ell: int, idx: int) -> torch.Tensor:
                layer = dictionary.layers[ell]
                return quick_gelu_exact(F.linear(states[ell].squeeze(0), layer.r[idx:idx+1],
                                                layer.b1[idx:idx+1])).squeeze(-1)

            gates_before = [probe_gate(base_h, ell, idx) for ell, idx in probes]
            final_deltas = []
            gate_deltas = [[] for _ in probes]
            for idx in chosen:
                intervention = dict(rows)
                intervention[ell_u] = rows[ell_u].clone()
                intervention[ell_u][idx] = gamma
                out, states = _run_weighted_skeleton_forward(
                    base_bundle, dictionary, pixels, intervention, layers_to_capture, projection
                )
                final_deltas.append((out - base_emb).cpu())
                for pos, (ell, probe_id) in enumerate(probes):
                    gate_deltas[pos].append((probe_gate(states, ell, probe_id) - gates_before[pos]).cpu())

            support_hashes.add(support_hash)
            weighted_hashes.add(weighted_hash)
            records.append({
                "trajectory_id": traj_id,
                "prefix_step": step,
                "image_task": image_task,
                "target_task": target_task,
                "support_hash": support_hash,
                "combo_hash": weighted_hash,
                "cand_layer_idx": ell_u,
                "cand_gamma": gamma,
                "cand_dict_ids": torch.tensor(chosen, dtype=torch.long),
                "cand_is_heldout_prim": torch.tensor([idx in heldout for idx in chosen], dtype=torch.bool),
                "h0_tokens": h0,
                "gamma_rows": {ell: row.detach().to(device="cpu", copy=True) for ell, row in rows.items()},
                "delta_final": torch.stack(final_deltas),
                "gate_probes": [
                    {"probe_layer_idx": ell, "probe_dict_idx": idx, "delta_gate": torch.stack(deltas)}
                    for (ell, idx), deltas in zip(probes, gate_deltas)
                ],
            })
            rows[ell_u][int(rng.choice(chosen))] = gamma

    return records, support_hashes, weighted_hashes


@torch.no_grad()
def build_or_load_stage2_dataset(
    cfg: UnifiedExperimentConfig,
    dictionary: ProgressiveSharedDictionary,
    base_bundle: FrozenBaseBundle,
    device: torch.device,
) -> Dict[str, Any]:
    """Builds or loads Stage 2 sequential shared-strength group rollout dataset with dual hash isolation."""
    active_layers = parse_layer_labels(cfg.stage2.active_layers, cfg.num_layers)
    layer_tag = "_".join(f"B{l + 1}" for l in active_layers)
    tasks_tag = "_".join(dictionary.registered_tasks)
    cache_dir = cfg.work_path / "stage2_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cfg_stage = cfg.stage2
    if not active_layers or not 0 < cfg_stage.gamma_min <= cfg_stage.gamma_max:
        raise ValueError("Stage 2 requires active layers and a positive ordered strength sampling range")
    if not 0 <= cfg_stage.removal_min_k <= cfg_stage.removal_max_k:
        raise ValueError("Stage 2 requires an ordered, nonnegative removal sampling range")
    if cfg_stage.candidates_per_context < 1 or cfg_stage.rollout_group_steps < 1:
        raise ValueError("Stage 2 requires a positive candidate batch and rollout length")
    expected_meta = {
        "format_v": 5,
        "dictionary": _artifact_fingerprint(dictionary.state_dict()),
        "base_vision": _artifact_fingerprint(base_bundle.base_vision.state_dict()),
        "projection": _artifact_fingerprint({"projection": base_bundle.visual_projection_weight}),
        "processor": base_bundle.image_processor.to_dict() if base_bundle.image_processor else None,
        "datasets": {t: cfg.registry.hf_dataset_ids.get(t) for t in dictionary.registered_tasks},
        "generation": {
            "candidates": cfg_stage.candidates_per_context,
            "downstream_probes": cfg_stage.downstream_probes_per_context,
            "removal_range": [cfg_stage.removal_min_k, cfg_stage.removal_max_k],
        },
        "tasks": list(dictionary.registered_tasks),
        "active_layers": list(active_layers),
        "per_layer_capacities": [dictionary.layers[l].capacity for l in range(cfg.num_layers)],
        "ref_images_total": int(cfg.stage2.ref_images_total),
        "train_trajectories": int(cfg.stage2.train_trajectories),
        "val_unseen_trajectories": int(cfg.stage2.val_unseen_trajectories),
        "rollout_group_steps": int(cfg.stage2.rollout_group_steps),
        "gamma_range": [float(cfg.stage2.gamma_min), float(cfg.stage2.gamma_max)],
        "heldout_primitive_fraction": float(cfg.stage2.heldout_primitive_fraction),
        "seed": int(cfg.stage2.seed),
    }
    cache_id = _artifact_fingerprint(expected_meta)[:16]
    cache_path = cache_dir / f"jepa_rollouts_{tasks_tag}_{layer_tag}_{cache_id}.pt"
    if cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if loaded.get("meta") == expected_meta:
            return loaded

    rng = np.random.default_rng(cfg.stage2.seed)
    tasks = list(dictionary.registered_tasks)
    ref_per_task, ref_remainder = divmod(max(cfg.stage2.ref_images_total, 1), len(tasks))

    ref_pixels_by_task: Dict[str, torch.Tensor] = {}
    train_pixel_pool: List[Tuple[str, torch.Tensor]] = []
    val_unseen_pixel_pool: List[Tuple[str, torch.Tensor]] = []

    for task_pos, task in enumerate(tasks):
        train_ds, _test_ds, _ = load_hf_task_splits(task, cfg, base_bundle.image_processor)
        perm = rng.permutation(len(train_ds)).tolist()
        n_val_img = min(max(cfg.stage2.val_unseen_trajectories * 3, 48), len(perm) // 4)
        n_trn_img = min(max(cfg.stage2.train_trajectories * 3, 96), len(perm) - n_val_img)
        n_ref_img = min(ref_per_task + int(task_pos < ref_remainder), n_trn_img)

        val_ids = perm[:n_val_img]
        trn_ids = perm[n_val_img : n_val_img + n_trn_img]
        ref_ids = trn_ids[:n_ref_img]

        if ref_ids:
            ref_pixels_by_task[task] = torch.stack([train_ds[i][0].float() for i in ref_ids])
        for i in trn_ids:
            train_pixel_pool.append((task, train_ds[i][0].float()))
        for i in val_ids:
            val_unseen_pixel_pool.append((task, train_ds[i][0].float()))

    if not ref_pixels_by_task:
        raise ValueError("No reference images are available to encode the Stage 1 dictionary")
    h_ref_lists: List[List[torch.Tensor]] = [[] for _ in range(cfg.num_layers)]
    for task, px_t in ref_pixels_by_task.items():
        with dictionary.bind_to_vision_model(base_bundle.base_vision, task) as bound_vision:
            stream_mlp_inputs(
                bound_vision,
                px_t.to(device=device, dtype=torch.float32),
                lambda ell, h: h_ref_lists[ell].append(h.detach().float().cpu()),
            )
    h_ref_by_layer: Dict[int, torch.Tensor] = {ell: torch.cat(h_ref_lists[ell], dim=0) for ell in range(cfg.num_layers)}

    heldout_prims_by_layer: Dict[int, Set[int]] = {}
    for ell in active_layers:
        act_all = torch.nonzero(dictionary.layers[ell].mask_matrix.any(dim=0), as_tuple=False).squeeze(-1).cpu().numpy()
        n_hold = min(int(round(len(act_all) * cfg.stage2.heldout_primitive_fraction)), max(len(act_all) - 1, 0))
        picked_hold = rng.choice(act_all, size=n_hold, replace=False).tolist()
        heldout_prims_by_layer[ell] = set(int(x) for x in picked_hold)

    train_records, train_sup_hashes, train_wgt_hashes = _generate_rollout_split(
        num_trajectories=cfg.stage2.train_trajectories,
        pixel_pool=train_pixel_pool,
        base_bundle=base_bundle,
        dictionary=dictionary,
        active_layers=active_layers,
        heldout_prims_by_layer=heldout_prims_by_layer,
        is_unseen_eval=False,
        forbidden_support_hashes=set(),
        forbidden_weighted_hashes=set(),
        cfg=cfg,
        device=device,
        seed=cfg.stage2.seed + 11,
    )
    val_unseen_records, val_sup_hashes, val_wgt_hashes = _generate_rollout_split(
        num_trajectories=cfg.stage2.val_unseen_trajectories,
        pixel_pool=val_unseen_pixel_pool,
        base_bundle=base_bundle,
        dictionary=dictionary,
        active_layers=active_layers,
        heldout_prims_by_layer=heldout_prims_by_layer,
        is_unseen_eval=True,
        forbidden_support_hashes=train_sup_hashes,
        forbidden_weighted_hashes=train_wgt_hashes,
        cfg=cfg,
        device=device,
        seed=cfg.stage2.seed + 29,
    )

    sup_overlap = len(train_sup_hashes.intersection(val_sup_hashes))
    wgt_overlap = len(train_wgt_hashes.intersection(val_wgt_hashes))
    if sup_overlap != 0 or wgt_overlap != 0:
        raise RuntimeError(
            f"Split isolation violation: support_overlap={sup_overlap}, weighted_overlap={wgt_overlap}!"
        )

    sq_final = [float(r["delta_final"].double().pow(2).sum(dim=-1).mean().item()) for r in train_records]
    rms_final = float(np.sqrt(np.mean(sq_final))) if sq_final and any(sq_final) else 1.0
    sq_gate = [
        float(gp["delta_gate"].double().pow(2).sum(dim=-1).mean().item())
        for r in train_records
        for gp in r["gate_probes"]
    ]
    rms_gate = float(np.sqrt(np.mean(sq_gate))) if sq_gate and any(sq_gate) else 1.0

    isolation_audit = {
        "train_contexts_count": len(train_records),
        "val_unseen_contexts_count": len(val_unseen_records),
        "unique_train_binary_supports": len(train_sup_hashes),
        "unique_val_binary_supports": len(val_sup_hashes),
        "binary_support_only_hash_overlap_count": sup_overlap,
        "weighted_combination_hash_overlap_count": wgt_overlap,
        "disjoint_image_pools": True,
        "heldout_primitives_per_active_layer": {f"B{l + 1}": len(s) for l, s in heldout_prims_by_layer.items()},
    }

    payload = {
        "meta": expected_meta,
        "isolation_audit": isolation_audit,
        "cache_path": str(cache_path),
        "active_layers": list(active_layers),
        "heldout_prims_by_layer": {l: sorted(s) for l, s in heldout_prims_by_layer.items()},
        "h_ref_by_layer": h_ref_by_layer,
        "rms_final": rms_final,
        "rms_gate": rms_gate,
        "train_support_hashes": sorted(train_sup_hashes),
        "train_weighted_hashes": sorted(train_wgt_hashes),
        "val_support_hashes": sorted(val_sup_hashes),
        "val_weighted_hashes": sorted(val_wgt_hashes),
        "train_records": train_records,
        "val_unseen_records": val_unseen_records,
    }
    atomic_torch_save(cache_path, payload)
    return payload
