"""Reports Stage 2 intervention, functional neighborhood, composition and writeback measurements."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from ..common.evaluation import evaluate_classifier_accuracy
from ..common.model_io import (
    FrozenBaseBundle,
    UnifiedCLIPClassifier,
    load_frozen_base_bundle,
    load_hf_task_splits,
    unwrap_hf_pooled_tensor,
)
from ..common.native_ops import (
    atomic_write_json,
    compute_functional_distance_stats,
    configure_precision,
)
from ..config import UnifiedExperimentConfig, layer_label, parse_layer_labels
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .data import (
    _artifact_fingerprint,
    _generate_rollout_split,
    _extract_h0_base_tokens,
    _extract_task_teacher_embeds_on_image,
    _run_weighted_skeleton_forward,
    _sample_initial_weighted_combination,
)
from .model import (
    InterventionHyperbolicJEPA,
    lorentz_exp_origin,
    lorentz_log_origin,
    lorentz_pairwise_distance,
    lorentz_to_poincare,
)
from .regions import (
    assemble_multitask_group_sequentially,
    predict_multitask_gain_vectors,
)
from .train import (
    _build_detached_z_lookup,
    _compute_batch_jepa_loss,
    _pack_context_z_and_gamma_batch,
    compute_vector_prediction_metrics,
)


def _rankdata_1d(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr)
    ranks = np.empty_like(order, dtype=np.float64)
    _, groups, counts = np.unique(arr[order], return_inverse=True, return_counts=True)
    ranks[order] = (np.cumsum(counts) - (counts + 1) / 2)[groups]
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(_rankdata_1d(x), _rankdata_1d(y))[0, 1])


def _mean(values: Sequence[float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return float(np.mean(observed)) if observed else None


@torch.no_grad()
def evaluate_s2_0_restricted_skeleton_scope(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    test_datasets: Dict[str, Any],
    active_layers: List[int],
    cfg: UnifiedExperimentConfig,
    device: torch.device,
    max_eval_samples: int = 1000,
) -> Dict[str, Any]:
    """S2.0: Measures how much expert accuracy the restricted active-layer skeleton retains."""
    out: Dict[str, Any] = {
        "active_layers_modified": [layer_label(l) for l in active_layers],
        "non_active_layers_policy": "Fixed to unified pretrained base_vision MLP; active layers use c_l^{ref}",
        "note": "Measured Stage 1 expert reconstruction on the restricted reference backbone.",
        "per_task": {},
    }
    for task, test_ds in test_datasets.items():
        head_w = base_bundle.heads[task]
        base_clf = UnifiedCLIPClassifier(
            base_bundle.base_vision, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
        ).to(device)
        base_res = evaluate_classifier_accuracy(
            base_clf, test_ds, cfg.stage0.eval_batch_size, cfg.stage1.num_workers, device, max_samples=max_eval_samples
        )

        wb_full12 = deepcopy(base_bundle.base_vision).to(device).eval()
        dictionary.writeback_task_to_vision_model_(wb_full12, task)
        full12_clf = UnifiedCLIPClassifier(
            wb_full12, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
        ).to(device)
        full12_res = evaluate_classifier_accuracy(
            full12_clf, test_ds, cfg.stage0.eval_batch_size, cfg.stage1.num_workers, device, max_samples=max_eval_samples
        )

        restricted_rows = {
            ell: dictionary.layers[ell].mask_matrix[dictionary.layers[ell].task_id(task)].float().clone().to(device)
            for ell in active_layers
        }
        wb_restr = deepcopy(base_bundle.base_vision).to(device).eval()
        dictionary.writeback_weighted_reference_skeleton_(wb_restr, restricted_rows)
        restr_clf = UnifiedCLIPClassifier(
            wb_restr, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
        ).to(device)
        restr_res = evaluate_classifier_accuracy(
            restr_clf, test_ds, cfg.stage0.eval_batch_size, cfg.stage1.num_workers, device, max_samples=max_eval_samples
        )

        gain_12 = full12_res["accuracy"] - base_res["accuracy"]
        gain_restr = restr_res["accuracy"] - base_res["accuracy"]
        out["per_task"][task] = {
            "eval_samples": full12_res["num_samples"],
            "pretrained_base_acc": base_res["accuracy"],
            "full_12layer_stage1_expert_acc": full12_res["accuracy"],
            "restricted_skeleton_expert_ceiling_acc": restr_res["accuracy"],
            "fraction_of_12layer_gain_retained_by_active_layers": (gain_restr / gain_12 if gain_12 else None),
        }
        del full12_clf, wb_full12, restr_clf, wb_restr
    return out


@torch.no_grad()
def evaluate_s2_1_and_s2_3_predictions(
    records: Sequence[Dict[str, Any]],
    jepa: InterventionHyperbolicJEPA,
    dictionary: ProgressiveSharedDictionary,
    h_ref_by_layer: Dict[int, torch.Tensor],
    active_layers: Sequence[int],
    rms_final: float,
    rms_gate: float,
    batch_contexts: int,
    device: torch.device,
    z_table: Dict[int, torch.Tensor] | None = None,
) -> Dict[str, Any]:
    """S2.1 (Unseen combination prediction) & S2.3 (Cross-layer downstream 197-token gate prediction)."""
    jepa.eval()
    if not records:
        return {
            "s2_1": {"final_visual_overall": {"num_samples": 0}},
            "s2_3": {"num_samples": 0},
            "plot_cache": {"pred_norms": np.empty(0), "true_norms": np.empty(0)},
        }
    if z_table is None:
        z_table = _build_detached_z_lookup(
            jepa, dictionary, h_ref_by_layer, list(range(len(dictionary.layers))), device
        )

    pf_all, tf_all = [], []
    is_heldout_all, prefix_steps_all = [], []
    pg_all, tg_all = [], []

    for i0 in range(0, len(records), batch_contexts):
        batch = records[i0 : i0 + batch_contexts]
        res = _compute_batch_jepa_loss(
            batch, jepa, dictionary, h_ref_by_layer, z_table, active_layers,
            rms_final, rms_gate, device, live_grad_encode=False,
        )
        pf_b = res["pred_final_phys"].cpu()
        tf_b = res["target_final_phys"].cpu()

        pf_all.append(pf_b)
        tf_all.append(tf_b)
        for rec in batch:
            is_heldout_all.append(rec["cand_is_heldout_prim"].bool())
            prefix_steps_all.extend([int(rec["prefix_step"])] * len(rec["cand_dict_ids"]))

        if res["pred_gate_phys"] is not None and res["target_gate_phys"] is not None:
            pg_all.append(res["pred_gate_phys"].cpu().reshape(-1, res["pred_gate_phys"].shape[-1]))
            tg_all.append(res["target_gate_phys"].cpu().reshape(-1, res["target_gate_phys"].shape[-1]))

    pf_mat = torch.cat(pf_all, dim=0)
    tf_mat = torch.cat(tf_all, dim=0)
    held_mask = torch.cat(is_heldout_all, dim=0)
    step_arr = np.array(prefix_steps_all, dtype=np.int64)
    high_mask = tf_mat.norm(dim=-1) >= float(tf_mat.norm(dim=-1).median().item())

    s2_1 = {
        "final_visual_overall": compute_vector_prediction_metrics(pf_mat, tf_mat),
        "final_visual_high_impact_top50pct": compute_vector_prediction_metrics(pf_mat[high_mask], tf_mat[high_mask]),
        "final_visual_heldout_unseen_primitives": (
            compute_vector_prediction_metrics(pf_mat[held_mask], tf_mat[held_mask]) if bool(held_mask.any()) else {"num_samples": 0}
        ),
        "final_visual_seen_primitives_in_unseen_supports": (
            compute_vector_prediction_metrics(pf_mat[~held_mask], tf_mat[~held_mask]) if bool((~held_mask).any()) else {"num_samples": 0}
        ),
        "final_visual_by_prefix_step": {
            f"step_{g}": compute_vector_prediction_metrics(
                pf_mat[torch.tensor(step_arr == g)], tf_mat[torch.tensor(step_arr == g)]
            )
            for g in sorted(set(step_arr.tolist()))
        },
    }
    s2_3 = (
        compute_vector_prediction_metrics(torch.cat(pg_all, 0), torch.cat(tg_all, 0))
        if pg_all
        else {"num_samples": 0, "note": "No downstream probes in the measured interventions."}
    )
    plot_cache = {
        "pred_norms": pf_mat.norm(dim=-1).float().numpy(),
        "true_norms": tf_mat.norm(dim=-1).float().numpy(),
    }
    return {"s2_1": s2_1, "s2_3": s2_3, "plot_cache": plot_cache}


@torch.no_grad()
def evaluate_same_primitive_context_sensitivity(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    jepa: InterventionHyperbolicJEPA,
    z_table_dev: Dict[int, torch.Tensor],
    test_datasets: Dict[str, Any],
    active_layers: List[int],
    rms_final: float,
    cfg: UnifiedExperimentConfig,
    device: torch.device,
) -> Dict[str, float]:
    """Tests identical (x, u, gamma) in S_A != S_B so context-blind memorization scores 0."""
    rng = np.random.default_rng(cfg.stage2.seed + 616)
    proj_w = base_bundle.visual_projection_weight.to(device=device, dtype=torch.float32)
    tasks = list(dictionary.registered_tasks)
    pred_shifts, true_shifts = [], []

    for _pair_i in range(cfg.stage2.context_sensitivity_pairs):
        t_pick = tasks[int(rng.integers(0, len(tasks)))]
        ds = test_datasets[t_pick]
        px = ds[int(rng.integers(0, len(ds)))][0].float().unsqueeze(0).to(device)
        h0 = _extract_h0_base_tokens(base_bundle.base_vision, px)
        ell_u = int(active_layers[int(rng.integers(0, len(active_layers)))])
        gamma_val = round(float(rng.uniform(cfg.stage2.gamma_min, cfg.stage2.gamma_max)), 4)

        _, rows_a, _ = _sample_initial_weighted_combination(
            dictionary, active_layers, ell_u, rng, cfg.stage2.removal_min_k, cfg.stage2.removal_max_k, cfg.stage2.gamma_min, cfg.stage2.gamma_max, device
        )
        _, rows_b, _ = _sample_initial_weighted_combination(
            dictionary, active_layers, ell_u, rng, cfg.stage2.removal_min_k, cfg.stage2.removal_max_k, cfg.stage2.gamma_min, cfg.stage2.gamma_max, device
        )
        if all(torch.equal(rows_a[ell], rows_b[ell]) for ell in active_layers):
            continue
        valid_u = (rows_a[ell_u] == 0.0) & (rows_b[ell_u] == 0.0) & dictionary.layers[ell_u].mask_matrix.any(dim=0)
        cand_pool = torch.nonzero(valid_u, as_tuple=False).squeeze(-1).cpu().numpy()
        if len(cand_pool) == 0:
            continue
        u_id = int(cand_pool[int(rng.integers(0, len(cand_pool)))])

        emb_a0, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, rows_a, [], proj_w)
        rows_a1 = {l: g.clone() for l, g in rows_a.items()}; rows_a1[ell_u][u_id] = gamma_val
        emb_a1, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, rows_a1, [], proj_w)

        emb_b0, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, rows_b, [], proj_w)
        rows_b1 = {l: g.clone() for l, g in rows_b.items()}; rows_b1[ell_u][u_id] = gamma_val
        emb_b1, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, rows_b1, [], proj_w)

        rec_a = {"gamma_rows": {l: g.cpu() for l, g in rows_a.items()}}
        rec_b = {"gamma_rows": {l: g.cpu() for l, g in rows_b.items()}}
        z_ctx, g_ctx, l_ctx, m_ctx = _pack_context_z_and_gamma_batch([rec_a, rec_b], z_table_dev, active_layers, device)
        z_u_pair = z_table_dev[ell_u][u_id].view(1, 1, -1).expand(2, 1, -1)

        p_out = jepa.predictor(
            h0_tokens=h0.expand(2, -1, -1),
            z_context_set=z_ctx, gamma_context_set=g_ctx,
            ctx_layer_ids=l_ctx, ctx_valid_mask=m_ctx,
            cand_layer_ids=torch.tensor([ell_u, ell_u], dtype=torch.long, device=device),
            cand_gamma=torch.tensor([gamma_val, gamma_val], dtype=torch.float32, device=device),
            z_candidates=z_u_pair, probe_type="final_embed",
        )["pred_delta"].squeeze(1) * rms_final

        pred_shifts.append((p_out[0] - p_out[1]).cpu())
        true_shifts.append(((emb_a1 - emb_a0) - (emb_b1 - emb_b0)).cpu())

    return compute_vector_prediction_metrics(torch.stack(pred_shifts, 0), torch.stack(true_shifts, 0)) if pred_shifts else {}


@torch.no_grad()
def evaluate_s2_2_functional_replacement_error(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    jepa: InterventionHyperbolicJEPA,
    coord_bank: Dict[int, Dict[str, Any]],
    h_ref_by_layer: Dict[int, torch.Tensor],
    test_datasets: Dict[str, Any],
    active_layers: List[int],
    cfg: UnifiedExperimentConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Measures real substitution error for matched legal candidate pools at every radius."""
    rng = np.random.default_rng(cfg.stage2.seed + 909)
    projection = base_bundle.visual_projection_weight.to(device=device, dtype=torch.float32)
    z_table = {ell: entry["lorentz_z"].to(device) for ell, entry in coord_bank.items()}
    errors: Dict[str, List[Tuple[float, float]]] = {
        "lorentz_nearest": [], "jepa_all_candidates": [], "raw_response_nearest": [],
        "euclidean_tangent_nearest": [], "random": [],
    }
    scale_counts: Dict[float, List[int]] = {radius: [] for radius in cfg.stage2.multiscale_radii}
    for radius in scale_counts:
        errors[f"jepa_radius_{radius:g}"] = []
    pool_sizes = []

    for _ in range(cfg.stage2.replace_eval_pairs):
        ds = test_datasets[str(rng.choice(list(test_datasets)))]
        px = ds[int(rng.integers(len(ds)))][0].float().unsqueeze(0).to(device)
        ell = int(rng.choice(active_layers))
        gamma = float(rng.uniform(cfg.stage2.gamma_min, cfg.stage2.gamma_max))
        _, rows, removed = _sample_initial_weighted_combination(
            dictionary, active_layers, ell, rng, cfg.stage2.removal_min_k,
            cfg.stage2.removal_max_k, cfg.stage2.gamma_min, cfg.stage2.gamma_max, device
        )
        if not removed:
            continue
        target = removed[0]
        layer = dictionary.layers[ell]
        clones = (layer.r == layer.r[target]).all(dim=-1)
        clones &= (layer.w == layer.w[target]).all(dim=-1) & (layer.b1 == layer.b1[target])
        eligible = (layer.mask_matrix.any(dim=0) & (rows[ell] == 0) & ~clones).nonzero(as_tuple=True)[0]
        if not eligible.numel():
            continue
        pool_sizes.append(int(eligible.numel()))

        z_target = z_table[ell][target:target+1]
        z_pool = z_table[ell].index_select(0, eligible)
        lor_dist = lorentz_pairwise_distance(z_target, z_pool, c=cfg.stage2.curvature).squeeze(0)
        tangent_distance = (
            lorentz_log_origin(z_pool, c=cfg.stage2.curvature)
            - lorentz_log_origin(z_target, c=cfg.stage2.curvature)
        ).square().sum(dim=-1)

        z_ctx, g_ctx, l_ctx, m_ctx = _pack_context_z_and_gamma_batch(
            [{"gamma_rows": rows}], z_table, active_layers, device
        )
        queries, values = jepa.predictor.build_queries_and_values(
            h0_tokens=_extract_h0_base_tokens(base_bundle.base_vision, px),
            z_context_set=z_ctx, gamma_context_set=g_ctx, ctx_layer_ids=l_ctx, ctx_valid_mask=m_ctx,
            cand_layer_ids=torch.tensor([ell], device=device),
            cand_gamma=torch.tensor([gamma], device=device), probe_type="final_embed",
        )
        target_prediction = jepa.predictor.readout_fermi_dirac(queries, values, z_target)["pred_delta"]
        delta_distance = torch.cat([
            (jepa.predictor.readout_fermi_dirac(queries, values, z)["pred_delta"] - target_prediction)
            .square().sum(dim=-1).squeeze(0)
            for z in z_pool.split(512)
        ])
        h_ref = h_ref_by_layer[ell].to(device)
        raw_distance = torch.cat([
            compute_functional_distance_stats(
                h_ref, layer.r[target:target+1], layer.b1[target:target+1], layer.w[target:target+1],
                layer.r[ids], layer.b1[ids], layer.w[ids],
            )["rel_dist"].squeeze(0)
            for ids in eligible.split(512)
        ])

        positions = {
            "lorentz_nearest": int(lor_dist.argmin()), "jepa_all_candidates": int(delta_distance.argmin()),
            "raw_response_nearest": int(raw_distance.argmin()), "euclidean_tangent_nearest": int(tangent_distance.argmin()),
            "random": int(rng.integers(len(eligible))),
        }
        for radius, counts in scale_counts.items():
            nearby = lor_dist <= radius
            counts.append(int(nearby.sum()))
            if nearby.any():
                positions[f"jepa_radius_{radius:g}"] = int(delta_distance.masked_fill(~nearby, torch.inf).argmin())

        base_emb, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, rows, [], projection)
        true_deltas = {}
        for idx in {target, *(int(eligible[pos]) for pos in positions.values())}:
            intervention = dict(rows)
            intervention[ell] = rows[ell].clone()
            intervention[ell][idx] = gamma
            out, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, intervention, [], projection)
            true_deltas[idx] = (out - base_emb).double()
        truth = true_deltas[target]
        energy = truth.square().sum().item()
        for method, pos in positions.items():
            error = (truth - true_deltas[int(eligible[pos])]).square().sum().item()
            errors[method].append((error, energy))

    result = {}
    for method, measurements in errors.items():
        total_error = sum(error for error, _ in measurements)
        total_energy = sum(energy for _, energy in measurements)
        result[method] = {
            "num_contexts": len(measurements),
            "mean_squared_substitution_error": total_error / len(measurements) if measurements else None,
            "relative_error": total_error / total_energy if total_energy else None,
        }
    return {
        "requested_contexts": cfg.stage2.replace_eval_pairs,
        "num_evaluated_contexts": len(pool_sizes),
        "legal_pool_size_mean": _mean(pool_sizes),
        "methods": result,
        "region_neighborhoods": {
            f"radius_{radius:g}": {
                "contexts": len(counts), "nonempty_contexts": sum(n > 0 for n in counts),
                "mean_candidate_count": _mean(counts), "max_candidate_count": max(counts, default=0),
            }
            for radius, counts in scale_counts.items()
        },
    }


@torch.no_grad()
def evaluate_s2_4_strength_sweep_and_cumulative_rollout(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    jepa: InterventionHyperbolicJEPA,
    z_table_dev: Dict[int, torch.Tensor],
    test_datasets: Dict[str, Any],
    active_layers: List[int],
    rms_final: float,
    cfg: UnifiedExperimentConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """S2.4:
    (a) Fixed-(x, S, u) strength sweep over gamma in {0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5}
        verifying smooth nonlinear response tracking across strengths;
    (b) Multi-step cumulative group assembly sum_{k=0}^{G-1} D_hat_{S_k, u_k, gamma} vs. F(S_G) - F(S_0).
    """
    rng = np.random.default_rng(cfg.stage2.seed + 1414)
    proj_w = base_bundle.visual_projection_weight.to(device=device, dtype=torch.float32)
    tasks = list(dictionary.registered_tasks)
    gamma_grid = sorted({0.0, 1.0, *np.linspace(cfg.stage2.gamma_min, cfg.stage2.gamma_max, 6).tolist()})

    # (a) Fixed (x, S, u) gamma sweep across 16 test contexts
    curve_spearmans: List[float | None] = []
    per_gamma_preds: Dict[float, List[torch.Tensor]] = {g: [] for g in gamma_grid}
    per_gamma_trues: Dict[float, List[torch.Tensor]] = {g: [] for g in gamma_grid}

    for _c_i in range(16):
        t_pick = tasks[int(rng.integers(0, len(tasks)))]
        ds = test_datasets[t_pick]
        px = ds[int(rng.integers(0, len(ds)))][0].float().unsqueeze(0).to(device)
        h0 = _extract_h0_base_tokens(base_bundle.base_vision, px)
        ell_u = int(active_layers[int(rng.integers(0, len(active_layers)))])

        _, s_rows, removed_ids = _sample_initial_weighted_combination(
            dictionary, active_layers, ell_u, rng, cfg.stage2.removal_min_k, cfg.stage2.removal_max_k, cfg.stage2.gamma_min, cfg.stage2.gamma_max, device
        )
        if not removed_ids:
            continue
        u_id = int(removed_ids[0])
        emb_s, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, s_rows, [], proj_w)

        rec_s = {"gamma_rows": {l: g.cpu() for l, g in s_rows.items()}}
        z_ctx_1, g_ctx_1, l_ctx_1, m_ctx_1 = _pack_context_z_and_gamma_batch([rec_s], z_table_dev, active_layers, device)
        n_g = len(gamma_grid)

        p_out = jepa.predictor(
            h0_tokens=h0.expand(n_g, -1, -1),
            z_context_set=z_ctx_1.expand(n_g, -1, -1),
            gamma_context_set=g_ctx_1.expand(n_g, -1),
            ctx_layer_ids=l_ctx_1.expand(n_g, -1),
            ctx_valid_mask=m_ctx_1.expand(n_g, -1),
            cand_layer_ids=torch.full((n_g,), ell_u, dtype=torch.long, device=device),
            cand_gamma=torch.tensor(gamma_grid, dtype=torch.float32, device=device),
            z_candidates=z_table_dev[ell_u][u_id].view(1, 1, -1).expand(n_g, 1, -1),
            probe_type="final_embed",
        )["pred_delta"].squeeze(1).cpu() * rms_final  # [n_g, 512]

        t_norms_c, p_norms_c = [], []
        for g_idx, g_val in enumerate(gamma_grid):
            if g_val == 0.0:
                d_true = torch.zeros_like(emb_s).cpu()
            else:
                r_plus = {l: g.clone() for l, g in s_rows.items()}
                r_plus[ell_u][u_id] = g_val
                e_p, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, r_plus, [], proj_w)
                d_true = (e_p - emb_s).cpu()
            per_gamma_preds[g_val].append(p_out[g_idx])
            per_gamma_trues[g_val].append(d_true)
            p_norms_c.append(float(p_out[g_idx].norm().item()))
            t_norms_c.append(float(d_true.norm().item()))

        curve_spearmans.append(_spearman_corr(np.array(p_norms_c), np.array(t_norms_c)))

    per_gamma_summary = {}
    for g_val in gamma_grid:
        if not per_gamma_preds[g_val]:
            continue
        pm = torch.stack(per_gamma_preds[g_val], 0)
        tm = torch.stack(per_gamma_trues[g_val], 0)
        if g_val == 0.0:
            per_gamma_summary["gamma_0.00"] = {"pred_max_abs": float(pm.abs().max().item())}
        else:
            linear = g_val * torch.stack(per_gamma_trues[1.0])
            per_gamma_summary[f"gamma_{g_val:.6g}"] = {
                **compute_vector_prediction_metrics(pm, tm),
                "unit_strength_linear_baseline_mse": (linear - tm).square().sum(dim=-1).mean().item(),
            }

    # Cumulative error on successive interventions drawn across layers.
    cum_steps = cfg.stage2.rollout_group_steps
    cross_layer_by_step = {step: 0 for step in range(1, cum_steps + 1)}
    cum_preds_by_step: Dict[int, List[torch.Tensor]] = {s: [] for s in range(1, cum_steps + 1)}
    cum_trues_by_step: Dict[int, List[torch.Tensor]] = {s: [] for s in range(1, cum_steps + 1)}

    for _r_i in range(16):
        t_pick = tasks[int(rng.integers(0, len(tasks)))]
        ds = test_datasets[t_pick]
        px = ds[int(rng.integers(0, len(ds)))][0].float().unsqueeze(0).to(device)
        h0 = _extract_h0_base_tokens(base_bundle.base_vision, px)
        ell_u = int(active_layers[int(rng.integers(0, len(active_layers)))])
        g_shared = round(float(rng.uniform(cfg.stage2.gamma_min, cfg.stage2.gamma_max)), 4)

        _, cur_rows, _ = _sample_initial_weighted_combination(
            dictionary, active_layers, ell_u, rng, cfg.stage2.removal_min_k, cfg.stage2.removal_max_k,
            cfg.stage2.gamma_min, cfg.stage2.gamma_max, device,
        )
        emb_s0, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, cur_rows, [], proj_w)
        cum_d_hat = torch.zeros_like(emb_s0, device="cpu")
        layers_used = set()
        for s_k in range(1, cum_steps + 1):
            pools = {
                ell: ((cur_rows[ell] == 0) & dictionary.layers[ell].mask_matrix.any(dim=0))
                .nonzero(as_tuple=True)[0].tolist()
                for ell in active_layers
            }
            eligible_layers = [ell for ell, pool in pools.items() if pool]
            if not eligible_layers:
                break
            ell_u = int(rng.choice(eligible_layers))
            u_k = int(rng.choice(pools[ell_u]))
            layers_used.add(ell_u)
            rec_cur = {"gamma_rows": {l: g.cpu() for l, g in cur_rows.items()}}
            zc, gc, lc, mc = _pack_context_z_and_gamma_batch([rec_cur], z_table_dev, active_layers, device)
            d_step_hat = jepa.predictor(
                h0_tokens=h0, z_context_set=zc, gamma_context_set=gc, ctx_layer_ids=lc, ctx_valid_mask=mc,
                cand_layer_ids=torch.tensor([ell_u], dtype=torch.long, device=device),
                cand_gamma=torch.tensor([g_shared], dtype=torch.float32, device=device),
                z_candidates=z_table_dev[ell_u][u_k].view(1, 1, -1),
                probe_type="final_embed",
            )["pred_delta"].view(-1).cpu() * rms_final

            cum_d_hat = cum_d_hat + d_step_hat
            cur_rows[ell_u][u_k] = g_shared
            emb_sk, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, px, cur_rows, [], proj_w)

            cross_layer_by_step[s_k] += len(layers_used) > 1
            cum_preds_by_step[s_k].append(cum_d_hat.clone())
            cum_trues_by_step[s_k].append((emb_sk - emb_s0).cpu())

    cum_summary = {
        f"after_{s_k}_primitives": compute_vector_prediction_metrics(
            torch.stack(cum_preds_by_step[s_k], 0), torch.stack(cum_trues_by_step[s_k], 0)
        )
        for s_k in range(1, cum_steps + 1)
        if cum_preds_by_step[s_k]
    }
    return {
        "fixed_context_gamma_sweep": {
            "within_curve_norm_spearman_mean": _mean(curve_spearmans),
            "per_gamma": per_gamma_summary,
        },
        "cumulative_sequential_group_rollout": cum_summary,
        "cross_layer_contexts_by_step": cross_layer_by_step,
    }


@torch.no_grad()
def evaluate_s2_5_and_s2_6_multitask_gain_and_writeback(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    jepa: InterventionHyperbolicJEPA,
    coord_bank: Dict[int, Dict[str, Any]],
    test_datasets: Dict[str, Any],
    active_layers: List[int],
    rms_final: float,
    cfg: UnifiedExperimentConfig,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """S2.5 (Multi-task probe-set gain vector G_hat(u, gamma | S) in R^T & unified multi-task group)
    and S2.6 (Weighted assembly vs. physical native QuickGELU MLP writeback equivalence).
    """
    rng = np.random.default_rng(cfg.stage2.seed + 1717)
    proj_w = base_bundle.visual_projection_weight.to(device=device, dtype=torch.float32)
    z_table_dev = {ell: coord_bank[ell]["lorentz_z"].to(device=device, dtype=torch.float32) for ell in range(cfg.num_layers)}
    tasks = list(dictionary.registered_tasks)

    # Probe image sets D_t^{probe} (8 images per task) + independent evaluation image sets D_t^{eval} (64 per task)
    n_prb = 8
    probe_px_by_task: Dict[str, torch.Tensor] = {}
    eval_px_by_task: Dict[str, torch.Tensor] = {}
    h0_probe_by_task: Dict[str, torch.Tensor] = {}
    tea_probe_by_task: Dict[str, torch.Tensor] = {}
    tea_eval_by_task: Dict[str, torch.Tensor] = {}

    for t in tasks:
        ds = test_datasets[t]
        if len(ds) < 2:
            return {"note": f"Task {t} has too few images for disjoint probe and evaluation sets",
                    "num_images": len(ds)}, {"num_samples": 0}
        order = rng.permutation(len(ds)).tolist()
        n_probe = min(n_prb, len(ds) // 2)
        p_px = torch.stack([ds[i][0].float() for i in order[:n_probe]]).to(device)
        e_px = torch.stack([ds[i][0].float() for i in order[n_probe:n_probe + 64]]).to(device)
        probe_px_by_task[t] = p_px
        eval_px_by_task[t] = e_px
        h0_probe_by_task[t] = _extract_h0_base_tokens(base_bundle.base_vision, p_px)
        tea_probe_by_task[t] = _extract_task_teacher_embeds_on_image(base_bundle, dictionary, p_px, proj_w)[t].to(device)
        tea_eval_by_task[t] = _extract_task_teacher_embeds_on_image(base_bundle, dictionary, e_px, proj_w)[t].to(device)

    # Part A: Verify Multi-Task Gain Vector G_hat(u, gamma | S) in R^{K x T} across 12 hybrid contexts
    per_task_spearmans: Dict[str, List[float | None]] = {t: [] for t in tasks}
    joint_mean_spearmans: List[float | None] = []
    joint_top1_hits: List[float] = []
    realized_joint_jepa, realized_joint_oracle, realized_joint_rand = [], [], []

    for _trial in range(12):
        ell_u = int(active_layers[int(rng.integers(0, len(active_layers)))])
        g_val = round(float(rng.uniform(cfg.stage2.gamma_min, cfg.stage2.gamma_max)), 4)
        _, s_rows, rem_ids = _sample_initial_weighted_combination(
            dictionary, active_layers, ell_u, rng, cfg.stage2.removal_min_k, cfg.stage2.removal_max_k, cfg.stage2.gamma_min, cfg.stage2.gamma_max, device
        )
        dl = dictionary.layers[ell_u]
        avail = torch.nonzero((s_rows[ell_u] == 0.0) & dl.mask_matrix.any(dim=0), as_tuple=False).squeeze(-1).cpu().numpy().tolist()
        cands = list(dict.fromkeys(rem_ids[:3] + rng.choice(np.array(avail, dtype=np.int64), size=min(8, len(avail)), replace=False).tolist()))[:8]
        if not cands:
            continue

        cur_probe_embs = {
            t: _run_weighted_skeleton_forward(base_bundle, dictionary, probe_px_by_task[t], s_rows, [], proj_w)[0]
            for t in tasks
        }
        pred_res = predict_multitask_gain_vectors(
            predictor=jepa.predictor, z_table_dev=z_table_dev, task_names=tasks,
            h0_by_task=h0_probe_by_task, cur_embeds_by_task=cur_probe_embs,
            teacher_embeds_by_task=tea_probe_by_task, cur_gamma_rows=s_rows,
            active_layers=active_layers, target_layer_idx=ell_u,
            candidate_ids=cands, shared_gamma=g_val, rms_final=rms_final,
        )
        g_hat_mat = pred_res["gain_matrix"].cpu().numpy()  # [K, T]

        # Ground-truth multi-task gain matrix G_true in R^{K x T}
        g_true_rows = []
        for u_id in cands:
            r_plus = {l: g.clone() for l, g in s_rows.items()}
            r_plus[ell_u][u_id] = g_val
            row_t = []
            for t in tasks:
                e_b = (cur_probe_embs[t] - tea_probe_by_task[t]).pow(2).sum(-1).mean().item()
                f_a, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, probe_px_by_task[t], r_plus, [], proj_w)
                e_a = (f_a - tea_probe_by_task[t]).pow(2).sum(-1).mean().item()
                row_t.append(e_b - e_a)
            g_true_rows.append(row_t)
        g_true_mat = np.array(g_true_rows, dtype=np.float64)  # [K, T]

        for t_i, t in enumerate(tasks):
            per_task_spearmans[t].append(_spearman_corr(g_hat_mat[:, t_i], g_true_mat[:, t_i]))

        joint_hat = g_hat_mat.mean(axis=-1)
        joint_true = g_true_mat.mean(axis=-1)
        joint_mean_spearmans.append(_spearman_corr(joint_hat, joint_true))
        best_hat = int(np.argmax(joint_hat))
        best_true = int(np.argmax(joint_true))
        joint_top1_hits.append(1.0 if best_hat == best_true else 0.0)
        realized_joint_jepa.append(float(joint_true[best_hat]))
        realized_joint_oracle.append(float(joint_true[best_true]))
        realized_joint_rand.append(float(np.mean(joint_true)))

    # Part B: Assemble ONE unified shared-strength group (gamma = 0.85) improving BOTH tasks & verify S2.6 native writeback!
    shared_gamma = (cfg.stage2.gamma_min + cfg.stage2.gamma_max) / 2
    group_k = cfg.stage2.rollout_group_steps
    hybrid_start: Dict[int, torch.Tensor] = {}
    cand_pools_mt: Dict[int, List[int]] = {}
    rnd_mt_rows: Dict[int, torch.Tensor] = {}

    for ell in active_layers:
        dl = dictionary.layers[ell]
        # Start from shared intersection + balanced half-and-half private subset leaving `group_k` open slots
        shared_bool = dl.mask_matrix.all(dim=0)
        g_init = shared_bool.float().clone().to(device)
        slots_left = max(dictionary.native_width - int(shared_bool.sum().item()) - group_k, 0)
        per_t_quota = slots_left // max(len(tasks), 1)
        for t in tasks:
            priv_t = torch.nonzero(dl.mask_matrix[dl.task_id(t)] & (~shared_bool), as_tuple=False).squeeze(-1).cpu().numpy()
            pick_n = min(per_t_quota, len(priv_t))
            if pick_n > 0:
                picked = rng.choice(priv_t, size=pick_n, replace=False)
                g_init[torch.tensor(picked, dtype=torch.long, device=device)] = 1.0
        hybrid_start[ell] = g_init

        avail_mt = torch.nonzero((g_init == 0.0) & dl.mask_matrix.any(dim=0), as_tuple=False).squeeze(-1).cpu().numpy().tolist()
        cand_pools_mt[ell] = rng.choice(np.array(avail_mt, dtype=np.int64), size=min(64, len(avail_mt)), replace=False).tolist() if avail_mt else []

        rnd_row = g_init.clone()
        rnd_mt_rows[ell] = rnd_row

    assembled_mt_rows = {ell: g.clone() for ell, g in hybrid_start.items()}
    for ell in active_layers:
        if not cand_pools_mt[ell]:
            continue
        init_prb_embs = {
            t: _run_weighted_skeleton_forward(base_bundle, dictionary, probe_px_by_task[t], assembled_mt_rows, [], proj_w)[0]
            for t in tasks
        }
        assembled_mt_rows, chosen = assemble_multitask_group_sequentially(
            predictor=jepa.predictor, z_table_dev=z_table_dev, task_names=tasks,
            h0_by_task=h0_probe_by_task, init_embeds_by_task=init_prb_embs,
            teacher_embeds_by_task=tea_probe_by_task, init_gamma_rows=assembled_mt_rows,
            active_layers=active_layers, target_layer_idx=ell,
            candidate_pool_ids=cand_pools_mt[ell], shared_gamma=shared_gamma,
            group_size=group_k, rms_final=rms_final, native_width=dictionary.native_width,
        )
        random_ids = rng.choice(cand_pools_mt[ell], size=len(chosen), replace=False).tolist()
        rnd_mt_rows[ell][random_ids] = shared_gamma

    # S2.6 Physical native QuickGELU `CLIPMLP` writeback (`w_i^{wb} = gamma_i * w_i`)
    wb_unified = deepcopy(base_bundle.base_vision).to(device).eval()
    dictionary.writeback_weighted_reference_skeleton_(wb_unified, assembled_mt_rows)

    per_task_mt_eval: Dict[str, Any] = {}
    s2_6_writeback: Dict[str, Any] = {}
    for t in tasks:
        ev_px = eval_px_by_task[t]
        head_w = F.normalize(base_bundle.heads[t].to(device=device, dtype=torch.float32), p=2, dim=-1)

        f_start, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, ev_px, hybrid_start, [], proj_w)
        f_rnd, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, ev_px, rnd_mt_rows, [], proj_w)
        f_proxy, _ = _run_weighted_skeleton_forward(base_bundle, dictionary, ev_px, assembled_mt_rows, [], proj_w)

        raw_wb = wb_unified(pixel_values=ev_px)
        f_wb = F.normalize(F.linear(unwrap_hf_pooled_tensor(raw_wb).float(), proj_w), p=2, dim=-1)

        logits_proxy = base_bundle.logit_scale * (f_proxy @ head_w.t())
        logits_wb = base_bundle.logit_scale * (f_wb @ head_w.t())

        err_start = float((f_start - tea_eval_by_task[t]).pow(2).sum(-1).mean().item())
        err_rnd = float((f_rnd - tea_eval_by_task[t]).pow(2).sum(-1).mean().item())
        err_wb = float((f_wb - tea_eval_by_task[t]).pow(2).sum(-1).mean().item())

        per_task_mt_eval[t] = {
            "eval_images": len(ev_px),
            "probe_images": len(probe_px_by_task[t]),
            "before_group_teacher_sq_l2": round(err_start, 7),
            "after_random_group_teacher_sq_l2": round(err_rnd, 7),
            "after_jepa_multitask_group_native_wb_sq_l2": round(err_wb, 7),
            "true_fidelity_improvement_from_unified_group": round(err_start - err_wb, 7),
        }
        emb_diff = f_proxy.double() - f_wb.double()
        log_diff = logits_proxy.double() - logits_wb.double()
        s2_6_writeback[t] = {
            "shared_strength_gamma_tested": shared_gamma,
            "embed_max_abs_diff": float(emb_diff.abs().max().item()),
            "embed_rel_l2_diff": float(emb_diff.norm().item()) / max(float(f_wb.double().norm().item()), 1e-15),
            "logits_max_abs_diff": float(log_diff.abs().max().item()),
            "logits_rel_l2_diff": float(log_diff.norm().item()) / max(float(logits_wb.double().norm().item()), 1e-15),
        }

    del wb_unified
    s2_5 = {
        "multitask_gain_vector_ranking": {
            "num_contexts": len(joint_top1_hits),
            "per_task_gain_spearman": {t: _mean(v) for t, v in per_task_spearmans.items()},
            "joint_multitask_mean_gain_spearman": _mean(joint_mean_spearmans),
            "joint_top1_best_candidate_hit_rate": _mean(joint_top1_hits),
            "mean_realized_joint_gain_jepa_pick": _mean(realized_joint_jepa),
            "mean_realized_joint_gain_random_pick": _mean(realized_joint_rand),
            "mean_realized_joint_gain_oracle_best": _mean(realized_joint_oracle),
        },
        "native_width_joint_group_experiment": {
            "per_task": per_task_mt_eval, "shared_gamma": shared_gamma,
            "requested_additions_per_layer": group_k,
            "actual_additions_by_layer": {
                layer_label(ell): int((assembled_mt_rows[ell] > 0).sum() - (hybrid_start[ell] > 0).sum())
                for ell in active_layers
            },
            "candidate_pool_sizes": {layer_label(ell): len(pool) for ell, pool in cand_pools_mt.items()},
        },
    }
    return s2_5, s2_6_writeback


@torch.no_grad()
def evaluate_auxiliary_geometry(
    dictionary: ProgressiveSharedDictionary,
    coord_bank: Dict[int, Dict[str, Any]],
    active_layers: List[int],
    cfg: UnifiedExperimentConfig,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rng = np.random.default_rng(cfg.stage2.seed + 303)
    aux_out, plot_data = {}, {}
    for ell in active_layers:
        lbl = layer_label(ell)
        dl = dictionary.layers[ell]
        entry = coord_bank[ell]
        act_ids = torch.nonzero(entry["active_any_mask"].bool(), as_tuple=False).squeeze(-1)
        n_act = int(act_ids.numel())
        if n_act == 0:
            continue
        z_act = entry["lorentz_z"].float().index_select(0, act_ids)
        rad_act = entry["hyperbolic_radius"].float().index_select(0, act_ids).numpy()
        mask_act = dl.mask_matrix.detach().cpu().index_select(1, act_ids)
        grp_arr = np.array([
            "shared" if int(mask_act[:, col].long().sum().item()) >= 2
            else f"{dl.task_names[int(torch.nonzero(mask_act[:, col], as_tuple=False)[0].item())]}_only"
            for col in range(n_act)
        ])

        n_sub = min(500, n_act)
        pick_t = torch.tensor(np.sort(rng.choice(n_act, size=n_sub, replace=False)), dtype=torch.long)
        d_lor = lorentz_pairwise_distance(z_act.index_select(0, pick_t), z_act.index_select(0, pick_t), c=cfg.stage2.curvature)
        iu, ju = torch.triu_indices(n_sub, n_sub, offset=1)
        pair_dists = d_lor[iu, ju].numpy()

        aux_out[lbl] = {
            "note": "Auxiliary diagnostic only; 2D visualization does NOT preserve full 64D geodesic distances.",
            "radius_median": round(float(np.median(rad_act)), 4),
            "radius_std": round(float(np.std(rad_act)), 4),
            "num_sampled_pairs": len(pair_dists),
            "pairwise_geodesic_median": float(np.median(pair_dists)) if len(pair_dists) else None,
            "pairwise_geodesic_std": float(np.std(pair_dists)) if len(pair_dists) else None,
        }

        v_tan = lorentz_log_origin(z_act, c=cfg.stage2.curvature)
        _u, _s, vh = torch.linalg.svd(v_tan - v_tan.mean(0, keepdim=True), full_matrices=False)
        v_2d = v_tan @ vh[:2].t()
        if v_2d.shape[-1] == 1:
            v_2d = F.pad(v_2d, (0, 1))
        v_2d_iso = v_2d * (v_tan.norm(dim=-1, keepdim=True) / v_2d.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        poin_2d = lorentz_to_poincare(lorentz_exp_origin(v_2d_iso, c=cfg.stage2.curvature), c=cfg.stage2.curvature).numpy()
        plot_data[lbl] = {"poincare_2d": poin_2d, "group_names": grp_arr}
    return aux_out, plot_data


def _try_plot_stage2_core_results(
    reports_path: Path,
    layer_tag: str,
    pred_plot_cache: Dict[str, Any],
    err_replace_summary: Dict[str, Any],
    aux_plot_cache: Dict[str, Any],
) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))

    t_n, p_n = pred_plot_cache["true_norms"], pred_plot_cache["pred_norms"]
    ax1.scatter(t_n, p_n, s=14, alpha=0.45, color="#1f77b4", edgecolors="none")
    lim = float(max(np.max(t_n, initial=1e-3), np.max(p_n, initial=1e-3))) * 1.05
    ax1.plot([0.0, lim], [0.0, lim], "--", color="#d62728", linewidth=1.4)
    ax1.set_xlim(0.0, lim)
    ax1.set_ylim(0.0, lim)
    ax1.set_xlabel("True ||D_{S, u, gamma}(x)||_2")
    ax1.set_ylabel("Predicted ||D_hat_{S, u, gamma}(x)||_2")
    ax1.set_title("S2.1: Unseen Conditional Prediction")

    methods = {
        "Lorentz NN": "lorentz_nearest", "Full-pool JEPA": "jepa_all_candidates",
        "Raw response": "raw_response_nearest", "Tangent NN": "euclidean_tangent_nearest",
        "Random": "random",
    }
    measured = [(label, err_replace_summary["methods"][key]["relative_error"]) for label, key in methods.items()]
    measured = [(label, value) for label, value in measured if value is not None]
    ax2.bar(np.arange(len(measured)), [value for _, value in measured], color="#1f77b4")
    ax2.set_xticks(np.arange(len(measured)))
    ax2.set_xticklabels([label for label, _ in measured], rotation=20)
    ax2.set_ylabel("Relative Err_replace(u, v) (Lower = Better)")
    ax2.set_title("S2.2: Functional Substitutability (Same Pool)")

    if aux_plot_cache:
        rep_lbl = sorted(aux_plot_cache.keys())[-1]
        poin = aux_plot_cache[rep_lbl]["poincare_2d"]
        grps = aux_plot_cache[rep_lbl]["group_names"]
        theta = np.linspace(0.0, 2.0 * np.pi, 200)
        ax3.plot(np.cos(theta), np.sin(theta), "--", color="#666666", linewidth=1.0)
        palette = ["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"]
        for g_i, g_name in enumerate(sorted(set(grps.tolist()))):
            m_g = grps == g_name
            ax3.scatter(poin[m_g, 0], poin[m_g, 1], s=9, alpha=0.5, label=g_name, color=palette[g_i % len(palette)], edgecolors="none")
        ax3.set_aspect("equal", "box")
        ax3.set_xlim(-1.05, 1.05)
        ax3.set_ylim(-1.05, 1.05)
        ax3.set_title(f"Aux Viz: 2D Proj ({rep_lbl}, non-isometric)")
        ax3.legend(loc="upper right", markerscale=1.8)

    fig.tight_layout()
    out_png = reports_path / f"stage2_core_audit_{layer_tag}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return str(out_png)


def run_stage2_audit(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Runs the complete official Stage 2 acceptance audit (S2.0–S2.6)."""
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage2.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    active_layers = list(parse_layer_labels(cfg.stage2.active_layers, cfg.num_layers))
    layer_tag = "_".join(f"B{l + 1}" for l in active_layers)

    cand_jepa = cfg.checkpoints_path / f"stage2_jepa_{layer_tag}.pt"
    jepa_ckpt_path = cand_jepa if cand_jepa.exists() else (cfg.checkpoints_path / "stage2_jepa_latest.pt")
    cand_coord = cfg.checkpoints_path / f"stage2_primitive_coords_{layer_tag}.pt"
    coord_ckpt_path = cand_coord if cand_coord.exists() else (cfg.checkpoints_path / "stage2_primitive_coords_latest.pt")

    jepa_pack = torch.load(jepa_ckpt_path, map_location="cpu", weights_only=False)
    coord_pack = torch.load(coord_ckpt_path, map_location="cpu", weights_only=False)
    if "model_config" not in jepa_pack:
        raise ValueError("Stage 2 artifact predates the rollout and provenance corrections. Train Stage 2 again.")
    if jepa_pack["run_id"] != coord_pack.get("run_id") or jepa_pack["active_layers"] != active_layers:
        raise ValueError("JEPA checkpoint, coordinate bank and requested active layers must correspond to one run.")
    coord_bank = coord_pack["coord_bank"]

    dict_ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_ckpt, map_location=device)
    dictionary.prune_all_unreferenced_slots_()
    base_bundle = load_frozen_base_bundle(cfg, tasks=dictionary.registered_tasks, device=device)
    base_bundle.base_vision.eval()

    meta = jepa_pack["dataset_meta"]
    expected = {
        "dictionary": _artifact_fingerprint(dictionary.state_dict()),
        "base_vision": _artifact_fingerprint(base_bundle.base_vision.state_dict()),
        "projection": _artifact_fingerprint({"projection": base_bundle.visual_projection_weight}),
        "processor": base_bundle.image_processor.to_dict() if base_bundle.image_processor else None,
        "datasets": {t: cfg.registry.hf_dataset_ids.get(t) for t in dictionary.registered_tasks},
    }
    mismatches = [key for key, value in expected.items() if meta[key] != value]
    if mismatches:
        raise ValueError(f"Stage 2 audit assets differ from training: {', '.join(mismatches)}")

    cache_path = cfg.work_path / "stage2_caches" / Path(jepa_pack["dataset_cache_path"]).name
    ds_pack = torch.load(cache_path, map_location="cpu", weights_only=False)
    if ds_pack["meta"] != meta:
        raise ValueError("Stage 2 reference and rollout cache differs from the checkpoint's training data")

    # The audit can be run independently of training CLI flags.
    cfg.stage2.curvature = jepa_pack["model_config"]["curvature"]
    cfg.stage2.gamma_min, cfg.stage2.gamma_max = meta["gamma_range"]
    cfg.stage2.rollout_group_steps = meta["rollout_group_steps"]
    cfg.stage2.candidates_per_context = meta["generation"]["candidates"]
    cfg.stage2.downstream_probes_per_context = meta["generation"]["downstream_probes"]
    cfg.stage2.removal_min_k, cfg.stage2.removal_max_k = meta["generation"]["removal_range"]
    jepa = InterventionHyperbolicJEPA(**jepa_pack["model_config"]).to(device)
    jepa.load_state_dict(jepa_pack["jepa_state_dict"], strict=True)
    jepa.eval()
    rms_final, rms_gate = float(jepa_pack["rms_final"]), float(jepa_pack["rms_gate"])

    test_datasets = {
        t: load_hf_task_splits(t, cfg, base_bundle.image_processor)[1]
        for t in dictionary.registered_tasks
    }
    z_table_dev = {ell: coord_bank[ell]["lorentz_z"].to(device) for ell in coord_bank}
    rng = np.random.default_rng(cfg.stage2.seed + 2048)
    test_pixel_pool = [
        (task, ds[i][0].float())
        for task, ds in test_datasets.items()
        for i in rng.choice(len(ds), size=min(len(ds), cfg.stage2.audit_trajectories), replace=False)
    ]
    prior_support = set(ds_pack["train_support_hashes"]) | set(ds_pack["val_support_hashes"])
    prior_weighted = set(ds_pack["train_weighted_hashes"]) | set(ds_pack["val_weighted_hashes"])
    records, support, weighted = _generate_rollout_split(
        cfg.stage2.audit_trajectories, test_pixel_pool, base_bundle, dictionary, active_layers,
        {ell: set(ids) for ell, ids in ds_pack["heldout_prims_by_layer"].items()},
        True, prior_support, prior_weighted, cfg, device, cfg.stage2.seed + 2050,
    )
    test_coverage = {
        "image_split": "dataset_test",
        "requested_trajectories": cfg.stage2.audit_trajectories,
        "observed_trajectories": len({rec["trajectory_id"] for rec in records}),
        "measured_contexts": len(records),
        "support_overlap_with_train_or_val": len(support & prior_support),
        "weighted_overlap_with_train_or_val": len(weighted & prior_weighted),
    }

    s2_0_scope = evaluate_s2_0_restricted_skeleton_scope(
        base_bundle, dictionary, test_datasets, active_layers, cfg, device
    )
    pred_pack = evaluate_s2_1_and_s2_3_predictions(
        records, jepa, dictionary, ds_pack["h_ref_by_layer"],
        active_layers, rms_final, rms_gate, max(cfg.stage2.batch_contexts, 1), device, z_table=z_table_dev,
    )
    ctx_sens = evaluate_same_primitive_context_sensitivity(
        base_bundle, dictionary, jepa, z_table_dev, test_datasets, active_layers, rms_final, cfg, device
    )
    pred_pack["s2_1"]["same_primitive_across_different_contexts"] = ctx_sens

    s2_2_replace = evaluate_s2_2_functional_replacement_error(
        base_bundle, dictionary, jepa, coord_bank, ds_pack["h_ref_by_layer"],
        test_datasets, active_layers, cfg, device,
    )
    s2_4_strength_group = evaluate_s2_4_strength_sweep_and_cumulative_rollout(
        base_bundle, dictionary, jepa, z_table_dev, test_datasets, active_layers, rms_final, cfg, device
    )
    s2_5_multitask, s2_6_writeback = evaluate_s2_5_and_s2_6_multitask_gain_and_writeback(
        base_bundle, dictionary, jepa, coord_bank, test_datasets, active_layers, rms_final, cfg, device
    )
    aux_geom, aux_plot = evaluate_auxiliary_geometry(dictionary, coord_bank, active_layers, cfg)
    fig_path = _try_plot_stage2_core_results(
        cfg.reports_path, layer_tag, pred_pack["plot_cache"], s2_2_replace, aux_plot
    )

    report = {
        "jepa_checkpoint": str(jepa_ckpt_path),
        "coordinate_bank": str(coord_ckpt_path),
        "active_layers": [layer_label(l) for l in active_layers],
        "split_isolation_verification": ds_pack.get("isolation_audit", {}),
        "independent_prediction_coverage": test_coverage,
        "diagnostic_figure": fig_path,
        "S2_0_restricted_skeleton_scope_ceiling": s2_0_scope,
        "S2_1_conditional_prediction": pred_pack["s2_1"],
        "S2_2_hyperbolic_region_substitutability_Err_replace": s2_2_replace,
        "S2_3_cross_layer_downstream_gate": pred_pack["s2_3"],
        "S2_4_strength_curve_and_cumulative_group": s2_4_strength_group,
        "S2_5_multitask_gain_vector": s2_5_multitask,
        "S2_6_native_mlp_writeback_equivalence": s2_6_writeback,
        "Auxiliary_geometry_diagnostics": aux_geom,
    }
    atomic_write_json(cfg.reports_path / f"stage2_jepa_audit_{layer_tag}.json", report)
    return report
