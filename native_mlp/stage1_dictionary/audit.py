"""Stage 1 — Official Five-Item Acceptance Audit S1.1–S1.5 (`stage1_dictionary/audit.py`).

Evaluates a saved `ProgressiveSharedDictionary` on untouched held-out `test_ds` splits across all five
official Stage 1 acceptance dimensions (without adding any training loss or modifying trunk architecture):
  - S1.1 Native Primitive Extraction: Expert MLP vs. RW decomposition & re-assembly error across B1..B12.
  - S1.2 Shared Dictionary Learning: Per-expert held-out test feature error, embed cosine, accuracy & drop,
         and top-1 prediction agreement against the initial original expert.
  - S1.3 Native Parameter Writeback: Shared dictionary forward vs. physically written-back native `CLIPMLP`
         discrepancies on both visual features and classification logits.
  - S1.4 RW Primitive Activation Diagnosis: Per-image response energy e_{l, i}(x) on the learned shared
         dictionary — local sparsity (token & image K_90, N_local), global richness (coverage, N_global),
         response regularity (same-class vs. diff-class vs. cross-task cosine on shared primitives),
         `origin_meta` pre- vs. post-sharing functional consistency, and top-response vs. random group
         ablation. Also exports `stage1_shared_dict_responses_{order_tag}.pt` for Stage 2!
  - S1.5 Dictionary Compression & Reuse Origin: Per-layer compression rate C_l = 1 - M_l / (3072 * T),
         expert usage histogram, base-delta decomposition (pretrained-unchanged reuse vs. fine-tuned
         shared capability), and 12-layer diagnostic plot.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..common.evaluation import evaluate_teacher_fidelity
from ..common.model_io import (
    FrozenBaseBundle,
    UnifiedCLIPClassifier,
    load_frozen_base_bundle,
    load_hf_task_splits,
    get_vision_encoder_layers,
    load_trained_vision_checkpoint,
)
from ..common.native_ops import (
    LayerRW,
    assemble_mlp_output,
    atomic_torch_save,
    atomic_write_json,
    compute_functional_distance_stats,
    configure_precision,
    entropy_effective_count,
    extract_rw_bank,
    k90_count,
    quick_gelu_exact,
    stream_mlp_inputs,
)
from ..config import UnifiedExperimentConfig, layer_label
from .dictionary import ProgressiveSharedDictionary


@torch.no_grad()
def _eval_s1_1_rw_extraction(
    expert_vision: Any,
    sample_pixels: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """S1.1: Verifies original expert `CLIPMLP(h)` == `assemble_mlp_output(extract_rw_bank(expert))`."""
    captured_h: Dict[int, torch.Tensor] = {}
    stream_mlp_inputs(expert_vision, sample_pixels, lambda ell, h: captured_h.__setitem__(ell, h.clone()))
    bank = extract_rw_bank(expert_vision, device=device, dtype=torch.float32)

    per_layer: Dict[str, Dict[str, float]] = {}
    max_abs_all, max_rel_all = 0.0, 0.0
    for ell, rw in enumerate(bank):
        h_ell = captured_h[ell].float()
        y_native = get_vision_encoder_layers(expert_vision)[ell].mlp(h_ell)
        y_rw = assemble_mlp_output(h_ell, rw.r, rw.b1, rw.w, rw.b2)
        diff = y_native.double() - y_rw.double()
        max_abs = float(diff.abs().max().item())
        rel_l2 = float(diff.norm().item()) / max(float(y_native.double().norm().item()), 1e-15)
        per_layer[layer_label(ell)] = {"max_abs_err": max_abs, "rel_l2_err": rel_l2}
        max_abs_all = max(max_abs_all, max_abs)
        max_rel_all = max(max_rel_all, rel_l2)

    return {
        "overall_max_abs_err": max_abs_all,
        "overall_max_rel_l2_err": max_rel_all,
        "per_layer": per_layer,
    }


@torch.no_grad()
def _eval_s1_3_writeback_and_test_sq_l2(
    base_vision: Any,
    dictionary: ProgressiveSharedDictionary,
    wb_clf: UnifiedCLIPClassifier,
    teacher_clf: UnifiedCLIPClassifier,
    test_ds: Any,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    task: str,
) -> Tuple[float, Dict[str, float]]:
    """Computes full test-set feature squared-L2 and S1.3 dictionary-vs-writeback feature & logits errors."""
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    wb_clf.eval().to(device)
    teacher_clf.eval().to(device)

    sq_l2_sum = 0.0
    total = 0
    s1_3_metrics: Dict[str, float] = {}

    for b_idx, (pixels, _labels) in enumerate(loader):
        px = pixels.to(device=device, dtype=torch.float32)
        wb_emb = wb_clf.forward_image_embeds(px)
        tea_emb = teacher_clf.forward_image_embeds(px)
        sq_l2_sum += float((wb_emb - tea_emb).pow(2).sum(dim=-1).sum().item())
        total += int(px.shape[0])

        if b_idx == 0:
            wb_logits = wb_clf.logit_scale * F.linear(wb_emb, wb_clf.zeroshot_head_weight)
            with dictionary.bind_to_vision_model(base_vision, task) as bound_vision:
                dict_clf = UnifiedCLIPClassifier(
                    bound_vision,
                    wb_clf.visual_projection_weight,
                    wb_clf.zeroshot_head_weight,
                    logit_scale=wb_clf.logit_scale,
                ).to(device)
                dict_emb = dict_clf.forward_image_embeds(px)
                dict_logits = dict_clf.logit_scale * F.linear(dict_emb, dict_clf.zeroshot_head_weight)

            emb_diff = dict_emb.double() - wb_emb.double()
            log_diff = dict_logits.double() - wb_logits.double()
            pred_match = float((dict_logits.argmax(dim=-1) == wb_logits.argmax(dim=-1)).float().mean().item())
            s1_3_metrics = {
                "num_verified_images": int(px.shape[0]),
                "embed_max_abs_diff": float(emb_diff.abs().max().item()),
                "embed_rel_l2_diff": float(emb_diff.norm().item()) / max(float(wb_emb.double().norm().item()), 1e-15),
                "logits_max_abs_diff": float(log_diff.abs().max().item()),
                "logits_rel_l2_diff": float(log_diff.norm().item()) / max(float(wb_logits.double().norm().item()), 1e-15),
                "top1_prediction_exact_match_rate": pred_match,
            }

    return round(sq_l2_sum / max(total, 1), 7), s1_3_metrics


@torch.no_grad()
def _pairwise_profile_cosines(
    sqrt_energy: torch.Tensor,
    task_ids: torch.Tensor,
    class_labels: torch.Tensor,
    max_pairs: int = 4096,
    seed: int = 42,
) -> Dict[str, float]:
    """Computes image-pair cosine similarity on L2-normalized sqrt(e(x)) profiles."""
    n = int(sqrt_energy.shape[0])
    if n < 4 or int(sqrt_energy.shape[1]) == 0:
        return {"same_task_same_class_cos": 0.0, "same_task_diff_class_cos": 0.0, "cross_task_cos": 0.0}

    normed = F.normalize(sqrt_energy.float(), p=2, dim=-1)
    sim_mat = (normed @ normed.t()).cpu()
    t_cpu = task_ids.cpu()
    y_cpu = class_labels.cpu()

    iu, ju = torch.triu_indices(n, n, offset=1)
    same_t = t_cpu[iu] == t_cpu[ju]
    same_c = same_t & (y_cpu[iu] == y_cpu[ju])
    diff_c = same_t & (y_cpu[iu] != y_cpu[ju])
    cross_t = ~same_t

    rng = np.random.default_rng(seed)

    def _mean_for(mask: torch.Tensor) -> float:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return 0.0
        if int(idx.numel()) > max_pairs:
            pick = rng.choice(int(idx.numel()), size=max_pairs, replace=False)
            idx = idx[torch.tensor(pick, dtype=torch.long)]
        vals = sim_mat[iu[idx], ju[idx]]
        return round(float(vals.mean().item()), 5)

    return {
        "same_task_same_class_cos": _mean_for(same_c),
        "same_task_diff_class_cos": _mean_for(diff_c),
        "cross_task_cos": _mean_for(cross_t),
    }


@torch.no_grad()
def _eval_top_vs_random_ablation(
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    diag_pixels_by_task: Dict[str, torch.Tensor],
    diag_labels_by_task: Dict[str, torch.Tensor],
    per_task_layer_mean_energy: Dict[str, List[torch.Tensor]],
    device: torch.device,
    ablate_k_per_layer: int = 64,
    num_random_trials: int = 3,
) -> Dict[str, Any]:
    """Compares ablating Top-K high-response active primitives per layer vs. equal-size random ablation."""
    out: Dict[str, Any] = {}
    rng = np.random.default_rng(2026)

    for task, px_cpu in diag_pixels_by_task.items():
        px = px_cpu.to(device=device, dtype=torch.float32)
        lbl = diag_labels_by_task[task].to(device=device)
        head_w = F.normalize(base_bundle.heads[task].to(device=device, dtype=torch.float32), p=2, dim=-1)

        with dictionary.bind_to_vision_model(base_bundle.base_vision, task) as bv:
            clf_full = UnifiedCLIPClassifier(
                bv, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
            ).to(device)
            emb_full = clf_full.forward_image_embeds(px)
            acc_full = float(((clf_full.logit_scale * (emb_full @ head_w.t())).argmax(-1) == lbl).float().mean().item())

        # 1) Top-K high-response active primitives per layer
        top_masks: Dict[int, torch.Tensor] = {}
        for ell, layer in enumerate(dictionary.layers):
            tid = layer.task_id(task)
            m_row = layer.mask_matrix[tid].clone()
            act_ids = torch.nonzero(m_row, as_tuple=False).squeeze(-1)
            e_mean = per_task_layer_mean_energy[task][ell].to(act_ids.device)
            act_e = e_mean.index_select(0, act_ids)
            k_eff = min(ablate_k_per_layer, int(act_ids.numel()))
            top_pos = torch.topk(act_e, k=k_eff, largest=True).indices
            drop_ids = act_ids.index_select(0, top_pos)
            m_row[drop_ids] = False
            top_masks[ell] = m_row

        with dictionary.bind_to_vision_model(base_bundle.base_vision, task, trial_masks=top_masks) as bv:
            clf_top = UnifiedCLIPClassifier(
                bv, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
            ).to(device)
            emb_top = clf_top.forward_image_embeds(px)
            acc_top = float(((clf_top.logit_scale * (emb_top @ head_w.t())).argmax(-1) == lbl).float().mean().item())
        top_shift = float((emb_top - emb_full).pow(2).sum(dim=-1).mean().item())

        # 2) Equal-size random active primitive ablation (averaged over `num_random_trials`)
        rand_shifts, rand_acc_drops = [], []
        for _r in range(num_random_trials):
            rand_masks: Dict[int, torch.Tensor] = {}
            for ell, layer in enumerate(dictionary.layers):
                tid = layer.task_id(task)
                m_row = layer.mask_matrix[tid].clone()
                act_cpu = torch.nonzero(m_row, as_tuple=False).squeeze(-1).cpu().numpy()
                k_eff = min(ablate_k_per_layer, len(act_cpu))
                picked = rng.choice(act_cpu, size=k_eff, replace=False)
                m_row[torch.tensor(picked, dtype=torch.long, device=m_row.device)] = False
                rand_masks[ell] = m_row

            with dictionary.bind_to_vision_model(base_bundle.base_vision, task, trial_masks=rand_masks) as bv:
                clf_rnd = UnifiedCLIPClassifier(
                    bv, base_bundle.visual_projection_weight, head_w, base_bundle.logit_scale
                ).to(device)
                emb_rnd = clf_rnd.forward_image_embeds(px)
                acc_rnd = float(((clf_rnd.logit_scale * (emb_rnd @ head_w.t())).argmax(-1) == lbl).float().mean().item())
            rand_shifts.append(float((emb_rnd - emb_full).pow(2).sum(dim=-1).mean().item()))
            rand_acc_drops.append(acc_full - acc_rnd)

        mean_rand_shift = float(np.mean(rand_shifts))
        out[task] = {
            "ablated_primitives_per_layer": ablate_k_per_layer,
            "baseline_diag_acc": round(acc_full, 5),
            "top_response_ablation_feature_sq_l2_shift": round(top_shift, 6),
            "top_response_ablation_acc_drop": round(acc_full - acc_top, 5),
            "random_ablation_feature_sq_l2_shift_mean": round(mean_rand_shift, 6),
            "random_ablation_acc_drop_mean": round(float(np.mean(rand_acc_drops)), 5),
            "top_vs_random_feature_shift_ratio": round(top_shift / max(mean_rand_shift, 1e-12), 3),
        }
    return out


@torch.no_grad()
def _eval_s1_4_and_s1_5_diagnostics(
    cfg: UnifiedExperimentConfig,
    base_bundle: FrozenBaseBundle,
    dictionary: ProgressiveSharedDictionary,
    orig_expert_banks: Dict[str, List[LayerRW]],
    test_datasets: Dict[str, Any],
    device: torch.device,
    order_tag: str,
    diag_images_per_task: int = 200,
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Computes S1.4 RW primitive activation diagnosis, S1.5 compression breakdown, and saves Stage 2 tensor pack."""
    tasks = list(dictionary.registered_tasks)
    num_tasks = len(tasks)
    base_bank = extract_rw_bank(base_bundle.base_vision, device=device, dtype=torch.float32)

    # Sample deterministic diagnostic test subsets per task
    rng = np.random.default_rng(cfg.stage1.seed + 777)
    diag_pixels_by_task: Dict[str, torch.Tensor] = {}
    diag_labels_by_task: Dict[str, torch.Tensor] = {}

    per_layer_h_probe: List[List[torch.Tensor]] = [[] for _ in range(cfg.num_layers)]
    # Store whole-image energy e_{l, i}(x) across all tasks' diagnostic images: per layer -> [N_all, M_l]
    per_layer_img_energies: List[List[torch.Tensor]] = [[] for _ in range(cfg.num_layers)]
    per_layer_tok_k90_active: List[List[float]] = [[] for _ in range(cfg.num_layers)]
    per_layer_img_k90_active: List[List[float]] = [[] for _ in range(cfg.num_layers)]
    per_task_layer_mean_energy: Dict[str, List[torch.Tensor]] = {
        t: [torch.zeros(dictionary.layers[ell].capacity) for ell in range(cfg.num_layers)] for t in tasks
    }

    all_task_ids: List[int] = []
    all_class_labels: List[int] = []

    for t_idx, task in enumerate(tasks):
        ds = test_datasets[task]
        n_pick = min(diag_images_per_task, len(ds))
        pick_ids = rng.choice(len(ds), size=n_pick, replace=False).tolist()
        loader = DataLoader(Subset(ds, pick_ids), batch_size=32, shuffle=False, num_workers=cfg.stage1.num_workers)

        px_acc, lbl_acc = [], []
        task_img_e_sum = [torch.zeros(dictionary.layers[ell].capacity, dtype=torch.float64) for ell in range(cfg.num_layers)]

        with dictionary.bind_to_vision_model(base_bundle.base_vision, task) as bound_vision:
            for px_b, lbl_b in loader:
                px_acc.append(px_b.float())
                lbl_acc.append(lbl_b.long())
                all_task_ids.extend([t_idx] * int(lbl_b.numel()))
                all_class_labels.extend(lbl_b.long().tolist())

                captured_h: Dict[int, torch.Tensor] = {}
                stream_mlp_inputs(
                    bound_vision,
                    px_b.to(device=device, dtype=torch.float32),
                    lambda ell, h: captured_h.__setitem__(ell, h.detach()),
                )

                for ell in range(cfg.num_layers):
                    layer = dictionary.layers[ell]
                    h_ell = captured_h[ell].float()  # [B, 197, 768]
                    if len(per_layer_h_probe[ell]) < 8:
                        per_layer_h_probe[ell].append(h_ell[:8].reshape(-1, h_ell.shape[-1]).cpu())

                    # Exact dictionary primitive energy: e_{l, i, tau}(x) = ||w_{l,i}||^2 * sigma(r_{l,i}^T h + b_{l,i})^2
                    w_sq = (layer.w.detach().float() ** 2).sum(dim=-1)               # [M_l]
                    act = quick_gelu_exact(F.linear(h_ell, layer.r.detach().float(), layer.b1.detach().float()))
                    e_tok_all = (act * act) * w_sq[None, None, :]                    # [B, 197, M_l]
                    e_img_all = e_tok_all.sum(dim=1)                                 # [B, M_l]

                    per_layer_img_energies[ell].append(e_img_all.cpu())
                    task_img_e_sum[ell] += e_img_all.double().sum(dim=0).cpu()

                    # Task-active local sparsity (on the 3,072 primitives selected by `task`)
                    act_idx = layer.active_indices_for_task(task)
                    e_tok_act = e_tok_all.index_select(-1, act_idx).reshape(-1, int(act_idx.numel()))
                    e_img_act = e_img_all.index_select(-1, act_idx)
                    per_layer_tok_k90_active[ell].append(float(k90_count(e_tok_act[:512]).float().mean().item()))
                    per_layer_img_k90_active[ell].append(float(k90_count(e_img_act).float().mean().item()))

        diag_pixels_by_task[task] = torch.cat(px_acc, dim=0)
        diag_labels_by_task[task] = torch.cat(lbl_acc, dim=0)
        for ell in range(cfg.num_layers):
            per_task_layer_mean_energy[task][ell] = (task_img_e_sum[ell] / max(n_pick, 1)).float()

    task_ids_tensor = torch.tensor(all_task_ids, dtype=torch.long)
    class_labels_tensor = torch.tensor(all_class_labels, dtype=torch.long)

    s1_4_per_layer: Dict[str, Any] = {}
    s1_5_per_layer: Dict[str, Any] = {}
    stage2_export_layers: List[Dict[str, Any]] = []

    for ell in range(cfg.num_layers):
        lbl = layer_label(ell)
        layer = dictionary.layers[ell]
        m_cap = layer.active_capacity
        e_img_mat = torch.cat(per_layer_img_energies[ell], dim=0)  # [N_all, M_l]
        h_probe_ell = torch.cat(per_layer_h_probe[ell], dim=0).to(device=device, dtype=torch.float32)

        # Normalize per-image distribution p_l(x) across full shared dictionary D_l
        row_sums = e_img_mat.double().sum(dim=-1, keepdim=True).clamp_min(1e-30)
        p_mat = (e_img_mat.double() / row_sums).float()
        n_local = float(entropy_effective_count(e_img_mat).mean().item())
        p_mean = p_mat.mean(dim=0)
        n_global = float(entropy_effective_count(p_mean.unsqueeze(0)).item())

        # Global coverage: primitives exceeding 1e-4 of uniform share on >=1 image & >=1% of images
        sig_thresh = 1e-4 / max(m_cap, 1)
        active_any_frac = float(((p_mat > sig_thresh).any(dim=0)).float().mean().item())
        active_1pct_frac = float((((p_mat > sig_thresh).float().mean(dim=0)) >= 0.01).float().mean().item())

        usage_counts = layer.mask_matrix.long().sum(dim=0)  # [M_l]
        shared_ids = torch.nonzero(usage_counts >= 2, as_tuple=False).squeeze(-1)
        n_shared = int(shared_ids.numel())

        # Response regularity on shared primitives specifically (and full dictionary)
        sqrt_e_full = torch.sqrt(e_img_mat.clamp_min(0.0))
        reg_full = _pairwise_profile_cosines(sqrt_e_full, task_ids_tensor, class_labels_tensor, seed=ell + 10)
        if n_shared >= 2:
            sqrt_e_shared = sqrt_e_full.index_select(1, shared_ids.cpu())
            reg_shared = _pairwise_profile_cosines(sqrt_e_shared, task_ids_tensor, class_labels_tensor, seed=ell + 50)
        else:
            reg_shared = {"same_task_same_class_cos": 0.0, "same_task_diff_class_cos": 0.0, "cross_task_cos": 0.0}

        # `origin_meta` pre- vs. post-sharing functional response consistency + S1.5 base-delta source split
        origin_cos_list: List[float] = []
        base_rel_dist_shared: List[float] = []
        base_param_rel_shared: List[float] = []
        base_rw = base_bank[ell]

        # Batch compute functional stats vs. base & origin slot for shared primitives
        if n_shared > 0:
            sh_list = shared_ids.cpu().tolist()
            r_sh = layer.r.detach().index_select(0, shared_ids)
            b1_sh = layer.b1.detach().index_select(0, shared_ids)
            w_sh = layer.w.detach().index_select(0, shared_ids)

            orig_r_rows, orig_b1_rows, orig_w_rows = [], [], []
            base_r_rows, base_b1_rows, base_w_rows = [], [], []
            for idx_i in sh_list:
                meta_i = layer.origin_meta[idx_i]
                src_t = meta_i["source_task"]
                s_slot = int(meta_i["orig_slot"])
                src_rw = orig_expert_banks[src_t][ell]
                orig_r_rows.append(src_rw.r[s_slot])
                orig_b1_rows.append(src_rw.b1[s_slot])
                orig_w_rows.append(src_rw.w[s_slot])

                base_r_rows.append(base_rw.r[s_slot])
                base_b1_rows.append(base_rw.b1[s_slot])
                base_w_rows.append(base_rw.w[s_slot])

            r_orig = torch.stack(orig_r_rows, dim=0).to(device)
            b1_orig = torch.stack(orig_b1_rows, dim=0).to(device)
            w_orig = torch.stack(orig_w_rows, dim=0).to(device)

            r_b0 = torch.stack(base_r_rows, dim=0).to(device)
            b1_b0 = torch.stack(base_b1_rows, dim=0).to(device)
            w_b0 = torch.stack(base_w_rows, dim=0).to(device)

            # Diagonal 1-to-1 functional comparison on h_probe_ell
            a_sh = quick_gelu_exact(F.linear(h_probe_ell, r_sh, b1_sh))       # [N_tok, n_shared]
            a_or = quick_gelu_exact(F.linear(h_probe_ell, r_orig, b1_orig))   # [N_tok, n_shared]
            a_b0 = quick_gelu_exact(F.linear(h_probe_ell, r_b0, b1_b0))       # [N_tok, n_shared]

            e_sh = (w_sh * w_sh).sum(-1) * (a_sh * a_sh).mean(0)
            e_or = (w_orig * w_orig).sum(-1) * (a_or * a_or).mean(0)
            e_b0 = (w_b0 * w_b0).sum(-1) * (a_b0 * a_b0).mean(0)

            c_sh_or = (w_sh * w_orig).sum(-1) * (a_sh * a_or).mean(0)
            cos_sh_or = (c_sh_or / torch.sqrt((e_sh * e_or).clamp_min(1e-24))).clamp(-1.0, 1.0)
            origin_cos_list = cos_sh_or.cpu().tolist()

            c_sh_b0 = (w_sh * w_b0).sum(-1) * (a_sh * a_b0).mean(0)
            mse_sh_b0 = (e_sh + e_b0 - 2.0 * c_sh_b0).clamp_min(0.0)
            rel_sh_b0 = mse_sh_b0 / torch.maximum(e_sh, e_b0).clamp_min(1e-12)
            base_rel_dist_shared = rel_sh_b0.cpu().tolist()

            num_delta = (r_sh - r_b0).pow(2).sum(-1) + (b1_sh - b1_b0).pow(2) + (w_sh - w_b0).pow(2).sum(-1)
            den_b0 = r_b0.pow(2).sum(-1) + b1_b0.pow(2) + w_b0.pow(2).sum(-1)
            base_param_rel_shared = torch.sqrt(num_delta / den_b0.clamp_min(1e-12)).cpu().tolist()

        s1_4_per_layer[lbl] = {
            "local_sparsity": {
                "active_token_k90_mean": round(float(np.mean(per_layer_tok_k90_active[ell])), 2),
                "active_image_k90_mean": round(float(np.mean(per_layer_img_k90_active[ell])), 2),
                "shared_dict_image_k90_mean": round(float(k90_count(e_img_mat).float().mean().item()), 2),
                "n_local_effective": round(n_local, 2),
            },
            "global_richness": {
                "dictionary_capacity_M_l": m_cap,
                "active_coverage_any_image_frac": round(active_any_frac, 5),
                "active_coverage_at_least_1pct_images_frac": round(active_1pct_frac, 5),
                "n_global_effective": round(n_global, 2),
                "global_to_local_ratio": round(n_global / max(n_local, 1e-6), 3),
            },
            "response_regularity_on_shared_primitives": reg_shared,
            "response_regularity_on_full_dictionary": reg_full,
            "origin_before_vs_after_sharing_consistency": {
                "num_shared_primitives": n_shared,
                "func_cos_mean": round(float(np.mean(origin_cos_list)), 5) if origin_cos_list else None,
                "func_cos_median": round(float(np.median(origin_cos_list)), 5) if origin_cos_list else None,
            },
        }

        # S1.5 Compression & Pretrained-Unchanged vs. Fine-Tuned Shared Decomposition
        raw_capacity_per_layer = sum(orig_expert_banks[task][ell].num_slots for task in tasks)
        comp_rate = 1.0 - (float(m_cap) / float(max(raw_capacity_per_layer, 1)))
        usage_hist = {
            f"used_by_{u}_experts": int((usage_counts == u).sum().item())
            for u in range(1, num_tasks + 1)
        }
        pre_common_cnt = int(sum(1 for d in base_rel_dist_shared if d <= 0.05))
        ft_shared_cnt = n_shared - pre_common_cnt

        s1_5_per_layer[lbl] = {
            "raw_candidate_capacity": raw_capacity_per_layer,
            "learned_dictionary_capacity_M_l": m_cap,
            "selected_primitives_by_expert": {
                task: int(layer.mask_matrix[layer.task_id(task)].sum().item()) for task in tasks
            },
            "shared_primitives_count": n_shared,
            "compression_rate_C_l": round(comp_rate, 5),
            "shared_fraction_of_dictionary": round(n_shared / max(m_cap, 1), 5),
            "expert_usage_histogram": usage_hist,
            "shared_origin_vs_pretrained_base": {
                "nearly_pretrained_unchanged_shared_count": pre_common_cnt,
                "finetuned_modified_shared_count": ft_shared_cnt,
                "base_func_rel_dist_median": round(float(np.median(base_rel_dist_shared)), 5) if base_rel_dist_shared else None,
                "base_param_rel_delta_median": round(float(np.median(base_param_rel_shared)), 5) if base_param_rel_shared else None,
            },
        }

        stage2_export_layers.append(
            {
                "layer_idx": ell,
                "layer_label": lbl,
                "image_energy_matrix": e_img_mat.float(),          # [N_all_imgs, M_l] for Stage 2 hyperbolic org
                "mask_matrix": layer.mask_matrix.detach().cpu(),   # [T, M_l]
                "usage_counts": usage_counts.detach().cpu(),       # [M_l]
                "origin_meta": list(layer.origin_meta),
            }
        )

    ablation_summary = _eval_top_vs_random_ablation(
        base_bundle=base_bundle,
        dictionary=dictionary,
        diag_pixels_by_task=diag_pixels_by_task,
        diag_labels_by_task=diag_labels_by_task,
        per_task_layer_mean_energy=per_task_layer_mean_energy,
        device=device,
        ablate_k_per_layer=64,
    )

    stage2_pack_path = cfg.reports_path / f"stage1_shared_dict_responses_{order_tag}.pt"
    atomic_torch_save(
        stage2_pack_path,
        {
            "registered_tasks": tasks,
            "image_task_ids": task_ids_tensor,
            "image_class_labels": class_labels_tensor,
            "layers": stage2_export_layers,
        },
    )

    fig_path = _try_plot_s1_5_summary(cfg.reports_path, order_tag, s1_5_per_layer)

    total_raw = sum(layer["raw_candidate_capacity"] for layer in s1_5_per_layer.values())
    total_learned = dictionary.total_active_primitives()
    s1_4_report = {
        "diagnostic_images_per_task": diag_images_per_task,
        "exported_stage2_response_pack": str(stage2_pack_path),
        "top_response_vs_random_group_ablation": ablation_summary,
        "per_layer": s1_4_per_layer,
    }
    s1_5_report = {
        "num_experts_T": num_tasks,
        "total_raw_candidate_primitives": total_raw,
        "total_learned_dictionary_primitives": total_learned,
        "overall_compression_rate": round(1.0 - float(total_learned) / float(max(total_raw, 1)), 5),
        "summary_plot_path": fig_path,
        "per_layer": s1_5_per_layer,
    }
    return s1_4_report, s1_5_report, str(stage2_pack_path)


def _try_plot_s1_5_summary(
    reports_path: Path,
    order_tag: str,
    s1_5_per_layer: Dict[str, Any],
) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    labels = list(s1_5_per_layer.keys())
    x = np.arange(len(labels))
    raw_caps = [s1_5_per_layer[k]["raw_candidate_capacity"] for k in labels]
    m_vals = [s1_5_per_layer[k]["learned_dictionary_capacity_M_l"] for k in labels]
    c_rates = [s1_5_per_layer[k]["compression_rate_C_l"] * 100.0 for k in labels]
    priv_cnt = [
        s1_5_per_layer[k]["learned_dictionary_capacity_M_l"] - s1_5_per_layer[k]["shared_primitives_count"]
        for k in labels
    ]
    pre_cnt = [
        s1_5_per_layer[k]["shared_origin_vs_pretrained_base"]["nearly_pretrained_unchanged_shared_count"]
        for k in labels
    ]
    ft_cnt = [
        s1_5_per_layer[k]["shared_origin_vs_pretrained_base"]["finetuned_modified_shared_count"]
        for k in labels
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(x, raw_caps, "--", color="#888888", label="Original Expert Primitives")
    ax1.plot(x, m_vals, "o-", color="#1f77b4", linewidth=2.0, label="Learned Capacity M_l")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Primitives per Layer")
    ax1.set_title("S1.5 Per-Layer Dictionary Capacity & Compression Rate")
    ax1_r = ax1.twinx()
    ax1_r.plot(x, c_rates, "s--", color="#d62728", alpha=0.8, label="Compression C_l (%)")
    ax1_r.set_ylabel("Compression Rate (%)")
    ax1.legend(loc="upper left")

    ax2.bar(x, priv_cnt, label="Task-Private (u = 1)", color="#aec7e8")
    ax2.bar(x, pre_cnt, bottom=priv_cnt, label="Shared: Pretrained-Common", color="#2ca02c")
    bottom_ft = [a + b for a, b in zip(priv_cnt, pre_cnt)]
    ax2.bar(x, ft_cnt, bottom=bottom_ft, label="Shared: Fine-Tuned Modified", color="#ff7f0e")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Active Dictionary Primitives")
    ax2.set_title("S1.5 Shared Primitive Origin Breakdown (B1-B12)")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out_png = reports_path / f"stage1_s1_5_capacity_and_reuse_{order_tag}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return str(out_png)


def run_stage1_audit(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Runs the complete S1.1–S1.5 Stage 1 Acceptance Audit on untouched held-out test splits."""
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage1.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    order_tag = "_".join(cfg.stage1.task_order)
    cand_ckpt = cfg.checkpoints_path / f"shared_dictionary_{order_tag}.pt"
    ckpt_path = cand_ckpt if cand_ckpt.exists() else (cfg.checkpoints_path / "shared_dictionary_latest.pt")

    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt_path, map_location=device)
    tasks = list(dictionary.registered_tasks)
    base_bundle = load_frozen_base_bundle(cfg, tasks=tasks, device=device)

    s1_1_extraction: Dict[str, Any] = {}
    s1_2_capability: Dict[str, Any] = {}
    s1_3_writeback: Dict[str, Any] = {}
    orig_expert_banks: Dict[str, List[LayerRW]] = {}
    test_datasets: Dict[str, Any] = {}

    for task in tasks:
        _train_ds, test_ds, _ = load_hf_task_splits(task, cfg, base_bundle.image_processor)
        test_datasets[task] = test_ds

        expert_vision = load_trained_vision_checkpoint(
            cfg.resolve_expert_ckpt(task),
            base_vision_template=base_bundle.base_vision,
            cache_dir=cfg.registry.cache_dir,
            device=device,
        )
        orig_expert_banks[task] = extract_rw_bank(expert_vision, device=device, dtype=torch.float32)

        sample_px = torch.stack([test_ds[i][0] for i in range(min(16, len(test_ds)))], dim=0).to(device)
        s1_1_extraction[task] = _eval_s1_1_rw_extraction(expert_vision, sample_px, device)

        teacher_clf = UnifiedCLIPClassifier(
            expert_vision, base_bundle.visual_projection_weight, base_bundle.heads[task], base_bundle.logit_scale
        ).to(device)

        wb_vision = deepcopy(base_bundle.base_vision).to(device).eval()
        dictionary.writeback_task_to_vision_model_(wb_vision, task)
        wb_clf = UnifiedCLIPClassifier(
            wb_vision, base_bundle.visual_projection_weight, base_bundle.heads[task], base_bundle.logit_scale
        ).to(device)

        fid = evaluate_teacher_fidelity(
            student_clf=wb_clf,
            teacher_clf=teacher_clf,
            dataset=test_ds,
            batch_size=cfg.stage0.eval_batch_size,
            num_workers=cfg.stage1.num_workers,
            device=device,
        )
        test_sq_l2, wb_equiv = _eval_s1_3_writeback_and_test_sq_l2(
            base_vision=base_bundle.base_vision,
            dictionary=dictionary,
            wb_clf=wb_clf,
            teacher_clf=teacher_clf,
            test_ds=test_ds,
            batch_size=cfg.stage0.eval_batch_size,
            num_workers=cfg.stage1.num_workers,
            device=device,
            task=task,
        )

        s1_2_capability[task] = {
            "num_test_samples": fid["num_samples"],
            "original_expert_test_accuracy": fid["teacher_accuracy"],
            "shared_dictionary_test_accuracy": fid["student_accuracy"],
            "test_accuracy_drop": round(fid["teacher_accuracy"] - fid["student_accuracy"], 5),
            "visual_feature_sq_l2_mean": test_sq_l2,
            "visual_embed_cosine_mean": fid["embed_cosine_mean"],
            "prediction_top1_agreement": fid["top1_agreement"],
            "kl_teacher_to_student": fid["kl_teacher_to_student"],
        }
        s1_3_writeback[task] = wb_equiv

        del wb_clf, wb_vision, teacher_clf, expert_vision
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    s1_4_activation, s1_5_compression, stage2_pack = _eval_s1_4_and_s1_5_diagnostics(
        cfg=cfg,
        base_bundle=base_bundle,
        dictionary=dictionary,
        orig_expert_banks=orig_expert_banks,
        test_datasets=test_datasets,
        device=device,
        order_tag=order_tag,
    )

    report = {
        "dictionary_checkpoint": str(ckpt_path),
        "registered_tasks": tasks,
        "S1_1_native_primitive_extraction": s1_1_extraction,
        "S1_2_shared_dictionary_learning": s1_2_capability,
        "S1_3_native_parameter_writeback": s1_3_writeback,
        "S1_4_primitive_activation_diagnosis": s1_4_activation,
        "S1_5_dictionary_compression": s1_5_compression,
        "stage2_ready_response_dataset": stage2_pack,
    }
    atomic_write_json(cfg.reports_path / f"stage1_audit_{order_tag}.json", report)
    return report
