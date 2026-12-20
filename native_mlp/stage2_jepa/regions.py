"""Deterministic Hyperbolic Index Retrieval & Multi-Task EC Gain Vector Interface (`stage2_jepa/regions.py`).

Provides:
1. `encode_dictionary_coordinate_bank`: Static Lorentz-64D coordinate table for all Stage 1 primitives.
2. `retrieve_hyperbolic_neighbors`: Exact Lorentz geodesic nearest-neighbor index lookup.
3. `predict_multitask_gain_vectors`: Computes the multi-task expected fidelity improvement vector
       G_hat(u, gamma | S) = ( E_{x ~ D_t} [ e_t(S, x) - e_hat_t(S (+) (gamma, u), x) ] )_{t=1}^T
   across ALL tasks' probe image sets in parallel without running CLIP per candidate — directly
   supporting multi-objective EC search for a single unified merged parameter set!
4. `assemble_multitask_group_sequentially`: Iteratively assembles a shared-strength group
       S_0 -> S_0 u {(gamma, u_1)} -> ... -> S_0 u {(gamma, u_1), ..., (gamma, u_G)}
   maximizing multi-task fidelity gain across all tasks simultaneously.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import torch

from ..config import layer_label
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .model import (
    HyperbolicDynamicsPredictor,
    PrimitiveBehaviorEncoder,
    lorentz_origin_radius,
    lorentz_pairwise_distance,
    lorentz_to_poincare,
)


@torch.no_grad()
def encode_dictionary_coordinate_bank(
    encoder: PrimitiveBehaviorEncoder,
    dictionary: ProgressiveSharedDictionary,
    h_ref_by_layer: Dict[int, torch.Tensor],
    layers_to_encode: Sequence[int],
    device: torch.device,
) -> Dict[int, Dict[str, Any]]:
    """Encodes all primitives in `layers_to_encode` into static Lorentz-64D coordinates."""
    encoder.eval().to(device)
    bank: Dict[int, Dict[str, Any]] = {}

    for ell in sorted(set(int(x) for x in layers_to_encode)):
        dict_layer = dictionary.layers[ell]
        h_ref = h_ref_by_layer[ell].to(device=device, dtype=torch.float32)
        z_lor = encoder.forward_single_layer_primitives(
            h_ref_layer=h_ref,
            r_u=dict_layer.r.detach().to(device=device, dtype=torch.float32),
            b1_u=dict_layer.b1.detach().to(device=device, dtype=torch.float32),
            w_u=dict_layer.w.detach().to(device=device, dtype=torch.float32),
            layer_idx=ell,
            chunk_prim=64,
        )
        radii = lorentz_origin_radius(z_lor, c=encoder.curvature)
        z_poin = lorentz_to_poincare(z_lor, c=encoder.curvature)
        usage_counts = dict_layer.mask_matrix.long().sum(dim=0)

        bank[ell] = {
            "layer_idx": ell,
            "layer_label": layer_label(ell),
            "lorentz_z": z_lor.detach().cpu(),
            "poincare_z": z_poin.detach().cpu(),
            "hyperbolic_radius": radii.detach().cpu(),
            "active_any_mask": (usage_counts >= 1).detach().cpu(),
            "usage_counts": usage_counts.detach().cpu(),
            "origin_meta": list(dict_layer.origin_meta),
        }
    return bank


@torch.no_grad()
def retrieve_hyperbolic_neighbors(
    coord_bank: Dict[int, Dict[str, Any]],
    layer_idx: int,
    query_z_or_dict_idx: int | torch.Tensor,
    top_k: Optional[int] = None,
    exclude_dict_indices: Optional[Set[int]] = None,
    max_geodesic_dist: Optional[float] = None,
    curvature: float = 1.0,
) -> Tuple[List[int], List[float]]:
    """Deterministically retrieves real dictionary indices closest in Lorentz-64D geodesic distance."""
    entry = coord_bank[int(layer_idx)]
    z_all: torch.Tensor = entry["lorentz_z"].float()
    active_any: torch.Tensor = entry["active_any_mask"].bool()
    excl = set(exclude_dict_indices or set())

    if isinstance(query_z_or_dict_idx, int):
        q_idx = int(query_z_or_dict_idx)
        excl.add(q_idx)
        q_z = z_all[q_idx : q_idx + 1]
    else:
        q_z = query_z_or_dict_idx.float().reshape(1, -1).cpu()

    dists = lorentz_pairwise_distance(q_z, z_all, c=curvature).squeeze(0)
    valid = active_any.clone()
    for bad_i in excl:
        if 0 <= bad_i < int(valid.numel()):
            valid[bad_i] = False
    if max_geodesic_dist is not None:
        valid = valid & (dists <= float(max_geodesic_dist))

    cand_ids = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if cand_ids.numel() == 0:
        return [], []

    cand_dists = dists.index_select(0, cand_ids)
    k_eff = int(cand_ids.numel()) if top_k is None else min(int(top_k), int(cand_ids.numel()))
    top_d, top_pos = torch.topk(cand_dists, k=k_eff, largest=False)
    picked_ids = cand_ids.index_select(0, top_pos).tolist()
    return [int(i) for i in picked_ids], [float(d) for d in top_d.tolist()]


@torch.no_grad()
def predict_multitask_gain_vectors(
    predictor: HyperbolicDynamicsPredictor,
    z_table_dev: Dict[int, torch.Tensor],
    task_names: Sequence[str],
    h0_by_task: Dict[str, torch.Tensor],
    cur_embeds_by_task: Dict[str, torch.Tensor],
    teacher_embeds_by_task: Dict[str, torch.Tensor],
    cur_gamma_rows: Dict[int, torch.Tensor],
    active_layers: Sequence[int],
    target_layer_idx: int,
    candidate_ids: Sequence[int],
    shared_gamma: float,
    rms_final: float,
) -> Dict[str, torch.Tensor]:
    """Computes the Multi-Task Expected Gain Vector G_hat(u, gamma | S) in R^{K_cand x T} across ALL tasks:

        G_hat_t(u, gamma | S) = E_{x ~ D_t} [ ||F(x; S) - f_t(x)||_2^2 - ||F(x; S) + D_hat_{S, u, gamma}(x) - f_t(x)||_2^2 ]

    Returns:
        - `gain_matrix`: [K_cand, T] multi-task expected fidelity improvement matrix
        - `pred_deltas_by_task`: {task: [N_probe_t, K_cand, 512]} predicted visual feature changes
    """
    dev = next(iter(h0_by_task.values())).device
    cand_t = torch.tensor([int(i) for i in candidate_ids], dtype=torch.long, device=dev)
    z_cands = z_table_dev[target_layer_idx].index_select(0, cand_t)  # [K_cand, 65]

    z_parts, g_parts, l_parts = [], [], []
    for ell in active_layers:
        g_row = cur_gamma_rows[ell].to(device=dev, dtype=torch.float32)
        ids = torch.nonzero(g_row > 0.0, as_tuple=False).squeeze(-1)
        if ids.numel() == 0:
            continue
        z_parts.append(z_table_dev[ell].index_select(0, ids))
        g_parts.append(g_row.index_select(0, ids))
        l_parts.append(torch.full((int(ids.numel()),), ell, dtype=torch.long, device=dev))

    z_ctx_1 = torch.cat(z_parts).unsqueeze(0) if z_parts else z_cands.new_empty((1, 0, z_cands.shape[-1]))
    g_ctx_1 = torch.cat(g_parts).unsqueeze(0) if g_parts else z_cands.new_empty((1, 0))
    l_ctx_1 = torch.cat(l_parts).unsqueeze(0) if l_parts else cand_t.new_empty((1, 0))

    per_task_gains: List[torch.Tensor] = []
    pred_deltas_by_task: Dict[str, torch.Tensor] = {}

    for t in task_names:
        h0_t = h0_by_task[t].to(device=dev, dtype=torch.float32)             # [N_t, 197, 768]
        cur_f = cur_embeds_by_task[t].to(device=dev, dtype=torch.float32).reshape(h0_t.shape[0], -1)    # [N_t, 512]
        tea_f = teacher_embeds_by_task[t].to(device=dev, dtype=torch.float32).reshape(h0_t.shape[0], -1)# [N_t, 512]
        n_t = int(h0_t.shape[0])

        s_q, v_b = predictor.build_queries_and_values(
            h0_tokens=h0_t,
            z_context_set=z_ctx_1,
            gamma_context_set=g_ctx_1,
            ctx_layer_ids=l_ctx_1,
            ctx_valid_mask=torch.ones((1, int(z_ctx_1.shape[1])), dtype=torch.bool, device=dev),
            cand_layer_ids=torch.full((n_t,), int(target_layer_idx), dtype=torch.long, device=dev),
            cand_gamma=torch.full((n_t,), float(shared_gamma), dtype=torch.float32, device=dev),
            probe_type="final_embed",
        )
        d_hat = predictor.readout_fermi_dirac(s_q, v_b, z_cands)["pred_delta"] * rms_final  # [N_t, K_cand, 512]
        pred_deltas_by_task[t] = d_hat

        e_before = (cur_f - tea_f).pow(2).sum(dim=-1, keepdim=True)          # [N_t, 1]
        e_after = (cur_f.unsqueeze(1) + d_hat - tea_f.unsqueeze(1)).pow(2).sum(dim=-1)  # [N_t, K_cand]
        gain_t = (e_before - e_after).mean(dim=0)                            # [K_cand]
        per_task_gains.append(gain_t)

    gain_matrix = torch.stack(per_task_gains, dim=-1)  # [K_cand, T]
    return {
        "gain_matrix": gain_matrix,
        "pred_deltas_by_task": pred_deltas_by_task,
    }


@torch.no_grad()
def assemble_multitask_group_sequentially(
    predictor: HyperbolicDynamicsPredictor,
    z_table_dev: Dict[int, torch.Tensor],
    task_names: Sequence[str],
    h0_by_task: Dict[str, torch.Tensor],
    init_embeds_by_task: Dict[str, torch.Tensor],
    teacher_embeds_by_task: Dict[str, torch.Tensor],
    init_gamma_rows: Dict[int, torch.Tensor],
    active_layers: Sequence[int],
    target_layer_idx: int,
    candidate_pool_ids: Sequence[int],
    shared_gamma: float,
    group_size: int,
    rms_final: float,
    native_width: Optional[int] = None,
) -> Tuple[Dict[int, torch.Tensor], List[int]]:
    """Sequentially assembles a SINGLE shared-strength group S_0 -> S_1 -> ... -> S_G maximizing
    joint multi-task gain across ALL tasks in `task_names` simultaneously!
    """
    dev = next(iter(h0_by_task.values())).device
    cur_rows = {ell: g.clone().to(device=dev, dtype=torch.float32) for ell, g in init_gamma_rows.items()}
    cur_embs = {t: e.clone().to(device=dev, dtype=torch.float32) for t, e in init_embeds_by_task.items()}

    remaining = [int(i) for i in candidate_pool_ids if float(cur_rows[target_layer_idx][int(i)].item()) == 0.0]
    selected_group: List[int] = []

    for _step in range(group_size):
        if not remaining or (
            native_width is not None and int((cur_rows[target_layer_idx] > 0).sum()) >= native_width
        ):
            break

        res = predict_multitask_gain_vectors(
            predictor=predictor,
            z_table_dev=z_table_dev,
            task_names=task_names,
            h0_by_task=h0_by_task,
            cur_embeds_by_task=cur_embs,
            teacher_embeds_by_task=teacher_embeds_by_task,
            cur_gamma_rows=cur_rows,
            active_layers=active_layers,
            target_layer_idx=target_layer_idx,
            candidate_ids=remaining,
            shared_gamma=shared_gamma,
            rms_final=rms_final,
        )
        g_mat = res["gain_matrix"]  # [K_rem, T]
        joint_score = g_mat.mean(dim=-1)
        best_pos = int(joint_score.argmax().item())
        best_uid = remaining.pop(best_pos)

        if float(cur_rows[target_layer_idx][best_uid].item()) != 0.0:
            raise RuntimeError(f"Sequential sampler attempted to re-add already active primitive {best_uid}!")

        selected_group.append(best_uid)
        cur_rows[target_layer_idx][best_uid] = float(shared_gamma)
        for t in task_names:
            cur_embs[t] = cur_embs[t] + res["pred_deltas_by_task"][t][:, best_pos, :]

    return cur_rows, selected_group


@torch.no_grad()
def decode_multiscale_geodesic_regions(
    coord_bank: Dict[int, Dict[str, Any]],
    layer_idx: int,
    radii: Sequence[float] = (0.6, 1.2, 1.8, 2.4),
    curvature: float = 1.0,
) -> Dict[str, List[Dict[str, Any]]]:
    entry = coord_bank[int(layer_idx)]
    z_all: torch.Tensor = entry["lorentz_z"].float()
    active_ids = torch.nonzero(entry["active_any_mask"].bool(), as_tuple=False).squeeze(-1)
    if active_ids.numel() == 0:
        return {f"r_{r:.2f}": [] for r in radii}

    z_act = z_all.index_select(0, active_ids)
    dist_mat = lorentz_pairwise_distance(z_act, z_act, c=curvature)
    act_list = active_ids.tolist()

    out_scales: Dict[str, List[Dict[str, Any]]] = {}
    for rad in radii:
        unassigned = set(range(len(act_list)))
        regions: List[Dict[str, Any]] = []
        in_ball = dist_mat <= float(rad)
        in_ball.fill_diagonal_(True)
        while unassigned:
            rem_idx = torch.tensor(sorted(unassigned), dtype=torch.long)
            sub_cover = in_ball.index_select(0, rem_idx).index_select(1, rem_idx)
            counts = sub_cover.long().sum(dim=1)
            best_local = int(counts.argmax().item())
            center_pos = int(rem_idx[best_local].item())
            member_pos = [
                int(rem_idx[k].item())
                for k in torch.nonzero(sub_cover[best_local], as_tuple=False).squeeze(-1).tolist()
            ]
            for mp in member_pos:
                unassigned.discard(mp)
            regions.append(
                {
                    "center_dict_idx": int(act_list[center_pos]),
                    "radius": float(rad),
                    "member_dict_indices": [int(act_list[mp]) for mp in member_pos],
                    "size": len(member_pos),
                }
            )
        out_scales[f"r_{rad:.2f}"] = regions
    return out_scales
