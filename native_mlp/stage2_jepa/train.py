"""Stage 2 — Strength-Conditioned Group Rollout Training Loop (`stage2_jepa/train.py`).

Optimizes ONLY the unified real-intervention prediction loss across sequential group-assembly
prefixes S_0 -> S_1 -> ... under continuous shared strength `gamma`:
    L = E_{x, S, Gamma_S, u, gamma, b} || D_hat_{S, u, gamma}^b(x) - [ F_b(x; S u {(gamma, u)}) - F_b(x; S) ] ||_2^2

Reports both:
- `zero_baseline_skill_1_minus_nmse`: 1 - E||D_hat - D||^2 / E||D||^2 (vs. predicting 0 change)
- `standard_r2_vs_mean`:              1 - E||D_hat - D||^2 / E||D - mean(D)||^2 (standard R^2)
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from ..common.model_io import load_frozen_base_bundle
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import UnifiedExperimentConfig
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .data import _artifact_fingerprint, build_or_load_stage2_dataset
from .model import InterventionHyperbolicJEPA
from .regions import encode_dictionary_coordinate_bank


@torch.no_grad()
def _build_detached_z_lookup(
    jepa: InterventionHyperbolicJEPA,
    dictionary: ProgressiveSharedDictionary,
    h_ref_by_layer: Dict[int, torch.Tensor],
    layers_needed: Sequence[int],
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    jepa.encoder.eval()
    table: Dict[int, torch.Tensor] = {}
    for ell in sorted(set(int(l) for l in layers_needed)):
        dl = dictionary.layers[ell]
        z_l = jepa.encoder.forward_single_layer_primitives(
            h_ref_layer=h_ref_by_layer[ell].to(device=device, dtype=torch.float32),
            r_u=dl.r.detach().to(device=device, dtype=torch.float32),
            b1_u=dl.b1.detach().to(device=device, dtype=torch.float32),
            w_u=dl.w.detach().to(device=device, dtype=torch.float32),
            layer_idx=ell,
            chunk_prim=64,
        )
        table[ell] = z_l.detach()
    return table


def _encode_live_unique_primitives(
    jepa: InterventionHyperbolicJEPA,
    dictionary: ProgressiveSharedDictionary,
    h_ref_by_layer: Dict[int, torch.Tensor],
    layer_to_ids: Dict[int, List[int]],
    device: torch.device,
) -> Dict[Tuple[int, int], torch.Tensor]:
    """Encodes all candidate/probe primitives in the minibatch LIVE with full autograd."""
    live_map: Dict[Tuple[int, int], torch.Tensor] = {}
    for ell, raw_ids in layer_to_ids.items():
        uniq_ids = sorted(set(int(i) for i in raw_ids))
        if not uniq_ids:
            continue
        idx_t = torch.tensor(uniq_ids, dtype=torch.long, device=device)
        dl = dictionary.layers[ell]
        z_batch = jepa.encoder.forward_single_layer_primitives(
            h_ref_layer=h_ref_by_layer[ell].to(device=device, dtype=torch.float32),
            r_u=dl.r.detach().to(device=device, dtype=torch.float32).index_select(0, idx_t),
            b1_u=dl.b1.detach().to(device=device, dtype=torch.float32).index_select(0, idx_t),
            w_u=dl.w.detach().to(device=device, dtype=torch.float32).index_select(0, idx_t),
            layer_idx=ell,
            chunk_prim=32,
        )
        for pos, pid in enumerate(uniq_ids):
            live_map[(ell, pid)] = z_batch[pos]
    return live_map


def _pack_context_z_and_gamma_batch(
    batch_records: Sequence[Dict[str, Any]],
    z_table: Dict[int, torch.Tensor],
    active_layers: Sequence[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gathers Z_S [B, N_ctx, 65], Gamma_S [B, N_ctx], layer_ids [B, N_ctx], and valid_mask [B, N_ctx]."""
    per_sample_z: List[torch.Tensor] = []
    per_sample_g: List[torch.Tensor] = []
    per_sample_l: List[torch.Tensor] = []
    d_amb = int(next(iter(z_table.values())).shape[-1])

    for rec in batch_records:
        z_parts, g_parts, l_parts = [], [], []
        g_rows = rec["gamma_rows"]
        for ell in active_layers:
            g_row = g_rows[ell].to(device=device, dtype=torch.float32)
            ids = torch.nonzero(g_row > 0.0, as_tuple=False).squeeze(-1)
            if ids.numel() == 0:
                continue
            z_parts.append(z_table[ell].index_select(0, ids))
            g_parts.append(g_row.index_select(0, ids))
            l_parts.append(torch.full((int(ids.numel()),), ell, dtype=torch.long, device=device))

        per_sample_z.append(torch.cat(z_parts) if z_parts else torch.empty((0, d_amb), device=device))
        per_sample_g.append(torch.cat(g_parts) if g_parts else torch.empty(0, device=device))
        per_sample_l.append(torch.cat(l_parts) if l_parts else torch.empty(0, dtype=torch.long, device=device))

    sizes = torch.tensor([z.shape[0] for z in per_sample_z], device=device)
    z_pad = pad_sequence(per_sample_z, batch_first=True)
    g_pad = pad_sequence(per_sample_g, batch_first=True)
    l_pad = pad_sequence(per_sample_l, batch_first=True)
    valid = torch.arange(z_pad.shape[1], device=device) < sizes[:, None]

    return z_pad, g_pad, l_pad, valid


def _compute_batch_jepa_loss(
    batch_records: Sequence[Dict[str, Any]],
    jepa: InterventionHyperbolicJEPA,
    dictionary: ProgressiveSharedDictionary,
    h_ref_by_layer: Dict[int, torch.Tensor],
    z_table: Dict[int, torch.Tensor],
    active_layers: Sequence[int],
    rms_final: float,
    rms_gate: float,
    device: torch.device,
    live_grad_encode: bool = True,
) -> Dict[str, Any]:
    """Computes unified strength-conditioned intervention MSE loss on final 512-d & downstream 197-token gates."""
    h0_batch = torch.stack([r["h0_tokens"] for r in batch_records], dim=0).to(device=device, dtype=torch.float32)
    z_ctx, g_ctx, l_ctx, m_ctx = _pack_context_z_and_gamma_batch(batch_records, z_table, active_layers, device)
    cand_layers = torch.tensor([int(r["cand_layer_idx"]) for r in batch_records], dtype=torch.long, device=device)
    cand_gammas = torch.tensor([float(r["cand_gamma"]) for r in batch_records], dtype=torch.float32, device=device)

    if live_grad_encode:
        needed_live: Dict[int, List[int]] = {}
        for rec in batch_records:
            ell_u = int(rec["cand_layer_idx"])
            needed_live.setdefault(ell_u, []).extend(rec["cand_dict_ids"].tolist())
            for gp in rec["gate_probes"]:
                needed_live.setdefault(int(gp["probe_layer_idx"]), []).append(int(gp["probe_dict_idx"]))
        live_z = _encode_live_unique_primitives(jepa, dictionary, h_ref_by_layer, needed_live, device)
        candidates = [
            torch.stack([live_z[(int(r["cand_layer_idx"]), uid)] for uid in r["cand_dict_ids"].tolist()])
            for r in batch_records
        ]
    else:
        candidates = [
            z_table[int(r["cand_layer_idx"])].index_select(0, r["cand_dict_ids"].to(device)) for r in batch_records
        ]
        live_z = {}
    z_cand = pad_sequence(candidates, batch_first=True)
    counts = torch.tensor([len(c) for c in candidates], device=device)
    cand_mask = torch.arange(z_cand.shape[1], device=device) < counts[:, None]

    out_final = jepa.predictor(
        h0_tokens=h0_batch,
        z_context_set=z_ctx,
        gamma_context_set=g_ctx,
        ctx_layer_ids=l_ctx,
        ctx_valid_mask=m_ctx,
        cand_layer_ids=cand_layers,
        cand_gamma=cand_gammas,
        z_candidates=z_cand,
        probe_type="final_embed",
    )
    target_final = torch.cat([r["delta_final"] for r in batch_records]).to(device=device, dtype=torch.float32)
    target_final_norm = target_final / rms_final
    pred_final_norm = out_final["pred_delta"][cand_mask]
    loss_final = (pred_final_norm - target_final_norm).pow(2).sum(dim=-1).mean()

    gate_ctx_indices: List[int] = []
    gate_probe_z_list: List[torch.Tensor] = []
    gate_probe_l_list: List[int] = []
    gate_targets_list: List[torch.Tensor] = []

    for b_i, rec in enumerate(batch_records):
        for gp in rec["gate_probes"]:
            lb = int(gp["probe_layer_idx"])
            qb = int(gp["probe_dict_idx"])
            gate_ctx_indices.append(b_i)
            z_qb = live_z[(lb, qb)] if live_grad_encode else z_table[lb][qb]
            gate_probe_z_list.append(z_qb)
            gate_probe_l_list.append(lb)
            gate_targets_list.append(gp["delta_gate"])

    if gate_ctx_indices:
        g_idx = torch.tensor(gate_ctx_indices, dtype=torch.long, device=device)
        out_gate = jepa.predictor(
            h0_tokens=h0_batch.index_select(0, g_idx),
            z_context_set=z_ctx.index_select(0, g_idx),
            gamma_context_set=g_ctx.index_select(0, g_idx),
            ctx_layer_ids=l_ctx.index_select(0, g_idx),
            ctx_valid_mask=m_ctx.index_select(0, g_idx),
            cand_layer_ids=cand_layers.index_select(0, g_idx),
            cand_gamma=cand_gammas.index_select(0, g_idx),
            z_candidates=z_cand.index_select(0, g_idx),
            probe_type="downstream_gate",
            z_probe_prim=torch.stack(gate_probe_z_list, dim=0),
            probe_layer_ids=torch.tensor(gate_probe_l_list, dtype=torch.long, device=device),
        )
        target_gate = torch.cat(gate_targets_list).to(device=device, dtype=torch.float32)
        target_gate_norm = target_gate / rms_gate
        pred_gate_norm = out_gate["pred_delta"][cand_mask.index_select(0, g_idx)]
        loss_gate = (pred_gate_norm - target_gate_norm).pow(2).sum(dim=-1).mean()
        total_loss = loss_final + loss_gate
    else:
        pred_gate_norm = None
        target_gate = None
        loss_gate = torch.zeros((), device=device)
        total_loss = loss_final

    return {
        "total_loss": total_loss,
        "loss_final_nmse": float(loss_final.detach().item()),
        "loss_gate_nmse": float(loss_gate.detach().item()),
        "pred_final_phys": (pred_final_norm.detach() * rms_final),
        "target_final_phys": target_final.detach(),
        "pred_gate_phys": None if pred_gate_norm is None else (pred_gate_norm.detach() * rms_gate),
        "target_gate_phys": None if target_gate is None else target_gate.detach(),
    }


def compute_vector_prediction_metrics(pred_mat: torch.Tensor, targ_mat: torch.Tensor) -> Dict[str, Any]:
    """Reports squared vector error and skill against zero and target-mean baselines."""
    if not len(targ_mat):
        return {"num_samples": 0}
    p, t = pred_mat.double(), targ_mat.double()
    mse = (p - t).square().sum(dim=-1).mean().item()
    zero_error = t.square().sum(dim=-1).mean().item()
    mean_error = (t - t.mean(dim=0)).square().sum(dim=-1).mean().item()
    norms = p.norm(dim=-1) * t.norm(dim=-1)
    nonzero = norms > 0
    cos = ((p[nonzero] * t[nonzero]).sum(dim=-1) / norms[nonzero]).mean().item() if nonzero.any() else None
    return {
        "num_samples": len(t),
        "physical_mse": mse,
        "zero_baseline_mse": zero_error,
        "target_mean_baseline_mse": mean_error,
        "nmse_vs_zero": mse / zero_error if zero_error else None,
        "zero_baseline_skill_1_minus_nmse": 1 - mse / zero_error if zero_error else None,
        "standard_r2_vs_target_mean": 1 - mse / mean_error if mean_error else None,
        "direction_cosine_mean": cos,
        "direction_cosine_samples": int(nonzero.sum()),
    }


@torch.no_grad()
def evaluate_jepa_on_records(
    records: Sequence[Dict[str, Any]],
    jepa: InterventionHyperbolicJEPA,
    dictionary: ProgressiveSharedDictionary,
    h_ref_by_layer: Dict[int, torch.Tensor],
    active_layers: Sequence[int],
    rms_final: float,
    rms_gate: float,
    batch_contexts: int,
    device: torch.device,
) -> Dict[str, Any]:
    jepa.eval()
    all_layers_needed = list(range(len(dictionary.layers)))
    z_table = _build_detached_z_lookup(jepa, dictionary, h_ref_by_layer, all_layers_needed, device)

    pf_list, tf_list, pg_list, tg_list = [], [], [], []
    for i0 in range(0, len(records), batch_contexts):
        batch = records[i0 : i0 + batch_contexts]
        res = _compute_batch_jepa_loss(
            batch, jepa, dictionary, h_ref_by_layer, z_table, active_layers,
            rms_final, rms_gate, device, live_grad_encode=False,
        )
        pf_list.append(res["pred_final_phys"].cpu())
        tf_list.append(res["target_final_phys"].cpu())
        if res["pred_gate_phys"] is not None and res["target_gate_phys"] is not None:
            pg_list.append(res["pred_gate_phys"].cpu().reshape(-1, res["pred_gate_phys"].shape[-1]))
            tg_list.append(res["target_gate_phys"].cpu().reshape(-1, res["target_gate_phys"].shape[-1]))

    fin_metrics = compute_vector_prediction_metrics(torch.cat(pf_list, 0), torch.cat(tf_list, 0)) if pf_list else {}
    gat_metrics = compute_vector_prediction_metrics(torch.cat(pg_list, 0), torch.cat(tg_list, 0)) if pg_list else {}
    return {
        "final_512d_visual_delta": fin_metrics,
        "downstream_197tok_gate_delta": gat_metrics,
    }


def run_train_stage2_jepa(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Trains Stage 2 strength-conditioned Hyperbolic JEPA on sequential group rollouts."""
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage2.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    dict_ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_ckpt, map_location=device)
    pruned = dictionary.prune_all_unreferenced_slots_()
    for p in dictionary.parameters():
        p.requires_grad_(False)
    dictionary.eval()

    base_bundle = load_frozen_base_bundle(cfg, tasks=dictionary.registered_tasks, device=device)
    for p in base_bundle.base_vision.parameters():
        p.requires_grad_(False)
    base_bundle.base_vision.eval()

    print(f"[stage2] Building/loading rollout dataset for tasks={dictionary.registered_tasks} layers={cfg.stage2.active_layers}...", flush=True)
    ds_pack = build_or_load_stage2_dataset(cfg, dictionary, base_bundle, device)
    print(f"[stage2] Dataset ready: train_ctx={len(ds_pack['train_records'])} val_ctx={len(ds_pack['val_unseen_records'])} rms_final={ds_pack['rms_final']:.6f} rms_gate={ds_pack['rms_gate']:.6f} elapsed={time.time() - t_start:.1f}s", flush=True)
    active_layers = ds_pack["active_layers"]
    h_ref_by_layer = ds_pack["h_ref_by_layer"]
    rms_final = float(ds_pack["rms_final"])
    rms_gate = float(ds_pack["rms_gate"])
    train_records = ds_pack["train_records"]
    val_records = ds_pack["val_unseen_records"]

    model_config = dict(
        d_model=cfg.d_model,
        d_proj=int(base_bundle.visual_projection_weight.shape[0]),
        num_tokens=cfg.num_tokens,
        num_layers=cfg.num_layers,
        hidden_dim=cfg.stage2.hidden_dim,
        lorentz_dim=cfg.stage2.lorentz_dim,
        num_queries=cfg.stage2.num_queries,
        n_heads=cfg.stage2.encoder_heads,
        curvature=cfg.stage2.curvature,
        max_tangent_norm=cfg.stage2.max_tangent_norm,
        kernel_rho=cfg.stage2.kernel_rho,
        fixed_tau=cfg.stage2.fixed_tau,
        min_tau_floor=cfg.stage2.min_tau_floor,
        max_total_value_norm=cfg.stage2.max_total_value_norm,
    )
    jepa = InterventionHyperbolicJEPA(**model_config).to(device)

    optimizer = torch.optim.AdamW(
        jepa.parameters(), lr=cfg.stage2.lr, weight_decay=cfg.stage2.weight_decay
    )
    rng = np.random.default_rng(cfg.stage2.seed + 505)

    all_layers_needed = list(range(cfg.num_layers))
    best_val_nmse = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in jepa.state_dict().items()}
    epoch_history: List[Dict[str, Any]] = []

    bsz = max(int(cfg.stage2.batch_contexts), 1)
    refresh_every = max(int(cfg.stage2.refresh_z_table_every_steps), 1)

    for epoch in range(1, cfg.stage2.epochs + 1):
        perm = rng.permutation(len(train_records)).tolist()
        z_table = _build_detached_z_lookup(jepa, dictionary, h_ref_by_layer, all_layers_needed, device)
        jepa.train()

        step_losses: List[float] = []
        for step_idx, i0 in enumerate(range(0, len(perm), bsz)):
            if step_idx > 0 and (step_idx % refresh_every == 0):
                z_table = _build_detached_z_lookup(jepa, dictionary, h_ref_by_layer, all_layers_needed, device)
                jepa.train()

            batch = [train_records[idx] for idx in perm[i0 : i0 + bsz]]
            optimizer.zero_grad(set_to_none=True)
            res = _compute_batch_jepa_loss(
                batch, jepa, dictionary, h_ref_by_layer, z_table, active_layers,
                rms_final, rms_gate, device, live_grad_encode=True,
            )
            loss = res["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(jepa.parameters(), max_norm=2.0)
            optimizer.step()
            step_losses.append(float(loss.detach().item()))

        val_metrics = evaluate_jepa_on_records(
            val_records, jepa, dictionary, h_ref_by_layer, active_layers,
            rms_final, rms_gate, bsz, device,
        )
        val_score = sum(
            metrics["physical_mse"] / scale**2
            for metrics, scale in zip(val_metrics.values(), (rms_final, rms_gate))
            if metrics.get("num_samples")
        )
        if val_score <= best_val_nmse:
            best_val_nmse = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in jepa.state_dict().items()}

        tr_mean = float(np.mean(step_losses)) if step_losses else None
        fe_m = val_metrics.get("final_512d_visual_delta", {})
        gt_m = val_metrics.get("downstream_197tok_gate_delta", {})
        tr_str = f"{tr_mean:.5f}" if tr_mean is not None else "n/a"
        print(
            f"[stage2] epoch {epoch}/{cfg.stage2.epochs} train_loss={tr_str} "
            f"val_score={val_score:.5f} best={best_val_nmse:.5f} "
            f"final_r2={fe_m.get('standard_r2_vs_target_mean', 'n/a')} final_mse={fe_m.get('physical_mse', 'n/a')} "
            f"gate_r2={gt_m.get('standard_r2_vs_target_mean', 'n/a')} gate_mse={gt_m.get('physical_mse', 'n/a')} "
            f"elapsed={time.time() - t_start:.1f}s",
            flush=True,
        )
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss_mean": tr_mean,
                "val_combined_nmse": val_score,
                "unseen_val": val_metrics,
            }
        )

    jepa.load_state_dict(best_state, strict=True)
    final_unseen_eval = evaluate_jepa_on_records(
        val_records, jepa, dictionary, h_ref_by_layer, active_layers,
        rms_final, rms_gate, bsz, device,
    )
    coord_bank = encode_dictionary_coordinate_bank(
        jepa.encoder, dictionary, h_ref_by_layer, list(range(cfg.num_layers)), device
    )

    layer_tag = "_".join(f"B{l + 1}" for l in active_layers)
    model_ckpt = cfg.checkpoints_path / f"stage2_jepa_{layer_tag}.pt"
    latest_model_ckpt = cfg.checkpoints_path / "stage2_jepa_latest.pt"
    coord_ckpt = cfg.checkpoints_path / f"stage2_primitive_coords_{layer_tag}.pt"
    latest_coord_ckpt = cfg.checkpoints_path / "stage2_primitive_coords_latest.pt"

    run_id = _artifact_fingerprint({"dataset_meta": ds_pack["meta"], **best_state})
    ckpt_payload = {
        "jepa_state_dict": best_state,
        "dictionary_checkpoint": str(dict_ckpt),
        "active_layers": active_layers,
        "rms_final": rms_final,
        "rms_gate": rms_gate,
        "isolation_audit": ds_pack["isolation_audit"],
        "model_config": model_config,
        "dataset_meta": ds_pack["meta"],
        "dataset_cache_path": ds_pack["cache_path"],
        "run_id": run_id,
    }
    atomic_torch_save(model_ckpt, ckpt_payload)
    atomic_torch_save(latest_model_ckpt, ckpt_payload)
    coord_payload = {"dictionary_checkpoint": str(dict_ckpt), "coord_bank": coord_bank, "run_id": run_id}
    atomic_torch_save(coord_ckpt, coord_payload)
    atomic_torch_save(latest_coord_ckpt, coord_payload)

    report = {
        "dictionary_checkpoint": str(dict_ckpt),
        "jepa_checkpoint": str(model_ckpt),
        "primitive_coordinate_bank": str(coord_ckpt),
        "active_layers": [f"B{l + 1}" for l in active_layers],
        "isolation_audit": ds_pack.get("isolation_audit", {}),
        "wall_time_sec": round(time.time() - t_start, 2),
        "best_unseen_val_metrics": final_unseen_eval,
        "epoch_history": epoch_history,
        "unused_stage1_primitives_removed": pruned,
        "training_status": "fitted" if train_records and cfg.stage2.epochs > 0 else "no_gradient_updates",
        "training_contexts": len(train_records),
        "validation_contexts": len(val_records),
    }
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if epoch_history:
            eps = [r["epoch"] for r in epoch_history]
            tr_l = [r["train_loss_mean"] for r in epoch_history]
            va_sc = [r.get("val_combined_nmse") for r in epoch_history]
            fe_r2 = [r["unseen_val"].get("final_512d_visual_delta", {}).get("standard_r2_vs_target_mean") for r in epoch_history]
            gt_r2 = [r["unseen_val"].get("downstream_197tok_gate_delta", {}).get("standard_r2_vs_target_mean") for r in epoch_history]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
            ax1.plot(eps, tr_l, "o-", label="Train Loss (NMSE)")
            ax1.plot(eps, va_sc, "s--", label="Unseen Val Combined NMSE")
            ax1.set_xlabel("Epoch"); ax1.set_ylabel("NMSE"); ax1.set_title("Stage 2 JEPA: Train & Unseen Val Loss")
            ax1.legend(); ax1.grid(True, alpha=0.3)

            if any(v is not None for v in fe_r2):
                ax2.plot(eps, fe_r2, "o-", label="Final 512-d Delta R²")
            if any(v is not None for v in gt_r2):
                ax2.plot(eps, gt_r2, "s--", label="Downstream 197-tok Gate Delta R²")
            ax2.set_xlabel("Epoch"); ax2.set_ylabel("R²"); ax2.set_title("Stage 2 JEPA: Unseen Val R²")
            ax2.legend(); ax2.grid(True, alpha=0.3)
            fig.tight_layout()
            cfg.reports_path.mkdir(parents=True, exist_ok=True)
            fig_p = cfg.reports_path / "stage2_training_curves.png"
            fig.savefig(fig_p, dpi=180)
            plt.close(fig)
            report["training_curves_figure"] = str(fig_p)
    except Exception as exc:
        print(f"[stage2] Plot warning: {exc}", flush=True)
    atomic_write_json(cfg.reports_path / f"stage2_jepa_train_{layer_tag}.json", report)
    return report
