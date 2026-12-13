"""Gate 2: Direct sparse native MLP parameter reconstruction for single experts (MNIST, Cars, DTD across B5->B6->B7)."""
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_slim import ARTIFACTS_DIR, REPORTS_DIR
from stage2_slim.models import CapabilitySpaceModel
from stage2_slim.sparse_native_solver import (
    build_or_load_test_hb4_cache,
    decode_group_set_slots,
    eval_compiled_delta_on_states,
    eval_rw_slots,
    evaluate_clip_test_datasets,
    propagate_compiled_ln2,
    solve_sparse_native_mlp,
)
from stage2_v80.data_splits import (
    BLOCKS,
    DEVICE,
    TASKS,
    WIDTH,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)
from stage2_v80.stage1_freeze import load_frozen_block_theta


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)

    groups_lib = torch.load(ARTIFACTS_DIR / "groups_library.pt", map_location="cpu", weights_only=False)
    probes = torch.load(ARTIFACTS_DIR / "probes_base_B567.pt", map_location="cpu", weights_only=False)
    space_ckpt = torch.load(ARTIFACTS_DIR / "space_models.pt", map_location="cpu", weights_only=False)
    groups = groups_lib["groups"]

    # Load frozen Lorentz-64D + D_func
    model = CapabilitySpaceModel(geometry="lorentz").to(DEVICE)
    model.load_state_dict(space_ckpt["lorentz"]["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        s_A = space_ckpt["s_hat_A"].to(DEVICE)
        e_A = space_ckpt["log_e_A"].to(DEVICE)
        z_A, sp_A, _ = model.encode_latent(s_A, e_A)

    eps0_rms = float(space_ckpt["eps0_rms"])

    # Load CLIP, heads, experts, probe
    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    test_caches = build_or_load_test_hb4_cache(wrapper, enc.val_preprocess)

    # Precompute decoded slots for every (task_idx, block)
    mod_to_gids: Dict[Tuple[int, int], List[int]] = {(t, b): [] for t in range(3) for b in BLOCKS}
    for g in groups:
        mod_to_gids[(g["task_idx"], g["block"])].append(g["gid"])

    decoded_slots: Dict[Tuple[int, int], tuple] = {}
    for t_idx in range(3):
        for b in BLOCKS:
            decoded_slots[(t_idx, b)] = decode_group_set_slots(model, z_A, sp_A, mod_to_gids[(t_idx, b)])

    # Raw Stage-I physical parameters for reference comparisons only
    raw_thetas, raw_biases = {}, {}
    for b in BLOCKS:
        th_b, ob_b, _, _ = load_frozen_block_theta(b, device=DEVICE)
        for t in range(3):
            raw_thetas[(t, b)] = th_b[t * WIDTH : (t + 1) * WIDTH]
            raw_biases[(t, b)] = ob_b[t]

    # Optimization probe indices strictly from train_fp_a U train_fp_b (zero labels!)
    idx_ab = torch.cat((probes["splits"]["train_fp_a"]["global_indices"], probes["splits"]["train_fp_b"]["global_indices"]), dim=0)
    hb4_ab = probe["hb4"][:, idx_ab]  # [197, 768, 768]
    # Subsample 84 tokens/img cleanly across AB (64,512 tokens) and full 197 for val/audit
    tok_84 = torch.tensor([0] + list(range(1, 197, 2))[:83], dtype=torch.long)

    h_base_ab = {
        b: torch.cat(
            (probes["splits"]["train_fp_a"]["h"][b][:, tok_84, :], probes["splits"]["train_fp_b"]["h"][b][:, tok_84, :]),
            dim=0,
        ).reshape(-1, 768)
        for b in BLOCKS
    }
    h_base_val = {b: probes["splits"]["val_b_fp"]["h"][b].reshape(-1, 768) for b in BLOCKS}
    h_base_audit = {b: probes["splits"]["audit3_int"]["h"][b].reshape(-1, 768) for b in BLOCKS}

    v = wrapper.visual
    blocks_idx = wrapper.block_indices

    # 1) Calibrate Prox-GroupAdam sparsity lambda ONCE on B5 (all 3 tasks) using val_b_fp (strictly leaving audit3_int & test untouched)
    print("[Gate 2] Calibrating Prox-GroupAdam lambda on B5 using val_b_fp...", flush=True)
    sweep_candidates = [1e-4, 3e-4, 8e-4, 2e-3]
    sweep_rows = []
    blk5 = v.transformer.resblocks[blocks_idx[0]]
    for lam_c in sweep_candidates:
        vals_e, vals_sp = [], []
        for t_idx, task in enumerate(TASKS):
            sol = solve_sparse_native_mlp(
                blk5, h_base_ab[5], decoded_slots[(t_idx, 5)], eps0_rms,
                lam=lam_c, gamma=1e-4, lr=3e-3, prox_steps=800, polish_steps=200, seed=2026 + t_idx
            )
            ev = eval_compiled_delta_on_states(blk5, h_base_val[5], sol, decoded_slots[(t_idx, 5)], eps0_rms)
            vals_e.append(ev["e_native"])
            vals_sp.append(sol["sparsity_active_frac"])
        mean_e = sum(vals_e) / 3.0
        mean_sp = sum(vals_sp) / 3.0
        sweep_rows.append({"lam": lam_c, "val_e_native_mean": round(mean_e, 5), "active_frac_mean": round(mean_sp, 4), "per_task_e": vals_e, "per_task_sp": vals_sp})
        print(f"  sweep lam={lam_c:.4f}: val_e_native={mean_e:.5f}, active_frac={100*mean_sp:.1f}%", flush=True)

    feasible = [r for r in sweep_rows if r["val_e_native_mean"] <= 0.06 and r["active_frac_mean"] < 0.85]
    if not feasible:
        feasible = [r for r in sweep_rows if r["val_e_native_mean"] <= 0.08]
    chosen = min(feasible, key=lambda r: r["active_frac_mean"]) if feasible else min(sweep_rows, key=lambda r: r["val_e_native_mean"])
    LOCKED_CFG = {"lam": float(chosen["lam"]), "gamma": 1e-4, "lr": 3e-3, "prox_steps": 800, "polish_steps": 200, "batch_size": 2048}
    print("[Gate 2] LOCKED SOLVER CONFIG:", LOCKED_CFG, flush=True)

    # 2) Base CLIP test_dataset baseline (B5-B12 all W_0)
    acc_base = evaluate_clip_test_datasets(wrapper, heads, test_caches)
    print(f"[Gate 2] Base CLIP test acc: {acc_base}", flush=True)

    # 3) Sequential B5 -> B6 -> B7 single-expert sparse compilation
    compiled_experts: Dict[str, Dict[int, dict]] = {}
    expert_reports: Dict[str, dict] = {}
    hb4_val = probe["hb4"][:, probes["splits"]["val_b_fp"]["global_indices"]]

    for t_idx, task in enumerate(TASKS):
        t0 = time.time()
        print(f"\n[Gate 2] Compiling single expert {task} sequentially (B5 -> B6 -> B7)...", flush=True)
        native_by_layer: Dict[int, dict] = {}
        rw_by_layer: Dict[int, tuple] = {}
        layer_reports: Dict[str, dict] = {}

        for l_idx, blk_num in enumerate(BLOCKS):
            blk = v.transformer.resblocks[blocks_idx[l_idx]]
            slots = decoded_slots[(t_idx, blk_num)]
            rw_by_layer[l_idx] = slots

            if l_idx == 0:
                h_opt = h_base_ab[blk_num]
                h_val_mix = h_base_val[blk_num]
            else:
                h_ab_comp = propagate_compiled_ln2(wrapper, hb4_ab, l_idx, native_params_by_layer=native_by_layer)[:, tok_84, :].reshape(-1, 768)
                h_opt = torch.cat((h_base_ab[blk_num][::2], h_ab_comp[::2]), dim=0)
                h_val_comp = propagate_compiled_ln2(wrapper, hb4_val, l_idx, native_params_by_layer=native_by_layer).reshape(-1, 768)
                h_val_mix = h_val_comp

            sol = solve_sparse_native_mlp(
                blk,
                h_opt,
                slots,
                eps0_rms,
                **LOCKED_CFG,
                seed=2026 + 100 * t_idx + blk_num,
            )
            native_by_layer[l_idx] = sol

            # Evaluate vs decoded RW, vs raw Stage-I, and vs ground-truth expert MLP on val_b_fp & audit3_int
            ev_val_dec = eval_compiled_delta_on_states(blk, h_val_mix, sol, slots, eps0_rms)
            ev_aud_dec = eval_compiled_delta_on_states(blk, h_base_audit[blk_num], sol, slots, eps0_rms)

            def raw_rw_fn(h_in):
                th, ob = raw_thetas[(t_idx, blk_num)], raw_biases[(t_idx, blk_num)]
                pre = F.linear(h_in, th[:, :768], th[:, 768])
                return (pre * (pre > th[:, 769])) @ th[:, 770:] + ob

            def true_exp_fn(h_in):
                return sup.compute_target_diff_fp32(wrapper, h_in, experts, t_idx, l_idx)

            ev_val_raw = eval_compiled_delta_on_states(blk, h_val_mix, sol, raw_rw_fn, eps0_rms)
            ev_val_true = eval_compiled_delta_on_states(blk, h_val_mix, sol, true_exp_fn, eps0_rms)

            # Single-block CLIP test acc (vs true expert on same single block, B8-B12 base)
            acc_blk_nat = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, native_params_by_layer={l_idx: sol})[task]
            acc_blk_rw = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, rw_slots_by_layer={l_idx: slots})[task]
            acc_blk_tru = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, expert_override=(experts, t_idx), expert_layers=(l_idx,))[task]

            layer_reports[f"B{blk_num}"] = {
                "k_active": sol["k_active"],
                "sparsity_active_frac": sol["sparsity_active_frac"],
                "e_opt": round(sol["e_opt"], 6),
                "param_l2": round(sol["param_l2"], 3),
                "val_vs_decoded": {k: round(val, 6) for k, val in ev_val_dec.items()},
                "val_vs_raw_stage1": {k: round(val, 6) for k, val in ev_val_raw.items()},
                "val_vs_true_expert": {k: round(val, 6) for k, val in ev_val_true.items()},
                "audit_base_vs_decoded": {k: round(val, 6) for k, val in ev_aud_dec.items()},
                "clip_single_block_acc": {
                    "base": acc_base[task],
                    "true_expert": acc_blk_tru,
                    "decoded_rw": acc_blk_rw,
                    "sparse_native": acc_blk_nat,
                },
            }
            print(
                f"  [{task} B{blk_num}] k_act={sol['k_active']}/3072 ({100*sol['sparsity_active_frac']:.1f}%) "
                f"E_val_dec={ev_val_dec['e_native']:.4f} E_val_true={ev_val_true['e_native']:.4f} "
                f"CLIP(true={acc_blk_tru:.2f}, rw={acc_blk_rw:.2f}, sparse={acc_blk_nat:.2f})",
                flush=True,
            )

        # Cumulative 3-layer (B5+B6+B7) CLIP test_dataset evaluation:
        #   (1) B8-B12 at base W_0 (ceiling reference for Gate 3 cross-task combinations)
        #   (2) B8-B12 at own expert (exact 3-layer cumulative replacement inside full expert!)
        acc_cum_nat = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, native_params_by_layer=native_by_layer)[task]
        acc_cum_rw = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, rw_slots_by_layer=rw_by_layer)[task]
        acc_cum_tru = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, expert_override=(experts, t_idx), expert_layers=(0, 1, 2))[task]

        acc_full_b512_tru = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, expert_override=(experts, t_idx), expert_layers=tuple(range(8)))[task]
        acc_full_nat = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, native_params_by_layer=native_by_layer, tail_expert_override=(experts, t_idx))[task]
        acc_full_rw = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, rw_slots_by_layer=rw_by_layer, tail_expert_override=(experts, t_idx))[task]

        compiled_experts[task] = native_by_layer
        expert_reports[task] = {
            "layers": layer_reports,
            "b567_only_base_tail_clip_acc": {
                "base_clip": acc_base[task],
                "true_expert_b567_only": acc_cum_tru,
                "decoded_rw_b567": acc_cum_rw,
                "sparse_native_b567": acc_cum_nat,
                "sparse_minus_decoded_pp": round(acc_cum_nat - acc_cum_rw, 3),
                "sparse_minus_true_b567_pp": round(acc_cum_nat - acc_cum_tru, 3),
            },
            "full_expert_b567_replacement_clip_acc": {
                "true_expert_full_b5_to_b12": acc_full_b512_tru,
                "decoded_rw_b567_plus_exp_b8_12": acc_full_rw,
                "sparse_native_b567_plus_exp_b8_12": acc_full_nat,
                "sparse_minus_full_expert_pp": round(acc_full_nat - acc_full_b512_tru, 3),
                "sparse_minus_decoded_pp": round(acc_full_nat - acc_full_rw, 3),
            },
            "elapsed_sec": round(time.time() - t0, 2),
        }
        print(
            f"  ==> {task} CUMULATIVE CLIP: base={acc_base[task]:.2f} | "
            f"[B8-12=base: tru={acc_cum_tru:.2f}, rw={acc_cum_rw:.2f}, sparse={acc_cum_nat:.2f}] | "
            f"[B8-12=expert: tru={acc_full_b512_tru:.2f}, rw={acc_full_rw:.2f}, sparse={acc_full_nat:.2f}]",
            flush=True,
        )

    atomic_save(
        {"locked_solver_config": LOCKED_CFG, "compiled_experts": compiled_experts, "base_test_acc": acc_base},
        ARTIFACTS_DIR / "gate2_compiled_experts.pt",
    )
    report = {
        "lambda_calibration_sweep_val_b5": sweep_rows,
        "locked_solver_config": LOCKED_CFG,
        "base_clip_test_acc": acc_base,
        "experts": expert_reports,
    }
    atomic_json(report, REPORTS_DIR / "gate2_single_expert_report.json")
    print("[Gate 2] COMPLETE. Report:", REPORTS_DIR / "gate2_single_expert_report.json", flush=True)


if __name__ == "__main__":
    main()
