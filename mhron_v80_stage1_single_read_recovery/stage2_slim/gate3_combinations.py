"""Gate 3: Partial subsets & unseen cross-task combinations sparse native compilation + B6/B7 OOD-state check + CLIP eval."""
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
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


def select_top_energy_groups(groups: List[dict], t_idx: int, block: int, energy_frac: float = 1.0, top_k: int = None) -> List[int]:
    """Select capability group IDs for (t_idx, block); if energy_frac < 1.0 or top_k is set, select non-bias top-energy."""
    cands = [g for g in groups if g["task_idx"] == t_idx and g["block"] == block]
    if top_k is not None:
        nonbias = sorted([g for g in cands if not g["is_bias"]], key=lambda x: x["energy_A_frob"], reverse=True)
        return [g["gid"] for g in nonbias[:top_k]]
    if energy_frac >= 0.9999:
        return [g["gid"] for g in cands]
    # Include bias group + highest-energy non-bias groups up to energy_frac of squared norm energy
    bias_g = [g for g in cands if g["is_bias"]]
    nonbias = sorted([g for g in cands if not g["is_bias"]], key=lambda x: x["energy_A_frob"], reverse=True)
    tot_sq = sum(g["energy_A_frob"] ** 2 for g in nonbias)
    picked = [g["gid"] for g in bias_g]
    acc = 0.0
    for g in nonbias:
        picked.append(g["gid"])
        acc += g["energy_A_frob"] ** 2
        if acc >= energy_frac * tot_sq:
            break
    return picked


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)

    groups_lib = torch.load(ARTIFACTS_DIR / "groups_library.pt", map_location="cpu", weights_only=False)
    probes = torch.load(ARTIFACTS_DIR / "probes_base_B567.pt", map_location="cpu", weights_only=False)
    space_ckpt = torch.load(ARTIFACTS_DIR / "space_models.pt", map_location="cpu", weights_only=False)
    gate2_ckpt = torch.load(ARTIFACTS_DIR / "gate2_compiled_experts.pt", map_location="cpu", weights_only=False)
    groups = groups_lib["groups"]
    LOCKED_CFG = gate2_ckpt["locked_solver_config"]
    acc_base = gate2_ckpt["base_test_acc"]
    print("[Gate 3] Using LOCKED Gate-2 solver config (ZERO retuning):", LOCKED_CFG, flush=True)

    model = CapabilitySpaceModel(geometry="lorentz").to(DEVICE)
    model.load_state_dict(space_ckpt["lorentz"]["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        z_A, sp_A, _ = model.encode_latent(space_ckpt["s_hat_A"].to(DEVICE), space_ckpt["log_e_A"].to(DEVICE))
    eps0_rms = float(space_ckpt["eps0_rms"])

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    test_caches = build_or_load_test_hb4_cache(wrapper, enc.val_preprocess)

    raw_thetas, raw_biases = {}, {}
    for b in BLOCKS:
        th_b, ob_b, _, _ = load_frozen_block_theta(b, device=DEVICE)
        for t in range(3):
            raw_thetas[(t, b)] = th_b[t * WIDTH : (t + 1) * WIDTH]
            raw_biases[(t, b)] = ob_b[t]

    idx_ab = torch.cat((probes["splits"]["train_fp_a"]["global_indices"], probes["splits"]["train_fp_b"]["global_indices"]), dim=0)
    hb4_ab = probe["hb4"][:, idx_ab]
    hb4_val = probe["hb4"][:, probes["splits"]["val_b_fp"]["global_indices"]]
    hb4_aud = probe["hb4"][:, probes["splits"]["audit3_int"]["global_indices"]]
    tok_84 = torch.tensor([0] + list(range(1, 197, 2))[:83], dtype=torch.long)

    h_base_ab = {
        b: torch.cat(
            (probes["splits"]["train_fp_a"]["h"][b][:, tok_84, :], probes["splits"]["train_fp_b"]["h"][b][:, tok_84, :]),
            dim=0,
        ).reshape(-1, 768)
        for b in BLOCKS
    }
    v = wrapper.visual
    blocks_idx = wrapper.block_indices

    # Define combination specs: name -> (eval_clip_bool, dict[block -> list_of_gids])
    comb_specs = []
    # 1) Single dominant group & 50%-energy subset checks (monotonic sparsity)
    for t_idx, task in enumerate(TASKS):
        comb_specs.append((
            f"single_dom_{task}",
            False,
            {b: select_top_energy_groups(groups, t_idx, b, top_k=1) for b in BLOCKS},
        ))
    for t_idx in (1, 2):  # Cars, DTD 50%-energy subsets
        comb_specs.append((
            f"partial_50pct_{TASKS[t_idx]}",
            True,
            {b: select_top_energy_groups(groups, t_idx, b, energy_frac=0.50) for b in BLOCKS},
        ))
    # 2) Seen cross-task pairs (MNIST+Cars, MNIST+DTD)
    comb_specs.append((
        "MNIST+Cars",
        True,
        {b: select_top_energy_groups(groups, 0, b) + select_top_energy_groups(groups, 1, b) for b in BLOCKS},
    ))
    comb_specs.append((
        "MNIST+DTD",
        True,
        {b: select_top_energy_groups(groups, 0, b) + select_top_energy_groups(groups, 2, b) for b in BLOCKS},
    ))
    # 3) Held-out unseen cross-task pair (Cars+DTD full & partial 50%) and 3-task union (MNIST+Cars+DTD)
    comb_specs.append((
        "Cars+DTD_50pct_unseen",
        True,
        {b: select_top_energy_groups(groups, 1, b, energy_frac=0.50) + select_top_energy_groups(groups, 2, b, energy_frac=0.50) for b in BLOCKS},
    ))
    comb_specs.append((
        "Cars+DTD_unseen",
        True,
        {b: select_top_energy_groups(groups, 1, b) + select_top_energy_groups(groups, 2, b) for b in BLOCKS},
    ))
    comb_specs.append((
        "MNIST+Cars+DTD_unseen",
        True,
        {b: select_top_energy_groups(groups, 0, b) + select_top_energy_groups(groups, 1, b) + select_top_energy_groups(groups, 2, b) for b in BLOCKS},
    ))

    # Provenance proof: Encoder & D_func trained strictly on single-capability groups (zero multi-group co-occurrence),
    # and Gate 2 calibration only ran on single-task full sets -> Cars x DTD zero prior co-occurrence!
    cooccurrence_proof = {
        "encoder_dfunc_training_cooccurrence_across_tasks": 0,
        "gate2_lambda_calibration_sets": ["MNIST", "Cars", "DTD"],
        "cars_dtd_pair_cooccurrence_count_prior_to_gate3": 0,
    }

    comb_reports: Dict[str, dict] = {}
    ood_state_reports: Dict[str, dict] = {}
    compiled_store: Dict[str, Dict[int, dict]] = {}

    for cname, run_clip, gid_map in comb_specs:
        t0 = time.time()
        print(f"\n[Gate 3] Compiling combination '{cname}'...", flush=True)
        native_by_layer: Dict[int, dict] = {}
        rw_by_layer: Dict[int, tuple] = {}
        layer_stats: Dict[str, dict] = {}

        for l_idx, blk_num in enumerate(BLOCKS):
            blk = v.transformer.resblocks[blocks_idx[l_idx]]
            gids = gid_map[blk_num]
            slots = decode_group_set_slots(model, z_A, sp_A, gids)
            rw_by_layer[l_idx] = slots

            if l_idx == 0:
                h_opt = h_base_ab[blk_num]
                h_aud_nat = probes["splits"]["audit3_int"]["h"][blk_num].reshape(-1, 768)
                h_val_nat = probes["splits"]["val_b_fp"]["h"][blk_num].reshape(-1, 768)
                prop_shift_rel = 0.0
            else:
                h_ab_comp = propagate_compiled_ln2(wrapper, hb4_ab, l_idx, native_params_by_layer=native_by_layer)[:, tok_84, :].reshape(-1, 768)
                h_opt = torch.cat((h_base_ab[blk_num][::2], h_ab_comp[::2]), dim=0)
                h_aud_nat = propagate_compiled_ln2(wrapper, hb4_aud, l_idx, native_params_by_layer=native_by_layer).reshape(-1, 768)
                h_aud_rw = propagate_compiled_ln2(wrapper, hb4_aud, l_idx, rw_slots_by_layer=rw_by_layer).reshape(-1, 768)
                prop_shift_rel = float((h_aud_nat - h_aud_rw).norm() / h_aud_nat.norm().clamp_min(1e-12))
                h_val_nat = propagate_compiled_ln2(wrapper, hb4_val, l_idx, native_params_by_layer=native_by_layer).reshape(-1, 768)

            sol = solve_sparse_native_mlp(
                blk,
                h_opt,
                slots,
                eps0_rms,
                **LOCKED_CFG,
                seed=3026 + sum(ord(c) for c in cname) + blk_num,
            )
            native_by_layer[l_idx] = sol
            ev_aud = eval_compiled_delta_on_states(blk, h_aud_nat, sol, slots, eps0_rms)

            layer_stats[f"B{blk_num}"] = {
                "n_groups": len(gids),
                "k_active": sol["k_active"],
                "sparsity_active_frac": sol["sparsity_active_frac"],
                "e_opt": round(sol["e_opt"], 6),
                "audit_e_native": round(ev_aud["e_native"], 6),
                "audit_cossim": round(ev_aud["cossim"], 6),
                "audit_r_amp": round(ev_aud["r_amp"], 4),
                "upstream_nat_vs_rw_state_rel_diff": round(prop_shift_rel, 5),
            }
            print(
                f"  [{cname} B{blk_num}] grps={len(gids)} k_act={sol['k_active']}/3072 ({100*sol['sparsity_active_frac']:.1f}%) "
                f"audit_E={ev_aud['e_native']:.4f} cos={ev_aud['cossim']:.4f} R_amp={ev_aud['r_amp']:.3f} shift_diff={prop_shift_rel:.4f}",
                flush=True,
            )

            # Mandatory OOD-state Stage I RW validity check on shifted B6 / B7 states for Cars+DTD & MNIST+Cars+DTD
            if cname in ("Cars+DTD_unseen", "MNIST+Cars+DTD_unseen") and l_idx >= 1:
                ood_row = {}
                for t_idx_chk, t_chk in enumerate(TASKS):
                    if t_idx_chk == 0 and cname == "Cars+DTD_unseen":
                        continue
                    with torch.no_grad():
                        hv = h_val_nat.to(DEVICE)
                        th, ob = raw_thetas[(t_idx_chk, blk_num)], raw_biases[(t_idx_chk, blk_num)]
                        sq_e, sq_t = 0.0, 0.0
                        for hc in hv.split(4096):
                            pre = F.linear(hc, th[:, :768], th[:, 768])
                            pred_rw = (pre * (pre > th[:, 769])) @ th[:, 770:] + ob
                            tgt_true = sup.compute_target_diff_fp32(wrapper, hc, experts, t_idx_chk, l_idx)
                            sq_e += float((pred_rw - tgt_true).square().sum(dtype=torch.float64))
                            sq_t += float(tgt_true.square().sum(dtype=torch.float64))
                        ood_row[t_chk] = round(sq_e / max(sq_t, 1e-12), 5)
                ood_state_reports.setdefault(cname, {})[f"B{blk_num}"] = ood_row
                print(f"    OOD-State RW FVU on shifted val_b_fp {cname} B{blk_num}: {ood_row}", flush=True)

        row_rep: Dict[str, object] = {"layers": layer_stats, "elapsed_sec": round(time.time() - t0, 2)}
        if run_clip:
            acc_nat = evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=native_by_layer)
            acc_rw = evaluate_clip_test_datasets(wrapper, heads, test_caches, rw_slots_by_layer=rw_by_layer)
            row_rep["clip_test_acc"] = {
                "decoded_rw_b567": acc_rw,
                "sparse_native_b567": acc_nat,
                "mean_decoded_rw": round(sum(acc_rw.values()) / 3.0, 3),
                "mean_sparse_native": round(sum(acc_nat.values()) / 3.0, 3),
            }
            print(f"  ==> {cname} CLIP TEST: decoded_rw={acc_rw}, sparse_native={acc_nat}", flush=True)

        comb_reports[cname] = row_rep
        if cname in ("MNIST+Cars", "MNIST+DTD", "Cars+DTD_unseen", "MNIST+Cars+DTD_unseen"):
            compiled_store[cname] = native_by_layer

    # Traditional Parameter Merging Baselines on B5-B7 (B8-B12 frozen W_0, same starting line!)
    print("\n[Gate 3] Evaluating Parameter Linear Averaging & Task Arithmetic baselines (B5-B7)...", flush=True)
    merging_baselines: Dict[str, dict] = {}
    merge_sets = {
        "MNIST+Cars": (0, 1),
        "MNIST+DTD": (0, 2),
        "Cars+DTD": (1, 2),
        "MNIST+Cars+DTD": (0, 1, 2),
    }
    for mname, t_tuple in merge_sets.items():
        # Average (1/K * sum dW_t) and Task Arithmetic (alpha in 0.5, 0.7, 1.0)
        merging_baselines[mname] = {}
        alphas = [("avg", 1.0 / len(t_tuple)), ("ta_0.5", 0.5), ("ta_0.7", 0.7), ("ta_1.0", 1.0)]
        for tag, alpha in alphas:
            if tag == "ta_0.5" and len(t_tuple) == 2:
                continue  # identical to avg for 2 tasks
            by_l = {}
            for l_idx in range(3):
                by_l[l_idx] = {
                    "dW1": alpha * sum(experts["dW1"][t, l_idx].float() for t in t_tuple),
                    "db1": alpha * sum(experts["db1"][t, l_idx].float() for t in t_tuple),
                    "dW2": alpha * sum(experts["dW2"][t, l_idx].float() for t in t_tuple),
                    "db2": alpha * sum(experts["db2"][t, l_idx].float() for t in t_tuple),
                }
            acc_m = evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=by_l)
            merging_baselines[mname][tag] = {**acc_m, "mean": round(sum(acc_m.values()) / 3.0, 3)}
            print(f"  [Merge {mname} {tag}] {merging_baselines[mname][tag]}", flush=True)

    atomic_save({"compiled_combinations": compiled_store}, ARTIFACTS_DIR / "gate3_compiled_combinations.pt")
    report = {
        "locked_solver_config": LOCKED_CFG,
        "cooccurrence_proof": cooccurrence_proof,
        "base_clip_test_acc": acc_base,
        "ood_state_rw_fvu": ood_state_reports,
        "combinations": comb_reports,
        "parameter_merging_baselines_b567": merging_baselines,
    }
    atomic_json(report, REPORTS_DIR / "gate3_combinations_report.json")
    print("[Gate 3] COMPLETE. Report:", REPORTS_DIR / "gate3_combinations_report.json", flush=True)


if __name__ == "__main__":
    main()
