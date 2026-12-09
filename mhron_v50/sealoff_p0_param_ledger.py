import argparse
import hashlib
import json
import os
import time
from typing import Dict, List

import torch

from diag_oracle_and_read import load_phase0_bundle
from diag_v50_org_and_conflict import load_ckpt_and_route
from mhron40_data import TASKS_3, disable_tf32
from rw_crosscoder import TARGET_BLOCKS
from train_mhron50_stage2 import load_full_expert_deltas


def _tensor_ledger_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[
            "/root/autodl-tmp/mhron_v50/results/lor_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results_diag_unshackled/lor_16d_unshackled_64x32_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/euc_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/nogeom_cc_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/rand_part_checkpoint.pt",
        ],
    )
    parser.add_argument("--alpha_star", type=float, default=0.65)
    parser.add_argument("--out_json", type=str, default="/root/autodl-tmp/mhron_v50/results/v50_param_attribution_ledger.json")
    parser.add_argument("--out_pt", type=str, default="/root/autodl-tmp/mhron_v50/results/v50_param_attribution_ledger.pt")
    args = parser.parse_args()

    t0 = time.time()
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_phase0_bundle(device=device)
    deltas = load_full_expert_deltas(bundle, device=device)

    T, L = len(TASKS_3), len(TARGET_BLOCKS)
    N_HID = 3072
    alpha_star = float(args.alpha_star)

    act_mask = bundle["act_mask"].bool().view(T, L, N_HID)
    exp_dW1 = deltas["exp_dW1"].float()
    exp_db1 = deltas["exp_db1"].float()
    exp_dW2 = deltas["exp_dW2"].float()
    exp_db2 = deltas["exp_db2"].float()

    res_dW1 = deltas["res_dW1"].float()
    res_db1 = deltas["res_db1"].float()
    res_dW2 = deltas["res_dW2"].float()

    act_dW1 = exp_dW1 - res_dW1
    act_db1 = exp_db1 - res_db1
    act_dW2 = exp_dW2 - res_dW2

    # TA anchor tensors for algebraic conservation checks
    dw1_ta = alpha_star * exp_dW1.sum(dim=0)
    db1_ta = alpha_star * exp_db1.sum(dim=0)
    dw2_ta = alpha_star * exp_dW2.sum(dim=0)
    db2_ta = alpha_star * exp_db2.sum(dim=0)

    # Disjointness sanity: active vs residual neurons per (t, l, i)
    act_in_res_err = float((act_dW1[~act_mask].abs().max().item() if bool((~act_mask).any()) else 0.0))
    res_in_act_err = float((res_dW1[act_mask].abs().max().item() if bool(act_mask.any()) else 0.0))

    # Per-neuron exact active squared-Frobenius energy [T, L, 3072]
    e_neu_w1 = (act_dW1 ** 2).sum(dim=-1)
    e_neu_b1 = act_db1 ** 2
    e_neu_w2 = (act_dW2 ** 2).sum(dim=-2)
    e_neu_tot = e_neu_w1 + e_neu_b1 + e_neu_w2

    # Reference expert parameter energies [T]
    tot_exp_energy_by_task = [
        float((exp_dW1[t] ** 2).sum().item() + (exp_db1[t] ** 2).sum().item() + (exp_dW2[t] ** 2).sum().item() + (exp_db2[t] ** 2).sum().item())
        for t in range(T)
    ]
    act_energy_by_task = [float(e_neu_tot[t].sum().item()) for t in range(T)]
    res_energy_by_task = [
        float((res_dW1[t] ** 2).sum().item() + (res_db1[t] ** 2).sum().item() + (res_dW2[t] ** 2).sum().item())
        for t in range(T)
    ]
    db2_energy_by_task = [float((exp_db2[t] ** 2).sum().item()) for t in range(T)]

    parameter_mapping_contract = {
        "W1_c_fc_weight": "Neuron-row slice Delta_W1[t, l, i, :] (dim=768) attributed via region weights a[t, l, i, u] when act_mask[t, l, i] is True; inactive rows go to residual.",
        "b1_c_fc_bias": "Neuron scalar element Delta_b1[t, l, i] (dim=1) attributed via a[t, l, i, u] when act_mask[t, l, i] is True; inactive elements go to residual.",
        "W2_c_proj_weight": "Neuron-column slice Delta_W2[t, l, :, i] (dim=768) attributed via a[t, l, i, u] when act_mask[t, l, i] is True; inactive columns go to residual.",
        "db2_c_proj_bias": "Unattributed MLP output bias Delta_b2[t, l, :] (768 params per layer, 6,144 per task, 18,432 total). Has no hidden-neuron index i; locked at alpha* in P2/P3.",
        "null_channel": "Active-neuron fallback weight a_null[t, l, i] = 1 - sum_u a[t, l, i, u]. Covers active parameters not claimed by any capability region; locked at alpha* in P2/P3.",
        "residual_channel": "Inactive-neuron parameter delta (~act_mask[t, l, i], pruned below 99% layer energy threshold in Phase 0); carries zero region identity and stays locked at alpha*.",
        "multi_membership_note": "Neurons can hold soft/sparse weights across multiple regions (sum_u a[t, l, i, u] + a_null[t, l, i] = 1), so per-region Frobenius norms reflect weighted parameter carriers rather than mutually disjoint subsets.",
    }

    pt_payload: Dict[str, dict] = {
        "alpha_star": alpha_star,
        "tasks": list(TASKS_3),
        "target_blocks": list(TARGET_BLOCKS),
        "act_mask": act_mask.cpu(),
        "models": {},
    }
    models_json: Dict[str, dict] = {}

    for cp in args.ckpts:
        tm = time.time()
        model = load_ckpt_and_route(cp, bundle, device)
        tag = model["tag"]
        router = model["router"]
        a_hard_full = model["as_ev"]["a_hard_reg"].float().view(T, L, N_HID, -1)
        a_null = model["as_ev"]["a_hard_null"].float().view(T, L, N_HID)
        act_u_t = torch.where(router.active_region_mask)[0]
        act_u = act_u_t.tolist()
        a_hard = a_hard_full[..., act_u_t]  # [T, L, 3072, K_act]

        # 1. Complete 4-tensor conservation checks (W1, b1, W2, db2)
        sum_a = a_hard.sum(dim=-1)
        cons_err_all = float((sum_a + a_null - 1.0).abs().max().item())
        cons_err_active = float((sum_a[act_mask] + a_null[act_mask] - 1.0).abs().max().item())
        assert cons_err_all < 1e-5, f"{tag} conservation error {cons_err_all}"

        w_tot = sum_a + a_null  # [T, L, 3072]
        rec_t_w1 = w_tot.unsqueeze(-1) * act_dW1 + res_dW1
        rec_t_b1 = w_tot * act_db1 + res_db1
        rec_t_w2 = w_tot.unsqueeze(-2) * act_dW2 + res_dW2

        max_task_w1_diff = float((rec_t_w1 - exp_dW1).abs().max().item())
        max_task_b1_diff = float((rec_t_b1 - exp_db1).abs().max().item())
        max_task_w2_diff = float((rec_t_w2 - exp_dW2).abs().max().item())

        ta_rec_w1 = alpha_star * rec_t_w1.sum(dim=0)
        ta_rec_b1 = alpha_star * rec_t_b1.sum(dim=0)
        ta_rec_w2 = alpha_star * rec_t_w2.sum(dim=0)
        ta_rec_db2 = alpha_star * exp_db2.sum(dim=0)

        max_ta_w1_diff = float((ta_rec_w1 - dw1_ta).abs().max().item())
        max_ta_b1_diff = float((ta_rec_b1 - db1_ta).abs().max().item())
        max_ta_w2_diff = float((ta_rec_w2 - dw2_ta).abs().max().item())
        max_ta_db2_diff = float((ta_rec_db2 - db2_ta).abs().max().item())

        for nm, val in (
            ("max_task_w1_diff", max_task_w1_diff),
            ("max_task_b1_diff", max_task_b1_diff),
            ("max_task_w2_diff", max_task_w2_diff),
            ("max_ta_w1_diff", max_ta_w1_diff),
            ("max_ta_b1_diff", max_ta_b1_diff),
            ("max_ta_w2_diff", max_ta_w2_diff),
            ("max_ta_db2_diff", max_ta_db2_diff),
        ):
            assert val < 1e-5, f"{tag} failed {nm}={val}"

        conservation_checks = {
            "cons_err_all": cons_err_all,
            "cons_err_active": cons_err_active,
            "max_task_w1_diff": max_task_w1_diff,
            "max_task_b1_diff": max_task_b1_diff,
            "max_task_w2_diff": max_task_w2_diff,
            "max_ta_w1_diff": max_ta_w1_diff,
            "max_ta_b1_diff": max_ta_b1_diff,
            "max_ta_w2_diff": max_ta_w2_diff,
            "max_ta_db2_diff": max_ta_db2_diff,
            "act_in_res_err": act_in_res_err,
            "res_in_act_err": res_in_act_err,
            "all_passed": True,
        }

        # 2. Exact additive parameter-mass & Frobenius energy decomposition
        # Linear neuron-energy partition: sum_u a_u * E_i + a_null * E_i + E_res + E_db2 == E_exp
        # Vector Frobenius partition: ||(1-a_null)*act||^2 + ||a_null*act||^2 + 2<attr, null> + ||res||^2 + ||db2||^2 == ||exp||^2
        attr_vec_w1 = sum_a.unsqueeze(-1) * act_dW1
        attr_vec_b1 = sum_a * act_db1
        attr_vec_w2 = sum_a.unsqueeze(-2) * act_dW2
        null_vec_w1 = a_null.unsqueeze(-1) * act_dW1
        null_vec_b1 = a_null * act_db1
        null_vec_w2 = a_null.unsqueeze(-2) * act_dW2

        per_task_energy = {}
        global_lin_attr = 0.0
        global_lin_null = 0.0
        global_vec_attr = 0.0
        global_vec_null = 0.0
        global_vec_cross = 0.0
        max_energy_identity_rel_err = 0.0

        for t in range(T):
            lin_attr_t = float((sum_a[t] * e_neu_tot[t]).sum().item())
            lin_null_t = float((a_null[t] * e_neu_tot[t]).sum().item())
            vec_attr_t = float((attr_vec_w1[t] ** 2).sum().item() + (attr_vec_b1[t] ** 2).sum().item() + (attr_vec_w2[t] ** 2).sum().item())
            vec_null_t = float((null_vec_w1[t] ** 2).sum().item() + (null_vec_b1[t] ** 2).sum().item() + (null_vec_w2[t] ** 2).sum().item())
            cross_t = float(2.0 * ((attr_vec_w1[t] * null_vec_w1[t]).sum().item() + (attr_vec_b1[t] * null_vec_b1[t]).sum().item() + (attr_vec_w2[t] * null_vec_w2[t]).sum().item()))

            rel_err_lin = abs((lin_attr_t + lin_null_t + res_energy_by_task[t] + db2_energy_by_task[t]) - tot_exp_energy_by_task[t]) / max(tot_exp_energy_by_task[t], 1e-12)
            rel_err_vec = abs((vec_attr_t + vec_null_t + cross_t + res_energy_by_task[t] + db2_energy_by_task[t]) - tot_exp_energy_by_task[t]) / max(tot_exp_energy_by_task[t], 1e-12)
            max_energy_identity_rel_err = max(max_energy_identity_rel_err, rel_err_lin, rel_err_vec)

            n_act_t = int(act_mask[t].sum().item())
            per_task_energy[TASKS_3[t]] = {
                "n_active_neurons": n_act_t,
                "n_inactive_neurons": int(L * N_HID - n_act_t),
                "n_active_params_W1_b1_W2": int(n_act_t * (768 + 1 + 768)),
                "n_unattributed_db2_params": int(L * 768),
                "total_expert_energy": tot_exp_energy_by_task[t],
                "active_energy": act_energy_by_task[t],
                "residual_energy": res_energy_by_task[t],
                "db2_energy": db2_energy_by_task[t],
                "linear_attributed_energy": lin_attr_t,
                "linear_null_energy": lin_null_t,
                "vector_attributed_energy": vec_attr_t,
                "vector_null_energy": vec_null_t,
                "vector_attr_null_cross": cross_t,
                "attributed_frac_of_active_linear": lin_attr_t / max(act_energy_by_task[t], 1e-12),
                "attributed_frac_of_total_linear": lin_attr_t / max(tot_exp_energy_by_task[t], 1e-12),
                "null_frac_of_active_linear": lin_null_t / max(act_energy_by_task[t], 1e-12),
                "residual_frac_of_total": res_energy_by_task[t] / max(tot_exp_energy_by_task[t], 1e-12),
                "db2_frac_of_total": db2_energy_by_task[t] / max(tot_exp_energy_by_task[t], 1e-12),
                "energy_identity_rel_err": max(rel_err_lin, rel_err_vec),
            }
            global_lin_attr += lin_attr_t
            global_lin_null += lin_null_t
            global_vec_attr += vec_attr_t
            global_vec_null += vec_null_t
            global_vec_cross += cross_t

        assert max_energy_identity_rel_err < 1e-5, f"{tag} energy accounting mismatch: {max_energy_identity_rel_err}"

        # Per-layer summary [L]
        per_layer_energy = []
        for l in range(L):
            e_tot_l = float((exp_dW1[:, l] ** 2).sum().item() + (exp_db1[:, l] ** 2).sum().item() + (exp_dW2[:, l] ** 2).sum().item() + (exp_db2[:, l] ** 2).sum().item())
            e_act_l = float(e_neu_tot[:, l].sum().item())
            e_attr_lin_l = float((sum_a[:, l] * e_neu_tot[:, l]).sum().item())
            e_null_lin_l = float((a_null[:, l] * e_neu_tot[:, l]).sum().item())
            e_res_l = float((res_dW1[:, l] ** 2).sum().item() + (res_db1[:, l] ** 2).sum().item() + (res_dW2[:, l] ** 2).sum().item())
            e_db2_l = float((exp_db2[:, l] ** 2).sum().item())
            per_layer_energy.append({
                "l": l,
                "layer": f"B{l+5}",
                "total_energy": e_tot_l,
                "active_energy": e_act_l,
                "linear_attributed_energy": e_attr_lin_l,
                "linear_null_energy": e_null_lin_l,
                "residual_energy": e_res_l,
                "db2_energy": e_db2_l,
                "attributed_frac_of_active_linear": e_attr_lin_l / max(e_act_l, 1e-12),
            })

        # 3. Complete per-(t, u) capability-region parameter-carrier ledger
        tu_entries: List[dict] = []
        for t in range(T):
            for u_pos, u_id in enumerate(act_u):
                au = a_hard[t, :, :, u_pos]  # [L, 3072]
                mask_gt0 = (au > 1e-6) & act_mask[t]
                n_gt0 = int(mask_gt0.sum().item())
                if n_gt0 == 0:
                    continue
                layers_present = [l for l in range(L) if bool(mask_gt0[l].any().item())]
                au_sq = au * au
                ew1 = float((au_sq * e_neu_w1[t]).sum().item())
                eb1 = float((au_sq * e_neu_b1[t]).sum().item())
                ew2 = float((au_sq * e_neu_w2[t]).sum().item())
                etot = ew1 + eb1 + ew2
                elin = float((au * e_neu_tot[t]).sum().item())
                tu_entries.append({
                    "t": int(t),
                    "task": TASKS_3[t],
                    "u": int(u_id),
                    "u_active_pos": int(u_pos),
                    "layers": layers_present,
                    "n_neurons_gt0": n_gt0,
                    "effective_neuron_mass": float(au[act_mask[t]].sum().item()),
                    "E_W1_vec": ew1,
                    "E_b1_vec": eb1,
                    "E_W2_vec": ew2,
                    "E_total_vec": etot,
                    "E_linear_mass": elin,
                    "frac_of_task_active_vec": etot / max(act_energy_by_task[t], 1e-12),
                    "frac_of_task_total_vec": etot / max(tot_exp_energy_by_task[t], 1e-12),
                    "frac_of_task_active_linear": elin / max(act_energy_by_task[t], 1e-12),
                })
        tu_entries.sort(key=lambda r: r["E_total_vec"], reverse=True)

        glob_tot = sum(tot_exp_energy_by_task)
        glob_act = sum(act_energy_by_task)
        glob_res = sum(res_energy_by_task)
        glob_db2 = sum(db2_energy_by_task)

        models_json[tag] = {
            "geometry": model["geometry"],
            "K_active": len(act_u),
            "active_region_ids": act_u,
            "conservation_checks": conservation_checks,
            "global_energy_accounting": {
                "total_expert_energy": glob_tot,
                "active_energy": glob_act,
                "residual_energy": glob_res,
                "db2_energy": glob_db2,
                "linear_attributed_energy": global_lin_attr,
                "linear_null_energy": global_lin_null,
                "vector_attributed_energy": global_vec_attr,
                "vector_null_energy": global_vec_null,
                "vector_attr_null_cross": global_vec_cross,
                "attributed_frac_of_active_linear": global_lin_attr / max(glob_act, 1e-12),
                "attributed_frac_of_total_linear": global_lin_attr / max(glob_tot, 1e-12),
                "null_frac_of_active_linear": global_lin_null / max(glob_act, 1e-12),
                "residual_frac_of_total": glob_res / max(glob_tot, 1e-12),
                "db2_frac_of_total": glob_db2 / max(glob_tot, 1e-12),
                "max_energy_identity_rel_err": max_energy_identity_rel_err,
            },
            "per_task_energy": per_task_energy,
            "per_layer_energy": per_layer_energy,
            "n_tu_nonzero": len(tu_entries),
            "tu_region_ledger": tu_entries,
        }

        pt_payload["models"][tag] = {
            "active_region_ids": act_u_t.cpu(),
            "a_hard_active_fp16": a_hard.to(torch.float16).cpu(),
            "a_null_fp16": a_null.to(torch.float16).cpu(),
        }

        print(
            f"[{tag}] K={len(act_u)} cons={cons_err_all:.2e} max_ta_diff={max(max_ta_w1_diff, max_ta_b1_diff, max_ta_w2_diff, max_ta_db2_diff):.2e} "
            f"| attr_act={global_lin_attr/glob_act*100:.2f}% null_act={global_lin_null/glob_act*100:.2f}% "
            f"res_tot={glob_res/glob_tot*100:.2f}% db2_tot={glob_db2/glob_tot*100:.2f}% (tu={len(tu_entries)}, {time.time()-tm:.1f}s)",
            flush=True,
        )
        del model, a_hard_full, a_hard, a_null
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)
    torch.save(pt_payload, args.out_pt)
    pt_md5 = _tensor_ledger_md5(args.out_pt)
    pt_bytes = int(os.path.getsize(args.out_pt))

    json_payload = {
        "alpha_star": alpha_star,
        "parameter_mapping_contract": parameter_mapping_contract,
        "tensor_ledger_file": {
            "remote_path": args.out_pt,
            "size_bytes": pt_bytes,
            "md5": pt_md5,
            "contents": "per-model a_hard_active_fp16 [3, 8, 3072, K_act], a_null_fp16 [3, 8, 3072], active_region_ids [K_act], shared act_mask [3, 8, 3072]",
        },
        "models": models_json,
        "elapsed_sec": time.time() - t0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(json_payload, f, indent=2)
    print(f"SAVED PARAM LEDGER -> {args.out_json} & {args.out_pt} (md5={pt_md5}, {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
