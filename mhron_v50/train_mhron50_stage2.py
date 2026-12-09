import argparse
import json
import math
import os
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from capability_ledger import CapabilityLedger
from causal_audit import (
    compute_cross_transfer_matrix,
    periodic_structural_ops,
    run_trajectory_causal_audit,
)
from diag_oracle_and_read import load_phase0_bundle, project_chunked
from hyperbolic_router import GlobalHyperbolicRouter, ParitySeparatedEncoder
from mhron40_data import TASKS_3, disable_tf32, load_val_datasets
from rw_crosscoder import MultiComponentRWCrosscoder, TARGET_BLOCKS, zero_dormant_and_sync


def load_full_expert_deltas(bundle: dict, device: torch.device, phase0_dir: str = "/root/autodl-tmp/mhron_v40/phase0"):
    exp_dW1, exp_db1, exp_dW2, exp_db2 = [], [], [], []
    for task in TASKS_3:
        d = torch.load(os.path.join(phase0_dir, "experts", f"{task}_mlp_b5_b12.pt"), map_location=device, weights_only=False)["deltas"]
        exp_dW1.append(d["dW1"].float().to(device))
        exp_db1.append(d["db1"].float().to(device))
        exp_dW2.append(d["dW2"].float().to(device))
        exp_db2.append(d["db2"].float().to(device))
    c = bundle["cache"]
    return {
        "exp_dW1": torch.stack(exp_dW1),
        "exp_db1": torch.stack(exp_db1),
        "exp_dW2": torch.stack(exp_dW2),
        "exp_db2": torch.stack(exp_db2),
        "res_dW1": c["res_dW1"].float().to(device),
        "res_db1": c["res_db1"].float().to(device),
        "res_dW2": c["res_dW2"].float().to(device),
    }


@torch.no_grad()
def build_heldout_trajectory_probe(wrapper, val_preprocess, device: torch.device, n_per_task: int = 10) -> torch.Tensor:
    """Build fixed 30-image held-out validation probe at B4 output [197, 30, 768] for trajectory causal audit."""
    val_ds = load_val_datasets(val_preprocess, TASKS_3, batch_size=32, num_workers=2)
    imgs_list: List[torch.Tensor] = []
    for task in TASKS_3:
        ds = val_ds[task].test_dataset
        step_k = max(1, len(ds) // n_per_task)
        picked = []
        for i in range(0, len(ds), step_k):
            item = ds[i]
            img = item[0] if isinstance(item, (tuple, list)) else item["images"]
            picked.append(img)
            if len(picked) >= n_per_task:
                break
        imgs_list.append(torch.stack(picked, dim=0).to(device))
    imgs_all = torch.cat(imgs_list, dim=0)
    return wrapper.extract_b4(imgs_all, use_bf16=True).float()


def evaluate_heldout_g1_to_g5(
    args,
    bundle: dict,
    deltas: dict,
    enc: ParitySeparatedEncoder,
    router: GlobalHyperbolicRouter,
    cc: MultiComponentRWCrosscoder,
    causal_state: dict,
    hb4_probe: torch.Tensor,
    tok_idx_mid: torch.Tensor,
    soft_hard_l1: float,
) -> Tuple[dict, dict, CapabilityLedger]:
    device = bundle["A_fp"].device
    T, L = len(TASKS_3), len(TARGET_BLOCKS)
    H0_mid, H0_last = bundle["H0_mid"], bundle["H0_last"]
    W1_0, b1_0, w0_eff, dw_eff = bundle["W1_0"], bundle["b1_0"], bundle["w0_eff"], bundle["dw_eff"]
    act_dW1, act_db1, gelu_fns = bundle["act_dW1"], bundle["act_db1"], bundle["gelu_fns"]
    act_mask, eta_flat = bundle["act_mask"], bundle["eta_flat"]

    train_dom = bundle["train_idx_by_dom"]
    val_idx = bundle["val_all_idx"]
    tr_cal_idx = torch.cat([td[:128] for td in train_dom])
    cal_dom_cnts = [int((bundle["cache"]["dom_sh"][tr_cal_idx] == t).sum().item()) for t in range(T)]
    assert cal_dom_cnts == [128, 128, 128], f"Unbalanced calibration split: {cal_dom_cnts}"
    h_tr_cal = [H0_mid[l][tr_cal_idx].float().to(device) for l in range(L - 1)] + [H0_last[tr_cal_idx].float().to(device)]
    h_val = [H0_mid[l][val_idx].float().to(device) for l in range(L - 1)] + [H0_last[val_idx].float().to(device)]

    # Fair unified evaluation routing across ALL geometries (hard Entmax-1.5; random_partition returns exact fixed partition)
    eval_route_mode = "hard"
    use_sp = not bool(getattr(args, "no_sparsity", False))
    with torch.no_grad():
        z_ev, p_ev, hs_ev = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
        as_ev = router.route(z_ev, hs_ev, act_mask, mode=eval_route_mode, unconstrained_global=False)
        C_ev, E_ev = cc.aggregate_layer_C(z_ev, p_ev, eta_flat, as_ev["a_reg"], as_ev["u_centers"], router, use_ckpt=False)

        cc.calibrate_fixed_thresholds(
            h_tr_cal, C_ev, router.active_region_mask,
            k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp,
        )

        # G0.10 Batch-independent eval verification on h_val[0]
        x0 = h_val[0][:1]
        b_a = torch.cat([x0, h_val[0][1:8]], dim=0)
        b_b = torch.cat([x0, h_val[0][8:15] * 2.5], dim=0)
        fa = cc.encode_layer_f(0, b_a, C_ev[:, 0], router.active_region_mask, k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp, eval_mode=True)
        fb = cc.encode_layer_f(0, b_b, C_ev[:, 0], router.active_region_mask, k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp, eval_mode=True)
        g010_diff = float((fa["f_sp"][0] - fb["f_sp"][0]).abs().max().item())

        # G1: Held-out FVU (separately for B5..B11 and B12, plus per-task and per-layer L0)
        per_l_fvu, per_l_l0 = [], []
        ms_mid, vs_mid, ms_b12, vs_b12 = 0.0, 0.0, 0.0, 0.0
        t_ms_mid = [0.0] * T
        t_vs_mid = [0.0] * T
        t_ms_b12 = [0.0] * T
        t_vs_b12 = [0.0] * T
        eloc_mid_list, eloc_b12_list = [], []

        for l in range(L):
            hl = h_val[l]
            out_f = cc.encode_layer_f(
                l, hl, C_ev[:, l], router.active_region_mask,
                k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp, eval_mode=True,
            )
            pred = cc.forward_layer_pred(l, out_f["f_sp"], C_ev[:, l], router.active_region_mask, out_f["D_eff_act"])
            a0 = gelu_fns[l](F.linear(hl, W1_0[l], b1_0[l]))
            ml, vl = 0.0, 0.0
            for t in range(T):
                at = gelu_fns[l](F.linear(hl, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                tgt = (at - a0) @ w0_eff[l] + at @ dw_eff[t, l]
                mt = float(((pred[t] - tgt) ** 2).sum().item())
                vt = float((tgt ** 2).sum().item())
                ml += mt; vl += vt
                if l < 7:
                    t_ms_mid[t] += mt; t_vs_mid[t] += vt
                else:
                    t_ms_b12[t] += mt; t_vs_b12[t] += vt
            per_l_fvu.append(round(ml / max(vl, 1e-12), 4))
            per_l_l0.append(round(float(out_f["l0_mean"].item()), 1))
            if l < 7:
                ms_mid += ml; vs_mid += vl
            else:
                ms_b12 += ml; vs_b12 += vl

            s0, s1 = l * 3072, (l + 1) * 3072
            eloc_l = float(cc.compute_local_loss_gram(
                l, hl, out_f["f_sp"], out_f["D_eff_act"], z_ev[:, s0:s1], p_ev[:, s0:s1],
                eta_flat[:, s0:s1], act_mask[:, s0:s1], as_ev["a_hard_reg"][:, s0:s1],
                as_ev["scores_u"][:, s0:s1], as_ev["u_centers"], router, W1_0[l], b1_0[l],
                act_dW1[:, l], act_db1[:, l], w0_eff[l], dw_eff[:, l], gelu_fns[l],
                n_samp_per_task=16, k_cand=8, mode=eval_route_mode, unconstrained_global=False,
            ).item())
            if l < 7:
                eloc_mid_list.append(eloc_l)
            else:
                eloc_b12_list.append(eloc_l)

        a_null_mean = float(as_ev["a_hard_null"][act_mask].mean().item())
        eta_a = eta_flat[act_mask]
        null_a = as_ev["a_hard_null"][act_mask]
        eta2_a = eta_a * eta_a
        a_null_rms_frac = float((null_a * eta_a).sum().item() / eta_a.sum().clamp_min(1e-12).item())
        a_null_true_efrac = float((null_a * eta2_a).sum().item() / eta2_a.sum().clamp_min(1e-12).item())
        K_act = int(router.active_region_mask.sum().item())
        M_act = int(cc.comp_mask.sum().item())

        g1 = {
            "fvu_b5_b11": ms_mid / max(vs_mid, 1e-12),
            "fvu_b12": ms_b12 / max(vs_b12, 1e-12),
            "fvu_all_b5_b12": (ms_mid + ms_b12) / max(vs_mid + vs_b12, 1e-12),
            "per_layer_fvu": per_l_fvu,
            "per_task_fvu_b5_b11": {TASKS_3[t]: round(t_ms_mid[t] / max(t_vs_mid[t], 1e-12), 4) for t in range(T)},
            "per_task_fvu_b12": {TASKS_3[t]: round(t_ms_b12[t] / max(t_vs_b12[t], 1e-12), 4) for t in range(T)},
            "per_layer_l0": per_l_l0,
            "mean_l0": sum(per_l_l0) / float(L),
            "e_local_val_b5_b11": sum(eloc_mid_list) / max(1, len(eloc_mid_list)),
            "e_local_val_b12": eloc_b12_list[0] if eloc_b12_list else 0.0,
            "a_null_mean": a_null_mean,
            "a_null_energy_frac": a_null_true_efrac,
            "a_null_true_energy_frac": a_null_true_efrac,
            "a_null_rms_frac": a_null_rms_frac,
            "soft_hard_l1": soft_hard_l1,
            "K_act": K_act,
            "M_act": M_act,
        }

        # G2: True Cross-Layer (LOLO & Pairwise) + True Cross-Task Transfer + Sharing + Physical Index Jaccard
        tr_res = compute_cross_transfer_matrix(
            cc, router, h_tr_cal, h_val, C_ev, E_ev, W1_0, b1_0, act_dW1, act_db1, w0_eff, dw_eff, gelu_fns,
            k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp,
        )
        act_ids = torch.where(router.active_region_mask)[0].tolist()
        e_tu = E_ev.sum(dim=1)  # [T, K_max]
        c_tu = C_ev.norm(dim=-1).sum(dim=1)  # [T, K_max]
        n_3_3 = 0
        pair_2_3 = {"DTD+Cars": 0, "DTD+MNIST": 0, "Cars+MNIST": 0}
        task_1_3 = {t: 0 for t in TASKS_3}
        jaccards = []
        for u in act_ids:
            et = e_tu[:, u]
            tot = float(et.sum().item())
            if tot <= 1e-7:
                continue
            active_ts = [t for t in range(T) if float(et[t].item()) > 0.10 * tot]
            if len(active_ts) == 3:
                n_3_3 += 1
            elif len(active_ts) == 2:
                key = f"{TASKS_3[active_ts[0]]}+{TASKS_3[active_ts[1]]}"
                pair_2_3[key] = pair_2_3.get(key, 0) + 1
            elif len(active_ts) == 1:
                task_1_3[TASKS_3[active_ts[0]]] += 1

            if len(active_ts) >= 2:
                # Physical neuron index Jaccard inside region u across active task pairs
                a_t = (as_ev["a_hard_reg"][:, :, u] > 1e-5)
                for ii in range(len(active_ts)):
                    for jj in range(ii + 1, len(active_ts)):
                        m1 = a_t[active_ts[ii]]
                        m2 = a_t[active_ts[jj]]
                        uni = float((m1 | m2).sum().item())
                        if uni > 0:
                            jaccards.append(float((m1 & m2).sum().item()) / uni)

        # Polarity cancellation ratio (explicitly labeled as polarity state, NOT T2 conflict!)
        e_phys_norm = float(torch.sqrt(E_ev.clamp_min(0.0)).sum().item())
        c_signed_norm = float(C_ev.norm(dim=-1).sum().item())
        g2 = dict(tr_res)
        g2.update({
            "n_shared_3_of_3": n_3_3,
            "n_shared_2_of_3": pair_2_3,
            "n_task_specific_1_of_3": task_1_3,
            "mean_shared_phys_jaccard": (sum(jaccards) / len(jaccards)) if jaccards else 0.0,
            "signed_to_phys_norm_ratio_polarity_state_only": c_signed_norm / max(e_phys_norm, 1e-8),
        })

        # G3: Context-Aware Live Native RW Trajectory Causal Audit
        audit = run_trajectory_causal_audit(
            bundle["wrapper"], router, cc, C_ev, E_ev, hb4_probe,
            deltas["exp_dW1"], deltas["exp_db1"], deltas["exp_dW2"], deltas["exp_db2"],
            tok_idx_mid, k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp,
        )
        e_by_lu = E_ev.sum(dim=0)  # [8, K_max]
        n_deep_roots = 0
        for u in audit["root_regions"].tolist():
            col = e_by_lu[:, u]
            nz = torch.where(col > max(0.15 * float(col.max().item()), 1e-7))[0]
            if nz.numel() > 0 and int(nz[0].item()) >= 3:  # B8 or deeper
                n_deep_roots += 1
        j_l2 = [r["J"] for r in audit["edge_records"]]
        d_l2 = [r["D"] for r in audit["edge_records"]]
        g3 = {
            "n_l1": audit["n_l1"],
            "n_l2": audit["n_l2"],
            "n_l3": audit["n_l3"],
            "n_l4_roots": audit["n_l4_roots"],
            "n_deep_roots_ge_b8": n_deep_roots,
            "n_pos_sig_contexts": audit["n_pos_sig_contexts"],
            "n_neg_sig_contexts": audit["n_neg_sig_contexts"],
            "n_sign_contradictions": audit["n_sign_contradictions"],
            "mean_edge_J": (sum(j_l2) / len(j_l2)) if j_l2 else 0.0,
            "mean_edge_D": (sum(d_l2) / len(d_l2)) if d_l2 else 0.0,
            "n_edge_records": len(audit["edge_records"]),
        }

        # G4: Exact No-Tanh Ball-in-Cone + Tangent Perturbation + Coordinate-Shuffle Control
        if args.geometry not in ("none", "random_partition") and audit["u_l2"].numel() > 0:
            cone_ev = router.ball_in_cone_exact(
                audit["u_l2"], audit["v_l2"], as_ev["u_centers"], as_ev["rho_u"], for_train=False
            )
            g4_cone = {
                "n_edges": int(audit["u_l2"].numel()),
                "n_infeasible": int(cone_ev["n_infeasible"].item()),
                "n_angle_viol": int(cone_ev["n_angle_viol"].item()),
                "viol_rate": float(cone_ev["viol_rate"].item()),
                "max_margin_viol": float(cone_ev["max_margin_viol"].item()),
            }
        else:
            g4_cone = {"n_edges": int(audit["u_l2"].numel()), "n_infeasible": 0, "n_angle_viol": 0, "viol_rate": 0.0, "max_margin_viol": 0.0}

        # Coordinate-shuffle control: randomly permute z_ev across active neurons & recompute B5..B11 FVU
        perm = torch.randperm(z_ev.shape[1], device=device)
        z_shuf = z_ev[:, perm]
        as_shuf = router.route(z_shuf, hs_ev[:, perm], act_mask, mode=eval_route_mode, unconstrained_global=False)
        C_shuf, _ = cc.aggregate_layer_C(z_shuf, p_ev, eta_flat, as_shuf["a_reg"], as_shuf["u_centers"], router, use_ckpt=False)
        ms_sh, vs_sh = 0.0, 0.0
        for l in range(7):
            hl = h_val[l]
            of_s = cc.encode_layer_f(l, hl, C_shuf[:, l], router.active_region_mask, k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp, eval_mode=True)
            pr_s = cc.forward_layer_pred(l, of_s["f_sp"], C_shuf[:, l], router.active_region_mask, of_s["D_eff_act"])
            a0 = gelu_fns[l](F.linear(hl, W1_0[l], b1_0[l]))
            for t in range(T):
                at = gelu_fns[l](F.linear(hl, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                tgt = (at - a0) @ w0_eff[l] + at @ dw_eff[t, l]
                ms_sh += float(((pr_s[t] - tgt) ** 2).sum().item())
                vs_sh += float((tgt ** 2).sum().item())
        fvu_shuf = ms_sh / max(vs_sh, 1e-12)

        # Tangent coordinate perturbation probe on held-out B8 (l=3)
        pert_shifts = {}
        if args.geometry not in ("none", "random_partition"):
            hl_b8 = h_val[3]
            of_b8 = cc.encode_layer_f(3, hl_b8, C_ev[:, 3], router.active_region_mask, k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp, eval_mode=True)
            pred_b8 = cc.forward_layer_pred(3, of_b8["f_sp"], C_ev[:, 3], router.active_region_mask, of_b8["D_eff_act"])
            denom_b8 = pred_b8.norm().clamp_min(1e-8)
            z_tan = router.log_o(z_ev)
            noise_dir = torch.randn_like(z_tan)
            noise_dir = noise_dir / noise_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            for eps_p in (0.05, 0.10, 0.25):
                z_p = router.exp_o(z_tan + eps_p * noise_dir)
                as_p = router.route(z_p, hs_ev, act_mask, mode=eval_route_mode, unconstrained_global=False)
                C_p, _ = cc.aggregate_layer_C(z_p, p_ev, eta_flat, as_p["a_reg"], as_p["u_centers"], router, use_ckpt=False)
                of_p = cc.encode_layer_f(3, hl_b8, C_p[:, 3], router.active_region_mask, k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp, eval_mode=True)
                pr_p = cc.forward_layer_pred(3, of_p["f_sp"], C_p[:, 3], router.active_region_mask, of_p["D_eff_act"])
                pert_shifts[str(eps_p)] = float(((pr_p - pred_b8).norm() / denom_b8).item())

        g4 = {
            "ball_in_cone_exact": g4_cone,
            "fvu_b5_b11_shuffled_z": fvu_shuf,
            "shuffle_degradation_pp": (fvu_shuf - g1["fvu_b5_b11"]) * 100.0,
            "tangent_perturb_rel_shift_b8": pert_shifts,
        }

        # G5 (Algebraic partition conservation invariant ONLY — does NOT prove capability discovery) + Stage-3 Null Policy Audit
        ledger = CapabilityLedger(
            as_ev["u_centers"], as_ev["rho_u"], router.active_region_mask, cc.q_active,
            z_ev, p_ev, as_ev["a_hard_reg"], as_ev["a_hard_null"], eta_flat, act_mask,
            deltas["exp_dW1"], deltas["exp_db1"], deltas["exp_dW2"], deltas["exp_db2"],
            deltas["res_dW1"], deltas["res_db1"], deltas["res_dW2"],
        )
        g5 = ledger.verify_g5_writeback(tol=1e-6)
        g5["note"] = "Algebraic partition conservation invariant ONLY; does NOT prove capability discovery or cross-task sharing."
        null_audit = ledger.audit_null_policies(
            h_val, W1_0, b1_0, w0_eff, gelu_fns, ls2=bundle.get("ls2"),
        )

    report = {
        "tag": args.tag,
        "geometry": args.geometry,
        "read_mode": args.read_mode,
        "write_mode": args.write_mode,
        "steps": args.steps,
        "k_frac": args.k_frac,
        "tau": args.tau,
        "calibration_domain_counts": cal_dom_cnts,
        "G0_10_batch_indep_diff": g010_diff,
        "G1": g1,
        "G2": g2,
        "G3": g3,
        "G4": g4,
        "G5_partition_conservation_invariant": g5,
        "G5": g5,
        "stage3_null_policy_audit": null_audit,
    }
    plot_data = {
        "u_centers": as_ev["u_centers"].detach().cpu(),
        "rho_u": as_ev["rho_u"].detach().cpu(),
        "active_region_mask": router.active_region_mask.detach().cpu(),
        "q_active": cc.q_active.detach().cpu(),
        "C": C_ev.detach().cpu(),
        "E_phys": E_ev.detach().cpu(),
        "u_l2": audit["u_l2"].detach().cpu(),
        "v_l2": audit["v_l2"].detach().cpu(),
        "u_l3": audit["u_l3"].detach().cpu(),
        "v_l3": audit["v_l3"].detach().cpu(),
        "root_regions": audit["root_regions"].detach().cpu(),
    }
    return report, plot_data, ledger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", type=str, required=True, choices=["lorentz", "euclidean", "none", "random_partition"])
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--read_mode", type=str, default="C_inv_ln2_ortho")
    parser.add_argument("--write_mode", type=str, default="ortho")
    parser.add_argument("--K_max", type=int, default=128)
    parser.add_argument("--K_init", type=int, default=32)
    parser.add_argument("--q_max", type=int, default=32)
    parser.add_argument("--q_init", type=int, default=16)
    parser.add_argument("--k_frac", type=float, default=0.20)
    parser.add_argument("--k_max_cap", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.08)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--warm_steps", type=int, default=150)
    parser.add_argument("--struct_every", type=int, default=300)
    parser.add_argument("--bs_train", type=int, default=24)
    parser.add_argument("--lambda_local", type=float, default=0.25)
    parser.add_argument("--alpha_layer", type=float, default=1.0)
    parser.add_argument("--lambda_sparse", type=float, default=1e-4)
    parser.add_argument("--lambda_hier", type=float, default=0.05)
    parser.add_argument("--free_geometry", action="store_true")
    parser.add_argument("--no_sparsity", action="store_true")
    parser.add_argument("--n_samp_local", type=int, default=16)
    parser.add_argument("--rho_max", type=float, default=1.10)
    parser.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v50/results")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    use_sp = not bool(args.no_sparsity)

    if args.smoke:
        args.steps = 60
        args.warm_steps = 20
        args.struct_every = 30

    torch.manual_seed(42)
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = "smoke_" if args.smoke else ""

    print(f"=== MHRON 5.0 Stage 2 [{args.tag}] geometry={args.geometry} read={args.read_mode} write={args.write_mode} steps={args.steps} ===", flush=True)
    bundle = load_phase0_bundle(device=device)
    deltas = load_full_expert_deltas(bundle, device=device)
    hb4_probe = build_heldout_trajectory_probe(bundle["wrapper"], bundle["val_preprocess"], device=device, n_per_task=10)
    tok_idx_mid = torch.linspace(0, 196, 16, device=device).long()

    T, L = len(TASKS_3), len(TARGET_BLOCKS)
    enc = ParitySeparatedEncoder(
        dim_A=128, dim_B=6144, dim_B_comp=256, pol_dim=args.q_max, geom_dim=16, geometry=args.geometry,
        free_geometry=args.free_geometry,
    ).to(device)
    router = GlobalHyperbolicRouter(
        K_max=args.K_max, K_init=args.K_init, geom_dim=16, geometry=args.geometry, tau=args.tau,
        rho_max=args.rho_max, freeze_rho=True, free_geometry=args.free_geometry,
    ).to(device)
    cc = MultiComponentRWCrosscoder(
        num_tasks=T, num_layers=L, K_max=args.K_max, K_init=args.K_init, q_max=args.q_max, q_init=args.q_init,
        geom_dim=16, pol_dim=args.q_max, geometry=args.geometry, read_mode=args.read_mode, write_mode=args.write_mode,
        ln2_weight=bundle["ln2_w"], ln2_bias=bundle["ln2_b"],
    ).to(device)

    with torch.no_grad():
        z0, _, _ = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
        if args.geometry == "random_partition":
            router.init_random_partition(bundle["act_mask"], target_null_frac=0.05, seed=42)
            print(f"  Random partition initialized: K_init={args.K_init}, q_init={args.q_init}, null_frac=0.05", flush=True)
        elif args.geometry != "none":
            rho0 = router.init_centers_global(z0, bundle["act_mask"], bundle["eta_flat"])
            print(f"  Global init rho_eff={rho0:.4f}, K_init={args.K_init}, q_init={args.q_init}", flush=True)

    enc_params = (
        list(enc.parameters())
        + ([cc.S_read] if cc.S_read is not None else [])
        + ([cc.S_write] if cc.S_write is not None else [])
    )
    base_params = [cc.E_raw, cc.D_raw]
    mod_params = (
        [router.u_dir_raw, router.u_rad_raw, router.raw_rho, cc.b_raw, cc.M0, cc.W_g]
        + (list(router.nogeom_head.parameters()) if router.nogeom_head is not None else [])
    )
    all_opt_params = enc_params + base_params + mod_params
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": 1e-3, "weight_decay": 1e-4},
        {"params": base_params, "lr": 2e-3, "weight_decay": 0.0},
        {"params": mod_params, "lr": 5e-3, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)

    train_dom = bundle["train_idx_by_dom"]
    val_idx = bundle["val_all_idx"]
    tr_cal_idx = torch.cat([td[:128] for td in train_dom])
    cal_dom_cnts = [int((bundle["cache"]["dom_sh"][tr_cal_idx] == t).sum().item()) for t in range(T)]
    assert cal_dom_cnts == [128, 128, 128], f"Unbalanced calibration split: {cal_dom_cnts}"
    H0_mid, H0_last = bundle["H0_mid"], bundle["H0_last"]
    h_tr_cal = [H0_mid[l][tr_cal_idx].float().to(device) for l in range(L - 1)] + [H0_last[tr_cal_idx].float().to(device)]
    h_val = [H0_mid[l][val_idx].float().to(device) for l in range(L - 1)] + [H0_last[val_idx].float().to(device)]

    W1_0, b1_0, w0_eff, dw_eff = bundle["W1_0"], bundle["b1_0"], bundle["w0_eff"], bundle["dw_eff"]
    act_dW1, act_db1, gelu_fns = bundle["act_dW1"], bundle["act_db1"], bundle["gelu_fns"]
    act_mask, eta_flat = bundle["act_mask"], bundle["eta_flat"]

    causal_state = {"u_l2": torch.empty(0, dtype=torch.long, device=device), "v_l2": torch.empty(0, dtype=torch.long, device=device)}
    n_per_d = max(1, args.bs_train // T)
    t0 = time.time()
    soft_hard_l1 = 0.0
    traj_log: List[dict] = []

    def _pnorm(plist):
        sq = sum(float((p * p).sum().item()) for p in plist if p.requires_grad)
        return math.sqrt(max(sq, 1e-18))

    def _gnorm(plist):
        sq = sum(float((p.grad * p.grad).sum().item()) for p in plist if p.grad is not None)
        return math.sqrt(max(sq, 0.0))

    enc_geom_ps = list(enc.parameters())
    center_ps = [router.u_dir_raw, router.u_rad_raw, router.raw_rho] + (list(router.nogeom_head.parameters()) if router.nogeom_head is not None else [])
    base_cc_ps = [cc.E_raw, cc.D_raw, cc.b_raw, cc.M0, cc.W_g]

    for step in range(args.steps):
        opt.zero_grad()
        if args.geometry == "random_partition":
            mode_now = "hard"
        else:
            mode_now = "soft" if step < args.warm_steps else "ste"

        sh_idx = torch.cat([td[torch.randint(0, int(td.numel()), (n_per_d,))] for td in train_dom])
        h_b = [H0_mid[l][sh_idx].float().to(device) for l in range(L - 1)] + [H0_last[sh_idx].float().to(device)]

        z_pts, p_pts, h_sym = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
        assign = router.route(z_pts, h_sym, act_mask, mode=mode_now, unconstrained_global=False)
        C, E_phys = cc.aggregate_layer_C(z_pts, p_pts, eta_flat, assign["a_reg"], assign["u_centers"], router)

        l_layer = z_pts.sum() * 0.0
        l_local = z_pts.sum() * 0.0
        l_sparse = z_pts.sum() * 0.0
        l0_sum = 0.0

        for l in range(L):
            hl = h_b[l]
            out_f = cc.encode_layer_f(
                l, hl, C[:, l], router.active_region_mask,
                k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp, eval_mode=False,
            )
            pred_l = cc.forward_layer_pred(l, out_f["f_sp"], C[:, l], router.active_region_mask, out_f["D_eff_act"])
            l0_sum += float(out_f["l0_mean"].item())
            l_sparse = l_sparse + out_f["s_agg"].mean() / float(L)

            with torch.no_grad():
                a0 = gelu_fns[l](F.linear(hl, W1_0[l], b1_0[l]))
                tgts = []
                for t in range(T):
                    at = gelu_fns[l](F.linear(hl, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                    tgts.append((at - a0) @ w0_eff[l] + at @ dw_eff[t, l])
                tgt_l = torch.stack(tgts, dim=0)

            for t in range(T):
                ve = (tgt_l[t] ** 2).mean().clamp_min(1e-5)
                l_layer = l_layer + F.mse_loss(pred_l[t], tgt_l[t]) / (ve * float(T * L))

            s0, s1 = l * 3072, (l + 1) * 3072
            ll = cc.compute_local_loss_gram(
                l, hl, out_f["f_sp"], out_f["D_eff_act"], z_pts[:, s0:s1], p_pts[:, s0:s1],
                eta_flat[:, s0:s1], act_mask[:, s0:s1], assign["a_hard_reg"][:, s0:s1],
                assign["scores_u"][:, s0:s1], assign["u_centers"], router, W1_0[l], b1_0[l],
                act_dW1[:, l], act_db1[:, l], w0_eff[l], dw_eff[:, l], gelu_fns[l],
                n_samp_per_task=args.n_samp_local, k_cand=8, mode=mode_now, unconstrained_global=False,
            )
            l_local = l_local + ll / float(L)

        # Hierarchy loss ONLY on causal-verified L2 edges (zero on L3/L4 or non-geometric baselines)
        if args.geometry not in ("none", "random_partition") and causal_state["u_l2"].numel() > 0:
            cone_res = router.ball_in_cone_exact(
                causal_state["u_l2"], causal_state["v_l2"],
                assign["u_centers"], assign["rho_u"], delta=0.05, for_train=True,
            )
            l_hier = cone_res["loss"]
        else:
            l_hier = z_pts.sum() * 0.0

        loss = (
            args.lambda_local * l_local
            + args.alpha_layer * l_layer
            + args.lambda_sparse * l_sparse
            + args.lambda_hier * l_hier
        )
        loss.backward()
        gn_enc_geom = _gnorm(enc_geom_ps)
        gn_centers = _gnorm(center_ps)
        gn_bases = _gnorm(base_cc_ps)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_opt_params, 5.0).item())
        with torch.no_grad():
            enc_before = [p.detach().clone() for p in enc_geom_ps]
            base_before = [p.detach().clone() for p in base_cc_ps]
        opt.step()
        sched.step()
        zero_dormant_and_sync(router, cc, opt)

        if (step + 1) % 50 == 0 or step == args.steps - 1:
            with torch.no_grad():
                soft_hard_l1 = float((assign["a_hard_reg"][act_mask] - assign["a_soft_reg"][act_mask]).abs().sum(dim=-1).mean().item())
                a_null_m = float(assign["a_hard_null"][act_mask].mean().item())
                upd_geom = math.sqrt(sum(float(((p - b) ** 2).sum().item()) for p, b in zip(enc_geom_ps, enc_before))) / max(_pnorm(enc_geom_ps), 1e-8)
                upd_bases = math.sqrt(sum(float(((p - b) ** 2).sum().item()) for p, b in zip(base_cc_ps, base_before))) / max(_pnorm(base_cc_ps), 1e-8)
                M_act_now = int(cc.comp_mask.sum().item())
                if M_act_now == 0:
                    k_bud_now = 0
                elif not use_sp:
                    k_bud_now = M_act_now
                else:
                    k_bud_now = min(args.k_max_cap, max(1, int(round(args.k_frac * M_act_now))))
            rec_st = {
                "step": step + 1, "mode": mode_now,
                "L_loc": float(l_local.item()), "L_lay": float(l_layer.item()), "L_hier": float(l_hier.item()),
                "L0": l0_sum / L, "k_budget": k_bud_now, "K": int(router.active_region_mask.sum()), "M": M_act_now,
                "null": a_null_m, "shL1": soft_hard_l1,
                "gn_enc": gn_enc_geom, "gn_cent": gn_centers, "gn_base": gn_bases,
                "upd_geom": upd_geom, "upd_base": upd_bases,
            }
            traj_log.append(rec_st)
            print(
                f"  [{args.tag}] step {step+1:4d}/{args.steps} ({mode_now}) | "
                f"L_loc={rec_st['L_loc']:.4f} L_lay={rec_st['L_lay']:.4f} L_hier={rec_st['L_hier']:.4f} | "
                f"L0={rec_st['L0']:5.1f}/{k_bud_now} K={rec_st['K']} M={M_act_now} null={a_null_m:.3f} shL1={soft_hard_l1:.3f} | "
                f"gn(e={gn_enc_geom:.2e},c={gn_centers:.2e},b={gn_bases:.2f}) upd(g={upd_geom:.1e},b={upd_bases:.1e}) | {time.time()-t0:.1f}s",
                flush=True,
            )

        if args.struct_every > 0 and (step + 1) % args.struct_every == 0 and (step + 1) < args.steps:
            with torch.no_grad():
                z_s, p_s, hs_s = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
                st_res = periodic_structural_ops(
                    router, cc, opt, causal_state, h_tr_cal, h_val,
                    z_s, p_s, hs_s, act_mask, eta_flat,
                    W1_0, b1_0, act_dW1, act_db1, w0_eff, dw_eff, gelu_fns,
                    k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp,
                )
                as_s = router.route(z_s, hs_s, act_mask, mode="hard", unconstrained_global=False)
                C_s, E_s = cc.aggregate_layer_C(z_s, p_s, eta_flat, as_s["a_reg"], as_s["u_centers"], router, use_ckpt=False)
                cc.calibrate_fixed_thresholds(
                    h_tr_cal, C_s, router.active_region_mask, k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp,
                )
                aud = run_trajectory_causal_audit(
                    bundle["wrapper"], router, cc, C_s, E_s, hb4_probe,
                    deltas["exp_dW1"], deltas["exp_db1"], deltas["exp_dW2"], deltas["exp_db2"],
                    tok_idx_mid, k_frac=args.k_frac, k_max_cap=args.k_max_cap, use_sparsity=use_sp,
                )
                causal_state["u_l2"] = aud["u_l2"]
                causal_state["v_l2"] = aud["v_l2"]
                print(
                    f"  [STRUCT@{step+1}] J:{st_res['J_before']:.4f}->{st_res['J_after']:.4f} "
                    f"FVU:{st_res['fvu_before']:.4f}->{st_res['fvu_after']:.4f} ops={st_res['ops']} | "
                    f"Causal: L1={aud['n_l1']} L2={aud['n_l2']} L3={aud['n_l3']} L4={aud['n_l4_roots']} "
                    f"(ctx+={aud['n_pos_sig_contexts']},ctx-={aud['n_neg_sig_contexts']},contra={aud['n_sign_contradictions']})",
                    flush=True,
                )

    report, plot_data, ledger = evaluate_heldout_g1_to_g5(
        args, bundle, deltas, enc, router, cc, causal_state, hb4_probe, tok_idx_mid, soft_hard_l1
    )
    report["training_trajectory"] = traj_log
    rep_path = os.path.join(args.out_dir, f"{prefix}{args.tag}_report.json")
    plt_path = os.path.join(args.out_dir, f"{prefix}{args.tag}_plot_data.pt")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    torch.save(plot_data, plt_path)
    if not args.smoke:
        led_path = os.path.join(args.out_dir, f"{prefix}{args.tag}_ledger.pt")
        ckpt_path = os.path.join(args.out_dir, f"{prefix}{args.tag}_checkpoint.pt")
        torch.save(ledger.state_dict(), led_path)
        torch.save({
            "enc_state_dict": enc.state_dict(),
            "router_state_dict": router.state_dict(),
            "crosscoder_state_dict": cc.state_dict(),
            "causal_state": {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in causal_state.items()},
            "args": vars(args),
        }, ckpt_path)

    print(
        f"=== DONE [{args.tag}] | B5-11={report['G1']['fvu_b5_b11']:.4f} B12={report['G1']['fvu_b12']:.4f} "
        f"| trans={report['G2']['mean_fvu_b5_b11_shared']:.4f}(rand={report['G2']['mean_fvu_b5_b11_random']:.4f}) "
        f"| L1={report['G3']['n_l1']} L2={report['G3']['n_l2']} L3={report['G3']['n_l3']} L4={report['G3']['n_l4_roots']} "
        f"| G5={report['G5']['pass']} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
