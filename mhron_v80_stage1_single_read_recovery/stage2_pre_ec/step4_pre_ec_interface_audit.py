"""MHRON V8.2 Pre-EC Step 4:
Complete Empirical Audit of Stage III Pre-EC Capability Interface (NO Multi-Generation EC Loop, ZERO test_dataset loads):
  A) Data-calibrated per-block Native Compiler error baselines & 8-block single-expert verification
  B) Three-Criterion Valid Region R_i characterization (72 stratified capabilities x 8 MC samples x 2 geometries):
     - Functional fidelity E_func,i(z) + unforced computation shift d_F,i(z)
     - Native differential & total realizability E_native,i(z), CosSim, R_amp via support-constrained mutation
     - Real task CE preservation Delta L_{t_i}(z) via fixed task classification head H_{t_i}
  C) Equal-Budget 1-Step Pre-EC Candidate Sampling & Guidance Benchmark (Lorentz-Guided vs Euclidean-Guided vs Random)
     plus Full-Gram SPD Linear QP Baseline & Explicit Bias Baseline, screened strictly on `candidate_select` (audit3_sel)
     and verified out-of-sample on blind `audit_holdout` (audit3_int).
"""
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import BLOCKS_8, REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.p4_region_jacobian_native_audit import gram_fvu
from stage2_pre_ec import ARTIFACTS_DIR, CACHE_TMP_DIR, PRE_EC_CACHE_DIR, REPORTS_DIR
from stage2_pre_ec.pre_ec_interface import PreECCapabilityInterface
from stage2_pre_ec.provenance_v82 import (
    check_disk_budget,
    compute_transitive_stage_provenance,
    verify_four_way_split_isolation,
)
from stage2_pre_ec.step1_g1_capacity_and_overlap_audit import (
    collapse_alpha_to_unique_rw_slots,
    eval_unique_slots,
)
from stage2_slim.sparse_native_solver import eval_compiled_delta_on_states, get_ls2_vec
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    load_experts,
    load_v71_probe,
)


def audit_single_expert_decoded_anchors(iface: PreECCapabilityInterface) -> dict:
    """Verify full 8-block sequential compilation from P4 decoded anchor configs Z_t^(0) on blind audit3_int."""
    v = iface.wrapper.visual
    bidx = iface.wrapper.block_indices
    res = {}
    for t_idx, tname in enumerate(TASKS):
        cfg = iface.build_anchor_config((t_idx,), geometry="lorentz", gain=1.0)
        comp = iface.compile_sequential_configuration(cfg, seed_offset=100 + t_idx)

        # Evaluate native acc on candidate_select (audit3_sel) and blind audit_holdout (audit3_int)
        ev_sel = iface.evaluate_task_objective_vector(comp["native"], "candidate_select")
        ev_aud = iface.evaluate_task_objective_vector(comp["native"], "audit_holdout")

        # Also compare against true Phase-0 expert on audit_holdout
        tru_native = {
            l: {k: iface.experts[k][t_idx, l].cpu() for k in ("dW1", "db1", "dW2", "db2")}
            for l in range(len(BLOCKS_8))
        }
        ev_tru = iface.evaluate_task_objective_vector(tru_native, "audit_holdout")

        per_b = {}
        hb4_aud = iface.split_data["audit_holdout"]["hb4"]
        from stage2_slim.sparse_native_solver import propagate_compiled_ln2

        for l_idx, b in enumerate(BLOCKS_8):
            blk = v.transformer.resblocks[bidx[l_idx]]
            if l_idx == 0:
                h_aud = iface.probes["splits"]["audit3_int"]["h"][b].reshape(-1, 768)
            else:
                h_aud = propagate_compiled_ln2(iface.wrapper, hb4_aud, l_idx, native_params_by_layer=comp["native"])[:, iface.tok_84_orig, :].reshape(-1, 768)
            slots_b, _ = iface.decode_config_block_slots(cfg, b)
            ev_b = eval_compiled_delta_on_states(blk, h_aud, comp["native"][l_idx], slots_b, iface.eps0_rms)
            per_b[f"B{b}"] = {k: round(float(val), 5) for k, val in ev_b.items()}

        res[tname] = {
            "compiled_audit3_int_acc": ev_aud["acc_vector"][tname],
            "compiled_audit3_int_ce": ev_aud["ce_vector"][tname],
            "true_expert_audit3_int_acc": ev_tru["acc_vector"][tname],
            "true_expert_audit3_int_ce": ev_tru["ce_vector"][tname],
            "compiled_audit3_sel_acc": ev_sel["acc_vector"][tname],
            "mean_block_e_native": round(float(np.mean([per_b[f"B{b}"]["e_native"] for b in BLOCKS_8])), 5),
            "per_block_audit3_int": per_b,
        }
        print(
            f"  [Single Decoded {tname:5s}] true_aud_acc={ev_tru['acc_vector'][tname]:.2f}% vs "
            f"compiled={ev_aud['acc_vector'][tname]:.2f}% (E_mean={res[tname]['mean_block_e_native']:.4f})",
            flush=True,
        )
    return res


def audit_valid_regions_3criterion(iface: PreECCapabilityInterface) -> dict:
    """
    Evaluate Three-Criterion Valid Region R_i across 72 stratified capabilities (3/task x 3 tasks x 8 blocks)
    x 8 MC samples = 576 evaluations for both Lorentz-64D and Euclidean-64D:
      1) Functional fidelity E_func <= 0.20 (+ unforced shift d_F)
      2) Support-constrained differential native realizability (E_diff, CosSim, R_amp, total E_native <= eps_native_b)
      3) Fixed-head real task CE preservation Delta L_{t_i} <= 0.05 on candidate_select & blind audit_holdout.
    """
    v = iface.wrapper.visual
    bidx = iface.wrapper.block_indices
    from stage2_slim.sparse_native_solver import propagate_compiled_ln2

    # Pick 72 stratified capabilities once (top, upper-mid, mid by energy in each task x block)
    chosen_fids = []
    for b in BLOCKS_8:
        for t_idx in range(3):
            cands = sorted(
                [it for it in iface.catalog if it["block"] == b and it["task_idx"] == t_idx],
                key=lambda x: x["p_bar"],
                reverse=True,
            )
            picks = [cands[0], cands[min(len(cands) // 3, len(cands) - 1)], cands[min(2 * len(cands) // 3, len(cands) - 1)]]
            chosen_fids.extend([p["fid"] for p in picks])

    out_geoms = {}
    for geom in ("lorentz", "euclidean"):
        t_g0 = time.time()
        mdl = iface.models[geom]
        # Precompile single-task decoded parent baselines Z_{t}^{(0)} sequentially once per task
        parent_cfgs, parent_comps, parent_sel_evs, parent_aud_evs = {}, {}, {}, {}
        for t_idx in range(3):
            cfg_t = iface.build_anchor_config((t_idx,), geometry=geom, gain=1.0)
            comp_t = iface.compile_sequential_configuration(cfg_t, seed_offset=200 + t_idx)
            parent_cfgs[t_idx] = cfg_t
            parent_comps[t_idx] = comp_t
            parent_sel_evs[t_idx] = iface.evaluate_task_objective_vector(comp_t["native"], "candidate_select")
            parent_aud_evs[t_idx] = iface.evaluate_task_objective_vector(comp_t["native"], "audit_holdout")

        # Verify zero-drift fixed point of differential mutation on first block
        b0_blk = v.transformer.resblocks[bidx[0]]
        sl0_test, _ = iface.decode_config_block_slots(parent_cfgs[0], 5)
        sol_zero = iface.mutate_block_differential(b0_blk, parent_comps[0]["native"][0], parent_comps[0]["fit_states"][5], sl0_test, sl0_test)
        zero_drift_norm = float(
            sum((sol_zero[k] - parent_comps[0]["native"][0][k]).square().sum() for k in ("dW1", "db1", "dW2", "db2")).sqrt()
        )

        # Cache per-(task, block) blind audit3_int ln_2 arrival states under parent_comps[t_idx]
        aud_h_by_tb = {}
        hb4_aud_t = {}
        for t_idx, tname in enumerate(TASKS):
            hb_t = iface.split_data["audit_holdout"]["per_task"][tname]["hb4"]
            hb4_aud_t[t_idx] = hb_t
            for l_idx, b in enumerate(BLOCKS_8):
                h_t = propagate_compiled_ln2(iface.wrapper, hb_t, l_idx, native_params_by_layer=parent_comps[t_idx]["native"])[:, iface.tok_84_orig, :].reshape(-1, 768)
                aud_h_by_tb[(t_idx, b)] = h_t

        sel_h_by_tb = {}
        hb4_sel_t = {}
        for t_idx, tname in enumerate(TASKS):
            hb4_sel_t[t_idx] = iface.split_data["candidate_select"]["per_task"][tname]["hb4"]
            for l_idx, b in enumerate(BLOCKS_8):
                sel_h_by_tb[(t_idx, b)] = propagate_compiled_ln2(iface.wrapper, hb4_sel_t[t_idx], l_idx, native_params_by_layer=parent_comps[t_idx]["native"])[:, iface.tok_84_orig, :].reshape(-1, 768)

        rng = torch.Generator(device=DEVICE).manual_seed(7777)
        n_mc = 8
        records = []

        for fid in chosen_fids:
            it = iface.catalog[fid]
            b = it["block"]
            l_idx = b - 5
            t_idx = it["task_idx"]
            tname = TASKS[t_idx]
            blk = v.transformer.resblocks[bidx[l_idx]]
            mlp = blk.mlp
            ls2 = get_ls2_vec(blk, DEVICE)

            m_aud = iface.gram_pack["grams"][("audit3_int", b)].to(DEVICE)
            _, pos = iface.micro["fid_to_blk_pos"][fid]
            a_true = iface.micro["alpha_true_by_block"][b][pos].to(DEVICE)
            mu_1 = iface.anchors[geom][fid : fid + 1]
            sp_1 = iface.polarity[geom][fid : fid + 1]
            a_1 = iface.a_mats[geom][fid : fid + 1]
            alpha_anc_1 = iface.alpha_anc[geom][b][pos]

            # Parent block slots & native prediction on audit_holdout
            slots_p, _ = iface.decode_config_block_slots(parent_cfgs[t_idx], b)
            sol_p = parent_comps[t_idx]["native"][l_idx]
            h_fit_tb = parent_comps[t_idx]["fit_states"][b]
            h_aud_tb = aud_h_by_tb[(t_idx, b)].to(DEVICE)

            with torch.no_grad():
                w1_0, b1_0 = mlp.c_fc.weight.float().to(DEVICE), mlp.c_fc.bias.float().to(DEVICE)
                w2_0, b2_0 = mlp.c_proj.weight.float().to(DEVICE), mlp.c_proj.bias.float().to(DEVICE)
                f_base_aud = ls2 * F.linear(mlp.gelu(F.linear(h_aud_tb, w1_0, b1_0)), w2_0, b2_0)
                f_p_aud = ls2 * F.linear(
                    mlp.gelu(F.linear(h_aud_tb, w1_0 + sol_p["dW1"].to(DEVICE), b1_0 + sol_p["db1"].to(DEVICE))),
                    w2_0 + sol_p["dW2"].to(DEVICE), b2_0 + sol_p["db2"].to(DEVICE),
                )
                c_p_aud = eval_unique_slots(h_aud_tb, slots_p)

            base_ce_sel = parent_sel_evs[t_idx]["ce_vector"][tname]
            base_ce_aud = parent_aud_evs[t_idx]["ce_vector"][tname]

            for m_i in range(n_mc):
                xi = torch.randn((1, 8), generator=rng, device=DEVICE)
                with torch.no_grad():
                    z_m, _ = mdl.sample_z(mu_1, a_1, xi)
                    alpha_m = mdl.decode_block(z_m, sp_1, b).squeeze(0)
                    e_func = float(gram_fvu(alpha_m.unsqueeze(0), a_true.unsqueeze(0), m_aud, iface.eps0_rms)[0])
                    d_f = float(gram_fvu(alpha_m.unsqueeze(0), alpha_anc_1.unsqueeze(0), m_aud, iface.eps0_rms)[0].clamp_min(0.0).sqrt())

                child_cfg = iface.clone_config(parent_cfgs[t_idx])
                child_cfg["z"][fid] = z_m.squeeze(0)
                slots_c, _ = iface.decode_config_block_slots(child_cfg, b)

                sol_c = iface.mutate_block_differential(
                    blk, sol_p, h_fit_tb, slots_p, slots_c,
                    steps=160, lr=1.2e-4, seed=8000 + fid * 10 + m_i,
                )

                with torch.no_grad():
                    # 1) Differential native fidelity dF_nat vs dC_func on blind audit3_int
                    f_c_aud = ls2 * F.linear(
                        mlp.gelu(F.linear(h_aud_tb, w1_0 + sol_c["dW1"].to(DEVICE), b1_0 + sol_c["db1"].to(DEVICE))),
                        w2_0 + sol_c["dW2"].to(DEVICE), b2_0 + sol_c["db2"].to(DEVICE),
                    )
                    df_nat = f_c_aud - f_p_aud
                    dc_func = eval_unique_slots(h_aud_tb, slots_c) - c_p_aud

                    eps_tot = (iface.eps0_rms ** 2) * float(len(h_aud_tb))
                    dc_sq = float(dc_func.square().sum(dtype=torch.float64))
                    df_sq = float(df_nat.square().sum(dtype=torch.float64))
                    err_sq = float((df_nat - dc_func).square().sum(dtype=torch.float64))
                    dot_v = float((df_nat * dc_func).sum(dtype=torch.float64))
                    e_diff = err_sq / max(dc_sq + eps_tot, 1e-12)
                    cos_diff = dot_v / (math.sqrt(max(df_sq, 0.0)) * math.sqrt(max(dc_sq, 0.0)) + eps_tot)
                    ramp_diff = math.sqrt(max(df_sq, 0.0)) / (math.sqrt(max(dc_sq, 0.0)) + math.sqrt(eps_tot))

                    # Total native error E_native against C_child on audit3_int
                    c_c_aud = eval_unique_slots(h_aud_tb, slots_c)
                    tot_nat = f_c_aud - f_base_aud
                    e_tot_nat = float((tot_nat - c_c_aud).square().sum(dtype=torch.float64)) / max(float(c_c_aud.square().sum(dtype=torch.float64)) + eps_tot, 1e-12)

                    # 2) Real task CE delta through fixed head H_{t_i} (candidate_select & audit_holdout)
                    child_native = dict(parent_comps[t_idx]["native"])
                    child_native[l_idx] = sol_c
                    # Fast forward only task t_idx
                    ce_sel_c = _eval_single_task_ce(iface, child_native, t_idx, "candidate_select")
                    ce_aud_c = _eval_single_task_ce(iface, child_native, t_idx, "audit_holdout")
                    d_ce_sel = ce_sel_c - base_ce_sel
                    d_ce_aud = ce_aud_c - base_ce_aud

                ok_func = e_func <= 0.20
                ok_nat = e_tot_nat <= iface.eps_native_by_block[b]
                ok_task_aud = d_ce_aud <= 0.05
                ok_all_aud = ok_func and ok_nat and ok_task_aud
                ok_nontrivial = ok_all_aud and (d_f >= 0.03)
                records.append({
                    "block": b,
                    "e_func": e_func,
                    "d_f": d_f,
                    "e_diff": e_diff,
                    "cos_diff": cos_diff,
                    "ramp_diff": ramp_diff,
                    "e_tot_nat": e_tot_nat,
                    "d_ce_sel": d_ce_sel,
                    "d_ce_aud": d_ce_aud,
                    "ok_func": ok_func,
                    "ok_nat": ok_nat,
                    "ok_task": ok_task_aud,
                    "ok_valid_R": ok_all_aud,
                    "ok_nontrivial_R": ok_nontrivial,
                })

        # Filter non-zero differential signal subset (d_f >= 0.02) for clean CosSim/R_amp reporting alongside all-576
        nt_recs = [r for r in records if r["d_f"] >= 0.02]
        out_geoms[geom] = {
            "n_capabilities": len(chosen_fids),
            "n_mc_samples": len(records),
            "zero_shift_fixed_point_param_drift": zero_drift_norm,
            "criterion1_func_ok_rate_eps20": round(float(np.mean([r["ok_func"] for r in records])), 4),
            "criterion2_native_ok_rate_calibrated": round(float(np.mean([r["ok_nat"] for r in records])), 4),
            "criterion3_task_ce_ok_rate_d005": round(float(np.mean([r["ok_task"] for r in records])), 4),
            "valid_region_3criterion_rate": round(float(np.mean([r["ok_valid_R"] for r in records])), 4),
            "nontrivial_valid_region_rate_df003": round(float(np.mean([r["ok_nontrivial_R"] for r in records])), 4),
            "unforced_d_F_mean": round(float(np.mean([r["d_f"] for r in records])), 4),
            "unforced_d_F_median": round(float(np.median([r["d_f"] for r in records])), 4),
            "total_e_native_mean": round(float(np.mean([r["e_tot_nat"] for r in records])), 5),
            "diff_cossim_all_mean": round(float(np.mean([r["cos_diff"] for r in records])), 4),
            "diff_ramp_all_mean": round(float(np.mean([r["ramp_diff"] for r in records])), 4),
            "n_samples_df_ge_002": len(nt_recs),
            "diff_cossim_df002_mean": round(float(np.mean([r["cos_diff"] for r in nt_recs])), 4) if nt_recs else None,
            "diff_cossim_df002_median": round(float(np.median([r["cos_diff"] for r in nt_recs])), 4) if nt_recs else None,
            "diff_ramp_df002_mean": round(float(np.mean([r["ramp_diff"] for r in nt_recs])), 4) if nt_recs else None,
            "diff_e_resp_df002_median": round(float(np.median([r["e_diff"] for r in nt_recs])), 4) if nt_recs else None,
            "task_delta_ce_abs_mean": round(float(np.mean([abs(r["d_ce_aud"]) for r in records])), 5),
            "runtime_sec": round(time.time() - t_g0, 2),
        }
        print(
            f"  [Valid Region R_i | {geom:9s}] valid_3crit={out_geoms[geom]['valid_region_3criterion_rate']:.3f} "
            f"nontrivial={out_geoms[geom]['nontrivial_valid_region_rate_df003']:.3f} | "
            f"diff_CosSim(all/df02)={out_geoms[geom]['diff_cossim_all_mean']:.3f}/{out_geoms[geom]['diff_cossim_df002_mean']} "
            f"R_amp={out_geoms[geom]['diff_ramp_df002_mean']} zero_drift={zero_drift_norm:.1e}",
            flush=True,
        )
    return out_geoms


@torch.no_grad()
def _eval_single_task_ce(iface: PreECCapabilityInterface, native_by_l: dict, t_idx: int, role_split: str) -> float:
    v = iface.wrapper.visual
    bidx = iface.wrapper.block_indices
    tname = TASKS[t_idx]
    pack = iface.split_data[role_split]["per_task"][tname]
    x = pack["hb4"].float().to(DEVICE)
    lbl = pack["labels"].to(DEVICE)
    for l in range(len(BLOCKS_8)):
        blk = v.transformer.resblocks[bidx[l]]
        mlp = blk.mlp
        xm = x + blk.ls_1(blk.attention(blk.ln_1(x)))
        hl = blk.ln_2(xm)
        pr = native_by_l[l]
        w1 = mlp.c_fc.weight.float() + pr["dW1"].to(DEVICE).float()
        b1 = mlp.c_fc.bias.float() + pr["db1"].to(DEVICE).float()
        w2 = mlp.c_proj.weight.float() + pr["dW2"].to(DEVICE).float()
        b2 = mlp.c_proj.bias.float() + pr["db2"].to(DEVICE).float()
        x = xm + blk.ls_2(F.linear(mlp.gelu(F.linear(hl, w1, b1)), w2, b2)).float()
    xf = x.permute(1, 0, 2)
    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
    xf = v.ln_post(xf)
    if v.proj is not None:
        xf = xf @ v.proj.float()
    return float(F.cross_entropy(iface.heads[tname](xf), lbl))


def benchmark_pre_ec_guidance(iface: PreECCapabilityInterface) -> dict:
    """
    Equal-Budget 1-Step Pre-EC Candidate Sampling & Multi-Objective Pareto Vector Evaluation (P0-4):
      - Evaluates Unscaled Anchor Z^(0) (gain=1.0), Balanced Anchor (gain=1/3 & 0.5),
        and Full-Gram SPD Linear QP Baseline.
      - Generates equal budget of 24 candidate mutations (8 single + 16 joint 4-cap mutations) from the
        shared parent configuration under:
          1) Lorentz-64D Guided
          2) Euclidean-64D Guided
          3) Random Unguided (identical mutation count/budget!)
      - Screens candidates strictly on `candidate_select` (audit3_sel) via CE vector L(Z),
        and verifies non-dominated / top-selected candidates out-of-sample on blind `audit_holdout` (audit3_int).
    """
    tasks_3 = (0, 1, 2)
    # 1) Baseline configurations
    cfg_anc_10 = iface.build_anchor_config(tasks_3, geometry="lorentz", gain=1.0)
    t_c0 = time.time()
    comp_anc_10 = iface.compile_sequential_configuration(cfg_anc_10, seed_offset=900)
    full_compile_sec = time.time() - t_c0

    cfg_anc_05_lor = iface.build_anchor_config(tasks_3, geometry="lorentz", gain=0.5)
    comp_anc_05_lor = iface.compile_sequential_configuration(cfg_anc_05_lor, seed_offset=901)

    cfg_anc_05_euc = iface.build_anchor_config(tasks_3, geometry="euclidean", gain=0.5)
    comp_anc_05_euc = iface.compile_sequential_configuration(cfg_anc_05_euc, seed_offset=902)

    cfg_anc_bal = iface.build_anchor_config(tasks_3, geometry="lorentz", gain=1.0 / 3.0)
    comp_anc_bal = iface.compile_sequential_configuration(cfg_anc_bal, seed_offset=903)

    qp_res = iface.solve_spd_functional_qp_baseline(tasks_3, geometry="lorentz", mu_prior=0.05)

    t_e0 = time.time()
    ev_anc10_sel = iface.evaluate_task_objective_vector(comp_anc_10["native"], "candidate_select")
    eval_3task_sec = time.time() - t_e0
    ev_anc10_aud = iface.evaluate_task_objective_vector(comp_anc_10["native"], "audit_holdout")

    ev_anc05_lor_sel = iface.evaluate_task_objective_vector(comp_anc_05_lor["native"], "candidate_select")
    ev_anc05_lor_aud = iface.evaluate_task_objective_vector(comp_anc_05_lor["native"], "audit_holdout")
    ev_anc05_euc_sel = iface.evaluate_task_objective_vector(comp_anc_05_euc["native"], "candidate_select")
    ev_anc05_euc_aud = iface.evaluate_task_objective_vector(comp_anc_05_euc["native"], "audit_holdout")
    ev_bal_sel = iface.evaluate_task_objective_vector(comp_anc_bal["native"], "candidate_select")
    ev_bal_aud = iface.evaluate_task_objective_vector(comp_anc_bal["native"], "audit_holdout")
    ev_qp_sel = iface.evaluate_task_objective_vector(qp_res["native"], "candidate_select")
    ev_qp_aud = iface.evaluate_task_objective_vector(qp_res["native"], "audit_holdout")

    # Select balanced anchor (gain=0.5) as shared parent for equal-budget 1-step mutation comparison
    # (note: also include top-24 high-energy anchors across B5..B11 as deterministic shared seeds)
    anchor_fids = []
    for b in BLOCKS_8[:7]:  # B5..B11 have next-block partners for joint mutation
        for t_idx in range(3):
            top1 = max(
                [it for it in iface.catalog if it["block"] == b and it["task_idx"] == t_idx],
                key=lambda x: x["p_bar"],
            )["fid"]
            anchor_fids.append(top1)
    # 21 anchors total + 3 top from B12 single = 24 fixed shared candidate anchor prompts!
    for t_idx in range(3):
        top12 = max(
            [it for it in iface.catalog if it["block"] == 12 and it["task_idx"] == t_idx],
            key=lambda x: x["p_bar"],
        )["fid"]
        anchor_fids.append(top12)

    def pareto_dominates(cand_ce: dict, ref_ce: dict) -> bool:
        c_v = [cand_ce[t] for t in TASKS]
        r_v = [ref_ce[t] for t in TASKS]
        return all(c <= r for c, r in zip(c_v, r_v)) and any(c < r for c, r in zip(c_v, r_v))

    def non_degrading(cand_ce: dict, ref_ce: dict, tol: float = 0.02) -> bool:
        return max(cand_ce[t] - ref_ce[t] for t in TASKS) <= tol

    guidance_results = {}
    mut_timings_single, mut_timings_joint = [], []

    for mode, base_geom, parent_cfg, parent_comp, parent_sel_ev, parent_aud_ev in (
        ("lorentz_guided", "lorentz", cfg_anc_05_lor, comp_anc_05_lor, ev_anc05_lor_sel, ev_anc05_lor_aud),
        ("euclidean_guided", "euclidean", cfg_anc_05_euc, comp_anc_05_euc, ev_anc05_euc_sel, ev_anc05_euc_aud),
        ("random_unguided", "lorentz", cfg_anc_05_lor, comp_anc_05_lor, ev_anc05_lor_sel, ev_anc05_lor_aud),
    ):
        rng = torch.Generator(device=DEVICE).manual_seed(5050)
        cand_rows = []
        par_ce_sel = parent_sel_ev["ce_vector"]
        par_ce_aud = parent_aud_ev["ce_vector"]

        for ci, anc_fid in enumerate(anchor_fids):
            tm0 = time.time()
            is_single = (ci >= 16) or (iface.catalog[anc_fid]["block"] == 12)
            if is_single:
                c_cfg = iface.propose_single_capability_mutation(parent_cfg, anc_fid, rng, scale=1.5)
                mut_kind = "single"
            else:
                g_m = "random" if mode == "random_unguided" else base_geom
                c_cfg = iface.propose_joint_capability_mutation(parent_cfg, anc_fid, g_m, rng, scale=1.5)
                mut_kind = "joint"

            c_comp = iface.compile_sequential_configuration(
                c_cfg, parent_compiled=parent_comp, parent_cfg=parent_cfg, seed_offset=1000 + ci,
            )
            dt_m = time.time() - tm0
            if mut_kind == "single":
                mut_timings_single.append(dt_m)
            else:
                mut_timings_joint.append(dt_m)

            ev_s = iface.evaluate_task_objective_vector(c_comp["native"], "candidate_select")
            ev_a = iface.evaluate_task_objective_vector(c_comp["native"], "audit_holdout")
            cand_rows.append({
                "idx": ci,
                "mut_kind": mut_kind,
                "n_mut_fids": len(c_cfg["mutated_fids"]),
                "sel_ce_vector": ev_s["ce_vector"],
                "sel_ce_mean": ev_s["ce_mean"],
                "sel_acc_vector": ev_s["acc_vector"],
                "sel_acc_mean": ev_s["acc_mean"],
                "aud_ce_vector": ev_a["ce_vector"],
                "aud_ce_mean": ev_a["ce_mean"],
                "aud_acc_vector": ev_a["acc_vector"],
                "aud_acc_mean": ev_a["acc_mean"],
                "sel_non_degrading": non_degrading(ev_s["ce_vector"], par_ce_sel),
                "sel_strict_pareto": pareto_dominates(ev_s["ce_vector"], par_ce_sel),
                "sel_ce_improvement": round(parent_sel_ev["ce_mean"] - ev_s["ce_mean"], 5),
                "aud_ce_improvement": round(parent_aud_ev["ce_mean"] - ev_a["ce_mean"], 5),
            })

        # Select strictly on candidate_select: pick candidate maximizing worst-case CE improvement (or best mean CE)
        best_sel = min(cand_rows, key=lambda r: (r["sel_ce_mean"], -r["sel_acc_mean"]))
        pareto_sel_rows = [r for r in cand_rows if r["sel_strict_pareto"]]
        guidance_results[mode] = {
            "budget_candidates": len(cand_rows),
            "parent_candidate_select": parent_sel_ev,
            "parent_audit_holdout": parent_aud_ev,
            "sel_non_degrading_frac": round(float(np.mean([r["sel_non_degrading"] for r in cand_rows])), 4),
            "sel_strict_pareto_count": len(pareto_sel_rows),
            "sel_strict_pareto_frac": round(len(pareto_sel_rows) / len(cand_rows), 4),
            "mean_sel_ce_delta_vs_parent": round(float(np.mean([r["sel_ce_improvement"] for r in cand_rows])), 5),
            "best_sel_chosen_audit_holdout": {
                "aud_ce_vector": best_sel["aud_ce_vector"],
                "aud_ce_mean": best_sel["aud_ce_mean"],
                "aud_acc_vector": best_sel["aud_acc_vector"],
                "aud_acc_mean": best_sel["aud_acc_mean"],
                "aud_ce_improvement_over_parent": best_sel["aud_ce_improvement"],
                "mut_kind": best_sel["mut_kind"],
            },
            "best_aud_oracle_upper_check": min(cand_rows, key=lambda r: r["aud_ce_mean"])["aud_ce_mean"],
        }
        print(
            f"  [Pre-EC {mode:16s}] pareto={len(pareto_sel_rows)}/{len(cand_rows)} | "
            f"parent_aud(ce={parent_aud_ev['ce_mean']:.4f}, acc={parent_aud_ev['acc_mean']:.2f}%) -> "
            f"best_sel_on_aud(ce={best_sel['aud_ce_mean']:.4f}, acc={best_sel['aud_acc_mean']:.2f}%)",
            flush=True,
        )

    return {
        "baselines_3task_b5_b12": {
            "unscaled_anchor_gain10": {"candidate_select": ev_anc10_sel, "audit_holdout": ev_anc10_aud},
            "balanced_anchor_gain05_lorentz": {"candidate_select": ev_anc05_lor_sel, "audit_holdout": ev_anc05_lor_aud},
            "balanced_anchor_gain05_euclidean": {"candidate_select": ev_anc05_euc_sel, "audit_holdout": ev_anc05_euc_aud},
            "balanced_anchor_gain1_3": {"candidate_select": ev_bal_sel, "audit_holdout": ev_bal_aud},
            "spd_full_gram_linear_qp": {
                "strictly_spd_min_eigval": qp_res["strictly_spd_min_eigval"],
                "candidate_select": ev_qp_sel,
                "audit_holdout": ev_qp_aud,
                "per_block": qp_res["per_block"],
            },
        },
        "equal_budget_1step_guidance_comparison": guidance_results,
        "ec_compute_budget_telemetry": {
            "full_8block_compile_sec": round(full_compile_sec, 2),
            "single_capability_mut_compile_sec_mean": round(float(np.mean(mut_timings_single)), 2),
            "joint_4cap_mut_compile_sec_mean": round(float(np.mean(mut_timings_joint)), 2),
            "three_task_probe_eval_sec": round(eval_3task_sec, 3),
        },
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    check_disk_budget("/root/autodl-tmp")
    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step3_rep = json.loads((REPORTS_DIR / "step3_p3_cross_layer_intervention_report.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    phys = torch.load(CACHE_TMP_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(CACHE_TMP_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(CACHE_TMP_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(PRE_EC_CACHE_DIR / "micro_basis_and_grams_v82.pt", map_location="cpu", weights_only=False)
    joint_ckpt = torch.load(ARTIFACTS_DIR / "joint_g2_p4_models_v82.pt", map_location="cpu", weights_only=False)
    p3_graph = torch.load(ARTIFACTS_DIR / "p3_train_causal_graph_v82.pt", map_location="cpu", weights_only=False)

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    isolation = verify_four_way_split_isolation(probe, probes)

    iface = PreECCapabilityInterface(
        wrapper=wrapper, heads=heads, experts=experts, probe=probe, probes=probes,
        phys=phys, catalog=mb_pack["catalog"], micro=mb_pack["micro"],
        gram_pack=mb_pack["gram_pack"], fp_ab=fp_ab, joint_ckpt=joint_ckpt,
        p3_train_graph=p3_graph,
    )

    print("[Step 4A] Calibrating per-block Group-Lasso sparsity & empirical error baselines on stage2_val...", flush=True)
    calib = iface.calibrate_per_block_compiler()

    print("[Step 4B] Auditing full 8-block single-expert decoded anchor compilation on blind audit3_int...", flush=True)
    single_audit = audit_single_expert_decoded_anchors(iface)

    print("[Step 4C] Auditing 3-criterion Valid Region R_i (72 caps x 8 MC x 2 geometries)...", flush=True)
    region_audit = audit_valid_regions_3criterion(iface)

    print("[Step 4D] Benchmarking Full-Gram SPD QP baseline & equal-budget 1-step Pre-EC guidance...", flush=True)
    guidance_bench = benchmark_pre_ec_guidance(iface)

    prov = compute_transitive_stage_provenance(
        "Step4_StageIII_Pre_EC_Interface_Audit_V82",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "step3_upstream_H_unified": step3_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"lam_by_block": iface.lam_by_block, "eps_native_by_block": iface.eps_native_by_block, "ec_loop_executed": False},
    )

    report = {
        "blocks_covered": list(BLOCKS_8),
        "ec_loop_executed": False,
        "data_split_isolation": isolation,
        "calibrated_compiler_baselines": calib,
        "single_expert_decoded_8block_audit": single_audit,
        "valid_region_3criterion_audit": region_audit,
        "pre_ec_guidance_and_qp_benchmark": guidance_bench,
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(report, REPORTS_DIR / "step4_pre_ec_interface_report.json")
    print(f"[Step 4] COMPLETE in {time.time() - t0:.1f}s (test_dataset loads = {isolation['test_dataset_loads']})", flush=True)


if __name__ == "__main__":
    main()
