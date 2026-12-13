"""MHRON V8.0 Full B5-B12 Stage II — Step 5 (Gate G3):
8-Block Sequential Composition, Lorentz vs Euclidean Proposal Enrichment,
Pre-Locked Validation Selection, Blind audit3_int OOD Propagation Audit,
One-Shot test_dataset Evaluation & Stage III EC Budget Telemetry.
"""
import datetime
import hashlib
import json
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
from stage2_b5_b12 import ARTIFACTS_DIR, BLOCKS_8, CACHE_TMP_DIR, PKG_DIR, REPORTS_DIR
from stage2_b5_b12.g2_space_lorentz_vs_euclid import SharedFactorEncoder
from stage2_b5_b12.provenance import (
    TEST_DATASET_ACCESS_COUNTER,
    assert_upstream_provenance,
    compute_stage_provenance,
    load_and_verify_test_hb4_cache_with_provenance,
)
from stage2_final.g3_composition_and_compile import (
    apply_composition_policy,
    build_executable_slots_for_factors,
    select_top_factors,
)
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import euclidean_dist_sq_matrix, lorentz_dist_sq_matrix
from stage2_slim.sparse_native_solver import (
    eval_compiled_delta_on_states,
    evaluate_clip_test_datasets,
    propagate_compiled_ln2,
    solve_sparse_native_mlp,
)
from stage2_v80.data_splits import DEVICE, TASKS, V71_CACHE_PATH, atomic_json, atomic_save, load_experts, load_v71_probe


@torch.no_grad()
def compute_train_signed_cos_b5_b12(
    catalog: List[dict],
    probes: dict,
    phys: dict,
    eps0_rms: float,
) -> Dict[int, torch.Tensor]:
    """Compute signed Frobenius cosine matrix [N_Fb, N_Fb] per block STRICTLY on train_fp_a U train_fp_b."""
    tok_sub_42 = probes["tok_sub_indices"]
    out: Dict[int, torch.Tensor] = {}
    for b in BLOCKS_8:
        fids_b = [it["fid"] for it in catalog if it["block"] == b]
        n_fb = len(fids_b)
        fid_to_pos = {fid: pos for pos, fid in enumerate(fids_b)}
        h_ab = torch.cat(
            (
                probes["splits"]["train_fp_a"]["h"][b][:, tok_sub_42, :],
                probes["splits"]["train_fp_b"]["h"][b][:, tok_sub_42, :],
            ),
            dim=0,
        ).reshape(-1, 768).float()
        n_tok = len(h_ab)

        a_by_t = {}
        for t in range(3):
            a_by_t[t] = torch.cat([activate_phys(hc.to(DEVICE), phys["thetas"][(b, t)].to(DEVICE)).cpu() for hc in h_ab.split(4096)], dim=0)

        gram = torch.zeros((n_fb, n_fb), device=DEVICE, dtype=torch.float32)
        nsq = torch.zeros(n_fb, device=DEVICE, dtype=torch.float32)
        for p0 in range(0, n_tok, 1024):
            p1 = min(n_tok, p0 + 1024)
            tc = p1 - p0
            y_c = torch.empty((n_fb, tc * 768), device=DEVICE, dtype=torch.float16)
            for t in range(3):
                ac = a_by_t[t][p0:p1].to(DEVICE)
                wf = phys["thetas"][(b, t)][:, 770:].to(DEVICE)
                for fid in fids_b:
                    it = catalog[fid]
                    if it["task_idx"] != t:
                        continue
                    pids = it["prim_ids"].to(DEVICE)
                    pw = it["prim_weights"].to(DEVICE) * it["gamma"]
                    y_c[fid_to_pos[fid]] = ((ac[:, pids] * pw[None, :]) @ wf[pids]).reshape(-1).half()
            yf = y_c.float()
            gram.addmm_(yf, yf.T)
            nsq += yf.square().sum(dim=1)
        rn = nsq.clamp_min(0.0).sqrt()
        cos_mat = (gram / (rn[:, None] * rn[None, :] + (eps0_rms ** 2) * float(n_tok))).clamp(-1.0, 1.0).cpu()
        cos_mat.fill_diagonal_(1.0)
        out[b] = cos_mat
        del a_by_t, gram
        torch.cuda.empty_cache()
    return out


def build_g3_cooccurrence_proof_b5_b12(catalog: List[dict]) -> dict:
    n_f = len(catalog)
    co_fac = np.zeros((n_f, n_f), dtype=np.int64)
    co_task = np.zeros((3, 3), dtype=np.int64)

    prior_sets = []
    for b in (5, 9, 12):
        for t_idx in range(3):
            prior_sets.append([it["fid"] for it in catalog if it["block"] == b and it["task_idx"] == t_idx])
    for t_idx in range(3):
        for b in BLOCKS_8:
            prior_sets.append([it["fid"] for it in catalog if it["block"] == b and it["task_idx"] == t_idx])

    for fids in prior_sets:
        idx = np.array(fids, dtype=np.int64)
        co_fac[np.ix_(idx, idx)] += 1
        ts = sorted({catalog[f]["task_idx"] for f in fids})
        for ti in ts:
            for tj in ts:
                co_task[ti, tj] += 1

    cross_fac_pairs = sum(int(co_fac[i, [j for j in range(n_f) if catalog[j]["task_idx"] != catalog[i]["task_idx"]]].sum()) for i in range(n_f))
    cross_task_sets = int(co_task.sum() - np.trace(co_task))
    assert cross_fac_pairs == 0 and cross_task_sets == 0
    return {
        "matrix_shape_factor": [n_f, n_f],
        "matrix_shape_task": [3, 3],
        "task_order": list(TASKS),
        "task_cooccurrence_matrix_3x3": co_task.tolist(),
        "total_cross_task_factor_pair_cooccurrences": int(cross_fac_pairs),
        "total_cross_task_set_cooccurrences": int(cross_task_sets),
        "zero_prior_joint_multifactor_compilation_training": True,
        "g1_discovered_per_single_task_module_independently": True,
        "g2_used_pairwise_cross_task_affinity_supervision_on_train_fp": True,
        "g3_solver_calibrated_on_single_task_modules_only": True,
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t_start = time.time()

    manifest = json.loads((REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    g1_rep = json.loads((REPORTS_DIR / "g1_factor_discovery_b5_b12_report.json").read_text())
    g2_rep = json.loads((REPORTS_DIR / "g2_lorentz_vs_euclidean_b5_b12_report.json").read_text())
    p4_rep = json.loads((REPORTS_DIR / "p4_region_jacobian_native_report.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)
    assert_upstream_provenance(g1_rep, manifest["manifest_sha256"], v71_sha, "G1")
    assert_upstream_provenance(g2_rep, manifest["manifest_sha256"], v71_sha, "G2")
    assert_upstream_provenance(p4_rep, manifest["manifest_sha256"], v71_sha, "P4")

    sub_g2 = g2_rep.get("sub_gates", {})
    col_mean = g2_rep["lorentz_3seed_audit3_int_reencoded"]["collapse_rate"]["mean"]
    if col_mean > 0.05:
        raise RuntimeError(f"Hard G2 collapse blocker: collapse_rate={col_mean}")
    upstream_g1_strict_passed = bool(g1_rep.get("g1_passed", False))
    upstream_g2_strict_passed = bool(g2_rep.get("g2_passed", False))
    upstream_p4_passed = bool(p4_rep.get("p4_passed", False))
    print(f"[G3 B5-B12] Upstream strict flags: G1={upstream_g1_strict_passed}, G2={upstream_g2_strict_passed} (sub_gates={sub_g2}), P4={upstream_p4_passed}", flush=True)

    phys = torch.load(CACHE_TMP_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(CACHE_TMP_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    g2_ckpt = torch.load(ARTIFACTS_DIR / "g2_space_models_b5_b12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(CACHE_TMP_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)

    catalog = g2_ckpt["catalog"]
    raw_thetas, raw_biases = phys["thetas"], phys["biases"]
    eps0_rms = float(g2_ckpt["eps0_rms"])
    tok_84_orig = probes["tok_84_orig_indices"]

    cooccurrence_proof = build_g3_cooccurrence_proof_b5_b12(catalog)
    print("[G3 B5-B12] Co-occurrence proof verified (0 cross-task co-occurrences across B5..B12).", flush=True)

    # Load both Lorentz and Euclidean seed-2026 encoders for cross-task proposal comparison
    enc_lor = SharedFactorEncoder("lorentz").to(DEVICE)
    enc_lor.load_state_dict(g2_ckpt["lorentz_runs"][0]["state_dict"])
    enc_lor.eval().requires_grad_(False)

    enc_euc = SharedFactorEncoder("euclidean").to(DEVICE)
    enc_euc.load_state_dict(g2_ckpt["euclidean_runs"][0]["state_dict"])
    enc_euc.eval().requires_grad_(False)

    with torch.no_grad():
        xA_d, sA_d = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
        z_lor = enc_lor.encode(xA_d, sA_d)
        z_euc = enc_euc.encode(xA_d, sA_d)

    signed_cos_train = compute_train_signed_cos_b5_b12(catalog, probes, phys, eps0_rms)
    tau_signed = 0.15
    q05_cross_lor: Dict[int, float] = {}
    q05_cross_euc: Dict[int, float] = {}
    proposal_enrichment = {}

    with torch.no_grad():
        for b in BLOCKS_8:
            fids_b = [it["fid"] for it in catalog if it["block"] == b]
            ft = torch.tensor(fids_b, device=DEVICE, dtype=torch.long)
            db_l = lorentz_dist_sq_matrix(z_lor[ft], z_lor[ft]).clamp_min(0.0).sqrt().cpu().numpy()
            db_e = euclidean_dist_sq_matrix(z_euc[ft], z_euc[ft]).clamp_min(0.0).sqrt().cpu().numpy()
            tb = np.array([catalog[f]["task_idx"] for f in fids_b])
            rr, cc = np.triu_indices(len(fids_b), k=1)
            m_ct = tb[rr] != tb[cc]
            s_ct = signed_cos_train[b].numpy()[rr[m_ct], cc[m_ct]]
            n_all = int(len(s_ct))
            n_sig_all = int((np.abs(s_ct) >= tau_signed).sum())
            frac_all = n_sig_all / max(n_all, 1)

            def diag_geom(d_mat, store_q):
                d_ct = d_mat[rr[m_ct], cc[m_ct]]
                q05 = float(np.quantile(d_ct, 0.05))
                store_q[b] = q05
                s_q = s_ct[d_ct <= q05]
                n_q = int(len(s_q))
                n_sig_q = int((np.abs(s_q) >= tau_signed).sum())
                frac_q = n_sig_q / max(n_q, 1)
                return {
                    "q05_cross_d": round(q05, 5),
                    "proposed_pairs": n_q,
                    "sig_abs_count_in_q05": n_sig_q,
                    "sig_pos_count_in_q05": int((s_q >= tau_signed).sum()),
                    "sig_neg_count_in_q05": int((s_q <= -tau_signed).sum()),
                    "enrichment_ratio": round(frac_q / max(frac_all, 1e-12), 3),
                    "min_signed_in_q05": round(float(s_q.min()), 5) if n_q > 0 else 0.0,
                    "max_signed_in_q05": round(float(s_q.max()), 5) if n_q > 0 else 0.0,
                }

            d_l = diag_geom(db_l, q05_cross_lor)
            d_e = diag_geom(db_e, q05_cross_euc)
            proposal_enrichment[f"B{b}"] = {
                "total_cross_task_pairs": n_all,
                "sig_abs_count_all": n_sig_all,
                "q95_abs_signed_cos_all": round(float(np.quantile(np.abs(s_ct), 0.95)), 5),
                "lorentz": d_l,
                "euclidean": d_e,
            }
            print(
                f"  [Proposal B{b:02d}] |r|>={tau_signed}: total={n_sig_all}/{n_all} | "
                f"Lorentz_q05={d_l['sig_abs_count_in_q05']}/{n_sig_all} ({d_l['enrichment_ratio']:.2f}x) | "
                f"Euclid_q05={d_e['sig_abs_count_in_q05']}/{n_sig_all} ({d_e['enrichment_ratio']:.2f}x)",
                flush=True,
            )

    # Zero test_dataset access during Phase A
    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    idx_ab = torch.cat((probes["splits"]["train_fp_a"]["global_indices"], probes["splits"]["train_fp_b"]["global_indices"]), dim=0)
    hb4_ab = probe["hb4"][:, idx_ab]
    val_meta = probes["splits"]["val_b_fp"]
    hb4_val = probe["hb4"][:, val_meta["global_indices"]]
    hb4_aud = probe["hb4"][:, probes["splits"]["audit3_int"]["global_indices"]]

    h_base_ab = {
        b: torch.cat((probes["splits"]["train_fp_a"]["h"][b], probes["splits"]["train_fp_b"]["h"][b]), dim=0).reshape(-1, 768)
        for b in BLOCKS_8
    }
    h_base_val = {b: val_meta["h"][b].reshape(-1, 768) for b in BLOCKS_8}
    h_base_audit = {b: probes["splits"]["audit3_int"]["h"][b].reshape(-1, 768) for b in BLOCKS_8}

    val_caches: Dict[str, dict] = {}
    for t_idx, task in enumerate(TASKS):
        t_mask = val_meta["task_ids"] == t_idx
        val_caches[task] = {"hb4": hb4_val[:, t_mask].cpu(), "labels": val_meta["labels"][t_mask].cpu()}

    v = wrapper.visual
    blocks_idx = wrapper.block_indices

    # ================= PHASE A: Calibration & Selection STRICTLY on val_b_fp =================
    print("\n[G3 B5-B12 Phase A] Calibrating Prox-GroupAdam lambda across B5, B9, B12 on val_b_fp...", flush=True)
    calib_blocks = (5, 9, 12)
    sweep_rows = []
    for lam_c in (3e-3, 6e-3, 1e-2):
        vals_e, vals_ce, vals_sp, vals_k = [], [], [], []
        any_zero = False
        per_blk_e = {}
        for b in calib_blocks:
            l_idx = b - 5
            blk = v.transformer.resblocks[blocks_idx[l_idx]]
            be_l = []
            for t_idx in range(3):
                fw = select_top_factors(catalog, t_idx, b)
                slots, _ = build_executable_slots_for_factors(catalog, raw_thetas, raw_biases, b, fw)
                sol = solve_sparse_native_mlp(
                    blk, h_base_ab[b], slots, eps0_rms,
                    lam=lam_c, gamma=1e-4, lr=2e-4, prox_steps=650, polish_steps=200, seed=2026 + b * 10 + t_idx, fail_on_empty_support=False,
                )
                if sol["solver_failed_all_zero_neurons"] or sol["k_active"] == 0:
                    any_zero = True
                ev = eval_compiled_delta_on_states(blk, h_base_val[b], sol, slots, eps0_rms)
                vals_e.append(round(ev["e_native"], 6))
                be_l.append(round(ev["e_native"], 6))
                vals_ce.append(round(ev["centered_e_native"], 6))
                vals_sp.append(sol["sparsity_active_frac"])
                vals_k.append(sol["k_active"])
            per_blk_e[f"B{b}"] = round(float(np.mean(be_l)), 5)
        sweep_rows.append({
            "lam": lam_c,
            "any_zero_support": any_zero,
            "val_e_native_mean": round(float(np.mean(vals_e)), 5),
            "val_e_native_max": round(float(np.max(vals_e)), 5),
            "per_calib_block_val_e": per_blk_e,
            "val_centered_e_native_mean": round(float(np.mean(vals_ce)), 5),
            "active_frac_mean": round(float(np.mean(vals_sp)), 4),
            "k_active_min": int(min(vals_k)),
        })
        print(
            f"  lam={lam_c:.4f}: val_E={sweep_rows[-1]['val_e_native_mean']:.5f} max_E={sweep_rows[-1]['val_e_native_max']:.5f} "
            f"blk={per_blk_e} act={100*sweep_rows[-1]['active_frac_mean']:.1f}% k_min={sweep_rows[-1]['k_active_min']}",
            flush=True,
        )

    valid_lams = [r for r in sweep_rows if not r["any_zero_support"]]
    feas = (
        [r for r in valid_lams if r["val_e_native_mean"] <= 0.08 and r["active_frac_mean"] < 0.80]
        or [r for r in valid_lams if r["val_e_native_mean"] <= 0.12]
    )
    chosen_lam = min(feas, key=lambda r: r["active_frac_mean"]) if feas else min(valid_lams, key=lambda r: r["val_e_native_mean"])
    LOCKED_CFG = {"lam": float(chosen_lam["lam"]), "gamma": 1e-4, "lr": 2e-4, "prox_steps": 650, "polish_steps": 200, "batch_size": 2048}

    def build_ta_layers(t_tuple: Tuple[int, ...], alpha: float) -> Dict[int, dict]:
        return {
            l: {
                "dW1": alpha * sum(experts["dW1"][t, l].float() for t in t_tuple),
                "db1": alpha * sum(experts["db1"][t, l].float() for t in t_tuple),
                "dW2": alpha * sum(experts["dW2"][t, l].float() for t in t_tuple),
                "db2": alpha * sum(experts["db2"][t, l].float() for t in t_tuple),
            }
            for l in range(len(BLOCKS_8))
        }

    merge_pairs = {
        "MNIST+Cars_unseen": (0, 1),
        "MNIST+DTD_unseen": (0, 2),
        "Cars+DTD_unseen": (1, 2),
        "MNIST+Cars+DTD_unseen": (0, 1, 2),
    }
    val_ta_calibration, val_selected_ta_alphas = {}, {}
    for mname, t_tuple in merge_pairs.items():
        rows, best_a, best_m = [], None, -1.0
        for a in (0.3, 0.5, 0.7, 1.0):
            acc_v = evaluate_clip_test_datasets(wrapper, heads, val_caches, native_params_by_layer=build_ta_layers(t_tuple, a))
            mv = round(sum(acc_v.values()) / 3.0, 3)
            rows.append({"alpha": a, "val_b_fp": acc_v, "val_mean": mv})
            if mv > best_m:
                best_m, best_a = mv, a
        val_ta_calibration[mname] = rows
        val_selected_ta_alphas[mname] = best_a

    solve_timings = []

    def compile_sequential_8(cname: str, weight_map_by_blk: Dict[int, Dict[int, float]]) -> dict:
        native_by_l, rw_by_l, slots_meta, layer_info = {}, {}, {}, {}
        for l_idx, b in enumerate(BLOCKS_8):
            blk = v.transformer.resblocks[blocks_idx[l_idx]]
            slots, bmeta = build_executable_slots_for_factors(catalog, raw_thetas, raw_biases, b, weight_map_by_blk[b])
            rw_by_l[l_idx] = slots
            slots_meta[b] = bmeta
            if l_idx == 0:
                h_opt = h_base_ab[b]
                h_aud_nat = h_base_audit[b]
                shift_rel = 0.0
            else:
                h_ab_c = propagate_compiled_ln2(wrapper, hb4_ab, l_idx, native_params_by_layer=native_by_l)[:, tok_84_orig, :].reshape(-1, 768)
                h_opt = torch.cat((h_base_ab[b][::2], h_ab_c[::2]), dim=0)
                h_aud_nat = propagate_compiled_ln2(wrapper, hb4_aud, l_idx, native_params_by_layer=native_by_l)[:, tok_84_orig, :].reshape(-1, 768)
                h_aud_rw = propagate_compiled_ln2(wrapper, hb4_aud, l_idx, rw_slots_by_layer=rw_by_l)[:, tok_84_orig, :].reshape(-1, 768)
                shift_rel = float((h_aud_nat - h_aud_rw).norm() / h_aud_nat.norm().clamp_min(1e-12))

            ts0 = time.time()
            sol = solve_sparse_native_mlp(
                blk, h_opt, slots, eps0_rms, **LOCKED_CFG,
                seed=3026 + sum(ord(c) for c in cname) + b, fail_on_empty_support=True,
            )
            solve_timings.append(time.time() - ts0)
            native_by_l[l_idx] = sol
            ev_aud_c = eval_compiled_delta_on_states(blk, h_aud_nat, sol, slots, eps0_rms)
            ev_aud_b = eval_compiled_delta_on_states(blk, h_base_audit[b], sol, slots, eps0_rms)
            layer_info[f"B{b}"] = {
                "n_factors": len(weight_map_by_blk[b]),
                "bias_meta": bmeta,
                "k_active": sol["k_active"],
                "sparsity_active_frac": sol["sparsity_active_frac"],
                "e_opt": round(sol["e_opt"], 6),
                "param_norms": {
                    "read_delta_frob": round(sol["read_delta_frob"], 4),
                    "write_delta_phys_frob": round(sol["write_delta_phys_frob"], 4),
                    "bias_out_phys_l2": round(sol["bias_out_phys_l2"], 4),
                    "total_param_phys_frob": round(sol["total_param_phys_frob"], 4),
                },
                "audit_compiled_upstream_stream": {k: round(val, 6) for k, val in ev_aud_c.items()},
                "audit_base_stream": {k: round(val, 6) for k, val in ev_aud_b.items()},
                "upstream_nat_vs_rw_state_rel_diff": round(shift_rel, 5),
            }
        return {"native": native_by_l, "rw": rw_by_l, "layers": layer_info, "bias_meta": slots_meta}

    print("\n[G3 B5-B12 Phase A] Evaluating 8-block composition policies (S0, S1, S2) on val_b_fp...", flush=True)
    policies = ("S0_additive_union", "S1_geom_dup_attenuate", "S2_geom_dup_and_opposition_damp")
    val_policy_table: Dict[str, dict] = {p: {"per_merge": {}, "overall_val_mean": 0.0} for p in policies}
    compiled_merges_by_policy: Dict[str, Dict[str, dict]] = {p: {} for p in policies}

    for pol in policies:
        means = []
        for mname, t_tuple in merge_pairs.items():
            w_by_b, prop_by_b = {}, {}
            for b in BLOCKS_8:
                base_w = {}
                for t in t_tuple:
                    base_w.update(select_top_factors(catalog, t, b))
                w_pol, p_st = apply_composition_policy(pol, catalog, b, base_w, z_lor, q05_cross_lor[b], signed_cos_train[b], tau_signed=tau_signed)
                w_by_b[b] = w_pol
                prop_by_b[f"B{b}"] = p_st
            no_changes = all(st["dup_attenuated_pairs"] == 0 and st["opp_damped_pairs"] == 0 for st in prop_by_b.values())
            if pol != "S0_additive_union" and no_changes and mname in compiled_merges_by_policy["S0_additive_union"]:
                comp_res = compiled_merges_by_policy["S0_additive_union"][mname]
                acc_val_nat = val_policy_table["S0_additive_union"]["per_merge"][mname]["val_b_fp"]
                mv = val_policy_table["S0_additive_union"]["per_merge"][mname]["val_mean"]
            else:
                comp_res = compile_sequential_8(f"{pol}_{mname}", w_by_b)
                acc_val_nat = evaluate_clip_test_datasets(wrapper, heads, val_caches, native_params_by_layer=comp_res["native"])
                mv = round(sum(acc_val_nat.values()) / 3.0, 3)
            means.append(mv)
            val_policy_table[pol]["per_merge"][mname] = {"val_b_fp": acc_val_nat, "val_mean": mv, "proposal_stats": prop_by_b}
            compiled_merges_by_policy[pol][mname] = comp_res
        val_policy_table[pol]["overall_val_mean"] = round(float(np.mean(means)), 3)
        print(f"  Policy {pol}: overall val_b_fp mean = {val_policy_table[pol]['overall_val_mean']:.3f}", flush=True)

    pref_order = {"S1_geom_dup_attenuate": 2, "S0_additive_union": 1, "S2_geom_dup_and_opposition_damp": 0}
    locked_policy = max(policies, key=lambda p: (val_policy_table[p]["overall_val_mean"], pref_order[p]))

    assert TEST_DATASET_ACCESS_COUNTER["loads"] == 0, "test_dataset loaded prematurely before selection lock!"
    lock_payload = {
        "locked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "diagnostic_scope": "static_8block_capability_compilation_and_rule_benchmark_NOT_stage3_ec",
        "blocks_covered": list(BLOCKS_8),
        "selection_split": "val_b_fp",
        "test_dataset_accessed_before_lock": False,
        "test_dataset_in_process_loads_at_lock_time": int(TEST_DATASET_ACCESS_COUNTER["loads"]),
        "tau_signed": tau_signed,
        "locked_solver_config": LOCKED_CFG,
        "lambda_calibration_sweep_val": sweep_rows,
        "val_selected_ta_alphas": val_selected_ta_alphas,
        "val_ta_calibration": val_ta_calibration,
        "val_composition_policy_comparison": val_policy_table,
        "locked_composition_policy": locked_policy,
    }
    lock_bytes = json.dumps(lock_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    lock_payload["selection_lock_sha256"] = hashlib.sha256(lock_bytes).hexdigest()
    atomic_json(lock_payload, REPORTS_DIR / "g3_b5_b12_selection_lock.json")
    print(f"\n[G3 B5-B12] LOCKED policy={locked_policy} lock_sha={lock_payload['selection_lock_sha256'][:12]} BEFORE test_dataset.", flush=True)

    # ================= PHASE B: Single Experts, Blind audit3_int OOD Check & ONE-SHOT test_dataset =================
    single_compiled = {}
    for t_idx, task in enumerate(TASKS):
        w_map = {b: select_top_factors(catalog, t_idx, b) for b in BLOCKS_8}
        single_compiled[task] = compile_sequential_8(f"single_{task}", w_map)
    print("[G3 B5-B12 Phase B] Single-expert 8-block compilation complete.", flush=True)

    ood_state_rw_fvu = {}
    for mname in ("Cars+DTD_unseen", "MNIST+Cars+DTD_unseen"):
        comp_m = compiled_merges_by_policy[locked_policy][mname]
        ood_state_rw_fvu[mname] = {}
        for l_idx in range(1, len(BLOCKS_8)):
            b = BLOCKS_8[l_idx]
            h_aud_nat = propagate_compiled_ln2(wrapper, hb4_aud, l_idx, native_params_by_layer=comp_m["native"]).reshape(-1, 768)
            row = {}
            for t_idx_c, tc_name in enumerate(TASKS):
                if t_idx_c == 0 and mname == "Cars+DTD_unseen":
                    continue
                th, ob = raw_thetas[(b, t_idx_c)].to(DEVICE), raw_biases[(b, t_idx_c)].to(DEVICE)
                sq_e, sq_t = 0.0, 0.0
                for hc in h_aud_nat.split(4096):
                    hc_d = hc.to(DEVICE)
                    pre = F.linear(hc_d, th[:, :768], th[:, 768])
                    pred = (pre * (pre > th[:, 769])) @ th[:, 770:] + ob
                    tgt = sup.compute_target_diff_fp32(wrapper, hc_d, experts, t_idx_c, l_idx)
                    sq_e += float((pred - tgt).square().sum(dtype=torch.float64))
                    sq_t += float(tgt.square().sum(dtype=torch.float64))
                row[tc_name] = round(sq_e / max(sq_t, 1e-12), 5)
            ood_state_rw_fvu[mname][f"B{b}"] = row
    print("[G3 B5-B12 Phase B] audit3_int B6-B12 OOD-state RW FVU complete.", flush=True)

    print("\n[G3 B5-B12 Phase B] Loading official test_dataset ONCE for frozen 8-block evaluation...", flush=True)
    t_eval0 = time.time()
    test_caches, test_prov = load_and_verify_test_hb4_cache_with_provenance(wrapper, enc.val_preprocess)
    assert TEST_DATASET_ACCESS_COUNTER["loads"] == 1
    acc_base = evaluate_clip_test_datasets(wrapper, heads, test_caches)
    eval_3task_sec = round(time.time() - t_eval0, 2)

    single_expert_report = {}
    for t_idx, task in enumerate(TASKS):
        cres = single_compiled[task]
        acc_nat = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, native_params_by_layer=cres["native"])[task]
        acc_rw = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, rw_slots_by_layer=cres["rw"])[task]
        acc_tru = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, expert_override=(experts, t_idx), expert_layers=tuple(range(len(BLOCKS_8))))[task]
        single_expert_report[task] = {
            "layers": cres["layers"],
            "full_b5_to_b12_clip_acc": {
                "base": acc_base[task],
                "true_expert_b5_to_b12": acc_tru,
                "factor_rw_b5_to_b12": acc_rw,
                "sparse_native_b5_to_b12": acc_nat,
            },
        }
    print("[G3 B5-B12 Phase B] Single-expert 8-block test_dataset evaluation complete.", flush=True)

    merge_test_reports = {}
    for mname, t_tuple in merge_pairs.items():
        avg_alpha = 1.0 / float(len(t_tuple))
        ta_alpha = val_selected_ta_alphas[mname]
        acc_avg = evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=build_ta_layers(t_tuple, avg_alpha))
        acc_ta = acc_avg if abs(ta_alpha - avg_alpha) < 1e-6 else evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=build_ta_layers(t_tuple, ta_alpha))

        res_s0 = compiled_merges_by_policy["S0_additive_union"][mname]
        res_sel = compiled_merges_by_policy[locked_policy][mname]
        acc_s0_rw = evaluate_clip_test_datasets(wrapper, heads, test_caches, rw_slots_by_layer=res_s0["rw"])
        acc_s0_nat = evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=res_s0["native"])
        acc_sel_rw = acc_s0_rw if locked_policy == "S0_additive_union" else evaluate_clip_test_datasets(wrapper, heads, test_caches, rw_slots_by_layer=res_sel["rw"])
        acc_sel_nat = acc_s0_nat if locked_policy == "S0_additive_union" else evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=res_sel["native"])

        merge_test_reports[mname] = {
            "layers_locked_policy": res_sel["layers"],
            "comparison_table_b5_to_b12_test_acc": {
                "base_clip": {**acc_base, "mean": round(sum(acc_base.values()) / 3.0, 3)},
                "param_avg": {**acc_avg, "alpha": round(avg_alpha, 4), "mean": round(sum(acc_avg.values()) / 3.0, 3)},
                "ta_val_selected": {**acc_ta, "alpha": ta_alpha, "mean": round(sum(acc_ta.values()) / 3.0, 3)},
                "factor_rw_s0_additive": {**acc_s0_rw, "mean": round(sum(acc_s0_rw.values()) / 3.0, 3)},
                "factor_rw_locked_policy": {**acc_sel_rw, "mean": round(sum(acc_sel_rw.values()) / 3.0, 3)},
                "s0_additive_sparse_native": {**acc_s0_nat, "mean": round(sum(acc_s0_nat.values()) / 3.0, 3)},
                f"locked_{locked_policy}_sparse_native": {**acc_sel_nat, "mean": round(sum(acc_sel_nat.values()) / 3.0, 3)},
            },
        }
        tbl = merge_test_reports[mname]["comparison_table_b5_to_b12_test_acc"]
        print(
            f"  [G3 B5-B12 Test {mname}] avg={tbl['param_avg']['mean']:.2f} "
            f"ta={tbl['ta_val_selected']['mean']:.2f} "
            f"rw_s0={tbl['factor_rw_s0_additive']['mean']:.2f} "
            f"rw_lk={tbl['factor_rw_locked_policy']['mean']:.2f} "
            f"S0={tbl['s0_additive_sparse_native']['mean']:.2f} "
            f"Locked={tbl[f'locked_{locked_policy}_sparse_native']['mean']:.2f}",
            flush=True,
        )

    ec_telemetry = {
        "mean_block_compile_sec": round(float(np.mean(solve_timings)), 3),
        "full_8block_compile_sec": round(8.0 * float(np.mean(solve_timings)), 2),
        "full_3task_clip_test_eval_sec": eval_3task_sec,
        "lorentz_pullback_r_eff_mean": p4_rep["region_and_jacobian_audit"]["lorentz"]["audit3_int"]["pullback_r_eff_mean"],
        "lorentz_feasible_accept_eps25": p4_rep["region_and_jacobian_audit"]["lorentz"]["audit3_int"]["feasible_accept_eps25_region"],
        "lorentz_v3_decouple_frac": p4_rep["region_and_jacobian_audit"]["lorentz"]["audit3_int"]["v3_decoupling_factor_frac"],
        "n_active_factors_total": len(catalog),
    }

    max_single_aud_e = max(
        single_expert_report[t]["layers"][f"B{b}"]["audit_compiled_upstream_stream"]["e_native"]
        for t in TASKS for b in BLOCKS_8
    )
    max_single_clip_drop = max(
        single_expert_report[t]["full_b5_to_b12_clip_acc"]["true_expert_b5_to_b12"]
        - single_expert_report[t]["full_b5_to_b12_clip_acc"]["sparse_native_b5_to_b12"]
        for t in TASKS
    )
    single_expert_compile_passed = max_single_aud_e <= 0.15

    beats_ta_list = [
        merge_test_reports[m]["comparison_table_b5_to_b12_test_acc"][f"locked_{locked_policy}_sparse_native"]["mean"]
        > merge_test_reports[m]["comparison_table_b5_to_b12_test_acc"]["ta_val_selected"]["mean"]
        for m in merge_pairs
    ]
    mean_locked_all = float(np.mean([
        merge_test_reports[m]["comparison_table_b5_to_b12_test_acc"][f"locked_{locked_policy}_sparse_native"]["mean"]
        for m in merge_pairs
    ]))
    mean_ta_all = float(np.mean([
        merge_test_reports[m]["comparison_table_b5_to_b12_test_acc"]["ta_val_selected"]["mean"]
        for m in merge_pairs
    ]))
    static_merge_beats_ta = mean_locked_all > mean_ta_all
    g3_passed = single_expert_compile_passed

    prov = compute_stage_provenance(
        "G3_static_compile_and_merge_diagnostic_B5_B12",
        data_hashes={"v71_probe_sha256": v71_sha, "p4_upstream_H_unified": p4_rep["provenance"]["H_unified"], "test_cache_file_sha256": test_prov["cache_file_sha256"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"], "selection_lock_sha256": lock_payload["selection_lock_sha256"]},
        code_files=[PKG_DIR / "g3_full_b5_b12_compile.py", PKG_DIR / "provenance.py"],
        config_obj={"locked_solver_config": LOCKED_CFG, "locked_policy": locked_policy, "tau_signed": tau_signed},
    )

    atomic_save(
        {
            "locked_solver_config": LOCKED_CFG,
            "locked_composition_policy": locked_policy,
            "single_compiled": {t: v["native"] for t, v in single_compiled.items()},
            "unseen_merges": {m: v["native"] for m, v in compiled_merges_by_policy[locked_policy].items()},
            "provenance": prov,
        },
        ARTIFACTS_DIR / "g3_compiled_b5_b12.pt",
    )

    report = {
        "diagnostic_scope": "static_8block_capability_compilation_and_rule_benchmark_NOT_stage3_ec",
        "stage3_ec_executed": False,
        "blocks_covered": list(BLOCKS_8),
        "upstream_g1_strict_passed": upstream_g1_strict_passed,
        "upstream_g2_strict_passed": upstream_g2_strict_passed,
        "upstream_g2_sub_gates": sub_g2,
        "upstream_p4_passed": upstream_p4_passed,
        "cooccurrence_proof": cooccurrence_proof,
        "lorentz_vs_euclidean_proposal_enrichment": proposal_enrichment,
        "selection_lock_sha256": lock_payload["selection_lock_sha256"],
        "locked_solver_config": LOCKED_CFG,
        "locked_composition_policy": locked_policy,
        "test_dataset_provenance": test_prov,
        "base_clip_test_acc": acc_base,
        "single_experts": single_expert_report,
        "ood_state_rw_fvu_audit3_int": ood_state_rw_fvu,
        "cross_task_static_merges": merge_test_reports,
        "stage3_ec_budget_telemetry": ec_telemetry,
        "pass_flags": {
            "single_expert_compile_passed": bool(single_expert_compile_passed),
            "max_single_expert_aud_e_native": round(max_single_aud_e, 5),
            "max_single_expert_clip_drop_pp": round(max_single_clip_drop, 3),
            "static_merge_beats_ta_count_out_of_4": int(sum(beats_ta_list)),
            "static_merge_beats_ta_overall_mean": bool(static_merge_beats_ta),
            "static_merge_locked_mean_acc": round(mean_locked_all, 3),
            "static_merge_ta_mean_acc": round(mean_ta_all, 3),
        },
        "g3_passed": bool(g3_passed),
        "provenance": prov,
        "runtime_sec": round(time.time() - t_start, 2),
    }
    atomic_json(report, REPORTS_DIR / "g3_b5_b12_compile_report.json")
    print(f"[G3 B5-B12] COMPLETE (g3_passed={g3_passed}) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
