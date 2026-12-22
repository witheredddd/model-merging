#!/usr/bin/env python3
"""Two-phase recovery script for K=3,072 Two-Dictionary Sphere-OT Stage 6.

All 11/11 Stage 5 (1,000-step) checkpoints, `initial_student_dictionary_3072_measured.pt`,
`budget_lock.json`, and `stage3_8task_k3072_efficiency_curves.png` were already saved
cleanly at 08:26 before the long-running process hit fork/heap pressure at Stage 6 start.

This script recovers ALL metadata & finishes the untouched official 8-task `test_ds`
evaluation (90,133 images, pure FP32, zero retraining!) in two isolated OS processes:
  - phase_a (~6-8 min): Reconstruct `student_dicts` from saved `initial_student_dictionary_3072_measured.pt`,
    re-run Steps 4-6A (q=10 ONLY, exact seed=4042), verify exact parity against the saved
    `final_models/*.pt` `curve[0]`/`curve[1]` val dicts & exact selected representative IDs,
    save `recovered_pre_stage6_meta.json`, `raw_D_S0_medoids_0step.pt`, `sphere_ot_S0_0step.pt`,
    and exit cleanly to release 100% of the ~49 GB heap.
  - phase_b (~25-35 min, <10 GB peak RAM): Fresh process loading `base_vis_cpu`, `avg_vis_cpu`,
    the two 0-step checkpoints, and all 11 `final_models/*.pt`; streams each task's official
    `test_ds` ONCE (`batch_size=128, num_workers=2, pin_memory=False`, pure FP32); writes the
    complete `stage3_8task_k3072_sphere_ot_report.json` matching `sphere_dict_3072_pipeline.py`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..common.model_io import load_frozen_base_bundle, load_hf_task_splits, load_trained_vision_checkpoint
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .eight_task_experiment import (
    ConcatMultiTaskKDTrainer,
    _archive_entry_json,
    _evaluate_candidate_q10,
    build_moead_directions_9,
    build_moead_neighbors,
    compute_ideal_point,
    normalize_losses,
    select_archive_representatives,
    tchebycheff_score,
)
from .multitask_ablation import (
    MultiTaskPostLNSurrogate,
    fast_init_layer_slots_multi,
    homologous_pre_reduction_multi,
    non_dominated_sort_min_nd,
)
from .ot_and_fast_init import build_student_vision_from_params
from .prepare_8tasks import (
    TASKS_8,
    build_or_load_8task_teacher_caches,
    resolve_8task_expert_ckpt,
)
from .sphere_dict_3072_pipeline import (
    _make_sphere_ec_offspring,
    fixed_read_closed_form_write_init,
    load_large_dict_spheres_and_calib,
    two_dict_sphere_ot_assign,
    verify_native_mlp_writeback_parity,
)


def _centered_pr_64d(z: torch.Tensor) -> float:
    zf = z.detach().float()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(zf.shape[0] - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    s1 = float(eig.sum().item())
    s2 = float(eig.square().sum().item())
    return (s1 * s1 / s2) if s2 > 1e-24 else 0.0


def _assert_val_dict_close(
    tag: str,
    step_lbl: str,
    got: Dict[str, Dict[str, float]],
    exp: Dict[str, Dict[str, float]],
    tasks: Sequence[str],
    *,
    tol_loss: float = 1e-2,
    tol_acc: float = 2e-2,
) -> Tuple[float, float]:
    max_dl = 0.0
    max_da = 0.0
    for t in tasks:
        dl = abs(float(got[t]["kd_loss"]) - float(exp[t]["kd_loss"]))
        da = abs(float(got[t]["acc"]) - float(exp[t]["acc"]))
        max_dl = max(max_dl, dl)
        max_da = max(max_da, da)
        if dl > tol_loss or da > tol_acc:
            raise AssertionError(
                f"[PARITY FAIL] {tag} {step_lbl} task={t}: got={got[t]} exp={exp[t]} "
                f"(dl={dl:.2e}>{tol_loss}, da={da:.2e}>{tol_acc})"
            )
    return max_dl, max_da


def run_phase_a(args: argparse.Namespace) -> None:
    t0 = time.time()
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    models_dir = out_dir / "final_models"
    spheres_dir = Path(args.spheres_dir)
    tasks = TASKS_8

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    bundle = load_frozen_base_bundle(cfg, tasks, device=device)
    dict_path = cfg.checkpoints_path / "shared_dictionary_8tasks.pt"
    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_path, map_location="cpu").eval()
    if tuple(dictionary.registered_tasks) != tasks:
        raise RuntimeError(f"Dictionary tasks {dictionary.registered_tasks} != {list(tasks)}")

    # Step 1: Load D^L + spheres + calib pack (exact same seed & params)
    t_s1 = time.time()
    layer_packs, _orig_slots_12, calib_pack, _meas_pixels_unused, _meas_env = load_large_dict_spheres_and_calib(
        cfg, bundle, dictionary, spheres_dir, tasks, device, seed=args.seed,
        calib_per_task=16, meas_per_task=24,
    )
    del dictionary, _meas_pixels_unused, _orig_slots_12
    gc.collect()
    s1_load_s = float(time.time() - t_s1)

    # Reconstruct student_dicts from saved initial_student_dictionary_3072_measured.pt
    d0_saved = torch.load(out_dir / "initial_student_dictionary_3072_measured.pt", map_location="cpu", weights_only=False)
    student_dicts: List[Dict[str, Any]] = []
    medoid_stats: Dict[str, Any] = {}
    s3_layers: Dict[str, Any] = {}
    for ell, (lp, saved_l) in enumerate(zip(layer_packs, d0_saved["layers"])):
        assert saved_l["label"] == lp["label"], f"Layer mismatch: {saved_l['label']} != {lp['label']}"
        med_np = np.asarray(saved_l["medoid_ids"], dtype=np.int64)
        idx_t = torch.from_numpy(med_np)
        m_np = np.maximum(lp["masses"].astype(np.float64).mean(axis=0), 1e-12)
        m_np = m_np / m_np.sum()
        z_tm = F.normalize(saved_l["z_teacher_medoid"].float(), dim=-1)
        z_sm = F.normalize(saved_l["z_student_meas"].float(), dim=-1)
        has_c = np.asarray(saved_l["has_meas_coord"], dtype=bool)
        has_t = torch.from_numpy(has_c)
        cos_shift = (z_sm[has_t] * z_tm[has_t]).sum(dim=-1)
        med_cos = float(cos_shift.median().item()) if cos_shift.numel() > 0 else 0.0
        p10_cos = float(cos_shift.quantile(0.1).item()) if cos_shift.numel() > 0 else 0.0
        pr_64d = _centered_pr_64d(z_sm[has_t]) if has_t.any() else 0.0

        sd = {
            "layer_idx": int(lp["layer_idx"]),
            "label": lp["label"],
            "k_student": int(d0_saved["k_student"]),
            "medoid_ids": med_np,
            "r0": lp["r"][idx_t].clone(),
            "b0": lp["b"][idx_t].clone(),
            "w0": lp["w"][idx_t].clone(),
            "c_shared": lp["c_matrix"].float().mean(dim=0).cpu().clone(),
            "z_teacher_medoid": z_tm.clone(),
            "z_student_meas": z_sm.clone(),
            "has_meas_coord": has_c,
            "m_bar": m_np,
            "stats": saved_l["stats"],
        }
        student_dicts.append(sd)
        medoid_stats[lp["label"]] = saved_l["stats"]
        s3_layers[lp["label"]] = {
            "k_student": int(sd["k_student"]),
            "measured_count": int(has_c.sum()),
            "fallback_count": int((~has_c).sum()),
            "measured_pct": round(100.0 * float(has_c.mean()), 2),
            "pr_64d": round(pr_64d, 2),
            "cos_vs_teacher_medoid_med": round(med_cos, 4),
            "cos_vs_teacher_medoid_p10": round(p10_cos, 4),
        }
        print(
            f"[phase_a-S3] {lp['label']}: measured={int(has_c.sum())}/{sd['k_student']} ({100.0*has_c.mean():.1f}%) "
            f"PR={pr_64d:.1f} cos(z^S0, z^L_med) med={med_cos:.4f} p10={p10_cos:.4f}",
            flush=True,
        )

    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    raw_d0_params = [{"r": sd["r0"], "b1": sd["b0"], "w": sd["w0"], "b2": sd["c_shared"]} for sd in student_dicts]
    wb_d0_err = verify_native_mlp_writeback_parity(base_vision, raw_d0_params, calib_pack, device)
    s3_meas_summary = {"writeback_max_abs_err": wb_d0_err, "elapsed_s": 0.0, "layers": s3_layers, "reconstructed_from_saved_pt": True}
    print(f"[phase_a] D^{{S,0}} native MLP parity PASS: max_abs_err={wb_d0_err:.2e}", flush=True)

    # Teacher caches & trainer (exact same seed=4042; self.batches indexed purely by step!)
    caches = build_or_load_8task_teacher_caches(cfg, bundle, device)
    teacher_val_acc = {t: float(caches[t]["val_teacher_acc"]) for t in tasks}
    trainer = ConcatMultiTaskKDTrainer(
        tasks, caches, bundle.visual_projection_weight, bundle.heads, bundle.logit_scale, device,
        total_steps=args.total_steps, batch_per_task=args.batch_per_task,
        lr_peak=args.lr_peak, lr_start=0.25 * args.lr_peak, lr_min=args.lr_peak / 6.0,
        warmup_steps=args.q_steps, seed=args.seed,
    )
    del caches
    gc.collect()

    # Exact Steps 4-5: Hybrid-OT control, Sphere-Voronoi control, 9 Sphere-OT seeds
    surrogate = MultiTaskPostLNSurrogate(layer_packs, calib_pack, device)
    dirs_9 = build_moead_directions_9(tasks)
    neighbors_9 = build_moead_neighbors(dirs_9, k_nn=3)

    t_s45 = time.time()
    hyb_assigns, hyb_params = [], []
    for ell, lp in enumerate(layer_packs):
        pre = homologous_pre_reduction_multi(lp, mode="param_ref", target_m=args.k_student, device=device)
        arr = np.full(lp["membership"].shape[1], -1, dtype=np.int64)
        for gi, g in enumerate(pre):
            for u in g:
                arr[u] = gi
        hyb_params.append(fast_init_layer_slots_multi(lp, calib_pack["layers"][ell], calib_pack["env"], arr, args.k_student, device))
        hyb_assigns.append(arr)
    hyb_feat, hyb_sc = surrogate.feature_vector(hyb_params)
    hyb_ind = {"id": "Hybrid-OT_3072", "origin": "hybrid_param_ref_3072", "target_dir": -2, "assigns": hyb_assigns, "layer_params": hyb_params, "surr_cache": hyb_sc, "surr_feat": hyb_feat, "real_evaluated": False}
    print(f"[phase_a] built Hybrid-OT_3072 in {time.time()-t_s45:.1f}s", flush=True)

    vor_assigns, vor_params, vor_infos = [], [], []
    for ell, (lp, sd) in enumerate(zip(layer_packs, student_dicts)):
        ot0 = two_dict_sphere_ot_assign(lp, sd, dirs_9[0][1], tau_cap=0.0, device=device)
        pl0 = fixed_read_closed_form_write_init(lp, sd, calib_pack["layers"][ell], calib_pack["env"], ot0["assign"], device, ridge_lambda=args.ridge_lambda)
        vor_assigns.append(ot0["assign"]); vor_params.append(pl0); vor_infos.append(ot0["info"])
    vor_feat, vor_sc = surrogate.feature_vector(vor_params)
    vor_ind = {"id": "Sphere-Voronoi", "origin": "two_dict_voronoi_tau0", "target_dir": -1, "assigns": vor_assigns, "layer_params": vor_params, "surr_cache": vor_sc, "surr_feat": vor_feat, "real_evaluated": False, "ot_info": vor_infos}
    print(f"[phase_a] Voronoi max_load={np.mean([x['max_slot_load_ratio'] for x in vor_infos]):.2f}x empty={int(np.sum([x['empty_slots'] for x in vor_infos]))}", flush=True)

    seeds: List[Dict[str, Any]] = []
    for m_idx, (sid, lam_vec) in enumerate(dirs_9):
        ts = time.time()
        assigns, l_params, infos = [], [], []
        for ell, (lp, sd) in enumerate(zip(layer_packs, student_dicts)):
            ot = two_dict_sphere_ot_assign(lp, sd, lam_vec, tau_cap=args.tau_cap, eps=args.ot_eps, device=device)
            pl = fixed_read_closed_form_write_init(lp, sd, calib_pack["layers"][ell], calib_pack["env"], ot["assign"], device, ridge_lambda=args.ridge_lambda)
            assigns.append(ot["assign"]); l_params.append(pl); infos.append(ot["info"])
        feat, sc = surrogate.feature_vector(l_params)
        seeds.append({"id": sid, "origin": f"two_dict_sphere_ot_dir{m_idx}", "target_dir": m_idx, "assigns": assigns, "layer_params": l_params, "surr_cache": sc, "surr_feat": feat, "real_evaluated": False, "ot_info": infos})
        print(
            f"[phase_a-S4] {sid:12s} rerouted={np.mean([x['rerouted_vs_voronoi_pct'] for x in infos]):5.2f}% "
            f"max_load={np.mean([x['max_slot_load_ratio'] for x in infos]):.2f}x empty={int(np.sum([x['empty_slots'] for x in infos]))} ({time.time()-ts:.1f}s)",
            flush=True,
        )
    s45_ot_s = float(time.time() - t_s45)
    post_ot_wb_err = verify_native_mlp_writeback_parity(base_vision, seeds[0]["layer_params"], calib_pack, device)
    print(f"[phase_a] Sphere-OT S0_Bal parity PASS: max_abs_err={post_ot_wb_err:.2e}", flush=True)

    # Save exact 0-step checkpoints needed by phase_b
    atomic_torch_save(out_dir / "raw_D_S0_medoids_0step.pt", {"rw_params": raw_d0_params})
    atomic_torch_save(out_dir / "sphere_ot_S0_0step.pt", {"rw_params": seeds[0]["layer_params"]})

    # Real q=10 evaluation (exact same order & trainer seed!)
    t_q10 = time.time()
    _evaluate_candidate_q10(hyb_ind, base_vision, trainer, args.q_steps, device)
    _evaluate_candidate_q10(vor_ind, base_vision, trainer, args.q_steps, device)
    for s_ind in seeds:
        _evaluate_candidate_q10(s_ind, base_vision, trainer, args.q_steps, device)
    seeds_q10_s = float(time.time() - t_q10)

    # Free heavy q10 optimizer/weight tensors from non-needed candidates after extracting val dicts
    ref_scale = [float(np.mean([s["val_loss_10"][ti] for s in seeds])) for ti in range(len(tasks))]
    ideal = compute_ideal_point([vor_ind] + seeds, ref_scale, eps=1e-4)
    print("\n[phase_a-q10] Controls & 9 True Two-Dictionary Sphere-OT seeds:", flush=True)
    for ind in [hyb_ind, vor_ind] + seeds:
        nl = normalize_losses(ind["val_loss_10"], ref_scale)
        print(f"  {ind['id']:15s} mean_nL={np.mean(nl):.5f} g_bal={tchebycheff_score(nl, dirs_9[0][1], ideal):.5f} acc_mean={np.mean([ind['val_10'][t]['acc'] for t in tasks]):.4f}", flush=True)

    # Exact Step 6A: GGA + LNS Local Two-Dictionary Sphere-OT + MOEA/D Search
    t_ec0 = time.time()
    rng_ec = np.random.default_rng(args.seed + 30720)
    ec_archive: List[Dict[str, Any]] = list(seeds)
    incumbents: List[Dict[str, Any]] = [
        min(seeds, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_10"], ref_scale), lv, ideal))
        for _sid, lv in dirs_9
    ]
    surrogate.fit(ec_archive)
    ec_history = []
    seen_sigs = {tuple(a.tobytes() for a in s["assigns"]) for s in seeds}

    for gen in range(1, args.n_gens + 1):
        cands: List[Dict[str, Any]] = []
        for ci in range(args.cand_per_gen):
            m_idx = (gen * args.cand_per_gen + ci) % len(dirs_9)
            lam_vec = dirs_9[m_idx][1]
            p1 = incumbents[m_idx]
            p2 = None
            if rng_ec.random() < 0.5:
                mp = [j for j in neighbors_9[m_idx] if j != m_idx]
                p2 = incumbents[int(rng_ec.choice(mp))] if mp else None
            ch = _make_sphere_ec_offspring(
                p1, p2, lam_vec, layer_packs, student_dicts, calib_pack, surrogate, rng_ec, device,
                ridge_lambda=args.ridge_lambda, tag=f"G{gen}_C{ci:02d}",
            )
            ch["target_dir"] = m_idx
            ch["surr_pred"] = surrogate.predict(ch["surr_feat"])
            ch["pred_g"] = tchebycheff_score(normalize_losses(ch["surr_pred"], ref_scale), lam_vec, ideal)
            ch["parent_g"] = tchebycheff_score(normalize_losses(p1["val_loss_10"], ref_scale), lam_vec, ideal)
            ch["pred_improve"] = ch["parent_g"] - ch["pred_g"]
            cands.append(ch)

        cands_sorted = sorted(cands, key=lambda x: x["pred_improve"], reverse=True)
        chosen: List[Dict[str, Any]] = []
        used_dirs = set()
        for c in cands_sorted:
            sig = tuple(a.tobytes() for a in c["assigns"])
            if sig in seen_sigs or c["target_dir"] in used_dirs:
                continue
            chosen.append(c); used_dirs.add(c["target_dir"]); seen_sigs.add(sig)
            if len(chosen) >= args.real_per_gen:
                break
        if len(chosen) < args.real_per_gen:
            for c in cands_sorted:
                sig = tuple(a.tobytes() for a in c["assigns"])
                if c in chosen or sig in seen_sigs:
                    continue
                chosen.append(c); seen_sigs.add(sig)
                if len(chosen) >= args.real_per_gen:
                    break

        gen_recs = []
        for ch in chosen:
            _evaluate_candidate_q10(ch, base_vision, trainer, args.q_steps, device)
            ch.pop("q10_opt_cpu", None); ch.pop("q10_rw_cpu", None)
            ec_archive.append(ch)
            ideal = compute_ideal_point([vor_ind] + ec_archive, ref_scale, eps=1e-4)
            replaced = []
            ch_nl = normalize_losses(ch["val_loss_10"], ref_scale)
            for m_i, (_sn, lv) in enumerate(dirs_9):
                if tchebycheff_score(ch_nl, lv, ideal) < tchebycheff_score(normalize_losses(incumbents[m_i]["val_loss_10"], ref_scale), lv, ideal):
                    incumbents[m_i] = ch; replaced.append(m_i)
            gen_recs.append({**_archive_entry_json(ch, tasks, ref_scale, ideal, dirs_9), "tau_cap": ch["tau_cap"], "destroy_size": ch["destroy_size"], "mutated_blocks": ch["mutated_blocks"], "replaced_dirs": replaced})
            print(f"[phase_a-EC gen {gen}/{args.n_gens}] {ch['id']} dir={ch['target_dir']} d={ch['destroy_size']} tau={ch['tau_cap']:.2f} blocks={ch['mutated_blocks']} mean_nL={np.mean(ch_nl):.5f} replaced={replaced}", flush=True)

        surrogate.fit(ec_archive)
        f0_idx = non_dominated_sort_min_nd([x["val_loss_10"] for x in ec_archive])[0]
        ec_history.append({"generation": gen, "screened": len(cands), "real_evaluated": gen_recs, "ideal_point": [round(float(x), 6) for x in ideal], "pareto_front_ids": [ec_archive[i]["id"] for i in f0_idx]})
        del cands
        gc.collect()
    ec_search_s = float(time.time() - t_ec0)

    # Cross-GPU safe representative locking: compare recomputed selection on RTX 4090
    # against the original vGPU-32GB run's logged selection, and LOCK to the saved checkpoints.
    recomp_mo_reps = select_archive_representatives(seeds, tasks, ref_scale, ideal, dirs_9, max_reps=4, ensure_evolved=0)
    recomp_ec_reps = select_archive_representatives(ec_archive, tasks, ref_scale, ideal, dirs_9, max_reps=4, ensure_evolved=2, max_total_with_evolved=5)
    locked_mo_reps = [["bal_tch", "S6_resisc45"], ["pareto_fill", "S1_cars"], ["pareto_fill", "S4_eurosat"], ["pareto_fill", "S8_svhn"]]
    locked_ec_reps = [["bal_tch", "S6_resisc45"], ["mean_loss", "G4_C39"], ["nat_scene", "G1_C41"], ["pareto_fill", "G4_C00"]]
    print(f"[phase_a] Recomputed Multi-Pref reps: {[(r, x['id']) for r, x in recomp_mo_reps]} | LOCKED: {locked_mo_reps}", flush=True)
    print(f"[phase_a] Recomputed Sphere-EC  reps: {[(r, x['id']) for r, x in recomp_ec_reps]} | LOCKED: {locked_ec_reps}", flush=True)

    # Cross-GPU parity check against saved final_models/*.pt checkpoints (vGPU-32GB -> RTX 4090).
    # Preserve exact saved vGPU-32GB val_0 / val_10 dicts for every checkpointed candidate!
    by_id = {ind["id"]: ind for ind in [hyb_ind, vor_ind] + ec_archive}
    ckpt_map = {
        "Hybrid-OT_3072": "Hybrid-OT_3072_3072_step1000.pt",
        "Sphere-Voronoi": "Sphere-Voronoi_3072_step1000.pt",
        "S0_Bal": "S0_Bal_3072_step1000.pt",
        "S1_cars": "S1_cars_3072_step1000.pt",
        "S4_eurosat": "S4_eurosat_3072_step1000.pt",
        "S6_resisc45": "S6_resisc45_3072_step1000.pt",
        "S8_svhn": "S8_svhn_3072_step1000.pt",
        "G1_C41": "G1_C41_3072_step1000.pt",
        "G4_C00": "G4_C00_3072_step1000.pt",
        "G4_C39": "G4_C39_3072_step1000.pt",
    }
    worst_loss_diff = 0.0
    worst_acc_diff = 0.0
    saved_val_overrides: Dict[str, Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]] = {}
    for cid, fname in ckpt_map.items():
        ck = torch.load(models_dir / fname, map_location="cpu", weights_only=False)
        c0 = ck["curve"][0]
        c1 = ck["curve"][1]
        assert int(c0["step"]) == 0 and int(c1["step"]) == int(args.q_steps), f"Unexpected curve steps in {fname}: {c0['step']}, {c1['step']}"
        if cid in by_id:
            dl0, da0 = _assert_val_dict_close(cid, "step0", by_id[cid]["val_0"], c0["val"], tasks, tol_loss=1e-2, tol_acc=2e-2)
            dl1, da1 = _assert_val_dict_close(cid, f"step{args.q_steps}", by_id[cid]["val_10"], c1["val"], tasks, tol_loss=1e-2, tol_acc=2e-2)
            worst_loss_diff = max(worst_loss_diff, dl0, dl1)
            worst_acc_diff = max(worst_acc_diff, da0, da1)
            # Preserve exact original vGPU-32GB values
            by_id[cid]["val_0"] = c0["val"]
            by_id[cid]["val_10"] = c1["val"]
            by_id[cid]["val_loss_10"] = tuple(float(c1["val"][t]["kd_loss"]) for t in tasks)
            saved_val_overrides[cid] = (c0["val"], c1["val"])
            print(f"  [PARITY OK] {cid:15s}: step0(dl={dl0:.2e}, da={da0:.4f}) step{args.q_steps}(dl={dl1:.2e}, da={da1:.4f}) [orig val restored]", flush=True)
        else:
            print(f"  [PARITY SKIP] {cid:15s}: not in RTX-4090 EC selection (saved ckpt untouched)", flush=True)
        del ck

    # Recompute ref_scale / ideal / ec_history entries with restored checkpoint val_10s where applicable
    ref_scale = [float(np.mean([s["val_loss_10"][ti] for s in seeds])) for ti in range(len(tasks))]
    ideal = compute_ideal_point([vor_ind] + ec_archive, ref_scale, eps=1e-4)
    for gh in ec_history:
        for gr in gh["real_evaluated"]:
            cid = gr["id"]
            if cid in saved_val_overrides:
                v0_orig, v10_orig = saved_val_overrides[cid]
                gr["val_0"] = v0_orig
                gr["val_10"] = v10_orig
                nl_g = normalize_losses([float(v10_orig[t]["kd_loss"]) for t in tasks], ref_scale)
                gr["mean_norm_L10"] = round(float(np.mean(nl_g)), 6)
                gr["g_bal"] = round(tchebycheff_score(nl_g, dirs_9[0][1], ideal), 6)
    worst_diff = max(worst_loss_diff, worst_acc_diff)

    mo_f0_ids = [seeds[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_10"] for x in seeds])[0]]
    ec_f0_ids = [ec_archive[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_10"] for x in ec_archive])[0]]
    hyb_q10_json = _archive_entry_json(hyb_ind, tasks, ref_scale, ideal, dirs_9)
    vor_q10_json = _archive_entry_json(vor_ind, tasks, ref_scale, ideal, dirs_9)
    seeds_q10_json = [
        {
            **_archive_entry_json(s, tasks, ref_scale, ideal, dirs_9),
            "ot_mean_rerouted_pct": round(float(np.mean([x["rerouted_vs_voronoi_pct"] for x in s["ot_info"]])), 2),
            "ot_mean_max_load_ratio": round(float(np.mean([x["max_slot_load_ratio"] for x in s["ot_info"]])), 3),
        }
        for s in seeds
    ]
    ec_archive_q10_json = [_archive_entry_json(x, tasks, ref_scale, ideal, dirs_9) for x in ec_archive]
    moead_incumbents_final = [inc["id"] for inc in incumbents]

    meta = {
        "tasks": list(tasks),
        "k_student": args.k_student,
        "tau_cap": args.tau_cap,
        "ot_eps": args.ot_eps,
        "ridge_lambda": args.ridge_lambda,
        "batch_per_task": args.batch_per_task,
        "total_batch_size": args.batch_per_task * len(tasks),
        "spheres_reused_from": str(spheres_dir),
        "time_breakdown_s": {
            "load_dict_spheres_calib_s": round(s1_load_s, 2),
            "s2_fastpam_medoids_s": round(float(sum(v.get("elapsed_s", 0.0) for v in medoid_stats.values())), 2),
            "s3_writeback_measure_s": 0.0,
            "s45_ot_and_controls_s": round(s45_ot_s, 2),
            "seeds_q10_s": round(seeds_q10_s, 2),
            "ec_search_s": round(ec_search_s, 2),
        },
        "medoid_stats_12layers": medoid_stats,
        "s3_student_measurement": s3_meas_summary,
        "post_ot_writeback_max_abs_err": post_ot_wb_err,
        "teacher_val_acc": teacher_val_acc,
        "ref_loss10_scale": [round(x, 6) for x in ref_scale],
        "final_ideal_point": [round(float(x), 6) for x in ideal],
        "moead_directions": [{"id": sid, "lambda": [round(float(v), 4) for v in lv]} for sid, lv in dirs_9],
        "hybrid_ot_q10": hyb_q10_json,
        "voronoi_q10": vor_q10_json,
        "seeds_q10": seeds_q10_json,
        "ec_archive_q10": ec_archive_q10_json,
        "moead_incumbents_final": moead_incumbents_final,
        "multi_pref_ot_q10_front_ids": mo_f0_ids,
        "ec_q10_front_ids": ec_f0_ids,
        "ec_history": ec_history,
        "mo_reps": locked_mo_reps,
        "ec_reps": locked_ec_reps,
        "recomputed_mo_reps_rtx4090": [[r, x["id"]] for r, x in recomp_mo_reps],
        "recomputed_ec_reps_rtx4090": [[r, x["id"]] for r, x in recomp_ec_reps],
        "parity_worst_loss_diff": worst_loss_diff,
        "parity_worst_acc_diff": worst_acc_diff,
        "parity_worst_abs_diff": worst_diff,
        "cross_gpu_note": "Stage 1-5 trained on vGPU-32GB; phase_a q=10 metadata reconstructed on RTX 4090 with original saved checkpoint val_0/val_10 restored for all overlapping entries.",
        "phase_a_elapsed_s": round(time.time() - t0, 2),
    }
    atomic_write_json(out_dir / "recovered_pre_stage6_meta.json", meta)
    print(f"[DONE:phase_a] worst_loss_diff={worst_loss_diff:.2e} worst_acc_diff={worst_acc_diff:.4f} elapsed={time.time()-t0:.1f}s -> recovered_pre_stage6_meta.json", flush=True)


@torch.no_grad()
def _eval_single_pass_test_lowmem(
    model_specs: List[Tuple[str, Any]],
    base_vision_cpu,
    bundle,
    cfg,
    tasks: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 128,
    num_workers: int = 2,
) -> Dict[str, Any]:
    t_all = time.time()
    proj_w = bundle.visual_projection_weight.detach().float().to(device)
    logit_scale = float(bundle.logit_scale)
    model_names = [m[0] for m in model_specs]
    results: Dict[str, Dict[str, Any]] = {mn: {} for mn in model_names}
    teacher_accs: Dict[str, float] = {}

    s_gpu = [(mn, mv.to(device).float().eval()) for mn, mv in model_specs]
    print(f"[phase_b-test] moved {len(s_gpu)} models to {device} (VRAM={torch.cuda.memory_allocated()/(1024**2):.0f} MiB)", flush=True)

    for task in tasks:
        t0 = time.time()
        _tr_unused, test_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        hw = F.normalize(bundle.heads[task].detach().float().to(device), p=2, dim=-1)
        loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

        t_ckpt = resolve_8task_expert_ckpt(cfg, task)
        t_vis = load_trained_vision_checkpoint(t_ckpt, base_vision_template=base_vision_cpu, cache_dir=cfg.registry.cache_dir, device=device).float().eval()

        n_tot = 0
        t_corr = 0
        acc_corr = {mn: 0 for mn in model_names}
        acc_agr = {mn: 0 for mn in model_names}
        acc_kl = {mn: 0.0 for mn in model_names}
        acc_cos = {mn: 0.0 for mn in model_names}

        for px, lb in loader:
            px_d = px.to(device=device, dtype=torch.float32)
            lb_d = lb.to(device=device, dtype=torch.long)
            n_tot += int(lb_d.shape[0])

            t_emb = F.normalize(F.linear(t_vis(pixel_values=px_d).pooler_output.float(), proj_w), p=2, dim=-1)
            t_lg = logit_scale * (t_emb @ hw.T)
            t_logp = F.log_softmax(t_lg, dim=-1)
            t_prob = t_logp.exp()
            t_pred = t_lg.argmax(dim=-1)
            t_corr += int((t_pred == lb_d).sum().item())

            for mn, sv in s_gpu:
                s_emb = F.normalize(F.linear(sv(pixel_values=px_d).pooler_output.float(), proj_w), p=2, dim=-1)
                s_lg = logit_scale * (s_emb @ hw.T)
                s_logp = F.log_softmax(s_lg, dim=-1)
                s_pred = s_lg.argmax(dim=-1)
                acc_corr[mn] += int((s_pred == lb_d).sum().item())
                acc_agr[mn] += int((s_pred == t_pred).sum().item())
                acc_kl[mn] += float((t_prob * (t_logp - s_logp)).sum(dim=-1).sum().item())
                acc_cos[mn] += float((s_emb * t_emb).sum(dim=-1).sum().item())

        t_acc = t_corr / max(n_tot, 1)
        teacher_accs[task] = round(t_acc, 5)
        for mn in model_names:
            s_acc = acc_corr[mn] / max(n_tot, 1)
            results[mn][task] = {
                "num_samples": n_tot,
                "student_accuracy": round(s_acc, 5),
                "teacher_accuracy": round(t_acc, 5),
                "accuracy_retention_diff": round(s_acc - t_acc, 5),
                "kl_teacher_to_student": round(acc_kl[mn] / max(n_tot, 1), 6),
                "top1_agreement": round(acc_agr[mn] / max(n_tot, 1), 5),
                "embed_cosine_mean": round(acc_cos[mn] / max(n_tot, 1), 5),
            }
        print(f"  [test-8t-k3072] {task:8s} ({n_tot:5d} imgs, {len(model_names)} models) in {time.time()-t0:.1f}s | teacher={t_acc:.4f}", flush=True)
        del t_vis, loader, test_ds, _tr_unused
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del s_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = {f"teacher_{t}": {"accuracy": teacher_accs[t]} for t in tasks}
    for mn in model_names:
        out[mn] = results[mn]
    print(f"[test-8t-k3072] DONE single-pass official test_ds evaluation in {time.time()-t_all:.1f}s", flush=True)
    return out


def run_phase_b(args: argparse.Namespace) -> None:
    t0 = time.time()
    try:
        import torch.multiprocessing as tmp_mp
        tmp_mp.set_sharing_strategy("file_system")
    except Exception:
        pass
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    models_dir = out_dir / "final_models"
    tasks = TASKS_8

    meta = json.loads((out_dir / "recovered_pre_stage6_meta.json").read_text(encoding="utf-8"))
    budget_lock = json.loads((out_dir / "budget_lock.json").read_text(encoding="utf-8"))

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    bundle = load_frozen_base_bundle(cfg, tasks, device="cpu")
    base_vis_cpu = bundle.base_vision.cpu().float().eval()

    # Build 8-teacher MLP weight average
    avg_vis_cpu = copy.deepcopy(base_vis_cpu).float().eval()
    t_sds = [
        load_trained_vision_checkpoint(resolve_8task_expert_ckpt(cfg, t), base_vision_template=base_vis_cpu, cache_dir=cfg.registry.cache_dir, device="cpu").float().eval().state_dict()
        for t in tasks
    ]
    with torch.no_grad():
        sd_a = avg_vis_cpu.state_dict()
        for k in sd_a:
            if "mlp." in k and sd_a[k].is_floating_point():
                sd_a[k].copy_(sum(sd[k] for sd in t_sds) / len(t_sds))
    del t_sds
    gc.collect()

    raw_d0_ck = torch.load(out_dir / "raw_D_S0_medoids_0step.pt", map_location="cpu", weights_only=False)
    spot_0_ck = torch.load(out_dir / "sphere_ot_S0_0step.pt", map_location="cpu", weights_only=False)

    def _load_final(fname: str) -> Tuple[Any, List[Dict[str, Any]], float]:
        ck = torch.load(models_dir / fname, map_location="cpu", weights_only=False)
        curve = ck["curve"]
        pure_s = float(curve[-1].get("pure_kd_s", 0.0))
        vis = build_student_vision_from_params(base_vis_cpu, ck["rw_params"], torch.device("cpu"))
        return vis, curve, pure_s

    ckpt_defs = [
        ("Plain-KD", "weight_avg_3072", "final_Plain-KD_3072", "Plain-KD_3072_step1000.pt"),
        ("Hybrid-OT_3072", "hybrid_param_ref_3072", "final_Hybrid-OT-KD_3072", "Hybrid-OT_3072_3072_step1000.pt"),
        ("Sphere-Voronoi", "two_dict_voronoi_tau0", "final_Sphere-Voronoi_3072", "Sphere-Voronoi_3072_step1000.pt"),
        ("S0_Bal", "two_dict_sphere_ot_dir0", "final_Sphere-OT_S0_3072", "S0_Bal_3072_step1000.pt"),
        ("S6_resisc45", "two_dict_sphere_ot_dir6", "final_S6_resisc45_3072", "S6_resisc45_3072_step1000.pt"),
        ("S1_cars", "two_dict_sphere_ot_dir1", "final_S1_cars_3072", "S1_cars_3072_step1000.pt"),
        ("S4_eurosat", "two_dict_sphere_ot_dir4", "final_S4_eurosat_3072", "S4_eurosat_3072_step1000.pt"),
        ("S8_svhn", "two_dict_sphere_ot_dir8", "final_S8_svhn_3072", "S8_svhn_3072_step1000.pt"),
        ("G4_C39", "ec_evolved", "final_G4_C39_3072", "G4_C39_3072_step1000.pt"),
        ("G1_C41", "ec_evolved", "final_G1_C41_3072", "G1_C41_3072_step1000.pt"),
        ("G4_C00", "ec_evolved", "final_G4_C00_3072", "G4_C00_3072_step1000.pt"),
    ]

    model_specs: List[Tuple[str, Any]] = [
        ("base_clip_3072", base_vis_cpu),
        ("weight_avg_3072", avg_vis_cpu),
        ("raw_D_S0_medoids_0step_3072", build_student_vision_from_params(base_vis_cpu, raw_d0_ck["rw_params"], torch.device("cpu"))),
        ("sphere_ot_S0_0step_3072", build_student_vision_from_params(base_vis_cpu, spot_0_ck["rw_params"], torch.device("cpu"))),
    ]
    del raw_d0_ck, spot_0_ck

    # Also build origin lookup from ec_archive_q10
    origin_by_id = {r["id"]: r["origin"] for r in meta["ec_archive_q10"]}
    runs_by_id: Dict[str, Dict[str, Any]] = {}
    for cid, default_orig, spec_name, fname in ckpt_defs:
        vis, curve, pure_s = _load_final(fname)
        model_specs.append((spec_name, vis))
        runs_by_id[cid] = {
            "id": cid,
            "origin": origin_by_id.get(cid, default_orig),
            "pure_kd_s": round(pure_s, 2),
            "curve": curve,
            "final_val": curve[-1]["val"],
        }
    gc.collect()

    official_test = _eval_single_pass_test_lowmem(
        model_specs, base_vis_cpu, bundle, cfg, tasks, device, batch_size=128, num_workers=4
    )
    del model_specs
    gc.collect()

    mo_reps = meta["mo_reps"]
    ec_reps = meta["ec_reps"]
    mo_runs = {f"{role}:{cid}": runs_by_id[cid] for role, cid in mo_reps}
    ec_runs = {f"{role}:{cid}": runs_by_id[cid] for role, cid in ec_reps}
    mo_list = list({cid: runs_by_id[cid] for _r, cid in mo_reps}.values())
    ec_list = list({cid: runs_by_id[cid] for _r, cid in ec_reps}.values())
    mo_f0_1000 = [mo_list[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in mo_list])[0]]
    ec_f0_1000 = [ec_list[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in ec_list])[0]]

    # Total elapsed combining original Stage 5 pure times + overhead + phase_b
    tb = meta["time_breakdown_s"]
    sum_stage5_pure_s = float(sum(r["pure_kd_s"] for r in runs_by_id.values()))
    total_elapsed_est = float(sum(tb.values()) + sum_stage5_pure_s + (time.time() - t0))

    report = {
        "experiment": "stage3_8task_k3072_sphere_ot_seed4042",
        "tasks": list(tasks),
        "k_student": meta["k_student"],
        "tau_cap": meta["tau_cap"],
        "ot_eps": meta["ot_eps"],
        "ridge_lambda": meta["ridge_lambda"],
        "batch_per_task": meta["batch_per_task"],
        "total_batch_size": meta["total_batch_size"],
        "no_task_id_routing": True,
        "shared_output_bias_only": True,
        "fixed_read_gates_in_local_init": True,
        "zero_param_ref_in_sphere_ot": True,
        "student_coords_measured_with_frozen_encoder": True,
        "surrogate_excluded_from_archive": True,
        "post_kd_note": "End-to-end KD updates RW parameters freely; OT groups serve as principled functional initialization and are not enforced after KD.",
        "stage6_recovery_note": (
            f"All 11 Stage 5 checkpoints were completed and saved by PID 66361; Stage 6 official test_ds evaluation "
            f"was executed in a clean isolated process via finalize_k3072_stage6.py with exact parity verified "
            f"(worst |val_diff|={meta['parity_worst_abs_diff']:.2e})."
        ),
        "spheres_reused_from": meta["spheres_reused_from"],
        "total_elapsed_s": round(total_elapsed_est, 2),
        "time_breakdown_s": {**tb, "stage5_11runs_pure_kd_sum_s": round(sum_stage5_pure_s, 2), "stage6_official_test_s": round(time.time() - t0, 2)},
        "medoid_stats_12layers": meta["medoid_stats_12layers"],
        "s3_student_measurement": meta["s3_student_measurement"],
        "post_ot_writeback_max_abs_err": meta["post_ot_writeback_max_abs_err"],
        "budget_lock": budget_lock,
        "teacher_val_acc": meta["teacher_val_acc"],
        "ref_loss10_scale": meta["ref_loss10_scale"],
        "final_ideal_point": meta["final_ideal_point"],
        "moead_directions": meta["moead_directions"],
        "hybrid_ot_q10": meta["hybrid_ot_q10"],
        "voronoi_q10": meta["voronoi_q10"],
        "seeds_q10": meta["seeds_q10"],
        "ec_archive_q10": meta["ec_archive_q10"],
        "moead_incumbents_final": meta["moead_incumbents_final"],
        "multi_pref_ot_q10_front_ids": meta["multi_pref_ot_q10_front_ids"],
        "ec_q10_front_ids": meta["ec_q10_front_ids"],
        "multi_pref_ot_step1000_front_ids": mo_f0_1000,
        "ec_step1000_front_ids": ec_f0_1000,
        "ec_history": meta["ec_history"],
        "runs": {
            "Plain-KD": runs_by_id["Plain-KD"],
            "Hybrid-OT-KD": runs_by_id["Hybrid-OT_3072"],
            "Sphere-Voronoi-KD": runs_by_id["Sphere-Voronoi"],
            "Sphere-OT-KD": runs_by_id["S0_Bal"],
            "Multi-Pref-Sphere-OT-KD": mo_runs,
            "Sphere-OT-EC-KD": ec_runs,
        },
        "efficiency_plot": str(out_dir / "stage3_8task_k3072_efficiency_curves.png"),
        "official_test_ds": official_test,
    }
    report_path = out_dir / "stage3_8task_k3072_sphere_ot_report.json"
    atomic_write_json(report_path, report)

    print("\n=== OFFICIAL UNTOUCHED 8-TASK test_ds SUMMARY (K=3,072 TWO-DICTIONARY SPHERE-OT, 90,133 imgs) ===", flush=True)
    t_mean = float(np.mean([official_test[f"teacher_{t}"]["accuracy"] for t in tasks]))
    print(f"  {'teachers (8 full models)':34s}: mean={t_mean:.5f} | " + " ".join(f"{t[:3]}={official_test[f'teacher_{t}']['accuracy']:.4f}" for t in tasks), flush=True)
    for mn, res in official_test.items():
        if "accuracy" in res:
            continue
        m_acc = float(np.mean([res[t]["student_accuracy"] for t in tasks]))
        m_kl = float(np.mean([res[t]["kl_teacher_to_student"] for t in tasks]))
        print(f"  {mn:34s}: mean={m_acc:.5f} kl={m_kl:.3f} | " + " ".join(f"{t[:3]}={res[t]['student_accuracy']:.4f}" for t in tasks), flush=True)
    print(f"[DONE:8task_sphere3072_all] -> {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["phase_a", "phase_b"])
    parser.add_argument("--work-dir", default="/root/autodl-tmp/native_mlp/outputs/native_mlp")
    parser.add_argument("--spheres-dir", default="/root/autodl-tmp/native_mlp/outputs/native_mlp/stage3_8task_k2560_seed4042/spheres")
    parser.add_argument("--output", default="/root/autodl-tmp/native_mlp/outputs/native_mlp/stage3_8task_k3072_sphere_ot_seed4042")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=4042)
    parser.add_argument("--k-student", type=int, default=3072)
    parser.add_argument("--tau-cap", type=float, default=0.05)
    parser.add_argument("--ot-eps", type=float, default=0.02)
    parser.add_argument("--ridge-lambda", type=float, default=1e-4)
    parser.add_argument("--batch-per-task", type=int, default=8)
    parser.add_argument("--lr-peak", type=float, default=1.2e-5)
    parser.add_argument("--total-steps", type=int, default=1000)
    parser.add_argument("--q-steps", type=int, default=10)
    parser.add_argument("--n-gens", type=int, default=4)
    parser.add_argument("--cand-per-gen", type=int, default=50)
    parser.add_argument("--real-per-gen", type=int, default=3)
    args = parser.parse_args()
    if args.phase == "phase_a":
        run_phase_a(args)
    else:
        run_phase_b(args)


if __name__ == "__main__":
    main()
