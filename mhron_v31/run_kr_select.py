import json
import os
import time
import torch

from data_and_heads import load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import build_or_load_native_kr_features, build_or_load_native_port_features
from screen_geom_v31 import build_native_coupling_benchmark, evaluate_candidate


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc, _ = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(datasets_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    feats_kr = build_or_load_native_kr_features(enc.model.visual, calib)
    bench = build_native_coupling_benchmark(calib, device=device)

    res = {"native_kr_cum_var": {f"d{d}": float(feats_kr["explained_var_cum"][d - 1].item()) for d in (2, 3, 4, 8, 16, 32)}, "candidates": {}}
    for mode in ("native_kr_pca", "native_kr_bal"):
        for geom in ("lorentz", "euclidean"):
            k = f"{mode}_d2_rho3.20_{geom}"
            r = evaluate_candidate(
                enc.model.visual, calib, feats_kr, bench,
                geometry=geom, dir_init_mode=mode, d_g=2, rho_max_v31=3.20, run_quad_conv=True,
            )
            res["candidates"][k] = r
            nat = r["native_preservation"]
            dag0 = r["cone_dag_cross_neuron_ch0"]
            print(
                f"[{k}] c0={r['c0_port']:+.2f} PR={r['local_PR']['p50']:.4f} mL={r['mL']['mean']:.4f} mH={r['mH']['mean']:.4f} "
                f"ccov={r['exact_cone_cov']['mean']:.4f} hit1={r['frac_ports_hit_ge1']:.4f} Deff/d={r['dir_dispersion']['D_eff_ratio']:.3f} "
                f"DAG0(e={dag0['n_edges']},d={dag0['max_depth']},int={dag0['n_intermediate']},v={dag0['trans_violations']}) "
                f"auroc={nat['dir_cos_auroc']:.3f} sup_au={nat['support_ip_auroc']:.3f} sp={nat['spearman_native_score_vs_dir_cos']:+.3f} "
                f"knn={nat['knn_recall_at_32_ch0']:.3f} dW128={r['quad_convergence']['rel_dW_128_vs_512']:.3f}",
                flush=True,
            )

    # Also include native_pca_d2_rho3.20 for direct selection comparison
    supp_path = "results/geom_screening_v31_supp.json"
    if os.path.exists(supp_path):
        supp = json.load(open(supp_path, "r", encoding="utf-8"))
        for geom in ("lorentz", "euclidean"):
            k = f"native_pca_d2_rho3.20_{geom}"
            if k in supp["candidates"]:
                res["candidates"][k] = supp["candidates"][k]
    else:
        feats_orig = build_or_load_native_port_features(enc.model.visual, calib)
        for geom in ("lorentz", "euclidean"):
            k = f"native_pca_d2_rho3.20_{geom}"
            res["candidates"][k] = evaluate_candidate(
                enc.model.visual, calib, feats_orig, bench,
                geometry=geom, dir_init_mode="native_pca", d_g=2, rho_max_v31=3.20, run_quad_conv=True,
            )

    best_mode, best_score = "native_pca", -1.0
    for mode in ("native_kr_bal", "native_kr_pca", "native_pca"):
        rl = res["candidates"][f"{mode}_d2_rho3.20_lorentz"]
        re = res["candidates"][f"{mode}_d2_rho3.20_euclidean"]
        valid = all(
            (r["dir_dispersion"]["D_eff_ratio"] >= 0.85) and (0.12 <= r["local_PR"]["p50"] <= 0.18)
            for r in (rl, re)
        )
        score = 0.5 * (
            (rl["native_preservation"]["dir_cos_auroc"] + rl["native_preservation"]["support_ip_auroc"])
            + (re["native_preservation"]["dir_cos_auroc"] + re["native_preservation"]["support_ip_auroc"])
        )
        print(f"[SelectEval {mode}] valid={valid} align_score={score:.4f}", flush=True)
        if valid and score > best_score:
            best_score = score
            best_mode = mode

    res["selected_mode"] = best_mode
    res["selected_align_score"] = best_score
    os.makedirs("results", exist_ok=True)
    with open("results/geom_screening_v31_kr.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2)
    with open("results/selected_mode.txt", "w", encoding="utf-8") as fp:
        fp.write(best_mode + "\n")
    print(f"KR_SELECT_DONE selected={best_mode} score={best_score:.4f} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
