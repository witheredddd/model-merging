import argparse
import json
import os
import time
import torch

from data_and_heads import load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import build_or_load_native_co_features, build_or_load_native_port_features
from screen_geom_v31 import build_native_coupling_benchmark, evaluate_candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/geom_screening_v31_supp.json")
    args = parser.parse_args()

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
    feats_co = build_or_load_native_co_features(enc.model.visual, calib)
    feats_orig = build_or_load_native_port_features(enc.model.visual, calib)
    bench = build_native_coupling_benchmark(calib, device=device)
    print(f"[Supp] Built/loaded co & orig features + bench in {time.perf_counter()-t0:.1f}s", flush=True)

    runs = []
    # Part 1: native_co_pca & native_co_bal across d=2,3,4,8,32 at rho_max=3.20
    for mode in ("native_co_pca", "native_co_bal"):
        for d_g in (2, 3, 4, 8, 32):
            for geom in ("lorentz", "euclidean"):
                runs.append((mode, d_g, 3.20, geom, d_g in (2, 3, 4), feats_co))

    # Part 2: native_co_pca & native_co_bal at rho_max=2.50 for d=2,3,4
    for mode in ("native_co_pca", "native_co_bal"):
        for d_g in (2, 3, 4):
            for geom in ("lorentz", "euclidean"):
                runs.append((mode, d_g, 2.50, geom, True, feats_co))

    # Part 3: random & native_pca bounded rho_max=2.50 & 3.20 at d=2,3 for apples-to-apples comparison
    for mode in ("random", "native_pca"):
        for d_g in (2, 3):
            for rho_m in (2.50, 3.20):
                for geom in ("lorentz", "euclidean"):
                    runs.append((mode, d_g, rho_m, geom, True, feats_orig))

    report = {
        "native_co_cum_var": {
            f"d{d}": float(feats_co["explained_var_cum"][d - 1].item()) for d in (2, 3, 4, 8, 16, 32, 64, 128, 256)
        },
        "candidates": {},
    }

    for mode, d_g, rho_m, geom, run_qc, feats in runs:
        key = f"{mode}_d{d_g}_rho{rho_m:.2f}_{geom}"
        r = evaluate_candidate(
            enc.model.visual, calib, feats, bench,
            geometry=geom, dir_init_mode=mode, d_g=d_g, rho_max_v31=rho_m, run_quad_conv=run_qc,
        )
        report["candidates"][key] = r
        dag0 = r["cone_dag_cross_neuron_ch0"]
        nat = r["native_preservation"]
        sr_phi = r["support_redundancy"]["phi_R"]
        sr_l = r["support_redundancy"]["Lhat_R"]
        dw128 = r["quad_convergence"]["rel_dW_128_vs_512"]
        dw_s = f"{dw128:.3f}" if dw128 is not None else "skip"
        print(
            f"[{key:36s}] c0={r['c0_port']:+.2f} PR={r['local_PR']['p50']:.4f} mL={r['mL']['mean']:.4f} "
            f"mH={r['mH']['mean']:.4f} empty={r['frac_no_effective_support']:.3f} "
            f"ccov={r['exact_cone_cov']['mean']:.4f} hit1={r['frac_ports_hit_ge1']:.4f} "
            f"RinH(abs/rel)=({r['R_inside_abs']['hit_ge1_p50']:.3f}/{r['R_inside_rel_diag']['hit_ge1_p50']:.3f}) | "
            f"DAG0(e={dag0['n_edges']},d={dag0['max_depth']},int={dag0['n_intermediate']},v={dag0['trans_violations']}) | "
            f"Deff/d={r['dir_dispersion']['D_eff_ratio']:.3f} L_er={sr_l['erank_PR']:.1f} P_er={sr_phi['erank_PR']:.1f} cos={sr_phi['pair_cos_mean']:.3f} | "
            f"auroc={nat['dir_cos_auroc']:.3f} sup_au={nat['support_ip_auroc']:.3f} sp={nat['spearman_native_score_vs_dir_cos']:+.3f} knn={nat['knn_recall_at_32_ch0']:.3f} | "
            f"dW128={dw_s}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    print(f"SUPP_DONE in {time.perf_counter()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
