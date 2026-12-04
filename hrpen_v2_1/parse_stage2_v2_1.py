import json
import os

BASE = r"C:\Users\unski\.gemini\antigravity\brain\2e3c1245-f0ae-4fdb-b1eb-44567b65feef\scratch\hrpen_v2_1\results"
MODELS = ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_1pt", "joint4_v21_lor_nocontrast"]
TASKS = ["DTD", "MNIST", "SVHN", "EuroSAT"]

with open(os.path.join(BASE, "stage2_v21_analysis.json"), encoding="utf-8") as f:
    ana = json.load(f)

run_jsons = {}
for m in MODELS:
    with open(os.path.join(BASE, f"{m}.json"), encoding="utf-8") as f:
        run_jsons[m] = json.load(f)

zs = ana["joint4_v21_lor"]["geom_hierarchy"]["single_point_activation"]["zero_shot_eval"]
print("=== ZERO SHOT EVAL ===")
print({t: zs[t] for t in TASKS}, "mean=", round(sum(zs[t]["acc"] for t in TASKS)/4, 2))

for m in MODELS:
    d = ana[m]
    rj = run_jsons[m]
    print(f"\n==================== {m} ====================")
    fe = d["final_fp32_eval"]
    mean_acc = round(sum(fe[t]["acc"] for t in TASKS) / 4.0, 2)
    mean_ce = round(sum(fe[t]["ce"] for t in TASKS) / 4.0, 4)
    print(f"Final FP32: mean={mean_acc}% (CE {mean_ce}) | " + " ".join(f"{t}={fe[t]['acc']:.2f}%({fe[t]['ce']:.4f})" for t in TASKS))
    print(f"best_mean_acc={d['best_mean_acc']}, elapsed={d['elapsed_sec']}s, peak_vram={d['peak_vram_gb']}GB")

    print("Eval trajectory:")
    for eh in rj.get("eval_history", []):
        st = eh["step"]
        ev = eh["tasks"]
        ma = round(sum(ev[t]["acc"] for t in TASKS)/4.0, 2)
        print(f"  step {st}: mean={ma}% | " + " ".join(f"{t}:{ev[t]['acc']:.2f}%" for t in TASKS))

    print("Depth ablation:")
    for sk in ["S=1", "S=2", "S=3"]:
        ma = round(sum(d["depth_ablation"][sk][t]["acc"] for t in TASKS)/4.0, 2)
        print(f"  {sk}: mean={ma}% | " + " ".join(f"{t}:{d['depth_ablation'][sk][t]['acc']:.2f}%" for t in TASKS))

    print("Effective coverage:", d["effective_coverage"])
    print("Intra response sim:", d["intra_response_sim"])

    gh = d["geom_hierarchy"]
    upg = gh["unified_point_geometry"]
    print(f"Geom dists: within={upg['within_task_dist_mean']}, between={upg['between_task_dist_mean']}, ratio={upg['between_over_within_ratio']}")
    print("Point labels:", upg["labels"])
    print("Point radii :", upg["radii"])
    print("Point alphas:", upg["alphas"])
    print("Gromov delta:", gh["gromov_delta"])

    alh = gh["anchor_layer_hierarchy"]
    print("Anchor layer radii R (mean/std/p10/p50/p90):", {k: v for k, v in alh["per_layer_radii_R"].items()})
    print("Anchor layer radii W (mean/std/p10/p50/p90):", {k: v for k, v in alh["per_layer_radii_W"].items()})
    print("Point layer abs(c) profiles:")
    for lbl, prof in zip(upg["labels"], alh["point_layer_abs_c_profile"]):
        print(f"  {lbl:12s}: {prof}")

    print("Within LOO:", {t: [(x["point"], x["delta_acc"], x["delta_ce"]) for x in d["within_task_loo"].get(t, [])] for t in TASKS} if d["within_task_loo"] else None)
    print("Joint Cross LOO (delta_acc by removed point):")
    for t in TASKS:
        print(f"  target {t:7s}: " + " ".join(f"{x['removed']}:{x['delta_acc']:+.2f}" for x in d["joint_cross_task_loo"][t]))

    spa = gh["single_point_activation"]
    print("Radius correlations:", spa["radius_correlations"])
    print("Single-point activation (delta_acc vs ZS):")
    for pt in spa["per_point"]:
        td = " ".join(f"{t}:{pt['tasks'][t]['delta_acc_vs_zs']:+.2f}" for t in TASKS)
        print(f"  {pt['label']:12s} r={pt['radius']:.3f} a={pt['alpha']:.3f} Ceff_k={pt['Ceff_k_joint']:.3f} Ceff_c={pt['Ceff_abs_c']:.3f} spec={pt['pt_specificity_index']:.3f} help={pt['pt_helpful_tasks']} harm={pt['pt_harmful_tasks']} early={pt['pt_early_layer_frac']:.3f} | {td}")

    print("Alignment matrices (4x4):")
    for mat_k in ["rf_weighted_iou", "rf_weighted_cos", "cR_cos", "cW_cos", "hS_cos", "dw_cos", "func_psi_cos", "flow_R_cos"]:
        print(f"  {mat_k}: {d[mat_k]}")

    print("Pair summary all 6:")
    for pkey, pv in gh["pair_summary_all6"].items():
        print(f"  {pkey:13s}: {pv}")
    print("rf_overlap_vs_nonadd_corr:", d["rf_overlap_vs_nonadd_corr"])

    print("EC 4pt:")
    for stag in ["scale1.0", "scale0.5"]:
        e4 = d["ec_4pt"][stag]
        print(f"  {stag}: mean={e4['mean_4task_acc']}%, na={e4['rel_nonadditivity']} | " + " ".join(f"{t}:{e4['tasks'][t]['acc']:.2f}%" for t in TASKS))

    if d["point_substitution"]:
        print("Point substitution:", d["point_substitution"])
    if d["geodesic_perturbation"]:
        print("Geodesic perturbation:", d["geodesic_perturbation"])
    if d["svhn_causal"]:
        print("SVHN causal segs:", d["svhn_causal"]["segments"])
        print("SVHN causal single:", {k: v["delta_acc"] for k, v in d["svhn_causal"]["single_block_restore"].items()})
    if d["svhn_probes"]:
        print("SVHN probes CLS:", {k: v["acc"] for k, v in d["svhn_probes"]["cls"].items()})
        print("SVHN probes Patch:", {k: v["acc"] for k, v in d["svhn_probes"]["mean_patch"].items()})
        print("SVHN probes final_512:", d["svhn_probes"]["final_512"])
