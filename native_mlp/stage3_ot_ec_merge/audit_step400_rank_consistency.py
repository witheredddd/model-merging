#!/usr/bin/env python3
"""Zero-cost rank-consistency audit (pure stdlib): step {0,10,...,800} vs step 1000 & official test_ds.

Reads `stage3_8task_k3072_sphere_ot_report.json` (11 completed 1,000-step runs:
Plain-KD, Hybrid-OT_3072, Sphere-Voronoi, S0_Bal, S6_resisc45, S1_cars, S4_eurosat,
S8_svhn, G4_C39, G1_C41, G4_C00) and computes Spearman rho & Kendall tau-b without
running any extra training.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _mean(xs: Sequence[float]) -> float:
    vals = [v for v in xs if not math.isnan(v)]
    return (sum(vals) / len(vals)) if vals else float("nan")


def _rankdata(a: Sequence[float]) -> List[float]:
    n = len(a)
    order = sorted(range(n), key=lambda i: a[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 3:
        return float("nan")
    rx = _rankdata(x)
    ry = _rankdata(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    dx = [v - mx for v in rx]
    dy = [v - my for v in ry]
    sx = sum(v * v for v in dx)
    sy = sum(v * v for v in dy)
    denom = math.sqrt(sx * sy)
    return (sum(a * b for a, b in zip(dx, dy)) / denom) if denom > 0.0 else float("nan")


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 3:
        return float("nan")
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0.0 and dy == 0.0:
                tx += 1
                ty += 1
            elif dx == 0.0:
                tx += 1
            elif dy == 0.0:
                ty += 1
            elif dx * dy > 0.0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return ((conc - disc) / denom) if denom > 0.0 else float("nan")


def _extract_runs(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    runs: Dict[str, Dict[str, Any]] = {}
    r = report["runs"]
    for k in ("Plain-KD", "Hybrid-OT-KD", "Sphere-Voronoi-KD", "Sphere-OT-KD"):
        if k in r:
            entry = r[k]
            runs[entry["id"]] = entry
    for grp in ("Multi-Pref-Sphere-OT-KD", "Sphere-OT-EC-KD"):
        if grp in r:
            for _label, entry in r[grp].items():
                runs[entry["id"]] = entry
    return runs


def _map_id_to_test_key(cid: str, official: Dict[str, Any]) -> Optional[str]:
    candidates = {
        "Plain-KD": ["final_Plain-KD_3072"],
        "Hybrid-OT_3072": ["final_Hybrid-OT-KD_3072"],
        "Sphere-Voronoi": ["final_Sphere-Voronoi_3072"],
        "S0_Bal": ["final_Sphere-OT_S0_3072"],
    }.get(cid, [f"final_{cid}_3072"])
    for k in candidates:
        if k in official:
            return k
    return None


def _compute_subset_stats(
    runs: Dict[str, Dict[str, Any]],
    subset_ids: List[str],
    tasks: List[str],
    official: Dict[str, Any],
) -> Dict[str, Any]:
    by_step: Dict[str, Dict[int, Dict[str, Dict[str, float]]]] = {}
    for cid in subset_ids:
        by_step[cid] = {int(c["step"]): c["val"] for c in runs[cid]["curve"] if "val" in c}

    eval_steps = sorted({st for cid in subset_ids for st in by_step[cid].keys() if st < 1000})
    out: Dict[str, Any] = {"n_models": len(subset_ids), "model_ids": subset_ids, "steps": {}}

    for st in eval_steps:
        valid = [cid for cid in subset_ids if st in by_step[cid] and 1000 in by_step[cid]]
        if len(valid) < 4:
            continue
        x_loss_m = [_mean([by_step[c][st][t]["kd_loss"] for t in tasks]) for c in valid]
        y_loss_m = [_mean([by_step[c][1000][t]["kd_loss"] for t in tasks]) for c in valid]
        x_acc_m = [_mean([by_step[c][st][t]["acc"] for t in tasks]) for c in valid]
        y_acc_m = [_mean([by_step[c][1000][t]["acc"] for t in tasks]) for c in valid]

        per_task_rho_loss: Dict[str, float] = {}
        per_task_rho_acc: Dict[str, float] = {}
        per_task_rho_test_kl: Dict[str, float] = {}
        per_task_rho_test_acc: Dict[str, float] = {}

        for t in tasks:
            xl = [float(by_step[c][st][t]["kd_loss"]) for c in valid]
            yl = [float(by_step[c][1000][t]["kd_loss"]) for c in valid]
            xa = [float(by_step[c][st][t]["acc"]) for c in valid]
            ya = [float(by_step[c][1000][t]["acc"]) for c in valid]
            per_task_rho_loss[t] = round(spearman_rho(xl, yl), 4)
            per_task_rho_acc[t] = round(spearman_rho(xa, ya), 4)

        test_valid = [(c, _map_id_to_test_key(c, official)) for c in valid]
        test_valid = [(c, tk) for c, tk in test_valid if tk is not None]
        test_stats: Dict[str, Any] = {}
        if len(test_valid) >= 4:
            xt_l = [_mean([by_step[c][st][t]["kd_loss"] for t in tasks]) for c, _ in test_valid]
            yt_kl = [_mean([official[tk][t]["kl_teacher_to_student"] for t in tasks]) for _, tk in test_valid]
            xt_a = [_mean([by_step[c][st][t]["acc"] for t in tasks]) for c, _ in test_valid]
            yt_a = [_mean([official[tk][t]["student_accuracy"] for t in tasks]) for _, tk in test_valid]
            for t in tasks:
                per_task_rho_test_kl[t] = round(
                    spearman_rho(
                        [float(by_step[c][st][t]["kd_loss"]) for c, _ in test_valid],
                        [float(official[tk][t]["kl_teacher_to_student"]) for _, tk in test_valid],
                    ),
                    4,
                )
                per_task_rho_test_acc[t] = round(
                    spearman_rho(
                        [float(by_step[c][st][t]["acc"]) for c, _ in test_valid],
                        [float(official[tk][t]["student_accuracy"]) for _, tk in test_valid],
                    ),
                    4,
                )
            test_stats = {
                "mean_loss_vs_test_kl_spearman": round(spearman_rho(xt_l, yt_kl), 4),
                "mean_loss_vs_test_kl_kendall": round(kendall_tau_b(xt_l, yt_kl), 4),
                "mean_acc_vs_test_acc_spearman": round(spearman_rho(xt_a, yt_a), 4),
                "mean_acc_vs_test_acc_kendall": round(kendall_tau_b(xt_a, yt_a), 4),
                "per_task_rho_test_kl_mean": round(_mean(list(per_task_rho_test_kl.values())), 4),
                "per_task_rho_test_acc_mean": round(_mean(list(per_task_rho_test_acc.values())), 4),
                "per_task_rho_test_kl": per_task_rho_test_kl,
                "per_task_rho_test_acc": per_task_rho_test_acc,
            }

        out["steps"][str(st)] = {
            "n_valid": len(valid),
            "val1000_mean_loss_spearman": round(spearman_rho(x_loss_m, y_loss_m), 4),
            "val1000_mean_loss_kendall": round(kendall_tau_b(x_loss_m, y_loss_m), 4),
            "val1000_mean_acc_spearman": round(spearman_rho(x_acc_m, y_acc_m), 4),
            "val1000_mean_acc_kendall": round(kendall_tau_b(x_acc_m, y_acc_m), 4),
            "val1000_per_task_loss_spearman_mean": round(_mean(list(per_task_rho_loss.values())), 4),
            "val1000_per_task_acc_spearman_mean": round(_mean(list(per_task_rho_acc.values())), 4),
            "val1000_per_task_loss_spearman": per_task_rho_loss,
            "val1000_per_task_acc_spearman": per_task_rho_acc,
            "official_test": test_stats,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("/Users/withereddd/.gemini/antigravity/scratch/model-merging/native_mlp/outputs/native_mlp/reports/stage3_8task_k3072_sphere_ot_report.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Users/withereddd/.gemini/antigravity/scratch/model-merging/native_mlp/outputs/native_mlp/reports/stage3_8task_step400_rank_audit.json"),
    )
    args = parser.parse_args()

    rep = json.loads(args.report.read_text(encoding="utf-8"))
    tasks = list(rep["tasks"])
    official = rep.get("official_test_ds", {})
    runs = _extract_runs(rep)
    all_ids = sorted(runs.keys())
    sp_ids = [cid for cid in all_ids if cid not in ("Plain-KD", "Hybrid-OT_3072")]

    audit = {
        "source_report": str(args.report),
        "tasks": tasks,
        "all_11_runs": _compute_subset_stats(runs, all_ids, tasks, official),
        "sphere_9_runs": _compute_subset_stats(runs, sp_ids, tasks, official),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    for sub_key in ("all_11_runs", "sphere_9_runs"):
        sub = audit[sub_key]
        print(f"\n=== {sub_key} (n={sub['n_models']}) ===")
        print(f"{'step':>5s} {'n':>2s} | {'L_rho':>7s} {'L_tau':>7s} {'ptL_rho':>7s} | {'A_rho':>7s} {'ptA_rho':>7s} | {'tKL_rho':>7s} {'tAcc_rho':>8s}")
        for st_s, d in sub["steps"].items():
            ot = d["official_test"]
            tkl = f"{ot['mean_loss_vs_test_kl_spearman']:+.4f}" if ot else "   n/a "
            ta = f"{ot['mean_acc_vs_test_acc_spearman']:+.4f}" if ot else "    n/a "
            print(
                f"{int(st_s):5d} {d['n_valid']:2d} | "
                f"{d['val1000_mean_loss_spearman']:+7.4f} {d['val1000_mean_loss_kendall']:+7.4f} {d['val1000_per_task_loss_spearman_mean']:+7.4f} | "
                f"{d['val1000_mean_acc_spearman']:+7.4f} {d['val1000_per_task_acc_spearman_mean']:+7.4f} | "
                f"{tkl:>7s} {ta:>8s}"
            )
    print(f"\n[SAVED] {args.out}")


if __name__ == "__main__":
    main()
