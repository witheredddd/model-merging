#!/usr/bin/env python3
"""Generate publication-grade 4-panel Pareto analysis figures for 8-task merging.

Supports:
  1. K=2,560 Hybrid-OT compression experiment (`--k2560`)
  2. K=3,072 v1 Two-Dictionary Sphere-OT experiment (`--k3072`)
  3. K=3,072 v2 Repaired Sphere-OT-v2 + Surrogate-Assisted 400-Step EC (`--v2`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


NAT_GROUP = ["cars", "dtd", "sun397"]
SDL_GROUP = ["mnist", "eurosat", "gtsrb", "resisc45", "svhn"]
SHORT = {
    "cars": "Cars",
    "mnist": "MNIST",
    "dtd": "DTD",
    "eurosat": "EuroSAT",
    "gtsrb": "GTSRB",
    "resisc45": "RESISC45",
    "sun397": "SUN397",
    "svhn": "SVHN",
}


def _norm_vec(val_dict: Dict[str, Dict[str, float]], tasks: List[str], ref_scale: List[float]) -> np.ndarray:
    return np.array([val_dict[t]["kd_loss"] / max(ref_scale[i], 1e-8) for i, t in enumerate(tasks)], dtype=np.float64)


def _tchebycheff(vec: np.ndarray, lam: np.ndarray, ideal: np.ndarray) -> float:
    return float(np.max(lam * np.maximum(vec - ideal, 0.0)))


def _pareto_2d_min(pts: List[Tuple[float, float, str]]) -> List[Tuple[float, float, str]]:
    nd: List[Tuple[float, float, str]] = []
    for i, (xi, yi, li) in enumerate(pts):
        dominated = False
        for j, (xj, yj, _) in enumerate(pts):
            if j != i and (xj <= xi and yj <= yi) and (xj < xi or yj < yi):
                dominated = True
                break
        if not dominated:
            nd.append((xi, yi, li))
    nd.sort(key=lambda p: (p[0], p[1]))
    return nd


def _group_mean_kl(res: Dict[str, Any], group: List[str]) -> float:
    return float(np.mean([res[t]["kl_teacher_to_student"] for t in group]))


def _group_mean_loss(val_dict: Dict[str, Dict[str, float]], tasks: List[str], ref_scale: List[float], group: List[str]) -> float:
    idx = [tasks.index(t) for t in group]
    return float(np.mean([val_dict[tasks[i]]["kd_loss"] / max(ref_scale[i], 1e-8) for i in idx]))


def _short_model_label(key: str) -> str:
    s = key
    for prefix in ("final_v2_", "final_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    for suffix in ("_k2560", "_k3072", "_3072"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    s = s.replace("Hybrid-OT-KD", "Hybrid-OT").replace("OT-KD_S0_Bal", "Hybrid-OT (S0)")
    s = s.replace("Sphere-OT_S0", "v1 SpOT (S0)").replace("Sphere-Voronoi", "v1 Voronoi")
    return s


def _compute_moead_init_vs_final(report: Dict[str, Any], val_key: str, seeds_key: str, arch_key: str, ref_key: str) -> Tuple[List[str], np.ndarray, np.ndarray, List[str], List[str]]:
    tasks = report["tasks"]
    ref = report[ref_key]
    ideal = np.array(report["final_ideal_point"], dtype=np.float64)
    dirs = report["moead_directions"]
    seeds = report[seeds_key]
    archive = report[arch_key]
    by_id = {r["id"]: r for r in archive}

    seed_vecs = [_norm_vec(s[val_key], tasks, ref) for s in seeds]
    inc_ids = report["moead_incumbents_final"]

    labels, init_vals, fin_vals, init_ids, fin_ids = [], [], [], [], []
    for d_idx, d_info in enumerate(dirs):
        lam = np.array(d_info["lambda"], dtype=np.float64)
        g_init, init_id = min(((_tchebycheff(v, lam, ideal), seeds[si]["id"]) for si, v in enumerate(seed_vecs)), key=lambda x: x[0])
        fin_id = inc_ids[d_idx]
        g_fin = _tchebycheff(_norm_vec(by_id[fin_id][val_key], tasks, ref), lam, ideal)
        did = d_info["id"]
        if "bal" in did.lower():
            lbl = "d0\nBal"
        else:
            tname = did.split("_", 1)[1] if "_" in did else did
            lbl = f"d{d_idx}\n{SHORT.get(tname, tname[:5])}"
        labels.append(lbl); init_vals.append(g_init); fin_vals.append(g_fin)
        init_ids.append(init_id); fin_ids.append(fin_id)
    return labels, np.array(init_vals), np.array(fin_vals), init_ids, fin_ids


def _deoverlap_annotations(ax, items: List[Tuple[float, float, str, str]], *, fontsize: float = 6.3, max_labels: int = 12) -> None:
    """Places clean, non-overlapping callouts with thin leader lines using cluster-aware vertical spacing."""
    if not items:
        return
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xr = max(xlim[1] - xlim[0], 1e-6)
    yr = max(ylim[1] - ylim[0], 1e-6)
    x_mid = 0.5 * (xlim[0] + xlim[1])

    # Split into left-side vs right-side clusters to prevent crossing leaders
    left_pts = sorted([p for p in items if p[0] <= x_mid], key=lambda p: p[1], reverse=True)
    right_pts = sorted([p for p in items if p[0] > x_mid], key=lambda p: p[1], reverse=True)

    for side, group in (("left", left_pts), ("right", right_pts)):
        if not group:
            continue
        show = group[:max_labels]
        # Desired vertical step in data coords
        min_dy = yr * 0.088
        n = len(show)
        # Anchor x inside plot margins
        if side == "left":
            xs_anchor = max(xlim[0] + 0.03 * xr, min(p[0] for p in show) + 0.055 * xr)
            ha = "left"
        else:
            xs_anchor = min(xlim[1] - 0.03 * xr, max(p[0] for p in show) - 0.055 * xr)
            ha = "right"

        # Initial target y values sorted descending, then push apart symmetrically inside [ylim0+0.06yr, ylim1-0.06yr]
        ys = [p[1] for p in show]
        # Center spread if tightly clustered
        span = max(ys[0] - ys[-1], 0.0)
        if span < min_dy * (n - 1):
            center = float(np.clip(np.mean(ys), ylim[0] + 0.5 * min_dy * n + 0.03 * yr, ylim[1] - 0.5 * min_dy * n - 0.03 * yr))
            ys_adj = [center + (0.5 * (n - 1) - i) * min_dy for i in range(n)]
        else:
            ys_adj = list(ys)
            for i in range(1, n):
                if ys_adj[i - 1] - ys_adj[i] < min_dy:
                    ys_adj[i] = ys_adj[i - 1] - min_dy
            # Pull back up if overflowing bottom
            lo_bound = ylim[0] + 0.05 * yr
            if ys_adj[-1] < lo_bound:
                shift = lo_bound - ys_adj[-1]
                ys_adj = [y + shift for y in ys_adj]

        for (px, py, lbl, clr), ty in zip(show, ys_adj):
            tx = xs_anchor
            ax.annotate(
                lbl,
                xy=(px, py),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=fontsize,
                color="#0f172a",
                arrowprops=dict(arrowstyle="-", color=clr, lw=0.6, alpha=0.55, shrinkA=1, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=6,
            )


def _plot_pareto_figure(
    report: Dict[str, Any],
    out_path: Path,
    title: str,
    subtitle: str,
    mode: str,  # "k2560" | "k3072_v1" | "k3072_v2"
) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
    })

    is_v2 = (mode == "k3072_v2")
    is_k3072 = mode in ("k3072_v1", "k3072_v2")
    seeds_key = "seeds_q400" if is_v2 else "seeds_q10"
    arch_key = "ec_archive_q400" if is_v2 else "ec_archive_q10"
    val_key = "val_400" if is_v2 else "val_10"
    ref_key = "ref_loss400_scale" if is_v2 else "ref_loss10_scale"
    mean_key = "mean_norm_L400" if is_v2 else "mean_norm_L10"
    q_lbl = "q=400" if is_v2 else "q=10"

    tasks = report["tasks"]
    ref = report[ref_key]
    seeds = report[seeds_key]
    archive = report[arch_key]
    seed_ids = {s["id"] for s in seeds}
    offspring = [r for r in archive if r["id"] not in seed_ids]
    official = report["official_test_ds"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.8), dpi=180)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.875, bottom=0.075, wspace=0.22, hspace=0.32)
    fig.suptitle(title, fontsize=13.8, fontweight="bold", y=0.962)
    fig.text(0.5, 0.922, subtitle, ha="center", va="center", fontsize=9.8, color="#475569")

    # ---------------- Panel (a): Short/Mid-Budget 2D Group Trade-off ----------------
    ax = axes[0, 0]
    seed_pts = [(_group_mean_loss(s[val_key], tasks, ref, NAT_GROUP), _group_mean_loss(s[val_key], tasks, ref, SDL_GROUP), s["id"]) for s in seeds]
    off_pts = [(_group_mean_loss(r[val_key], tasks, ref, NAT_GROUP), _group_mean_loss(r[val_key], tasks, ref, SDL_GROUP), r["id"]) for r in offspring]

    s_lbl = (f"Initial Sphere-OT-v2 seeds ({len(seeds)})" if is_v2 else (f"Initial Sphere-OT seeds ({len(seeds)})" if is_k3072 else f"Initial Hybrid-OT seeds ({len(seeds)})"))
    ax.scatter([p[0] for p in seed_pts], [p[1] for p in seed_pts], s=58, c="#2563eb", marker="o", alpha=0.85,
               edgecolors="white", linewidths=0.7, label=s_lbl, zorder=3)
    ax.scatter([p[0] for p in off_pts], [p[1] for p in off_pts], s=74, c="#ea580c", marker="^", alpha=0.92,
               edgecolors="white", linewidths=0.7, label=f"EC evolved offspring ({len(offspring)}, real {q_lbl})", zorder=4)

    all_q = seed_pts + off_pts
    nd2d = _pareto_2d_min(all_q)
    if nd2d:
        ax.plot([p[0] for p in nd2d], [p[1] for p in nd2d], "--", color="#dc2626", lw=1.3, alpha=0.8,
                label="2D group Pareto front", zorder=2)
        for px, py, _ in nd2d:
            ax.scatter([px], [py], s=112, facecolors="none", edgecolors="#dc2626", linewidths=1.2, zorder=5)

    # Extra margins so annotations never clip
    xs_a = [p[0] for p in all_q]; ys_a = [p[1] for p in all_q]
    pad_x = max((max(xs_a) - min(xs_a)) * 0.14, 0.002)
    pad_y = max((max(ys_a) - min(ys_a)) * 0.16, 0.002)
    ax.set_xlim(min(xs_a) - pad_x, max(xs_a) + pad_x)
    ax.set_ylim(min(ys_a) - pad_y, max(ys_a) + pad_y)

    ann_ids = {p[2] for p in nd2d} | {"S0_Bal", "S00_Bal"}
    if offspring:
        ann_ids.add(min(offspring, key=lambda r: r[mean_key])["id"])
    ann_items = [(px, py, pid, "#dc2626" if pid in {p[2] for p in nd2d} else "#64748b") for px, py, pid in all_q if pid in ann_ids]
    _deoverlap_annotations(ax, ann_items, fontsize=6.6, max_labels=10)

    if mode == "k3072_v1":
        if report.get("voronoi_q10"):
            vq = report["voronoi_q10"]
            vx = _group_mean_loss(vq["val_10"], tasks, ref, NAT_GROUP)
            vy = _group_mean_loss(vq["val_10"], tasks, ref, SDL_GROUP)
            ax.scatter([vx], [vy], s=78, c="#64748b", marker="s", edgecolors="white", linewidths=0.7, label="Sphere-Voronoi (τ=0)", zorder=3)
        if report.get("hybrid_ot_q10"):
            hq = report["hybrid_ot_q10"]
            hx = _group_mean_loss(hq["val_10"], tasks, ref, NAT_GROUP)
            hy = _group_mean_loss(hq["val_10"], tasks, ref, SDL_GROUP)
            ax.text(0.97, 0.04, f"Off-scale ref: Hybrid-OT_3072 (q=10)\nNat={hx:.3f}, SDL={hy:.3f}, mean={hq['mean_norm_L10']:.3f}",
                    transform=ax.transAxes, fontsize=6.8, va="bottom", ha="right", color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#10b981", lw=0.9))

    ax.set_title(f"(a) {q_lbl} 2D Group Trade-off (Lower Is Better)")
    ax.set_xlabel("Natural / Scene / Texture Norm. KD Loss\n(Cars, DTD, SUN397)")
    ax.set_ylabel("Sign / Digit / Landcover Norm. KD Loss\n(MNIST, EuroSAT, GTSRB, RESISC45, SVHN)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ---------------- Panel (b): MOEA/D 9-Direction Tchebycheff ----------------
    ax = axes[0, 1]
    d_labels, g_init, g_fin, init_ids, fin_ids = _compute_moead_init_vs_final(report, val_key, seeds_key, arch_key, ref_key)
    x_idx = np.arange(len(d_labels))
    w = 0.36
    ax.bar(x_idx - w / 2, g_init, width=w, color="#93c5fd", edgecolor="#2563eb", linewidth=0.7, label=f"Best Initial Seed ({q_lbl})")
    ax.bar(x_idx + w / 2, g_fin, width=w, color="#f97316", edgecolor="#c2410c", linewidth=0.7, label=f"Final MOEA/D Incumbent ({q_lbl})")

    improved_cnt = 0
    for i in range(len(x_idx)):
        if fin_ids[i] != init_ids[i] and g_fin[i] < g_init[i] - 1e-9:
            improved_cnt += 1
            pct = (g_fin[i] - g_init[i]) / max(g_init[i], 1e-9) * 100.0
            ax.annotate(f"★\n{pct:+.1f}%", (x_idx[i] + w / 2, g_fin[i]), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.4, color="#9a3412", fontweight="bold")
        elif fin_ids[i] != init_ids[i]:
            ax.annotate("★", (x_idx[i] + w / 2, g_fin[i]), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.0, color="#9a3412")

    ax.set_xticks(x_idx)
    ax.set_xticklabels(d_labels, fontsize=7.6)
    ax.set_ylim(0, float(max(np.max(g_init), np.max(g_fin))) * 1.26)
    ax.set_title(f"(b) MOEA/D 9-Direction Tchebycheff Loss ({improved_cnt}/9 Improved by EC)")
    ax.set_ylabel("Weighted Tchebycheff Distance $g_{tch}$ (Lower Better)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ---------------- Panel (c): Post-1,000 Official test_ds 2D KL Trade-off ----------------
    ax = axes[1, 0]
    skip_prefixes = ("teacher_", "base_clip", "weight_avg", "plain_kd_k", "ot_seed_", "voronoi_0step", "hybrid_ot_0step", "sphere_ot_0step", "v1ref_", "raw_D_S0")
    final_models = [
        (k, v) for k, v in official.items()
        if "accuracy" not in v and not any(k.startswith(p) for p in skip_prefixes) and "0step" not in k.lower()
    ]
    pts_c = [(_group_mean_kl(v, NAT_GROUP), _group_mean_kl(v, SDL_GROUP), k, float(np.mean([v[t]["student_accuracy"] for t in tasks])) * 100.0) for k, v in final_models]

    def _style_for_key(k: str) -> Tuple[str, str, str, int]:
        kl = k.lower()
        if "plain" in kl:
            return ("#475569", "D", "Plain-KD", 88)
        if "hybrid" in kl or (mode == "k2560" and "ot-kd_s0" in kl):
            return ("#059669", "P", "Hybrid-OT-KD (param_ref)", 110)
        if "voronoi" in kl:
            return ("#64748b", "s", "v1 Voronoi (τ=0)", 72)
        if is_v2 and "final_v2_" in kl:
            base_id = k.replace("final_v2_", "").replace("_3072", "")
            if base_id.startswith("G"):
                return ("#ea580c", "^", "Sphere-OT-EC-v2 (0% param_ref)", 92)
            if base_id == "S00_Bal":
                return ("#7c3aed", "*", "Sphere-OT-v2 (S00_Bal)", 135)
            return ("#2563eb", "o", "MP-Sphere-OT-v2", 78)
        if mode == "k3072_v1":
            if any(tag in kl for tag in ("g1_", "g4_")):
                return ("#ea580c", "^", "v1 Sphere-OT-EC", 80)
            if "s0_" in kl:
                return ("#7c3aed", "*", "v1 Sphere-OT (S0)", 118)
            return ("#2563eb", "o", "v1 MP-Sphere-OT", 72)
        if mode == "k2560":
            if any(tag in kl for tag in ("g2_", "g3_", "g4_")):
                return ("#ea580c", "^", "Hybrid-OT-EC-KD", 82)
            return ("#2563eb", "o", "MP-Hybrid-OT", 72)
        return ("#94a3b8", "s", "v1 Ref", 68)

    seen_leg = set()
    for x, y, k, _acc in pts_c:
        clr, mrk, grp, sz = _style_for_key(k)
        ax.scatter([x], [y], s=sz, c=clr, marker=mrk, edgecolors="white", linewidths=0.7, label=(grp if grp not in seen_leg else None), zorder=4)
        seen_leg.add(grp)

    nd_c = _pareto_2d_min([(p[0], p[1], p[2]) for p in pts_c])
    if len(nd_c) >= 2:
        ax.plot([p[0] for p in nd_c], [p[1] for p in nd_c], "--", color="#dc2626", lw=1.25, alpha=0.8, label="Official test 2D Pareto front", zorder=3)

    xs_c = [p[0] for p in pts_c]; ys_c = [p[1] for p in pts_c]
    px_c = max((max(xs_c) - min(xs_c)) * 0.16, 0.01)
    py_c = max((max(ys_c) - min(ys_c)) * 0.22, 0.008)
    ax.set_xlim(min(xs_c) - px_c, max(xs_c) + px_c)
    ax.set_ylim(min(ys_c) - py_c, max(ys_c) + py_c)

    ann_c = [(x, y, f"{_short_model_label(k)} ({m_acc:.2f}%)", _style_for_key(k)[0]) for x, y, k, m_acc in sorted(pts_c, key=lambda p: -p[3])]
    _deoverlap_annotations(ax, ann_c, fontsize=6.3, max_labels=10)

    ax.set_title("(c) Post-1,000 Official test_ds (90,133 imgs) 2D KL Trade-off")
    ax.set_xlabel("Natural / Scene / Texture Mean Test KL\n(Cars, DTD, SUN397)")
    ax.set_ylabel("Sign / Digit / Landcover Mean Test KL\n(MNIST, EuroSAT, GTSRB, RESISC45, SVHN)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)

    # ---------------- Panel (d): Per-Task Official test_ds Accuracy Gap vs. Teachers ----------------
    ax = axes[1, 1]
    t_accs = np.array([official[f"teacher_{t}"]["accuracy"] * 100.0 for t in tasks])
    x_t = np.arange(len(tasks))

    def _find_key(pred) -> Optional[str]:
        for k, _ in final_models:
            if pred(k):
                return k
        return None

    picked: List[Tuple[str, str, str, str]] = []
    kp = _find_key(lambda k: "plain" in k.lower())
    if kp: picked.append((kp, "Plain-KD", "#475569", "D"))
    if is_v2:
        kh = _find_key(lambda k: "hybrid" in k.lower())
        if kh: picked.append((kh, "Hybrid-OT-KD (param_ref)", "#059669", "P"))
        kv1 = _find_key(lambda k: "final_sphere-ot_s0" in k.lower())
        if kv1: picked.append((kv1, "v1 Sphere-OT (S0)", "#94a3b8", "s"))
        kv2_s0 = _find_key(lambda k: k == "final_v2_S00_Bal_3072")
        if kv2_s0: picked.append((kv2_s0, "Sphere-OT-v2 (S00_Bal)", "#7c3aed", "*"))
        ot_c = [(k, np.mean([v[t]["student_accuracy"] for t in tasks])) for k, v in final_models if k.startswith("final_v2_") and not k.replace("final_v2_", "").startswith("G")]
        if ot_c:
            b_ot = max(ot_c, key=lambda p: p[1])[0]
            if b_ot != kv2_s0:
                picked.append((b_ot, f"Best MP-SpOT-v2 ({_short_model_label(b_ot)})", "#2563eb", "o"))
        ec_c = [(k, np.mean([v[t]["student_accuracy"] for t in tasks])) for k, v in final_models if k.startswith("final_v2_G")]
        if ec_c:
            b_ec = max(ec_c, key=lambda p: p[1])[0]
            picked.append((b_ec, f"Best SpOT-EC-v2 ({_short_model_label(b_ec)})", "#ea580c", "^"))
    elif mode == "k3072_v1":
        kh = _find_key(lambda k: "hybrid" in k.lower())
        if kh: picked.append((kh, "Hybrid-OT-KD (param_ref)", "#059669", "P"))
        kv = _find_key(lambda k: "voronoi" in k.lower())
        if kv: picked.append((kv, "v1 Voronoi (τ=0)", "#64748b", "s"))
        mo_c = [(k, np.mean([v[t]["student_accuracy"] for t in tasks])) for k, v in final_models if any(tag in k.lower() for tag in ("s1_", "s4_", "s6_", "s8_"))]
        if mo_c:
            bm = max(mo_c, key=lambda p: p[1])[0]
            picked.append((bm, f"Best MP-Sphere-OT ({_short_model_label(bm)})", "#2563eb", "o"))
        ec_c = [(k, np.mean([v[t]["student_accuracy"] for t in tasks])) for k, v in final_models if any(tag in k.lower() for tag in ("g1_", "g4_"))]
        if ec_c:
            be = max(ec_c, key=lambda p: p[1])[0]
            picked.append((be, f"Best Sphere-OT-EC ({_short_model_label(be)})", "#ea580c", "^"))
    else:
        ks = _find_key(lambda k: "ot-kd_s0" in k.lower())
        if ks: picked.append((ks, "Hybrid-OT (S0_Bal)", "#059669", "P"))
        mo_c = [(k, np.mean([v[t]["student_accuracy"] for t in tasks])) for k, v in final_models if any(tag in k.lower() for tag in ("s2_", "s5_", "s6_"))]
        if mo_c:
            bm = max(mo_c, key=lambda p: p[1])[0]
            picked.append((bm, f"Best MP-Hybrid-OT ({_short_model_label(bm)})", "#2563eb", "o"))
        ec_c = [(k, np.mean([v[t]["student_accuracy"] for t in tasks])) for k, v in final_models if any(tag in k.lower() for tag in ("g2_", "g3_", "g4_"))]
        if ec_c:
            be = max(ec_c, key=lambda p: p[1])[0]
            picked.append((be, f"Best Hybrid-OT-EC ({_short_model_label(be)})", "#ea580c", "^"))

    ax.axhline(0.0, color="#0f172a", lw=0.9, alpha=0.5, label="Individual Teacher (0.0 pp)")
    kd_mins = []
    for key, lbl, clr, mrk in picked:
        s_accs = np.array([official[key][t]["student_accuracy"] * 100.0 for t in tasks])
        diffs = s_accs - t_accs
        kd_mins.extend(diffs.tolist())
        ax.plot(x_t, diffs, "-", color=clr, marker=mrk, ms=5.8, lw=1.7, label=f"{lbl} ({float(np.mean(s_accs)):.2f}%)", alpha=0.92, zorder=4)

    ax.set_xticks(x_t)
    ax.set_xticklabels([f"{SHORT.get(t, t)}\n({t_accs[i]:.1f}%)" for i, t in enumerate(tasks)], fontsize=7.6)
    ax.set_ylabel("Accuracy Gap vs. Own Teacher (pp)")
    ax.set_title("(d) Per-Task Official test_ds Accuracy Gap vs. 8 Teachers")
    if kd_mins:
        ax.set_ylim(max(min(kd_mins) - 1.8, -16.0), 1.6)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k2560", type=Path, default=None)
    parser.add_argument("--k2560-out", type=Path, default=None)
    parser.add_argument("--k3072", type=Path, default=None)
    parser.add_argument("--k3072-out", type=Path, default=None)
    parser.add_argument("--v2", type=Path, default=None)
    parser.add_argument("--v2-out", type=Path, default=None)
    args = parser.parse_args()

    if args.k2560 is not None:
        rep = json.loads(args.k2560.read_text(encoding="utf-8"))
        out = args.k2560_out or (args.k2560.parent / "stage3_8task_k2560_pareto_front.png")
        _plot_pareto_figure(
            rep, out,
            title="8-Task Merging (K=2,560 Compression): Hybrid-OT-KD & Hybrid-OT-EC-KD Pareto Analysis",
            subtitle="97.45% of initial compression (271,725→36,864) came from parameter-cosine pre-reduction before spherical OT. Official test_ds = 90,133 imgs.",
            mode="k2560",
        )

    if args.k3072 is not None:
        rep = json.loads(args.k3072.read_text(encoding="utf-8"))
        out = args.k3072_out or (args.k3072.parent / "stage3_8task_k3072_pareto_front.png")
        _plot_pareto_figure(
            rep, out,
            title="8-Task Merging (K=3,072 v1 Two-Dictionary): Pure Sphere-OT & Sphere-OT-EC Pareto Analysis",
            subtitle="Zero param_ref in Sphere-OT (v1 had ~320 empty slots, 47x load hubness, 41.0% 0-step init). Official test_ds = 90,133 imgs.",
            mode="k3072_v1",
        )

    if args.v2 is not None:
        rep = json.loads(args.v2.read_text(encoding="utf-8"))
        out = args.v2_out or (args.v2.parent / "stage3_8task_k3072_v2_ec400_pareto_front.png")
        _plot_pareto_figure(
            rep, out,
            title="8-Task Merging (K=3,072 v2): Repaired Pure Sphere-OT-v2 + Surrogate 400-Step EC",
            subtitle="0% param_ref · Layer-local z^{S,0} · Balanced Sinkhorn (top-4, 0 empty) · Joint Cholesky init · 2,000 screened → 32×400-step real KD.",
            mode="k3072_v2",
        )


if __name__ == "__main__":
    main()
