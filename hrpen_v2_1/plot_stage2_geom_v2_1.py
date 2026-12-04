import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

BASE_RES = r"C:\Users\unski\.gemini\antigravity\brain\2e3c1245-f0ae-4fdb-b1eb-44567b65feef\scratch\hrpen_v2_1\results"
OUT_DIR = r"C:\Users\unski\.gemini\antigravity\brain\2e3c1245-f0ae-4fdb-b1eb-44567b65feef\figs"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

with open(os.path.join(BASE_RES, "stage2_v21_analysis.json"), encoding="utf-8") as f:
    ana = json.load(f)

TASKS = ["DTD", "MNIST", "SVHN", "EuroSAT"]
TASK_COLORS = {"DTD": "#d62728", "MNIST": "#1f77b4", "SVHN": "#2ca02c", "EuroSAT": "#9467bd"}
MODEL_LABELS = {
    "joint4_v21_lor": "Lorentz Full",
    "joint4_v21_euc": "Euclidean Full",
    "joint4_v21_lor_1pt": "Lorentz 1pt",
    "joint4_v21_lor_nocontrast": "Lorentz NoContrast",
}
MODEL_COLORS = {
    "joint4_v21_lor": "#1f77b4",
    "joint4_v21_euc": "#ff7f0e",
    "joint4_v21_lor_1pt": "#2ca02c",
    "joint4_v21_lor_nocontrast": "#9467bd",
}
PAIRS = ["DTD+MNIST", "DTD+SVHN", "DTD+EuroSAT", "MNIST+SVHN", "MNIST+EuroSAT", "SVHN+EuroSAT"]


def pca_2d_angles(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ Vt[:2].T
    return np.arctan2(proj[:, 1], proj[:, 0])


# ============================================================
# Figure 1: Unified Manifold Hierarchy + Radius Stratification + Gromov Delta
# ============================================================
def make_fig1():
    fig = plt.figure(figsize=(17.5, 10.2), dpi=180)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.95], hspace=0.33, wspace=0.25)

    proj_models = [
        ("joint4_v21_lor", "Lorentz Full (Poincare Disk, exact r)"),
        ("joint4_v21_lor_nocontrast", "Lorentz NoContrast (Poincare Disk, exact r)"),
        ("joint4_v21_euc", "Euclidean Full (Polar PCA, exact r)"),
    ]
    blk_cmap = plt.cm.viridis

    for col, (mkey, title) in enumerate(proj_models):
        ax = fig.add_subplot(gs[0, col])
        gh = ana[mkey]["geom_hierarchy"]
        anc = gh["anchor_layer_hierarchy"]["anchor_sample_for_plot"]
        upg = gh["unified_point_geometry"]

        v_anc = np.array(anc["v_tangent_mean"], dtype=float)
        r_anc = np.array(anc["radii"], dtype=float)
        blk_ids = np.array(anc["block_ids"], dtype=int)

        v_pts = np.array(upg["v_tangent"], dtype=float)
        r_pts = np.array(upg["radii"], dtype=float)
        labels = upg["labels"]

        X_all = np.vstack([v_anc, v_pts])
        angles = pca_2d_angles(X_all)
        ang_anc = angles[: len(v_anc)]
        ang_pts = angles[len(v_anc) :]

        is_lor = mkey != "joint4_v21_euc"
        rad_anc_plot = np.tanh(0.5 * r_anc) if is_lor else r_anc
        rad_pts_plot = np.tanh(0.5 * r_pts) if is_lor else r_pts

        # Reference circles
        if is_lor:
            ax.add_patch(Circle((0, 0), 1.0, fill=False, color="#222222", lw=1.3, ls="-"))
            for r_ref in [0.5, 1.0, 1.5, 2.0]:
                rr = np.tanh(0.5 * r_ref)
                ax.add_patch(Circle((0, 0), rr, fill=False, color="#cccccc", lw=0.7, ls="--"))
                ax.text(rr * 0.72, rr * 0.72, f"r={r_ref:.1f}", fontsize=7, color="#666666")
            lim = 1.04
        else:
            for r_ref in [0.5, 1.0, 1.5]:
                ax.add_patch(Circle((0, 0), r_ref, fill=False, color="#cccccc", lw=0.7, ls="--"))
                ax.text(r_ref * 0.72, r_ref * 0.72, f"r={r_ref:.1f}", fontsize=7, color="#666666")
            lim = 1.85

        sc = ax.scatter(
            rad_anc_plot * np.cos(ang_anc),
            rad_anc_plot * np.sin(ang_anc),
            c=blk_ids, cmap=blk_cmap, vmin=5, vmax=12, s=16, alpha=0.45, edgecolors="none"
        )
        if col == 2:
            cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.03)
            cb.set_label("ViT Block (B5-B12)")
            cb.set_ticks(list(range(5, 13)))

        for k_i, lbl in enumerate(labels):
            tname, ptag = lbl.split("_")
            x = rad_pts_plot[k_i] * np.cos(ang_pts[k_i])
            y = rad_pts_plot[k_i] * np.sin(ang_pts[k_i])
            ax.scatter([x], [y], color=TASK_COLORS[tname], s=90, edgecolors="black", linewidths=0.9, zorder=5)
            ax.text(x + 0.02 * lim, y + 0.02 * lim, f"{tname[:2]}{ptag}", fontsize=7.5, fontweight="bold", color=TASK_COLORS[tname], zorder=6)

        ax.scatter([0], [0], color="black", marker="+", s=80, zorder=7)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("PCA Dim-1 (Exact Radial Polar)")
        ax.set_ylabel("PCA Dim-2 (Exact Radial Polar)")

    # Legend for tasks on top-left
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TASK_COLORS[t], markeredgecolor="black", markersize=8, label=t) for t in TASKS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=True, title="Capability Constellation Points (4 Tasks x 4 Points)")

    # (d) Radius vs Ceff_k_joint
    ax_d = fig.add_subplot(gs[1, 0])
    for mkey in ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_nocontrast", "joint4_v21_lor_1pt"]:
        spa = ana[mkey]["geom_hierarchy"]["single_point_activation"]
        pts = spa["per_point"]
        xs = np.array([p["radius"] for p in pts])
        ys = np.array([p["Ceff_k_joint"] for p in pts])
        corr = spa["radius_correlations"]["r_vs_Ceff_k_joint"]
        marker = "D" if "1pt" in mkey else ("s" if "euc" in mkey else ("^" if "nocontrast" in mkey else "o"))
        ax_d.scatter(xs, ys, color=MODEL_COLORS[mkey], marker=marker, s=46, alpha=0.85, label=f"{MODEL_LABELS[mkey]} (r={corr:+.2f})")
        if len(xs) >= 2:
            m_fit, b_fit = np.polyfit(xs, ys, 1)
            xline = np.linspace(xs.min(), xs.max(), 20)
            ax_d.plot(xline, m_fit * xline + b_fit, color=MODEL_COLORS[mkey], lw=1.4, alpha=0.75)
    ax_d.set_title("(d) Point Radius vs Continuous Coverage C_eff(k)")
    ax_d.set_xlabel("Capability Point Radius r(z)")
    ax_d.set_ylabel("Effective Coverage C_eff(k_joint)")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="lower left", fontsize=7.5)

    # (e) Radius vs Early-Layer Fraction (B5-B8)
    ax_e = fig.add_subplot(gs[1, 1])
    for mkey in ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_nocontrast", "joint4_v21_lor_1pt"]:
        spa = ana[mkey]["geom_hierarchy"]["single_point_activation"]
        pts = spa["per_point"]
        xs = np.array([p["radius"] for p in pts])
        ys = np.array([p["pt_early_layer_frac"] for p in pts])
        corr = spa["radius_correlations"]["r_vs_early_layer_frac"]
        marker = "D" if "1pt" in mkey else ("s" if "euc" in mkey else ("^" if "nocontrast" in mkey else "o"))
        ax_e.scatter(xs, ys, color=MODEL_COLORS[mkey], marker=marker, s=46, alpha=0.85, label=f"{MODEL_LABELS[mkey]} (r={corr:+.2f})")
        if len(xs) >= 2:
            m_fit, b_fit = np.polyfit(xs, ys, 1)
            xline = np.linspace(xs.min(), xs.max(), 20)
            ax_e.plot(xline, m_fit * xline + b_fit, color=MODEL_COLORS[mkey], lw=1.4, alpha=0.75)
    ax_e.set_title("(e) Point Radius vs Early-Layer (B5-B8) Mass Fraction")
    ax_e.set_xlabel("Capability Point Radius r(z)")
    ax_e.set_ylabel("B5-B8 |c| Mass Fraction")
    ax_e.grid(True, alpha=0.25)
    ax_e.legend(loc="lower left", fontsize=7.5)

    # (f) Gromov delta-hyperbolicity comparison
    ax_f = fig.add_subplot(gs[1, 2])
    mkeys = ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_nocontrast", "joint4_v21_lor_1pt"]
    x_pos = np.arange(len(mkeys))
    w = 0.25
    pts_p95 = [ana[m]["geom_hierarchy"]["gromov_delta"]["points_only"]["delta_rel_p95"] for m in mkeys]
    comb_p95 = [ana[m]["geom_hierarchy"]["gromov_delta"]["points_plus_anchors"]["delta_rel_p95"] for m in mkeys]
    comb_max = [ana[m]["geom_hierarchy"]["gromov_delta"]["points_plus_anchors"]["delta_rel_max"] for m in mkeys]

    b1 = ax_f.bar(x_pos - w, pts_p95, width=w, color="#4c72b0", label="Points Only (rel p95)")
    b2 = ax_f.bar(x_pos, comb_p95, width=w, color="#55a868", label="Pts+64 Anchors (rel p95)")
    b3 = ax_f.bar(x_pos + w, comb_max, width=w, color="#c44e52", label="Pts+64 Anchors (rel max)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_f.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    ax_f.set_xticks(x_pos)
    ax_f.set_xticklabels([MODEL_LABELS[m].replace(" ", "\n") for m in mkeys])
    ax_f.set_ylim(0, 0.44)
    ax_f.set_ylabel("Normalized Gromov delta (lower = more tree-like)")
    ax_f.set_title("(f) Gromov delta-Hyperbolicity Across Geometries")
    ax_f.grid(True, axis="y", alpha=0.25)
    ax_f.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("Figure 1: Unified Manifold Radial Stratification & Tree-Like Hierarchy (Stage 2)", fontsize=13.5, fontweight="bold", y=0.945)
    fig.savefig(os.path.join(OUT_DIR, "fig1_unified_manifold_hierarchy.png"), bbox_inches="tight", dpi=180)
    plt.close(fig)


# ============================================================
# Figure 2: 16x16 Point Topology & B5-B12 Layer Activation Profiles
# ============================================================
def make_fig2():
    fig = plt.figure(figsize=(18, 13.5), dpi=180)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.05], hspace=0.40, wspace=0.28)
    m3 = ["joint4_v21_lor", "joint4_v21_lor_nocontrast", "joint4_v21_euc"]

    for col, mkey in enumerate(m3):
        upg = ana[mkey]["geom_hierarchy"]["unified_point_geometry"]
        lbls = [l.replace("EuroSAT", "Eur") for l in upg["labels"]]
        D = np.array(upg["geod_dist_mat"])
        C = np.array(upg["c_cos_mat"])

        ax_d = fig.add_subplot(gs[0, col])
        im1 = ax_d.imshow(D, cmap="YlGnBu", vmin=0.0, vmax=2.0)
        for div in [3.5, 7.5, 11.5]:
            ax_d.axhline(div, color="white", lw=1.3)
            ax_d.axvline(div, color="white", lw=1.3)
        ax_d.set_xticks(range(16))
        ax_d.set_xticklabels(lbls, rotation=90, fontsize=6.5)
        ax_d.set_yticks(range(16))
        ax_d.set_yticklabels(lbls, fontsize=6.5)
        ax_d.set_title(f"{MODEL_LABELS[mkey]}\n16x16 Geodesic Dist (in={upg['within_task_dist_mean']:.2f}, out={upg['between_task_dist_mean']:.2f})")
        fig.colorbar(im1, ax=ax_d, fraction=0.044, pad=0.02)

        ax_c = fig.add_subplot(gs[1, col])
        im2 = ax_c.imshow(C, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
        for div in [3.5, 7.5, 11.5]:
            ax_c.axhline(div, color="black", lw=0.9, ls="--")
            ax_c.axvline(div, color="black", lw=0.9, ls="--")
        ax_c.set_xticks(range(16))
        ax_c.set_xticklabels(lbls, rotation=90, fontsize=6.5)
        ax_c.set_yticks(range(16))
        ax_c.set_yticklabels(lbls, fontsize=6.5)
        ax_c.set_title(f"{MODEL_LABELS[mkey]}: 16x16 Operator Cosine c_cos")
        fig.colorbar(im2, ax=ax_c, fraction=0.044, pad=0.02)

    # Bottom row: 16x8 layer profiles for Lor Full & Lor NoContrast + Anchor mean radius curve
    for col, mkey in enumerate(["joint4_v21_lor", "joint4_v21_lor_nocontrast"]):
        ax_p = fig.add_subplot(gs[2, col])
        alh = ana[mkey]["geom_hierarchy"]["anchor_layer_hierarchy"]
        lbls = [l.replace("EuroSAT", "Eur") for l in ana[mkey]["geom_hierarchy"]["unified_point_geometry"]["labels"]]
        prof = np.array(alh["point_layer_abs_c_profile"])  # [16, 8]
        im3 = ax_p.imshow(prof, cmap="magma", aspect="auto", vmin=0.04, vmax=0.27)
        for div in [3.5, 7.5, 11.5]:
            ax_p.axhline(div, color="cyan", lw=1.0, ls="--")
        ax_p.set_xticks(range(8))
        ax_p.set_xticklabels([f"B{b}" for b in range(5, 13)])
        ax_p.set_yticks(range(16))
        ax_p.set_yticklabels(lbls, fontsize=7)
        ax_p.set_title(f"{MODEL_LABELS[mkey]}: Point x B5-B12 |c| Mass Profile")
        fig.colorbar(im3, ax=ax_p, fraction=0.044, pad=0.02)

    ax_r = fig.add_subplot(gs[2, 2])
    blocks = [f"B{b}" for b in range(5, 13)]
    for mkey in ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_nocontrast", "joint4_v21_lor_1pt"]:
        stats = ana[mkey]["geom_hierarchy"]["anchor_layer_hierarchy"]["per_layer_radii_R"]
        means = [stats[b]["mean"] for b in blocks]
        ax_r.plot(blocks, means, marker="o", lw=2, color=MODEL_COLORS[mkey], label=f"{MODEL_LABELS[mkey]} (Anchor R)")
    ax_r.set_title("Per-Layer Mean Anchor Radius (B5-B12)")
    ax_r.set_ylabel("Mean Geodesic / Norm Radius")
    ax_r.grid(True, alpha=0.25)
    ax_r.legend(fontsize=8)

    fig.suptitle("Figure 2: 16x16 Point Geodesic & Operator Topology + B5-B12 Layer Stratification", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(OUT_DIR, "fig2_point_topology_and_layers.png"), bbox_inches="tight", dpi=180)
    plt.close(fig)


# ============================================================
# Figure 3: 4x16 Capability Attribution (Single-Point Activation & Joint Cross LOO)
# ============================================================
def make_fig3():
    fig = plt.figure(figsize=(18.5, 10.5), dpi=180)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 1.35, 1.35, 0.55], hspace=0.45, wspace=0.28)
    m4 = ["joint4_v21_lor", "joint4_v21_lor_nocontrast", "joint4_v21_euc", "joint4_v21_lor_1pt"]

    for col, mkey in enumerate(m4):
        spa = ana[mkey]["geom_hierarchy"]["single_point_activation"]["per_point"]
        lbls = [p["label"].replace("EuroSAT", "Eur") for p in spa]
        K = len(lbls)

        # Row 0: Single-point activation delta_acc vs Zero-Shot [4, K]
        mat_sp = np.zeros((4, K))
        for k_i, p in enumerate(spa):
            for t_i, t in enumerate(TASKS):
                mat_sp[t_i, k_i] = p["tasks"][t]["delta_acc_vs_zs"]

        ax0 = fig.add_subplot(gs[0, col])
        im0 = ax0.imshow(mat_sp, cmap="RdYlGn", aspect="auto", vmin=-40, vmax=50)
        if K == 16:
            for div in [3.5, 7.5, 11.5]:
                ax0.axvline(div, color="black", lw=1.2)
        for ti in range(4):
            for ki in range(K):
                val = mat_sp[ti, ki]
                txt_col = "white" if (val > 36 or val < -24) else "black"
                ax0.text(ki, ti, f"{val:+.0f}", ha="center", va="center", fontsize=6.2 if K == 16 else 8, color=txt_col)
        ax0.set_yticks(range(4))
        ax0.set_yticklabels(TASKS if col == 0 else [])
        ax0.set_xticks(range(K))
        ax0.set_xticklabels(lbls, rotation=90, fontsize=6.5 if K == 16 else 8)
        ax0.set_title(f"{MODEL_LABELS[mkey]}\nSingle-Pt vs ZS" if K == 4 else f"{MODEL_LABELS[mkey]}\nSingle-Point Delta Acc vs Zero-Shot")
        if col == 3:
            fig.colorbar(im0, ax=ax0, fraction=0.09, pad=0.06)

        # Row 1: Joint Cross-Task LOO delta_acc [4, K]
        jcl = ana[mkey]["joint_cross_task_loo"]
        mat_loo = np.zeros((4, K))
        for t_i, t in enumerate(TASKS):
            for k_i, item in enumerate(jcl[t]):
                mat_loo[t_i, k_i] = item["delta_acc"]

        ax1 = fig.add_subplot(gs[1, col])
        im1 = ax1.imshow(mat_loo, cmap="coolwarm_r", aspect="auto", vmin=-15, vmax=15)
        if K == 16:
            for div in [3.5, 7.5, 11.5]:
                ax1.axvline(div, color="black", lw=1.2)
        for ti in range(4):
            for ki in range(K):
                val = mat_loo[ti, ki]
                txt_col = "white" if abs(val) > 10 else "black"
                fmt = f"{val:+.1f}" if abs(val) >= 0.1 else "0"
                ax1.text(ki, ti, fmt, ha="center", va="center", fontsize=5.8 if K == 16 else 7.5, color=txt_col)
        ax1.set_yticks(range(4))
        ax1.set_yticklabels(TASKS if col == 0 else [])
        ax1.set_xticks(range(K))
        ax1.set_xticklabels(lbls, rotation=90, fontsize=6.5 if K == 16 else 8)
        ax1.set_title(f"{MODEL_LABELS[mkey]}\nJoint LOO (Rm 1pt)" if K == 4 else f"{MODEL_LABELS[mkey]}\nJoint 4-Task LOO Delta Acc (Remove 1 pt)")
        if col == 3:
            fig.colorbar(im1, ax=ax1, fraction=0.09, pad=0.06)

    fig.suptitle("Figure 3: Capability Attribution (4x16 Single-Point Activation vs 4x16 Joint Cross-Task LOO)", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(OUT_DIR, "fig3_capability_attribution_4x16.png"), bbox_inches="tight", dpi=180)
    plt.close(fig)


# ============================================================
# Figure 4: Overlap vs Non-Overlap Recombination & Alignment Spectrum
# ============================================================
def make_fig4():
    fig = plt.figure(figsize=(17.5, 9.8), dpi=180)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.27)
    m4 = ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_nocontrast", "joint4_v21_lor_1pt"]

    # (a) Mean Geodesic Dist vs RF Weighted IoU
    ax_a = fig.add_subplot(gs[0, 0])
    for mkey in m4:
        ps = ana[mkey]["geom_hierarchy"]["pair_summary_all6"]
        xs = [ps[p]["mean_geod_dist"] for p in PAIRS]
        ys = [ps[p]["rf_weighted_iou"] for p in PAIRS]
        ax_a.scatter(xs, ys, color=MODEL_COLORS[mkey], s=55, label=MODEL_LABELS[mkey])
        if mkey in ("joint4_v21_lor", "joint4_v21_lor_nocontrast"):
            for p, x, y in zip(PAIRS, xs, ys):
                if p in ("MNIST+SVHN", "DTD+SVHN"):
                    ax_a.annotate(p.replace("EuroSAT", "Eur"), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6.8)
    ax_a.set_title("(a) Point Pair Geodesic Distance vs RF Weighted IoU")
    ax_a.set_xlabel("Mean Pair Geodesic Distance")
    ax_a.set_ylabel("RF Weighted IoU")
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(fontsize=7.5)

    # (b) RF Weighted IoU vs rel_nonadditivity
    ax_b = fig.add_subplot(gs[0, 1])
    for mkey in m4:
        ps = ana[mkey]["geom_hierarchy"]["pair_summary_all6"]
        xs = [ps[p]["rf_weighted_iou"] for p in PAIRS]
        ys = [ps[p]["rel_nonadditivity"] for p in PAIRS]
        r_na = ana[mkey]["rf_overlap_vs_nonadd_corr"]["pearson_wIOU_vs_nonadd"]
        ax_b.scatter(xs, ys, color=MODEL_COLORS[mkey], s=55, label=f"{MODEL_LABELS[mkey]} (r={r_na:+.2f})")
    ax_b.set_title("(b) RF Overlap vs Field Non-Additivity (6 Pairs)")
    ax_b.set_xlabel("RF Weighted IoU")
    ax_b.set_ylabel("Relative Non-Additivity ||G(A,B)-G(A)-G(B)||")
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(fontsize=7.5)

    # (c) RF Weighted IoU vs 2-Task Mean Delta Acc
    ax_c = fig.add_subplot(gs[0, 2])
    for mkey in m4:
        ps = ana[mkey]["geom_hierarchy"]["pair_summary_all6"]
        xs = [ps[p]["rf_weighted_iou"] for p in PAIRS]
        ys = [ps[p]["mean_delta_acc_2task"] for p in PAIRS]
        ax_c.scatter(xs, ys, color=MODEL_COLORS[mkey], s=55, label=MODEL_LABELS[mkey])
        if mkey == "joint4_v21_lor_nocontrast":
            offsets = {
                "DTD+MNIST": (-38, 6),
                "DTD+EuroSAT": (5, -10),
                "DTD+SVHN": (5, 4),
                "MNIST+SVHN": (-45, 5),
                "MNIST+EuroSAT": (5, -8),
                "SVHN+EuroSAT": (-42, 6),
            }
            for p, x, y in zip(PAIRS, xs, ys):
                dx, dy = offsets[p]
                ax_c.annotate(p.replace("EuroSAT", "Eur"), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.6)
    ax_c.axhline(0.0, color="black", lw=0.8, ls="--")
    ax_c.set_title("(c) RF Overlap vs Zero-Shot 2-Task Mean Delta Acc")
    ax_c.set_xlabel("RF Weighted IoU")
    ax_c.set_ylabel("2-Task Mean Delta Acc vs Single-Task (pp)")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(fontsize=7.5)

    # (d) Grouped bars of all 6 pairs 2-Task Mean Delta Acc
    ax_d = fig.add_subplot(gs[1, :2])
    xp = np.arange(len(PAIRS))
    w = 0.20
    for idx, mkey in enumerate(m4):
        ps = ana[mkey]["geom_hierarchy"]["pair_summary_all6"]
        vals = [ps[p]["mean_delta_acc_2task"] for p in PAIRS]
        bars = ax_d.bar(xp + (idx - 1.5) * w, vals, width=w, color=MODEL_COLORS[mkey], label=MODEL_LABELS[mkey])
        for b in bars:
            h = b.get_height()
            ax_d.text(b.get_x() + b.get_width() / 2, h - 0.15, f"{h:.2f}", ha="center", va="top", fontsize=6.5, color="black")
    ax_d.set_xticks(xp)
    ax_d.set_xticklabels(PAIRS)
    ax_d.set_ylim(-10.8, 0.8)
    ax_d.axhline(0.0, color="black", lw=0.9)
    ax_d.set_ylabel("2-Task Mean Delta Acc vs Single-Task (pp)")
    ax_d.set_title("(d) Zero-Shot 2-Task Recombination Drop Across All 6 Task Pairs (closer to 0 is better)")
    ax_d.grid(True, axis="y", alpha=0.25)
    ax_d.legend(loc="lower right", ncol=2, fontsize=8)

    # (e) Cross-Task Alignment Spectrum: MNIST-SVHN vs DTD-SVHN
    ax_e = fig.add_subplot(gs[1, 2])
    stages = ["wIOU", "cR", "hS", "dW", "Psi"]
    sx = np.arange(len(stages))
    for mkey, ls in [("joint4_v21_lor", "-"), ("joint4_v21_lor_nocontrast", "--"), ("joint4_v21_euc", ":")]:
        ms = [
            ana[mkey]["rf_weighted_iou"]["MNIST"]["SVHN"],
            ana[mkey]["cR_cos"]["MNIST"]["SVHN"],
            ana[mkey]["hS_cos"]["MNIST"]["SVHN"],
            ana[mkey]["dw_cos"]["MNIST"]["SVHN"],
            ana[mkey]["func_psi_cos"]["MNIST"]["SVHN"],
        ]
        ds = [
            ana[mkey]["rf_weighted_iou"]["DTD"]["SVHN"],
            ana[mkey]["cR_cos"]["DTD"]["SVHN"],
            ana[mkey]["hS_cos"]["DTD"]["SVHN"],
            ana[mkey]["dw_cos"]["DTD"]["SVHN"],
            ana[mkey]["func_psi_cos"]["DTD"]["SVHN"],
        ]
        ax_e.plot(sx, ms, marker="o", ls=ls, lw=1.8, color=MODEL_COLORS[mkey], label=f"{MODEL_LABELS[mkey]} M-S")
        ax_e.plot(sx, ds, marker="x", ls=ls, lw=1.4, color=MODEL_COLORS[mkey], alpha=0.75, label=f"{MODEL_LABELS[mkey]} D-S")
    ax_e.set_xticks(sx)
    ax_e.set_xticklabels(stages)
    ax_e.set_ylim(0.0, 1.0)
    ax_e.set_ylabel("Cosine / Weighted IoU Alignment")
    ax_e.set_title("(e) Alignment Spectrum: MNIST-SVHN vs DTD-SVHN")
    ax_e.grid(True, alpha=0.25)
    ax_e.legend(loc="lower right", fontsize=6.5, ncol=1)

    fig.suptitle("Figure 4: Geometric Overlap vs Non-Additivity & Zero-Shot 2-Task Recombination", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(OUT_DIR, "fig4_overlap_vs_recombination.png"), bbox_inches="tight", dpi=180)
    plt.close(fig)


# ============================================================
# Figure 5: Stage 2 Benchmark, 4-Task Union EC, Depth S=1..3, SVHN Probes
# ============================================================
def make_fig5():
    fig = plt.figure(figsize=(17.5, 9.8), dpi=180)
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.22)

    # (a) 4-Task Benchmark across generations
    ax_a = fig.add_subplot(gs[0, 0])
    bench_names = [
        "Zero-Shot", "AdamW\n(151M)", "v2 Lor", "v2 Euc",
        "v2.1 Lor\nFull", "v2.1 Euc\nFull", "v2.1 Lor\n1pt", "v2.1 Lor\nNoContr"
    ]
    bench_means = [
        48.60, 93.55, 93.30, 93.78,
        sum(ana["joint4_v21_lor"]["final_fp32_eval"][t]["acc"] for t in TASKS) / 4.0,
        sum(ana["joint4_v21_euc"]["final_fp32_eval"][t]["acc"] for t in TASKS) / 4.0,
        sum(ana["joint4_v21_lor_1pt"]["final_fp32_eval"][t]["acc"] for t in TASKS) / 4.0,
        sum(ana["joint4_v21_lor_nocontrast"]["final_fp32_eval"][t]["acc"] for t in TASKS) / 4.0,
    ]
    bench_dtd = [
        43.62, 80.85, 80.85, 82.45,
        ana["joint4_v21_lor"]["final_fp32_eval"]["DTD"]["acc"],
        ana["joint4_v21_euc"]["final_fp32_eval"]["DTD"]["acc"],
        ana["joint4_v21_lor_1pt"]["final_fp32_eval"]["DTD"]["acc"],
        ana["joint4_v21_lor_nocontrast"]["final_fp32_eval"]["DTD"]["acc"],
    ]
    xb = np.arange(len(bench_names))
    w = 0.36
    b_m = ax_a.bar(xb - w / 2, bench_means, width=w, color="#4c72b0", label="4-Task Mean Acc (%)")
    b_d = ax_a.bar(xb + w / 2, bench_dtd, width=w, color="#dd8452", label="DTD Acc (%)")
    ax_a.axhline(93.55, color="#4c72b0", lw=1.0, ls="--", alpha=0.7)
    for b in list(b_m) + list(b_d):
        h = b.get_height()
        ax_a.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax_a.set_xticks(xb)
    ax_a.set_xticklabels(bench_names, fontsize=7.5)
    ax_a.set_ylim(35, 102)
    ax_a.set_title("(a) 4-Task Benchmark (Native FP32)")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.grid(True, axis="y", alpha=0.25)
    ax_a.legend(loc="lower right", fontsize=8)

    # (b) Zero-Shot 4-Task Union EC (scale1.0 & scale0.5)
    ax_b = fig.add_subplot(gs[0, 1])
    m4 = ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_1pt", "joint4_v21_lor_nocontrast"]
    x4 = np.arange(len(m4))
    s1 = [ana[m]["ec_4pt"]["scale1.0"]["mean_4task_acc"] for m in m4]
    s05 = [ana[m]["ec_4pt"]["scale0.5"]["mean_4task_acc"] for m in m4]
    dtd05 = [ana[m]["ec_4pt"]["scale0.5"]["tasks"]["DTD"]["acc"] for m in m4]
    eur05 = [ana[m]["ec_4pt"]["scale0.5"]["tasks"]["EuroSAT"]["acc"] for m in m4]
    w2 = 0.20
    bars_all = [
        ax_b.bar(x4 - 1.5 * w2, s1, width=w2, color="#c44e52", label="4-Task Union (scale=1.0) Mean"),
        ax_b.bar(x4 - 0.5 * w2, s05, width=w2, color="#4c72b0", label="4-Task Union (scale=0.5) Mean"),
        ax_b.bar(x4 + 0.5 * w2, dtd05, width=w2, color="#d62728", alpha=0.7, label="scale=0.5 DTD"),
        ax_b.bar(x4 + 1.5 * w2, eur05, width=w2, color="#9467bd", alpha=0.7, label="scale=0.5 EuroSAT"),
    ]
    for bars in bars_all:
        for b in bars:
            h = b.get_height()
            ax_b.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax_b.set_xticks(x4)
    ax_b.set_xticklabels([MODEL_LABELS[m] for m in m4])
    ax_b.set_ylim(40, 102)
    ax_b.set_title("(b) Zero-Shot 4-Task Union Composition (No EC Training)")
    ax_b.set_ylabel("Accuracy (%)")
    ax_b.grid(True, axis="y", alpha=0.25)
    ax_b.legend(loc="lower right", fontsize=7.5)

    # (c) Evolution Depth S=1..3
    ax_c = fig.add_subplot(gs[1, 0])
    ss = [1, 2, 3]
    for mkey in m4:
        da = ana[mkey]["depth_ablation"]
        ys = [sum(da[f"S={s}"][t]["acc"] for t in TASKS) / 4.0 for s in ss]
        ax_c.plot(ss, ys, marker="o", lw=2.2, color=MODEL_COLORS[mkey], label=f"{MODEL_LABELS[mkey]} ({ys[0]:.2f} -> {ys[1]:.2f} -> {ys[2]:.2f}%)")
    ax_c.set_xticks(ss)
    ax_c.set_xticklabels(["S=1", "S=2", "S=3"])
    ax_c.set_ylim(84, 95.5)
    ax_c.set_title("(c) Evolution Step Depth Ablation (S=1 -> S=3)")
    ax_c.set_ylabel("4-Task Mean Accuracy (%)")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(loc="lower right", fontsize=7.6)

    # (d) SVHN B1..B12 Probe Spectrum (joint4_v21_lor vs joint4_v21_euc)
    ax_d = fig.add_subplot(gs[1, 1])
    blks = list(range(1, 13))
    for mkey, ls in [("joint4_v21_lor", "-"), ("joint4_v21_euc", "--")]:
        pr = ana[mkey]["svhn_probes"]
        cls_y = [pr["cls"][f"B{b}"]["acc"] for b in blks]
        pat_y = [pr["mean_patch"][f"B{b}"]["acc"] for b in blks]
        ax_d.plot(blks, cls_y, marker="o", ls=ls, lw=1.8, color=MODEL_COLORS[mkey], label=f"{MODEL_LABELS[mkey]} CLS")
        ax_d.plot(blks, pat_y, marker="s", ls=ls, lw=1.4, color=MODEL_COLORS[mkey], alpha=0.65, label=f"{MODEL_LABELS[mkey]} MeanPatch")
    ax_d.set_xticks(blks)
    ax_d.set_xticklabels([f"B{b}" for b in blks])
    ax_d.set_ylim(25, 100)
    ax_d.set_title("(d) SVHN Layer Representation Probes (Stage 2 Joint4)")
    ax_d.set_ylabel("Linear Probe Accuracy (%)")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("Figure 5: HRPEN v2.1 Stage 2 Benchmark, 4-Task Union EC, Depth & Layer Probes", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(os.path.join(OUT_DIR, "fig5_stage2_benchmark_and_ablations.png"), bbox_inches="tight", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("PLOTS_GENERATED_OK")
