import argparse
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _lorentz_to_poincare2d(u_centers: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Project Lorentz spatial coords p_s in R^D onto 2D PCA plane inside Poincare unit disk."""
    pts = u_centers[mask].detach().cpu().float()
    if pts.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    r_sq = (pts * pts).sum(dim=-1, keepdim=True)
    x0 = torch.sqrt(1.0 + r_sq)
    poinc = pts / (x0 + 1.0)  # strictly inside unit ball ||y|| < 1
    if poinc.shape[0] >= 2:
        centered = poinc - poinc.mean(dim=0, keepdim=True)
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)
        proj = poinc @ vt[:2].t()
    else:
        proj = poinc[:, :2]
    # Keep norm within unit disk even after orthogonal projection
    norms = torch.linalg.norm(proj, dim=-1, keepdim=True).clamp_min(1e-8)
    max_n = float(norms.max().item())
    if max_n >= 0.96:
        proj = proj * (0.94 / max_n)
    return proj.numpy()


def _euc_to_2d(u_centers: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    pts = u_centers[mask].detach().cpu().float()
    if pts.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if pts.shape[0] >= 2:
        centered = pts - pts.mean(dim=0, keepdim=True)
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)
        proj = (centered @ vt[:2].t())
    else:
        proj = pts[:, :2]
    return proj.numpy()


def plot_all_figs(out_dir: str, prefix: str = "") -> List[str]:
    fig_dir = os.path.join(out_dir, f"{prefix}figs" if prefix else "figs")
    os.makedirs(fig_dir, exist_ok=True)
    saved: List[str] = []

    lor_rep_p = os.path.join(out_dir, f"{prefix}lor_16d_report.json")
    lor_dat_p = os.path.join(out_dir, f"{prefix}lor_16d_plot_data.pt")
    if not os.path.exists(lor_rep_p) or not os.path.exists(lor_dat_p):
        raise FileNotFoundError(f"Missing Lorentz Stage 2 outputs: {lor_rep_p} / {lor_dat_p}")

    with open(lor_rep_p, "r") as f:
        lor_rep = json.load(f)
    lor_dat = torch.load(lor_dat_p, map_location="cpu", weights_only=False)

    act_mask = lor_dat["active_region_mask"].bool()
    act_ids = torch.where(act_mask)[0].tolist()
    id2pos = {u: i for i, u in enumerate(act_ids)}
    E_phys = lor_dat["E_phys"].float()  # [T, L, K_max]
    C_ten = lor_dat["C"].float()  # [T, L, K_max, q_max]

    # --- Fig 1: Global Hyperbolic Capability Map (2D Poincare projection + L2/L3 edges) ---
    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=180)
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.plot(np.cos(theta), np.sin(theta), "k--", linewidth=1.0, alpha=0.5, label="Poincare boundary")

    coords = _lorentz_to_poincare2d(lor_dat["u_centers"], act_mask)
    e_task = E_phys.sum(dim=1)[:, act_mask]  # [T, K_act]
    e_tot = e_task.sum(dim=0).numpy()
    sizes = 80.0 + 500.0 * (e_tot / max(float(e_tot.max()), 1e-8))
    dom_task = torch.argmax(e_task, dim=0).numpy()
    n_share = (e_task > (0.10 * e_task.sum(dim=0, keepdim=True).clamp_min(1e-8))).sum(dim=0).numpy()
    colors = np.where(n_share >= 3, "#2b8cbe", np.where(n_share == 2, "#fdae6b", "#e6550d"))

    for i, u in enumerate(act_ids):
        ax.scatter(coords[i, 0], coords[i, 1], s=float(sizes[i]), c=colors[i], edgecolors="black", linewidths=0.7, alpha=0.88, zorder=3)
        if e_tot[i] >= np.percentile(e_tot, 65):
            ax.text(coords[i, 0] + 0.015, coords[i, 1] + 0.015, f"u{u}", fontsize=7.5, alpha=0.85, zorder=4)

    for uu, vv in zip(lor_dat.get("u_l2", []).tolist(), lor_dat.get("v_l2", []).tolist()):
        if uu in id2pos and vv in id2pos:
            p0, p1 = coords[id2pos[uu]], coords[id2pos[vv]]
            ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.6, alpha=0.85), zorder=2)

    for uu, vv in zip(lor_dat.get("u_l3", []).tolist(), lor_dat.get("v_l3", []).tolist()):
        if uu in id2pos and vv in id2pos:
            p0, p1 = coords[id2pos[uu]], coords[id2pos[vv]]
            ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="->", color="#7570b3", lw=1.0, ls="--", alpha=0.55), zorder=1)

    ax.scatter([], [], s=100, c="#2b8cbe", edgecolors="black", label="3/3 Shared Region")
    ax.scatter([], [], s=100, c="#fdae6b", edgecolors="black", label="2/3 Subset Shared")
    ax.scatter([], [], s=100, c="#e6550d", edgecolors="black", label="1/3 Task-Specific")
    ax.plot([], [], color="#1b7837", lw=1.6, label="L2 Refinement Edge")
    ax.plot([], [], color="#7570b3", lw=1.0, ls="--", label="L3 Dependency Edge")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.set_title(f"MHRON 5.0 Global 16D Lorentz Capability Map ({len(act_ids)} active regions)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    p_fig1 = os.path.join(fig_dir, "fig1_global_capability_map.png")
    fig.tight_layout()
    fig.savefig(p_fig1)
    plt.close(fig)
    saved.append(p_fig1)

    # --- Fig 2: Cross-Layer Persistence (E_phys[l, u] vs ||C[l, u]||_2 across B5..B12) ---
    e_lu = E_phys.sum(dim=0)[:, act_mask].numpy()  # [8, K_act]
    c_lu = C_ten.norm(dim=-1).mean(dim=0)[:, act_mask].numpy()  # [8, K_act]
    order = np.argsort(-e_lu.sum(axis=0))[: min(40, len(act_ids))]
    e_plot = e_lu[:, order] / max(float(e_lu[:, order].max()), 1e-8)
    c_plot = c_lu[:, order] / max(float(c_lu[:, order].max()), 1e-8)
    x_labels = [f"u{act_ids[idx]}" for idx in order]
    y_labels = [f"B{b}" for b in range(5, 13)]

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), dpi=180, sharex=True)
    im0 = axes[0].imshow(e_plot, aspect="auto", cmap="YlGnBu")
    axes[0].set_yticks(range(8))
    axes[0].set_yticklabels(y_labels)
    axes[0].set_title("Normalized Physical Attribution Energy E_phys[l, u] (Top 40 Regions, B5..B12)")
    fig.colorbar(im0, ax=axes[0], fraction=0.025, pad=0.02)

    im1 = axes[1].imshow(c_plot, aspect="auto", cmap="OrRd")
    axes[1].set_yticks(range(8))
    axes[1].set_yticklabels(y_labels)
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels(x_labels, rotation=60, fontsize=7)
    axes[1].set_title("Normalized Effective Signed State Norm ||C[l, u]||_2 (B5..B12)")
    fig.colorbar(im1, ax=axes[1], fraction=0.025, pad=0.02)

    p_fig2 = os.path.join(fig_dir, "fig2_cross_layer_persistence.png")
    fig.tight_layout()
    fig.savefig(p_fig2)
    plt.close(fig)
    saved.append(p_fig2)

    # --- Fig 3: Held-Out Reconstruction & True LOLO Cross-Layer Transfer + 4-Arm Ablation ---
    g2_lor = lor_rep["G2"]
    layers_x = np.arange(8)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    axes[0].plot(layers_x, g2_lor["layer_fvu_direct_val"], "o-", lw=2.0, label="Direct Held-Out Val FVU (lor_16d)")
    axes[0].plot(layers_x, g2_lor["cross_layer_lolo_shared"], "s--", lw=1.8, label="LOLO Cross-Layer Transfer (lor_16d)")
    axes[0].plot(layers_x, g2_lor["cross_layer_lolo_random"], "^:", lw=1.8, label="LOLO Equal-Rank Random Baseline")
    axes[0].axvline(6.5, color="gray", linestyle="--", alpha=0.6)
    axes[0].text(6.55, max(g2_lor["cross_layer_lolo_random"]) * 0.9, "B12 [CLS]", fontsize=8, color="gray")
    axes[0].set_xticks(layers_x)
    axes[0].set_xticklabels(y_labels)
    axes[0].set_ylabel("Fraction of Variance Unexplained (FVU)")
    axes[0].set_title("True Cross-Layer LOLO Transfer vs Equal-Rank Random Baseline")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    comp_tags = [
        ("lor_16d", "16D Lorentz"),
        ("euc_16d", "16D Euclidean"),
        ("nogeom_cc", "No-Geom CC"),
        ("rand_part", "Random Part"),
    ]
    labels, val_mid, val_b12, trans_mid = [], [], [], []
    for tag, nice in comp_tags:
        rp = os.path.join(out_dir, f"{prefix}{tag}_report.json")
        if os.path.exists(rp):
            with open(rp, "r") as f:
                rj = json.load(f)
            labels.append(nice)
            val_mid.append(rj["G1"]["fvu_b5_b11"])
            val_b12.append(rj["G1"]["fvu_b12"])
            trans_mid.append(rj["G2"]["mean_fvu_b5_b11_shared"])

    x_pos = np.arange(len(labels))
    w = 0.25
    axes[1].bar(x_pos - w, val_mid, width=w, label="Held-Out Val FVU (B5-B11)")
    axes[1].bar(x_pos, val_b12, width=w, label="Held-Out Val FVU (B12)")
    axes[1].bar(x_pos + w, trans_mid, width=w, label="LOLO Transfer FVU (B5-B11)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("FVU (Lower is Better)")
    axes[1].set_title("Fair 4-Arm Matched-L0 Geometry Ablation Comparison")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    p_fig3 = os.path.join(fig_dir, "fig3_transfer_recon_matrix.png")
    fig.tight_layout()
    fig.savefig(p_fig3)
    plt.close(fig)
    saved.append(p_fig3)

    # --- Fig 4: Causal Evolution Graph (Birth Layer vs Hyperbolic Radius) ---
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=180)
    u_cent = lor_dat["u_centers"].float()
    r_all = torch.arcsinh(torch.sqrt((u_cent * u_cent).sum(dim=-1).clamp_min(0.0))).numpy()
    e_by_lu = E_phys.sum(dim=0).numpy()  # [8, K_max]
    birth_layer: Dict[int, float] = {}
    for u in act_ids:
        col = e_by_lu[:, u]
        thresh = 0.15 * float(col.max())
        nz_l = np.where(col > max(thresh, 1e-7))[0]
        birth_layer[u] = float(nz_l[0] + 5) if len(nz_l) > 0 else 5.0

    # Small deterministic jitter on x for visual legibility
    rng = np.random.default_rng(42)
    x_map = {u: birth_layer[u] + float(rng.uniform(-0.18, 0.18)) for u in act_ids}
    root_set = set(lor_dat.get("root_regions", []).tolist())

    for uu, vv in zip(lor_dat.get("u_l2", []).tolist(), lor_dat.get("v_l2", []).tolist()):
        if uu in x_map and vv in x_map:
            ax.annotate(
                "",
                xy=(x_map[vv], r_all[vv]),
                xytext=(x_map[uu], r_all[uu]),
                arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.7, alpha=0.85),
                zorder=2,
            )
    for uu, vv in zip(lor_dat.get("u_l3", []).tolist(), lor_dat.get("v_l3", []).tolist()):
        if uu in x_map and vv in x_map:
            ax.annotate(
                "",
                xy=(x_map[vv], r_all[vv]),
                xytext=(x_map[uu], r_all[uu]),
                arrowprops=dict(arrowstyle="->", color="#7570b3", lw=1.0, ls="--", alpha=0.45),
                zorder=1,
            )

    for i, u in enumerate(act_ids):
        is_root = u in root_set
        marker = "D" if (is_root and birth_layer[u] >= 8.0) else "o"
        col_pt = "#d95f02" if (is_root and birth_layer[u] >= 8.0) else ("#1f78b4" if is_root else "#33a02c")
        ax.scatter(x_map[u], r_all[u], s=max(45.0, float(sizes[i]) * 0.45), c=col_pt, marker=marker, edgecolors="black", lw=0.6, zorder=3)

    ax.scatter([], [], s=70, c="#1f78b4", marker="o", edgecolors="black", label="Early L4 Independent Root (B5-B7)")
    ax.scatter([], [], s=70, c="#d95f02", marker="D", edgecolors="black", label="Deep L4 Independent Root (B8-B12)")
    ax.scatter([], [], s=70, c="#33a02c", marker="o", edgecolors="black", label="L2 Refinement Child")
    ax.plot([], [], color="#1b7837", lw=1.7, label="Verified L2 Refinement DAG Edge")
    ax.plot([], [], color="#7570b3", lw=1.0, ls="--", label="L3 Functional Dependency Edge")
    ax.set_xticks(range(5, 13))
    ax.set_xticklabels(y_labels)
    ax.set_xlabel("Earliest Active Layer")
    ax.set_ylabel("Lorentz Geodesic Radius r_u")
    ax.set_title("Causal Evolution Graph: Layer Depth vs Hyperbolic Radius (Native RW Intervention)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    p_fig4 = os.path.join(fig_dir, "fig4_causal_evolution_graph.png")
    fig.tight_layout()
    fig.savefig(p_fig4)
    plt.close(fig)
    saved.append(p_fig4)

    print("SAVED_FIGS:", saved, flush=True)
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v50/results")
    parser.add_argument("--prefix", type=str, default="")
    args = parser.parse_args()
    plot_all_figs(args.out_dir, prefix=args.prefix)


if __name__ == "__main__":
    main()
