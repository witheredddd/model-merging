import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch
import numpy as np
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4
from lorentz_ops_v3 import wendland_c2_from_dist_sq
from visualize_mhron31_structure import (
    _build_net_from_ckpt,
    _compute_dag_and_hasse,
    _compute_port_usage,
    _disk_radius,
    _draw_ref_circles,
    _eval_field_grid,
    _load_calib_cpu,
    _load_clip_visual_cpu,
    _shadow_cone_boundary_curve,
    _to_poincare_2d,
)


TASK_RGB = {
    "DTD": np.array([0.84, 0.16, 0.16], dtype=np.float32),      # Carmine Red
    "MNIST": np.array([0.11, 0.31, 0.85], dtype=np.float32),    # Cobalt Blue
    "SVHN": np.array([0.08, 0.50, 0.24], dtype=np.float32),     # Emerald Green
    "EuroSAT": np.array([0.85, 0.47, 0.02], dtype=np.float32),  # Amber Gold
}
TASK_HEX = {
    "DTD": "#D62828",
    "MNIST": "#1D4ED8",
    "SVHN": "#15803D",
    "EuroSAT": "#D97706",
}


def _blend_4task_colors(s_norm: np.ndarray, bg_rgb=(0.980, 0.984, 0.992)) -> np.ndarray:
    """
    Perceptual 4-task additive-tinted RGB blend on light ivory canvas.
    s_norm: shape [4, ...] in [0, 1].
    """
    cols = np.stack([TASK_RGB[t] for t in TASKS_4], axis=0)  # [4, 3]
    flat = s_norm.reshape(4, -1).T  # [N, 4]
    total = flat.sum(axis=-1, keepdims=True)
    mx = flat.max(axis=-1, keepdims=True)
    # Effective number of co-active tasks: in [1, 4]
    eff_n = (total / np.clip(mx, 1e-6, None))
    w_mean = (flat @ cols) / np.clip(total, 1e-6, None)  # [N, 3]

    # When >=2.4 tasks overlap strongly, softly pull toward luminous lavender-orchid so core stays bright & crisp
    core_hub = np.array([0.82, 0.56, 0.78], dtype=np.float32)
    hub_mix = np.clip((eff_n - 2.15) / 1.45, 0.0, 0.65)
    hue = (1.0 - hub_mix) * w_mean + hub_mix * core_hub[None, :]

    strength = np.clip(mx ** 0.82 * 0.88 + np.clip(total - mx, 0.0, 1.5) * 0.08, 0.0, 0.92)
    bg = np.array(bg_rgb, dtype=np.float32)[None, :]
    rgb = bg * (1.0 - strength) + hue * strength
    return np.clip(rgb.reshape(*s_norm.shape[1:], 3), 0.0, 1.0)


def _curved_arrow(ax, p0, p1, color, lw=1.35, ls="-", alpha=0.88, rad=0.18, zorder=7, ms=8.5):
    arr = FancyArrowPatch(
        posA=(float(p0[0]), float(p0[1])),
        posB=(float(p1[0]), float(p1[1])),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        mutation_scale=ms / 8.0 * 1.15,
        zorder=zorder,
    )
    ax.add_patch(arr)


@torch.no_grad()
def _extract_top_active_rw_edges(net, calib, top_k_per_type: int = 14) -> Dict[str, List[dict]]:
    """
    Compute top functional active causal R/W edges W_src(k) -> R_dst(l) (k < l)
    using NativeCircuitCalibrator coupling * <phi_R, phi_W>_nu0 (same unbiased pool as Fig 4).
    """
    dev = net.quad_z.device
    _, pR, pW = net.encode_ports()
    geo = net.build_support_context(pR, pW)

    L, M = calib.L, calib.M
    r_ov = min(8, int(calib.rank_ov))
    r_qk = min(8, int(calib.rank_qk))
    U_res = calib.U_res.to(dev).float()
    V_res = calib.V_res.to(dev).float()
    U_ov = calib.U_ov[:, :, :, :r_ov].to(dev).float()
    V_ov = calib.V_ov[:, :, :, :r_ov].to(dev).float()
    U_qk = calib.U_qk[:, :, :, :r_qk].to(dev).float()
    V_qk = calib.V_qk[:, :, :, :r_qk].to(dev).float()

    gen = torch.Generator(device="cpu").manual_seed(2026)
    src_all, dst_all = [], []
    sr_all, so_all, sq_all = [], [], []
    n_per_kl = 4096
    for l in range(1, L):
        for k in range(l):
            src_m = torch.randint(0, M, (n_per_kl,), generator=gen).to(dev)
            dst_m = torch.randint(0, M, (n_per_kl,), generator=gen).to(dev)
            src_g = k * M + src_m
            dst_g = l * M + dst_m
            sr = (U_res[l, k, dst_m] * V_res[l, k, src_m]).sum(dim=-1).abs()
            so = torch.zeros(n_per_kl, device=dev)
            sq = torch.zeros(n_per_kl, device=dev)
            for m_blk in range(k + 1, l + 1):
                so = so + (U_ov[m_blk, :, dst_g] * V_ov[m_blk, :, src_g]).sum(dim=-1).abs().sum(dim=0)
                sq = sq + (U_qk[m_blk, :, dst_g] * V_qk[m_blk, :, src_g]).sum(dim=-1).abs().sum(dim=0)
            src_all.append(src_g)
            dst_all.append(dst_g)
            sr_all.append(sr)
            so_all.append(so)
            sq_all.append(sq)

    src_idx = torch.cat(src_all)
    dst_idx = torch.cat(dst_all)
    s_res = torch.cat(sr_all)
    s_ov = torch.cat(so_all)
    s_qk = torch.cat(sq_all)

    phiR_flat = geo["phi_R"].view(net.N, net.M_ch, -1)
    phiW_flat = geo["phi_W"].view(net.N, net.M_ch, -1)
    qw = net.quad_w
    sup_allch = torch.einsum("ecq,ecq,q->e", phiR_flat[dst_idx], phiW_flat[src_idx], qw)

    wR_ch0 = _to_poincare_2d(pR[:, 0, :], "lorentz")
    wW_ch0 = _to_poincare_2d(pW[:, 0, :], "lorentz")
    # Pick non-degenerate spatially distinct top edges (min chord distance >= 0.06 in D^2 to avoid visual blobs)
    out = {}
    for cname, s_raw in (("Residual", s_res), ("OV", s_ov), ("QK", s_qk)):
        score = s_raw * sup_allch
        order = torch.argsort(score, descending=True).cpu().numpy()
        edges = []
        used_pairs = set()
        for idx in order:
            si = int(src_idx[idx].item())
            di = int(dst_idx[idx].item())
            if (si, di) in used_pairs:
                continue
            p_s = wW_ch0[si]
            p_d = wR_ch0[di]
            if float(np.linalg.norm(p_s - p_d)) < 0.08:
                continue
            used_pairs.add((si, di))
            edges.append({
                "src_n": si,
                "dst_n": di,
                "src_xy": p_s,
                "dst_xy": p_d,
                "score": float(score[idx].item()),
            })
            if len(edges) >= top_k_per_type:
                break
        out[cname] = edges
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/j31_full_lor_last.pt")
    parser.add_argument("--out", type=str, default="figs/mhron31_unified_capability_map.png")
    parser.add_argument("--stats_out", type=str, default="results/unified_capability_map_summary.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)
    t0 = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calib = _load_calib_cpu()
    clip_visual = _load_clip_visual_cpu()
    net, _, _ = _build_net_from_ckpt(args.ckpt, clip_visual, calib, device, quad_override=256)

    # 1. Evaluate 4-task calling fields on high-resolution 260x260 Poincare grid
    gx, gy, fields, ctrls, mask = _eval_field_grid(net, n_grid=260)
    f_valid = np.nan_to_num(fields, nan=0.0)
    q98 = np.array([max(float(np.quantile(f_valid[t][mask], 0.985)), 1e-6) for t in range(4)], dtype=np.float32)
    s_norm = np.clip(f_valid / q98[:, None, None], 0.0, 1.0)
    # Apply radial outer-rim taper inside mask cleanly
    s_norm[:, ~mask] = 0.0

    # 2. Extract Read ports, H_port, calling weights per task, and 1,024-port ch0 Hasse DAG
    _, pR, pW = net.encode_ports()
    geo = net.build_support_context(pR, pW)
    A = torch.stack([net.compute_task_field(t) for t in range(4)], dim=0)  # [4, Q, C]
    u_t = torch.einsum("lmcq,q,tqc->tlmc", geo["phi_R"], net.quad_w, A.abs())  # [4, L, M, C]
    u_tot = u_t.sum(dim=0)
    p_port = u_t / (u_tot.unsqueeze(0) + 1e-12)
    H_port = -(p_port * torch.log(p_port + 1e-12)).sum(dim=0) / math.log(4.0)

    pR_ch0 = pR.view(net.N, net.M_ch, 2)[:, 0, :]
    r_ch0 = net._radius(pR_ch0).reshape(-1)
    idx0 = torch.randperm(net.N, generator=torch.Generator(device="cpu").manual_seed(0))[:1024].to(device)
    x_sub = pR_ch0[idx0]
    r_sub = r_ch0[idx0]
    dag_info = _compute_dag_and_hasse(x_sub, r_sub, net.geometry, net.r0_cone)
    hasse = dag_info["Hasse"].numpy()
    depth = dag_info["depth"].numpy()
    w_sub = _to_poincare_2d(x_sub, net.geometry)

    # Task calling weights on the 1,024 ch0 subset
    u_sub = u_t.view(4, net.N, net.M_ch)[:, idx0, 0].cpu().numpy()  # [4, 1024]
    u_sub_q = np.array([max(float(np.quantile(u_sub[t], 0.985)), 1e-6) for t in range(4)], dtype=np.float32)
    u_sub_norm = np.clip(u_sub / u_sub_q[:, None], 0.0, 1.0)
    port_rgb = _blend_4task_colors(u_sub_norm)  # [1024, 3]
    dom_sub = np.argmax(u_sub_norm, axis=0)
    H_sub = H_port.view(net.N, net.M_ch)[idx0, 0].cpu().numpy()

    # Global node id -> subset index lookup for Panel C
    sub_lookup = {int(g.item()): i for i, g in enumerate(idx0)}
    wW_ch0_all = _to_poincare_2d(pW[:, 0, :], "lorentz")
    wR_ch0_all = _to_poincare_2d(pR[:, 0, :], "lorentz")

    # 3. Extract Top Functional Active Native R/W circuit edges
    top_rw = _extract_top_active_rw_edges(net, calib, top_k_per_type=12)

    # 4. Select 5 diverse representative full-length Hasse chains spanning distinct angular sectors
    theta_sub = np.degrees(np.arctan2(w_sub[:, 1], w_sub[:, 0]))
    chosen_chains = []
    used_sectors = []
    # Sort deepest nodes by depth descending, then specializedness (1 - H_sub) descending
    cand_order = np.lexsort((H_sub, -depth))
    for leaf_i in cand_order:
        if depth[leaf_i] < 6:
            continue
        th_l = float(theta_sub[leaf_i])
        if any(abs((th_l - ts + 180) % 360 - 180) < 42.0 for ts in used_sectors):
            continue
        chain = [int(leaf_i)]
        cur = int(leaf_i)
        while True:
            parents = np.where(hasse[:, cur])[0]
            if len(parents) == 0:
                break
            cur = int(parents[np.argmax(depth[parents])])
            chain.append(cur)
        if depth[chain[-1]] <= 1:
            used_sectors.append(th_l)
            chosen_chains.append(chain[::-1])  # root -> leaf
        if len(chosen_chains) >= 5:
            break

    # 5. Compute territory classification on D^2 (Panel B + quantitative summary)
    active_any = (s_norm.max(axis=0) >= 0.32) & mask
    act_mask = s_norm >= 0.42  # [4, H, W]
    n_act = act_mask.sum(axis=0)

    cat_map = np.full((gx.shape[0], gx.shape[1]), -1, dtype=np.int32)
    # Categories: 0..3 = single task t; 4..9 = 6 pairs; 10 = shared core (3-4 tasks)
    pair_list = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for tid in range(4):
        cat_map[(n_act == 1) & act_mask[tid] & active_any] = tid
    # Also assign weak active_any (max in [0.32, 0.42)) to dominant task if n_act==0
    dom_grid = np.argmax(s_norm, axis=0)
    for tid in range(4):
        cat_map[(n_act == 0) & active_any & (dom_grid == tid)] = tid
    for pidx, (i, j) in enumerate(pair_list):
        cat_map[(n_act == 2) & act_mask[i] & act_mask[j] & active_any] = 4 + pidx
    cat_map[(n_act >= 3) & active_any] = 10

    cat_colors = np.full((*gx.shape, 3), 0.985, dtype=np.float32)
    pair_rgbs = [
        np.array([0.62, 0.24, 0.68], dtype=np.float32),  # DTD+MNIST (Magenta-Purple)
        np.array([0.48, 0.46, 0.14], dtype=np.float32),  # DTD+SVHN (Bronze-Olive)
        np.array([0.92, 0.34, 0.14], dtype=np.float32),  # DTD+EuroSAT (Coral-Orange)
        np.array([0.08, 0.54, 0.62], dtype=np.float32),  # MNIST+SVHN (Cyan-Teal)
        np.array([0.46, 0.56, 0.52], dtype=np.float32),  # MNIST+EuroSAT (Slate-Sage)
        np.array([0.52, 0.72, 0.14], dtype=np.float32),  # SVHN+EuroSAT (Lime-Gold)
    ]
    for tid in range(4):
        m_c = cat_map == tid
        cat_colors[m_c] = 0.25 + 0.75 * TASK_RGB[TASKS_4[tid]]
    for pidx in range(6):
        m_c = cat_map == (4 + pidx)
        cat_colors[m_c] = 0.22 + 0.78 * pair_rgbs[pidx]
    cat_colors[cat_map == 10] = np.array([0.84, 0.64, 0.82], dtype=np.float32)  # Luminous Shared Core

    # Compute exact summary metrics
    tot_act_px = int(active_any.sum())
    spec_shares = {TASKS_4[t]: float((cat_map == t).sum()) / max(tot_act_px, 1) for t in range(4)}
    pair_shares = {f"{TASKS_4[i]}&{TASKS_4[j]}": float((cat_map == (4 + k)).sum()) / max(tot_act_px, 1) for k, (i, j) in enumerate(pair_list)}
    core_share = float((cat_map == 10).sum()) / max(tot_act_px, 1)

    is_root = (hasse.sum(axis=0) == 0) & (hasse.sum(axis=1) > 0)
    is_leaf = (hasse.sum(axis=1) == 0) & (hasse.sum(axis=0) > 0)

    # ================== BUILD THE UNIFIED FIGURE ==================
    fig = plt.figure(figsize=(18.8, 11.2), dpi=260, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.05, 1.0], wspace=0.14, hspace=0.22, left=0.03, right=0.97, top=0.89, bottom=0.105)

    ax_hero = fig.add_subplot(gs[:, 0])
    ax_terr = fig.add_subplot(gs[0, 1])
    ax_hier = fig.add_subplot(gs[1, 1])

    ext = [gx.min(), gx.max(), gy.min(), gy.max()]

    # ---------- PANEL A: HERO UNIFIED CAPABILITY MAP ----------
    hero_rgb = _blend_4task_colors(s_norm)
    hero_rgba = np.ones((*gx.shape, 4), dtype=np.float32)
    hero_rgba[..., :3] = hero_rgb
    hero_rgba[~mask, 3] = 0.0
    ax_hero.set_facecolor("#FAFBFD")
    ax_hero.imshow(hero_rgba, origin="lower", extent=ext, zorder=0)
    _draw_ref_circles(ax_hero, "lorentz", color="#64748B")

    # Task iso-calling contours (55% peak) & 8 Gaussian control centers
    for tid, tname in enumerate(TASKS_4):
        ax_hero.contour(gx, gy, s_norm[tid], levels=[0.52], colors=[TASK_HEX[tname]], linewidths=1.55, linestyles="-", alpha=0.88, zorder=2)
        if ctrls[tid].shape[0] > 0:
            ax_hero.scatter(ctrls[tid][:, 0], ctrls[tid][:, 1], s=58, c=TASK_HEX[tname], edgecolors="#FFFFFF", linewidths=0.9, marker="*", zorder=6)

    # Full Hasse transitive reduction skeleton (subtle background web)
    erows, ecols = np.where(hasse)
    segs = np.stack([w_sub[erows], w_sub[ecols]], axis=1)
    if len(segs) > 0:
        ax_hero.add_collection(LineCollection(segs, colors="#334155", linewidths=0.40, alpha=0.14, zorder=3))

    # Port dots (subtle, colored by dominant task)
    ax_hero.scatter(w_sub[:, 0], w_sub[:, 1], s=7.5, c=port_rgb, edgecolors="#1E293B", linewidths=0.15, alpha=0.48, zorder=4)

    # 5 representative full Hasse containment chains + subtle root cone fan
    for ci, chain in enumerate(chosen_chains):
        if ci < 3:
            curve = _shadow_cone_boundary_curve(x_sub[chain[0]], net.geometry, net.r0_cone)
            if curve.shape[0] > 0:
                ax_hero.plot(curve[:, 0], curve[:, 1], color="#334155", ls=":", lw=0.95, alpha=0.42, zorder=3)
        for u_i, v_i in zip(chain[:-1], chain[1:]):
            # White halo under dark arrow for instant legibility
            _curved_arrow(ax_hero, w_sub[u_i], w_sub[v_i], color="#FFFFFF", lw=3.0, alpha=0.72, rad=0.0, zorder=6, ms=9.5)
            _curved_arrow(ax_hero, w_sub[u_i], w_sub[v_i], color="#0F172A", lw=1.65, alpha=0.92, rad=0.0, zorder=7, ms=8.5)
        r_pt = w_sub[chain[0]]
        l_pt = w_sub[chain[-1]]
        ax_hero.scatter([r_pt[0]], [r_pt[1]], s=54, marker="D", c="#FFFFFF", edgecolors="#0F172A", linewidths=1.4, zorder=8)
        ax_hero.scatter([l_pt[0]], [l_pt[1]], s=72, marker="^", c=TASK_HEX[TASKS_4[dom_sub[chain[-1]]]], edgecolors="#0F172A", linewidths=1.1, zorder=8)

    # Top Functional Active Native R/W Circuits (Res, OV, QK)
    rw_styles = {
        "Residual": ("#7F1D1D", "-", 0.22),
        "OV": ("#0F766E", "--", -0.22),
        "QK": ("#312E81", "-.", 0.26),
    }
    for cname, (ccol, cls, crad) in rw_styles.items():
        for e in top_rw[cname]:
            _curved_arrow(ax_hero, e["src_xy"], e["dst_xy"], color=ccol, lw=1.25, ls=cls, alpha=0.80, rad=crad, zorder=7, ms=7.2)

    # Auto-placed crisp callout badges for Specialized Task Pockets & Shared Core
    badge_specs = [(0, "DTD Specialized"), (1, "MNIST Hub"), (2, "SVHN Pockets"), (3, "EuroSAT Band"), (10, "Shared Core (3–4 Tasks)")]
    for cid, blabel in badge_specs:
        mc = cat_map == cid
        if mc.sum() < 40:
            continue
        # Use weighted median centroid of largest dense cluster (top-quartile strength within category)
        if cid < 4:
            sc_map = np.where(mc, s_norm[cid], -1.0)
        else:
            sc_map = np.where(mc, s_norm.sum(axis=0), -1.0)
        thresh = np.quantile(sc_map[mc], 0.72)
        m_peak = mc & (sc_map >= thresh)
        bx, by = float(np.median(gx[m_peak])), float(np.median(gy[m_peak]))
        bcol = TASK_HEX[TASKS_4[cid]] if cid < 4 else "#6B21A8"
        ax_hero.text(
            bx, by, blabel, fontsize=8.5, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=bcol, linewidth=1.4, alpha=0.88),
        )

    ax_hero.set_title(
        "A. Four-Task Calling Fields + Trained Shadow Cone Hasse Chains + Active Native R/W Circuits ($\\mathbb{D}^2$)",
        fontsize=11.3, fontweight="bold", pad=8,
    )
    legend_handles = [
        Patch(facecolor=TASK_HEX["DTD"], alpha=0.75, label="DTD (Carmine)"),
        Patch(facecolor=TASK_HEX["MNIST"], alpha=0.75, label="MNIST (Cobalt)"),
        Patch(facecolor=TASK_HEX["SVHN"], alpha=0.75, label="SVHN (Emerald)"),
        Patch(facecolor=TASK_HEX["EuroSAT"], alpha=0.75, label="EuroSAT (Amber)"),
        Patch(facecolor="#D6A3D2", alpha=0.85, label="Multi-Task Shared Core"),
        Line2D([0], [0], color="#0F172A", lw=1.8, marker=">", ms=5, label="Shadow Cone Hasse Chain (Root ◆ -> Leaf ▲)"),
        Line2D([0], [0], color="#7F1D1D", lw=1.4, ls="-", label="Active Residual (W->R)"),
        Line2D([0], [0], color="#0F766E", lw=1.4, ls="--", label="Active OV (W->R)"),
        Line2D([0], [0], color="#312E81", lw=1.4, ls="-.", label="Active QK (W->R)"),
    ]
    ax_hero.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.0, -0.012), ncol=3, fontsize=7.8, framealpha=0.94, edgecolor="#CBD5E1")

    # ---------- PANEL B: TERRITORY MAP (CORE, BRIDGES, SPECIALIZATION) ----------
    terr_rgba = np.ones((*gx.shape, 4), dtype=np.float32)
    terr_rgba[..., :3] = cat_colors
    terr_rgba[~active_any, 3] = 0.0
    ax_terr.set_facecolor("#FAFBFD")
    ax_terr.imshow(terr_rgba, origin="lower", extent=ext, zorder=0)
    _draw_ref_circles(ax_terr, "lorentz", color="#64748B")

    # Overlay Roots (Depth=0) vs Outer Leaves (Depth>=6)
    m_root = depth == 0
    m_leaf_outer = is_leaf & (depth >= 6)
    ax_terr.scatter(w_sub[m_root, 0], w_sub[m_root, 1], s=14, marker="D", c="#FFFFFF", edgecolors="#1E293B", linewidths=0.55, alpha=0.82, zorder=4, label=f"Hasse Roots (d=0, n={int(m_root.sum())})")
    leaf_cols = [TASK_HEX[TASKS_4[d]] for d in dom_sub[m_leaf_outer]]
    ax_terr.scatter(w_sub[m_leaf_outer, 0], w_sub[m_leaf_outer, 1], s=22, marker="^", c=leaf_cols, edgecolors="#0F172A", linewidths=0.55, alpha=0.90, zorder=5, label=f"Outer Leaves (d>=6, n={int(m_leaf_outer.sum())})")

    # Label shared core + major pairwise bridges directly on Panel B
    short_nm = {"DTD": "DTD", "MNIST": "MNIST", "SVHN": "SVHN", "EuroSAT": "Euro"}
    for pidx, (i, j) in enumerate(pair_list):
        mc = cat_map == (4 + pidx)
        sh = float(mc.sum()) / max(tot_act_px, 1)
        if sh >= 0.022:
            bx, by = float(np.median(gx[mc])), float(np.median(gy[mc]))
            ax_terr.text(
                bx, by, f"{short_nm[TASKS_4[i]]}∩{short_nm[TASKS_4[j]]}", fontsize=7.2, fontweight="bold", color="#0F172A",
                ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#475569", lw=0.8, alpha=0.84),
            )
    mc_core = cat_map == 10
    if mc_core.any():
        ax_terr.text(
            float(np.median(gx[mc_core])), float(np.median(gy[mc_core])), "Shared Core\n(3–4 Tasks)",
            fontsize=7.3, fontweight="bold", color="#4A044E", ha="center", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#7E22CE", lw=0.9, alpha=0.86),
        )
    ax_terr.legend(loc="lower right", fontsize=7.2, framealpha=0.90)
    ax_terr.set_title(
        f"B. Shared Core ({core_share*100:.1f}%), Pairwise Bridges ({sum(pair_shares.values())*100:.1f}%) & Specialized Zones",
        fontsize=10.2, fontweight="bold", pad=6,
    )

    # ---------- PANEL C: (SECTOR ANGLE theta, HASSE DEPTH) + ACTIVE CIRCUITS ----------
    jit_d = depth + np.random.default_rng(7).uniform(-0.18, 0.18, size=len(depth))
    mask_wrap = np.abs(theta_sub[erows] - theta_sub[ecols]) < 180.0
    segs_td = np.stack([np.column_stack([theta_sub[erows], jit_d[erows]]), np.column_stack([theta_sub[ecols], jit_d[ecols]])], axis=1)
    if mask_wrap.any():
        ax_hier.add_collection(LineCollection(segs_td[mask_wrap], colors="#94A3B8", linewidths=0.45, alpha=0.22, zorder=1))

    ax_hier.scatter(theta_sub, jit_d, s=19, c=port_rgb, edgecolors="#1E293B", linewidths=0.25, alpha=0.88, zorder=3)

    # Map top active R/W edges where dst_n is in 1024-port ch0 subset (or match nearest subset port in D^2)
    def _nearest_sub(xy: np.ndarray) -> int:
        d2 = ((w_sub - xy[None, :]) ** 2).sum(axis=-1)
        return int(np.argmin(d2))

    for cname, (ccol, cls, _) in rw_styles.items():
        for e in top_rw[cname][:6]:
            si_sub = sub_lookup.get(e["src_n"], _nearest_sub(e["src_xy"]))
            di_sub = sub_lookup.get(e["dst_n"], _nearest_sub(e["dst_xy"]))
            if abs(theta_sub[si_sub] - theta_sub[di_sub]) > 200.0:
                continue
            _curved_arrow(
                ax_hier,
                (theta_sub[si_sub], jit_d[si_sub]),
                (theta_sub[di_sub], jit_d[di_sub]),
                color=ccol, lw=1.15, ls=cls, alpha=0.72, rad=0.14, zorder=5, ms=6.5,
            )

    ax_hier.set_xlim(-184, 184)
    ax_hier.set_ylim(-0.6, max(float(depth.max()), 10.0) + 0.7)
    ax_hier.set_xlabel("Poincare Angular Sector theta (deg)", fontsize=9.2)
    ax_hier.set_ylabel("Shadow Cone Hierarchy Depth (0=Root)", fontsize=9.2)
    ax_hier.set_title("C. Depth vs Angular Sector: Multi-Task Roots to Specialized Leaves & Active R/W Routing", fontsize=10.2, fontweight="bold", pad=6)
    ax_hier.grid(True, alpha=0.24, ls=":")

    fig.suptitle(
        "Four-Task Capability Organization in 2D Hyperbolic Space (MHRON 3.1, j31_full_lor Step 1500)",
        fontsize=14.2, fontweight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.928,
        "Tasks share central inner-ring & bridge manifolds while differentiating into sector-specific outer leaves bound by Shadow Cone Hasse chains and active Res/OV/QK circuits",
        ha="center", va="center", fontsize=10.0, color="#334155", style="italic",
    )

    fig.savefig(args.out)
    plt.close(fig)

    # Summary JSON for factual reporting
    spec_root = {TASKS_4[t]: int((dom_sub[is_root] == t).sum()) for t in range(4)} if is_root.any() else {}
    spec_leaf = {TASKS_4[t]: int((dom_sub[is_leaf] == t).sum()) for t in range(4)} if is_leaf.any() else {}
    summary = {
        "ckpt": args.ckpt,
        "n_grid": int(gx.shape[0]),
        "active_territory_shares": {
            "specialized_1task_total": float(sum(spec_shares.values())),
            "specialized_by_task": spec_shares,
            "pairwise_bridges_total": float(sum(pair_shares.values())),
            "pairwise_bridges_by_pair": pair_shares,
            "shared_core_3_4_tasks": core_share,
        },
        "hasse_1024_ch0": {
            "n_edges_full": dag_info["n_edges_full"],
            "n_edges_hasse": dag_info["n_edges_hasse"],
            "max_depth": dag_info["max_depth"],
            "n_roots_d0": int((depth == 0).sum()),
            "n_leaves_active": int(is_leaf.sum()),
            "n_leaves_outer_d_ge_6": int(m_leaf_outer.sum()),
            "roots_Hport_mean": float(H_sub[depth == 0].mean()),
            "outer_leaves_d_ge_6_Hport_mean": float(H_sub[m_leaf_outer].mean()) if m_leaf_outer.any() else None,
            "roots_dom_task_counts": {TASKS_4[t]: int((dom_sub[depth == 0] == t).sum()) for t in range(4)},
            "outer_leaves_dom_task_counts": {TASKS_4[t]: int((dom_sub[m_leaf_outer] == t).sum()) for t in range(4)},
        },
        "representative_chains": [
            {
                "chain_len": len(c),
                "root_r": float(r_sub[c[0]].item()),
                "leaf_r": float(r_sub[c[-1]].item()),
                "leaf_depth": int(depth[c[-1]]),
                "root_Hport": float(H_sub[c[0]]),
                "leaf_Hport": float(H_sub[c[-1]]),
                "leaf_dom_task": TASKS_4[int(dom_sub[c[-1]])],
            }
            for c in chosen_chains
        ],
        "elapsed_s": time.perf_counter() - t0,
    }
    with open(args.stats_out, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(f"UNIFIED_MAP_DONE -> {args.out} & {args.stats_out} in {summary['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
