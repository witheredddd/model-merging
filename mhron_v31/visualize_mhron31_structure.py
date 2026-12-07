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
from matplotlib.patches import Circle
import numpy as np
import torch
import torch.nn.functional as F

from audit_pretrain_v31b import _extract_rw_and_circuit_tilde
from data_and_heads import TASKS_4
from lorentz_ops_v3 import (
    euc_shadow_cone_exact,
    lorentz_exp_o,
    lorentz_shadow_cone_exact,
    wendland_c2_from_dist_sq,
)
from mhron31_net import MHRON31Net
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import build_or_load_native_kr_l2_features


TASK_COLORS = {
    "DTD": "#d62728",
    "MNIST": "#1f77b4",
    "SVHN": "#2ca02c",
    "EuroSAT": "#9467bd",
}


def _to_poincare_2d(pts: torch.Tensor, geometry: str) -> np.ndarray:
    """Lossless 2D disk projection: w = x / (1 + sqrt(1 + ||x||^2)) for Lorentz; native R^2 for Euclidean."""
    x = pts.detach().float().cpu()
    if geometry == "lorentz":
        p0 = torch.sqrt(1.0 + (x * x).sum(dim=-1, keepdim=True))
        return (x / (1.0 + p0)).numpy()
    return x.numpy()


def _disk_radius(r: float, geometry: str) -> float:
    return math.tanh(0.5 * r) if geometry == "lorentz" else r


def _draw_ref_circles(ax, geometry: str, r_max_view: float = 3.55, color: str = "#888888"):
    for r_ring, ls, alpha in ((0.5, ":", 0.55), (1.0, "--", 0.45), (2.0, "--", 0.45), (3.0, "--", 0.45), (3.5, "-", 0.65)):
        rr = _disk_radius(r_ring, geometry)
        ax.add_patch(Circle((0.0, 0.0), rr, fill=False, color=color, lw=0.9 if r_ring < 3.5 else 1.2, ls=ls, alpha=alpha, zorder=1))
        if r_ring in (0.5, 1.0, 2.0, 3.0):
            ax.text(rr * 0.707, rr * 0.707, f"r={r_ring:g}", fontsize=7, color="#555555", ha="left", va="bottom", alpha=0.85)
    lim = _disk_radius(r_max_view, geometry) * 1.03 if geometry == "euclidean" else 1.02
    if geometry == "lorentz":
        ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, color="#222222", lw=1.4, zorder=2))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", "box")
    ax.set_xticks([])
    ax.set_yticks([])


def _load_calib_cpu(calib_path: str = "/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt") -> NativeCircuitCalibrator:
    return NativeCircuitCalibrator.load_or_build(
        clip_visual=None,
        calib_images=None,
        calib_meta={},
        cache_path=calib_path,
        rank_res=16,
        rank_ov=16,
        rank_qk=16,
    )


def _load_clip_visual_cpu():
    import sys
    merging_root = "/root/autodl-tmp/merging-fr"
    if merging_root not in sys.path:
        sys.path.insert(0, merging_root)
    from src.models.modeling import ImageEncoder
    enc = ImageEncoder("ViT-B-16", keep_lang=False)
    enc.model.eval()
    return enc.model.visual


def _build_net_from_ckpt(ckpt_path: str, clip_visual, calib, device: torch.device, quad_override: int = 256) -> Tuple[MHRON31Net, dict, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    margs = ckpt["args"]
    dir_init = str(margs.get("dir_init_mode", "native_kr_l2_bal"))
    native_feats = build_or_load_native_kr_l2_features(clip_visual, calib)
    seed = int(margs.get("seed", 42))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = MHRON31Net(
        clip_visual.to(device),
        calib,
        num_tasks=4,
        geom_dim=int(margs["geom_dim"]),
        num_quad=int(margs["num_quad"]),
        geometry=margs["geometry"],
        geom_v31=int(margs["geom_v31"]),
        field_v31=int(margs["field_v31"]),
        r0_cone=float(margs["r0_cone"]),
        mu_min=float(margs["mu_min"]),
        rho_max_v31=float(margs["rho_max_v31"]),
        cone_tau_mode=str(margs.get("cone_tau_mode", "abs")),
        dir_init_mode=dir_init,
        native_feats=native_feats,
        use_cone=bool(margs["use_cone"]),
        use_res_native=bool(margs["use_res_native"]),
        use_ov=bool(margs["use_ov"]),
        use_qk=bool(margs["use_qk"]),
        use_local=bool(margs["use_local"]),
        use_checkpoint=False,
    ).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    net.set_eval_quadrature(quad_override)
    return net, margs, ckpt


@torch.no_grad()
def _compute_port_usage(net: MHRON31Net, pR: torch.Tensor, phi_R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    L, M, C = net.L, net.M, net.M_ch
    A = torch.stack([net.compute_task_field(t) for t in range(4)], dim=0)  # [4, Q, C]
    u = torch.einsum("lmcq,q,tqc->tlmc", phi_R, net.quad_w, A.abs())       # [4, L, M, C]
    u_tot = u.sum(dim=0)                                                   # [L, M, C]
    p_port = u / (u_tot.unsqueeze(0) + 1e-12)
    H_port = -(p_port * torch.log(p_port + 1e-12)).sum(dim=0) / math.log(4.0)
    dom_task = torch.argmax(u, dim=0)
    return u_tot, H_port, dom_task


@torch.no_grad()
def _compute_dag_and_hasse(x: torch.Tensor, r_sub: torch.Tensor, geometry: str, r0_val: float) -> dict:
    """Exact shadow cone DAG + exact Transitive Reduction (Hasse covering skeleton)."""
    n = int(x.shape[0])
    x64 = x.double()
    cone_fn = lorentz_shadow_cone_exact if geometry == "lorentz" else euc_shadow_cone_exact
    E = cone_fn(x64.unsqueeze(1), x64.unsqueeze(0), r0=r0_val, eps_u=0.0)
    Adj = E > 0
    Adj.fill_diagonal_(False)

    Adj_f = Adj.float()
    two_hop = (Adj_f @ Adj_f) > 0
    # Transitive reduction (exact in transitive DAGs; also remove any shortcut covered by >=2-hop paths)
    Hasse = Adj & (~two_hop)

    # Longest path depth on Hasse / Adj
    depth = torch.zeros(n, dtype=torch.long, device=x.device)
    zeros_mat = torch.zeros((n, n), dtype=torch.long, device=x.device)
    for _ in range(n):
        cand = torch.where(Hasse, depth.unsqueeze(1) + 1, zeros_mat).max(dim=0).values
        nd = torch.maximum(depth, cand)
        if torch.equal(nd, depth):
            break
        depth = nd

    in_deg_h = Hasse.sum(dim=0)
    out_deg_h = Hasse.sum(dim=1)
    in_deg_a = Adj.sum(dim=0)
    out_deg_a = Adj.sum(dim=1)
    return {
        "Adj": Adj.cpu(),
        "Hasse": Hasse.cpu(),
        "depth": depth.cpu(),
        "n_edges_full": int(Adj.sum().item()),
        "n_edges_hasse": int(Hasse.sum().item()),
        "max_depth": int(depth.max().item()),
        "mean_depth": float(depth.float().mean().item()),
        "n_roots_active": int(((in_deg_a == 0) & (out_deg_a > 0)).sum().item()),
        "n_leaves_active": int(((out_deg_a == 0) & (in_deg_a > 0)).sum().item()),
        "n_intermediate": int(((in_deg_a > 0) & (out_deg_a > 0)).sum().item()),
        "n_isolated": int(((in_deg_a == 0) & (out_deg_a == 0)).sum().item()),
        "hasse_outdeg_mean": float(out_deg_h.float().mean().item()),
        "hasse_indeg_mean": float(in_deg_h.float().mean().item()),
    }


def _shadow_cone_boundary_curve(p_src: torch.Tensor, geometry: str, r0_val: float, r_outer: float = 3.55, n_pts: int = 120) -> np.ndarray:
    """Sample the two boundary rays of the exact shadow cone in tangent space of p_src -> Poincaré/Euclidean coords."""
    x = p_src.detach().double()
    r_a = math.asinh(float(x.norm().item())) if geometry == "lorentz" else float(x.norm().item())
    if r_a <= r0_val + 1e-4:
        return np.zeros((0, 2))
    n_a = x / x.norm().clamp_min(1e-12)
    xi = torch.tensor([-n_a[1], n_a[0]], dtype=torch.float64, device=x.device)
    if geometry == "lorentz":
        psi = math.asin(min(0.999999, math.sinh(r0_val) / math.sinh(r_a)))
    else:
        psi = math.asin(min(0.999999, r0_val / r_a))
    deltas = torch.linspace(0.0, max(0.2, r_outer - r_a + 0.5), n_pts, dtype=torch.float64, device=x.device)
    curves = []
    for sign in (-1.0, 1.0):
        th = sign * psi
        if geometry == "lorentz":
            pts = (
                torch.cosh(deltas).unsqueeze(-1) * math.sinh(r_a) * n_a.unsqueeze(0)
                + torch.sinh(deltas).unsqueeze(-1) * (math.cos(th) * math.cosh(r_a) * n_a.unsqueeze(0) + math.sin(th) * xi.unsqueeze(0))
            )
            r_pts = torch.arcsinh(pts.norm(dim=-1))
            pts = pts[r_pts <= r_outer]
        else:
            pts = x.unsqueeze(0) + deltas.unsqueeze(-1) * (math.cos(th) * n_a.unsqueeze(0) + math.sin(th) * xi.unsqueeze(0))
            pts = pts[pts.norm(dim=-1) <= r_outer]
        curves.append(_to_poincare_2d(pts.float(), geometry))
    if curves[0].shape[0] == 0 or curves[1].shape[0] == 0:
        return np.zeros((0, 2))
    return np.vstack([curves[0][::-1], curves[1]])


@torch.no_grad()
def _compute_fig1_and_save(nets: dict, out_dir: str) -> dict:
    net_lor = nets["j31_full_lor"]
    net_euc = nets["j31_full_euc"]
    net_geo = nets["j31_geo_lor"]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.2), dpi=240)
    rng = np.random.default_rng(42)
    stats = {}

    for tag, net, ax_row in (
        ("j31_full_lor", net_lor, axes[0]),
        ("j31_full_euc", net_euc, None),
        ("j31_geo_lor", net_geo, None),
    ):
        _, pR, pW = net.encode_ports()
        geo = net.build_support_context(pR, pW)
        u_tot, H_port, dom_task = _compute_port_usage(net, pR, geo["phi_R"])
        rR = net._radius(pR).reshape(-1).cpu().numpy()
        rW = net._radius(pW).reshape(-1).cpu().numpy()
        wR = _to_poincare_2d(pR.reshape(-1, 2), net.geometry)
        wW = _to_poincare_2d(pW.reshape(-1, 2), net.geometry)
        stats[tag] = {
            "rR_p05_p50_p95": [float(np.quantile(rR, 0.05)), float(np.median(rR)), float(np.quantile(rR, 0.95))],
            "rW_p05_p50_p95": [float(np.quantile(rW, 0.05)), float(np.median(rW)), float(np.quantile(rW, 0.95))],
            "layer_rR_mean": [float(net._radius(pR).view(net.L, net.M, net.M_ch)[l].mean().item()) for l in range(net.L)],
        }

    # Subsample 8192 R & W ports for crisp scatter over all 98,304 ports
    _, pR_l, pW_l = net_lor.encode_ports()
    geo_l = net_lor.build_support_context(pR_l, pW_l)
    u_l, H_l, dom_l = _compute_port_usage(net_lor, pR_l, geo_l["phi_R"])
    wR_l = _to_poincare_2d(pR_l.reshape(-1, 2), "lorentz")
    wW_l = _to_poincare_2d(pW_l.reshape(-1, 2), "lorentz")
    n_tot = wR_l.shape[0]
    sub_idx = rng.choice(n_tot, size=min(6000, n_tot), replace=False)

    # Panel (0,0): R vs W role distribution in Poincare Disk
    ax = axes[0, 0]
    _draw_ref_circles(ax, "lorentz")
    ax.scatter(wW_l[sub_idx, 0], wW_l[sub_idx, 1], s=4, c="#ff7f0e", alpha=0.35, label="Write ports (6k/98k)", rasterized=True)
    ax.scatter(wR_l[sub_idx, 0], wR_l[sub_idx, 1], s=4, c="#1f77b4", alpha=0.35, label="Read ports (6k/98k)", rasterized=True)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    ax.set_title("j31_full_lor: R/W Ports in Poincare Disk D^2", fontsize=10.5)

    # Panel (0,1): Colored by ViT block B5..B12
    ax = axes[0, 1]
    _draw_ref_circles(ax, "lorentz")
    blk_ids = torch.arange(net_lor.L).view(net_lor.L, 1, 1).expand(net_lor.L, net_lor.M, net_lor.M_ch).reshape(-1).numpy()
    sc1 = ax.scatter(wR_l[sub_idx, 0], wR_l[sub_idx, 1], s=5, c=blk_ids[sub_idx] + 5, cmap="plasma", alpha=0.55, rasterized=True)
    cb1 = plt.colorbar(sc1, ax=ax, fraction=0.045, pad=0.02)
    cb1.set_label("ViT Block (B5..B12)", fontsize=8)
    ax.set_title("Read Ports Colored by ViT Block Depth", fontsize=10.5)

    # Panel (0,2): Colored by Task-Sharing Entropy H_port
    ax = axes[0, 2]
    _draw_ref_circles(ax, "lorentz")
    H_flat = H_l.reshape(-1).cpu().numpy()
    u_flat = u_l.reshape(-1).cpu().numpy()
    sizes = 2.0 + 18.0 * np.clip(u_flat[sub_idx] / (np.quantile(u_flat, 0.95) + 1e-8), 0.0, 1.0)
    sc2 = ax.scatter(wR_l[sub_idx, 0], wR_l[sub_idx, 1], s=sizes, c=H_flat[sub_idx], cmap="coolwarm", vmin=0.45, vmax=1.0, alpha=0.65, rasterized=True)
    cb2 = plt.colorbar(sc2, ax=ax, fraction=0.045, pad=0.02)
    cb2.set_label("H_port (0=Spec, 1=Shared)", fontsize=8)
    ax.set_title("Read Ports: H_port & Calling Flux (size)", fontsize=10.5)

    # Panel (1,0): j31_full_euc R/W Ports colored by H_port in R^2
    ax = axes[1, 0]
    _draw_ref_circles(ax, "euclidean")
    _, pR_e, _ = net_euc.encode_ports()
    geo_e = net_euc.build_support_context(pR_e, net_euc.encode_ports()[2])
    u_e, H_e, _ = _compute_port_usage(net_euc, pR_e, geo_e["phi_R"])
    wR_e = _to_poincare_2d(pR_e.reshape(-1, 2), "euclidean")
    H_ef = H_e.reshape(-1).cpu().numpy()
    u_ef = u_e.reshape(-1).cpu().numpy()
    sz_e = 2.0 + 18.0 * np.clip(u_ef[sub_idx] / (np.quantile(u_ef, 0.95) + 1e-8), 0.0, 1.0)
    sc3 = ax.scatter(wR_e[sub_idx, 0], wR_e[sub_idx, 1], s=sz_e, c=H_ef[sub_idx], cmap="coolwarm", vmin=0.45, vmax=1.0, alpha=0.65, rasterized=True)
    plt.colorbar(sc3, ax=ax, fraction=0.045, pad=0.02)
    ax.set_title("j31_full_euc: Read Ports in R^2 (H_port)", fontsize=10.5)

    # Panel (1,1): j31_geo_lor (field_v31=0) colored by H_port
    ax = axes[1, 1]
    _draw_ref_circles(ax, "lorentz")
    _, pR_g, _ = net_geo.encode_ports()
    geo_g = net_geo.build_support_context(pR_g, net_geo.encode_ports()[2])
    u_g, H_g, _ = _compute_port_usage(net_geo, pR_g, geo_g["phi_R"])
    wR_g = _to_poincare_2d(pR_g.reshape(-1, 2), "lorentz")
    H_gf = H_g.reshape(-1).cpu().numpy()
    u_gf = u_g.reshape(-1).cpu().numpy()
    sz_g = 2.0 + 18.0 * np.clip(u_gf[sub_idx] / (np.quantile(u_gf, 0.95) + 1e-8), 0.0, 1.0)
    sc4 = ax.scatter(wR_g[sub_idx, 0], wR_g[sub_idx, 1], s=sz_g, c=H_gf[sub_idx], cmap="coolwarm", vmin=0.45, vmax=1.0, alpha=0.65, rasterized=True)
    plt.colorbar(sc4, ax=ax, fraction=0.045, pad=0.02)
    ax.set_title("j31_geo_lor (field=0): Read Ports in D^2 (H_port)", fontsize=10.5)

    # Panel (1,2): Radial density comparison across 3 models + Step 0
    ax = axes[1, 2]
    ckpt0 = torch.load("checkpoints/j31_full_lor_step0000.pt", map_location=pR_l.device, weights_only=False)
    st_save = {k: v.clone() for k, v in net_lor.state_dict().items()}
    net_lor.load_state_dict(ckpt0["state_dict"])
    _, pR_0, _ = net_lor.encode_ports()
    r_0 = net_lor._radius(pR_0).reshape(-1).cpu().numpy()
    net_lor.load_state_dict(st_save)

    r_l = net_lor._radius(pR_l).reshape(-1).cpu().numpy()
    r_e = net_euc._radius(pR_e).reshape(-1).cpu().numpy()
    r_g = net_geo._radius(pR_g).reshape(-1).cpu().numpy()
    bins = np.linspace(0.55, 3.50, 36)
    ax.hist(r_0, bins=bins, density=True, histtype="step", lw=1.8, ls="--", color="#555555", label=f"Step 0 (med={np.median(r_0):.2f})")
    ax.hist(r_l, bins=bins, density=True, histtype="step", lw=2.0, color="#d62728", label=f"full_lor (med={np.median(r_l):.2f})")
    ax.hist(r_e, bins=bins, density=True, histtype="step", lw=1.8, color="#1f77b4", label=f"full_euc (med={np.median(r_e):.2f})")
    ax.hist(r_g, bins=bins, density=True, histtype="step", lw=1.8, color="#2ca02c", label=f"geo_lor (med={np.median(r_g):.2f})")
    ax.axvline(0.5, color="#888888", ls=":", lw=1.1, label="r0=0.5")
    ax.set_xlabel("Geodesic Radius r", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.set_title("Geodesic Radius Distribution (98,304 Read Ports)", fontsize=10.5)
    ax.legend(fontsize=8)

    fig.suptitle("Fig 1. True 2D Read/Write Port Geometry & Functional Sharing Structure (Step 1500)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "mhron31_fig1_poincare_ports.png"))
    plt.close(fig)
    return stats


@torch.no_grad()
def _compute_fig2_and_save(nets: dict, out_dir: str) -> dict:
    net_lor = nets["j31_full_lor"]
    net_euc = nets["j31_full_euc"]
    dev = net_lor.quad_z.device

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 12.2), dpi=240)
    stats = {}

    for col, (tag, net) in enumerate((("j31_full_lor", net_lor), ("j31_full_euc", net_euc))):
        _, pR, _ = net.encode_ports()
        geo = net.build_support_context(pR, net.encode_ports()[2])
        u_tot, H_port, _ = _compute_port_usage(net, pR, geo["phi_R"])

        pR_ch0 = pR.view(net.N, net.M_ch, 2)[:, 0, :]
        r_ch0 = net._radius(pR_ch0).reshape(-1)
        H_ch0 = H_port.view(net.N, net.M_ch)[:, 0]
        idx0 = torch.randperm(net.N, generator=torch.Generator(device="cpu").manual_seed(0))[:1024].to(dev)
        x_sub = pR_ch0[idx0]
        r_sub = r_ch0[idx0]
        H_sub = H_ch0[idx0].cpu().numpy()

        dag_info = _compute_dag_and_hasse(x_sub, r_sub, net.geometry, net.r0_cone)
        stats[tag] = {
            k: v for k, v in dag_info.items() if k not in ("Adj", "Hasse", "depth")
        }
        w_sub = _to_poincare_2d(x_sub, net.geometry)
        hasse = dag_info["Hasse"].numpy()
        depth = dag_info["depth"].numpy()
        r_np = r_sub.cpu().numpy()

        # Panel top: Transitive reduction Hasse skeleton in D^2 / R^2 + 3 longest chains + cone curves
        ax = axes[0, col]
        _draw_ref_circles(ax, net.geometry)
        erows, ecols = np.where(hasse)
        segs = np.stack([w_sub[erows], w_sub[ecols]], axis=1)
        if len(segs) > 0:
            lc = LineCollection(segs, colors="#4c72b0" if col == 0 else "#55a868", linewidths=0.45, alpha=0.22, zorder=2)
            ax.add_collection(lc)

        # Pick 3 long chains from max-depth nodes tracing parents backward along Hasse
        chain_colors = ["#d62728", "#ff7f0e", "#9467bd"]
        top_nodes = np.argsort(-depth)
        chosen_chains = []
        used_roots = set()
        for cand_leaf in top_nodes:
            if depth[cand_leaf] < 3:
                break
            chain = [int(cand_leaf)]
            cur = int(cand_leaf)
            while True:
                parents = np.where(hasse[:, cur])[0]
                if len(parents) == 0:
                    break
                cur = int(parents[np.argmin(depth[parents])])
                chain.append(cur)
            root = chain[-1]
            if root not in used_roots or len(chosen_chains) == 0:
                used_roots.add(root)
                chosen_chains.append(chain[::-1])
            if len(chosen_chains) >= 3:
                break

        stats[tag]["example_chain_lengths"] = [len(c) for c in chosen_chains]
        for ci, chain in enumerate(chosen_chains):
            cc = chain_colors[ci % len(chain_colors)]
            # Cone boundary of chain root
            curve = _shadow_cone_boundary_curve(x_sub[chain[0]], net.geometry, net.r0_cone)
            if curve.shape[0] > 0:
                ax.plot(curve[:, 0], curve[:, 1], color=cc, ls="--", lw=1.0, alpha=0.65, zorder=3)
            cpts = w_sub[chain]
            ax.plot(cpts[:, 0], cpts[:, 1], color=cc, lw=2.0, marker="o", ms=4.5, zorder=5, label=f"Chain {ci+1} (len={len(chain)})")

        sc = ax.scatter(w_sub[:, 0], w_sub[:, 1], s=14, c=depth, cmap="viridis", alpha=0.75, zorder=4)
        plt.colorbar(sc, ax=ax, fraction=0.045, pad=0.02, label="Hasse Depth")
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.88)
        ax.set_title(
            f"{tag}: Hasse Reduction Skeleton\n(Full={dag_info['n_edges_full']:,} -> Hasse={dag_info['n_edges_hasse']:,}, depth={dag_info['max_depth']})",
            fontsize=10.5,
        )

        # Panel bottom: (polar angle theta, Hasse depth) colored by H_port
        ax_b = axes[1, col]
        theta_deg = np.degrees(np.arctan2(w_sub[:, 1], w_sub[:, 0]))
        jit_d = depth + np.random.default_rng(col).uniform(-0.18, 0.18, size=len(depth))
        if len(segs) > 0:
            segs_td = np.stack(
                [np.column_stack([theta_deg[erows], jit_d[erows]]), np.column_stack([theta_deg[ecols], jit_d[ecols]])],
                axis=1,
            )
            mask_wrap = np.abs(theta_deg[erows] - theta_deg[ecols]) < 180.0
            lc_b = LineCollection(segs_td[mask_wrap], colors="#888888", linewidths=0.35, alpha=0.14, zorder=1)
            ax_b.add_collection(lc_b)
        sc_b = ax_b.scatter(theta_deg, jit_d, s=16, c=H_sub, cmap="coolwarm", vmin=0.5, vmax=1.0, alpha=0.8, zorder=3)
        plt.colorbar(sc_b, ax=ax_b, fraction=0.045, pad=0.02, label="H_port (Task Sharedness)")
        ax_b.set_xlim(-185, 185)
        ax_b.set_ylim(-0.6, max(depth.max(), 4) + 0.8)
        ax_b.set_xlabel("Angular Sector theta (deg)", fontsize=9)
        ax_b.set_ylabel("Hierarchy Depth (0 = Root, higher = Leaf)", fontsize=9)
        ax_b.set_title(f"{tag}: Sector-Hierarchy Coordinate (roots={dag_info['n_roots_active']}, leaves={dag_info['n_leaves_active']})", fontsize=10)

    fig.suptitle("Fig 2. Exact Shadow Cone DAG (r0=0.5) & Hasse Transitive Reduction (1,024 ch0 Read Ports)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "mhron31_fig2_cone_dag_hasse.png"))
    plt.close(fig)
    return stats


@torch.no_grad()
def _compute_fig3_and_save(nets: dict, out_dir: str) -> dict:
    net_lor = nets["j31_full_lor"]
    net_euc = nets["j31_full_euc"]
    dev = net_lor.quad_z.device

    _, pR_l, pW_l = net_lor.encode_ports()
    geo_l = net_lor.build_support_context(pR_l, pW_l)
    net_lor.support_mode = "drop_H"
    geo_L_l = net_lor.build_support_context(pR_l, pW_l)
    net_lor.support_mode = "drop_L"
    geo_H_l = net_lor.build_support_context(pR_l, pW_l)
    net_lor.support_mode = "mix"

    # Pick 192 ch0 Read ports evenly sorted by (8 angular sectors, radius)
    idx_sub = torch.randperm(net_lor.N, generator=torch.Generator(device="cpu").manual_seed(7))[:192].to(dev)
    pR_sub = pR_l.view(net_lor.N, net_lor.M_ch, 2)[idx_sub, 0, :]
    r_sub = net_lor._radius(pR_sub).cpu().numpy()
    th_sub = np.arctan2(pR_sub[:, 1].cpu().numpy(), pR_sub[:, 0].cpu().numpy())
    sector = np.floor((th_sub + math.pi) / (2 * math.pi) * 8.0).astype(int)
    order = np.lexsort((r_sub, sector))
    idx_ord = idx_sub[torch.tensor(order, device=dev)]

    qw = net_lor.quad_w.view(1, -1)
    sqrt_qw = torch.sqrt(qw)

    def _gram_cos(mat_full: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        m = mat_full.view(net_lor.N, net_lor.M_ch, -1)[idx_ord, 0, :] * sqrt_qw
        m_n = F.normalize(m, p=2, dim=-1, eps=1e-12)
        cos_m = (m_n @ m_n.t()).clamp(0.0, 1.0).cpu().numpy()
        svals = torch.linalg.svdvals(m.float()).cpu().numpy()
        return cos_m, svals

    cos_phi, sv_phi = _gram_cos(geo_l["phi_R"])
    cos_L, sv_L = _gram_cos(geo_L_l["phi_R"])
    cos_H, sv_H = _gram_cos(geo_H_l["phi_R"])

    # Also get Euclidean singular values for comparison
    _, pR_e, pW_e = net_euc.encode_ports()
    geo_e = net_euc.build_support_context(pR_e, pW_e)
    idx_sub_e = torch.randperm(net_euc.N, generator=torch.Generator(device="cpu").manual_seed(7))[:192].to(dev)
    m_e = geo_e["phi_R"].view(net_euc.N, net_euc.M_ch, -1)[idx_sub_e, 0, :] * torch.sqrt(net_euc.quad_w.view(1, -1))
    sv_phi_e = torch.linalg.svdvals(m_e.float()).cpu().numpy()
    m_en = F.normalize(m_e, p=2, dim=-1, eps=1e-12)
    cos_phi_e = (m_en @ m_en.t()).clamp(0.0, 1.0).cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.2), dpi=240)
    for ax, mat, title in (
        (axes[0, 0], cos_phi, "j31_full_lor: Combined Support phi_R Overlap"),
        (axes[0, 1], cos_L, "j31_full_lor: Local Support (1-g) Lhat_R Overlap"),
        (axes[1, 0], cos_H, "j31_full_lor: Soft Cone g Hhat_R Overlap"),
    ):
        im = ax.imshow(mat, cmap="magma", vmin=0.0, vmax=1.0, aspect="auto")
        # Draw sector boundaries
        sec_ord = sector[order]
        for s_id in range(1, 8):
            pos = np.searchsorted(sec_ord, s_id)
            ax.axhline(pos - 0.5, color="#00ffff", lw=0.6, alpha=0.5)
            ax.axvline(pos - 0.5, color="#00ffff", lw=0.6, alpha=0.5)
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="nu0 Cosine Similarity")
        ax.set_xlabel("Read Ports Sorted by (Sector, Radius r)", fontsize=9)
        ax.set_ylabel("Read Ports Sorted by (Sector, Radius r)", fontsize=9)
        ax.set_title(title, fontsize=10.5)

    # Panel (1,1): Normalized singular value decay of support matrices
    ax_s = axes[1, 1]
    k_ax = np.arange(1, 65)
    for label, sv, col, ls in (
        ("Lor phi_R", sv_phi, "#d62728", "-"),
        ("Lor Lhat_R", sv_L, "#ff7f0e", "--"),
        ("Lor Hhat_R", sv_H, "#9467bd", "-."),
        ("Euc phi_R", sv_phi_e, "#1f77b4", "-"),
    ):
        e_norm = (sv[:64] ** 2) / max(float((sv ** 2).sum()), 1e-12)
        erank = float((sv ** 2).sum() ** 2 / max((sv ** 4).sum(), 1e-24))
        ax_s.semilogy(k_ax, e_norm + 1e-8, color=col, ls=ls, lw=2.0, label=f"{label} (erank={erank:.2f})")
    ax_s.set_xlabel("Singular Mode Index", fontsize=9)
    ax_s.set_ylabel("Normalized Energy Fraction (log)", fontsize=9)
    ax_s.set_title("Support Matrix Spectral Decay & Effective Rank", fontsize=10.5)
    ax_s.grid(True, alpha=0.3)
    ax_s.legend(fontsize=8.5)

    fig.suptitle("Fig 3. Multi-Scale Port Support Overlap Heatmaps & Effective-Rank Spectrum", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "mhron31_fig3_support_overlap.png"))
    plt.close(fig)

    tri = np.triu_indices_from(cos_phi, k=1)
    return {
        "lor_phi_cos_mean": float(cos_phi[tri].mean()),
        "lor_phi_cos_p95": float(np.quantile(cos_phi[tri], 0.95)),
        "lor_L_cos_mean": float(cos_L[tri].mean()),
        "lor_H_cos_mean": float(cos_H[tri].mean()),
        "euc_phi_cos_mean": float(cos_phi_e[tri].mean()),
    }


@torch.no_grad()
def _compute_fig4_and_save(nets: dict, clip_visual, calib, out_dir: str) -> dict:
    """
    Fig 4 (Cross-Audit with Fig 2): Map causal native couplings W_src(k) -> R_dst(l) (k < l)
    onto the learned 2D geometry and compute unbiased 4-regime distributions (Same-Tier Local,
    Cross-Tier Outward, Cross-Tier Inward, Cross-Sector Angular Bridge) for:
      - Random causal pair baseline
      - Top-1% Intrinsic Native couplings (Residual / OV / QK)
      - Top-1% Functionally Active Geometric-Circuit couplings (native * <phi_R, phi_W>_nu0)
    evaluated at both Step 0 and Step 1500.
    """
    net_lor = nets["j31_full_lor"]
    dev = net_lor.quad_z.device

    # Extract causal 28-pair sample (seed=2026, 4096 per (k, l) -> 114,688 edges)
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
    s_res_all, s_ov_all, s_qk_all = [], [], []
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
            s_res_all.append(sr)
            s_ov_all.append(so)
            s_qk_all.append(sq)

    src_cat = torch.cat(src_all, dim=0)
    dst_cat = torch.cat(dst_all, dim=0)
    sc_map = {
        "Residual": torch.cat(s_res_all, dim=0),
        "OV": torch.cat(s_ov_all, dim=0),
        "QK": torch.cat(s_qk_all, dim=0),
    }

    def _audit_state(net: MHRON31Net, state_dict: dict) -> dict:
        net.load_state_dict(state_dict)
        net.eval()
        _, pR, pW = net.encode_ports()
        geo = net.build_support_context(pR, pW)
        # Focus ch0 for crisp R/W geometric coordinates, and ch-mean support overlap for functional coupling
        pR0 = pR[:, 0, :]
        pW0 = pW[:, 0, :]
        rR0 = net._radius(pR0)
        rW0 = net._radius(pW0)
        uR0 = F.normalize(net._log_o(pR0), p=2, dim=-1, eps=1e-12)
        uW0 = F.normalize(net._log_o(pW0), p=2, dim=-1, eps=1e-12)

        phiR_f = geo["phi_R"].view(net.N, net.M_ch, net.num_quad)
        phiW_f = geo["phi_W"].view(net.N, net.M_ch, net.num_quad)
        qw = net.quad_w.view(1, 1, net.num_quad)

        # Compute edge properties in chunks to keep memory tiny
        n_edges = src_cat.shape[0]
        dr_list, dth_list, sup0_list, supm_list, fcone_list, rcone_list = [], [], [], [], [], []
        cone_fn = lorentz_shadow_cone_exact if net.geometry == "lorentz" else euc_shadow_cone_exact
        for i0 in range(0, n_edges, 16384):
            s_i = src_cat[i0 : i0 + 16384]
            d_i = dst_cat[i0 : i0 + 16384]
            pw_i = pW0[s_i]
            pr_i = pR0[d_i]
            dr_list.append(rR0[d_i] - rW0[s_i])
            cos_u = (uR0[d_i] * uW0[s_i]).sum(dim=-1).clamp(-1.0, 1.0)
            dth_list.append(torch.acos(cos_u) * (180.0 / math.pi))
            sup_ch = (phiR_f[d_i] * phiW_f[s_i] * qw).sum(dim=-1)
            sup0_list.append(sup_ch[:, 0])
            supm_list.append(sup_ch.mean(dim=-1))
            fcone_list.append(cone_fn(pw_i.double(), pr_i.double(), r0=net.r0_cone, eps_u=0.0) > 0.0)
            rcone_list.append(cone_fn(pr_i.double(), pw_i.double(), r0=net.r0_cone, eps_u=0.0) > 0.0)

        dr = torch.cat(dr_list, dim=0)
        dth = torch.cat(dth_list, dim=0)
        sup0 = torch.cat(sup0_list, dim=0)
        supm = torch.cat(supm_list, dim=0)
        fcone = torch.cat(fcone_list, dim=0)
        rcone = torch.cat(rcone_list, dim=0)

        def _regime_dict(mask: torch.Tensor) -> dict:
            m_same_tier_local = (dr.abs() <= 0.5) & (dth < 30.0)
            m_cross_out = (dr > 0.5) & (dth < 30.0)
            m_cross_in = (dr < -0.5) & (dth < 30.0)
            m_cross_sec = dth >= 30.0
            m_mid_sec = (dth >= 30.0) & (dth < 90.0)
            m_opp_sec = dth >= 90.0
            return {
                "n": int(mask.sum().item()),
                "frac_same_tier_local": float(m_same_tier_local[mask].float().mean().item()),
                "frac_cross_tier_outward": float(m_cross_out[mask].float().mean().item()),
                "frac_cross_tier_inward": float(m_cross_in[mask].float().mean().item()),
                "frac_cross_sector_ge30": float(m_cross_sec[mask].float().mean().item()),
                "frac_cross_sector_30_90": float(m_mid_sec[mask].float().mean().item()),
                "frac_cross_sector_ge90": float(m_opp_sec[mask].float().mean().item()),
                "frac_exact_fwd_cone": float(fcone[mask].float().mean().item()),
                "frac_exact_rev_cone": float(rcone[mask].float().mean().item()),
                "mean_sup_overlap_ch0": float(sup0[mask].mean().item()),
                "mean_sup_overlap_allch": float(supm[mask].mean().item()),
                "mean_abs_dr": float(dr[mask].abs().mean().item()),
                "mean_dth_deg": float(dth[mask].mean().item()),
            }

        k_top = max(1, n_edges // 100)  # Top 1%
        res_state = {
            "random_baseline": _regime_dict(torch.ones(n_edges, dtype=torch.bool, device=dev)),
            "circuits": {},
        }
        top_edges = {}
        for cname, raw_sc in sc_map.items():
            idx_int = torch.topk(raw_sc, k=k_top, largest=True).indices
            m_int = torch.zeros(n_edges, dtype=torch.bool, device=dev)
            m_int[idx_int] = True

            func_sc = raw_sc * supm
            idx_fun = torch.topk(func_sc, k=k_top, largest=True).indices
            m_fun = torch.zeros(n_edges, dtype=torch.bool, device=dev)
            m_fun[idx_fun] = True

            res_state["circuits"][cname] = {
                "top1pct_intrinsic_native": _regime_dict(m_int),
                "top1pct_functional_active": _regime_dict(m_fun),
            }
            top_edges[cname] = {
                "intrinsic_src": src_cat[idx_int[:80]].cpu().numpy(),
                "intrinsic_dst": dst_cat[idx_int[:80]].cpu().numpy(),
                "functional_src": src_cat[idx_fun[:80]].cpu().numpy(),
                "functional_dst": dst_cat[idx_fun[:80]].cpu().numpy(),
            }
        return res_state, top_edges, pR0, pW0

    ckpt0 = torch.load("checkpoints/j31_full_lor_step0000.pt", map_location=dev, weights_only=False)
    ckpt1500 = torch.load("checkpoints/j31_full_lor_last.pt", map_location=dev, weights_only=False)
    lor_step0, _, _, _ = _audit_state(net_lor, ckpt0["state_dict"])
    lor_step1500, lor_top_edges, pR_lor, pW_lor = _audit_state(net_lor, ckpt1500["state_dict"])

    net_euc = nets["j31_full_euc"]
    ckpt_e0 = torch.load("checkpoints/j31_full_euc_step0000.pt", map_location=dev, weights_only=False)
    ckpt_e1500 = torch.load("checkpoints/j31_full_euc_last.pt", map_location=dev, weights_only=False)
    euc_step0, _, _, _ = _audit_state(net_euc, ckpt_e0["state_dict"])
    euc_step1500, _, _, _ = _audit_state(net_euc, ckpt_e1500["state_dict"])

    # Also compute Hasse skeleton on ch0 1024 subset for overlay in Fig 4 panels 0..2
    idx0_dag = torch.randperm(net_lor.N, generator=torch.Generator(device="cpu").manual_seed(0))[:1024].to(dev)
    dag_lor = _compute_dag_and_hasse(pR_lor[idx0_dag], net_lor._radius(pR_lor[idx0_dag]), "lorentz", net_lor.r0_cone)
    w_dag = _to_poincare_2d(pR_lor[idx0_dag], "lorentz")
    hasse_mat = dag_lor["Hasse"].numpy()
    hrows, hcols = np.where(hasse_mat)
    hasse_segs = np.stack([w_dag[hrows], w_dag[hcols]], axis=1)

    wR_all = _to_poincare_2d(pR_lor, "lorentz")
    wW_all = _to_poincare_2d(pW_lor, "lorentz")

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 10.5), dpi=240)
    circuit_colors = {"Residual": "#d62728", "OV": "#1f77b4", "QK": "#2ca02c"}

    for ci, cname in enumerate(("Residual", "OV", "QK")):
        ax = axes[0, ci]
        _draw_ref_circles(ax, "lorentz")
        if len(hasse_segs) > 0:
            ax.add_collection(LineCollection(hasse_segs, colors="#bbbbbb", linewidths=0.4, alpha=0.22, zorder=1))
        ax.scatter(w_dag[:, 0], w_dag[:, 1], s=5, c="#999999", alpha=0.25, zorder=2)

        te = lor_top_edges[cname]
        segs_int = np.stack([wW_all[te["intrinsic_src"]], wR_all[te["intrinsic_dst"]]], axis=1)
        segs_fun = np.stack([wW_all[te["functional_src"]], wR_all[te["functional_dst"]]], axis=1)
        ax.add_collection(LineCollection(segs_int, colors="#444444", linewidths=0.75, linestyles=":", alpha=0.45, zorder=3, label="Top Intrinsic (80)"))
        ax.add_collection(LineCollection(segs_fun, colors=circuit_colors[cname], linewidths=1.1, alpha=0.72, zorder=4, label="Top Functional (80)"))
        ax.scatter(wW_all[te["functional_src"], 0], wW_all[te["functional_src"], 1], s=14, c="#ff7f0e", marker="^", zorder=5, label="Write src")
        ax.scatter(wR_all[te["functional_dst"], 0], wR_all[te["functional_dst"], 1], s=14, c=circuit_colors[cname], marker="o", zorder=5, label="Read dst")
        ax.legend(loc="upper right", fontsize=7.0, framealpha=0.88)
        ax.set_title(f"{cname}: Top Causal Edges on Hasse Skeleton\n(dotted=intrinsic native, solid=geom-weighted active)", fontsize=9.8)

    # Bottom row: quantitative 4-regime bar comparisons
    regime_keys = [
        ("frac_same_tier_local", "Same-Tier Local\n(|dr|<=0.5, dth<30)"),
        ("frac_cross_tier_outward", "Cross-Tier Out\n(dr>+0.5, dth<30)"),
        ("frac_cross_tier_inward", "Cross-Tier In\n(dr<-0.5, dth<30)"),
        ("frac_cross_sector_ge30", "Cross-Sector\n(dth>=30 deg)"),
    ]
    x_pos = np.arange(len(regime_keys))

    # Bottom-left: Intrinsic Native vs Random (j31_full_lor Step 1500)
    ax_bl = axes[1, 0]
    w_bar = 0.2
    rnd_vals = [lor_step1500["random_baseline"][k] * 100.0 for k, _ in regime_keys]
    ax_bl.bar(x_pos - 1.5 * w_bar, rnd_vals, width=w_bar, color="#7f7f7f", label="Random")
    for idx_c, cname in enumerate(("Residual", "OV", "QK")):
        vals = [lor_step1500["circuits"][cname]["top1pct_intrinsic_native"][k] * 100.0 for k, _ in regime_keys]
        ax_bl.bar(x_pos + (idx_c - 0.5) * w_bar, vals, width=w_bar, color=circuit_colors[cname], label=f"{cname} Top-1%")
    ax_bl.set_xticks(x_pos)
    ax_bl.set_xticklabels([lbl for _, lbl in regime_keys], fontsize=7.8)
    ax_bl.set_ylabel("Edge Share (%)", fontsize=9)
    ax_bl.set_title("Intrinsic Native Couplings vs Random (No Support Weighting)", fontsize=10)
    ax_bl.legend(fontsize=7.8)
    ax_bl.grid(axis="y", alpha=0.25)

    # Bottom-middle: Functional Active (Native * <phi_R, phi_W>) vs Random
    ax_bm = axes[1, 1]
    ax_bm.bar(x_pos - 1.5 * w_bar, rnd_vals, width=w_bar, color="#7f7f7f", label="Random")
    for idx_c, cname in enumerate(("Residual", "OV", "QK")):
        vals = [lor_step1500["circuits"][cname]["top1pct_functional_active"][k] * 100.0 for k, _ in regime_keys]
        ax_bm.bar(x_pos + (idx_c - 0.5) * w_bar, vals, width=w_bar, color=circuit_colors[cname], label=f"{cname} Active")
    ax_bm.set_xticks(x_pos)
    ax_bm.set_xticklabels([lbl for _, lbl in regime_keys], fontsize=7.8)
    ax_bm.set_ylabel("Edge Share (%)", fontsize=9)
    ax_bm.set_title("Functional Active Couplings (Native x <phi_R, phi_W>) Step 1500", fontsize=10)
    ax_bm.legend(fontsize=7.8)
    ax_bm.grid(axis="y", alpha=0.25)

    # Bottom-right: Exact Shadow Cone Hit Rate (Forward W->R and Reverse R->W) & Support Overlap
    ax_br = axes[1, 2]
    cats = ["Random", "Res Int", "OV Int", "QK Int", "Res Act", "OV Act", "QK Act"]
    fwd_rates = [lor_step1500["random_baseline"]["frac_exact_fwd_cone"] * 100.0]
    rev_rates = [lor_step1500["random_baseline"]["frac_exact_rev_cone"] * 100.0]
    for mode_k in ("top1pct_intrinsic_native", "top1pct_functional_active"):
        for cname in ("Residual", "OV", "QK"):
            fwd_rates.append(lor_step1500["circuits"][cname][mode_k]["frac_exact_fwd_cone"] * 100.0)
            rev_rates.append(lor_step1500["circuits"][cname][mode_k]["frac_exact_rev_cone"] * 100.0)
    xp = np.arange(len(cats))
    ax_br.bar(xp - 0.18, fwd_rates, width=0.35, color="#1f77b4", label="Fwd Cone (W->R)")
    ax_br.bar(xp + 0.18, rev_rates, width=0.35, color="#ff7f0e", label="Rev Cone (R->W)")
    ax_br.set_xticks(xp)
    ax_br.set_xticklabels(cats, rotation=22, fontsize=7.8)
    ax_br.set_ylabel("Exact Shadow Cone Hit (%)", fontsize=9)
    ax_br.set_title("Exact Cone Containment Rate on Causal R/W Pairs (j31_full_lor)", fontsize=10)
    ax_br.legend(fontsize=8)
    ax_br.grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 4. Native R/W Circuit Connections (Residual / OV / QK) Mapped Onto Trained Geometry & Hasse Hierarchy", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "mhron31_fig4_rw_circuit_geometry.png"))
    plt.close(fig)

    return {
        "j31_full_lor_step0": lor_step0,
        "j31_full_lor_step1500": lor_step1500,
        "j31_full_euc_step0": euc_step0,
        "j31_full_euc_step1500": euc_step1500,
    }


@torch.no_grad()
def _eval_field_grid(net: MHRON31Net, n_grid: int = 200) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dev = net.quad_z.device
    rmax_view = 3.55
    lim = _disk_radius(rmax_view, net.geometry)
    lin = np.linspace(-lim, lim, n_grid)
    gx, gy = np.meshgrid(lin, lin)
    r2_disk = gx * gx + gy * gy
    mask = r2_disk <= (_disk_radius(3.52, net.geometry) ** 2)

    w_pts = torch.tensor(np.column_stack([gx[mask], gy[mask]]), dtype=torch.float32, device=dev)
    if net.geometry == "lorentz":
        pts = 2.0 * w_pts / (1.0 - (w_pts * w_pts).sum(dim=-1, keepdim=True)).clamp_min(1e-6)
    else:
        pts = w_pts

    fields = []
    ctrl_list = []
    for tid in range(4):
        if net.field_v31:
            u_c = net.field_ctrl_u[tid]
            dir_c = u_c / torch.sqrt((u_c * u_c).sum(dim=-1, keepdim=True) + 1e-6)
            r_c = 0.2 + 3.3 * torch.sigmoid(net.field_ctrl_b[tid])
            z_ctrl = net._exp_o(dir_c * r_c.unsqueeze(-1))
            d2 = net._dist_sq(pts.unsqueeze(1), z_ctrl.unsqueeze(0))
            sigma = 0.1 + 1.4 * torch.sigmoid(net.field_raw_sigma[tid] + net.sigma0)
            K = torch.exp(-d2.unsqueeze(1) / (2.0 * (sigma * sigma).unsqueeze(0)))
            s_t = F.softplus(net.task_raw_s_ch[tid])
            a_pts = s_t.unsqueeze(0) * (K * net.field_beta[tid].unsqueeze(0)).sum(dim=-1)
            ctrl_list.append(_to_poincare_2d(z_ctrl, net.geometry))
        else:
            s_t = F.softplus(net.task_raw_s[tid])
            a_pts = net.evaluate_calling_field(pts, net.task_c[tid], s_t)
            ctrl_list.append(np.zeros((0, 2)))
        rms = torch.sqrt((a_pts * a_pts).mean(dim=-1)).cpu().numpy()
        arr = np.full((n_grid, n_grid), np.nan, dtype=np.float32)
        arr[mask] = rms
        fields.append(arr)
    return gx, gy, np.stack(fields, axis=0), ctrl_list, mask


@torch.no_grad()
def _compute_fig5_and_save(nets: dict, out_dir: str) -> dict:
    net_lor = nets["j31_full_lor"]
    gx, gy, fields, ctrls, mask = _eval_field_grid(net_lor, n_grid=200)
    vmax = float(np.nanquantile(fields, 0.995))

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.2), dpi=240)
    for tid, tname in enumerate(TASKS_4):
        ax = axes[tid // 2, tid % 2]
        _draw_ref_circles(ax, "lorentz")
        im = ax.imshow(fields[tid], origin="lower", extent=[gx.min(), gx.max(), gy.min(), gy.max()], cmap="inferno", vmin=0.0, vmax=vmax, zorder=0)
        _draw_ref_circles(ax, "lorentz", color="#ffffff")
        if ctrls[tid].shape[0] > 0:
            ax.scatter(ctrls[tid][:, 0], ctrls[tid][:, 1], s=42, c="#00ffff", edgecolors="#000000", linewidths=0.8, marker="*", zorder=4, label="8 Ctrl Centers")
            ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85)
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="||a_t(z)|| RMS")
        ax.set_title(f"j31_full_lor Calling Field: {tname}", fontsize=10.5)

    # Panel (0,2): Multi-task overlap / dominant task + DTD vs SVHN specialization
    ax_ov = axes[0, 2]
    _draw_ref_circles(ax_ov, "lorentz")
    f_valid = np.nan_to_num(fields, nan=0.0)
    f_sum = f_valid.sum(axis=0) + 1e-12
    p_t = f_valid / f_sum[None, :, :]
    H_grid = -(p_t * np.log(p_t + 1e-12)).sum(axis=0) / math.log(4.0)
    H_grid[~mask] = np.nan
    im_h = ax_ov.imshow(H_grid, origin="lower", extent=[gx.min(), gx.max(), gy.min(), gy.max()], cmap="coolwarm", vmin=0.35, vmax=1.0, zorder=0)
    _draw_ref_circles(ax_ov, "lorentz", color="#222222")
    plt.colorbar(im_h, ax=ax_ov, fraction=0.045, pad=0.02, label="Field Entropy H(z)")
    ax_ov.set_title("4-Task Calling Overlap Map\n(Red=Shared Multi-Task, Blue=Specialized)", fontsize=10)

    # Panel (1,2): Pairwise |a_i|, |a_j| nu0 cosine similarity across j31_full_lor, j31_full_euc, j31_geo_lor
    stats = {}
    pair_labels = ["DTD+MNIST", "DTD+SVHN", "DTD+Euro", "MNIST+SVHN", "MNIST+Euro", "SVHN+Euro"]
    pair_idx = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    ax_bar = axes[1, 2]
    xp = np.arange(len(pair_idx))
    w_b = 0.25
    model_cols = {"j31_full_lor": "#d62728", "j31_full_euc": "#1f77b4", "j31_geo_lor": "#2ca02c"}
    for mi, tag in enumerate(("j31_full_lor", "j31_full_euc", "j31_geo_lor")):
        net = nets[tag]
        qw = net.quad_w.view(-1, 1)
        A = torch.stack([net.compute_task_field(t) for t in range(4)], dim=0)  # [4, Q, C]
        absA = A.abs()
        signed_cos, abs_cos = [], []
        for i, j in pair_idx:
            n_i = torch.sqrt((qw * absA[i] ** 2).sum()).clamp_min(1e-12)
            n_j = torch.sqrt((qw * absA[j] ** 2).sum()).clamp_min(1e-12)
            abs_cos.append(float((qw * absA[i] * absA[j]).sum().item() / float((n_i * n_j).item())))
            signed_cos.append(float((qw * A[i] * A[j]).sum().item() / float((n_i * n_j).item())))
        stats[tag] = {
            "abs_cos_pairs": {pair_labels[k]: abs_cos[k] for k in range(6)},
            "signed_cos_pairs": {pair_labels[k]: signed_cos[k] for k in range(6)},
            "mean_abs_cos": sum(abs_cos) / 6.0,
        }
        ax_bar.bar(xp + (mi - 1) * w_b, abs_cos, width=w_b, color=model_cols[tag], label=tag)
    ax_bar.set_xticks(xp)
    ax_bar.set_xticklabels(pair_labels, rotation=24, fontsize=8)
    ax_bar.set_ylabel("Pairwise |a_i|, |a_j| Overlap", fontsize=9)
    ax_bar.set_ylim(0.0, 1.05)
    ax_bar.set_title("Task Calling-Field Spatial Overlap Comparison", fontsize=10)
    ax_bar.legend(fontsize=8)
    ax_bar.grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 5. Learned Task Calling Fields a_t(z) & Cross-Task Spatial Overlap (Step 1500)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "mhron31_fig5_task_calling_fields.png"))
    plt.close(fig)
    return stats


@torch.no_grad()
def _compute_fig6_and_save(nets: dict, out_dir: str) -> dict:
    net_lor = nets["j31_full_lor"]
    net_euc = nets["j31_full_euc"]
    dev = net_lor.quad_z.device
    steps = [0, 50, 250, 500, 1000, 1500]

    def _track_model(tag: str, net: MHRON31Net) -> dict:
        idx_dag = torch.randperm(net.N, generator=torch.Generator(device="cpu").manual_seed(0))[:1024].to(dev)
        idx_track = torch.randperm(net.N, generator=torch.Generator(device="cpu").manual_seed(99))[:350].to(dev)
        cone_fn = lorentz_shadow_cone_exact if net.geometry == "lorentz" else euc_shadow_cone_exact

        traj_w = []
        r_steps, rho_steps, g_steps = [], [], []
        adj0 = None
        dag_evo = []

        for s in steps:
            ckpt = torch.load(f"checkpoints/{tag}_step{s:04d}.pt", map_location=dev, weights_only=False)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            _, pR, _ = net.encode_ports()
            pR0 = pR[:, 0, :]
            r_all = net._radius(pR).reshape(-1).cpu().numpy()
            rho_all = net._port_aux["rhoR"].reshape(-1).cpu().numpy()
            g_all = net._port_aux["gR"].reshape(-1).cpu().numpy()

            r_steps.append(r_all)
            rho_steps.append(rho_all)
            g_steps.append(g_all)
            traj_w.append(_to_poincare_2d(pR0[idx_track], net.geometry))

            x_sub = pR0[idx_dag].double()
            Adj = cone_fn(x_sub.unsqueeze(1), x_sub.unsqueeze(0), r0=net.r0_cone, eps_u=0.0) > 0
            Adj.fill_diagonal_(False)
            Adj_np = Adj.cpu().numpy()
            if adj0 is None:
                adj0 = Adj_np
            n_cur = int(Adj_np.sum())
            n_kept = int((adj0 & Adj_np).sum())
            n_lost = int((adj0 & (~Adj_np)).sum())
            n_new = int(((~adj0) & Adj_np).sum())
            dag_evo.append({
                "step": s,
                "n_edges": n_cur,
                "kept_from_step0": n_kept,
                "pruned_from_step0": n_lost,
                "newly_formed": n_new,
                "frac_step0_survived": float(n_kept / max(int(adj0.sum()), 1)),
                "frac_cur_newly_formed": float(n_new / max(n_cur, 1)),
                "rR_med": float(np.median(r_all)),
                "gR_mean": float(np.mean(g_all)),
                "rhoR_med": float(np.median(rho_all)),
            })
        return {
            "traj_w": np.stack(traj_w, axis=0),  # [6, 350, 2]
            "r0": r_steps[0],
            "r_steps": r_steps,
            "g_steps": g_steps,
            "dag_evo": dag_evo,
        }

    tr_lor = _track_model("j31_full_lor", net_lor)
    tr_euc = _track_model("j31_full_euc", net_euc)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 11.2), dpi=240)

    # Panel (0,0): Tracked port trajectories in D^2 (Step 0 -> Step 1500)
    ax = axes[0, 0]
    _draw_ref_circles(ax, "lorentz")
    tw = tr_lor["traj_w"]
    for i in range(tw.shape[1]):
        ax.plot(tw[:, i, 0], tw[:, i, 1], color="#1f77b4", alpha=0.22, lw=0.7, zorder=2)
    ax.scatter(tw[0, :, 0], tw[0, :, 1], s=10, c="#7f7f7f", alpha=0.65, zorder=3, label="Step 0")
    ax.scatter(tw[-1, :, 0], tw[-1, :, 1], s=14, c="#d62728", alpha=0.85, zorder=4, label="Step 1500")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax.set_title("j31_full_lor: Port Migration Trajectories (0 -> 1500, 350 ports)", fontsize=10)

    # Panel (0,1): Signed radial shift delta_r & gate shift delta_g by Step-0 tercile
    ax_dr = axes[0, 1]
    q33, q67 = np.quantile(tr_lor["r0"], [1.0 / 3.0, 2.0 / 3.0])
    masks = {
        "Inner (r<=q33)": tr_lor["r0"] <= q33,
        "Mid (q33<r<=q67)": (tr_lor["r0"] > q33) & (tr_lor["r0"] <= q67),
        "Outer (r>q67)": tr_lor["r0"] > q67,
    }
    cols_t = {"Inner (r<=q33)": "#d62728", "Mid (q33<r<=q67)": "#1f77b4", "Outer (r>q67)": "#2ca02c"}
    for lbl, mk in masks.items():
        dr_curve = [float(np.mean(r_s[mk] - tr_lor["r0"][mk])) for r_s in tr_lor["r_steps"]]
        ax_dr.plot(steps, dr_curve, marker="o", lw=2.0, color=cols_t[lbl], label=f"{lbl} dr")
    ax_dr.axhline(0.0, color="#333333", ls="--", lw=0.9)
    ax_dr.set_xlabel("Training Step", fontsize=9)
    ax_dr.set_ylabel("Mean Radial Shift E[r(t) - r(0)]", fontsize=9)
    ax_dr.set_title("j31_full_lor: Radial Drift by Initial Tercile", fontsize=10)
    ax_dr.legend(fontsize=8)
    ax_dr.grid(True, alpha=0.25)

    # Panel (1,0): Cone DAG Edge Survival, Pruning, & Newly Formed Edges (j31_full_lor)
    ax_d = axes[1, 0]
    ev_l = tr_lor["dag_evo"]
    s_ax = [e["step"] for e in ev_l]
    kept = [e["kept_from_step0"] for e in ev_l]
    new_e = [e["newly_formed"] for e in ev_l]
    lost_e = [e["pruned_from_step0"] for e in ev_l]
    tot_e = [e["n_edges"] for e in ev_l]
    ax_d.plot(s_ax, tot_e, marker="o", lw=2.2, color="#1f77b4", label="Total Exact Cone Edges")
    ax_d.plot(s_ax, kept, marker="s", lw=1.8, color="#2ca02c", label="Survived Step-0 Prior Edges")
    ax_d.plot(s_ax, new_e, marker="^", lw=1.8, color="#d62728", label="Newly Formed Containment Edges")
    ax_d.plot(s_ax, lost_e, marker="x", lw=1.5, ls="--", color="#7f7f7f", label="Pruned Step-0 Edges")
    ax_d.set_xlabel("Training Step", fontsize=9)
    ax_d.set_ylabel("Exact Cone Edges (1,024 ch0 Subset)", fontsize=9)
    ax_d.set_title("j31_full_lor: Cone DAG Edge Survival vs New Emergence", fontsize=10)
    ax_d.legend(fontsize=8)
    ax_d.grid(True, alpha=0.25)

    # Panel (1,1): Dual-semantic gate gR trajectory by tercile (Lor vs Euc mean)
    ax_g = axes[1, 1]
    for lbl, mk in masks.items():
        g_curve = [float(np.mean(g_s[mk])) for g_s in tr_lor["g_steps"]]
        ax_g.plot(steps, g_curve, marker="o", lw=1.9, color=cols_t[lbl], label=f"Lor {lbl}")
    g_euc_mean = [e["gR_mean"] for e in tr_euc["dag_evo"]]
    ax_g.plot(steps, g_euc_mean, marker="D", lw=2.0, ls="--", color="#111111", label="Euc All-Ports Mean")
    ax_g.set_xlabel("Training Step", fontsize=9)
    ax_g.set_ylabel("Mean Hierarchical Weight g_R", fontsize=9)
    ax_g.set_title("Dual-Semantic Gate g_R Evolution Across Training", fontsize=10)
    ax_g.legend(fontsize=8)
    ax_g.grid(True, alpha=0.25)

    fig.suptitle("Fig 6. Training Evolution (Step 0 -> Step 1500): Port Migration, Gate & Cone DAG Reorganization", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(out_dir, "mhron31_fig6_training_evolution.png"))
    plt.close(fig)

    return {
        "j31_full_lor_dag_evolution": tr_lor["dag_evo"],
        "j31_full_euc_dag_evolution": tr_euc["dag_evo"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="figs")
    parser.add_argument("--stats_out", type=str, default="results/structure_viz_stats_mhron31.json")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Viz31] Starting structural visualization on device={device}", flush=True)

    calib = _load_calib_cpu()
    clip_visual = _load_clip_visual_cpu()

    nets = {}
    for tag in ("j31_full_lor", "j31_full_euc", "j31_geo_lor"):
        net, _, _ = _build_net_from_ckpt(f"checkpoints/{tag}_last.pt", clip_visual, calib, device, quad_override=256)
        nets[tag] = net

    stats = {}
    stats["fig1_ports"] = _compute_fig1_and_save(nets, args.out_dir)
    print("[Viz31] Saved Fig 1 (poincare_ports)", flush=True)
    stats["fig2_cone_hasse"] = _compute_fig2_and_save(nets, args.out_dir)
    print("[Viz31] Saved Fig 2 (cone_dag_hasse)", flush=True)
    stats["fig3_support_overlap"] = _compute_fig3_and_save(nets, args.out_dir)
    print("[Viz31] Saved Fig 3 (support_overlap)", flush=True)
    stats["fig4_rw_circuits"] = _compute_fig4_and_save(nets, clip_visual, calib, args.out_dir)
    print("[Viz31] Saved Fig 4 (rw_circuit_geometry)", flush=True)
    stats["fig5_task_fields"] = _compute_fig5_and_save(nets, args.out_dir)
    print("[Viz31] Saved Fig 5 (task_calling_fields)", flush=True)
    stats["fig6_evolution"] = _compute_fig6_and_save(nets, args.out_dir)
    print("[Viz31] Saved Fig 6 (training_evolution)", flush=True)

    stats["elapsed_s"] = time.perf_counter() - t0
    tmp_path = args.stats_out + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(stats, fp, indent=2)
    os.replace(tmp_path, args.stats_out)
    print(f"VIZ_STRUCTURE_DONE -> {args.out_dir} & {args.stats_out} in {stats['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
