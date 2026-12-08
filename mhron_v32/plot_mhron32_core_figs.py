import argparse
import math
import os
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
import numpy as np
import torch

from diag_helpers_v32 import compute_dag_and_hasse, disable_tf32
from mhron32_net import MHRON32Net
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import build_or_load_native_kr_l2_features


def _to_poincare_2d(pts: torch.Tensor, geometry: str) -> np.ndarray:
    x = pts.detach().float().cpu()
    if geometry == "lorentz":
        p0 = torch.sqrt(1.0 + (x * x).sum(dim=-1, keepdim=True))
        return (x / (1.0 + p0)).numpy()
    return x.numpy()


def _disk_radius(r: float, geometry: str) -> float:
    return math.tanh(0.5 * r) if geometry == "lorentz" else r


def _draw_ref_circles(ax, geometry: str, r_max_view: float = 3.55):
    for r_ring, ls, alpha in ((0.5, ":", 0.55), (1.0, "--", 0.45), (2.0, "--", 0.45), (3.0, "--", 0.45), (3.5, "-", 0.65)):
        rr = _disk_radius(r_ring, geometry)
        ax.add_patch(Circle((0.0, 0.0), rr, fill=False, color="#888888", lw=0.9 if r_ring < 3.5 else 1.2, ls=ls, alpha=alpha, zorder=1))
        if r_ring in (0.5, 1.0, 2.0, 3.0):
            ax.text(rr * 0.707, rr * 0.707, f"r={r_ring:g}", fontsize=7, color="#555555", ha="left", va="bottom")
    lim = _disk_radius(r_max_view, geometry) * 1.03 if geometry == "euclidean" else 1.02
    if geometry == "lorentz":
        ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, color="#222222", lw=1.4, zorder=2))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", "box")
    ax.set_xticks([])
    ax.set_yticks([])


def _load_clip_visual_cpu():
    import sys
    import types
    try:
        import datasets as _hf_datasets
        if not hasattr(_hf_datasets, "load_dataset"):
            raise ImportError("datasets missing load_dataset")
    except ImportError:
        _stub_datasets = types.ModuleType("datasets")
        _stub_datasets.load_dataset = lambda *args, **kwargs: (_ for _ in ()).throw(
            ImportError("HuggingFace datasets is not installed on this machine")
        )
        sys.modules["datasets"] = _stub_datasets
    mroot = "/root/autodl-tmp/merging-fr"
    if mroot not in sys.path:
        sys.path.insert(0, mroot)
    from src.models.modeling import ImageEncoder
    enc = ImageEncoder("ViT-B-16", keep_lang=False)
    enc.model.eval()
    return enc.model.visual


@torch.no_grad()
def _eval_field_grid(net: MHRON32Net, n_grid: int = 220):
    lim = 0.985 if net.geometry == "lorentz" else 3.50
    gx = np.linspace(-lim, lim, n_grid)
    gy = np.linspace(-lim, lim, n_grid)
    xx, yy = np.meshgrid(gx, gy)
    rr = np.sqrt(xx * xx + yy * yy)
    mask = rr < (0.985 if net.geometry == "lorentz" else 3.55)
    dev = net.quad_z.device
    pts_in = np.stack([xx[mask], yy[mask]], axis=-1)
    pts_t = torch.tensor(pts_in, dtype=torch.float32, device=dev)
    if net.geometry == "lorentz":
        n2 = (pts_t * pts_t).sum(dim=-1, keepdim=True).clamp_max(0.999)
        z_m = 2.0 * pts_t / (1.0 - n2).clamp_min(1e-6)
    else:
        z_m = pts_t

    fields_out = np.zeros((net.num_tasks, net.M_ch, n_grid, n_grid), dtype=np.float32)
    for tid in range(net.num_tasks):
        val = net.compute_task_field(tid, z_pts=z_m).cpu().numpy()  # [M_pts, 4]
        for ch in range(net.M_ch):
            fields_out[tid, ch, mask] = val[:, ch]
    return gx, gy, fields_out, mask


@torch.no_grad()
def plot_for_tag(tag: str, clip_visual, calib: NativeCircuitCalibrator, native_feats: dict, device: torch.device, out_dir: str):
    last_ckpt = torch.load(f"checkpoints/{tag}_last.pt", map_location=device, weights_only=False)
    step0_ckpt = torch.load(f"checkpoints/{tag}_step0000.pt", map_location=device, weights_only=False)
    margs = last_ckpt["args"]
    tasks = [t.strip() for t in margs["tasks"].split(",") if t.strip()]

    net = MHRON32Net(
        clip_visual.to(device), calib, num_tasks=len(tasks), geom_dim=int(margs["geom_dim"]),
        num_quad=int(margs["num_quad"]), geometry=margs["geometry"], field_mode=margs["field_mode"],
        mu_min=float(margs["mu_min"]), n_ctrl=int(margs["n_ctrl"]), n_shared_basis=int(margs["n_shared_basis"]),
        r0_cone=float(margs["r0_cone"]), rho_max_v31=float(margs["rho_max_v31"]),
        cone_tau_mode=str(margs.get("cone_tau_mode", "abs")), dir_init_mode=str(margs["dir_init_mode"]),
        native_feats=native_feats, use_checkpoint=False,
    )

    # Step 0 snapshot
    net.load_state_dict(step0_ckpt["state_dict"])
    net.eval()
    net.set_eval_quadrature(256)
    _, pR0, _ = net.encode_ports()
    idx0 = torch.randperm(net.N, generator=torch.Generator(device="cpu").manual_seed(0))[:512].to(device)
    p0_sub = pR0.view(net.N, net.M_ch, net.d)[idx0, 0, :]
    dag0 = compute_dag_and_hasse(p0_sub, net._radius(p0_sub), net.geometry, net.r0_cone)
    xy0 = _to_poincare_2d(p0_sub, net.geometry)

    # Trained Step 1500 snapshot
    net.load_state_dict(last_ckpt["state_dict"])
    net.eval()
    net.set_eval_quadrature(256)
    _, pR1, pW1 = net.encode_ports()
    geo1 = net.build_support_context(pR1, pW1)
    p1_sub = pR1.view(net.N, net.M_ch, net.d)[idx0, 0, :]
    dag1 = compute_dag_and_hasse(p1_sub, net._radius(p1_sub), net.geometry, net.r0_cone)
    xy1 = _to_poincare_2d(p1_sub, net.geometry)

    # --- Fig 1: Native Circuit Map (TRUE connections ONLY, zero NN substitution) ---
    L, M = calib.L, calib.M
    r_ov = min(8, int(calib.rank_ov))
    r_qk = min(8, int(calib.rank_qk))
    U_res = calib.U_res.to(device).float()
    V_res = calib.V_res.to(device).float()
    U_ov = calib.U_ov[:, :, :, :r_ov].to(device).float()
    V_ov = calib.V_ov[:, :, :, :r_ov].to(device).float()
    U_qk = calib.U_qk[:, :, :, :r_qk].to(device).float()
    V_qk = calib.V_qk[:, :, :, :r_qk].to(device).float()

    gen = torch.Generator(device="cpu").manual_seed(2026)
    src_l, dst_l, sr_l, so_l, sq_l = [], [], [], [], []
    for l in range(1, L):
        for k in range(l):
            sm = torch.randint(0, M, (2048,), generator=gen).to(device)
            dm = torch.randint(0, M, (2048,), generator=gen).to(device)
            sg, dg = k * M + sm, l * M + dm
            sr = (U_res[l, k, dm] * V_res[l, k, sm]).sum(dim=-1).abs()
            so = sum((U_ov[mb, :, dg] * V_ov[mb, :, sg]).sum(dim=-1).abs().sum(dim=0) for mb in range(k + 1, l + 1))
            sq = sum((U_qk[mb, :, dg] * V_qk[mb, :, sg]).sum(dim=-1).abs().sum(dim=0) for mb in range(k + 1, l + 1))
            src_l.append(sg); dst_l.append(dg); sr_l.append(sr); so_l.append(so); sq_l.append(sq)
    src_i = torch.cat(src_l); dst_i = torch.cat(dst_l)
    phiR_f = geo1["phi_R"].view(net.N, net.M_ch, -1); phiW_f = geo1["phi_W"].view(net.N, net.M_ch, -1)
    sup_e = torch.einsum("ecq,ecq,q->e", phiR_f[dst_i], phiW_f[src_i], net.quad_w)
    wR_all = _to_poincare_2d(pR1[:, 0, :], net.geometry)
    wW_all = _to_poincare_2d(pW1[:, 0, :], net.geometry)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=200)
    for ax, (cname, s_raw, col) in zip(axes, (("Residual (Proxy)", torch.cat(sr_l), "#1f77b4"), ("OV (Proxy)", torch.cat(so_l), "#2ca02c"), ("QK (Proxy)", torch.cat(sq_l), "#d62728"))):
        _draw_ref_circles(ax, net.geometry)
        ax.scatter(xy1[:, 0], xy1[:, 1], s=7, c="#CBD5E1", alpha=0.5, zorder=2)
        score = s_raw * sup_e
        top_idx = torch.topk(score, k=30).indices.cpu().numpy()
        segs = [[wW_all[int(src_i[ii].item())], wR_all[int(dst_i[ii].item())]] for ii in top_idx]
        ax.add_collection(LineCollection(segs, colors=col, linewidths=1.1, alpha=0.75, zorder=4))
        ax.set_title(f"{cname} (Top-30 True Pairs)", fontsize=10, fontweight="bold")
    fig.suptitle(f"{tag} · Native Circuit Map (Geometry-Weighted Native Coupling Proxy, True Connections Only)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"mhron32_{tag}_fig1_native_circuit.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Fig 2: Geometric Organization Map (Step 0 vs Step 1500 exact Hasse DAG) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), dpi=200)
    for ax, title, xy, dg in ((axes[0], f"Step 0 Exact Hasse (edges={dag0['n_edges']}, Hasse={dag0['n_hasse']})", xy0, dag0),
                              (axes[1], f"Step 1500 Exact Hasse (edges={dag1['n_edges']}, Hasse={dag1['n_hasse']})", xy1, dag1)):
        _draw_ref_circles(ax, net.geometry)
        h_mat = dg["Hasse"].numpy()
        rs, cs = np.where(h_mat)
        segs = [[xy[r], xy[c]] for r, c in zip(rs, cs)]
        if segs:
            ax.add_collection(LineCollection(segs, colors="#64748B", linewidths=0.45, alpha=0.35, zorder=3))
        d_col = dg["depth"].numpy()
        sc = ax.scatter(xy[:, 0], xy[:, 1], s=14, c=d_col, cmap="viridis", alpha=0.85, zorder=4)
        fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.02, label="Hasse depth")
        ax.set_title(title, fontsize=10, fontweight="bold")
    fig.suptitle(f"{tag} · Geometric Organization Map (Fixed Sample Port Anchors & Shadow Cone Hasse DAG)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"mhron32_{tag}_fig2_geometric_org.png"), bbox_inches="tight")
    plt.close(fig)

    # --- Fig 3: Signed 4-Channel Task Calling Map (Zero pixel-area claims) ---
    gx, gy, fields_g, mask = _eval_field_grid(net, n_grid=200)
    ch_names = ["Ch0: Local", "Ch1: Residual", "Ch2: OV", "Ch3: QK"]
    fig, axes = plt.subplots(3, 4, figsize=(16.0, 11.5), dpi=200)
    vmax = max(float(np.abs(fields_g).max()), 1e-4)
    for ch in range(4):
        for r_idx, (row_title, dat, cmap_n) in enumerate((
            (f"{tasks[0]} Signed", fields_g[0, ch], "RdBu_r"),
            (f"{tasks[1]} Signed", fields_g[1, ch], "RdBu_r"),
            ("Cross-Task Agreement (t0*t1)", fields_g[0, ch] * fields_g[1, ch], "PuOr"),
        )):
            ax = axes[r_idx, ch]
            arr = np.where(mask, dat, np.nan)
            lim_v = vmax if r_idx < 2 else max(float(np.abs(fields_g[0, ch] * fields_g[1, ch]).max()), 1e-4)
            im = ax.imshow(arr, extent=[gx[0], gx[-1], gy[0], gy[-1]], origin="lower", cmap=cmap_n, vmin=-lim_v, vmax=lim_v, zorder=1)
            _draw_ref_circles(ax, net.geometry)
            if ch == 0:
                ax.set_ylabel(row_title, fontsize=10, fontweight="bold")
            if r_idx == 0:
                ax.set_title(ch_names[ch], fontsize=10.5, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    fig.suptitle(f"{tag} · Signed 4-Channel Task Calling Map (Purple=Co-Active Same-Sign, Orange=Opposite-Sign Conflict)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"mhron32_{tag}_fig3_signed_calling.png"), bbox_inches="tight")
    plt.close(fig)
    del net
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="e1_2task_lor_indep,e3_2task_lor_shared16")
    parser.add_argument("--out_dir", type=str, default="figs")
    args = parser.parse_args()
    disable_tf32()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    calib = NativeCircuitCalibrator.load_or_build(
        None, None, {}, cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    clip_visual = _load_clip_visual_cpu()
    native_feats = build_or_load_native_kr_l2_features(clip_visual, calib)
    for tag in [m.strip() for m in args.models.split(",") if m.strip()]:
        plot_for_tag(tag, clip_visual, calib, native_feats, device, args.out_dir)
        print(f"[FIGS DONE] {tag}", flush=True)


if __name__ == "__main__":
    main()
