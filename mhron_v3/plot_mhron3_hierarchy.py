import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data_and_heads import TASKS_4, load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from lorentz_ops_v3 import lorentz_shadow_cone_exact, euc_shadow_cone_exact
from mhron3_net import MHRON3Net
from native_calib_v3 import NativeCircuitCalibrator


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--ckpt_select", choices=["last", "best", "given"], default="last")
    parser.add_argument("--stageD_json", type=str, required=True)
    parser.add_argument("--train_json", type=str, default="results/j4_lor_full_train.json")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="figs")
    args = parser.parse_args()

    requested = args.ckpt
    if args.ckpt_select == "last" and requested.endswith("_best.pt"):
        used_ckpt = requested[:-len("_best.pt")] + "_last.pt"
    elif args.ckpt_select == "best" and requested.endswith("_last.pt"):
        used_ckpt = requested[:-len("_last.pt")] + "_best.pt"
    else:
        used_ckpt = requested
    if not os.path.exists(used_ckpt):
        raise FileNotFoundError(
            f"Resolved checkpoint not found: {used_ckpt} (requested={requested}, ckpt_select={args.ckpt_select})"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(used_ckpt, map_location=device, weights_only=False)
    ckpt_step = int(ckpt["step"])
    print(f"[CkptSelect] select={args.ckpt_select} requested={requested} used={used_ckpt} step={ckpt_step}")
    margs = ckpt["args"]

    enc, _ = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=2)
    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    net = MHRON3Net(
        enc.model.visual, calib, num_tasks=4,
        num_quad=margs["num_quad"], geometry=margs["geometry"],
        use_cone=bool(margs["use_cone"]), use_res_native=bool(margs["use_res_native"]),
        use_ov=bool(margs["use_ov"]), use_qk=bool(margs["use_qk"]),
        use_local=bool(margs["use_local"]), use_checkpoint=False,
    )
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    f, pR, pW = net.encode_ports()
    geo = net.build_support_context(pR, pW)
    z_q = net.quad_z
    z_tan = net._log_o(z_q).cpu().numpy()
    pR_tan = net._log_o(pR).cpu().numpy()  # [N, 4, d]

    # 1. Hyperbolic Hierarchy & Exact Shadow Cone Containment Projection
    U_svd, S_svd, Vt_svd = np.linalg.svd(z_tan, full_matrices=False)
    basis2 = Vt_svd[:2].T  # [d, 2]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=160)
    # Panel A: Quad nodes colored by dominant task calling + radius histogram
    fields = torch.stack([net.compute_task_field(t).mean(dim=-1) for t in range(4)], dim=0).cpu().numpy()  # [4, Q]
    dom_task = np.argmax(np.abs(fields), axis=0)
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
    z_2d = z_tan @ basis2
    for tid, tname in enumerate(TASKS_4):
        idx = dom_task == tid
        axes[0].scatter(z_2d[idx, 0], z_2d[idx, 1], c=colors[tid], s=40 + 40 * np.abs(fields[tid, idx]), alpha=0.85, label=f"{tname} dom")

    # Overlay representative nested port anchors (top-active Write/Read channel 0) with exact cone edges
    sub_ports = pR[::96, 0].double()  # ~256 sample ports
    r_sub = net._radius(sub_ports).cpu().numpy()
    sub_tan2d = net._log_o(sub_ports).float().cpu().numpy() @ basis2
    cone_fn = lorentz_shadow_cone_exact if net.geometry == "lorentz" else euc_shadow_cone_exact
    E_mat = cone_fn(sub_ports.unsqueeze(1), sub_ports.unsqueeze(0), r0=net.r0_cone, eps_u=0.0).cpu().numpy()
    np.fill_diagonal(E_mat, -1.0)
    edges = np.argwhere(E_mat > 0.0)
    for i_src, j_dst in edges[:120]:
        axes[0].plot([sub_tan2d[i_src, 0], sub_tan2d[j_dst, 0]], [sub_tan2d[i_src, 1], sub_tan2d[j_dst, 1]], color="gray", alpha=0.25, lw=0.7)
    sc = axes[0].scatter(sub_tan2d[:, 0], sub_tan2d[:, 1], c=r_sub, cmap="viridis", s=18, alpha=0.6)
    plt.colorbar(sc, ax=axes[0], label="Geodesic Radius r")
    axes[0].set_title(f"Hyperbolic Tangent Plane: Calling Fields & Exact Cone DAG ({len(edges)} edges)")
    axes[0].legend(loc="best", fontsize=8)

    # Panel B: Geodesic Radius Distribution by Block Layer (B5..B12) & Port Activity Reuse
    r_all = net._radius(pR).view(net.L, net.M, net.M_ch).mean(dim=(1, 2)).cpu().numpy()
    w_r = net._radius(pW).view(net.L, net.M, net.M_ch).mean(dim=(1, 2)).cpu().numpy()
    x_blk = np.arange(5, 13)
    axes[1].plot(x_blk, r_all, marker="o", label="Read Port Mean Radius")
    axes[1].plot(x_blk, w_r, marker="s", label="Write Port Mean Radius")
    axes[1].set_xticks(x_blk)
    axes[1].set_xlabel("ViT Block Index")
    axes[1].set_ylabel("Mean Geodesic Radius r")
    axes[1].set_title("Port Radius Profile Across ViT Blocks B5-B12")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fig1_mhron3_hyperbolic_hierarchy.png"))
    plt.close(fig)

    # 2. Support Overlap Heatmap & Layer Support Profile (fig2)
    fig2, axes2 = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    task_fields = torch.stack([net.compute_task_field(t).reshape(-1) for t in range(4)], dim=0)  # [4, Q*4]
    tf_norm = torch.nn.functional.normalize(task_fields, p=2, dim=-1)
    cos_mat = (tf_norm @ tf_norm.t()).cpu().numpy()
    im = axes2[0].imshow(cos_mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    axes2[0].set_xticks(range(4))
    axes2[0].set_yticks(range(4))
    axes2[0].set_xticklabels(TASKS_4, fontsize=9)
    axes2[0].set_yticklabels(TASKS_4, fontsize=9)
    for ii in range(4):
        for jj in range(4):
            axes2[0].text(jj, ii, f"{cos_mat[ii, jj]:.2f}", ha="center", va="center", color="black", fontsize=9)
    plt.colorbar(im, ax=axes2[0], label="Cosine Similarity")
    axes2[0].set_title("Calling Field Cosine Similarity a_t(z) Across 4 Tasks")

    phi_R_m = geo["phi_R"].mean(dim=(1, 2, 3)).cpu().numpy()
    phi_W_m = geo["phi_W"].mean(dim=(1, 2, 3)).cpu().numpy()
    chi_ov_m = 0.5 * (geo["chi_ov_in"].mean(dim=(1, 2)) + geo["chi_ov_out"].mean(dim=(1, 2))).cpu().numpy()
    chi_qk_m = 0.5 * (geo["chi_qk_in"].mean(dim=(1, 2)) + geo["chi_qk_out"].mean(dim=(1, 2))).cpu().numpy()
    axes2[1].plot(x_blk, phi_R_m, marker="o", label="Port Read phi_R")
    axes2[1].plot(x_blk, phi_W_m, marker="s", label="Port Write phi_W")
    axes2[1].plot(x_blk, chi_ov_m, marker="^", label="Head I/O OV chi")
    axes2[1].plot(x_blk, chi_qk_m, marker="d", label="Head I/O QK chi")
    axes2[1].set_xticks(x_blk)
    axes2[1].set_xlabel("ViT Block Index")
    axes2[1].set_ylabel("Mean Non-Normalized Support Response")
    axes2[1].set_title("Port & Attention Head Support Intensity (B5-B12)")
    axes2[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fig2_mhron3_support_overlap.png"))
    plt.close(fig2)

    # 3. Pathway Dynamics & Stage C 6-Variant Comparison (fig3)
    fig3, axes3 = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    if os.path.exists(args.train_json):
        with open(args.train_json, "r", encoding="utf-8") as fp:
            tr = json.load(fp)
        logs_tr = tr.get("train_logs", [])
        st_tr = [r["step"] for r in logs_tr]
        for pk, col in (("local", "#7f7f7f"), ("res", "#2ca02c"), ("ov", "#1f77b4"), ("qk", "#d62728")):
            axes3[0].plot(st_tr, [r["proj_msg_shares"][pk] for r in logs_tr], label=f"r_{pk}", color=col, lw=1.8)
        axes3[0].set_xlabel("Training Step")
        axes3[0].set_ylabel("Normalized Projected Share r_p")
        axes3[0].set_ylim(0.0, 0.8)
        axes3[0].set_title("j4_lor_full 4-Pathway Share Evolution (1,500 Steps)")
        axes3[0].legend(loc="upper right", fontsize=8)

    tags_c = [
        ("j4_lor_full", "Lor Full"),
        ("j4_euc_full", "Euc Full"),
        ("j4_lor_nocone", "NoCone"),
        ("j4_lor_noqk", "NoQK"),
        ("j4_lor_noov", "NoOV"),
        ("j4_lor_nores", "NoRes"),
    ]
    labels_c, ec_test_c, union_test_c, single_val_c = [], [], [], []
    for tg, lb in tags_c:
        jp = os.path.join(args.results_dir, f"{tg}_stageD.json")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as fp:
                jd = json.load(fp)
            labels_c.append(lb)
            single_val_c.append(jd["single_val_mean"])
            union_test_c.append(jd["test_union"]["mean"])
            ec_test_c.append(jd["test_locked"]["mean"])
    if labels_c:
        xc = np.arange(len(labels_c))
        axes3[1].bar(xc - 0.25, single_val_c, width=0.25, label="SingleMean (Val)")
        axes3[1].bar(xc, union_test_c, width=0.25, label="Union (Test)")
        axes3[1].bar(xc + 0.25, ec_test_c, width=0.25, label="Locked EC (Test)")
        axes3[1].set_xticks(xc)
        axes3[1].set_xticklabels(labels_c, rotation=20, ha="right", fontsize=8)
        axes3[1].set_ylabel("Mean Accuracy (%)")
        axes3[1].set_title("Stage C Matrix: Architecture & Pathway Ablations")
        axes3[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fig3_mhron3_pathway_dynamics.png"))
    plt.close(fig3)

    # 4. Zero-Shot Pairwise Recombination & EC Pareto Archive (fig4)
    if os.path.exists(args.stageD_json):
        with open(args.stageD_json, "r", encoding="utf-8") as fp:
            sd = json.load(fp)
        fig4, axes4 = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
        pnames = list(sd["pairs_val"].keys())
        c_vals = [sd["pairs_val"][k]["calling_mean_pair"] for k in pnames]
        l_vals = [sd["pairs_val"][k]["linear_mean_pair"] for k in pnames]
        xp = np.arange(len(pnames))
        axes4[0].bar(xp - 0.18, c_vals, width=0.36, label="Joint Calling F[a_i+a_j]")
        axes4[0].bar(xp + 0.18, l_vals, width=0.36, label="Linear Delta dW_i+dW_j")
        axes4[0].set_xticks(xp)
        axes4[0].set_xticklabels(pnames, rotation=25, ha="right", fontsize=8)
        axes4[0].set_ylabel("Pair Mean Val Acc (%)")
        axes4[0].set_title("Zero-Shot 6-Pair Recombination vs Linear Baseline")
        axes4[0].legend(fontsize=8)

        arch = sd["ec_archive"]
        dtd_sc = [r["val"]["DTD"] for r in arch]
        svhn_sc = [r["val"]["SVHN"] for r in arch]
        mn_sc = [r["val"]["mean"] for r in arch]
        sc2 = axes4[1].scatter(dtd_sc, svhn_sc, c=mn_sc, cmap="plasma", s=28, alpha=0.85)
        plt.colorbar(sc2, ax=axes4[1], label="4-Task Mean Val Acc (%)")
        axes4[1].scatter(
            [sd["union_val"]["DTD"]],
            [sd["union_val"]["SVHN"]],
            c="cyan", edgecolors="black", marker="D", s=80,
            label=f"Union (1,1,1,1) ({sd['union_val']['mean']:.2f}%)",
        )
        axes4[1].scatter(
            [sd["ec_best_val"]["val"]["DTD"]],
            [sd["ec_best_val"]["val"]["SVHN"]],
            c="red", marker="*", s=180,
            label=f"Best EC ({sd['ec_best_val']['val']['mean']:.2f}%)",
        )
        axes4[1].set_xlabel("DTD Val Acc (%)")
        axes4[1].set_ylabel("SVHN Val Acc (%)")
        axes4[1].set_title("EC Search Archive Over Continuous Calling Simplex")
        axes4[1].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "fig4_mhron3_recombination_ec_pareto.png"))
        plt.close(fig4)

    print("PLOTS_SAVED in", args.out_dir)


if __name__ == "__main__":
    main()
