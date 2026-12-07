import argparse
import json
import math
import os
import torch

from data_and_heads import load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from lorentz_ops_v3 import euc_shadow_cone_exact, lorentz_shadow_cone_exact
from mhron3_net import MHRON3Net
from native_calib_v3 import NativeCircuitCalibrator


def _spearman_torch(x: torch.Tensor, y: torch.Tensor) -> float:
    x64 = x.detach().reshape(-1).to(torch.float64)
    y64 = y.detach().reshape(-1).to(torch.float64)
    if x64.numel() < 2 or x64.std() == 0 or y64.std() == 0:
        return 0.0
    rx = torch.argsort(torch.argsort(x64)).to(torch.float64)
    ry = torch.argsort(torch.argsort(y64)).to(torch.float64)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = torch.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if float(denom.item()) < 1e-12:
        return 0.0
    return float(((rx * ry).sum() / denom).item())


def _tercile_means(vals: torch.Tensor, radii: torch.Tensor) -> list:
    if vals.numel() == 0:
        return [0.0, 0.0, 0.0]
    order = torch.argsort(radii.reshape(-1))
    sorted_vals = vals.reshape(-1)[order]
    chunks = torch.tensor_split(sorted_vals, 3)
    return [float(c.mean().item()) if c.numel() > 0 else 0.0 for c in chunks]


@torch.no_grad()
def analyze_tag(tag: str, ckpt_select: str, enc, calib, device: torch.device, n_dag: int, seed: int) -> dict:
    ckpt_path = f"checkpoints/{tag}_{ckpt_select}.pt"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    margs = ckpt["args"]

    net = MHRON3Net(
        enc.model.visual,
        calib,
        num_tasks=4,
        num_quad=margs["num_quad"],
        geometry=margs["geometry"],
        use_cone=bool(margs["use_cone"]),
        use_res_native=bool(margs["use_res_native"]),
        use_ov=bool(margs["use_ov"]),
        use_qk=bool(margs["use_qk"]),
        use_local=bool(margs["use_local"]),
        use_checkpoint=False,
    )
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    f, pR, pW = net.encode_ports()
    geo = net.build_support_context(pR, pW)
    L, M, C = net.L, net.M, net.M_ch

    # (a) Radius vs layer
    rR = net._radius(pR).view(L, M, C)
    rW = net._radius(pW).view(L, M, C)
    layer_grid = torch.arange(L, device=device, dtype=torch.float64).view(L, 1, 1).expand(L, M, C)
    rho_layer_rR = _spearman_torch(layer_grid, rR)
    rho_layer_rW = _spearman_torch(layer_grid, rW)
    per_layer_rR_mean = [float(rR[l].mean().item()) for l in range(L)]
    per_layer_rR_std = [float(rR[l].std().item()) for l in range(L)]
    per_layer_rW_mean = [float(rW[l].mean().item()) for l in range(L)]
    per_layer_rW_std = [float(rW[l].std().item()) for l in range(L)]

    # (b) Quad-node sharedness vs radius
    A = torch.stack([net.compute_task_field(t) for t in range(4)], dim=0)  # [4, Q, C]
    absA = A.abs()
    a_tq = absA.sum(dim=-1)  # [4, Q]
    p_q = a_tq / (a_tq.sum(dim=0, keepdim=True) + 1e-12)
    H_q = -(p_q * torch.log(p_q + 1e-12)).sum(dim=0) / math.log(4.0)  # [Q]
    r_q = net._radius(net.quad_z)  # [Q]
    rho_Hq_rq = _spearman_torch(H_q, r_q)
    Hq_terciles = _tercile_means(H_q, r_q)

    # (c) Port task-usage sharedness vs radius
    u = torch.einsum("lmcq,q,tqc->tlmc", geo["phi_R"], net.quad_w, absA)  # [4, L, M, C]
    u_sum = u.sum(dim=0)  # [L, M, C]
    p_port = u / (u_sum.unsqueeze(0) + 1e-12)
    H_port = -(p_port * torch.log(p_port + 1e-12)).sum(dim=0) / math.log(4.0)  # [L, M, C]
    active = u_sum > 1e-8
    active_frac = float(active.float().mean().item())
    H_act = H_port[active]
    r_act = rR[active]
    rho_Hport_rR = _spearman_torch(H_act, r_act)
    Hport_terciles = _tercile_means(H_act, r_act)
    Hport_per_layer_mean = [
        float(H_port[l][active[l]].mean().item()) if active[l].any() else 0.0 for l in range(L)
    ]

    # (d) Exact cone DAG
    pR_flat = pR.view(L * M * C, -1)
    total_ports = L * M * C
    n_sample = min(int(n_dag), total_ports)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(total_ports, generator=gen)[:n_sample].to(device)
    x = pR_flat[idx].double()
    r_sub = rR.reshape(-1)[idx].double()
    H_sub = H_port.reshape(-1)[idx].double()

    cone_fn = lorentz_shadow_cone_exact if net.geometry == "lorentz" else euc_shadow_cone_exact
    E = cone_fn(x.unsqueeze(1), x.unsqueeze(0), r0=net.r0_cone, eps_u=0.0)
    Adj = E > 0
    Adj.fill_diagonal_(False)

    edge_density = float(Adj.float().sum().item() / max(n_sample * (n_sample - 1), 1))
    rows, cols = torch.where(Adj)
    frac_edges_outward = float((r_sub[cols] > r_sub[rows]).float().mean().item()) if rows.numel() > 0 else 0.0

    eye = torch.eye(n_sample, dtype=torch.bool, device=device)
    Adj_f = Adj.float()
    trans_violations = int((((Adj_f @ Adj_f) > 0) & (~Adj) & (~eye)).sum().item())

    depth = torch.zeros(n_sample, dtype=torch.long, device=device)
    zeros_mat = torch.zeros((n_sample, n_sample), dtype=torch.long, device=device)
    converged = False
    for _ in range(n_sample):
        cand = torch.where(Adj, depth.unsqueeze(1) + 1, zeros_mat).max(dim=0).values
        new_depth = torch.maximum(depth, cand)
        if torch.equal(new_depth, depth):
            converged = True
            break
        depth = new_depth
    cyclic = not converged
    max_depth = int(depth.max().item()) if n_sample > 0 else 0

    in_deg = Adj.sum(dim=0)
    out_deg = Adj.sum(dim=1)
    n_roots = int((in_deg == 0).sum().item())
    n_leaves = int((out_deg == 0).sum().item())
    rho_outdeg_Hport = _spearman_torch(out_deg.double(), H_sub)
    rho_outdeg_r = _spearman_torch(out_deg.double(), r_sub)

    out = {
        "tag": tag,
        "geometry": net.geometry,
        "ckpt_used": ckpt_path,
        "ckpt_step": int(ckpt["step"]),
        "radius_vs_layer": {
            "spearman_layer_rR": rho_layer_rR,
            "spearman_layer_rW": rho_layer_rW,
            "per_layer_rR_mean": per_layer_rR_mean,
            "per_layer_rR_std": per_layer_rR_std,
            "per_layer_rW_mean": per_layer_rW_mean,
            "per_layer_rW_std": per_layer_rW_std,
        },
        "quad_sharedness": {
            "spearman_Hq_rq": rho_Hq_rq,
            "Hq_mean": float(H_q.mean().item()),
            "Hq_terciles_inner_to_outer": Hq_terciles,
        },
        "port_sharedness": {
            "active_frac": active_frac,
            "spearman_Hport_rR_active": rho_Hport_rR,
            "Hport_active_mean": float(H_act.mean().item()) if H_act.numel() > 0 else 0.0,
            "Hport_terciles_inner_to_outer": Hport_terciles,
            "Hport_per_layer_mean": Hport_per_layer_mean,
        },
        "cone_dag": {
            "n_dag": n_sample,
            "edge_density": edge_density,
            "n_edges": int(Adj.sum().item()),
            "frac_edges_outward": frac_edges_outward,
            "trans_violations": trans_violations,
            "max_depth": max_depth,
            "cyclic": cyclic,
            "n_roots": n_roots,
            "n_leaves": n_leaves,
            "spearman_outdeg_Hport": rho_outdeg_Hport,
            "spearman_outdeg_r": rho_outdeg_r,
        },
    }
    print(
        f"[Hierarchy {tag} step={out['ckpt_step']}] "
        f"rho(layer,rR)={rho_layer_rR:+.4f} | rho(Hq,rq)={rho_Hq_rq:+.4f} (terciles={[round(v,4) for v in Hq_terciles]}) | "
        f"rho(Hport,rR)={rho_Hport_rR:+.4f} (act={active_frac:.3f}, terciles={[round(v,4) for v in Hport_terciles]}) | "
        f"DAG dens={edge_density:.4f} out={frac_edges_outward:.3f} viol={trans_violations} depth={max_depth} "
        f"cyclic={cyclic} roots={n_roots} leaves={n_leaves} rho(deg,H)={rho_outdeg_Hport:+.4f} rho(deg,r)={rho_outdeg_r:+.4f}"
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--ckpt_select", choices=["last", "best"], default="last")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--n_dag", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc, _ = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )

    results = {}
    for tag in args.tags:
        results[tag] = analyze_tag(tag, args.ckpt_select, enc, calib, device, args.n_dag, args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print("HIERARCHY_METRICS_SAVED ->", args.out)


if __name__ == "__main__":
    main()
