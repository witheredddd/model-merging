import argparse
import json
import math
import os
import torch
import torch.nn.functional as F

from data_and_heads import (
    TASKS_4,
    evaluate_task,
    load_4task_datasets,
    load_4task_test_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from hierarchy_metrics_mhron3 import _spearman_torch, _tercile_means
from lorentz_ops_v3 import euc_shadow_cone_exact, lorentz_shadow_cone_exact, wendland_c2_from_dist_sq
from mhron31_net import MHRON31Net, _compute_pr
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import (
    build_or_load_native_co_features,
    build_or_load_native_kr_features,
    build_or_load_native_kr_l2_features,
    build_or_load_native_port_features,
)
from vit_wrapper import FrozenCLIPViTWithDelta


def _eval_vec(wrapper, heads, ds_dict, device, dW1, dW2, use_bf16=False):
    out = {}
    for t in TASKS_4:
        out[t] = evaluate_task(wrapper, heads[t], ds_dict[t].test_loader, device, dW1, dW2, use_bf16=use_bf16)["acc"]
    out["mean"] = sum(out[t] for t in TASKS_4) / 4.0
    return out


@torch.no_grad()
def _build_dag_dict(x: torch.Tensor, r_sub: torch.Tensor, H_sub: torch.Tensor, geometry: str, r0_val: float) -> dict:
    n_sample = int(x.shape[0])
    cone_fn = lorentz_shadow_cone_exact if geometry == "lorentz" else euc_shadow_cone_exact
    E = cone_fn(x.unsqueeze(1), x.unsqueeze(0), r0=r0_val, eps_u=0.0)
    Adj = E > 0
    Adj.fill_diagonal_(False)

    edge_density = float(Adj.float().sum().item() / max(n_sample * (n_sample - 1), 1))
    rows, cols = torch.where(Adj)
    frac_outward = float((r_sub[cols] > r_sub[rows]).float().mean().item()) if rows.numel() > 0 else 0.0
    eye = torch.eye(n_sample, dtype=torch.bool, device=x.device)
    Adj_f = Adj.float()
    trans_violations = int((((Adj_f @ Adj_f) > 0) & (~Adj) & (~eye)).sum().item())

    depth = torch.zeros(n_sample, dtype=torch.long, device=x.device)
    zeros_mat = torch.zeros((n_sample, n_sample), dtype=torch.long, device=x.device)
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
    return {
        "r0_cone": float(r0_val),
        "n_dag": n_sample,
        "n_edges": int(Adj.sum().item()),
        "edge_density": edge_density,
        "frac_edges_outward": frac_outward,
        "trans_violations": trans_violations,
        "max_depth": max_depth,
        "cyclic": cyclic,
        "n_roots": int((in_deg == 0).sum().item()),
        "n_leaves": int((out_deg == 0).sum().item()),
        "n_intermediate": int(((in_deg > 0) & (out_deg > 0)).sum().item()),
        "spearman_outdeg_Hport": _spearman_torch(out_deg.double(), H_sub),
        "spearman_outdeg_r": _spearman_torch(out_deg.double(), r_sub),
    }


@torch.no_grad()
def _compute_hport_and_dag(net: MHRON31Net, pR: torch.Tensor, phi_R: torch.Tensor, r0_cone: float, n_dag: int = 1024, seed: int = 0):
    L, M, C = net.L, net.M, net.M_ch
    rR = net._radius(pR).view(L, M, C)
    A = torch.stack([net.compute_task_field(t) for t in range(4)], dim=0)  # [4, Q, C]
    absA = A.abs()

    u = torch.einsum("lmcq,q,tqc->tlmc", phi_R, net.quad_w, absA)  # [4, L, M, C]
    u_sum = u.sum(dim=0)
    p_port = u / (u_sum.unsqueeze(0) + 1e-12)
    H_port = -(p_port * torch.log(p_port + 1e-12)).sum(dim=0) / math.log(4.0)
    active = u_sum > 1e-8
    H_act = H_port[active]
    r_act = rR[active]
    rho_Hport_rR = _spearman_torch(H_act, r_act)
    Hport_terciles = _tercile_means(H_act, r_act)

    # Exact cone DAG on identical sampled 1024 Read port indices + 1024 cross-neuron ch=0 indices
    pR_flat = pR.view(L * M * C, -1)
    total_ports = L * M * C
    n_sample = min(int(n_dag), total_ports)
    idx = torch.randperm(total_ports, generator=torch.Generator(device="cpu").manual_seed(seed))[:n_sample].to(pR.device)
    x = pR_flat[idx].double()
    r_sub = rR.reshape(-1)[idx].double()
    H_sub = H_port.reshape(-1)[idx].double()
    dag = _build_dag_dict(x, r_sub, H_sub, net.geometry, r0_cone)

    pR_ch0 = pR.view(L * M, C, -1)[:, 0, :]
    rR_ch0 = rR.view(L * M, C)[:, 0]
    H_ch0 = H_port.view(L * M, C)[:, 0]
    n_ch0 = min(int(n_dag), L * M)
    idx0 = torch.randperm(L * M, generator=torch.Generator(device="cpu").manual_seed(seed))[:n_ch0].to(pR.device)
    dag_ch0 = _build_dag_dict(pR_ch0[idx0].double(), rR_ch0[idx0].double(), H_ch0[idx0].double(), net.geometry, r0_cone)

    dag_r0_05 = None
    dag_ch0_r0_05 = None
    if abs(float(r0_cone) - 0.5) > 1e-6:
        dag_r0_05 = _build_dag_dict(x, r_sub, H_sub, net.geometry, 0.5)
        dag_ch0_r0_05 = _build_dag_dict(pR_ch0[idx0].double(), rR_ch0[idx0].double(), H_ch0[idx0].double(), net.geometry, 0.5)

    port_s = {
        "active_frac": float(active.float().mean().item()),
        "Hport_active_mean": float(H_act.mean().item()) if H_act.numel() > 0 else 0.0,
        "spearman_Hport_rR_active": rho_Hport_rR,
        "Hport_terciles_inner_to_outer": Hport_terciles,
        "cone_dag_cross_neuron_ch0": dag_ch0,
        "cone_dag_r0_05": dag_r0_05,
        "cone_dag_ch0_r0_05": dag_ch0_r0_05,
    }
    return port_s, dag


@torch.no_grad()
def _collect_full_geom_diag(net: MHRON31Net, step_label: str) -> dict:
    _, pR, _ = net.encode_ports()
    geo = net.build_support_context(pR, net.encode_ports()[2])
    rR = net._radius(pR).reshape(-1)
    stats = net.collect_v31_geom_stats(active_tasks=TASKS_4)

    # Recompute local PR per port so we can compute Spearman(r, PR)
    Q = net.quad_z.shape[0]
    pR_b = pR.view(net.L, net.M, net.M_ch, net.d)
    z_exp = net.quad_z.view(1, 1, Q, net.d)
    qw = net.quad_w.view(1, 1, Q)
    if net.geom_v31:
        rhoR_b = net._port_aux["rhoR"].view(net.L, net.M, net.M_ch, 1)
    else:
        rho, _, _, _, _ = net._scales()
        rhoR_b = rho[0].view(1, 1, net.M_ch, 1).expand(net.L, net.M, -1, -1)
    prs = [
        _compute_pr(wendland_c2_from_dist_sq(net._dist_sq(pR_b[l].unsqueeze(2), z_exp), rhoR_b[l]), qw)
        for l in range(net.L)
    ]
    pr_flat = torch.stack(prs, dim=0).reshape(-1)
    stats["spearman_r_PR"] = _spearman_torch(rR, pr_flat)

    port_s, dag = _compute_hport_and_dag(net, pR, geo["phi_R"], r0_cone=net.r0_cone, n_dag=1024, seed=0)
    stats["port_sharedness"] = port_s
    stats["cone_dag"] = dag
    print(
        f"[GeomDiag {step_label}] r_med={stats['rad_R']['p50']:.3f} [{stats['rad_R']['p05']:.2f},{stats['rad_R']['p95']:.2f}] "
        f"PR_med={stats['local_PR']['p50']:.4f} rho(r,PR)={stats['spearman_r_PR']:+.4f} "
        f"rho(r,Hport)={port_s['spearman_Hport_rR_active']:+.4f} "
        f"DAG(r0={net.r0_cone:.2f}): edges={dag['n_edges']} depth={dag['max_depth']} cyclic={dag['cyclic']}",
        flush=True,
    )
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True)
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    device = torch.device("cuda")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ckpt_step = int(ckpt["step"])
    margs = ckpt["args"]
    geom_v31 = int(margs.get("geom_v31", 0))
    field_v31 = int(margs.get("field_v31", 0))
    r0_cone = float(margs.get("r0_cone", 0.5 if geom_v31 else 0.1))
    mu_min = float(margs.get("mu_min", 0.1))
    rho_max_v31 = float(margs.get("rho_max_v31", 2.5))
    cone_tau_mode = str(margs.get("cone_tau_mode", "abs"))
    geom_dim = int(margs.get("geom_dim", 32))
    dir_init_mode = str(margs.get("dir_init_mode", "current"))

    print(
        f"[P0v31] tag={args.tag} ckpt={args.ckpt} step={ckpt_step} gv31={geom_v31} fv31={field_v31} "
        f"r0={r0_cone} geom_dim={geom_dim} dir_init={dir_init_mode} rho_max={rho_max_v31}",
        flush=True,
    )

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    test_dict = load_4task_test_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    if dir_init_mode.startswith("native_kr_l2"):
        native_feats = build_or_load_native_kr_l2_features(enc.model.visual, calib)
    elif dir_init_mode.startswith("native_kr"):
        native_feats = build_or_load_native_kr_features(enc.model.visual, calib)
    elif dir_init_mode.startswith("native_co"):
        native_feats = build_or_load_native_co_features(enc.model.visual, calib)
    elif dir_init_mode.startswith("native_"):
        native_feats = build_or_load_native_port_features(enc.model.visual, calib)
    else:
        native_feats = None

    seed = int(margs["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = MHRON31Net(
        enc.model.visual, calib, num_tasks=4, geom_dim=geom_dim,
        num_quad=int(margs["num_quad"]), geometry=margs["geometry"],
        geom_v31=geom_v31, field_v31=field_v31, r0_cone=r0_cone, mu_min=mu_min,
        rho_max_v31=rho_max_v31, cone_tau_mode=cone_tau_mode,
        dir_init_mode=dir_init_mode, native_feats=native_feats,
        use_cone=bool(margs["use_cone"]), use_res_native=bool(margs["use_res_native"]),
        use_ov=bool(margs["use_ov"]), use_qk=bool(margs["use_qk"]),
        use_local=bool(margs["use_local"]), use_checkpoint=False,
    )
    init_diag = _collect_full_geom_diag(net, "step0_init")

    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    if geom_v31:
        net.set_eval_quadrature(128)
    else:
        net.set_quadrature(128)
    trained_diag = _collect_full_geom_diag(net, f"step{ckpt_step}")

    def eval_field(a_field, f_c, pR_c, pW_c, geo_c):
        d1, d2, _ = net.forward_from_calling_field_with_ctx(a_field, f_c, pR_c, pW_c, geo_c)
        return d1, d2

    def run_single_and_union(name, field_fn, f_c, pR_c, pW_c, geo_c, ds_split):
        single = {}
        a_sum = None
        for tid, t in enumerate(TASKS_4):
            a_t = field_fn(tid)
            a_sum = a_t.clone() if a_sum is None else (a_sum + a_t)
            d1, d2 = eval_field(a_t, f_c, pR_c, pW_c, geo_c)
            single[t] = evaluate_task(wrapper, heads[t], ds_split[t].test_loader, device, d1, d2, use_bf16=False)["acc"]
        single["mean"] = sum(single[t] for t in TASKS_4) / 4.0
        d1_u, d2_u = eval_field(a_sum, f_c, pR_c, pW_c, geo_c)
        union = _eval_vec(wrapper, heads, ds_split, device, d1_u, d2_u, use_bf16=False)
        print(
            f"[{name}] Single={single['mean']:.2f}% ({single['DTD']:.2f}/{single['MNIST']:.2f}/{single['SVHN']:.2f}/{single['EuroSAT']:.2f}) | "
            f"Union={union['mean']:.2f}% ({union['DTD']:.2f}/{union['MNIST']:.2f}/{union['SVHN']:.2f}/{union['EuroSAT']:.2f})",
            flush=True,
        )
        return {"single": single, "union": union}

    def make_field_fns():
        qw = net.quad_w.view(-1, 1)
        a_list = [net.compute_task_field(tid) for tid in range(4)]
        abar_list = [(qw * a).sum(dim=0, keepdim=True).expand_as(a) for a in a_list]
        atil_list = [a - ab for a, ab in zip(a_list, abar_list)]
        return (lambda tid: a_list[tid]), (lambda tid: abar_list[tid]), (lambda tid: atil_list[tid])

    val_res = {}
    conv_res = {}
    with torch.no_grad():
        f_ctx, pR_ctx, pW_ctx = net.encode_ports()
        aux_orig = {k: v.clone() for k, v in net._port_aux.items()} if geom_v31 else None
        geo_ctx = net.build_support_context(pR_ctx, pW_ctx)
        fn_full, fn_mean, fn_spatial = make_field_fns()

        val_res["full"] = run_single_and_union("Val_full_Q128", fn_full, f_ctx, pR_ctx, pW_ctx, geo_ctx, val_dict)
        val_res["mean_only"] = run_single_and_union("Val_mean_only_Q128", fn_mean, f_ctx, pR_ctx, pW_ctx, geo_ctx, val_dict)
        val_res["spatial_only"] = run_single_and_union("Val_spatial_only_Q128", fn_spatial, f_ctx, pR_ctx, pW_ctx, geo_ctx, val_dict)

        if geom_v31:
            for smode in ("g0", "g1", "drop_H", "drop_L"):
                net.support_mode = smode
                geo_sm = net.build_support_context(pR_ctx, pW_ctx)
                val_res[smode] = run_single_and_union(f"Val_{smode}_Q128", fn_full, f_ctx, pR_ctx, pW_ctx, geo_sm, val_dict)
            net.support_mode = "mix"

            # dir_rand (preserve exact geodesic radius, randomize direction)
            gen_cpu = torch.Generator(device="cpu").manual_seed(0)
            vR = net._log_o(pR_ctx)
            rR_v = vR.norm(dim=-1, keepdim=True)
            uR = F.normalize(torch.randn(vR.shape, generator=gen_cpu).to(device=vR.device, dtype=vR.dtype), p=2, dim=-1)
            pR_rand = net._exp_o(uR * rR_v)

            vW = net._log_o(pW_ctx)
            rW_v = vW.norm(dim=-1, keepdim=True)
            uW = F.normalize(torch.randn(vW.shape, generator=gen_cpu).to(device=vW.device, dtype=vW.dtype), p=2, dim=-1)
            pW_rand = net._exp_o(uW * rW_v)
            geo_dr = net.build_support_context(pR_rand, pW_rand)
            val_res["dir_rand"] = run_single_and_union("Val_dir_rand_Q128", fn_full, f_ctx, pR_rand, pW_rand, geo_dr, val_dict)

            # perm_ports (permute N within each channel; permute matching _port_aux so geometric supports stay intact)
            pR_perm, pW_perm = pR_ctx.clone(), pW_ctx.clone()
            net._port_aux = {k: v.clone() for k, v in aux_orig.items()}
            gen_perm = torch.Generator(device="cpu").manual_seed(0)
            for m in range(net.M_ch):
                pr_m = torch.randperm(net.N, generator=gen_perm).to(pR_perm.device)
                pw_m = torch.randperm(net.N, generator=gen_perm).to(pW_perm.device)
                pR_perm[:, m, :] = pR_ctx[pr_m, m, :]
                pW_perm[:, m, :] = pW_ctx[pw_m, m, :]
                net._port_aux["rhoR"][:, m] = aux_orig["rhoR"][pr_m, m]
                net._port_aux["gR"][:, m] = aux_orig["gR"][pr_m, m]
                net._port_aux["rhoW"][:, m] = aux_orig["rhoW"][pw_m, m]
                net._port_aux["gW"][:, m] = aux_orig["gW"][pw_m, m]
            geo_pm = net.build_support_context(pR_perm, pW_perm)
            val_res["perm_ports"] = run_single_and_union("Val_perm_ports_Q128", fn_full, f_ctx, pR_perm, pW_perm, geo_pm, val_dict)
            net._port_aux = aux_orig

            # Same-measure convergence Q=256 and Q=512
            d1_ref, d2_ref = eval_field(fn_full(0), f_ctx, pR_ctx, pW_ctx, geo_ctx)
            for Q_eval in (256, 512):
                net.set_eval_quadrature(Q_eval)
                geo_q = net.build_support_context(pR_ctx, pW_ctx)
                fn_fq, fn_mq, _ = make_field_fns()
                conv_res[f"Q{Q_eval}"] = {
                    "full": run_single_and_union(f"Val_full_Q{Q_eval}", fn_fq, f_ctx, pR_ctx, pW_ctx, geo_q, val_dict),
                    "mean_only": run_single_and_union(f"Val_mean_only_Q{Q_eval}", fn_mq, f_ctx, pR_ctx, pW_ctx, geo_q, val_dict),
                }
            net.set_eval_quadrature(128)
            geo_rest = net.build_support_context(pR_ctx, pW_ctx)
            d1_chk, d2_chk = eval_field(net.compute_task_field(0), f_ctx, pR_ctx, pW_ctx, geo_rest)
            conv_res["restore_q128_max_dW_diff"] = max(
                float((d1_chk - d1_ref).abs().max().item()),
                float((d2_chk - d2_ref).abs().max().item()),
            )
            geo_ctx = geo_rest
            fn_full, _, _ = make_field_fns()

        # Held-out Test Single & Union
        test_res = run_single_and_union("Test_full_Q128", fn_full, f_ctx, pR_ctx, pW_ctx, geo_ctx, test_dict)

    out = {
        "tag": args.tag,
        "ckpt": args.ckpt,
        "ckpt_step": ckpt_step,
        "geometry": margs["geometry"],
        "geom_v31": geom_v31,
        "field_v31": field_v31,
        "r0_cone": r0_cone,
        "init_geom_diag": init_diag,
        "trained_geom_diag": trained_diag,
        "val_m128": val_res,
        "convergence_same_measure": conv_res,
        "test_m128": test_res,
    }
    os.makedirs("results", exist_ok=True)
    out_path = f"results/{args.tag}_p0v31.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(f"P0V31_DONE {args.tag} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
