import argparse
import json
import math
import os
import torch
import torch.nn.functional as F

from data_and_heads import (
    TASKS_4,
    load_4task_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from mhron3_net import MHRON3Net
from mhron31_net import MHRON31Net, _compute_pr
from lorentz_ops_v3 import wendland_c2_from_dist_sq
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import (
    build_or_load_native_co_features,
    build_or_load_native_kr_features,
    build_or_load_native_kr_l2_features,
    build_or_load_native_port_features,
)
from vit_wrapper import FrozenCLIPViTWithDelta


def _sequential_grads(net, wrapper, heads, batches, use_bf16: bool = False):
    net.train()
    net.zero_grad(set_to_none=True)
    for tid, tname in enumerate(TASKS_4):
        imgs, labels = batches[tid]
        hb4 = wrapper.extract_b4(imgs, use_bf16=use_bf16)
        dW1, dW2, _ = net.forward_task_deltas(tid)
        feats = wrapper.forward_from_b5(hb4, dW1, dW2, use_bf16=use_bf16)
        loss_t = F.cross_entropy(heads[tname](feats).float(), labels) / 4.0
        loss_t.backward()
    return {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in net.named_parameters()}


def _shared_geo_grads(net, wrapper, heads, batches, device, use_bf16: bool = False):
    net.train()
    net.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, enabled=False):
        f_ctx, pR_ctx, pW_ctx = net.encode_ports()
        geo_ctx = net.build_support_context(pR_ctx, pW_ctx)
    ctx_keys = ("phi_R", "phi_W", "chi_ov_in", "chi_ov_out", "chi_qk_in", "chi_qk_out", "kappa_ov", "kappa_qk")
    ctx_tensors = [f_ctx, pR_ctx, pW_ctx] + [geo_ctx[k] for k in ctx_keys]
    grad_ctx_acc = [torch.zeros_like(t) for t in ctx_tensors]
    ctx_used = [False] * len(ctx_tensors)

    for tid, tname in enumerate(TASKS_4):
        imgs, labels = batches[tid]
        hb4 = wrapper.extract_b4(imgs, use_bf16=use_bf16)
        ctx_leaves = [t.detach().requires_grad_(True) for t in ctx_tensors]
        f_l, pR_l, pW_l = ctx_leaves[0], ctx_leaves[1], ctx_leaves[2]
        geo_l = {k: ctx_leaves[3 + idx] for idx, k in enumerate(ctx_keys)}
        a_field = net.compute_task_field(tid)
        dW1, dW2, _ = net.forward_from_calling_field_with_ctx(a_field, f_l, pR_l, pW_l, geo_l)
        feats = wrapper.forward_from_b5(hb4, dW1, dW2, use_bf16=use_bf16)
        loss_t = F.cross_entropy(heads[tname](feats).float(), labels) / 4.0
        loss_t.backward()
        for i_c, lf in enumerate(ctx_leaves):
            if lf.grad is not None:
                grad_ctx_acc[i_c].add_(lf.grad)
                ctx_used[i_c] = True
        del hb4, ctx_leaves, f_l, pR_l, pW_l, geo_l, a_field, dW1, dW2, feats, loss_t

    active_pairs = [(t, g) for t, g, used in zip(ctx_tensors, grad_ctx_acc, ctx_used) if used]
    if active_pairs:
        torch.autograd.backward([p[0] for p in active_pairs], [p[1] for p in active_pairs])
    return {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in net.named_parameters()}


@torch.no_grad()
def _gate_c_metrics_for_net(net: MHRON31Net, Q: int) -> dict:
    net.set_eval_quadrature(Q)
    _, pR, pW = net.encode_ports()
    eta_all = net.encode_head_anchors()
    rR = net._radius(pR).reshape(-1)
    rW = net._radius(pW).reshape(-1)
    rH = net._radius(eta_all[:, 1:]).reshape(-1)
    r_min_all = float(min(rR.min().item(), rW.min().item(), rH.min().item()))
    assert r_min_all > net.r0_cone, f"Geodesic radius {r_min_all} <= r0_cone={net.r0_cone}"

    stats = net.collect_v31_geom_stats(active_tasks=TASKS_4)

    # Terciles by rR, mL/mH distribution, relative tau R_inside, ref_pool direction comparison
    pR_b = pR.view(net.L, net.M, net.M_ch, net.d)
    rhoR_b = net._port_aux["rhoR"].view(net.L, net.M, net.M_ch, 1)
    z_exp = net.quad_z.view(1, 1, Q, net.d)
    qw = net.quad_w.view(1, 1, Q)
    tau_cone = F.softplus(net.raw_tau_cone).clamp(0.06, 1.0)

    cov_list, rins_abs_list, rins_rel_list, mL_list, mH_list = [], [], [], [], []
    old_mode = net.cone_tau_mode
    try:
        for l_idx in range(net.L):
            pr_l = pR_b[l_idx].unsqueeze(2)
            L_l = wendland_c2_from_dist_sq(net._dist_sq(pr_l, z_exp), rhoR_b[l_idx])
            mL_list.append((L_l * qw).sum(dim=-1))

            margin_l = net._cone_margin(pr_l, z_exp)
            inside_l = (margin_l > 0.0).float()
            cov_list.append(inside_l.mean(dim=-1))

            net.cone_tau_mode = "abs"
            H_abs = net._cone_soft(pr_l, z_exp, tau_cone)
            mH_abs = (H_abs * qw).sum(dim=-1)
            mH_list.append(mH_abs)
            rins_abs_list.append((H_abs * inside_l * qw).sum(dim=-1) / (mH_abs + 1e-12))

            net.cone_tau_mode = "rel"
            H_rel = net._cone_soft(pr_l, z_exp, tau_cone)
            mH_rel = (H_rel * qw).sum(dim=-1)
            rins_rel_list.append((H_rel * inside_l * qw).sum(dim=-1) / (mH_rel + 1e-12))
    finally:
        net.cone_tau_mode = old_mode

    cov_fl = torch.stack(cov_list, dim=0).reshape(-1)
    rins_abs_fl = torch.stack(rins_abs_list, dim=0).reshape(-1)
    rins_rel_fl = torch.stack(rins_rel_list, dim=0).reshape(-1)
    mL_fl = torch.stack(mL_list, dim=0).reshape(-1)
    mH_fl = torch.stack(mH_list, dim=0).reshape(-1)

    order = torch.argsort(rR)
    terc_names = ["inner", "mid", "outer"]
    cov_terc, hit_terc, rins_abs_terc, rins_rel_terc = {}, {}, {}, {}
    for nm, chunk_idx in zip(terc_names, torch.tensor_split(order, 3)):
        cov_terc[nm] = float(cov_fl[chunk_idx].mean().item())
        hit_terc[nm] = float((cov_fl[chunk_idx] > 0.0).float().mean().item())
        rins_abs_terc[nm] = float(rins_abs_fl[chunk_idx].median().item())
        rins_rel_terc[nm] = float(rins_rel_fl[chunk_idx].median().item())

    def _m_qs(t: torch.Tensor) -> dict:
        return {
            "p05": float(torch.quantile(t, 0.05).item()),
            "p50": float(t.median().item()),
            "p95": float(torch.quantile(t, 0.95).item()),
            "mean": float(t.mean().item()),
            "frac_below_mu_min": float((t < net.mu_min).float().mean().item()),
        }

    # Check ref_pool_v vs actual step-0 tangent port directions
    tanR = net._log_o(pR).reshape(-1, net.d)
    tanR_dir = F.normalize(tanR, p=2, dim=-1)
    pool_dir = F.normalize(net.ref_pool_v, p=2, dim=-1)
    ref_vs_port_cos_abs_mean = float(abs((tanR_dir.mean(dim=0) * pool_dir.mean(dim=0)).sum().item()))

    # Calling field K PR
    cf_pr_med = 0.0
    if net.field_v31:
        z_ctrls = []
        for tid in range(net.num_tasks):
            uc = net.field_ctrl_u[tid]
            dc = uc / torch.sqrt((uc * uc).sum(dim=-1, keepdim=True) + 1e-6)
            rc = 0.2 + 3.3 * torch.sigmoid(net.field_ctrl_b[tid])
            z_ctrls.append(net._exp_o(dc * rc.unsqueeze(-1)))
        zc_all = torch.cat(z_ctrls, dim=0)
        d2c = net._dist_sq(zc_all.unsqueeze(1), net.quad_z.unsqueeze(0))
        sig = 0.1 + 1.4 * torch.sigmoid(net.field_raw_sigma.mean(dim=1).reshape(-1, 1) + net.sigma0)
        Kc = torch.exp(-d2c / (2.0 * sig * sig))
        cf_pr_med = float(_compute_pr(Kc, net.quad_w.view(1, -1)).median().item())

    rho_fl = net._port_aux["rhoR"].reshape(-1) if net.geom_v31 else torch.full_like(rR, 2.5)
    sig_rho_gt_098 = float(((rho_fl - net.rho_min_v31) / max(net.rho_max_v31 - net.rho_min_v31, 1e-6) > 0.98).float().mean().item())
    frac_rho_gt_95pct_max = float((rho_fl > 0.95 * net.rho_max_v31).float().mean().item())

    return {
        "Q": Q,
        "min_geodesic_radius_all": r_min_all,
        "min_geodesic_radius_head": float(rH.min().item()),
        "rad_R": stats["rad_R"],
        "rad_W": stats["rad_W"],
        "rho_R": stats["rho_R"],
        "rho_saturation": {
            "rho_max_v31": net.rho_max_v31,
            "frac_rho_gt_95pct_max": frac_rho_gt_95pct_max,
            "frac_sigma_gt_098": sig_rho_gt_098,
        },
        "local_PR": stats["local_PR"],
        "exact_cone_cov": stats["exact_cone_cov"],
        "frac_ports_hit_ge1": stats["frac_ports_hit_ge1"],
        "terciles_inner_mid_outer": {
            "exact_cone_cov": cov_terc,
            "frac_hit_ge1": hit_terc,
            "R_inside_abs_p50": rins_abs_terc,
            "R_inside_rel_p50": rins_rel_terc,
        },
        "R_inside_abs": stats["R_inside"],
        "R_inside_rel_diag": {
            "p50": float(rins_rel_fl.median().item()),
            "p90": float(torch.quantile(rins_rel_fl, 0.90).item()),
            "frac_gt_05": float((rins_rel_fl > 0.5).float().mean().item()),
        },
        "mL": _m_qs(mL_fl),
        "mH": _m_qs(mH_fl),
        "frac_no_effective_support": stats["frac_no_effective_support"],
        "C_hier_R": stats["C_hier_R"],
        "calling_field_K_PR_med": cf_pr_med,
        "calling_field": stats["calling_field"],
        "ranks": {"res": net.rank_res, "ov": net.rank_ov, "qk": net.rank_qk},
        "ref_pool_rad_p50": float(net.ref_pool_v.norm(dim=-1).median().item()),
        "ref_vs_port_mean_dir_cos": ref_vs_port_cos_abs_mean,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", type=str, default="all", choices=["all", "ga", "gb", "gc0", "gc", "gd", "ge"])
    parser.add_argument("--geom_dim", type=int, default=32)
    parser.add_argument(
        "--dir_init_mode",
        choices=["current", "random", "native_pca", "native_bal", "native_co_pca", "native_co_bal", "native_kr_pca", "native_kr_bal", "native_kr_l2_pca", "native_kr_l2_bal"],
        default="current",
    )
    parser.add_argument("--rho_max_v31", type=float, default=2.5)
    parser.add_argument("--num_quad", type=int, default=128)
    parser.add_argument("--out", type=str, default="results/stageA_gates_mhron31.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(datasets_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    if args.dir_init_mode.startswith("native_kr_l2"):
        native_feats = build_or_load_native_kr_l2_features(enc.model.visual, calib)
    elif args.dir_init_mode.startswith("native_kr"):
        native_feats = build_or_load_native_kr_features(enc.model.visual, calib)
    elif args.dir_init_mode.startswith("native_co"):
        native_feats = build_or_load_native_co_features(enc.model.visual, calib)
    elif args.dir_init_mode.startswith("native_"):
        native_feats = build_or_load_native_port_features(enc.model.visual, calib)
    else:
        native_feats = None

    def _make_net(geom: str, gv31: int, fv31: int, use_checkpoint: bool = False) -> MHRON31Net:
        return MHRON31Net(
            enc.model.visual, calib, num_tasks=4, geom_dim=args.geom_dim, num_quad=args.num_quad, geometry=geom,
            geom_v31=gv31, field_v31=fv31, r0_cone=0.5, mu_min=0.1,
            rho_max_v31=args.rho_max_v31, dir_init_mode=args.dir_init_mode,
            native_feats=native_feats, use_checkpoint=use_checkpoint,
        )

    report = {
        "config": {"geom_dim": args.geom_dim, "dir_init_mode": args.dir_init_mode, "rho_max_v31": args.rho_max_v31, "num_quad": args.num_quad},
        "gates": {},
    }
    run_all = args.gate == "all"

    # G-a: Regression vs 3.0
    if run_all or args.gate == "ga":
        ckpt30_path = "/root/autodl-tmp/mhron_v3/checkpoints/j4_lor_full_last.pt"
        ckpt30 = torch.load(ckpt30_path, map_location=device, weights_only=False)
        net30 = MHRON3Net(
            enc.model.visual, calib, num_tasks=4, num_quad=128, geometry="lorentz",
            use_cone=True, use_res_native=True, use_ov=True, use_qk=True, use_local=True,
            use_checkpoint=False, r0_cone=0.10,
        )
        net30.load_state_dict(ckpt30["state_dict"], strict=True)
        net30.eval()

        net31_compat = MHRON31Net(
            enc.model.visual, calib, num_tasks=4, num_quad=128, geometry="lorentz",
            geom_v31=0, field_v31=0, r0_cone=0.10,
            use_cone=True, use_res_native=True, use_ov=True, use_qk=True, use_local=True,
            use_checkpoint=False,
        )
        net31_compat.load_state_dict(ckpt30["state_dict"], strict=True)
        net31_compat.eval()

        max_diff = 0.0
        with torch.no_grad():
            for tid in range(4):
                d1a, d2a, _ = net30.forward_task_deltas(tid)
                d1b, d2b, _ = net31_compat.forward_task_deltas(tid)
                max_diff = max(
                    max_diff,
                    float((d1a - d1b).abs().max().item()),
                    float((d2a - d2b).abs().max().item()),
                )
        ga_pass = max_diff <= 1e-6
        report["gates"]["G-a"] = {"passed": ga_pass, "max_abs_dW_diff": max_diff}
        print(f"[G-a Regression] max_abs_dW_diff={max_diff:.3e} -> {'PASS' if ga_pass else 'FAIL'}", flush=True)
        del net30, net31_compat, ckpt30
        torch.cuda.empty_cache()

    configs = [
        ("3.1_geo_lor", "lorentz", 1, 0),
        ("3.1_full_lor", "lorentz", 1, 1),
        ("3.1_full_euc", "euclidean", 1, 1),
    ]

    # G-b: Zero calling identity
    if run_all or args.gate == "gb":
        gb_res = {}
        gb_pass = True
        with torch.no_grad():
            for cname, geom, gv31, fv31 in configs:
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                net = _make_net(geom, gv31, fv31, use_checkpoint=False)
                net.eval()
                a0 = torch.zeros((net.num_quad, net.M_ch), device=device)
                d1, d2, _ = net.forward_from_calling_field(a0)
                max_dw = max(float(d1.abs().max().item()), float(d2.abs().max().item()))
                max_field_s0 = 0.0
                if fv31:
                    orig_s = net.task_raw_s_ch.data.clone()
                    net.task_raw_s_ch.data.fill_(-100.0)
                    for tid in range(4):
                        max_field_s0 = max(max_field_s0, float(net.compute_task_field(tid).abs().max().item()))
                    net.task_raw_s_ch.data.copy_(orig_s)
                ok = (max_dw <= 1e-7) and (max_field_s0 <= 1e-12)
                gb_pass = gb_pass and ok
                gb_res[cname] = {"max_dW_when_a0": max_dw, "max_a_when_s0": max_field_s0, "passed": ok}
                print(f"[G-b ZeroCall {cname}] max_dW={max_dw:.3e} max_a(s=0)={max_field_s0:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
                del net
                torch.cuda.empty_cache()
        report["gates"]["G-b"] = {"passed": gb_pass, "configs": gb_res}

    # G-c0: Sampling correctness (cone samples fall inside own anchor's exact cone >= 0.999)
    if run_all or args.gate == "gc0":
        gc0_res = {}
        gc0_pass = True
        with torch.no_grad():
            for cname, geom, gv31, fv31 in [("3.1_full_lor", "lorentz", 1, 1), ("3.1_full_euc", "euclidean", 1, 1)]:
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                net = _make_net(geom, gv31, fv31, use_checkpoint=False)
                gc0_res[cname] = {}
                for Q_chk, qseed in [(128, 2024), (512, 2026)]:
                    z_all, meta = net.sample_nodes(Q_chk, torch.Generator(device="cpu").manual_seed(qseed), return_meta=True)
                    Q_bg = Q_chk // 2
                    cmask = meta["is_cone_port"]
                    anc = net._exp_o(meta["anchor_v_a"][cmask])
                    dst = z_all[Q_bg:][cmask]
                    margins = net._cone_margin(anc, dst)
                    frac_in = float((margins > 0.0).float().mean().item())
                    n_cone = int(cmask.sum().item())
                    min_margin = float(margins.min().item()) if n_cone > 0 else 0.0
                    ok = frac_in >= 0.999
                    gc0_pass = gc0_pass and ok
                    gc0_res[cname][f"Q{Q_chk}"] = {
                        "n_cone_samples": n_cone,
                        "frac_inside_own_cone": frac_in,
                        "min_margin": min_margin,
                        "passed": ok,
                    }
                    print(f"[G-c0 ConeSample {cname} Q={Q_chk}] n={n_cone} frac_in={frac_in:.6f} min_margin={min_margin:.4e} -> {'PASS' if ok else 'FAIL'}", flush=True)
                del net
                torch.cuda.empty_cache()
        report["gates"]["G-c0"] = {"passed": gc0_pass, "configs": gc0_res}

    # G-c: Init geometry readiness (+ rho_max=5.0 diag, rel mode diag, 128 vs 512)
    if run_all or args.gate == "gc":
        gc_res = {}
        gc_pass = True
        with torch.no_grad():
            for cname, geom, gv31, fv31 in configs:
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                net = _make_net(geom, gv31, fv31, use_checkpoint=False)
                m_eval = _gate_c_metrics_for_net(net, args.num_quad)
                m512 = _gate_c_metrics_for_net(net, 512) if args.num_quad != 512 else m_eval
                net.set_eval_quadrature(args.num_quad)
                rho5_diag = net._calibrate_v31_offsets(rho_max_override=max(5.0, args.rho_max_v31))

                cond_rad = (m_eval["min_geodesic_radius_all"] > 0.5) and (m_eval["rad_R"]["p05"] < 1.0) and (m_eval["rad_R"]["p95"] > 3.0)
                cond_pr = 0.10 <= m_eval["local_PR"]["p50"] <= 0.25
                cond_cone = (m_eval["exact_cone_cov"]["mean"] >= 0.02) and (m_eval["frac_ports_hit_ge1"] >= 0.50)
                terc_in = m_eval["terciles_inner_mid_outer"]
                ok = cond_rad and cond_pr and cond_cone
                gc_pass = gc_pass and ok
                gc_res[cname] = {
                    "passed": ok,
                    "checks": {
                        "rad_spread": cond_rad,
                        "local_PR": cond_pr,
                        "cone_cov_and_hit": cond_cone,
                    },
                    "c0_port": float(net.c0_port.item()),
                    "c0_head": float(net.c0_head.item()),
                    "sigma0": float(net.sigma0.item()) if fv31 else None,
                    f"Q{args.num_quad}": m_eval,
                    "Q512": m512,
                    "diag_rho_max_5_0_not_for_pass": rho5_diag,
                }
                print(
                    f"[G-c Q={args.num_quad} {cname}] r_min={m_eval['min_geodesic_radius_all']:.3f} r[p05,p95]=[{m_eval['rad_R']['p05']:.3f},{m_eval['rad_R']['p95']:.3f}] "
                    f"PR_med={m_eval['local_PR']['p50']:.4f} ccov={m_eval['exact_cone_cov']['mean']:.4f} hit>=1={m_eval['frac_ports_hit_ge1']:.4f} "
                    f"in_hit={terc_in['frac_hit_ge1']['inner']:.3f} Chier={m_eval['C_hier_R']['mean']:.4f} "
                    f"rho_sat(>0.98)={m_eval['rho_saturation']['frac_sigma_gt_098']:.3f} "
                    f"R_in(abs/rel)=({m_eval['R_inside_abs']['p50']:.3f}/{m_eval['R_inside_rel_diag']['p50']:.3f}) "
                    f"Q512(ccov={m512['exact_cone_cov']['mean']:.4f},hit={m512['frac_ports_hit_ge1']:.4f}) -> {'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
                del net
                torch.cuda.empty_cache()
        report["gates"]["G-c"] = {"passed": gc_pass, "configs": gc_res}

    # G-d: Init geometry parity (Lor vs Euc)
    if run_all or args.gate == "gd":
        with torch.no_grad():
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            net_lor = _make_net("lorentz", 1, 1, use_checkpoint=False)
            _, pR_lor, pW_lor = net_lor.encode_ports()
            log_pR_lor = net_lor._log_o(pR_lor)
            log_pW_lor = net_lor._log_o(pW_lor)
            b0_lor = net_lor.port_b0.clone()
            hb0_lor = net_lor.head_b0.clone()
            pool_lor = net_lor.ref_pool_v.clone()
            ctrl_lor = []
            for t in range(4):
                uc = net_lor.field_ctrl_u[t]
                dc = uc / torch.sqrt((uc * uc).sum(dim=-1, keepdim=True) + 1e-6)
                rc = 0.2 + 3.3 * torch.sigmoid(net_lor.field_ctrl_b[t])
                ctrl_lor.append(dc * rc.unsqueeze(-1))
            ctrl_lor = torch.stack(ctrl_lor, dim=0)
            cal_lor = {"c0_port": float(net_lor.c0_port.item()), "c0_head": float(net_lor.c0_head.item()), "sigma0": float(net_lor.sigma0.item())}
            del net_lor
            torch.cuda.empty_cache()

            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            net_euc = _make_net("euclidean", 1, 1, use_checkpoint=False)
            _, pR_euc, pW_euc = net_euc.encode_ports()
            log_pR_euc = net_euc._log_o(pR_euc)
            log_pW_euc = net_euc._log_o(pW_euc)
            ctrl_euc = []
            for t in range(4):
                uc = net_euc.field_ctrl_u[t]
                dc = uc / torch.sqrt((uc * uc).sum(dim=-1, keepdim=True) + 1e-6)
                rc = 0.2 + 3.3 * torch.sigmoid(net_euc.field_ctrl_b[t])
                ctrl_euc.append(dc * rc.unsqueeze(-1))
            ctrl_euc = torch.stack(ctrl_euc, dim=0)
            cal_euc = {"c0_port": float(net_euc.c0_port.item()), "c0_head": float(net_euc.c0_head.item()), "sigma0": float(net_euc.sigma0.item())}

            diff_pR = float((log_pR_lor - log_pR_euc).abs().max().item())
            diff_pW = float((log_pW_lor - log_pW_euc).abs().max().item())
            diff_b0 = float((b0_lor - net_euc.port_b0).abs().max().item())
            diff_hb0 = float((hb0_lor - net_euc.head_b0).abs().max().item())
            diff_pool = float((pool_lor - net_euc.ref_pool_v).abs().max().item())
            diff_ctrl = float((ctrl_lor - ctrl_euc).abs().max().item())
            gd_pass = (diff_pR <= 1e-5) and (diff_pW <= 1e-5) and (diff_b0 == 0.0) and (diff_hb0 == 0.0) and (diff_pool == 0.0) and (diff_ctrl <= 1e-6)
            report["gates"]["G-d"] = {
                "passed": gd_pass,
                "max_log_pR_diff": diff_pR,
                "max_log_pW_diff": diff_pW,
                "max_port_b0_diff": diff_b0,
                "max_head_b0_diff": diff_hb0,
                "max_ref_pool_diff": diff_pool,
                "max_ctrl_tan_diff": diff_ctrl,
                "cal_lor": cal_lor,
                "cal_euc": cal_euc,
            }
            print(
                f"[G-d InitParity] log_pR={diff_pR:.3e} log_pW={diff_pW:.3e} b0={diff_b0:.1e} "
                f"pool={diff_pool:.1e} ctrl={diff_ctrl:.1e} | cal_lor={cal_lor} cal_euc={cal_euc} -> {'PASS' if gd_pass else 'FAIL'}",
                flush=True,
            )
            del net_euc
            torch.cuda.empty_cache()

    # G-e: joint4 shared-geo exact gradient equivalence (TF32=False, FP32, eval grid 128)
    if run_all or args.gate == "ge":
        batches = []
        for t in TASKS_4:
            im, lb = next(iter(datasets_dict[t].train_loader))
            batches.append((im.to(device), lb.to(device)))
        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_cd = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            net = _make_net("lorentz", 1, 1, use_checkpoint=True)
            net.set_eval_quadrature(128)
            ga = _sequential_grads(net, wrapper, heads, batches, use_bf16=False)
            gb = _shared_geo_grads(net, wrapper, heads, batches, device, use_bf16=False)
            missing_a = [n for n, g in ga.items() if g is None]
            missing_b = [n for n, g in gb.items() if g is None]
            diff_sq, ref_sq, max_abs, worst = 0.0, 0.0, 0.0, ""
            for n in ga:
                if ga[n] is None or gb[n] is None:
                    continue
                d = (ga[n] - gb[n]).float()
                ma = float(d.abs().max().item())
                if ma > max_abs:
                    max_abs, worst = ma, n
                diff_sq += float((d ** 2).sum().item())
                ref_sq += float((ga[n].float() ** 2).sum().item())
            rel_l2 = math.sqrt(diff_sq) / (math.sqrt(ref_sq) + 1e-12)
            ge_pass = (missing_a == missing_b) and (max_abs < 1e-5) and (rel_l2 < 1e-5)
            report["gates"]["G-e"] = {
                "passed": ge_pass,
                "max_abs_diff": max_abs,
                "worst_param": worst,
                "rel_l2_diff": rel_l2,
                "missing_seq": missing_a,
                "missing_shared": missing_b,
            }
            print(
                f"[G-e SharedGeoGrad] max_abs={max_abs:.3e} ({worst}) rel_l2={rel_l2:.3e} "
                f"missing={missing_b} -> {'PASS' if ge_pass else 'FAIL'}",
                flush=True,
            )
            del net, ga, gb
            torch.cuda.empty_cache()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cd

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    summary = {k: v["passed"] for k, v in report["gates"].items()}
    print("GATE_SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
