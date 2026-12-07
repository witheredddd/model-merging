import argparse
import json
import os
import torch
import torch.nn.functional as F

from data_and_heads import (
    TASKS_4,
    evaluate_task,
    load_4task_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from lorentz_ops_v3 import wendland_c2_from_dist_sq
from mhron3_net import MHRON3Net
from native_calib_v3 import NativeCircuitCalibrator
from vit_wrapper import FrozenCLIPViTWithDelta


EXPECTED_FULL = {
    "j4_lor_full": {
        "single": {"DTD": 82.18085106382979, "MNIST": 99.44, "SVHN": 94.08, "EuroSAT": 98.66666666666667},
        "union_mean": 85.3149330181245,
    },
    "j4_euc_full": {
        "single": {"DTD": 80.85106382978724, "MNIST": 99.46, "SVHN": 94.12, "EuroSAT": 98.68518518518519},
        "union_mean": 87.84152876280535,
    },
}


def _eval_vec(wrapper, heads, ds_dict, device, dW1, dW2, use_bf16=False):
    out = {}
    for t in TASKS_4:
        out[t] = evaluate_task(wrapper, heads[t], ds_dict[t].test_loader, device, dW1, dW2, use_bf16=use_bf16)["acc"]
    out["mean"] = sum(out[t] for t in TASKS_4) / 4.0
    return out


def _quantiles(t: torch.Tensor):
    flat = t.detach().float().reshape(-1)
    qs = [0.05, 0.25, 0.50, 0.75, 0.95]
    qv = torch.quantile(flat, torch.tensor(qs, device=flat.device)).tolist()
    return {
        "p05": qv[0],
        "p25": qv[1],
        "p50": qv[2],
        "p75": qv[3],
        "p95": qv[4],
        "mean": float(flat.mean().item()),
        "std": float(flat.std().item()),
        "min": float(flat.min().item()),
        "max": float(flat.max().item()),
    }


@torch.no_grad()
def inspect_geometry_and_supports(net: MHRON3Net, full_coverage: bool = False):
    f0 = net.enc_trunk(torch.cat([net.Q0_norm, net.layer_emb(net.layer_ids)], dim=-1))
    r_e = net.role_emb.weight[0].unsqueeze(0).expand(net.N, -1)
    w_e = net.role_emb.weight[1].unsqueeze(0).expand(net.N, -1)
    vR_raw = net.anchor_head(torch.cat([f0, r_e], dim=-1)).view(net.N, net.M_ch, net.d)
    vW_raw = net.anchor_head(torch.cat([f0, w_e], dim=-1)).view(net.N, net.M_ch, net.d)
    s_R_raw = torch.sqrt((vR_raw * vR_raw).sum(dim=-1) + 1e-6)
    s_W_raw = torch.sqrt((vW_raw * vW_raw).sum(dim=-1) + 1e-6)

    _, pR, pW = net.encode_ports()
    rad_R = net._radius(pR)
    rad_W = net._radius(pW)
    rho, rho_head, tau_cone, lam_port, lam_head = net._scales()

    info = {
        "s_prebound_R": _quantiles(s_R_raw),
        "s_prebound_W": _quantiles(s_W_raw),
        "rad_R": _quantiles(rad_R),
        "rad_W": _quantiles(rad_W),
        "rho": rho.detach().cpu().tolist(),
        "rho_head": rho_head.detach().cpu().tolist(),
        "tau_cone": float(tau_cone.item()),
        "lam_port": lam_port.detach().cpu().tolist(),
        "lam_head": lam_head.detach().cpu().tolist(),
    }

    if full_coverage:
        Q = net.quad_z.shape[0]
        pR_b = pR.view(net.L, net.M, net.M_ch, net.d)
        pW_b = pW.view(net.L, net.M, net.M_ch, net.d)
        z_exp = net.quad_z.view(1, 1, Q, net.d)
        rhoR = rho[0].view(1, net.M_ch, 1)
        rhoW = rho[1].view(1, net.M_ch, 1)
        lamR = lam_port[0].view(1, net.M_ch, 1)
        lamW = lam_port[1].view(1, net.M_ch, 1)

        wcov_R, wcov_W = [], []
        ccov_R, ccov_W = [], []
        wk_R, wk_W = [], []
        sc_R, sc_W = [], []

        for l_idx in range(net.L):
            pr_l = pR_b[l_idx].unsqueeze(2)  # [M, M_ch, 1, d]
            pw_l = pW_b[l_idx].unsqueeze(2)
            d2R = net._dist_sq(pr_l, z_exp)  # [M, M_ch, Q]
            d2W = net._dist_sq(pw_l, z_exp)
            wcov_R.append((d2R < (rhoR * rhoR)).float().mean(dim=-1))
            wcov_W.append((d2W < (rhoW * rhoW)).float().mean(dim=-1))
            wk_R.append(wendland_c2_from_dist_sq(d2R, rhoR))
            wk_W.append(wendland_c2_from_dist_sq(d2W, rhoW))

            mR = net._cone_margin(pr_l, z_exp)
            mW = net._cone_margin(pw_l, z_exp)
            ccov_R.append((mR > 0.0).float().mean(dim=-1))
            ccov_W.append((mW > 0.0).float().mean(dim=-1))
            sc_R.append(lamR * torch.sigmoid(mR / tau_cone))
            sc_W.append(lamW * torch.sigmoid(mW / tau_cone))

        info["wendland_cov_R"] = _quantiles(torch.stack(wcov_R, dim=0))
        info["wendland_cov_W"] = _quantiles(torch.stack(wcov_W, dim=0))
        info["cone_exact_cov_R"] = _quantiles(torch.stack(ccov_R, dim=0))
        info["cone_exact_cov_W"] = _quantiles(torch.stack(ccov_W, dim=0))
        info["wendland_k_R_mean"] = float(torch.stack(wk_R, dim=0).mean().item())
        info["wendland_k_W_mean"] = float(torch.stack(wk_W, dim=0).mean().item())
        info["cone_soft_R_mean"] = float(torch.stack(sc_R, dim=0).mean().item())
        info["cone_soft_W_mean"] = float(torch.stack(sc_W, dim=0).mean().item())

        # Calling field energy decomposition: ||abar_t||^2 / ||a_t||^2
        qw = net.quad_w.view(-1, 1)  # [Q, 1]
        cf_energy = {}
        for tid, t in enumerate(TASKS_4):
            a_t = net.compute_task_field(tid)  # [Q, M_ch]
            abar = (qw * a_t).sum(dim=0, keepdim=True)
            atil = a_t - abar
            e_tot_ch = (qw * (a_t * a_t)).sum(dim=0)
            e_bar_ch = (qw * (abar * abar)).sum(dim=0)
            e_til_ch = (qw * (atil * atil)).sum(dim=0)
            ratio_ch = (e_bar_ch / (e_tot_ch + 1e-12)).detach().cpu().tolist()
            ratio_all = float((e_bar_ch.sum() / (e_tot_ch.sum() + 1e-12)).item())
            cf_energy[t] = {
                "mean_energy_frac_all": ratio_all,
                "mean_energy_frac_per_ch": ratio_ch,
                "spatial_energy_frac_all": float((e_til_ch.sum() / (e_tot_ch.sum() + 1e-12)).item()),
            }
        info["calling_field_energy"] = cf_energy

    return info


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
    print(f"[P0Init] tag={args.tag} ckpt={args.ckpt} step={ckpt_step} geometry={margs['geometry']}", flush=True)

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )

    torch.manual_seed(int(margs["seed"]))
    torch.cuda.manual_seed_all(int(margs["seed"]))
    net = MHRON3Net(
        enc.model.visual, calib, num_tasks=4,
        num_quad=margs["num_quad"], geometry=margs["geometry"],
        use_cone=bool(margs["use_cone"]), use_res_native=bool(margs["use_res_native"]),
        use_ov=bool(margs["use_ov"]), use_qk=bool(margs["use_qk"]),
        use_local=bool(margs["use_local"]), use_checkpoint=False,
    )
    step0_geo = inspect_geometry_and_supports(net, full_coverage=False)
    step0_geo["note"] = "approx init (seeded MHRON3Net before load_state_dict)"
    print(
        f"[Step0Approx] rad_R_med={step0_geo['rad_R']['p50']:.4f} "
        f"[p05={step0_geo['rad_R']['p05']:.4f}, p95={step0_geo['rad_R']['p95']:.4f}] "
        f"rhoR={[round(x, 3) for x in step0_geo['rho'][0]]}",
        flush=True,
    )

    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    step1500_geo = inspect_geometry_and_supports(net, full_coverage=True)
    print(
        f"[Step1500Geo] rad_R_med={step1500_geo['rad_R']['p50']:.4f} "
        f"[p05={step1500_geo['rad_R']['p05']:.4f}, p95={step1500_geo['rad_R']['p95']:.4f}] "
        f"wcov_R_mean={step1500_geo['wendland_cov_R']['mean']:.4f} "
        f"ccov_R_mean={step1500_geo['cone_exact_cov_R']['mean']:.4f} "
        f"k_R={step1500_geo['wendland_k_R_mean']:.4f} softC_R={step1500_geo['cone_soft_R_mean']:.4f}",
        flush=True,
    )

    @torch.no_grad()
    def eval_field(a_field, f_c, pR_c, pW_c, geo_c):
        d1, d2, _ = net.forward_from_calling_field_with_ctx(a_field, f_c, pR_c, pW_c, geo_c)
        return d1, d2

    def run_single_and_union(name, field_fn, f_c, pR_c, pW_c, geo_c):
        single = {}
        a_sum = None
        for tid, t in enumerate(TASKS_4):
            a_t = field_fn(tid)
            a_sum = a_t.clone() if a_sum is None else (a_sum + a_t)
            d1, d2 = eval_field(a_t, f_c, pR_c, pW_c, geo_c)
            single[t] = evaluate_task(wrapper, heads[t], val_dict[t].test_loader, device, d1, d2, use_bf16=False)["acc"]
        single["mean"] = sum(single[t] for t in TASKS_4) / 4.0

        d1_u, d2_u = eval_field(a_sum, f_c, pR_c, pW_c, geo_c)
        union = _eval_vec(wrapper, heads, val_dict, device, d1_u, d2_u, use_bf16=False)
        print(
            f"[{name}] Single={single['mean']:.2f}% "
            f"({single['DTD']:.2f}/{single['MNIST']:.2f}/{single['SVHN']:.2f}/{single['EuroSAT']:.2f}) | "
            f"Union={union['mean']:.2f}% "
            f"({union['DTD']:.2f}/{union['MNIST']:.2f}/{union['SVHN']:.2f}/{union['EuroSAT']:.2f})",
            flush=True,
        )
        return {"single": single, "union": union}

    def make_field_fns():
        qw = net.quad_w.view(-1, 1)
        a_list = [net.compute_task_field(tid) for tid in range(4)]
        abar_list = [(qw * a).sum(dim=0, keepdim=True).expand_as(a) for a in a_list]
        atil_list = [a - ab for a, ab in zip(a_list, abar_list)]
        return (
            lambda tid: a_list[tid],
            lambda tid: abar_list[tid],
            lambda tid: atil_list[tid],
        )

    with torch.no_grad():
        f_ctx, pR_ctx, pW_ctx = net.encode_ports()
        geo_ctx = net.build_support_context(pR_ctx, pW_ctx)
        fn_full, fn_mean, fn_spatial = make_field_fns()

        # 1. full + sanity check
        res_full = run_single_and_union("full_M128", fn_full, f_ctx, pR_ctx, pW_ctx, geo_ctx)
        if args.tag in EXPECTED_FULL:
            exp = EXPECTED_FULL[args.tag]
            max_s_diff = max(abs(res_full["single"][t] - exp["single"][t]) for t in TASKS_4)
            u_diff = abs(res_full["union"]["mean"] - exp["union_mean"])
            if max_s_diff > 0.05 or u_diff > 0.05:
                raise RuntimeError(
                    f"Sanity check failed for {args.tag}: max_s_diff={max_s_diff:.4f}, u_diff={u_diff:.4f}"
                )
            print(f"[SanityOK] {args.tag} max_s_diff={max_s_diff:.4f}pp u_diff={u_diff:.4f}pp", flush=True)

        # Save baseline dW for post-quadrature restore verification
        d1_ref, d2_ref = eval_field(fn_full(0), f_ctx, pR_ctx, pW_ctx, geo_ctx)

        # 2. mean_only
        res_mean = run_single_and_union("mean_only_M128", fn_mean, f_ctx, pR_ctx, pW_ctx, geo_ctx)

        # 3. spatial_only
        res_spatial = run_single_and_union("spatial_only_M128", fn_spatial, f_ctx, pR_ctx, pW_ctx, geo_ctx)

        # 4. cone_off
        net.use_cone = False
        geo_nocone = net.build_support_context(pR_ctx, pW_ctx)
        res_cone_off = run_single_and_union("cone_off_M128", fn_full, f_ctx, pR_ctx, pW_ctx, geo_nocone)
        net.use_cone = True

        # 5. dir_rand (keep exact radius, randomize tangent direction; head anchors untouched)
        gen_cpu = torch.Generator(device="cpu").manual_seed(0)
        vR = net._log_o(pR_ctx)
        rR = vR.norm(dim=-1, keepdim=True)
        uR = F.normalize(torch.randn(vR.shape, generator=gen_cpu).to(device=vR.device, dtype=vR.dtype), p=2, dim=-1)
        pR_rand = net._exp_o(uR * rR)

        vW = net._log_o(pW_ctx)
        rW = vW.norm(dim=-1, keepdim=True)
        uW = F.normalize(torch.randn(vW.shape, generator=gen_cpu).to(device=vW.device, dtype=vW.dtype), p=2, dim=-1)
        pW_rand = net._exp_o(uW * rW)

        geo_dir_rand = net.build_support_context(pR_rand, pW_rand)
        res_dir_rand = run_single_and_union("dir_rand_M128", fn_full, f_ctx, pR_rand, pW_rand, geo_dir_rand)

        # 6. perm_ports (permute N dimension independently within each channel; head anchors untouched)
        pR_perm = pR_ctx.clone()
        pW_perm = pW_ctx.clone()
        gen_perm = torch.Generator(device="cpu").manual_seed(0)
        for m in range(net.M_ch):
            perm_r = torch.randperm(net.N, generator=gen_perm).to(pR_perm.device)
            perm_w = torch.randperm(net.N, generator=gen_perm).to(pW_perm.device)
            pR_perm[:, m, :] = pR_ctx[perm_r, m, :]
            pW_perm[:, m, :] = pW_ctx[perm_w, m, :]
        geo_perm = net.build_support_context(pR_perm, pW_perm)
        res_perm = run_single_and_union("perm_ports_M128", fn_full, f_ctx, pR_perm, pW_perm, geo_perm)

        # 7. Quadrature convergence M=256 (recompute geo + calling fields)
        net.set_quadrature(256)
        geo_256 = net.build_support_context(pR_ctx, pW_ctx)
        fn_full_256, fn_mean_256, fn_spatial_256 = make_field_fns()
        res_full_256 = run_single_and_union("full_M256", fn_full_256, f_ctx, pR_ctx, pW_ctx, geo_256)
        res_mean_256 = run_single_and_union("mean_only_M256", fn_mean_256, f_ctx, pR_ctx, pW_ctx, geo_256)
        res_spatial_256 = run_single_and_union("spatial_only_M256", fn_spatial_256, f_ctx, pR_ctx, pW_ctx, geo_256)

        # Restore M=128 and verify exact reproducibility
        net.set_quadrature(128)
        geo_restored = net.build_support_context(pR_ctx, pW_ctx)
        d1_chk, d2_chk = eval_field(net.compute_task_field(0), f_ctx, pR_ctx, pW_ctx, geo_restored)
        restore_diff = max(float((d1_chk - d1_ref).abs().max().item()), float((d2_chk - d2_ref).abs().max().item()))
        print(f"[RestoreM128Check] max_dW_diff={restore_diff:.3e}", flush=True)
        if restore_diff > 1e-5:
            raise RuntimeError(f"M=128 quadrature restoration failed: diff={restore_diff}")

    out = {
        "tag": args.tag,
        "ckpt": args.ckpt,
        "ckpt_step": ckpt_step,
        "geometry": margs["geometry"],
        "notes": {
            "dir_rand": "head anchors untouched; randomized port directions only at exact trained radii",
            "perm_ports": "head anchors untouched; permuted N ports within each channel (seed=0)",
        },
        "geometry_diag": {
            "step0_approx": step0_geo,
            "step1500": step1500_geo,
        },
        "m128": {
            "full": res_full,
            "mean_only": res_mean,
            "spatial_only": res_spatial,
            "cone_off": res_cone_off,
            "dir_rand": res_dir_rand,
            "perm_ports": res_perm,
        },
        "m256": {
            "full": res_full_256,
            "mean_only": res_mean_256,
            "spatial_only": res_spatial_256,
            "restore_m128_max_dW_diff": restore_diff,
        },
    }

    os.makedirs("results", exist_ok=True)
    out_path = f"results/{args.tag}_p0_spatial.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"P0_DONE {args.tag} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
