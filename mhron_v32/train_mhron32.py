import argparse
import json
import math
import os
import time
import torch
import torch.nn.functional as F

from data_and_heads import (
    evaluate_task,
    load_4task_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from diag_helpers_v32 import (
    atomic_save_json,
    compute_dag_and_hasse,
    disable_tf32,
    evaluate_multi_deltas_shared,
    radial_tercile_breakdown,
    support_redundancy_stats,
)
from mhron32_net import MHRON32Net
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import (
    build_or_load_native_co_features,
    build_or_load_native_kr_features,
    build_or_load_native_kr_l2_features,
    build_or_load_native_port_features,
)
from vit_wrapper import FrozenCLIPViTWithDelta


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def _group_grad_norms(net: torch.nn.Module) -> dict:
    sq = {
        "local": 0.0,
        "res": 0.0,
        "ov": 0.0,
        "qk": 0.0,
        "head_io": 0.0,
        "ports_enc": 0.0,
        "field": 0.0,
        "evo_dec": 0.0,
        "other": 0.0,
    }
    rules = [
        ("local", ("xi_net", "rel_R_net", "rel_W_net", "A_local_logits", "P_local", "raw_gain_local", "raw_tau_s")),
        ("res", ("P_res", "raw_gain_res")),
        ("ov", ("ov_v_proj", "P_ov", "raw_gain_ov", "raw_tau_kappa_ov")),
        ("qk", ("qk_v_proj", "P_qk", "raw_gain_qk", "raw_tau_kappa_qk")),
        ("head_io", ("head_role_emb", "head_io_net", "raw_rho_head", "head_native_proj")),
        ("ports_enc", ("layer_emb", "enc_trunk", "role_emb", "anchor_head", "native_dir_proj", "raw_rho", "raw_cone_lambda", "raw_tau_cone", "raw_head_lambda")),
        ("field", ("task_c", "task_raw_s", "field_")),
        ("evo_dec", ("V_src", "U_src", "evo_", "phi_", "dec_", "gamma_")),
    ]
    total_sq = 0.0
    for pname, p in net.named_parameters():
        if p.grad is None:
            continue
        g_sq = float((p.grad.detach().float() ** 2).sum().item())
        total_sq += g_sq
        matched = False
        for grp, keys in rules:
            if any(k in pname for k in keys):
                sq[grp] += g_sq
                matched = True
                break
        if not matched:
            sq["other"] += g_sq
    out = {k: math.sqrt(v) for k, v in sq.items() if k != "other" or v > 0.0}
    out["total"] = math.sqrt(total_sq)
    return out


def _avg_task_infos(info_list: list) -> dict:
    keys_path = ("local", "res", "ov", "qk")
    n = float(max(len(info_list), 1))
    return {
        "eta_mean": sum(float(inf["eta_layer"].mean().item()) for inf in info_list) / n,
        "dW1_norm": sum(float(inf["dW1_norm"]) for inf in info_list) / n,
        "dW2_norm": sum(float(inf["dW2_norm"]) for inf in info_list) / n,
        "raw_msg_norms": {k: sum(float(inf["raw_msg_norms"][k]) for inf in info_list) / n for k in keys_path},
        "proj_msg_norms": {k: sum(float(inf["proj_msg_norms"][k]) for inf in info_list) / n for k in keys_path},
        "proj_msg_shares": {k: sum(float(inf["proj_msg_shares"][k]) for inf in info_list) / n for k in keys_path},
    }


def _run_val_eval(net: MHRON32Net, wrapper, heads, datasets_dict, active_tasks, device, num_quad: int):
    disable_tf32()
    net.eval()
    net.set_eval_quadrature(num_quad)
    ev_map = {}
    for tid, tname in enumerate(active_tasks):
        with torch.no_grad():
            dW1, dW2, info = net.forward_task_deltas(tid)
        ev = evaluate_task(wrapper, heads[tname], datasets_dict[tname].test_loader, device, dW1, dW2, use_bf16=False)
        ev["dW1_norm"] = float(info["dW1_norm"])
        ev["dW2_norm"] = float(info["dW2_norm"])
        ev["eta_mean"] = float(info["eta_layer"].mean().item())
        ev["eta_layer"] = [float(x) for x in info["eta_layer"].tolist()]
        ev["raw_msg_norms"] = dict(info["raw_msg_norms"])
        ev["proj_msg_norms"] = dict(info["proj_msg_norms"])
        ev["proj_msg_shares"] = dict(info["proj_msg_shares"])
        ev_map[tname] = ev

    n = float(len(active_tasks))
    mean_acc = sum(ev_map[t]["acc"] for t in active_tasks) / n
    mean_ce = sum(ev_map[t]["ce"] for t in active_tasks) / n
    proj_shares_mean = {
        k: sum(ev_map[t]["proj_msg_shares"][k] for t in active_tasks) / n for k in ("local", "res", "ov", "qk")
    }
    geom_stats = net.collect_v31_geom_stats(active_tasks=active_tasks)
    geom_stats["proj_msg_shares_mean"] = proj_shares_mean
    geom_stats["calling_diagnostics"] = net.get_calling_field_diagnostics(active_tasks)

    with torch.no_grad():
        f_ctx, pR_ctx, pW_ctx = net.encode_ports()
        geo_ctx = net.build_support_context(pR_ctx, pW_ctx)
        if net._port_aux is not None:
            rho_fl = net._port_aux["rhoR"].reshape(-1)
            geom_stats["rho_saturation"] = {
                "rho_max_v31": net.rho_max_v31,
                "frac_rho_gt_95pct_max": float((rho_fl > 0.95 * net.rho_max_v31).float().mean().item()),
                "frac_sigma_gt_098": float(
                    ((rho_fl - net.rho_min_v31) / max(net.rho_max_v31 - net.rho_min_v31, 1e-6) > 0.98).float().mean().item()
                ),
            }

        geom_stats["support_redundancy"] = support_redundancy_stats(net, pR_ctx, seed=101)
        geom_stats["radial_terciles"] = radial_tercile_breakdown(net, pR_ctx, geo_ctx, active_tasks)

        pR_ch0 = pR_ctx.view(net.N, net.M_ch, net.d)[:, 0, :]
        rR_ch0 = net._radius(pR_ch0).reshape(-1)
        idx_ch0 = torch.randperm(net.N, generator=torch.Generator(device="cpu").manual_seed(0))[:1024].to(device)
        dag_ch0 = compute_dag_and_hasse(pR_ch0[idx_ch0].double(), rR_ch0[idx_ch0].double(), net.geometry, net.r0_cone)
        geom_stats["cone_dag_cross_neuron_ch0"] = {
            k: v for k, v in dag_ch0.items() if k not in ("Adj", "Hasse", "depth")
        }

        # Union + support ablations under strict FP32 (TF32=False)
        val_ab = {}
        val_union_detail = {}
        if len(active_tasks) >= 2:
            qw = net.quad_w.view(-1, 1)
            a_tasks = [net.compute_task_field(tid) for tid in range(len(active_tasks))]
            a_union = sum(a_tasks)
            d_union = net.forward_from_calling_field_with_ctx(a_union, f_ctx, pR_ctx, pW_ctx, geo_ctx)[:2]
            d_mean = {}
            for tid, a_t in enumerate(a_tasks):
                a_bar = (qw * a_t).sum(dim=0, keepdim=True).expand_as(a_t)
                d_mean[tid] = net.forward_from_calling_field_with_ctx(a_bar, f_ctx, pR_ctx, pW_ctx, geo_ctx)[:2]

            mode_deltas = {}
            for smode in ("drop_H", "g0"):
                net.support_mode = smode
                geo_sm = net.build_support_context(pR_ctx, pW_ctx)
                mode_deltas[smode] = {
                    tid: net.forward_from_calling_field_with_ctx(a_tasks[tid], f_ctx, pR_ctx, pW_ctx, geo_sm)[:2]
                    for tid in range(len(active_tasks))
                }
            net.support_mode = "mix"

            acc_sums = {k: 0.0 for k in ("union", "mean_only", "drop_H", "g0")}
            for tid, tname in enumerate(active_tasks):
                variants_t = {
                    "union": (d_union[0].cpu(), d_union[1].cpu()),
                    "mean_only": (d_mean[tid][0].cpu(), d_mean[tid][1].cpu()),
                    "drop_H": (mode_deltas["drop_H"][tid][0].cpu(), mode_deltas["drop_H"][tid][1].cpu()),
                    "g0": (mode_deltas["g0"][tid][0].cpu(), mode_deltas["g0"][tid][1].cpu()),
                }
                res_t = evaluate_multi_deltas_shared(wrapper, heads[tname], datasets_dict[tname].test_loader, device, variants_t)
                val_union_detail[tname] = res_t["union"]["acc"]
                for k in acc_sums:
                    acc_sums[k] += res_t[k]["acc"]
            for k in acc_sums:
                val_ab[k] = acc_sums[k] / n
        geom_stats["val_ablations"] = val_ab
        geom_stats["val_union_detail"] = val_union_detail

    return mean_acc, mean_ce, ev_map, geom_stats


def _run_best_ablation_audit(net: MHRON32Net, wrapper, heads, datasets_dict, active_tasks, device, num_quad: int) -> dict:
    disable_tf32()
    net.eval()
    net.set_eval_quadrature(num_quad)
    base_deltas = {}
    for tid, tname in enumerate(active_tasks):
        with torch.no_grad():
            d1, d2, _ = net.forward_task_deltas(tid)
        base_deltas[tname] = (d1.detach(), d2.detach())

    variants = [
        ("FullBest", None),
        ("NoLocal", "use_local"),
        ("NoRes", "use_res_native"),
        ("NoOV", "use_ov"),
        ("NoQK", "use_qk"),
    ]
    audit = {}
    for vname, attr in variants:
        orig_val = getattr(net, attr) if attr is not None else None
        if attr is not None:
            setattr(net, attr, False)
        try:
            per_task = {}
            for tid, tname in enumerate(active_tasks):
                with torch.no_grad():
                    d1, d2, info = net.forward_task_deltas(tid)
                b1, b2 = base_deltas[tname]
                diff_sq = float(((d1 - b1) ** 2).sum().item() + ((d2 - b2) ** 2).sum().item())
                base_sq = float((b1 ** 2).sum().item() + (b2 ** 2).sum().item())
                rel_delta = math.sqrt(diff_sq) / (math.sqrt(base_sq) + 1e-12)
                ev = evaluate_task(wrapper, heads[tname], datasets_dict[tname].test_loader, device, d1, d2, use_bf16=False)
                ev["dW1_norm"] = float(info["dW1_norm"])
                ev["dW2_norm"] = float(info["dW2_norm"])
                ev["rel_delta_vs_best"] = rel_delta
                ev["proj_msg_norms"] = dict(info["proj_msg_norms"])
                ev["proj_msg_shares"] = dict(info["proj_msg_shares"])
                per_task[tname] = ev
            n = float(len(active_tasks))
            audit[vname] = {
                "mean_acc": sum(per_task[t]["acc"] for t in active_tasks) / n,
                "mean_ce": sum(per_task[t]["ce"] for t in active_tasks) / n,
                "per_task": per_task,
            }
        finally:
            if attr is not None:
                setattr(net, attr, orig_val)
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, default="DTD,EuroSAT")
    parser.add_argument("--geometry", choices=["lorentz", "euclidean"], default="lorentz")
    parser.add_argument("--field_mode", choices=["indep", "shared", "v30"], required=True)
    parser.add_argument("--n_ctrl", type=int, default=8)
    parser.add_argument("--n_shared_basis", type=int, default=16)
    parser.add_argument("--r0_cone", type=float, default=0.5)
    parser.add_argument("--mu_min", type=float, default=0.1)
    parser.add_argument("--geom_dim", type=int, default=2)
    parser.add_argument("--dir_init_mode", type=str, default="native_kr_l2_bal")
    parser.add_argument("--rho_max_v31", type=float, default=4.00)
    parser.add_argument("--cone_tau_mode", choices=["abs", "rel"], default="abs")
    parser.add_argument("--num_quad", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_steps", type=str, default="0,50,250,500,1000,1500")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--lr_main", type=float, default=3e-4)
    parser.add_argument("--lr_ctrl", type=float, default=2e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_name", type=str, required=True)
    args = parser.parse_args()

    tf32_state = disable_tf32()
    active_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    num_tasks = len(active_tasks)
    assert num_tasks >= 2
    eval_set = {int(x.strip()) for x in args.eval_steps.split(",") if x.strip()} | {0, args.steps}

    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=args.batch_size, num_workers=4)

    calib_imgs, calib_meta = sample_train_calibration_batch(datasets_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual,
        calib_imgs,
        calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16,
        rank_ov=16,
        rank_qk=16,
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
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

    net = MHRON32Net(
        enc.model.visual,
        calib,
        num_tasks=num_tasks,
        geom_dim=args.geom_dim,
        num_quad=args.num_quad,
        geometry=args.geometry,
        geom_v31=1,
        field_v31=1 if args.field_mode != "v30" else 0,
        field_mode=args.field_mode,
        mu_min=args.mu_min,
        n_ctrl=args.n_ctrl,
        n_shared_basis=args.n_shared_basis,
        r0_cone=args.r0_cone,
        rho_max_v31=args.rho_max_v31,
        cone_tau_mode=args.cone_tau_mode,
        dir_init_mode=args.dir_init_mode,
        native_feats=native_feats,
    )
    assert not hasattr(net, "task_raw_s_ch"), "Redundant task_raw_s_ch must be removed"

    ctrl_params, main_params = [], []
    calling_param_count = 0
    for pname, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("task_c", "task_raw_s", "field_", "raw_gain_", "raw_cone_lambda", "raw_head_lambda", "raw_rho", "raw_tau")):
            ctrl_params.append(p)
        else:
            main_params.append(p)
        if pname.startswith("field_"):
            calling_param_count += int(p.numel())

    optimizer = torch.optim.AdamW(
        [
            {"params": main_params, "lr": args.lr_main, "weight_decay": args.wd},
            {"params": ctrl_params, "lr": args.lr_ctrl, "weight_decay": 0.0},
        ]
    )

    def _lr_fac(step_i: int) -> float:
        if step_i < args.warmup_steps:
            return float(step_i + 1) / float(max(args.warmup_steps, 1))
        prog = float(step_i - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [_lr_fac, _lr_fac])
    train_loaders = []
    for tid, t in enumerate(active_tasks):
        gen = torch.Generator()
        gen.manual_seed(args.seed + 1000 + tid)
        train_loaders.append(
            torch.utils.data.DataLoader(
                datasets_dict[t].train_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=4,
                pin_memory=True,
                generator=gen,
            )
        )
    train_iters = [infinite_loader(ld) for ld in train_loaders]

    zs_eval = {}
    for t in active_tasks:
        zs_eval[t] = evaluate_task(wrapper, heads[t], datasets_dict[t].test_loader, device, None, None, use_bf16=False)
    zs_mean = sum(zs_eval[t]["acc"] for t in active_tasks) / num_tasks
    print(
        f"[Init v3.2] tasks={active_tasks} geom={args.geometry} field_mode={args.field_mode} "
        f"calling_params={calling_param_count} tf32={tf32_state} save={args.save_name} ZS_FP32={zs_mean:.2f}%",
        flush=True,
    )

    init_acc, init_ce, init_map, init_geom = _run_val_eval(net, wrapper, heads, datasets_dict, active_tasks, device, args.num_quad)
    print(
        f"[Eval step=   0] MeanValAcc={init_acc:.2f}% MeanValCE={init_ce:.4f} | "
        + ", ".join(f"{t}={init_map[t]['acc']:.2f}%(ce={init_map[t]['ce']:.4f})" for t in active_tasks),
        flush=True,
    )

    history = {
        "args": vars(args),
        "active_tasks": active_tasks,
        "calling_param_count": calling_param_count,
        "tf32_state": tf32_state,
        "zeroshot": zs_eval,
        "train_logs": [],
        "evals": [{"step": 0, "mean_acc": init_acc, "mean_ce": init_ce, "per_task": init_map, "geom": init_geom}],
    }
    torch.save({"step": 0, "mean_acc": init_acc, "mean_ce": init_ce, "args": vars(args), "state_dict": net.state_dict()}, f"checkpoints/{args.save_name}_step0000.pt")
    atomic_save_json(history, f"results/{args.save_name}_train.json")
    best_mean = -1.0
    best_ckpt = f"checkpoints/{args.save_name}_best.pt"
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        tot_ce = 0.0
        info_list = []

        net.resample_train_quadrature(args.seed * 100003 + step)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            f_ctx, pR_ctx, pW_ctx = net.encode_ports()
            geo_ctx = net.build_support_context(pR_ctx, pW_ctx)
        ctx_keys = ("phi_R", "phi_W", "chi_ov_in", "chi_ov_out", "chi_qk_in", "chi_qk_out", "kappa_ov", "kappa_qk")
        ctx_tensors = [f_ctx, pR_ctx, pW_ctx] + [geo_ctx[k] for k in ctx_keys]
        grad_ctx_acc = [torch.zeros_like(t) for t in ctx_tensors]
        ctx_used = [False] * len(ctx_tensors)

        for tid, tname in enumerate(active_tasks):
            imgs, labels = next(train_iters[tid])
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            hb4 = wrapper.extract_b4(imgs, use_bf16=True)

            ctx_leaves = [t.detach().requires_grad_(True) for t in ctx_tensors]
            f_l, pR_l, pW_l = ctx_leaves[0], ctx_leaves[1], ctx_leaves[2]
            geo_l = {k: ctx_leaves[3 + idx] for idx, k in enumerate(ctx_keys)}
            a_field = net.compute_task_field(tid)
            dW1, dW2, info = net.forward_from_calling_field_with_ctx(a_field, f_l, pR_l, pW_l, geo_l)
            feats = wrapper.forward_from_b5(hb4, dW1, dW2, use_bf16=True)
            loss_t = F.cross_entropy(heads[tname](feats).float(), labels) / float(num_tasks)
            loss_t.backward()
            tot_ce += float(loss_t.item())
            info_list.append(info)

            for i_c, lf in enumerate(ctx_leaves):
                if lf.grad is not None:
                    grad_ctx_acc[i_c].add_(lf.grad)
                    ctx_used[i_c] = True
            del imgs, labels, hb4, ctx_leaves, f_l, pR_l, pW_l, geo_l, a_field, dW1, dW2, feats, loss_t

        active_pairs = [(t, g) for t, g, used in zip(ctx_tensors, grad_ctx_acc, ctx_used) if used]
        if active_pairs:
            torch.autograd.backward([p[0] for p in active_pairs], [p[1] for p in active_pairs])
        del f_ctx, pR_ctx, pW_ctx, geo_ctx, ctx_tensors, grad_ctx_acc, active_pairs

        if not math.isfinite(tot_ce):
            raise RuntimeError(f"Non-finite train_ce={tot_ce} at step {step}")

        need_log = (step <= 10) or (step % args.log_every == 0)
        grad_norms = _group_grad_norms(net) if need_log else None
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if need_log:
            dt = (time.perf_counter() - t0) / max(step, 1)
            avg_inf = _avg_task_infos(info_list)
            log_rec = {
                "step": step,
                "train_ce": tot_ce,
                "eta_mean": avg_inf["eta_mean"],
                "dW1_norm": avg_inf["dW1_norm"],
                "dW2_norm": avg_inf["dW2_norm"],
                "proj_msg_shares": avg_inf["proj_msg_shares"],
                "grad_norms": grad_norms,
                "ms_per_step": dt * 1000.0,
            }
            history["train_logs"].append(log_rec)
            shares_s = {k: round(v, 3) for k, v in avg_inf["proj_msg_shares"].items()}
            gnorm_s = {k: round(v, 4) for k, v in grad_norms.items()}
            print(
                f"Step {step:4d}/{args.steps} | L={tot_ce:.4f} | eta={avg_inf['eta_mean']:.5f} | "
                f"dW=({avg_inf['dW1_norm']:.3f},{avg_inf['dW2_norm']:.3f}) | r_p={shares_s} | g={gnorm_s} | {dt*1000:.1f}ms/step",
                flush=True,
            )

        if step in eval_set or step == args.steps:
            mean_acc, mean_ce, ev_map, geom_stats = _run_val_eval(net, wrapper, heads, datasets_dict, active_tasks, device, args.num_quad)
            rec = {"step": step, "mean_acc": mean_acc, "mean_ce": mean_ce, "per_task": ev_map, "geom": geom_stats}
            history["evals"].append(rec)
            ab_s = {k: round(float(v), 2) for k, v in geom_stats.get("val_ablations", {}).items() if isinstance(v, (int, float))}
            d0_s = geom_stats.get("cone_dag_cross_neuron_ch0", {})
            sr_s = geom_stats.get("support_redundancy", {})
            l_er = sr_s.get("Lhat_R", {}).get("erank_PR", 0.0)
            h_er = sr_s.get("Hhat_R", {}).get("erank_PR", 0.0)
            vt_s = {t: round(geom_stats["calling_field"][t]["V_t"], 4) for t in active_tasks}
            print(
                f"[Eval step={step:4d}] MeanValAcc={mean_acc:.2f}% MeanValCE={mean_ce:.4f} ab={ab_s} | "
                + ", ".join(f"{t}={ev_map[t]['acc']:.2f}%(ce={ev_map[t]['ce']:.4f})" for t in active_tasks),
                flush=True,
            )
            print(
                f"[Geom step={step:4d}] ccov={geom_stats['exact_cone_cov']['mean']:.4f} "
                f"erank(L={l_er:.2f},H={h_er:.2f}) DAG0(e={d0_s.get('n_edges',0)},h={d0_s.get('n_hasse',0)},d={d0_s.get('max_depth',0)}) V_t={vt_s}",
                flush=True,
            )
            torch.save(
                {"step": step, "mean_acc": mean_acc, "mean_ce": mean_ce, "args": vars(args), "state_dict": net.state_dict()},
                f"checkpoints/{args.save_name}_step{step:04d}.pt",
            )
            if step == 50 and ((not math.isfinite(mean_ce)) or (mean_ce > init_ce * 1.5)):
                atomic_save_json(history, f"results/{args.save_name}_train.json")
                raise RuntimeError(f"Smoke50Check failed: mean_ce={mean_ce:.4f} vs init_ce={init_ce:.4f}")
            if mean_acc > best_mean:
                best_mean = mean_acc
                torch.save({"step": step, "mean_acc": mean_acc, "args": vars(args), "state_dict": net.state_dict()}, best_ckpt)
            atomic_save_json(history, f"results/{args.save_name}_train.json")

    torch.save({"step": args.steps, "args": vars(args), "state_dict": net.state_dict()}, f"checkpoints/{args.save_name}_last.pt")

    best_payload = torch.load(best_ckpt, map_location=device, weights_only=False)
    net.load_state_dict(best_payload["state_dict"])
    ab_audit = _run_best_ablation_audit(net, wrapper, heads, datasets_dict, active_tasks, device, args.num_quad)
    history["best_ablation_audit"] = ab_audit
    peak_mem_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    history["max_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
    history["max_memory_allocated_gb"] = peak_mem_gb

    print(f"[BestAblationAudit best_step={best_payload['step']}]", flush=True)
    for vname, vrec in ab_audit.items():
        first_t = active_tasks[0]
        rel_d = vrec["per_task"][first_t]["rel_delta_vs_best"]
        print(f"  {vname:10s}: MeanValAcc={vrec['mean_acc']:.2f}% MeanValCE={vrec['mean_ce']:.4f} rel_dW_delta={rel_d:.4f}", flush=True)
    print(f"PEAK_VRAM_GB={peak_mem_gb:.2f}", flush=True)

    atomic_save_json(history, f"results/{args.save_name}_train.json")
    print(f"DONE {args.save_name}: best_mean={best_mean:.2f}%", flush=True)


if __name__ == "__main__":
    main()
