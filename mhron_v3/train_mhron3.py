import argparse
import json
import math
import os
import time
import torch
import torch.nn.functional as F

from data_and_heads import (
    TASKS_4,
    evaluate_task,
    load_4task_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from mhron3_net import MHRON3Net
from native_calib_v3 import NativeCircuitCalibrator
from vit_wrapper import FrozenCLIPViTWithDelta

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def _group_grad_norms(net: torch.nn.Module) -> dict:
    """Compute per-module L2 gradient norms (unclipped) for pathway telemetry."""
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
        ("head_io", ("head_role_emb", "head_io_net", "raw_rho_head")),
        ("ports_enc", ("layer_emb", "enc_trunk", "role_emb", "anchor_head", "raw_rho", "raw_cone_lambda", "raw_tau_cone", "raw_head_lambda")),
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


def _run_val_eval(net, wrapper, heads, datasets_dict, active_tasks, device):
    net.eval()
    ev_map = {}
    for tid, tname in enumerate(active_tasks):
        with torch.no_grad():
            dW1, dW2, info = net.forward_task_deltas(tid)
        ev = evaluate_task(wrapper, heads[tname], datasets_dict[tname].test_loader, device, dW1, dW2, use_bf16=True)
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
    return mean_acc, mean_ce, ev_map


def _run_best_ablation_audit(net, wrapper, heads, datasets_dict, active_tasks, device) -> dict:
    net.eval()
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
                ev = evaluate_task(wrapper, heads[tname], datasets_dict[tname].test_loader, device, d1, d2, use_bf16=True)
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
    parser.add_argument("--mode", choices=["single_svhn", "joint4"], required=True)
    parser.add_argument("--geometry", choices=["lorentz", "euclidean"], default="lorentz")
    parser.add_argument("--use_cone", type=int, default=1)
    parser.add_argument("--use_res_native", type=int, default=1)
    parser.add_argument("--use_ov", type=int, default=1)
    parser.add_argument("--use_qk", type=int, default=1)
    parser.add_argument("--use_local", type=int, default=1)
    parser.add_argument("--use_checkpoint", type=int, default=1)
    parser.add_argument("--num_quad", type=int, default=128)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--lr_main", type=float, default=3e-4)
    parser.add_argument("--lr_ctrl", type=float, default=2e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_name", type=str, required=True)
    args = parser.parse_args()

    if args.steps is None:
        args.steps = 1000 if args.mode == "single_svhn" else 1500
    if args.eval_every is None:
        args.eval_every = 250 if args.mode == "single_svhn" else 500

    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=args.batch_size, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(datasets_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )

    active_tasks = ["SVHN"] if args.mode == "single_svhn" else TASKS_4
    num_tasks = len(active_tasks)

    # Re-seed strictly before network construction so all ablations share identical initial weights
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    net = MHRON3Net(
        enc.model.visual,
        calib,
        num_tasks=num_tasks,
        num_quad=args.num_quad,
        geometry=args.geometry,
        use_cone=bool(args.use_cone),
        use_res_native=bool(args.use_res_native),
        use_ov=bool(args.use_ov),
        use_qk=bool(args.use_qk),
        use_local=bool(args.use_local),
        use_checkpoint=bool(args.use_checkpoint),
    )

    ctrl_params, main_params = [], []
    for pname, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("task_c", "task_raw_s", "field_", "raw_gain_", "raw_cone_lambda", "raw_head_lambda", "raw_rho", "raw_tau")):
            ctrl_params.append(p)
        else:
            main_params.append(p)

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
        zs_eval[t] = evaluate_task(wrapper, heads[t], datasets_dict[t].test_loader, device, None, None, use_bf16=True)
    zs_mean = sum(zs_eval[t]["acc"] for t in active_tasks) / num_tasks
    print(f"[Init] mode={args.mode} geom={args.geometry} M={args.num_quad} seed={args.seed} save={args.save_name} ZeroShotMean={zs_mean:.2f}%")

    init_acc, init_ce, init_map = _run_val_eval(net, wrapper, heads, datasets_dict, active_tasks, device)
    print(
        f"[Eval step=   0] MeanValAcc={init_acc:.2f}% MeanValCE={init_ce:.4f} | "
        + ", ".join(
            f"{t}={init_map[t]['acc']:.2f}%(ce={init_map[t]['ce']:.4f},dW1={init_map[t]['dW1_norm']:.3f},dW2={init_map[t]['dW2_norm']:.3f})"
            for t in active_tasks
        )
    )

    history = {
        "args": vars(args),
        "zeroshot": zs_eval,
        "train_logs": [],
        "evals": [{"step": 0, "mean_acc": init_acc, "mean_ce": init_ce, "per_task": init_map}],
    }
    best_mean = -1.0
    best_ckpt = f"checkpoints/{args.save_name}_best.pt"
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        tot_ce = 0.0
        info_list = []
        if num_tasks == 1:
            for tid, tname in enumerate(active_tasks):
                imgs, labels = next(train_iters[tid])
                if step == 1:
                    print(
                        f"[BatchCheck step=1 {tname}] labels[:8]={labels[:8].tolist()} img_sum={float(imgs.sum().item()):.2f}"
                    )
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                hb4 = wrapper.extract_b4(imgs, use_bf16=True)
                dW1, dW2, info = net.forward_task_deltas(tid)
                feats = wrapper.forward_from_b5(hb4, dW1, dW2, use_bf16=True)
                loss_t = F.cross_entropy(heads[tname](feats).float(), labels) / float(num_tasks)
                loss_t.backward()
                tot_ce += float(loss_t.item())
                info_list.append(info)
        else:
            # Shared-geo two-stage exact gradient accumulation across tasks (1x encode_ports + build_support_context per step)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                f_ctx, pR_ctx, pW_ctx = net.encode_ports()
                geo_ctx = net.build_support_context(pR_ctx, pW_ctx)
            ctx_keys = ("phi_R", "phi_W", "chi_ov_in", "chi_ov_out", "chi_qk_in", "chi_qk_out", "kappa_ov", "kappa_qk")
            ctx_tensors = [f_ctx, pR_ctx, pW_ctx] + [geo_ctx[k] for k in ctx_keys]
            grad_ctx_acc = [torch.zeros_like(t) for t in ctx_tensors]
            ctx_used = [False] * len(ctx_tensors)

            for tid, tname in enumerate(active_tasks):
                imgs, labels = next(train_iters[tid])
                if step == 1:
                    print(
                        f"[BatchCheck step=1 {tname}] labels[:8]={labels[:8].tolist()} img_sum={float(imgs.sum().item()):.2f}"
                    )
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

        need_log = (step % args.log_every == 0) or (step == 1)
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
                "raw_msg_norms": avg_inf["raw_msg_norms"],
                "proj_msg_norms": avg_inf["proj_msg_norms"],
                "proj_msg_shares": avg_inf["proj_msg_shares"],
                "grad_norms": grad_norms,
                "ms_per_step": dt * 1000.0,
            }
            history["train_logs"].append(log_rec)
            shares_s = {k: round(v, 3) for k, v in avg_inf["proj_msg_shares"].items()}
            gnorm_s = {k: round(v, 4) for k, v in grad_norms.items()}
            print(
                f"Step {step:4d}/{args.steps} | L={tot_ce:.4f} | eta={avg_inf['eta_mean']:.5f} | "
                f"dW=({avg_inf['dW1_norm']:.3f},{avg_inf['dW2_norm']:.3f}) | "
                f"r_p={shares_s} | g={gnorm_s} | {dt*1000:.1f}ms/step"
            )

        if step % args.eval_every == 0 or step == args.steps:
            mean_acc, mean_ce, ev_map = _run_val_eval(net, wrapper, heads, datasets_dict, active_tasks, device)
            rec = {"step": step, "mean_acc": mean_acc, "mean_ce": mean_ce, "per_task": ev_map}
            history["evals"].append(rec)
            print(
                f"[Eval step={step:4d}] MeanValAcc={mean_acc:.2f}% MeanValCE={mean_ce:.4f} | "
                + ", ".join(
                    f"{t}={ev_map[t]['acc']:.2f}%(ce={ev_map[t]['ce']:.4f},dW1={ev_map[t]['dW1_norm']:.3f},dW2={ev_map[t]['dW2_norm']:.3f})"
                    for t in active_tasks
                )
            )
            if mean_acc > best_mean:
                best_mean = mean_acc
                torch.save({"step": step, "mean_acc": mean_acc, "args": vars(args), "state_dict": net.state_dict()}, best_ckpt)

    torch.save({"step": args.steps, "args": vars(args), "state_dict": net.state_dict()}, f"checkpoints/{args.save_name}_last.pt")

    best_payload = torch.load(best_ckpt, map_location=device, weights_only=False)
    net.load_state_dict(best_payload["state_dict"])
    ab_audit = _run_best_ablation_audit(net, wrapper, heads, datasets_dict, active_tasks, device)
    history["best_ablation_audit"] = ab_audit
    print(f"[BestAblationAudit best_step={best_payload['step']}]")
    for vname, vrec in ab_audit.items():
        first_t = active_tasks[0]
        rel_d = vrec["per_task"][first_t]["rel_delta_vs_best"]
        print(f"  {vname:10s}: MeanValAcc={vrec['mean_acc']:.2f}% MeanValCE={vrec['mean_ce']:.4f} rel_dW_delta={rel_d:.4f}")

    with open(f"results/{args.save_name}_train.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"DONE {args.save_name}: best_mean={best_mean:.2f}%")


if __name__ == "__main__":
    main()
