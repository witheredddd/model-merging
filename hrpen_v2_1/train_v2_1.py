import argparse
import json
import math
import os
import time
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, evaluate_task, load_clip_and_heads, load_4task_datasets
from hlof_net import HyperbolicLocalOperatorField
from vit_wrapper import FrozenCLIPViTWithDelta


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def grad_norm_of(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float((p.grad.detach().float() ** 2).sum().item())
    return sq ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single_svhn", "joint4"], required=True)
    parser.add_argument("--geometry", choices=["lorentz", "euclidean"], default="lorentz")
    parser.add_argument("--num_points", type=int, default=4)
    parser.add_argument("--use_native_stream", type=int, default=1)
    parser.add_argument("--use_spatial_contrast", type=int, default=1)
    parser.add_argument("--nat_init_scale", type=float, default=10.0)
    parser.add_argument("--perturb_std", type=float, default=0.06)
    parser.add_argument("--use_checkpoint", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--diag_every", type=int, default=None)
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
    if args.diag_every is None:
        args.diag_every = 250 if args.mode == "single_svhn" else 250

    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    enc, heads = load_clip_and_heads(
        cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device
    )
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=args.batch_size, num_workers=4)

    active_tasks = ["SVHN"] if args.mode == "single_svhn" else TASKS_4
    num_tasks = len(active_tasks)

    hlof = HyperbolicLocalOperatorField(
        enc.model.visual,
        num_tasks=num_tasks,
        num_points=args.num_points,
        geometry=args.geometry,
        use_native_stream=bool(args.use_native_stream),
        use_spatial_contrast=bool(args.use_spatial_contrast),
        nat_init_scale=args.nat_init_scale,
        perturb_std=args.perturb_std,
        use_checkpoint=bool(args.use_checkpoint),
    ).to(device)

    param_groups = hlof.optimizer_param_groups(lr_main=args.lr_main, lr_ctrl=args.lr_ctrl, wd=args.wd)
    opt = torch.optim.AdamW(param_groups)

    def lr_lambda(step_idx: int) -> float:
        w = max(0, int(args.warmup_steps))
        if w > 0 and step_idx < w:
            return 0.05 + 0.95 * float(step_idx + 1) / float(w)
        denom = max(1, int(args.steps) - w)
        progress = min(1.0, float(max(0, step_idx - w)) / float(denom))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    ctrl_params = list(hlof.task_v.parameters()) + list(hlof.task_raw_alpha.parameters())
    ctrl_ids = {id(p) for p in ctrl_params}
    non_ctrl_params = [p for p in hlof.parameters() if p.requires_grad and id(p) not in ctrl_ids]

    iters = {t: infinite_loader(datasets_dict[t].train_loader) for t in active_tasks}

    # Initial FP32 evaluation & step-0 telemetry
    hlof.eval()
    init_eval = {}
    init_diag = {}
    with torch.no_grad():
        for t_idx, task in enumerate(active_tasks):
            dW1, dW2, _ = hlof.forward_task_deltas(t_idx, apply_perturb=False)
            init_eval[task] = evaluate_task(
                wrapper, heads[task], datasets_dict[task].test_loader, device, dW1, dW2, use_bf16=False
            )
            init_diag[task] = hlof.collect_field_diagnostics(t_idx)

    diag_history = [{"step": 0, "tasks": init_diag}]
    print(
        f"=== Start {args.save_name} (mode={args.mode}, geom={args.geometry}, P={args.num_points}, "
        f"contrast={bool(args.use_spatial_contrast)}, ckpt={bool(args.use_checkpoint)}, steps={args.steps}) ==="
    )
    for task, ev in init_eval.items():
        print(f"  [Init FP32] {task:8s}: Val Acc={ev['acc']:.2f}%, Val CE={ev['ce']:.4f}")

    step_logs = []
    eval_history = []
    best_mean_acc = -1.0
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()

    for step in range(1, args.steps + 1):
        hlof.train()
        wrapper.eval()
        use_bf16 = step > 20
        t_step0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        step_ces = {}
        step_infos = {}

        for t_idx, task in enumerate(active_tasks):
            imgs, labels = next(iters[task])
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            h_b4 = wrapper.extract_b4(imgs, use_bf16=use_bf16)
            dW1, dW2, info = hlof.forward_task_deltas(t_idx)
            feats = wrapper.forward_from_b5(h_b4, dW1, dW2, use_bf16=use_bf16)
            logits = heads[task](feats)
            loss_ce = F.cross_entropy(logits.float(), labels)
            assert torch.isfinite(loss_ce), f"Non-finite CE on {task} at step {step}"
            (loss_ce / num_tasks).backward()
            step_ces[task] = float(loss_ce.item())
            step_infos[task] = info

        main_gnorm = grad_norm_of(non_ctrl_params)
        ctrl_gnorms = {
            task: float(hlof.task_v[t_idx].grad.detach().norm().item())
            for t_idx, task in enumerate(active_tasks)
        }
        for name, p in hlof.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} at step {step}"

        torch.nn.utils.clip_grad_norm_(non_ctrl_params, 1.0)
        torch.nn.utils.clip_grad_norm_(ctrl_params, 1.0)
        opt.step()
        sched.step()
        hlof.clamp_bounded_params()
        step_ms = (time.perf_counter() - t_step0) * 1000.0

        if step == 20 or step % args.log_every == 0 or step == args.steps:
            ce_str = " ".join(f"{t}:{step_ces[t]:.3f}" for t in active_tasks)
            z_str = " ".join(f"{t}:{float(step_infos[t]['z_radius'].item()):.2f}" for t in active_tasks)
            h_str = " ".join(f"{t}:{float(step_infos[t]['h_norm'].item()):.2f}" for t in active_tasks)
            i0 = step_infos[active_tasks[0]]
            rec = {
                "step": step,
                "use_bf16": use_bf16,
                "step_ms": step_ms,
                "ce": step_ces,
                "main_grad_norm": main_gnorm,
                "ctrl_grad_norms": ctrl_gnorms,
                "rho_mean": float(i0["rho_mean"].item()),
                "nat_scale": float(i0["nat_scale"].item()),
                "rel_scale": float(i0["rel_scale"].item()),
                "z_radius": {t: float(step_infos[t]["z_radius"].item()) for t in active_tasks},
                "h_norm": {t: float(step_infos[t]["h_norm"].item()) for t in active_tasks},
                "alpha_sum": {t: float(step_infos[t]["alpha_sum"].item()) for t in active_tasks},
                "eta": {t: [round(float(x), 5) for x in step_infos[t]["eta_layer"].tolist()] for t in active_tasks},
            }
            step_logs.append(rec)
            print(
                f"step {step:4d}/{args.steps} [{'BF16' if use_bf16 else 'FP32'}] {step_ms:.0f}ms | "
                f"CE {ce_str} | gn={main_gnorm:.3f} | z_r {z_str} | rho={rec['rho_mean']:.2f} | |h| {h_str}"
            )

        if step % args.diag_every == 0 or step == args.steps:
            hlof.eval()
            diag_tasks = {}
            with torch.no_grad():
                for t_idx, task in enumerate(active_tasks):
                    diag_tasks[task] = hlof.collect_field_diagnostics(t_idx)
            diag_history.append({"step": step, "tasks": diag_tasks})
            d0 = diag_tasks[active_tasks[0]]
            print(
                f"  >> [DIAG step {step:4d}] {active_tasks[0]} cov={d0['cov_union_pts']}, alphas={d0['alphas']}, "
                f"c_rms={d0['c_rms_pts']}, step_cos={d0['dh_step_cos']}, nat_R={d0['msg_ratios'][-1]['nat_frac_R']}"
            )

        if step % args.eval_every == 0 or step == args.steps:
            hlof.eval()
            ev_map = {}
            with torch.no_grad():
                for t_idx, task in enumerate(active_tasks):
                    dW1, dW2, _ = hlof.forward_task_deltas(t_idx, apply_perturb=False)
                    ev_map[task] = evaluate_task(
                        wrapper, heads[task], datasets_dict[task].test_loader, device, dW1, dW2, use_bf16=False
                    )
            mean_acc = sum(ev_map[t]["acc"] for t in active_tasks) / num_tasks
            eval_history.append({"step": step, "mean_acc": mean_acc, "tasks": ev_map})
            ev_str = " ".join(f"{t}:{ev_map[t]['acc']:.2f}%({ev_map[t]['ce']:.3f})" for t in active_tasks)
            print(f"  >> [EVAL FP32 step {step:4d}] mean={mean_acc:.2f}% | {ev_str}")
            if mean_acc > best_mean_acc:
                best_mean_acc = mean_acc
                torch.save(
                    {
                        "args": vars(args),
                        "step": step,
                        "best_mean_acc": best_mean_acc,
                        "hlof_state": hlof.state_dict(),
                        "eval": ev_map,
                    },
                    f"checkpoints/{args.save_name}_best.pt",
                )

    elapsed = time.time() - t_start
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    final_eval = eval_history[-1]["tasks"]

    torch.save(
        {
            "args": vars(args),
            "step": args.steps,
            "hlof_state": hlof.state_dict(),
            "final_fp32_eval": final_eval,
        },
        f"checkpoints/{args.save_name}_final.pt",
    )

    summary = {
        "args": vars(args),
        "elapsed_sec": elapsed,
        "peak_vram_gb": peak_vram_gb,
        "init_eval": init_eval,
        "best_mean_acc": best_mean_acc,
        "final_fp32_eval": final_eval,
        "eval_history": eval_history,
        "step_logs": step_logs,
        "diag_history": diag_history,
    }
    with open(f"results/{args.save_name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fp32_str = " ".join(f"{t}:{final_eval[t]['acc']:.2f}%" for t in active_tasks)
    print(f"=== Finished {args.save_name} in {elapsed:.1f}s (peak VRAM {peak_vram_gb:.2f} GB) ===")
    print(f"  Final FP32 Eval: {fp32_str}")


if __name__ == "__main__":
    main()
