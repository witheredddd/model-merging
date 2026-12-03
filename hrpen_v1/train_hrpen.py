import argparse
import json
import os
import time
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, load_clip_and_heads, load_4task_datasets, evaluate_task
from hrpen_net import HRPENNetwork
from lorentz_ops import lorentz_dist_sq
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


def anchor_drift(p0_init: torch.Tensor, p0_cur: torch.Tensor, geometry: str) -> float:
    with torch.no_grad():
        if geometry == "lorentz":
            d2 = lorentz_dist_sq(p0_init, p0_cur)
            return float(torch.sqrt(d2.clamp_min(0.0)).mean().item())
        return float(torch.linalg.norm(p0_cur - p0_init, dim=-1).mean().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single_dtd", "joint4"], required=True)
    parser.add_argument("--geometry", choices=["lorentz", "euclidean"], default="lorentz")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--snap_every", type=int, default=250)
    parser.add_argument("--lr_main", type=float, default=3e-4)
    parser.add_argument("--lr_cond", type=float, default=2e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--init_scale_s", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_name", type=str, required=True)
    args = parser.parse_args()

    if args.steps is None:
        args.steps = 1000 if args.mode == "single_dtd" else 1500
    if args.eval_every is None:
        args.eval_every = 200 if args.mode == "single_dtd" else 500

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

    active_tasks = ["DTD"] if args.mode == "single_dtd" else TASKS_4
    num_tasks = len(active_tasks)

    hrpen = HRPENNetwork(
        enc.model.visual,
        num_tasks=num_tasks,
        geometry=args.geometry,
        init_scale_s=args.init_scale_s,
    ).to(device)

    param_groups = hrpen.optimizer_param_groups(lr_main=args.lr_main, lr_cond=args.lr_cond, wd=args.wd)
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    cond_params = list(hrpen.task_conds.parameters())
    cond_ids = {id(p) for p in cond_params}
    non_cond_params = [p for p in hrpen.parameters() if id(p) not in cond_ids]

    iters = {t: infinite_loader(datasets_dict[t].train_loader) for t in active_tasks}

    # Step 0 initial anchors, FP32 evaluation & initial evolution diagnostics
    hrpen.eval()
    with torch.no_grad():
        _, pR0_init, pW0_init = hrpen.encode_initial_state()
        pR0_init = pR0_init.clone()
        pW0_init = pW0_init.clone()

        init_eval = {}
        init_diag = {}
        init_snaps = {"pR0": pR0_init.half().cpu(), "pW0": pW0_init.half().cpu(), "tasks": {}}
        for t_idx, task in enumerate(active_tasks):
            dW1, dW2, _ = hrpen.forward_task_deltas(t_idx)
            init_eval[task] = evaluate_task(
                wrapper, heads[task], datasets_dict[task].test_loader, device, dW1, dW2, use_bf16=False
            )
            d_obj = hrpen.collect_evolution_diagnostics(t_idx, include_snapshot=True)
            init_snaps["tasks"][task] = d_obj.pop("snapshot")
            init_diag[task] = d_obj

    snapshots = {0: init_snaps}
    diag_history = [{"step": 0, "pR0_drift": 0.0, "pW0_drift": 0.0, "tasks": init_diag}]

    print(f"=== Start {args.save_name} ({args.mode}, {args.geometry}, steps={args.steps}, scale_s={args.init_scale_s}) ===")
    for task, ev in init_eval.items():
        print(f"  [Init FP32] {task:8s}: Val Acc={ev['acc']:.2f}%, Val CE={ev['ce']:.4f}")

    step_logs = []
    eval_history = []
    best_mean_acc = -1.0
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()

    for step in range(1, args.steps + 1):
        hrpen.train()
        wrapper.eval()
        use_bf16 = step > 20
        t_step0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        step_ces = {}
        step_infos = {}

        for t_idx, task in enumerate(active_tasks):
            imgs, labels = next(iters[task])
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            dW1, dW2, info = hrpen.forward_task_deltas(t_idx)
            feats = wrapper(imgs, dW1, dW2, use_bf16=use_bf16)
            logits = heads[task](feats)
            loss_ce = F.cross_entropy(logits.float(), labels)
            assert torch.isfinite(loss_ce), f"Non-finite CE on {task} at step {step}"
            (loss_ce / num_tasks).backward()
            step_ces[task] = float(loss_ce.item())
            step_infos[task] = info

        main_gnorm = grad_norm_of(non_cond_params)
        cond_gnorms = {
            task: float(hrpen.task_conds[t_idx].grad.detach().norm().item())
            for t_idx, task in enumerate(active_tasks)
        }
        for name, p in hrpen.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} at step {step}"

        torch.nn.utils.clip_grad_norm_(non_cond_params, 1.0)
        torch.nn.utils.clip_grad_norm_(cond_params, 1.0)
        opt.step()
        sched.step()
        hrpen.clamp_bounded_params()
        step_ms = (time.perf_counter() - t_step0) * 1000.0

        if step == 20 or step % args.log_every == 0 or step == args.steps:
            ce_str = " ".join(f"{t}:{step_ces[t]:.3f}" for t in active_tasks)
            r_str = " ".join(
                f"{t}:({step_infos[t]['rS_R'].mean():.2f}/{step_infos[t]['rS_W'].mean():.2f})"
                for t in active_tasks
            )
            tau_d = [round(float(x), 3) for x in step_infos[active_tasks[0]]["tau_d"].tolist()]
            tau_B = [round(float(x), 3) for x in step_infos[active_tasks[0]]["tau_B"].tolist()]
            rec = {
                "step": step,
                "use_bf16": use_bf16,
                "step_ms": step_ms,
                "ce": step_ces,
                "main_grad_norm": main_gnorm,
                "cond_grad_norms": cond_gnorms,
                "tau_d": tau_d,
                "tau_B": tau_B,
                "eta": {t: [round(float(x), 5) for x in step_infos[t]["eta_layer"].tolist()] for t in active_tasks},
                "radii": {
                    t: {
                        "r0_R": float(step_infos[t]["r0_R"].mean().item()),
                        "r0_W": float(step_infos[t]["r0_W"].mean().item()),
                        "rS_R": float(step_infos[t]["rS_R"].mean().item()),
                        "rS_W": float(step_infos[t]["rS_W"].mean().item()),
                        "disp_R": float(step_infos[t]["delta_R_norm"].mean().item()),
                        "disp_W": float(step_infos[t]["delta_W_norm"].mean().item()),
                    }
                    for t in active_tasks
                },
            }
            step_logs.append(rec)
            print(
                f"step {step:4d}/{args.steps} [{'BF16' if use_bf16 else 'FP32'}] {step_ms:.0f}ms | "
                f"CE {ce_str} | gn={main_gnorm:.3f} | rS(R/W) {r_str} | tau_d={tau_d} tau_B={tau_B}"
            )

        if step % args.snap_every == 0 or step == args.steps:
            hrpen.eval()
            with torch.no_grad():
                _, pR0_cur, pW0_cur = hrpen.encode_initial_state()
                drift_R = anchor_drift(pR0_init, pR0_cur, args.geometry)
                drift_W = anchor_drift(pW0_init, pW0_cur, args.geometry)
                snap_tasks = {}
                diag_tasks = {}
                for t_idx, task in enumerate(active_tasks):
                    d_obj = hrpen.collect_evolution_diagnostics(t_idx, include_snapshot=True)
                    snap_tasks[task] = d_obj.pop("snapshot")
                    diag_tasks[task] = d_obj
                snapshots[step] = {"pR0": pR0_cur.half().cpu(), "pW0": pW0_cur.half().cpu(), "tasks": snap_tasks}
                diag_history.append({"step": step, "pR0_drift": drift_R, "pW0_drift": drift_W, "tasks": diag_tasks})
                d0 = diag_tasks[active_tasks[0]]
                print(
                    f"  >> [DIAG step {step:4d}] P0_drift(R/W)=({drift_R:.3f}/{drift_W:.3f}) | "
                    f"{active_tasks[0]} D_P_R={[round(x,3) for x in d0['D_P_R']]}, "
                    f"D_K_R={[round(x,3) for x in d0['D_K_R']]}, "
                    f"PR_R={[round(x['mean'],1) for x in d0['PR_R']]}"
                )

        if step % args.eval_every == 0 or step == args.steps:
            hrpen.eval()
            ev_map = {}
            with torch.no_grad():
                for t_idx, task in enumerate(active_tasks):
                    dW1, dW2, _ = hrpen.forward_task_deltas(t_idx)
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
                        "hrpen_state": hrpen.state_dict(),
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
            "hrpen_state": hrpen.state_dict(),
            "final_fp32_eval": final_eval,
        },
        f"checkpoints/{args.save_name}_final.pt",
    )
    torch.save(snapshots, f"checkpoints/{args.save_name}_snapshots.pt")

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
