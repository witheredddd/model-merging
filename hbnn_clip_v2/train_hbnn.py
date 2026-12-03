import argparse
import json
import os
import time
from typing import Dict, List
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, load_clip_and_heads, load_4task_datasets, evaluate_task
from hypernet import HBNNHyperNetwork
from vit_wrapper import FrozenCLIPViTWithDelta


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def compute_param_grad_norm(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float((p.grad.detach().float() ** 2).sum().item())
    return sq ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single_dtd", "joint4"], required=True)
    parser.add_argument("--geometry", choices=["hyperbolic", "euclidean"], default="hyperbolic")
    parser.add_argument("--lambda_share", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--lr_enc", type=float, default=3e-4)
    parser.add_argument("--lr_bfc", type=float, default=3e-4)
    parser.add_argument("--lr_ctrl", type=float, default=1e-3)
    parser.add_argument("--carrier_hidden", type=int, default=256)
    parser.add_argument("--num_states", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probe_steps", type=int, default=None)
    parser.add_argument("--save_name", type=str, required=True)
    args = parser.parse_args()

    if args.steps is None:
        args.steps = 1000 if args.mode == "single_dtd" else 2000

    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    enc, heads = load_clip_and_heads(device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=args.batch_size, num_workers=4)

    active_tasks = ["DTD"] if args.mode == "single_dtd" else TASKS_4
    num_tasks = len(active_tasks)

    hyper = HBNNHyperNetwork(
        enc.model.visual,
        num_tasks=num_tasks,
        num_states=args.num_states,
        ctrl_dim=16,
        bfc_hidden_dim=128,
        carrier_hidden_dim=args.carrier_hidden,
        geometry=args.geometry,
        c=1.0,
        r_max=6.0,
        wu_g_max=2.0,
        wu_init_g=1.0,
        wout_g_max=2.0,
        wout_init_g=0.03,
        init_ctrl_std=0.03,
    ).to(device)

    param_groups = hyper.optimizer_param_groups(
        lr_enc=args.lr_enc, lr_bfc=args.lr_bfc, lr_ctrl=args.lr_ctrl, wd_enc=1e-2
    )
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    ctrl_params = list(hyper.controls.parameters())
    ctrl_ids = {id(p) for p in ctrl_params}
    non_ctrl_params = [p for p in hyper.parameters() if id(p) not in ctrl_ids]

    iters = {t: infinite_loader(datasets_dict[t].train_loader) for t in active_tasks}

    # Initial eval before training
    init_eval = {}
    hyper.eval()
    with torch.no_grad():
        for t_idx, task in enumerate(active_tasks):
            dW1, dW2, _ = hyper.forward_task_deltas(t_idx)
            init_eval[task] = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, dW1, dW2, use_bf16=True)
    print(f"=== Start {args.save_name} ({args.mode}, {args.geometry}, lambda={args.lambda_share}, steps={args.steps}) ===")
    for task, ev in init_eval.items():
        print(f"  [Init] {task:8s}: Val Acc={ev['acc']:.2f}%, Val CE={ev['ce']:.4f}")

    logs = []
    eval_history = []
    total_clips = 0
    best_mean_acc = -1.0
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()

    total_steps = args.probe_steps if args.probe_steps is not None else args.steps
    for step in range(1, total_steps + 1):
        hyper.train()
        wrapper.eval()
        # First 20 steps in pure FP32 to verify numerical stability, then BF16 ViT + FP32 hypernet
        use_bf16 = step > 20

        # Warmup schedule for R_share: 0-10% zero, 10-20% linear ramp, 20-100% full
        frac = step / float(args.steps)
        if args.mode == "single_dtd" or args.lambda_share <= 0.0:
            lambda_curr = 0.0
        elif frac <= 0.10:
            lambda_curr = 0.0
        elif frac <= 0.20:
            lambda_curr = args.lambda_share * ((frac - 0.10) / 0.10)
        else:
            lambda_curr = args.lambda_share

        opt.zero_grad(set_to_none=True)
        step_ces = {}
        step_infos = {}

        for t_idx, task in enumerate(active_tasks):
            imgs, labels = next(iters[task])
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            # Fresh differentiable graph per task
            dW1, dW2, info = hyper.forward_task_deltas(t_idx)
            feats = wrapper(imgs, dW1, dW2, use_bf16=use_bf16)
            logits = heads[task](feats)
            loss_ce = F.cross_entropy(logits.float(), labels)
            assert torch.isfinite(loss_ce), f"Non-finite CE on {task} at step {step}"
            (loss_ce / num_tasks).backward()
            step_ces[task] = float(loss_ce.item())
            step_infos[task] = info

        # Monitor CE grad norms before adding share_loss
        ce_grad_bfc = compute_param_grad_norm(hyper.capability_net.parameters())
        ctrl_grad_norms = {
            task: float(hyper.controls[t_idx].grad.detach().norm().item())
            for t_idx, task in enumerate(active_tasks)
        }

        share_val = 0.0
        share_grad_bfc = 0.0
        a_mat = None
        if lambda_curr > 0.0:
            r_share, a_mat = hyper.shared_regularizer()
            share_val = float(r_share.item())
            if step % args.log_every == 0 or step == args.steps:
                s_grads = torch.autograd.grad(
                    lambda_curr * r_share, list(hyper.capability_net.parameters()), retain_graph=True
                )
                share_grad_bfc = float(sum((g.detach().float() ** 2).sum().item() for g in s_grads) ** 0.5)
            (lambda_curr * r_share).backward()

        # Finite check on all hypernet grads
        for name, p in hyper.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} at step {step}"

        torch.nn.utils.clip_grad_norm_(non_ctrl_params, 1.0)
        torch.nn.utils.clip_grad_norm_(ctrl_params, 1.0)
        opt.step()
        sched.step()
        clips = hyper.project_controls()
        total_clips += clips

        if step == 20 or step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                radii_summary = {}
                eta_summary = {}
                for task in active_tasks:
                    inf = step_infos[task]
                    radii_summary[task] = {
                        "r_ctrl_mean": float(inf["r_ctrl"].mean().item()),
                        "r_ctrl_max": float(inf["r_ctrl"].max().item()),
                        "r_bfc1_mean": float(inf["r_bfc1"].mean().item()),
                        "r_bfc1_max": float(inf["r_bfc1"].max().item()),
                        "r_bfc2_mean": float(inf["r_bfc2"].mean().item()),
                        "r_bfc2_max": float(inf["r_bfc2"].max().item()),
                    }
                    eta_summary[task] = [round(float(x), 5) for x in inf["eta_layer"].tolist()]
                rec = {
                    "step": step,
                    "use_bf16": use_bf16,
                    "lambda_curr": lambda_curr,
                    "ce": step_ces,
                    "r_share": share_val,
                    "ce_grad_bfc": ce_grad_bfc,
                    "share_grad_bfc": share_grad_bfc,
                    "ctrl_grad_norms": ctrl_grad_norms,
                    "radii": radii_summary,
                    "eta": eta_summary,
                    "clips_step": clips,
                    "clips_total": total_clips,
                }
                logs.append(rec)
                ce_str = " ".join(f"{t}:{step_ces[t]:.3f}" for t in active_tasks)
                r_str = " ".join(
                    f"{t}:({radii_summary[t]['r_ctrl_mean']:.2f}/{radii_summary[t]['r_bfc2_mean']:.2f})"
                    for t in active_tasks
                )
                wout_g_mean = float(hyper.W_out.g.detach().clamp(1e-4, hyper.W_out.g_max).mean().item())
                print(
                    f"step {step:4d}/{args.steps} [{'BF16' if use_bf16 else 'FP32'}] | CE {ce_str} | "
                    f"R_sh={share_val:.2f} (lam={lambda_curr:.4f}, gSh/gCE={share_grad_bfc/max(ce_grad_bfc,1e-8):.2f}) | "
                    f"r(ctrl/bfc2) {r_str} | wg={wout_g_mean:.4f} | clips={total_clips}"
                )

        if step % args.eval_every == 0 or step == args.steps:
            hyper.eval()
            ev_map = {}
            with torch.no_grad():
                for t_idx, task in enumerate(active_tasks):
                    dW1, dW2, _ = hyper.forward_task_deltas(t_idx)
                    ev_map[task] = evaluate_task(
                        wrapper, heads[task], datasets_dict[task].test_loader, device, dW1, dW2, use_bf16=True
                    )
            mean_acc = sum(ev_map[t]["acc"] for t in active_tasks) / num_tasks
            eval_history.append({"step": step, "mean_acc": mean_acc, "tasks": ev_map})
            ev_str = " ".join(f"{t}:{ev_map[t]['acc']:.2f}%" for t in active_tasks)
            print(f"  >> [EVAL step {step:4d}] mean={mean_acc:.2f}% | {ev_str}")
            if mean_acc > best_mean_acc:
                best_mean_acc = mean_acc
                torch.save(
                    {
                        "args": vars(args),
                        "step": step,
                        "best_mean_acc": best_mean_acc,
                        "hyper_state": hyper.state_dict(),
                        "eval": ev_map,
                    },
                    f"checkpoints/{args.save_name}_best.pt",
                )

    # Final exact FP32 merged-weight evaluation (verifies zero BF16 artifact on final metric)
    hyper.eval()
    final_fp32_eval = {}
    final_eta = {}
    final_radii = {}
    with torch.no_grad():
        _, final_a_mat = hyper.shared_regularizer()
        for t_idx, task in enumerate(active_tasks):
            dW1, dW2, info = hyper.forward_task_deltas(t_idx)
            final_fp32_eval[task] = evaluate_task(
                wrapper, heads[task], datasets_dict[task].test_loader, device, dW1, dW2, use_bf16=False
            )
            final_eta[task] = info["eta_layer"].tolist()
            final_radii[task] = {
                "r_ctrl": info["r_ctrl"].tolist(),
                "r_bfc1_mean": float(info["r_bfc1"].mean().item()),
                "r_bfc1_max": float(info["r_bfc1"].max().item()),
                "r_bfc2_mean": float(info["r_bfc2"].mean().item()),
                "r_bfc2_max": float(info["r_bfc2"].max().item()),
            }

    elapsed = time.time() - t_start
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    torch.save(
        {
            "args": vars(args),
            "step": args.steps,
            "hyper_state": hyper.state_dict(),
            "final_fp32_eval": final_fp32_eval,
            "final_a_mat": final_a_mat.cpu(),
        },
        f"checkpoints/{args.save_name}_final.pt",
    )

    out_summary = {
        "args": vars(args),
        "elapsed_sec": elapsed,
        "peak_vram_gb": peak_vram_gb,
        "total_clips": total_clips,
        "init_eval": init_eval,
        "best_mean_acc": best_mean_acc,
        "final_fp32_eval": final_fp32_eval,
        "final_eta": final_eta,
        "final_radii": final_radii,
        "final_a_mat": final_a_mat.cpu().tolist(),
        "eval_history": eval_history,
        "logs": logs,
    }
    with open(f"results/{args.save_name}.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)

    fp32_str = " ".join(f"{t}:{final_fp32_eval[t]['acc']:.2f}%" for t in active_tasks)
    print(f"=== Finished {args.save_name} in {elapsed:.1f}s (peak VRAM {peak_vram_gb:.2f} GB) ===")
    print(f"  Final FP32 Eval: {fp32_str}")


if __name__ == "__main__":
    main()
