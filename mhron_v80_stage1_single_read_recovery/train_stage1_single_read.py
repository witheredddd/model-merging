"""Train the Stage I single-Read JumpReLU Transcoder on three environment types."""
import argparse
from collections import Counter
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from stage1_single_read import FORMAT, SingleReadTranscoder, execute_canonical
from stage1_single_read_support import (
    DEFAULT_BLOCKS, TASKS_3, FrozenCLIPMLPWrapper, disable_tf32, load_clip_and_heads,
    build_or_load_probe_b4_v71, build_dev_fp32_cache,
    compute_target_diff_fp32, eval_clip_from_dev_cache, forward_to_block_ln2_fp32,
    load_phase0_experts, sha256_file,
)


class TaskImageQueue:
    """Shuffle training images within each domain using image IDs and domain only."""

    def __init__(self, probe, seed):
        ids = probe["train_rec"]
        self.images = [ids[probe["dom"][ids] == task] for task in range(len(TASKS_3))]
        if any(len(rows) == 0 for rows in self.images):
            raise ValueError("train_rec needs at least one image per task")
        self.pending = [[] for _ in self.images]
        self.generator = torch.Generator().manual_seed(seed)

    def pop(self, task):
        if not self.pending[task]:
            images = self.images[task]
            self.pending[task] = images[torch.randperm(len(images), generator=self.generator)].tolist()
        return self.pending[task].pop()


class ContextPlan:
    """Allocate total image quota 1/2 own, 1/4 base, 1/4 other."""

    def __init__(self, target, task_count, batch, seed):
        if batch < 4 or batch % 4 or task_count < 2:
            raise ValueError("Batch must be a positive multiple of 4 and need at least two tasks")
        self.target = target
        self.other = [i for i in range(task_count) if i != target]
        self.quarter = batch // 4
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []
        self.visits = Counter()

    def next(self):
        plan = [("own@own", self.target, self.target, self.quarter * 2),
                ("own@base", self.target, None, self.quarter)]
        chosen = Counter()
        for _ in range(self.quarter):
            if not self.pending:
                self.pending = [self.other[i] for i in torch.randperm(len(self.other), generator=self.generator).tolist()]
            chosen[self.pending.pop()] += 1
        plan += [("other@other", t, t, n) for t, n in chosen.items()]
        for name, task, _, count in plan:
            self.visits[name] += count
            if name == "other@other":
                self.visits[f"other@other:{task}"] += count
        return plan


class FrozenTaskDelta:
    def __init__(self, wrapper, probe, experts, task, layer, device):
        self.wrapper = wrapper
        self.probe = probe
        self.experts = experts
        self.task = task
        self.layer = layer
        self.device = device

    @torch.no_grad()
    def evaluate(self, image_ids, upstream):
        hidden = self.probe["hb4"][:, image_ids].to(self.device)
        h = forward_to_block_ln2_fp32(self.wrapper, hidden, self.experts, upstream, self.layer)
        y = compute_target_diff_fp32(self.wrapper, h, self.experts, self.task, self.layer)
        return h, y

    def train_batch(self, sampler, plan):
        parts = []
        for _, task, upstream, count in plan.next():
            ids = torch.tensor([sampler.pop(task) for _ in range(count)], dtype=torch.long)
            parts.append(self.evaluate(ids, upstream))
        return tuple(torch.cat(tensors) for tensors in zip(*parts))

    def audit_batches(self, split, image_task, upstream, limit):
        all_ids = self.probe[split]
        ids = all_ids[self.probe["dom"][all_ids] == image_task][:limit]
        if not len(ids):
            raise RuntimeError(f"Missing audit data for task {image_task} on {split}")
        for chunk in ids.split(16):
            yield self.evaluate(chunk, upstream)


@torch.no_grad()
def initialize(model, data, probe, batch, seed):
    sampler = TaskImageQueue(probe, seed + 100)
    plan = ContextPlan(data.task, len(TASKS_3), batch, seed + 101)
    inputs, targets = [], []
    for _ in range(8):
        h, y = data.train_batch(sampler, plan)
        inputs.append(model.to_canonical_q(h).flatten(0, 1))
        targets.append(y.flatten(0, 1))
    q, y = torch.cat(inputs), torch.cat(targets)
    target_mean = y.mean(dim=0)
    center = y - target_mean
    target_rms = center.square().mean().sqrt()
    model.initialize_scale_and_bias_(q.square().mean().sqrt(), target_rms, target_mean)
    tau = model.log_tau.exp()
    active_goal = .015
    rank = math.ceil((1 - active_goal) * len(q))
    q98, scales = [], []
    for read in model.read.split(256):
        raw = F.linear(q, read)
        q98.append(raw.kthvalue(rank, dim=0).values)
        scales.append(raw.std(dim=0, unbiased=False))
    model.read_bias.copy_(tau - torch.cat(q98))
    median_scale = torch.cat(scales).median()
    model.eval()
    w = model.normalized_write()
    sq_target = y.square().sum().clamp_min(1e-12)
    sq_center = center.square().sum()
    bias_only_fvu = float(sq_center / sq_target)

    def measure():
        squared_increment = torch.zeros_like(sq_target)
        squared_error = torch.zeros_like(sq_target)
        count = torch.zeros_like(sq_target)
        for q_part, expected in zip(q.split(512), center.split(512)):
            a, gate = model.activate(model.preactivate(q_part))
            increment = a @ w
            squared_increment += increment.square().sum()
            squared_error += (increment - expected).square().sum()
            count += gate.sum()
        return float(squared_error / sq_target), float(count / len(q)), float(
            (squared_increment / sq_center.clamp_min(1e-12)).sqrt())

    fvu, mean_l0, scale = measure()
    multiplier = 1.
    for _ in range(12):
        if scale <= .25 and fvu <= max(1., 1.01 * bias_only_fvu):
            break
        # Rescale around the gate, so the calibrated triggering sets are preserved.
        model.read.mul_(.5)
        model.read_bias.copy_(tau + .5 * (model.read_bias - tau))
        multiplier *= .5
        fvu, mean_l0, scale = measure()
    else:
        raise RuntimeError("Could not calibrate the initial reconstruction amplitude")
    model.bandwidth = float((2 * median_scale * multiplier).clamp(.05, .2))
    return {"train_images": 8 * batch, "mean_delta_norm": float(target_mean.norm()),
            "delta_centered_rms": float(target_rms), "target_activity_fraction": active_goal,
            "calibration_activity_fraction": mean_l0 / model.width, "calibration_mean_l0": mean_l0,
            "calibration_fvu": fvu, "bias_only_fvu": bias_only_fvu, "increment_vs_centered_rms": scale,
            "read_rescale": multiplier, "preactivation_std_median": float(median_scale * multiplier),
            "ste_bandwidth": model.bandwidth}


def dead_read_loss(pre, tau, dormant):
    """Give silent Reads a gradient while holding their learned thresholds fixed."""
    peak = pre.flatten(0, -2).amax(dim=0)
    gap = (tau.detach() - peak).relu()
    return (gap * dormant).sum() / dormant.sum().clamp_min(1)


@torch.no_grad()
def audit(model, data, image_task, upstream, limit, *, importance=False):
    dev = data.device
    counts = torch.zeros(model.width, device=dev, dtype=torch.float64)
    energy_by_row = torch.zeros_like(counts)
    max_image = torch.zeros_like(counts)
    gain_by_row = torch.zeros_like(counts)
    sq_error = torch.zeros((), device=dev, dtype=torch.float64)
    target_energy = torch.zeros_like(sq_error)
    tokens = 0
    images = 0
    exported = model.export_canonical_theta()
    w = exported[:, model.d_model + 2:]
    max_error = 0.
    act_match = True
    for h, y in data.audit_batches("val_b_fp", image_task, upstream, limit):
        pred, activation, gate = model(h, return_details=True)
        err = y - pred
        sq_error += err.square().sum(dtype=torch.float64)
        target_energy += y.square().sum(dtype=torch.float64)
        counts += gate.sum((0, 1))
        n, length = gate.shape[:2]
        tokens += n * length
        images += n
        check, checked_act = execute_canonical(model.to_canonical_q(h), exported, model.c_bias)
        max_error = max(max_error, float((check-pred).abs().max()))
        act_match &= bool(torch.equal(activation > 0, checked_act > 0))
        if importance:
            e = activation.square() * w.square().sum(-1)
            ablation_gain = e + 2 * activation * (err @ w.T)
            gain_by_row += ablation_gain.sum((0, 1), dtype=torch.float64)
            energy_by_row += e.sum((0, 1), dtype=torch.float64)
            image_energy = y.square().sum((1, 2)).clamp_min(1e-12)
            max_image = torch.maximum(max_image, (ablation_gain.sum(1)/image_energy[:, None]).max(0).values)
    energy = float(target_energy.clamp_min(1e-12))
    rate = (counts/tokens).float().cpu()
    stats = {"images": images, "tokens": tokens, "fvu": float(sq_error)/energy,
             "mean_sq_target": energy/tokens,
             "mean_sq_error": float(sq_error)/tokens, "mean_l0": float(counts.sum())/tokens,
             "dead_fraction": float((rate == 0).float().mean()), "canonical_max_abs_error": max_error,
             "canonical_gate_match": act_match}
    exported_stats = {"act_rate_val_b_own": rate}
    if importance:
        exported_stats.update(I_global_val_b_own=(gain_by_row/energy).clamp_min(0).float().cpu(),
                              I_max_img_val_b_own=max_image.float().cpu(),
                              primitive_response_energy_val_b_own=(energy_by_row/energy).float().cpu())
    return stats, exported_stats


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS_3, default="Cars")
    p.add_argument("--block", type=int, choices=range(5, 13), default=10)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lambda_sp", type=float, default=5e-6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Short wiring check, never grants M1 acceptance")
    p.add_argument("--probe_cache", default="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    args = p.parse_args()
    steps = min(args.steps, 20) if args.smoke else args.steps
    if args.width < 1 or steps < 2 or args.batch < 4 or args.batch % 4 or args.lambda_sp < 0:
        p.error("Use positive width, at least 2 steps, a batch divisible by 4, and nonnegative sparsity weight")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"stage1_primitives_{args.task}_B{args.block}.pt"
    report_path = out / f"stage1_{args.task}_B{args.block}_report.json"
    if ckpt.exists() or report_path.exists():
        p.error("Choose an output directory without an existing checkpoint or report for this task and block")
    disable_tf32()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.monotonic()
    print(f"START {FORMAT} {args.task} B{args.block}, K={args.width}, steps={steps}", flush=True)
    enc, heads = load_clip_and_heads(TASKS_3, device=dev)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(dev).eval().requires_grad_(False)
    for head in heads.values():
        head.eval().requires_grad_(False)
    experts = load_phase0_experts(device=dev)
    probe = build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, dev, cache_path=args.probe_cache)
    layer, task = args.block - 5, TASKS_3.index(args.task)
    block = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]]
    model = SingleReadTranscoder(args.width, block.ln_2.weight.float(), block.ln_2.bias.float())
    data = FrozenTaskDelta(wrapper, probe, experts, task, layer, dev)
    initial = initialize(model, data, probe, args.batch, args.seed)
    print("INITIAL", json.dumps(initial), flush=True)
    sampler = TaskImageQueue(probe, args.seed)
    plan = ContextPlan(task, len(TASKS_3), args.batch, args.seed + 1)
    optimizer = torch.optim.AdamW([
        {"params": [model.read, model.c_bias], "lr": 4e-4},
        {"params": [model.read_bias], "lr": 1e-3},
        {"params": [model.write], "lr": 1.5e-3},
        {"params": [model.log_tau], "lr": 1e-2},
    ], weight_decay=0.)
    warmup = math.ceil(.2 * steps)
    rate_warmup = min(100, warmup)
    base_rates = [group["lr"] for group in optimizer.param_groups]
    inactivity = 100
    recovery_weight = .01
    last_active = torch.zeros(args.width, dtype=torch.long, device=dev)
    ever_active = torch.zeros_like(last_active, dtype=torch.bool)
    recovered = torch.zeros_like(ever_active)
    history = []
    window = torch.zeros(3, device=dev)
    samples = 0
    model.train()
    for step in range(1, steps+1):
        h, target = data.train_batch(sampler, plan)
        optimizer.zero_grad(set_to_none=True)
        ramp = min(1., step / rate_warmup)
        for group, lr in zip(optimizer.param_groups, base_rates):
            group["lr"] = lr * ramp
        pred, _, gate, pre = model(h, return_preactivation=True)
        with torch.no_grad():
            fires = gate.bool().flatten(0, 1).any(0)
            dormant_before = step - last_active >= inactivity
            recovered |= fires & dormant_before
            last_active.masked_fill_(fires, step)
            ever_active |= fires
            dormant = step - last_active >= inactivity
        rec = (pred-target).square().sum()/(target.square().sum() + 1e-12)
        l0 = gate.sum(-1).mean()
        weight = args.lambda_sp * min(1., (step-1) / max(1, warmup-1))
        recovery = dead_read_loss(pre, model.log_tau.exp(), dormant)
        loss = rec + weight*l0 + recovery_weight*recovery
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        model.project_write_()
        window += torch.stack((rec.detach(), l0.detach(), recovery.detach()))
        samples += 1
        if step in (1, 10, 25, 50) or step % 100 == 0 or step == steps:
            fvu, count, recovery_mean = (window/samples).tolist()
            threshold = model.log_tau.detach().exp()
            row = {"step": step, "window_steps": samples, "train_fvu": fvu, "mean_l0": count, "lambda_sp": weight,
                   "threshold_median": float(threshold.median()),
                   "active_in_batch": int(fires.sum()), "ever_active": int(ever_active.sum()),
                   "inactive_100_steps": int(dormant.sum()), "recovered_since_start": int(recovered.sum()),
                   "mean_recovery_loss": recovery_mean,
                   "positive_ste_window_fraction": float(((pre.detach()>0) &
                                      ((pre.detach()-threshold).abs()<model.bandwidth/2)).float().mean())}
            history.append(row)
            print("TRAIN", json.dumps(row), flush=True)
            window.zero_()
            samples = 0

    model.eval().requires_grad_(False)
    max_imgs = 16 if args.smoke else None
    own, row_data = audit(model, data, task, task, max_imgs, importance=True)
    base, _ = audit(model, data, task, None, max_imgs)
    other = {name: audit(model, data, i, i, max_imgs)[0] for i,name in enumerate(TASKS_3) if i != task}
    weighted = [(own,.5),(base,.25)] + [(entry,.25/len(other)) for entry in other.values()]
    multi_fvu = sum(y["mean_sq_error"]*weight for y,weight in weighted)/sum(y["mean_sq_target"]*weight for y,weight in weighted)
    print("VAL", {"own_fvu":own["fvu"],"multi_fvu":multi_fvu,"mean_l0":own["mean_l0"]}, flush=True)
    dev_cache = build_dev_fp32_cache(wrapper, heads, enc.val_preprocess, experts, task, layer, dev, bs=24,
                                    max_imgs=64 if args.smoke else None)
    clip_eval = eval_clip_from_dev_cache(wrapper, heads, experts, dev_cache, model, dev, bs=24)
    clip_eval.pop("_logits_tc", None)
    passed = (not args.smoke and own["fvu"] <= .05 and abs(clip_eval["delta_pp"]) <= .3
              and own["canonical_max_abs_error"] < 1e-4 and own["canonical_gate_match"])
    theta = model.export_canonical_theta().cpu()
    raw_args = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    metadata = {"format": FORMAT, "canonical_layout": ["read","bias","threshold","write"],
                "canonical_dim": int(theta.shape[1]), "task": args.task, "block": f"B{args.block}",
                "k_final": args.width, "m1_gate_passed": bool(passed), "args": raw_args}
    tmp = ckpt.with_suffix(".pt.tmp")
    torch.save({**metadata, **row_data, "canonical_theta": theta, "c_bias": model.c_bias.cpu(),
                "ln2_w": model.ln2_w.cpu(), "ln2_b": model.ln2_b.cpu(),
                "state_dict": {k:v.cpu() for k,v in model.state_dict().items()},
                "primitive_id": torch.arange(args.width)}, tmp)
    os.replace(tmp, ckpt)
    counts = dict(plan.visits)
    assert [counts[name] for name in ("own@own","own@base","other@other")] == [
        steps*args.batch//2,steps*args.batch//4,steps*args.batch//4]
    report = {**metadata, "train_steps":steps,"sparsity_warmup_steps":warmup,"initialization":initial,
              "read_recovery":{"inactivity_steps": inactivity,"weight": recovery_weight,
                               "learning_rate_warmup_steps": rate_warmup},
              "training_visits":counts,"training_history":history,"val_b_own":own, "val_b_own_base":base,
              "val_b_other":other,"val_b_weighted_multicontext_fvu":multi_fvu,"real_clip_single_layer":clip_eval,
              "write_unit_norm_max_error":float((theta[:,model.d_model+2:].norm(dim=-1)-1).abs().max()),
              "elapsed_sec":time.monotonic()-started,"ckpt_sha256":sha256_file(str(ckpt))}
    save_json(report_path,report)
    print("DONE", json.dumps({"gate":passed,"val":own,"multi_fvu":multi_fvu, "clip":clip_eval["delta_pp"]}),flush=True)


if __name__ == "__main__":
    main()
