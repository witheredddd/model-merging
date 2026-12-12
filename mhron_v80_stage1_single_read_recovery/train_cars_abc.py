"""Cars B10 own-context Transcoder study. Run beside the recovery trainer."""
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from stage1_single_read_support import (
    TASKS_3, DEFAULT_BLOCKS, FrozenCLIPMLPWrapper, disable_tf32, load_clip_and_heads,
    build_or_load_probe_b4_v71, build_dev_fp32_cache, eval_clip_from_dev_cache,
    forward_to_block_ln2_fp32, load_phase0_experts, sha256_file,
)

ROOT = Path("stage1_lib/Cars_B10_abc")
DEVICE = "cuda"
TASK = TASKS_3.index("Cars")
LAYER = 5
STEPS = 6000
BATCH = 1576
FINAL_WEIGHT = 0.1


def execute_canonical(x, theta, out_bias):
    # Restore the training tensor layout before GEMM to avoid FP32 threshold flips.
    read, bias, tau, write = theta.split((768, 1, 1, 768), 1)
    pre = F.linear(x, read.contiguous(), bias.flatten().contiguous())
    act = pre * (pre > tau.flatten())
    return act @ write.contiguous() + out_bias, act


class Jump(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pre, tau):
        ctx.save_for_backward(pre, tau)
        return pre * (pre > tau)

    @staticmethod
    def backward(ctx, grad):
        pre, tau = ctx.saved_tensors
        # Box density with bandwidth 1.0, jump height tau.
        edge = grad * tau * ((pre - tau).abs() < 0.5)
        return grad * (pre > tau) + edge, -edge.sum(0)


class Transcoder(nn.Module):
    def __init__(self, width, x_scale, y_scale):
        super().__init__()
        self.register_buffer("x_scale", x_scale)
        self.register_buffer("y_scale", y_scale)
        self.read = nn.Parameter(torch.empty(width, 768, device=DEVICE))
        self.write = nn.Parameter(torch.empty(width, 768, device=DEVICE))
        nn.init.uniform_(self.read, -1/math.sqrt(width), 1/math.sqrt(width))
        nn.init.uniform_(self.write, -1/math.sqrt(768), 1/math.sqrt(768))
        self.bias = nn.Parameter(torch.zeros(width, device=DEVICE))
        self.out_bias = nn.Parameter(torch.zeros(768, device=DEVICE))
        self.log_tau = nn.Parameter(torch.full((width,), math.log(.03), device=DEVICE))

    def compute(self, x):
        pre = F.linear(x, self.read, self.bias)
        act = Jump.apply(pre, self.log_tau.exp())
        return act @ self.write + self.out_bias, act, pre

    def forward(self, h, include_bias=True):
        pred, _, _ = self.compute(h / self.x_scale)
        return pred * self.y_scale

    def export(self):
        # Coordinates are h / x_scale. Preserve FP32 gate comparisons exactly.
        return torch.cat((self.read, self.bias[:, None], self.log_tau.exp()[:, None], self.write), 1)


@torch.no_grad()
def collect(wrapper, experts, probe, split):
    ids = probe[split]
    ids = ids[probe["dom"][ids] == TASK]
    block = wrapper.visual.transformer.resblocks[wrapper.block_indices[LAYER]]
    mlp = block.mlp
    w1 = mlp.c_fc.weight + experts["dW1"][TASK, LAYER]
    b1 = mlp.c_fc.bias + experts["db1"][TASK, LAYER]
    w2 = mlp.c_proj.weight + experts["dW2"][TASK, LAYER]
    b2 = mlp.c_proj.bias + experts["db2"][TASK, LAYER]
    rows = []
    for part in ids.split(16):
        hidden = probe["hb4"][:, part].to(DEVICE)
        h = forward_to_block_ln2_fp32(wrapper, hidden, experts, TASK, LAYER)
        expert = block.ls_2(F.linear(mlp.gelu(F.linear(h, w1, b1)), w2, b2))
        rows.append((h, expert, expert - block.ls_2(mlp(h))))
    return tuple(torch.cat(col).flatten(0, 1) for col in zip(*rows)), ids.cpu()


def batches(size):
    rng = torch.Generator(device=DEVICE).manual_seed(42)
    left = torch.empty(0, device=DEVICE, dtype=torch.long)
    while True:
        order = torch.cat((left, torch.randperm(size, generator=rng, device=DEVICE)))
        stop = len(order) // BATCH * BATCH
        yield from order[:stop].view(-1, BATCH)
        left = order[stop:]


@torch.no_grad()
def evaluate(model, h, target, clip_context):
    theta = model.export()
    counts = torch.zeros(len(theta), device=DEVICE, dtype=torch.long)
    error = 0.
    max_diff = 0.
    for inputs, y in zip(h.split(BATCH), target.split(BATCH)):
        x = inputs / model.x_scale
        pred, act, _ = model.compute(x)
        check, gates = execute_canonical(x, theta, model.out_bias)
        assert torch.equal(gates > 0, act > 0)
        max_diff = max(max_diff, float(((check - pred) * model.y_scale).abs().max()))
        counts += (act > 0).sum(0)
        error += (pred * model.y_scale - y).square().sum(dtype=torch.float64)
    fvu = float(error / target.square().sum(dtype=torch.float64))
    centered = float(error / (target - target.mean(0)).square().sum(dtype=torch.float64))
    clip = eval_clip_from_dev_cache(*clip_context, model, torch.device(DEVICE), bs=16)
    clip.pop("_logits_tc")
    assert math.isfinite(fvu) and max_diff < 1e-4
    return dict(fvu=fvu, centered_fvu=centered, mean_l0=float(counts.sum())/len(h),
                active=int((counts > 0).sum()), canonical_max_abs_error=max_diff,
                canonical_gate_match=True, clip=clip, tokens=len(h))


def train(name, width, data, validation, clip_context):
    full = name == "A"
    h, target = data[0], data[1 if full else 2]
    cache = dict(clip_context[-1])
    if full:
        cache["y_base"] = torch.zeros_like(cache["y_base"])
    context = (*clip_context[:-1], cache)
    torch.manual_seed(42)
    model = Transcoder(width, h.square().mean().sqrt(), target.square().mean().sqrt())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, fused=True)
    order = batches(len(h))
    history = []
    for phase in ("dense", "ramp"):
        model.train()
        stats = torch.zeros(4, device=DEVICE)
        for step in range(1, STEPS + 1):
            ids = next(order)
            x = h[ids] / model.x_scale
            y = target[ids] / model.y_scale
            optimizer.zero_grad(set_to_none=True)
            pred, act, pre = model.compute(x)
            rec = (pred - y).square().sum(1).mean()
            weight = FINAL_WEIGHT * (step-1)/(STEPS-1) if phase == "ramp" else 0.
            loss = rec + 3e-6 * F.relu(-pre).sum(1).mean()
            if weight:
                loss = loss + weight * torch.tanh(4 * act * model.write.norm(dim=1)).sum(1).mean()
            record = step in (1, 100) or step % 500 == 0
            if record:
                pre.retain_grad()
                act.retain_grad()
            loss.backward()
            with torch.no_grad():
                stats += torch.stack((rec, y.square().sum(1).mean(), (act > 0).sum(1).float().mean(),
                                      torch.ones((), device=DEVICE)))
                if record:
                    tau = model.log_tau.exp()
                    off = pre <= tau
                    edge = (tau - pre < .5) & off
                    row = dict(phase=phase, step=step, weight=weight, fvu=float(stats[0]/stats[1]),
                               l0=float(stats[2]/stats[3]), threshold=float(tau.median()),
                               inactive_ste_fraction=float((edge & (act.grad != 0)).float().mean()),
                               inactive_grad_rms=float((pre.grad.square()*off).mean().sqrt()),
                               read_grad_norm=float(model.read.grad.norm()))
                    history.append(row)
                    print(name, json.dumps(row), flush=True)
                    stats.zero_()
            optimizer.step()
        model.eval()
        metrics = evaluate(model, validation[0], validation[1 if full else 2], context)
        passed = metrics["fvu"] <= .05 and abs(metrics["clip"]["delta_pp"]) <= .3
        result = dict(case=name, phase=phase, width=width, target="expert" if full else "delta",
                      train_tokens=len(h), seed=42, batch=BATCH, steps_per_phase=STEPS,
                      x_scale=float(model.x_scale), y_scale=float(model.y_scale), metrics=metrics,
                      threshold_checks_passed=passed, m1_gate_passed=False if full else passed,
                      history=history)
        path = ROOT / f"{name}_{phase}.pt"
        torch.save(dict(state_dict=model.state_dict(), theta=model.export().detach(),
                        target=result["target"], coordinates="h_ln2 / x_scale", output="(act @ write + out_bias) * y_scale"), path)
        result["sha256"] = sha256_file(str(path))
        path.with_suffix(".json").write_text(json.dumps(result, indent=2))
        print("DONE", name, phase, metrics["fvu"], metrics["mean_l0"], metrics["clip"]["delta_pp"], flush=True)


def main():
    disable_tf32()
    ROOT.mkdir(parents=True, exist_ok=True)
    enc, heads = load_clip_and_heads(TASKS_3, device=torch.device(DEVICE))
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_phase0_experts(device=torch.device(DEVICE))
    probe = build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, torch.device(DEVICE),
                                      cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    data, train_ids = collect(wrapper, experts, probe, "train_rec")
    validation, val_ids = collect(wrapper, experts, probe, "val_b_fp")
    assert not torch.isin(train_ids, val_ids).any()
    print("Own images", len(train_ids), len(val_ids), flush=True)
    cache = build_dev_fp32_cache(wrapper, heads, enc.val_preprocess, experts, TASK, LAYER, torch.device(DEVICE), bs=24)
    for name, width in (("A",4096), ("B",4096), ("C",8192)):
        if all((ROOT / f"{name}_{phase}.json").exists() for phase in ("dense", "ramp")):
            continue
        train(name, width, data, validation, (wrapper, heads, experts, cache))


if __name__ == "__main__":
    main()
