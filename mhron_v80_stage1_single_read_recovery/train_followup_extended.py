"""B10 single Read follow-up. Keep the original ABC trainer importable."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import train_cars_abc as abc
from train_cars_abc import BATCH, DEVICE, FINAL_WEIGHT, LAYER, STEPS, TASKS_3, Transcoder

ROOT = Path("stage1_lib/B10_followup")


def save_phase(directory, phase, task, model, optimizer, history, validation, context, replay):
    model.eval()
    metrics = abc.evaluate(model, validation[0], validation[2], context)
    passed = metrics["fvu"] <= .05 and abs(metrics["clip"]["delta_pp"]) <= .3
    result = dict(task=task, block=10, width=len(model.read), phase=phase, target="delta",
                  seed=42, batch=BATCH, total_steps=12000 if phase == "ramp" else 18000,
                  replay=replay, metrics=metrics, m1_gate_passed=passed, history=history)
    path = directory / f"{phase}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                    theta=model.export().detach(), task=task, target="delta",
                    coordinates="h_ln2 / x_scale", output="(act @ write + out_bias) * y_scale",
                    steps=result["total_steps"], m1_gate_passed=passed), tmp)
    tmp.replace(path)
    result["sha256"] = abc.sha256_file(str(path))
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print("DONE", task, phase, metrics["fvu"], metrics["mean_l0"], metrics["clip"]["delta_pp"], flush=True)


def run(task, width, data, validation, context):
    name = f"{task}_{width}"
    directory = ROOT / name
    directory.mkdir(parents=True, exist_ok=True)
    h, target = data[0], data[2]
    torch.manual_seed(42)
    model = Transcoder(width, h.square().mean().sqrt(), target.square().mean().sqrt())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, fused=True)
    order = abc.batches(len(h))
    history = []

    def phase_train(phase, fixed_weight=0.):
        model.train()
        stats = torch.zeros(4, device=DEVICE)
        for step in range(1, STEPS + 1):
            ids = next(order)
            x = h[ids] / model.x_scale
            y = target[ids] / model.y_scale
            optimizer.zero_grad(set_to_none=True)
            pred, act, pre = model.compute(x)
            rec = (pred - y).square().sum(1).mean()
            weight = FINAL_WEIGHT * (step-1)/(STEPS-1) if phase == "ramp" else fixed_weight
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

    if task != "Cars" and (directory / "ramp.json").exists():
        parent = json.loads((directory / "ramp.json").read_text())
        assert parent["sha256"] == abc.sha256_file(str(directory / "ramp.pt"))
        saved = torch.load(directory / "ramp.pt", map_location=DEVICE, weights_only=True)
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        history.extend(parent["history"])
        for _ in range(2 * STEPS):
            next(order)
        phase_train("half", .05)
        save_phase(directory, "half", task, model, optimizer, history, validation, context, None)
        return
    phase_train("dense")
    phase_train("ramp")
    if name != "Cars_8192":
        save_phase(directory, "ramp", task, model, optimizer, history, validation, context, None)
        if task != "Cars":
            phase_train("half", .05)
            save_phase(directory, "half", task, model, optimizer, history, validation, context, None)
        return

    path = abc.ROOT / "C_ramp.pt"
    digest = abc.sha256_file(str(path))
    assert digest == "3ecad869015f36bc65c479f8682f84a3d0fac37fe386df238c2ba838f261ba78"
    original = torch.load(path, weights_only=True, map_location=DEVICE)["state_dict"]
    diff = {k: float((v - original[k]).abs().max()) for k, v in model.state_dict().items()}
    replay = dict(sha256=digest, max_abs_error=diff, exact=all(d == 0 for d in diff.values()))
    print("REPLAY", replay, flush=True)
    if not replay["exact"]:
        raise RuntimeError("Replay diverged from original C")
    moments = copy.deepcopy(optimizer.state_dict())
    for phase, coefficient in (("continue", .1), ("half", .05)):
        if (directory / f"{phase}.json").exists():
            continue
        model.load_state_dict(original)
        optimizer.load_state_dict(copy.deepcopy(moments))
        order = abc.batches(len(h))
        for _ in range(2 * STEPS):
            next(order)
        history[:] = [row for row in history if row["phase"] in ("dense", "ramp")]
        phase_train(phase, coefficient)
        save_phase(directory, phase, task, model, optimizer, history, validation, context, replay)


def main(task):
    abc.disable_tf32()
    device = torch.device(DEVICE)
    abc.TASK = TASKS_3.index(task)
    enc, heads = abc.load_clip_and_heads(TASKS_3, device=device)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = abc.load_phase0_experts(device=device)
    probe = abc.build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, device,
                                           cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    data, train_ids = abc.collect(wrapper, experts, probe, "train_rec")
    data = (data[0], None, data[2])
    validation, val_ids = abc.collect(wrapper, experts, probe, "val_b_fp")
    assert not torch.isin(train_ids, val_ids).any()
    print("OWN", task, len(train_ids), len(val_ids), flush=True)
    cache = abc.build_dev_fp32_cache(wrapper, heads, enc.val_preprocess, experts, abc.TASK, LAYER, device, bs=24)
    for width in ([8192, 12288] if task == "Cars" else [8192]):
        directory = ROOT / f"{task}_{width}"
        phases = ("ramp", "half")
        if task == "Cars":
            phases = ("continue", "half") if width == 8192 else ("ramp",)
        if not all((directory / f"{phase}.json").exists() for phase in phases):
            run(task, width, data, validation, (wrapper, heads, experts, cache))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS_3)
    main(parser.parse_args().task)
