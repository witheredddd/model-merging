"""Adjacent Cars blocks using the frozen B10 training recipe."""
import argparse

import json
from pathlib import Path

import torch
from torch.nn import functional as F

import train_cars_abc as abc
from train_cars_abc import BATCH, DEVICE, FINAL_WEIGHT, LAYER, STEPS, TASKS_3, Transcoder

ROOT = Path("stage1_lib/B10_followup")


def batches84(size):
    rng = torch.Generator(device=DEVICE).manual_seed(84)
    left = torch.empty(0,device=DEVICE,dtype=torch.long)
    while True:
        order = torch.cat((left,torch.randperm(size,generator=rng,device=DEVICE)))
        stop = len(order)//BATCH*BATCH
        yield from order[:stop].view(-1,BATCH)
        left = order[stop:]


def save_phase(directory, phase, task, model, optimizer, history, validation, context, replay):
    model.eval()
    metrics = abc.evaluate(model, validation[0], validation[2], context)
    passed = metrics["fvu"] <= .05 and abs(metrics["clip"]["delta_pp"]) <= .3
    result = dict(task=task, block=abc.LAYER + 5, width=len(model.read), phase=phase, target="delta",
                  seed=84, batch=BATCH, total_steps={"ramp":12000, "half":18000, "relaxed":24000, "anneal":30000}[phase],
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
    torch.manual_seed(84)
    model = Transcoder(width, h.square().mean().sqrt(), target.square().mean().sqrt())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, fused=True)
    order = batches84(len(h))
    history = []

    def phase_train(phase, fixed_weight=0.):
        model.train()
        stats = torch.zeros(4, device=DEVICE)
        for step in range(1, STEPS + 1):
            if phase=="anneal":
                optimizer.param_groups[0]["lr"] = 1e-5 + 9e-5*(1-step/STEPS)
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

    if (directory / "relaxed.json").exists():
        if (directory / "anneal.json").exists():
            return
        parent = json.loads((directory / "relaxed.json").read_text())
        assert parent["sha256"] == abc.sha256_file(str(directory / "relaxed.pt"))
        saved = torch.load(directory / "relaxed.pt", map_location=DEVICE, weights_only=True)
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        history.extend(parent["history"])
        for _ in range(4 * STEPS):
            next(order)
        phase_train("anneal",.005)
        save_phase(directory,"anneal",task,model,optimizer,history,validation,context,None)
        return
    if (directory / "half.json").exists():
        parent = json.loads((directory / "half.json").read_text())
        assert parent["sha256"] == abc.sha256_file(str(directory / "half.pt"))
        saved = torch.load(directory / "half.pt", map_location=DEVICE, weights_only=True)
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        history.extend(parent["history"])
        for _ in range(3 * STEPS):
            next(order)
        phase_train("relaxed", .01)
        save_phase(directory,"relaxed",task,model,optimizer,history,validation,context,None)
        return
    if (directory / "ramp.json").exists():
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
    save_phase(directory, "ramp", task, model, optimizer, history, validation, context, None)
    phase_train("half", .05)
    save_phase(directory, "half", task, model, optimizer, history, validation, context, None)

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
    if not (ROOT / f"{task}_8192/anneal.json").exists():
        run(task, 8192, data, validation, (wrapper, heads, experts, cache))


if __name__=="__main__":
    abc.LAYER = LAYER = 0
    ROOT = Path("growth/stage1/B5_seed84")
    main("DTD")
