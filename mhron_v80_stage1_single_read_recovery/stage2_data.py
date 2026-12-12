"""Freeze all Stage I functions in physical post-LN2 coordinates."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import train_cars_abc as abc
from stage1_single_read_support import load_val_datasets

ROOT = Path("stage2_start")
TASKS = ("Cars", "MNIST")
DOMAINS = ("Cars", "MNIST", "DTD", "EuroSAT", "GTSRB", "RESISC45", "SUN397", "SVHN")
DEVICE = torch.device("cuda")


def setup():
    abc.disable_tf32()
    torch.manual_seed(42)
    ROOT.mkdir(exist_ok=True)
    enc, heads = abc.load_clip_and_heads(abc.TASKS_3, device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = abc.load_phase0_experts(device=DEVICE)
    return enc, heads, wrapper, experts


def load_stage1(task, block=10):
    folder = "B10_followup" if block == 10 else f"B{block}_adjacent"
    path = Path("stage1_lib") / folder / f"{task}_8192/half.pt"
    report = json.loads(path.with_suffix(".json").read_text())
    assert abc.sha256_file(str(path)) == report["sha256"]
    assert report["block"] == block and report["task"] == task
    if block == 10:
        assert report["m1_gate_passed"]
    state = torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
    model = abc.Transcoder(8192, state["x_scale"].cuda(), state["y_scale"].cuda())
    model.load_state_dict(state)
    model.requires_grad_(False).eval()
    theta = model.export()
    theta[:, :768] /= model.x_scale
    theta[:, 770:] *= model.y_scale
    return theta, model.out_bias * model.y_scale, model, report


def activate(h, theta):
    u = F.linear(h, theta[:, :768].contiguous(), theta[:, 768].contiguous())
    return u * (u > theta[:, 769])


class Functions(nn.Module):
    def __init__(self, theta, bias):
        super().__init__()
        self.theta = theta
        self.bias = bias

    def forward(self, h, include_bias=True):
        return activate(h, self.theta) @ self.theta[:, 770:].contiguous() + self.bias


def terminal(model, context):
    metrics = abc.eval_clip_from_dev_cache(*context, model, DEVICE, bs=16)
    metrics.pop("_logits_tc")
    return {k:v for k,v in metrics.items() if not k.startswith("cars196")}


@torch.no_grad()
def public(enc, wrapper, experts):
    for domain in DOMAINS:
        path = ROOT / f"public_{domain}.pt"
        if path.exists():
            continue
        ds = load_val_datasets(enc.val_preprocess, [domain], num_workers=0)[domain].train_dataset
        ids = torch.randperm(len(ds), generator=torch.Generator().manual_seed(137))[:64]
        rows = []
        for group in ids.split(16):
            items = [ds[int(i)] for i in group]
            imgs = torch.stack([x["images"] if isinstance(x, dict) else x[0] for x in items]).cuda()
            hb4 = wrapper.extract_b4(imgs, use_bf16=False)
            rows.append(abc.forward_to_block_ln2_fp32(wrapper, hb4, experts, None, 5).cpu())
        assert len(ids) == 64
        torch.save(dict(ids=ids, h=torch.cat(rows)), path)
        print("PUBLIC", domain, flush=True)


@torch.no_grad()
def main():
    enc, heads, wrapper, experts = setup()
    public(enc, wrapper, experts)
    probe = abc.build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, DEVICE,
                                           cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    for task in TASKS:
        abc.TASK = abc.TASKS_3.index(task)
        theta, bias, model, report = load_stage1(task)
        ids = probe["train_rec"]
        ids = ids[probe["dom"][ids] == abc.TASK]
        ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(42))[:512]]
        probe_part = dict(probe, train_rec=ids)
        (h, _, _), train_ids = abc.collect(wrapper, experts, probe_part, "train_rec")
        (v, _, target), val_ids = abc.collect(wrapper, experts, probe, "val_b_fp")
        assert not torch.isin(train_ids, val_ids).any()
        frozen = torch.cat([model(x) for x in v.split(1576)])
        converted = torch.cat([Functions(theta,bias)(x) for x in v.split(1576)])
        conversion = float((converted-frozen).square().sum()/frozen.square().sum())
        print("DATA", task, conversion, flush=True)
        torch.save(dict(theta=theta.cpu(), bias=bias.cpu(), train=h.cpu(), val=v.cpu(),
                        train_ids=train_ids, val_ids=val_ids, target=target.cpu(), frozen=frozen.cpu(),
                        conversion_relative_sse=conversion, source_sha256=report["sha256"]), ROOT / f"{task}.pt")


if __name__ == "__main__":
    main()
