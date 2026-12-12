"""Augment extreme pairs with co-occurrence and simultaneous deletion effects."""
import csv
import json
import torch
import torch.nn.functional as F
from quality import ROOT, DEVICE, abc


@torch.no_grad()
def main():
    abc.disable_tf32()
    enc, _ = abc.load_clip_and_heads(abc.TASKS_3, device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = abc.load_phase0_experts(device=DEVICE)
    probe = abc.build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, DEVICE,
                                         cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    for task in ("Cars", "DTD", "MNIST"):
        directory = ROOT / task
        abc.TASK = abc.TASKS_3.index(task)
        path = ROOT.parent / "B10_followup" / f"{task}_8192" / "half.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
        model = abc.Transcoder(8192, state["x_scale"].cuda(), state["y_scale"].cuda())
        model.load_state_dict(state)
        (h, _, y), ids = abc.collect(wrapper, experts, probe, "val_b_fp")
        a = torch.cat([model.compute(x/model.x_scale)[1] for x in h.split(abc.BATCH)])
        w = model.write * model.y_scale
        unit = F.normalize(w, dim=1)
        norm = a.norm(dim=0)
        energy = y.square().sum(dtype=torch.float64)
        with (directory / "features.csv").open() as stream:
            gain = torch.tensor([float(row["delta_fvu"]) for row in csv.DictReader(stream)], device=DEVICE, dtype=torch.float64)
        rows = []
        for start in range(0, len(w), 512):
            sl = slice(start, start + 512)
            inner = a[:, sl].T @ a
            cosine = inner / (norm[sl,None]*norm).clamp_min(1e-20) * (unit[sl] @ unit.T)
            r, j = torch.where(cosine.abs() >= .9)
            keep = r + start < j
            r, j = r[keep], j[keep]
            i = r + start
            for k in range(0, len(i), 128):
                chunk = slice(k, k+128)
                p, q = i[chunk], j[chunk]
                co = (a[:, p] > 0) & (a[:, q] > 0)
                joint = gain[p] + gain[q] + 2 * inner[r[chunk],q] * (w[p]*w[q]).sum(1) / energy
                rows.extend(zip(p.tolist(), q.tolist(), cosine[r[chunk],q].tolist(), co.sum(0).tolist(),
                                co.view(len(ids),197,-1).any(1).sum(0).tolist(),
                                gain[p].tolist(), gain[q].tolist(), joint.tolist()))
        with (directory / "extreme_pairs.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["i","j","function_cos","shared_tokens","shared_images","delta_i","delta_j","joint_delta_fvu"])
            writer.writerows(rows)
        print(task, len(rows), sum(r[4]>=10 for r in rows), flush=True)


if __name__ == "__main__":
    main()
