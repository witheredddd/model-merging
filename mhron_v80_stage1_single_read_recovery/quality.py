"""Frozen B10 half checkpoints. Exact single-feature error deltas and sampled CLIP interventions."""
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import train_cars_abc as abc

ROOT = Path("stage1_lib/B10_quality")
DEVICE = torch.device("cuda")


def table(path, columns):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*(v.tolist() if torch.is_tensor(v) else v for v in columns.values()), strict=True))


def stats(x):
    v = x.float().flatten()
    return dict(mean=float(v.mean()), median=float(v.quantile(.5)), p05=float(v.quantile(.05)),
                p95=float(v.quantile(.95)), minimum=float(v.min()), maximum=float(v.max()))


def analyze(directory, model, h, y, ids, reference):
    n = len(ids)
    assert len(h) == n * 197
    w = model.write * model.y_scale
    activations, errors = [], []
    for x, target in zip(h.split(abc.BATCH), y.split(abc.BATCH)):
        pred, act, _ = model.compute(x / model.x_scale)
        activations.append(act)
        errors.append(target - pred * model.y_scale)
    a = torch.cat(activations)
    del activations
    err = torch.cat(errors)
    target_energy = y.square().sum(dtype=torch.float64)
    baseline = err.square().sum(dtype=torch.float64) / target_energy
    assert abs(float(baseline) - reference["fvu"]) < 1e-7
    fired = (a > 0).view(n, 197, -1)
    counts = fired.sum((0, 1))
    image_mask = fired.any(1)
    images = image_mask.sum(0)
    token_l0 = fired.sum(2)
    image_l0 = image_mask.sum(1)
    assert abs(float(token_l0.double().mean()) - reference["mean_l0"]) < 1e-6
    table(directory / "images.csv", dict(probe_id=ids, distinct=image_l0, cls_l0=token_l0[:, 0],
          patch_mean_l0=token_l0[:, 1:].float().mean(1), token_max_l0=token_l0.max(1).values))
    row_energy = w.square().sum(1)
    gain = []
    for chunk, residual in zip(a.split(1576), err.split(1576)):
        # ||err + a_i w_i||^2 - ||err||^2 for every i at once.
        delta = chunk.square() * row_energy + 2 * chunk * (residual @ w.T)
        gain.append(delta.view(-1, 197, len(w)).sum(1, dtype=torch.float64))
    gain = torch.cat(gain)
    dfvu = gain.sum(0) / target_energy
    peak = (gain / y.view(n, -1).square().sum(1)[:, None]).max(0).values
    active = counts > 0
    assert int(active.sum()) == reference["active"]
    for i in (dfvu.argmax(), dfvu.argmin(), peak.argmax()):
        direct = (err + a[:, i, None] * w[i]).square().sum(dtype=torch.float64) / target_energy
        assert abs(float(direct - baseline - dfvu[i])) < 1e-7
    # The Frobenius inner product of the two complete token-by-output matrices
    # factors into the inner products of activations and of signed writes.
    act_norm = a.norm(dim=0)
    norms = act_norm * w.norm(dim=1)
    write_unit = F.normalize(w, dim=1)
    best, worst, nearest, opposite = [], [], [], []
    positive, negative = 0., 0.
    hits = [0, 0, 0, 0]
    top_pairs = []
    for start in range(0, len(w), 512):
        sl = slice(start, start + 512)
        ac = (a[:, sl].T @ a) / (act_norm[sl, None] * act_norm).clamp_min(1e-20)
        wc = write_unit[sl] @ write_unit.T
        sim = ac * wc
        index = torch.arange(start, start + len(sim), device=DEVICE)
        valid = active[sl, None] & active & (index[:, None] != torch.arange(len(w), device=DEVICE))
        sim.masked_fill_(~valid, 0)
        inner = sim * norms[sl, None] * norms
        positive += inner.clamp_min(0).sum(dtype=torch.float64)
        negative -= inner.clamp_max(0).sum(dtype=torch.float64)
        for j, condition in enumerate((sim >= .9, sim >= .5, sim <= -.5, sim <= -.9)):
            hits[j] += int(condition.sum())
        for sign, values, neighbors in ((1, best, nearest), (-1, worst, opposite)):
            score = (sign * sim).masked_fill(~valid, -torch.inf)
            val, idx = score.max(1)
            values.append(torch.where(active[sl], sign * val, 0))
            neighbors.append(torch.where(active[sl], idx, -1))
            score.masked_fill_(index[:, None] >= torch.arange(len(w), device=DEVICE), -torch.inf)
            _, flat = score.flatten().topk(20)
            r, c = flat // len(w), flat % len(w)
            top_pairs.extend(torch.stack((index[r], c, ac[r,c], wc[r,c], sim[r,c]), 1).cpu().tolist())
    pairs = sorted(set(map(tuple, top_pairs)), key=lambda row: row[-1])
    with (directory / "pairs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["i", "j", "activation_cos", "write_cos", "function_cos"])
        for i, j, *s in pairs[:20] + pairs[-20:][::-1]:
            writer.writerow([int(i), int(j), *s])
    best, worst = torch.cat(best), torch.cat(worst)
    diagonal = norms.double().square().sum()
    output_energy = (a @ w).square().sum(dtype=torch.float64)
    assert abs(float((diagonal + positive - negative)/output_energy) - 1) < 1e-4
    table(directory / "features.csv", dict(feature_id=range(len(w)), tokens=counts,
          token_rate=counts.double()/len(h), images=images, image_rate=images.double()/n,
          cls_rate=fired[:,0].double().mean(0), patch_rate=fired[:,1:].double().mean((0,1)),
          delta_fvu=dfvu, peak_image_delta_fvu=peak, energy_over_target=norms.square()/target_energy,
          nearest=torch.cat(nearest), max_cos=best, opposite=torch.cat(opposite), min_cos=worst))
    chosen = {}
    generator = torch.Generator().manual_seed(42)
    for label, order in (("global", dfvu.argsort(descending=True)), ("peak", peak.argsort(descending=True)),
                         ("rare", counts.argsort(stable=True)), ("random", torch.randperm(len(w), generator=generator))):
        added = 0
        for i in order.tolist():
            if i not in chosen and bool(active[i]):
                chosen[i] = label
                added += 1
                if added == 8:
                    break
    summary = dict(validation_images=n, baseline_fvu=float(baseline), active=int(active.sum()),
        image_l0=stats(image_l0), token_l0=stats(token_l0), cls_l0=stats(token_l0[:,0]),
        patch_l0=stats(token_l0[:,1:]), image_coverage_active=stats(images[active].float()/n),
        token_rate_active=stats(counts[active].float()/len(h)), active_on_one_image=int((images==1).sum()),
        active_on_all_images=int((images==n).sum()), delta_fvu_active=stats(dfvu[active]),
        negative_delta_count=int((dfvu < 0).sum()), max_cos=stats(best[active]), min_cos=stats(worst[active]),
        pairs={k:v//2 for k,v in zip(("ge_90","ge_50","le_minus50","le_minus90"),hits)},
        positive_cross_over_diag=float(positive/diagonal), negative_cross_magnitude_over_diag=float(negative/diagonal),
        output_over_diag=float(output_energy/diagonal))
    return summary, chosen, dfvu


class Ablate(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.feature = None

    def forward(self, h, include_bias=True):
        m = self.model
        pred, act, _ = m.compute(h / m.x_scale)
        if self.feature is not None:
            pred = pred - act[..., self.feature, None] * m.write[self.feature]
        return pred * m.y_scale


def intervene(directory, model, chosen, dfvu, context, reference):
    ablated = Ablate(model)
    def forward():
        return abc.eval_clip_from_dev_cache(*context, ablated, DEVICE, bs=16)
    base = forward()
    logits = base.pop("_logits_tc").double()
    assert base == reference["clip"]
    rows = []
    for i, group in chosen.items():
        ablated.feature = i
        result = forward()
        changed = result.pop("_logits_tc").double()
        kl = F.kl_div(changed.log_softmax(1), logits.softmax(1), reduction="batchmean")
        rows.append(dict(feature_id=i, group=group, delta_fvu=float(dfvu[i]),
            changed_predictions=int((changed.argmax(1) != logits.argmax(1)).sum()),
            delta_acc_pp=round(result["transcoder_acc_pp"] - base["transcoder_acc_pp"], 4),
            kl_from_intact=float(kl), max_abs_logit_change=float((changed-logits).abs().max())))
        if len(rows)%8 == 0:
            print(directory, len(rows), flush=True)
    table(directory / "interventions.csv", {k:[r[k] for r in rows] for k in rows[0]})
    return dict(images=base["n_images"], tested=len(rows), features_flipping=sum(r["changed_predictions"]>0 for r in rows),
                total_flips=sum(r["changed_predictions"] for r in rows), max_flips=max(r["changed_predictions"] for r in rows),
                largest_kl=max(rows, key=lambda r:r["kl_from_intact"]))


@torch.no_grad()
def main():
    abc.disable_tf32()
    enc, heads = abc.load_clip_and_heads(abc.TASKS_3, device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = abc.load_phase0_experts(device=DEVICE)
    probe = abc.build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, DEVICE,
                                         cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    for task in ("Cars", "DTD", "MNIST"):
        directory = ROOT / task
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "summary.json").exists():
            continue
        abc.TASK = abc.TASKS_3.index(task)
        path = Path("stage1_lib/B10_followup") / f"{task}_8192" / "half.pt"
        report = json.loads(path.with_suffix(".json").read_text())
        assert report["sha256"] == abc.sha256_file(str(path))
        state = torch.load(path, weights_only=True, map_location="cpu")["state_dict"]
        model = abc.Transcoder(8192, state["x_scale"].cuda(), state["y_scale"].cuda())
        model.load_state_dict(state)
        model.eval()
        (h, _, y), ids = abc.collect(wrapper, experts, probe, "val_b_fp")
        summary, chosen, dfvu = analyze(directory, model, h, y, ids, report["metrics"])
        summary["sha256"] = report["sha256"]
        print(task, summary["image_l0"], summary["pairs"], flush=True)
        cache = abc.build_dev_fp32_cache(wrapper, heads, enc.val_preprocess, experts, abc.TASK, abc.LAYER, DEVICE, bs=24)
        summary["ablation"] = intervene(directory, model, chosen, dfvu, (wrapper, heads, experts, cache), report["metrics"])
        del cache
        (directory / "summary.json").write_text(json.dumps(summary, indent=2))
        print("DONE", task, summary["ablation"], flush=True)


if __name__ == "__main__":
    main()
