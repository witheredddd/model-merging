"""Phase C+ DTD read/write tracing and precommitted path intervention."""

import argparse
import time

import numpy as np

from cplus_model import HERE, PREVIOUS, SEED, Visual, quickgelu, read_json, sample_manifest, save_npz, sha, stratified_tokens, write_json


MODELS = ("self_DTD", "base")
LAYERS = np.arange(4, 13)
SOURCES = {"self_DTD": {5: "B05_G02", 8: "B08_G22"}, "base": {5: "B05_G01", 8: "B08_G22"}}
DOSES = (.25, .5, 1.)
TRACE_FIELDS = ("h", "s", "a", "m")


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def inner(x, y):
    return float(np.einsum("ij,ij->", x, y, optimize=False))


def groups_for(model):
    all_groups = read_json(PREVIOUS / "groups" / model / "groups.json")
    return {g["group"]: {"layer": g["layer"], "ids": g["neurons"]} for g in all_groups if g["stable"]}


def reference_check(v, model, rows):
    expected = np.load(PREVIOUS / model / "output.npy", mmap_mode="r")
    checks = []
    for row in rows[:3]:
        y = v.embed(v.baseline(row)[12]["out"])
        target = expected[row["cache_index"]]
        np.testing.assert_allclose(y, target, atol=3e-5, rtol=1e-4)
        checks.append(dict(id=row["id"], max_abs=float(np.max(np.abs(y - target)))))
    return checks


def propagation(v, base, sources, restores=None, keep_layers=False):
    restores = {} if restores is None else restores
    first = min(sources)
    x = base[first]["out"] - sources[first]
    traced = {}
    for l in range(first + 1, 13):
        b = v.blocks[l]
        z = b.run(x)
        if l in restores:
            ids = restores[l]
            correction = base[l]["m"] - z["m"] if ids is None else b.write(base[l]["a"] - z["a"], ids)
            z["out"] += correction
        if l in sources:
            z["out"] -= sources[l]
        x = z["out"]
        if keep_layers:
            traced[l] = z
    return x, traced


def recover(v, base, ablated, restores):
    first = min(restores)
    step = ablated[first]
    ids = restores[first]
    b = v.blocks[first]
    correction = base[first]["m"] - step["m"] if ids is None else b.write(base[first]["a"] - step["a"], ids)
    x = step["out"] + correction
    for l in range(first + 1, 13):
        b = v.blocks[l]
        step = b.run(x)
        x = step["out"]
        if l in restores:
            ids = restores[l]
            x += base[l]["m"] - step["m"] if ids is None else b.write(base[l]["a"] - step["a"], ids)
    return x


def group_writes(v, groups, layer, acts):
    return {n: v.blocks[layer].write(acts, g["ids"]) for n, g in groups.items() if g["layer"] == layer}


def energy_controls(b, observed, source, rng):
    # Match neuron energy and the aggregate write on calibration images only.
    a = np.stack(observed)
    width = np.linalg.norm(b.w2, axis=0)
    unit = np.log(np.maximum((a * a).mean(axis=(0,1)) * width ** 2, 1e-12))
    pool = np.setdiff1d(np.arange(len(unit)), source)
    eligible = pool[np.argsort(unit[pool])]
    eligible_energy = unit[eligible]
    guide = a[::3, ::2]

    def response(ix):
        y = guide[:, :, ix] @ b.w2[:, ix].T
        return np.mean(y * y, axis=(1, 2)), np.mean(y[:, 0] ** 2, axis=1)

    desired, desired_cls = response(source)
    trial = []
    for _ in range(72):
        chosen = set()
        for j in rng.permutation(source):
            pos = np.searchsorted(eligible_energy, unit[j])
            candidates = eligible[max(0, pos - 16):min(len(eligible), pos + 16)]
            candidates = np.asarray([i for i in candidates if i not in chosen])
            if len(candidates) == 0:
                candidates = np.asarray([i for i in eligible if i not in chosen])
                candidates = candidates[np.argsort(np.abs(unit[candidates] - unit[j]))[:16]]
            distance = np.abs(unit[candidates] - unit[j])
            weight = np.exp(-(distance - distance.min()) * 6)
            chosen.add(int(rng.choice(candidates, p=weight / weight.sum())))
        ids = sorted(chosen)
        actual, actual_cls = response(ids)
        e = np.log((actual + 1e-12) / (desired + 1e-12))
        e_cls = np.log((actual_cls + 1e-12) / (desired_cls + 1e-12))
        key = abs(np.log(actual.mean() / desired.mean())) + .30 * np.mean(np.abs(e)) + .25 * np.mean(np.abs(e_cls))
        trial.append(dict(ids=ids, loss=float(key), guide_power_ratio=float(actual.mean()/desired.mean()),
                          guide_cls_power_ratio=float(actual_cls.mean()/desired_cls.mean())))
    trial.sort(key=lambda p: p["loss"])
    best = trial[0]
    second = next((t for t in trial[1:] if len(set(t["ids"]) & set(best["ids"])) <= len(source) / 2), None)
    if second is None:
        second = min(trial[1:], key=lambda t: (len(set(t["ids"]) & set(best["ids"])), t["loss"]))
    return [best, second]


def calibration(v, model, manifest, root):
    target = root / "plan.json"
    if target.exists():
        return read_json(target)
    checks = reference_check(v, model, manifest["sentinels"])
    groups = groups_for(model)
    sources = {layer: groups[name]["ids"] for layer, name in SOURCES[model].items()}
    ranking = {l: {name: [] for name, g in groups.items() if g["layer"] > l} for l in sources}
    by_layer = {l: [] for l in range(9,13)}
    activation, responses = [], []
    for i, r in enumerate(manifest["calibration"]):
        before = v.baseline(r)
        row = dict(id=r["id"], label=r["label"], source_response={})
        for layer, ids in sources.items():
            b = v.blocks[layer]
            a = before[layer]["a"]
            full = b.write(a, ids)
            row["source_response"][str(layer)] = rms(full[1:])
            if layer == 8:
                activation.append(a.copy())
            _, path = propagation(v, before, {layer: full}, keep_layers=True)
            for l, t in path.items():
                da = t["a"] - before[l]["a"]
                for name, val in group_writes(v, groups, l, da).items():
                    ranking[layer][name].append(rms(val))
                if layer == 8:
                    by_layer[l].append(rms(t["m"] - before[l]["m"]))
        responses.append(row)
        if (i + 1) % 6 == 0:
            print(f"{model} calibration {i+1}/24", flush=True)
    means = {str(l): {name: float(np.mean(vals)) for name, vals in by.items()} for l, by in ranking.items()}
    later = sorted(means["8"], key=means["8"].__getitem__, reverse=True)
    assert len(later) >= 3
    both = {n: np.sqrt(means["5"][n] * means["8"][n]) for n in later}
    common = max(both, key=both.__getitem__)
    strongest_layer = max(by_layer, key=lambda l: float(np.mean(by_layer[l])))
    rng = np.random.default_rng(SEED + (8 if model == "self_DTD" else 9))
    controls = energy_controls(v.blocks[8], activation, sources[8], rng)
    uniform = rng.choice(np.setdiff1d(np.arange(3072), sources[8]), len(sources[8]), replace=False).tolist()
    arms = dict(single=later[0], joint=later[:3], shared_target=common, full_layer=strongest_layer)
    out = dict(model=model, groups=groups, sources=SOURCES[model], ranking=means, controls=controls, uniform=uniform,
               repair=arms, responses=responses, checkpoint_hashes=v.hashes, verify=checks,
               plan_rule="Top three actual W2 write changes in DTD calibration; strongest whole MLP RMS; common target maximizes geometric mean of B5 and B8 group write changes.",
               selection_sha256=sha(HERE / "samples.json"))
    write_json(target, out)
    print(f"{model} locked plan {arms}; matched guide ratios {[r['guide_power_ratio'] for r in controls]}", flush=True)
    return out


def lock_dominant_unit(v, manifest, plan, root):
    if "dominant_b08" in plan:
        return plan
    ids = plan["groups"][plan["sources"]["8"]]["ids"]
    b = v.blocks[8]
    score = np.zeros(len(ids), dtype=np.float64)
    for item in manifest["calibration"]:
        # Rank from the reference calibration patches, without trial classification outputs.
        a = v.baseline(item)[8]["a"][1:, ids]
        score += np.mean(a*a, axis=0)
    score *= np.sum(b.w2[:, ids] ** 2, axis=0)
    best = int(np.argmax(score))
    plan["dominant_b08"] = dict(id=ids[best], unit_energy_fraction=float(score[best]/score.sum()))
    plan["energy_control_protocol"] = ("Calibration rank selects same-size alternative sets. "
        "Global RMS and per-token RMS equalization are separate controlled directions. "
        "Dominant unit selected only by calibration patch W2-weighted activity.")
    write_json(root / "plan.json", plan)
    print(f"Locked {plan['model']} dominant B8 neuron {plan['dominant_b08']}", flush=True)
    return plan


def summarize_change(v, ref, change, layer, tokens, groups, norms, unit):
    b = v.blocks[layer]
    dh = change["h"] - ref["h"]
    ds = change["s"] - ref["s"]
    da = change["a"] - ref["a"]
    dm = change["m"] - ref["m"]
    readers = np.arange(layer % 11, 3072, 25)
    s_error = float(np.max(np.abs(ds[:, readers] - dh @ b.w1[readers].T)))
    a_error = float(np.max(np.abs(da - (quickgelu(ref["s"] + ds) - ref["a"]))))
    m_error = float(np.max(np.abs(dm[tokens] - da[tokens] @ b.w2.T)))
    assert max(s_error, a_error, m_error) < 4e-4, (layer, s_error, a_error, m_error)
    incoming = change["x"] - ref["x"]
    attent = change["attn"] - ref["attn"]
    mid = incoming + attent
    dout = change["out"] - ref["out"]
    top, writes = [], {}
    if unit:
        unit_rms = np.sqrt(np.mean(da[1:] ** 2, axis=0)) * norms[layer]
        idx = np.argpartition(unit_rms, -20)[-20:]
        top = idx[np.argsort(unit_rms[idx])[::-1]].tolist()
        writes = group_writes(v, groups, layer, da)
    patch_norm = np.linalg.norm(dm[1:], axis=1)
    return dict(layer=layer, dh_cls=rms(dh[0]), dh_patch=rms(dh[1:]), ds_cls=rms(ds[0]), ds_patch=rms(ds[1:]),
                da_cls=rms(da[0]), da_patch=rms(da[1:]), dm_cls=rms(dm[0]), dm_patch=rms(dm[1:]),
                patch_p90_write_norm=float(np.quantile(patch_norm,.90)),
                input_power=inner(incoming,incoming), after_attention_power=inner(mid,mid),
                out_power=inner(dout,dout), attention_counter_dot=-inner(incoming,attent), mlp_counter_dot=-inner(mid,dm),
                attention_rms=rms(attent), read_closure=s_error, activation_closure=a_error, write_closure=m_error,
                top_writers=top, group_writes={n:rms(x) for n,x in writes.items()})


def immediate_read(block, clean, ablated):
    # Freeze the successor Attention write while replaying the actually perturbed residual.
    direct_h = block.layernorm(ablated["x"] + clean["attn"], "ln_2")
    direct_s = (direct_h - clean["h"]) @ block.w1.T
    total_s = ablated["s"] - clean["s"]
    through_attn = total_s - direct_s
    return {"direct_pre_cls_rms": rms(direct_s[0]), "direct_pre_patch_rms": rms(direct_s[1:]),
            "attention_pre_cls_rms": rms(through_attn[0]), "attention_pre_patch_rms": rms(through_attn[1:]),
            "direct_pre_cos_total": inner(direct_s,total_s) /
                max((inner(direct_s,direct_s)*inner(total_s,total_s))**.5, 1e-12)}


def restore_map(groups, names):
    result = {}
    for name in names:
        item = groups[name]
        result.setdefault(item["layer"], []).extend(item["ids"])
    return {layer: sorted(set(ids)) for layer, ids in result.items()}


def evaluate(v, model, plan, item, audit, norms):
    groups = plan["groups"]
    main = {int(l): groups[n]["ids"] for l,n in plan["sources"].items()}
    r = v.baseline(item)
    arm = {}
    t = stratified_tokens(item["id"])
    baseline = v.metrics(r[12]["out"], item["label"])
    flows, responses, pieces, main_paths = [], {}, {}, {}
    direct = {}
    source = {l: v.blocks[l].write(r[l]["a"], ix) for l, ix in main.items()}
    patches = np.arange(197) if audit else t
    for field in TRACE_FIELDS:
        pieces[field] = np.stack([r[l][field][patches] for l in LAYERS])
    pieces["b4_out"] = r[4]["out"][patches]
    pieces["layers"] = LAYERS
    pieces["tokens"] = patches

    def measure(name, output):
        arm[name] = v.metrics(output, item["label"])

    for l, c in source.items():
        responses[str(l)] = dict(patch_rms=rms(c[1:]), cls_rms=rms(c[0]), full_rms=rms(c))
        measure(f"B{l:02}_residual_only", r[12]["out"] - c)
        for dose in DOSES:
            name = f"B{l:02}_dose_{dose:g}"
            x, path = propagation(v, r, {l: dose * c}, keep_layers=True)
            measure(name, x)
            for k, block in path.items():
                summary = summarize_change(v, r[k], block, k, t, groups, norms, dose==1.)
                flows.append(dict(arm=name, source_layer=l, dose=dose, **summary))
            if dose == 1.:
                main_paths[l] = path
                direct[str(l)] = immediate_read(v.blocks[l+1], r[l+1], path[l+1])
            if audit and dose==1.:
                for field in TRACE_FIELDS:
                    pieces[f"ablate_B{l:02}_{field}"] = np.stack([path[k][field] for k in path])
                pieces[f"ablate_B{l:02}_layers"] = np.array(list(path))
                pieces[f"ablate_B{l:02}_source"] = c
    path5, path8 = main_paths[5], main_paths[8]
    repair = plan["repair"]
    early_ranking = {n: value for n, value in plan["ranking"]["5"].items() if groups[n]["layer"] <= 8}
    early = max(early_ranking, key=early_ranking.__getitem__)
    measure("B05_early_group_restore", recover(v, r, path5, restore_map(groups, [early])))
    measure("B08_single_group_restore", recover(v, r, path8, restore_map(groups, [repair["single"]])))
    measure("B08_three_group_restore", recover(v, r, path8, restore_map(groups, repair["joint"])))
    control_rms = {}
    if model == "self_DTD":
        x = path5[8]["out"] - source[8]
        combined = {}
        for l in range(9,13):
            combined[l] = v.blocks[l].run(x)
            x = combined[l]["out"]
        measure("B05_B08_joint_ablation", x)
        measure("joint_shared_group_restore", recover(v, r, combined, restore_map(groups, [repair["shared_target"]])))
        measure("B08_single_full_mlp_restore", recover(v, r, path8, {repair["full_layer"]: None}))
        measure("B08_all_downstream_mlp_restore", recover(v, r, path8, dict.fromkeys(range(9, 13))))
        dominant = v.blocks[8].write(r[8]["a"], [plan["dominant_b08"]["id"]])
        responses["8"]["dominant_rms"] = rms(dominant)
        for component, vec in (("dominant_unit", dominant), ("remaining_units", source[8]-dominant)):
            out, _ = propagation(v, r, {8: vec})
            measure(f"B08_{component}", out)
        controls = [{"ids": plan["uniform"]}, *plan["controls"]]
        for name, control in zip(("same_size", "energy_1", "energy_2"), controls):
            vector = v.blocks[8].write(r[8]["a"], control["ids"])
            control_rms[name] = dict(full_rms=rms(vector), cls_rms=rms(vector[0]))
            x, _ = propagation(v, r, {8: vector})
            measure(f"B08_control_{name}", x)
            if name == "energy_1":
                scale = rms(source[8])/max(rms(vector), 1e-12)
                control_rms["norm_equalized_scale"] = scale
                x, _ = propagation(v, r, {8: scale * vector})
                measure("B08_control_exact_rms", x)
                per_token = np.linalg.norm(source[8], axis=-1) / np.maximum(np.linalg.norm(vector, axis=-1), 1e-12)
                matched = vector * per_token[:, None]
                norms_delta = np.max(np.abs(np.linalg.norm(matched, axis=1) - np.linalg.norm(source[8], axis=1)))
                assert norms_delta < 5e-5
                control_rms["token_scale_max"] = float(per_token.max())
                control_rms["token_norm_abs_error"] = float(norms_delta)
                x, _ = propagation(v, r, {8: matched})
                measure("B08_control_exact_token_norms", x)
    row = dict(**item, model=model, baseline=baseline, arms=arm, source_response=responses, direct=direct,
               early_repair=early,
               control_rms=control_rms, flow=flows, detailed_tokens=int(len(patches)),
               raw_precision="float32" if audit else "float16")
    if not audit:
        pieces = {k: v.astype(np.float16) if v.dtype.kind == "f" else v for k,v in pieces.items()}
    return row, pieces


def run(model, stage, limit):
    root = HERE / model
    root.mkdir(exist_ok=True)
    (root / "rows").mkdir(exist_ok=True)
    (root / "traces").mkdir(exist_ok=True)
    manifest = sample_manifest(HERE / "samples.json")
    if stage == "calibration" and (root / "plan.json").exists():
        return
    done = set(p.stem for p in (root / "rows").glob("*.json"))
    available = [r for r in manifest["test"] if str(r["id"]) not in done]
    if stage == "test" and not available:
        print(f"{model} all {len(done)} test images complete", flush=True)
        return
    started = time.monotonic()
    v = Visual(model)
    plan = calibration(v, model, manifest, root)
    if model == "self_DTD":
        plan = lock_dominant_unit(v, manifest, plan, root)
    if stage == "calibration":
        return
    audit = {r["id"] for r in manifest["test"] if r["cohort"] == "unused_reserve"}
    audit = sorted(audit, key=lambda n: (n * 131) % 1999)[:3]
    norms = {l: np.linalg.norm(v.blocks[l].w2, axis=0) for l in range(6,13)}
    for i, item in enumerate(available[:limit], 1):
        key = str(item["id"])
        row, matrices = evaluate(v, model, plan, item, item["id"] in audit, norms)
        save_npz(root / "traces" / (key+".npz"), **matrices)
        write_json(root / "rows" / (key+".json"), row)
        if i == 1 or i % 5 == 0 or i == len(available[:limit]):
            print(f"{model} images {len(done)+i}/200; segment {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--stage", choices=("calibration", "test"), default="test")
    parser.add_argument("--limit", type=int, default=200)
    config = parser.parse_args()
    run(config.model, config.stage, config.limit)
