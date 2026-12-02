"""Selected-edge CPU ablation, MLP restoration, QK/V factorial and residual compensation."""

import argparse
import csv
import time
import resource
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from capture import (V2, V3, V4, H, D, SEED, attn_parts, compose_attention, dataset_objects, finish,
                     input_image, load_json, load_visual, mlp_parts, prefix_embed, setup_threads, write_json)


TASK_MODELS = {"DTD": ("self_DTD", range(8, 12)), "MNIST": ("public_MNIST", range(5, 9))}


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, columns)
        writer.writeheader()
        writer.writerows(rows)


def candidates(groups, allowed):
    pool = [g for g in groups if g["stable"] and g["layer"] in allowed and g["layer"] < 12]
    key = lambda g: (-float(np.mean(g["bootstrap_jaccard"])), -g["size"], g["layer"], g["group"])
    ordered = sorted(pool, key=key)
    selected = []
    for g in ordered:
        if g["layer"] not in [s["layer"] for s in selected]:
            selected.append(g)
        if len(selected) == 2:
            break
    return selected


def fresh_samples(output, rows, datasets):
    old = load_json(V2 / "phase_b/phase_b_split_manifest.json")["tasks"]
    rng = np.random.default_rng(SEED + 202)
    result = {}
    for task, data in datasets.items():
        used = {r["id"] for r in rows if r["task"] == task}
        yy = np.asarray(data.targets)
        ids = np.array([i for i in old[task]["final_reserve_untouched"]["ids"] if i not in used], dtype=int)
        classes = rng.permutation(np.unique(yy[ids]))
        draws = []
        if task == "MNIST":
            for c in classes:
                draws.extend(rng.choice(ids[yy[ids] == c], 2, replace=False).tolist())
        else:
            for c in classes[:20]:
                draws.append(int(rng.choice(ids[yy[ids] == c])))
        target = [{"task": task, "id": i, "label": int(yy[i]), "cohort": "causal_fresh"}
                  for i in rng.permutation(draws).tolist()]
        discovery = [r for r in rows if r["task"] == task and r["cohort"] == "discovery"]
        chosen = [discovery[i] for i in rng.choice(len(discovery), 8, replace=False)]
        assert set(draws).isdisjoint(used)
        result[task] = dict(discovery=chosen, test=target, n_test_classes=len({r["label"] for r in target}))
    write_json(output / "causal_splits.json", result)
    return result


def group_output(b, a, ids):
    w = b.mlp.c_proj.weight.index_select(1, ids)
    return b.ls_2(F.linear(a.index_select(-1, ids), w))


def edit_ids(group):
    return torch.tensor(group["neurons"], dtype=torch.long)


def rms(x):
    return x.square().mean().sqrt().item()


def forward(v, h, first=1, removes=None, restores=None, head_edit=None, ref=None):
    removes = {} if removes is None else removes
    restores = {} if restores is None else restores
    trace = {}
    for layer in range(first, 13):
        b = v.transformer.resblocks[layer-1]
        h_in = h
        qkv, probs, vals, heads = attn_parts(b, h)
        if head_edit is not None and head_edit[0] == layer:
            j, mode = head_edit[1:]
            old = ref[layer]
            a = old["prob"][:, j] if mode in ("QK", "both") else probs[:, j]
            val = old["val"][:, j] if mode in ("V", "both") else vals[:, j]
            heads = heads.clone()
            heads[:, j] = a @ val
        attn = compose_attention(b, heads)
        mid = h + attn
        _, acts, r = mlp_parts(b, mid)
        if layer in removes:
            r = r - group_output(b, acts, removes[layer])
        if layer in restores:
            r = r + group_output(b, ref[layer]["a"] - acts, restores[layer])
        h = mid + r
        trace[layer] = dict(input=h_in, attn=attn, mid=mid, a=acts, mlp=r, out=h,
                            prob=probs, val=vals, head=heads)
    return finish(v,h)[0], trace


def treatment(v, ref, source, target=None, head=None):
    layer = source["layer"]
    ids = edit_ids(source)
    b = v.transformer.resblocks[layer-1]
    perturb = -group_output(b, ref[layer]["a"], ids)
    start = ref[layer]["out"] + perturb
    restores = {target["layer"]: edit_ids(target)} if target is not None else None
    z, trace = forward(v, start, layer + 1, restores=restores, head_edit=head, ref=ref)
    return z, trace, perturb


def projected_head(block, x, i):
    w = block.attn.out_proj.weight[:, i*(D//H):(i+1)*(D//H)]
    return block.ls_1(F.linear(x, w))


def head_terms(block, old, changed, i):
    p0, p1 = old["prob"][:, i], changed["prob"][:, i]
    v0, v1 = old["val"][:, i], changed["val"][:, i]
    route = projected_head(block, (p1-p0) @ v0, i)
    value = projected_head(block, p0 @ (v1-v0), i)
    both = projected_head(block, (p1-p0) @ (v1-v0), i)
    total = projected_head(block, changed["head"][:, i]-old["head"][:, i], i)
    error = (total-route-value-both).abs().max().item()
    assert error < 1e-4, error
    return rms(route), rms(value), rms(both), rms(total), error


def head_screen(v, before, changed, layer):
    w = v.transformer.resblocks[layer-1].attn.out_proj.weight
    fused = w.view(D, H, D//H).permute(1, 2, 0)
    # All heads and all targets, projected into the real residual write space.
    raw = (changed["head"] - before["head"])[0] @ fused
    return raw.square().mean((1,2)).sqrt().numpy()


def jvp_screen(v, ref, source, perturb, groups):
    layer0 = source["layer"]
    indices = [edit_ids(g) for g in groups]
    def summary(h):
        _, observed = forward(v, h, layer0+1)
        return torch.stack([observed[g["layer"]]["a"].index_select(-1, i).square().mean().add(1e-10).sqrt()
                            for i, g in zip(indices, groups)])
    if not groups:
        return []
    _, deriv = torch.func.jvp(summary, (ref[layer0]["out"],), (perturb,))
    assert torch.isfinite(deriv).all()
    return deriv.detach().numpy().tolist()


@torch.no_grad()
def choose_endpoints(v, ds, prep, source, downstream, discovery):
    estimates = {g["group"]: [] for g in downstream}
    search_h = {(l, j): [] for l in range(source["layer"]+1,13) for j in range(H)}
    first_jvp = None
    for k, sample in enumerate(discovery):
        x = input_image(ds, prep, sample)
        _, ref = forward(v, prefix_embed(v, x))
        _, ab, perturb = treatment(v, ref, source)
        if k == 0:
            first_jvp = jvp_screen(v, ref, source, perturb, downstream)
        for g in downstream:
            layer = g["layer"]
            b = v.transformer.resblocks[layer-1]
            old = ref[layer]["a"]
            now = ab[layer]["a"]
            ix = edit_ids(g)
            av = rms((now - old).index_select(-1, ix))
            wr = rms(group_output(b, now-old, ix))
            estimates[g["group"]].append((av,wr))
        for l in range(source["layer"]+1,13):
            hvals = head_screen(v, ref[l], ab[l], l)
            for j, value in enumerate(hvals):
                search_h[l,j].append(float(value))
    graph = []
    for g, js in zip(downstream, first_jvp):
        vals = np.array(estimates[g["group"]])
        graph.append(dict(source=source["group"], target=g["group"], target_layer=g["layer"],
                          activation_delta_rms=float(vals[:,0].mean()), write_delta_rms=float(vals[:,1].mean()),
                          diagnostic_jvp_activity_scalar_first_image=float(js), n=len(discovery)))
    if not downstream:
        target = None
    else:
        best = max(graph, key=lambda g: g["write_delta_rms"])
        target = next(g for g in downstream if g["group"] == best["target"])
    head_rows = [dict(source=source["group"], layer=l, head=j,
                      projected_output_delta_rms=float(np.mean(values)), n=len(values))
                 for (l,j),values in search_h.items()]
    head = max(head_rows, key=lambda r:r["projected_output_delta_rms"])
    return target, (head["layer"], head["head"]), graph, head_rows


def outcome(z, w, b, label):
    logits = F.normalize(z.float(), dim=0) @ w.T + b
    others = logits.clone()
    others[label] = -torch.inf
    return np.array([float(logits.argmax() == label),
                     F.cross_entropy(logits[None],torch.tensor([label])).item(),
                     (logits[label]-others.max()).item()])


def counter(stage_input, stage_change):
    x = stage_input.flatten()
    dx = stage_change.flatten()
    D2 = x.square().sum().item()
    amp = dx.square().sum().item()
    dot = (x*dx).sum().item()
    after = (x+dx).square().sum().item()
    closure = abs(after-(D2+amp+2*dot))/max(after,D2,amp,1e-10)
    assert closure < 2e-5, closure
    return D2/x.numel(), after/x.numel(), -dot/(D2+1e-12), closure


def paired_rows(baseline, other, rg, **kwargs):
    d = np.asarray(other) - np.asarray(baseline)
    sel = rg.integers(0,len(d),size=(1000,len(d)))
    lo, hi = np.quantile(d[sel].mean(axis=1),[.025,.975],axis=0)
    return [dict(**kwargs,metric=name,n=len(d),value=float(np.asarray(other)[:, i].mean()),
                 delta=float(d[:, i].mean()), ci95_low=float(lo[i]),ci95_high=float(hi[i]))
            for i,name in enumerate(("accuracy","cross_entropy","margin"))]


@torch.no_grad()
def interventions(output, model, task, ds, prep, sources, endpoints, splits, screen_graph, screen_heads):
    v, _ = load_visual(model)
    with np.load(V3 / "cache" / f"{task}.npz") as z:
        w = torch.tensor(z["text_w"])
        b = torch.tensor(z["text_b"])
    names = [s["group"] for s in sources]
    gen = np.random.default_rng(SEED + 55)
    randoms = {}
    for g in sources:
        pool = np.setdiff1d(np.arange(3072),g["neurons"])
        randoms[g["group"]] = dict(g, neurons=gen.choice(pool,g["size"],replace=False).tolist())
    raw, profiles, aterms, edge_checks = [], [], [], []
    outcomes = {name:{} for name in names}
    synergy = []
    for i, sample in enumerate(splits[task]["test"]):
        x = input_image(ds, prep, sample)
        z, ref = forward(v,prefix_embed(v,x))
        label = sample["label"]
        y0 = outcome(z,w,b,label)
        single = {}
        for source, (target, head) in zip(sources,endpoints):
            key = source["group"]
            l0 = source["layer"]
            z, changed, perturb = treatment(v,ref,source)
            arms = {"reference": y0, "ablation": outcome(z,w,b,label)}
            assert rms(perturb)>1e-12
            single[key]=arms["ablation"]
            zr, rand_trace, randp = treatment(v,ref,randoms[key])
            arms["random_same_size"] = outcome(zr,w,b,label)
            if target is not None:
                z, _, _ = treatment(v,ref,source,target=target)
                arms["restore_target_mlp"] = outcome(z,w,b,label)
                l1 = target["layer"]
                ids = edit_ids(target)
                block = v.transformer.resblocks[l1-1]
                for arm, trail in (("ablation", changed), ("random_same_size", rand_trace)):
                    diff = trail[l1]["a"] - ref[l1]["a"]
                    edge_checks.append(dict(model=model,task=task,source=key,target=target["group"],
                        arm=arm,id=sample["id"], activation_delta_rms=rms(diff.index_select(-1,ids)),
                        write_delta_rms=rms(group_output(block,diff,ids))))
            del rand_trace
            for mode in ("QK","V","both"):
                z, _, _ = treatment(v,ref,source,head=(*head, mode))
                arms["restore_head_"+mode] = outcome(z,w,b,label)
            for arm, value in arms.items():
                outcomes[key].setdefault(arm,[]).append(value)
                raw.append(dict(model=model,task=task,source=key,arm=arm,id=sample["id"],label=label,
                                accuracy=float(value[0]),cross_entropy=value[1],margin=value[2],
                                source_delta_rms=rms(randp) if arm=="random_same_size" else (
                                    0. if arm=="reference" else rms(perturb))))
            for l, record in changed.items():
                old = ref[l]
                for stage,incoming,response in [("attention","input","attn"),("mlp","mid","mlp")]:
                    a1,a2,R,err = counter(record[incoming]-old[incoming],record[response]-old[response])
                    profiles.append(dict(model=model,task=task,source=key,id=sample["id"],layer=l,module=stage,
                                         incoming_mse=a1,outgoing_mse=a2,compensation=R,energy_error=err))
            l,j = head
            ea,ev,ei,et,err = head_terms(v.transformer.resblocks[l-1],ref[l],changed[l],j)
            aterms.append(dict(model=model,task=task,source=key,id=sample["id"],layer=l,head=j,
                               route_rms=ea,value_rms=ev,interaction_rms=ei,total_rms=et,closure_max_abs=err))
        if len(sources)==2:
            z,_=forward(v,prefix_embed(v,x),removes={g["layer"]:edit_ids(g) for g in sources})
            row = outcome(z,w,b,label)-single[names[0]]-single[names[1]]+y0
            synergy.append(row)
        if (i+1)%5==0:
            print("causal test",model,i+1,"/",len(splits[task]["test"]),flush=True)
    summary=[]
    for source,(target,head) in zip(sources,endpoints):
        key=source["group"]
        obs=outcomes[key]
        common=dict(model=model,task=task,source=key,source_layer=source["layer"],
                    target=target["group"] if target else "", head_layer=head[0],head=head[1])
        summary.extend(paired_rows(obs["reference"],obs["ablation"],gen,contrast="ablation_vs_ref",**common))
        summary.extend(paired_rows(obs["random_same_size"],obs["ablation"],gen,contrast="ablation_vs_random",**common))
        for arm in ("restore_target_mlp","restore_head_QK","restore_head_V","restore_head_both"):
            if arm in obs:
                summary.extend(paired_rows(obs["ablation"],obs[arm],gen,contrast=arm+"_vs_ablation",**common))
        score={r["contrast"]:r for r in summary if r["source"]==key and r["metric"]=="margin"}
        base=score["ablation_vs_ref"]
        recovered=score.get("restore_target_mlp_vs_ablation")
        proof=bool(base["ci95_high"]<0 and recovered and recovered["ci95_low"]>0)
        common["classification_mlp_mediation_gate"]=proof
        for r in summary:
            if r["source"]==key:
                r["classification_mlp_mediation_gate"]=proof
    if synergy:
        null=np.zeros_like(synergy)
        summary.extend(paired_rows(null,synergy,gen,model=model,task=task,source=" + ".join(names),
                                  contrast="source_joint_minus_sum"))
    sub=output/"causal"/model
    sub.mkdir(parents=True,exist_ok=True)
    for file,data in (("interventions.csv",summary),("intervention_samples.csv",raw),
                      ("residual_compensation.csv",profiles),("qkv_decomposition.csv",aterms),
                      ("mlp_edge_screen.csv",screen_graph),("head_screen.csv",screen_heads),
                      ("matched_edge_samples.csv",edge_checks)):
        write_csv(sub/file,data)


def light_trace(v, x, sites):
    h = prefix_embed(v, x)
    trace = {}
    for i,b in enumerate(v.transformer.resblocks,1):
        if i in sites:
            h = h + b.ls_1(b.attention(b.ln_1(h)))
            _, a, r = mlp_parts(b,h)
            h = h+r
            trace[i] = (a,h)
        else:
            h = b(h)
    return finish(v,h)[0],trace


def light_ablate(v, trace, source):
    l=source["layer"]
    acts,h=trace[l]
    b=v.transformer.resblocks[l-1]
    h=h-group_output(b,acts,edit_ids(source))
    for k in range(l,12):
        h=v.transformer.resblocks[k](h)
    return finish(v,h)[0]


@torch.inference_mode()
def readout_transfer(output, source_sets, ds, prep, splits, measure_model, reuse_native=False):
    """Apply the same indexed perturbations with both task readouts."""
    result = []
    heads = {}
    for task in TASK_MODELS:
        with np.load(V3 / "cache" / f"{task}.npz") as z:
            heads[task] = (torch.tensor(z["text_w"]), torch.tensor(z["text_b"]))
    subsets = {name: [(name, s) for s in groups] for name, groups in source_sets.items()}
    subsets["base"] = [(name, s) for name, groups in source_sets.items() for s in groups]
    for model, specifications in subsets.items():
        if model != measure_model or not specifications:
            continue
        v, _ = load_visual(model)
        print("loaded CPU visual",model,flush=True)
        sites={s["layer"] for _,s in specifications}
        for task, (w, b) in heads.items():
            if reuse_native and TASK_MODELS[task][0]==model:
                n=output/"causal"/model/"interventions.csv"
                with n.open() as f:
                    for row in csv.DictReader(f):
                        if row["contrast"]=="ablation_vs_ref":
                            result.append({k:row[k] for k in ("task","model","source","contrast",
                                                            "metric","n","value","delta","ci95_low","ci95_high")} |
                                          {"group_source_model":model})
                print("reused exact same-task ablation",model,task,flush=True)
                continue
            references = []
            treated = {(name,s["group"]): [] for name, s in specifications}
            for item in splits[task]["test"]:
                x = input_image(ds, prep, item)
                z0, trace = light_trace(v,x,sites)
                references.append(outcome(z0,w,b,item["label"]))
                for source_model, source in specifications:
                    z = light_ablate(v,trace,source)
                    treated[source_model,source["group"]].append(outcome(z,w,b,item["label"]))
                if len(references)%5==0:
                    print("readout progress",model,task,len(references),flush=True)
            gen = np.random.default_rng(SEED+87)
            for (origin, name), samples in treated.items():
                result.extend(paired_rows(references, samples, gen, task=task, model=model,
                                          group_source_model=origin, source=name, contrast="ablation_vs_ref"))
            print("task readout", model, task, len(references), flush=True)
        del v
    write_csv(output/f"readout_part_{measure_model}.csv", result)


def reconstruct_sources(output):
    choices=[]
    source_sets={}
    for task,(model,allowed) in TASK_MODELS.items():
        groups={g["group"]:g for g in load_json(output/"groups"/model/"groups.json") if g["stable"]}
        path=output/"causal"/model/"interventions.csv"
        if not path.exists():
            assert not candidates(list(groups.values()),allowed)
            choices.append(dict(model=model,task=task,status="no_stable_source_in_range"))
            continue
        with path.open() as f:
            rows=[r for r in csv.DictReader(f) if r["metric"]=="margin" and r["contrast"]=="ablation_vs_ref"]
        names=[r["source"] for r in rows]
        targets=[r["target"] or None for r in rows]
        sites=[[int(r["head_layer"]),int(r["head"])] for r in rows]
        assert names==[g["group"] for g in candidates(list(groups.values()),allowed)]
        source_sets[model]=[groups[g] for g in names]
        choices.append(dict(model=model,task=task,status="completed",sources=names,targets=targets,heads=sites))
    return choices,source_sets


def finalize(output):
    choices,_=reconstruct_sources(output)
    joined=[]
    missing_transfer=[]
    for model in ("base","self_DTD","public_MNIST"):
        part=output/f"readout_part_{model}.csv"
        if part.exists():
            with part.open() as f:
                joined.extend(csv.DictReader(f))
        elif model=="public_MNIST":
            missing_transfer.append(dict(model=model,task="DTD",reason="Checkpointed replay repeatedly exited 137"))
            with (output/"causal"/model/"interventions.csv").open() as f:
                for row in csv.DictReader(f):
                    if row["contrast"]=="ablation_vs_ref":
                        native={key:row[key] for key in joined[0] if key!="group_source_model"}
                        joined.append(native | {"group_source_model":model})
        else:
            raise FileNotFoundError(part)
    write_csv(output/"task_readout_transfer.csv",joined)
    write_json(output/"causal_summary.json",dict(entries=choices,missing_transfer=missing_transfer,
               memory_strategy="Targeted recovery tables produced by original run. Cross-task replay uses "
                               "separate processes. Public expert replay checkpoints one block at a time."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=V4/"run")
    p.add_argument("--phase",choices=["interventions","transfer","finalize"],default="interventions")
    p.add_argument("--model",choices=["base","self_DTD","public_MNIST"])
    p.add_argument("--reuse-native",action="store_true")
    args=p.parse_args()
    if args.phase=="finalize":
        finalize(args.output)
        return
    setup_threads()
    ds,prep=dataset_objects()
    manifest=load_json(args.output/"samples.json")
    splits=fresh_samples(args.output,manifest["rows"],ds)
    if args.phase=="transfer":
        if args.model is None:
            p.error("--phase transfer requires --model")
        _,sources=reconstruct_sources(args.output)
        readout_transfer(args.output,sources,ds,prep,splits,args.model,args.reuse_native)
        return
    start=time.monotonic()
    choices=[]
    for task,(model,allowed) in TASK_MODELS.items():
        groups=[g for g in load_json(args.output/"groups"/model/"groups.json") if g["stable"]]
        sources=candidates(groups,allowed)
        if not sources:
            choices.append(dict(model=model,task=task,status="no_stable_source_in_range"))
            continue
        v,_=load_visual(model)
        endpoint=[]; graph=[]; heads=[]
        for source in sources:
            tail=[g for g in groups if g["layer"]>source["layer"]]
            target,head,edges,head_rows=choose_endpoints(v,ds,prep,source,tail,splits[task]["discovery"])
            endpoint.append((target,head))
            graph.extend(edges)
            heads.extend(head_rows)
        del v
        interventions(args.output,model,task,ds,prep,sources,endpoint,splits,graph,heads)
        choices.append(dict(model=model,task=task,status="completed",sources=[g["group"] for g in sources],
                            targets=[g["group"] if g else None for g,h in endpoint],heads=[list(h) for g,h in endpoint]))
    write_json(args.output/"causal_interventions_summary.json",dict(entries=choices,elapsed_s=time.monotonic()-start,
               process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


if __name__=="__main__":
    main()
