"""Phase C branch-local residual write edits and matched propagated edits."""

import argparse
from pathlib import Path

import numpy as np

from cplus_model import PREVIOUS, Visual, quickgelu, read_json, save_npz, write_json


NODES = [(4, "residual"), *((l, branch) for l in range(5, 13) for branch in ("attention", "mlp"))]
MODELS = ("base", "self_DTD")
ANCHOR = ((5, "mlp"), (7, "mlp"))
MAIN_SENDERS = {(5, "attention"), (5, "mlp"), (8, "attention"), (8, "mlp")}
DOSE = .5
REFERENCE_ATOL = 3e-5
REFERENCE_RTOL = 1e-4
REFERENCE_MAX_ABS = 1e-4


def name(node):
    return f"B{node[0]:02}_{node[1]}"


def mag(a):
    return float(np.linalg.norm(a.ravel()) / np.sqrt(a.size))


def reference_error(observed, expected):
    delta = np.abs(observed - expected)
    maximum = float(delta.max())
    scaled = float((delta / (REFERENCE_ATOL + REFERENCE_RTOL * np.abs(expected))).max())
    assert np.isfinite(maximum) and scaled <= 1 and maximum < REFERENCE_MAX_ABS, (maximum, scaled)
    return maximum, scaled


def mlp(block, mid):
    h = block.layernorm(mid, "ln_2")
    s = h @ block.w1.T + block.b1
    a = quickgelu(s)
    return dict(h=h, s=s, a=a, write=a @ block.w2.T + block.b2)


def operation(v, node, incoming):
    layer, branch = node
    b = v.blocks[layer]
    if branch == "attention":
        return {"write": b.project_attention(incoming)}
    return mlp(b, incoming)


def baseline_nodes(trace):
    z = trace[4]["out"]
    states = {NODES[0]: dict(write=z, out=z)}
    for l in range(5, 13):
        t = trace[l]
        mid = t["x"] + t["attn"]
        states[l, "attention"] = dict(write=t["attn"], incoming=t["x"], out=mid)
        states[l, "mlp"] = dict(write=t["m"], incoming=mid, out=t["out"], h=t["h"], s=t["s"], a=t["a"])
    return states


def from_node(v, source, edited):
    x = edited
    stages = {}
    for target in NODES[NODES.index(source) + 1:]:
        b = operation(v, target, x)
        b["incoming"] = x
        x = x + b["write"]
        stages[target] = b
    return stages, x


def receiver(v, states, source, target, dose):
    earlier = states[source]["write"]
    return operation(v, target, states[target]["incoming"] - dose * earlier)


def source_replay(v, states, source, dose):
    return from_node(v, source, states[source]["out"] - dose * states[source]["write"])


def norm_summary(delta):
    return dict(cls=mag(delta[0]), patch=mag(delta[1:]),
                patch_pos=float(np.maximum(delta[1:], 0).mean()),
                patch_neg=float(np.minimum(delta[1:], 0).mean()))


def signal_summary(ref, changed):
    return {field:norm_summary(changed[field]-ref[field]) for field in ("s","a","write") if field in changed}


def profile(ref, changed, target, store, key):
    # retain signed neuron responses separately for CLS and patches, with sign occupancy
    if target[1] != "mlp":
        return
    for field in ("s", "a"):
        d = changed[field] - ref[field]
        store[f"{key}__{field}"] = np.stack([d[0], d[1:].mean(0), np.abs(d[1:]).mean(0),
                                             (d[1:] > 0).mean(0)], axis=0).astype(np.float32)


def edge_closure(v, target, clean, mod):
    b = v.blocks[target[0]]
    sd, ad, md = (mod[k]-clean[k] for k in ("s","a","write"))
    h = mod["h"] - clean["h"]
    sd_rebuilt = h @ b.w1.T
    ad_rebuilt = quickgelu(clean["s"] + sd) - clean["a"]
    md_rebuilt = ad @ b.w2.T
    checks = dict(preactivation=float(np.max(np.abs(sd-sd_rebuilt))),
                  activation=float(np.max(np.abs(ad-ad_rebuilt))),
                  write=float(np.max(np.abs(md-md_rebuilt))))
    assert max(checks.values()) < 4e-4, checks
    return checks


def raw_anchor(v, states, item, store):
    src, dest = ANCHOR
    clean = states[dest]
    label = item["label"]
    y = v.metrics(states[NODES[-1]]["out"], label)
    table = []
    for dose in (0.,.25,.5,1.):
        d = receiver(v, states, src, dest, dose)
        propagated, output = source_replay(v, states, src, dose)
        p = propagated[dest]
        _, direct_out = from_node(v, dest, clean["out"] + (d["write"]-clean["write"]))
        checks = {k:edge_closure(v, dest, clean, a) for k,a in (("direct",d),("propagated",p))}
        d_y = v.metrics(direct_out, label)
        p_y = v.metrics(output, label)
        if dose == 0.:
            assert max(abs(d_y[k]-y[k]) for k in y) < 5e-5
            assert max(abs(p_y[k]-y[k]) for k in y) < 5e-5
            assert max(checks["direct"].values()) < 2e-5
            assert np.allclose(d["write"], clean["write"], atol=2e-5)
        key=f"anchor_{dose:g}"
        if dose in (.5, 1.):
            store[key+"__source_write"] = states[src]["write"]
            store[key+"__receiver_u"] = clean["incoming"]
            for mode, state in (("clean",clean),("direct",d),("propagated",p)):
                for field in ("h","s","a","write"):
                    store[f"{key}__{mode}__{field}"] = state[field]
        table.append(dict(dose=dose, baseline=y, receiver_patch_then_replay=d_y, propagated=p_y,
                          direct_read=signal_summary(clean,d), total_read=signal_summary(clean,p),
                          closure=checks))
    return table


def structural_closure(v, states):
    base = states[NODES[0]]["out"]
    cumulative = base.astype(np.float64)
    audit = {"residual_additive":0., "mlp_additive":0.,"restored_embedding":0.}
    for node in NODES[1:]:
        t = states[node]
        cumulative += t["write"]
        audit["residual_additive"] = max(audit["residual_additive"], float(np.max(np.abs(t["out"] - cumulative))))
        if node[1] == "mlp":
            b = v.blocks[node[0]]
            # Split the 3,072 neuron outputs across all tokens and add the original bias exactly once.
            panels = [b.write(t["a"],np.arange(j,j+384)).astype(np.float64) for j in range(0,3072,384)]
            rebuilt = sum(panels,b.b2.astype(np.float64))
            audit["mlp_additive"] = max(audit["mlp_additive"],float(np.max(np.abs(rebuilt-t["write"]))))
    expected = v.embed(states[NODES[-1]]["out"])
    for site in ((5,"attention"),(5,"mlp"),(7,"mlp"),(12,"mlp")):
        t = states[site]
        _, fitted = from_node(v, site, (t["out"] - .5*t["write"]) + .5*t["write"])
        audit["restored_embedding"] = max(audit["restored_embedding"],float(np.max(np.abs(v.embed(fitted) - expected))))
    assert audit["residual_additive"] < 4e-4 and audit["mlp_additive"] < 4e-4 and audit["restored_embedding"] < 3e-5, audit
    return audit


def compare(v, model, item, phase, folder, official):
    tr = v.baseline(item)
    states = baseline_nodes(tr)
    expected = official[item["cache_index"]]
    err, scaled = reference_error(v.embed(tr[12]["out"]), expected)
    matrix = []
    profiles, full = {}, {}
    for index, src in enumerate(NODES[:-1]):
        p = source_replay(v, states, src, DOSE)[0] if phase == "smoke" or src in MAIN_SENDERS else {}
        removed = norm_summary(DOSE * states[src]["write"])
        for dest in NODES[index+1:]:
            clean = states[dest]
            direct = receiver(v, states, src, dest, DOSE)
            key = name(src)+"__to__"+name(dest)
            profile(clean,direct,dest,profiles,key+"__direct")
            entry = dict(source=name(src), receiver=name(dest), removed=removed, direct=signal_summary(clean,direct))
            if dest in p:
                profile(clean,p[dest],dest,profiles,key+"__propagated")
                entry["propagated"] = signal_summary(clean,p[dest])
                entry["direct_minus_total_write"] = norm_summary(direct["write"]-p[dest]["write"])
            matrix.append(entry)
    audit = structural_closure(v, states) if phase == "smoke" else {}
    anchor = raw_anchor(v,states,item,full)
    if phase == "smoke":
        save_npz(folder / f"{item['id']}_anchor_full.npz", **full)
    save_npz(folder / f"{item['id']}_signed_profiles.npz", **profiles)
    write_json(folder / f"{item['id']}.json",dict(model=model, sample=item, pretrained_reference_error=err,
               pretrained_reference_scaled_error=scaled,
               audit=audit, edges=matrix, anchor=anchor, graph_direction="source write to later receiver branch",
               probe_dose=DOSE, whole_module_writes_include_bias=True))


def sample_lists():
    m=read_json(PREVIOUS/"samples.json")["rows"]
    cohorts={p:[r for r in m if r["task"]=="DTD" and r["cohort"]==p] for p in ("discovery","confirmation")}
    # Reserve two audit images from the later graph estimation.
    smoke=[cohorts[p].pop(0) for p in cohorts]
    return dict(cohorts,smoke=smoke)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--phase",choices=("smoke","discovery","confirmation"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    records=sample_lists()[args.phase]
    folder=args.output/args.model/args.phase
    folder.mkdir(parents=True,exist_ok=True)
    todo=[r for r in records if not (folder / f"{r['id']}.json").exists()]
    if args.limit is not None:
        todo=todo[:args.limit]
    if not todo:
        return
    v=Visual(args.model)
    official=np.load(PREVIOUS/args.model/"output.npy",mmap_mode="r")
    for j,r in enumerate(todo):
        compare(v,args.model,r,args.phase,folder,official)
        print(f"{args.model} {args.phase} {j+1}/{len(todo)} id {r['id']}: 136 edge tests",flush=True)


if __name__=="__main__":
    main()
