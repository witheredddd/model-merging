"""Summarize paired receiver-path sweeps with separate discovery and confirmation."""

import argparse
import json
from pathlib import Path

import numpy as np


MODELS = ("base", "self_DTD")
PHASES = ("discovery", "confirmation")


def load_rows(root, model, phase):
    folder = root / model / phase
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    assert all(len(r["edges"]) == 136 and (
        r["pretrained_reference_error"] < 3e-5 if "pretrained_reference_scaled_error" not in r else
        r["pretrained_reference_error"] < 1e-4 and r["pretrained_reference_scaled_error"] <= 1) for r in rows)
    return {r["sample"]["id"]:r for r in rows}


def interval(values, draws, stratified=None):
    x = np.asarray(values)
    lo, hi = np.quantile(x[draws].mean(axis=1), [.025,.975])
    out = dict(mean=float(x.mean()), ci95=[float(lo),float(hi)], n=len(x))
    if stratified is not None:
        out["ci95_stratified"] = np.quantile(x[stratified].mean(axis=1), [.025,.975]).tolist()
    return out


def rank_overlap(x, y):
    def midranks(z):
        _, lookup, sizes = np.unique(z, return_inverse=True, return_counts=True)
        return (np.cumsum(sizes) - (sizes + 1) / 2)[lookup]
    a, b = midranks(x), midranks(y)
    return float(np.corrcoef(a,b)[0,1]) if a.std() and b.std() else None


def resample(labels):
    rg = np.random.default_rng(20261203)
    labels = np.asarray(labels)
    pools = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    return (rg.integers(0,len(labels),(3000,len(labels))),
            np.concatenate([rg.choice(pool,(3000,len(pool)),replace=True) for pool in pools],axis=1))


def path_statistics(arr, measure):
    out = {}
    for token in ("cls","patch"):
        def get(phase,field):
            return np.asarray([e[phase][field][token] for e in arr])

        perturbation = np.asarray([e["removed"][token] for e in arr])
        write = get("direct","write")
        block = dict(source_rms=measure(perturbation), write_rms=measure(write),
                     normalized_write=measure(write / perturbation.clip(1e-9)),
                     denominator_below_1e_6=int(np.sum(perturbation < 1e-6)))
        if "s" in arr[0]["direct"]:
            s, a = get("direct","s"), get("direct","a")
            block.update(preactivation_rms=measure(s), activation_rms=measure(a),
                         nonlinear_gain=measure(a / s.clip(1e-9)), write_gain=measure(write / a.clip(1e-9)))
        if "propagated" in arr[0]:
            total = get("propagated","write")
            gap = np.asarray([e["direct_minus_total_write"][token] for e in arr])
            block.update(total_write_rms=measure(total), total_ratio=measure(total / perturbation.clip(1e-9)),
                         write_gap_ratio=measure(gap / perturbation.clip(1e-9)))
        out[token] = block
    return out


def simultaneous_family(discovery, confirmation, raw, draws):
    nominated = sorted(range(len(discovery)), key=lambda i: -abs(discovery[i]["paired_dtd_minus_base"]["mean"]))[:8]
    matrix = np.stack([raw[j] for j in nominated],axis=1)
    means = matrix.mean(axis=0)
    sampled = matrix[draws].mean(axis=1)
    scales = sampled.std(axis=0,ddof=1)
    pivot = (sampled-means) / np.maximum(scales,1e-15)
    cutoff = float(np.quantile(np.abs(pivot).max(axis=1),.95))
    return [dict(source=confirmation[j]["source"], receiver=confirmation[j]["receiver"],
                 mean=float(means[k]), simultaneous_ci95=[float(means[k]-cutoff*scales[k]),float(means[k]+cutoff*scales[k])])
            for k,j in enumerate(nominated)]


def summarize(root, expected):
    transfers = {}
    audits = {m:list(load_rows(root,m,"smoke").values()) for m in MODELS}
    assert all(len(r)==2 for r in audits.values())
    cold = {"samples":{}, "closure":{}, "edges":{}, "anchor":{}}
    for model, rows in audits.items():
        keys = [r["audit"] for r in rows]
        cold["closure"][model] = {k:max(q[k] for q in keys) for k in keys[0]}
        cold["closure"][model]["native_reference"] = max(r["pretrained_reference_error"] for r in rows)
    for phase in PHASES:
        one, two = [load_rows(root,m,phase) for m in MODELS]
        ids=sorted(one)
        assert set(ids)==set(two) and len(ids)==expected
        cold["samples"][phase] = dict(ids=ids, n=len(ids), classes=len({one[i]["sample"]["label"] for i in ids}))
        cold["samples"][phase]["max_embedding_reference_error"] = {
            m:max(r["pretrained_reference_error"] for r in data.values()) for m,data in zip(MODELS,(one,two))}
        picks, stratified = resample([one[i]["sample"]["label"] for i in ids])
        measure = lambda x: interval(x,picks,stratified)
        edge_names = [(e["source"],e["receiver"]) for e in one[ids[0]]["edges"]]
        assert all([(e["source"],e["receiver"]) for e in r["edges"]]==edge_names
                   for model in (one,two) for r in model.values())
        edges, raw_diff = [], []
        for j,(src,dest) in enumerate(edge_names):
            a,b = [[rows[i]["edges"][j] for i in ids] for rows in (one,two)]
            values, propagated = [], [None,None]
            for k, arr in enumerate((a,b)):
                raw = np.array([e["direct"]["write"]["patch"] for e in arr])
                perturbation=np.array([e["removed"]["patch"] for e in arr])
                ratio=raw/perturbation.clip(1e-9)
                values.append(ratio)
                if "propagated" in arr[0]:
                    tot=np.array([e["propagated"]["write"]["patch"] for e in arr])
                    propagated[k]=dict(total_ratio=measure(tot/perturbation.clip(1e-9)),
                        write_gap_ratio=measure(np.array([e["direct_minus_total_write"]["patch"] for e in arr])/perturbation.clip(1e-9)))
            raw_diff.append(values[1]-values[0])
            edges.append(dict(source=src, receiver=dest,
                              base_direct=measure(values[0]), dtd_direct=measure(values[1]),
                              paired_dtd_minus_base=measure(values[1]-values[0]),
                              base_propagated=propagated[0], dtd_propagated=propagated[1],
                              stages={model:path_statistics(data,measure) for model,data in zip(MODELS,(a,b))}))
        cold["edges"][phase]=edges
        if phase=="confirmation":
            cold["discovery_selected_confirmation_family"] = simultaneous_family(
                cold["edges"]["discovery"],edges,raw_diff,stratified)
        cold["anchor"][phase]={}
        for model, data in zip(MODELS,(one,two)):
            here=[]
            for j,dose in enumerate((0.,.25,.5,1.)):
                r=[data[i]["anchor"][j] for i in ids]
                result={}
                for condition in ("receiver_patch_then_replay","propagated"):
                    result[condition+"_delta_margin"] = measure(
                        [n[condition]["margin"]-n["baseline"]["margin"] for n in r])
                for val in ("direct_read","total_read"):
                    result[val+"_preact_patch_rms"]=measure([n[val]["s"]["patch"] for n in r])
                here.append(dict(dose=dose, **result))
            cold["anchor"][phase][model]=here
    assert set(cold["samples"]["discovery"]["ids"]).isdisjoint(cold["samples"]["confirmation"]["ids"])
    for c in ("base_direct","dtd_direct","paired_dtd_minus_base"):
        ds, rs = [[r[c]["mean"] for r in cold["edges"][p]] for p in PHASES]
        transfers[c] = rank_overlap(ds,rs)
    cold["edge_rank_correlation"]=transfers
    return cold


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("expected_per_split",type=int)
    args=p.parse_args()
    metrics=summarize(args.root,args.expected_per_split)
    path=args.root/"summary.json"
    path.write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print(metrics["samples"])
    print(metrics["closure"])
    print(metrics["edge_rank_correlation"])
