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
    assert all(len(r["edges"]) == 136 and r["pretrained_reference_error"] < 3e-5 for r in rows)
    return {r["sample"]["id"]:r for r in rows}


def interval(values, draws):
    x = np.asarray(values)
    lo, hi = np.quantile(x[draws].mean(axis=1), [.025,.975])
    return dict(mean=float(x.mean()), ci95=[float(lo),float(hi)], n=len(x))


def rank_overlap(x, y):
    a, b = (np.argsort(np.argsort(z, kind="stable"),kind="stable") for z in (x,y))
    return float(np.corrcoef(a,b)[0,1])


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
        rng=np.random.default_rng(20261203)
        picks = rng.integers(0,len(ids),(3000,len(ids)))
        edge_names = [(e["source"],e["receiver"]) for e in one[ids[0]]["edges"]]
        assert all([(e["source"],e["receiver"]) for e in r["edges"]]==edge_names
                   for model in (one,two) for r in model.values())
        edges = []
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
                    propagated[k]=dict(total_ratio=interval(tot/perturbation,picks),
                        write_gap_ratio=interval(np.array([e["direct_minus_total_write"]["patch"] for e in arr])/perturbation,picks))
            edges.append(dict(source=src, receiver=dest,
                              base_direct=interval(values[0],picks), dtd_direct=interval(values[1],picks),
                              paired_dtd_minus_base=interval(values[1]-values[0],picks),
                              base_propagated=propagated[0], dtd_propagated=propagated[1]))
        cold["edges"][phase]=edges
        cold["anchor"][phase]={}
        for model, data in zip(MODELS,(one,two)):
            here=[]
            for j,dose in enumerate((0.,.25,.5,1.)):
                r=[data[i]["anchor"][j] for i in ids]
                result={}
                for condition in ("receiver_patch_then_replay","propagated"):
                    result[condition+"_delta_margin"] = interval(
                        [n[condition]["margin"]-n["baseline"]["margin"] for n in r],picks)
                for val in ("direct_read","total_read"):
                    result[val+"_preact_patch_rms"]=interval([n[val]["s"]["patch"] for n in r],picks)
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
