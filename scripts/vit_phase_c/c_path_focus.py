"""Confirm representative path readouts and decompose selected Attention receivers."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from c_path import ANCHOR, DOSE, MODELS, baseline_nodes, from_node, norm_summary, operation, reference_error, sample_lists, source_replay
from c_path_summary import interval, resample
from cplus_model import PREVIOUS, Visual, read_json, save_npz, write_json


def node(key):
    layer, kind = key.split("_",1)
    return int(layer[1:]), kind


def select(root):
    path = root/"focus_plan.json"
    if path.exists():
        return read_json(path)
    core = read_json(root/"summary.json")
    paths = core["edges"]["discovery"]
    groups = {"early":range(5,8), "middle":range(8,11), "late":range(11,13)}
    candidates=[]
    def score(e):
        a, b = (e["stages"][m]["patch"]["write_rms"]["mean"] for m in MODELS)
        return np.sqrt(a*b)
    for stage, depths in groups.items():
        for kind in ("mlp","attention"):
            relevant = [e for e in paths if node(e["receiver"])[0] in depths and node(e["receiver"])[1]==kind
                        and (node(e["source"]),node(e["receiver"])) != ANCHOR]
            e = max(relevant,key=score)
            candidates.append(dict(stage=stage, source=e["source"], receiver=e["receiver"],
                                   discovery_score=float(score(e))))
    plan=dict(dose=DOSE, seed=20261207, candidates=candidates, calibration_ids=core["samples"]["discovery"]["ids"],
        confirmation_ids=core["samples"]["confirmation"]["ids"],
        rule="Top Discovery geometric mean of absolute Patch write RMS within each receiver depth band and branch type. "
             "The B5 MLP to B7 MLP anchor is already evaluated and omitted.")
    write_json(path,plan)
    return plan


def attention_parts(b, x):
    p = b.p
    projection = b.layernorm(x,"ln_1") @ p["attn.in_proj_weight"].T + p["attn.in_proj_bias"]
    q,k,v = projection.reshape(197,3,12,64).transpose(1,2,0,3)
    prob=(q*.125) @ k.transpose(0,2,1)
    prob -= prob.max(axis=-1,keepdims=True)
    np.exp(prob,out=prob)
    prob /= prob.sum(axis=-1,keepdims=True)
    return q,k,v,prob


def attention_effects(b, initial, revised, expected):
    q0,k0,v0,p0 = attention_parts(b,initial)
    q1,k1,v1,p1 = attention_parts(b,revised)
    dv,dp = v1-v0,p1-p0
    target = b.p["attn.out_proj.weight"]
    heads = []
    total=np.zeros_like(expected)
    errors=[]
    for j in range(12):
        ov = target[:, j*64:(j+1)*64].T
        route, content, interaction = ((dp[j]@v0[j])@ov,(p0[j]@dv[j])@ov,(dp[j]@dv[j])@ov)
        actual = ((p1[j]@v1[j])-(p0[j]@v0[j]))@ov
        err=float(np.abs(actual-(route+content+interaction)).max())
        total+=actual
        errors.append(err)
        heads.append(dict(head=j,q=norm_summary(q1[j]-q0[j]),k=norm_summary(k1[j]-k0[j]),v=norm_summary(dv[j]),
                          routing_tv_cls=float(.5*np.abs(dp[j,0]).sum()),
                          routing_tv_patch=float(.5*np.abs(dp[j,1:]).sum(axis=-1).mean()),
                          route=norm_summary(route), content=norm_summary(content), interaction=norm_summary(interaction),
                          total=norm_summary(actual)))
    closure={"head_factorial":max(errors),"all_heads":float(np.abs(total-expected).max())}
    assert max(closure.values())<4e-4, closure
    return dict(heads=heads,closure=closure)


def mlp_gains(clean, edit):
    records={k:norm_summary(edit[k]-clean[k]) for k in ("h","s","a","write")}
    for token in ("cls","patch"):
        h,s,a,m=(records[k][token] for k in ("h","s","a","write"))
        for key,value in (("read",s/max(h,1e-9)),("nonlinear",a/max(s,1e-9)),("write_gain",m/max(a,1e-9))):
            records.setdefault(key,{})[token]=value
    return records


def evaluate(v, item, plan, folder, model, reference):
    baseline=baseline_nodes(v.baseline(item))
    tail=baseline[12,"mlp"]["out"]
    reference_error(v.embed(tail),reference[item["cache_index"]])
    label=item["label"]
    controls=np.random.default_rng(plan["seed"]).choice(np.array([-1.,1.],dtype=np.float32),(len(plan["candidates"]),768))
    terminals={}
    rows=[]
    for index,path in enumerate(plan["candidates"]):
        src,dest=(node(path[key]) for key in ("source","receiver"))
        clean=baseline[dest]
        write=baseline[src]["write"]
        input_=clean["incoming"]-DOSE*write
        edited=operation(v,dest,input_)
        sham=operation(v,dest,clean["incoming"]-DOSE*(write*controls[index]))
        delta=edited["write"]-clean["write"]
        _,patched=from_node(v,dest,clean["out"]+delta)
        _,sham_out=from_node(v,dest,clean["out"]+(sham["write"]-clean["write"]))
        if src not in terminals:
            terminals[src]=source_replay(v,baseline,src,DOSE)[1]
        activity=(mlp_gains(clean,edited) if dest[1]=="mlp" else
                  attention_effects(v.blocks[dest[0]],clean["incoming"],input_,delta))
        rows.append(dict(source=path["source"],receiver=path["receiver"],
                         path_patch=v.metrics(patched,label), direction_control=v.metrics(sham_out,label),
                         total_source_replay=v.metrics(terminals[src],label), activity=activity))
    a,b=ANCHOR
    save_npz(folder/f"{item['id']}_anchor_factorial.npz",
             source_write=baseline[a]["write"],receiver_background=baseline[b]["incoming"])
    write_json(folder/f"{item['id']}.json",dict(model=model,sample=item,baseline=v.metrics(tail,label), paths=rows))


def run(root, model, limit):
    plan=select(root)
    ids=set(plan["confirmation_ids"])
    items=[r for r in sample_lists()["confirmation"] if r["id"] in ids]
    assert len(items)==len(ids)
    folder=root/"focus"/model
    folder.mkdir(parents=True,exist_ok=True)
    todo=[r for r in items if not (folder/f"{r['id']}.json").exists()][:limit]
    if not todo:
        return
    v=Visual(model)
    reference=np.load(PREVIOUS/model/"output.npy",mmap_mode="r")
    for i,item in enumerate(todo):
        evaluate(v,item,plan,folder,model,reference)
        print(f"{model} focus {i+1}/{len(todo)} id {item['id']}",flush=True)


def crossing(root, receiver_model):
    plan=select(root)
    v=Visual(receiver_model)
    receiver=ANCHOR[1]
    result={}
    for i in plan["confirmation_ids"]:
        input_data={}
        for m in MODELS:
            with np.load(root/"focus"/m/f"{i}_anchor_factorial.npz") as z:
                input_data[m]={k:z[k] for k in z.files}
        cells = {}
        for bg in MODELS:
            background=input_data[bg]["receiver_background"]
            clean=operation(v,receiver,background)
            for src in MODELS:
                c=input_data[src]["source_write"]
                edited=operation(v,receiver,background-DOSE*c)
                cells[f"{src}__{bg}"]=mlp_gains(clean,edited)
        result[str(i)]=cells
    write_json(root/f"focus_cross_{receiver_model}.json",result)


def summarize(root):
    selected=select(root)
    ids=selected["confirmation_ids"]
    output={}
    metrics=("margin","ce","accuracy")
    for m in MODELS:
        data=[read_json(root/"focus"/m/f"{i}.json") for i in ids]
        draws,classes=resample([r["sample"]["label"] for r in data])
        paths=[]
        for j,candidate in enumerate(selected["candidates"]):
            treatments=[r["paths"][j] for r in data]
            assert all(r["source"]==candidate["source"] and r["receiver"]==candidate["receiver"] for r in treatments)
            values={}
            for key in ("path_patch","direction_control","total_source_replay","path_minus_direction"):
                values[key]={}
                for field in metrics:
                    if key=="path_minus_direction":
                        change=[p["path_patch"][field]-p["direction_control"][field] for p in treatments]
                    else:
                        change=[p[key][field]-r["baseline"][field] for r,p in zip(data,treatments)]
                    values[key][field]=interval(change,draws,classes)
            attention=None
            if "heads" in treatments[0]["activity"]:
                entries=[r["activity"] for r in treatments]
                attention=dict(max_closure=max(max(r["closure"].values()) for r in entries),heads=[])
                for head in range(12):
                    parts=[entry["heads"][head] for entry in entries]
                    magnitudes={k:{token:interval([x[k][token] for x in parts],draws,classes)
                               for token in ("cls","patch")} for k in ("q","k","v","route","content","interaction","total")}
                    attention["heads"].append(dict(head=head,**magnitudes))
            paths.append(dict(**candidate,effects=values,attention=attention))
        output[m]=paths
    factorial={}
    crossings={m:read_json(root/f"focus_cross_{m}.json") for m in MODELS}
    base_rows=[read_json(root/"focus"/MODELS[0]/f"{i}.json") for i in ids]
    draws,classes=resample([r["sample"]["label"] for r in base_rows])
    for bg in MODELS:
        for token in ("cls","patch"):
            cells=np.array([[crossings[dest][str(i)][f"{src}__{bg}"]["write"][token]
                             for src in MODELS for dest in MODELS] for i in ids])
            b_b,b_e,e_b,e_e=cells.T
            factorial.setdefault(bg,{})[token]={
                "cells":[interval(c,draws,classes) for c in cells.T],
                "sender_main":interval((e_b+e_e-b_b-b_e)/2,draws,classes),
                "receiver_main":interval((b_e+e_e-b_b-e_b)/2,draws,classes),
                "interaction":interval(e_e-e_b-b_e+b_b,draws,classes),
            }
    target=root/"focus_summary.json"
    write_json(target,dict(plan=selected,models=output,crossing=factorial,
        factorial_order=["base sender/base receiver","base sender/DTD receiver","DTD sender/base receiver","DTD sender/DTD receiver"]))
    temp=root/"focus_evidence.tmp"
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        z.write(target,"focus_summary.json")
        for m in MODELS:
            z.write(root/f"focus_cross_{m}.json",f"{m}_crossed_readings.json")
            rows=[read_json(root/"focus"/m/f"{i}.json") for i in ids]
            z.writestr(f"{m}_confirmation.jsonl",b"".join(json.dumps(row,separators=(",",":")).encode()+b"\n"
                for row in rows))
    with ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(root/"focus_evidence.zip")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--mode",choices=("lock","test","cross","summary"),required=True)
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--limit",type=int,default=93)
    args=p.parse_args()
    if args.mode=="lock":
        print(select(args.root))
    elif args.mode=="test":
        run(args.root,args.model,args.limit)
    elif args.mode=="cross":
        crossing(args.root,args.model)
    else:
        summarize(args.root)
