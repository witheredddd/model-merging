"""F1 training, strict held-out evaluation, and native substitution diagnostics."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from .core import FunctionalModel, Observation, native_effect, ln_effect, metrics, train_objective
from .data import build_native_data, screen_active, atom_splits, train_episode, eval_plan


def _save_json(path, obj):
    tmp = Path(str(path)+".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def _save_pt(path, obj):
    tmp = Path(str(path)+".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _balanced_subset(data, atoms, per_kind, seed):
    rng = np.random.default_rng(seed)
    result = []
    for g in (0,1,2):
        a = atoms[data.kind[atoms] == g]
        result.extend(rng.choice(a, min(len(a), per_kind), replace=False) if per_kind else a)
    return rng.permutation(np.asarray(result, dtype=np.int64))


def _rows(plan, key, sl):
    return np.stack(plan[key][sl])


@torch.no_grad()
def oracle_test(data, atoms, seed):
    """Interface identity on REAL data, using the actual teacher's native parameters."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(atoms, min(len(atoms), 32), replace=False)
    p = data.parts["train"]
    rows = np.array([[rng.choice(np.flatnonzero(p.active[:, a]))] for a in ids])
    o = data.observe("train", ids, rows)
    i = torch.as_tensor(ids, device=data.device)
    eff = native_effect(o.h[:,0], data.r[i], data.b[i], data.w[i])
    d = ln_effect(o.background[:,0], eff, data.ln_weight, data.ln_bias, data.ln_eps)
    m = metrics(d, o.delta[:,0])
    report = {k: float(v.max() if k=="rel" else v.mean()) for k,v in m.items()}
    report["max_abs_error"] = float((d-o.delta[:,0]).abs().max())
    report["n_atoms"] = len(ids)
    if report["rel"] > 1e-4:
        raise RuntimeError(f"native teacher interface identity failed: {report}")
    return report


@torch.no_grad()
def evaluate(model, data, plan, prefix, batch_size):
    """No oracle query delta enters encoder or observer. Store all per-atom metrics."""
    model.eval()
    ids = plan["atoms"]
    result = {"requested": plan["requested"], "evaluated": len(ids),
              "skipped_global_atom_ids": data.atom_ids[np.asarray(plan["skipped_atoms"], dtype=int)].tolist()}
    if not len(ids):
        return result, None
    za, zb, zfull = [], [], []
    for start in range(0, len(ids), batch_size):
        sl = slice(start, start+batch_size)
        a = data.observe(prefix+"_ctx", ids[sl], _rows(plan,"a",sl))
        b = data.observe(prefix+"_ctx", ids[sl], _rows(plan,"b",sl))
        za.append(model.encoder(a))
        zb.append(model.encoder(b))
        joined = Observation(*(torch.cat([getattr(a,k),getattr(b,k)], 1)
                               for k in ("h","background","delta")))
        zfull.append(model.encoder(joined))
    za, zb, z = map(torch.cat, (za,zb,zfull))
    wrong = z.roll(1,0) if len(z)>1 else None
    records = []
    for start in range(0,len(ids),batch_size):
        sl = slice(start,start+batch_size)
        q = data.observe(prefix+"_qry", ids[sl], _rows(plan,"q",sl))
        pred = model.observer(z[sl], q.h, q.background)
        p1 = model.observer(za[sl], q.h, q.background)
        ms = metrics(pred,q.delta)
        m1 = metrics(p1,q.delta)
        wm = metrics(model.observer(wrong[sl],q.h,q.background),q.delta) if wrong is not None else None
        for j,a in enumerate(ids[sl]):
            pos = start+j
            record = {"atom_id":int(data.atom_ids[a]), "kind":int(data.kind[a]),
                      "context_cos":float((za[pos]*zb[pos]).sum()),
                      "one_view_rel":float(m1["rel"][j]),
                      "unit_norm":float(z[pos].norm())}
            record.update({k:float(v[j]) for k,v in ms.items()})
            if wm is not None:
                record["swapped_rel"] = float(wm["rel"][j])
                record["swapped_cos"] = float(wm["cos"][j])
            records.append(record)
    def summary(rs):
        if not rs:
            return {"n":0}
        names = [k for k in rs[0] if k not in ("atom_id","kind")]
        return {"n":len(rs), **{k:float(np.mean([r[k] for r in rs])) for k in names},
                "zero_change_baseline_rel":1.0,
                "rel_median":float(np.median([r["rel"] for r in rs]))}
    result["overall"] = summary(records)
    result["by_kind"] = {str(k):summary([r for r in records if r["kind"]==k]) for k in (0,1,2)}
    result["records"] = records
    # Distribution is descriptive only. No expected zero average or orthogonality threshold.
    if len(z)>1:
        iu = torch.triu_indices(len(z),len(z),offset=1,device=z.device)
        cos = (z@z.T)[iu[0],iu[1]]
        result["coordinate_cos_descriptive"] = {
            "mean":float(cos.mean()), "std":float(cos.std(unbiased=False)),
            "quantiles":torch.quantile(cos,torch.tensor([.05,.5,.95],device=z.device)).cpu().tolist(),
        }
    return result,z


@torch.no_grad()
def substitution_audit(data, plan, z, candidate_limit, target_limit, seed):
    """Same teacher target, same test queries, same candidate pool for NN/random/oracle.
    Oracle is explicitly the best of the sampled candidate pool, NOT all atoms.
    Uses actual native donors, not the learned decoder. This measures replacement
    affinity; it makes no claim about jointly compressing two orthogonal outputs.
    """
    if z is None:
        return {"status":"no evaluated coordinates"}
    rng = np.random.default_rng(seed)
    ids = plan["atoms"]
    target_ids = _balanced_subset(data, ids, target_limit, seed+1)
    pos_by_atom = {int(a):i for i,a in enumerate(ids)}
    records = []
    for a in target_ids:
        i = pos_by_atom[int(a)]
        q = data.observe("test_qry", np.array([a]), np.stack([plan["q"][i]]))
        for mode in ("same_membership","cross_private"):
            if mode == "same_membership":
                # Candidates must exist in every native environment of the target.
                eligible = np.all(~data.membership[:,a,None] | data.membership[:,ids],axis=0)
            elif data.kind[a] in (1,2):
                eligible = data.kind[ids] == (3-data.kind[a])
            else:
                continue
            eligible[i] = False
            pool = np.flatnonzero(eligible)
            if not len(pool):
                continue
            sample = rng.choice(pool, min(len(pool),candidate_limit), replace=False)
            scores = (z[i:i+1]@z[torch.as_tensor(sample,device=z.device)].T).flatten().cpu().numpy()
            closest = int(np.argmax(scores))
            random_idx = int(rng.integers(len(sample)))
            errors, directions = [], []
            for k in range(0,len(sample),4):
                ds = ids[sample[k:k+4]]
                qq = Observation(*(v.expand(len(ds),-1,-1,-1) for v in
                                   (q.h,q.background,q.delta)))
                dp = data.donor_delta(ds,qq)
                m = metrics(dp,qq.delta)
                errors.extend(m["rel"].cpu().tolist()); directions.extend(m["cos"].cpu().tolist())
            oracle = int(np.argmin(errors))
            records.append({
                "mode":mode, "target_atom":int(data.atom_ids[a]),"target_kind":int(data.kind[a]),
                "pool_atom_ids":data.atom_ids[ids[sample]].tolist(),
                "pool_size":len(sample), "all_candidate_rel":errors,
                "nn_atom":int(data.atom_ids[ids[sample[closest]]]),
                "random_atom":int(data.atom_ids[ids[sample[random_idx]]]),
                "nn_z_cos":float(scores[closest]), "nn_true_cos":directions[closest],
                "nn_rel":errors[closest],"random_rel":errors[random_idx],
                "sampled_best_rel":errors[oracle], "sampled_best_atom":int(data.atom_ids[ids[sample[oracle]]]),
            })
    aggregate = {}
    for mode in ("same_membership","cross_private"):
        r=[x for x in records if x["mode"]==mode]
        aggregate[mode] = {"n":len(r)}
        if r:
            aggregate[mode].update({k:float(np.mean([x[k] for x in r]))
                      for k in ("nn_rel","random_rel","sampled_best_rel","nn_true_cos")})
            aggregate[mode]["nn_win_fraction"] = float(np.mean([x["nn_rel"]<x["random_rel"] for x in r]))
    return {"definition":"unmasked native donor on fixed target's ablated background; cross-private is a counterfactual",
            "summary":aggregate, "records":records}




@torch.no_grad()
def shared_transfer_audit(model,data,atoms,ctx,qry,seed):
    """Same physical shared atom, separate expert environments. Original images
    are disjoint between views and between context/query; identifiers stay outside model.
    """
    rng=np.random.default_rng(seed)
    pc,pq=data.parts["test_ctx"],data.parts["test_qry"]
    def one_view(part,a,env,n,excluded):
        rows=np.flatnonzero(part.active[:,a] & (part.env==env))
        chosen=[]; used=set(excluded)
        for row in rng.permutation(rows):
            key=int(part.image[row])
            if key not in used:
                chosen.append(int(row)); used.add(key)
            if len(chosen)==n:
                return np.array([chosen],dtype=np.int64)
        return None
    records=[]; skipped=[]
    shared=[a for a in atoms if data.kind[a]==0]
    for a in shared:
        c0=one_view(pc,a,0,ctx,())
        c1=one_view(pc,a,1,ctx,pc.image[c0].reshape(-1) if c0 is not None else ())
        q0=one_view(pq,a,0,qry,())
        q1=one_view(pq,a,1,qry,pq.image[q0].reshape(-1) if q0 is not None else ())
        if any(x is None for x in (c0,c1,q0,q1)):
            skipped.append(int(data.atom_ids[a])); continue
        z0=model.encoder(data.observe("test_ctx",[a],c0))
        z1=model.encoder(data.observe("test_ctx",[a],c1))
        qs=[data.observe("test_qry",[a],q) for q in (q0,q1)]
        rec={"atom_id":int(data.atom_ids[a]),"context_cos":float((z0*z1).sum())}
        for i,z in enumerate((z0,z1)):
            for j,q in enumerate(qs):
                m=metrics(model.observer(z,q.h,q.background),q.delta)
                rec[f"env{i}_to_env{j}_rel"]=float(m["rel"][0])
                rec[f"env{i}_to_env{j}_cos"]=float(m["cos"][0])
        records.append(rec)
    return {"requested":len(shared),"evaluated":len(records),"skipped_atom_ids":skipped,
            "means":{k:float(np.mean([r[k] for r in records])) for k in records[0] if k!="atom_id"}
                     if records else {}, "records":records}

@torch.no_grad()
def export_coordinates(model, data, count, batch_size, seed, out):
    """Export one code per sufficiently observed candidate; calibration images only.
    Includes eligible unseen atom IDs AFTER evaluation so it cannot train the model.
    """
    from .data import choose_rows, active_image_count
    p=data.parts["train"]
    rng=np.random.default_rng(seed)
    ids=np.array([a for a in range(len(data.atom_ids)) if active_image_count(p,a)>=count],dtype=np.int64)
    missing=np.setdiff1d(np.arange(len(data.atom_ids)),ids)
    if not len(ids):
        return {"exported":0,"unsupported_global_atom_ids":data.atom_ids[missing].tolist()}
    rows=np.stack([choose_rows(p,a,count,rng) for a in ids])
    zs=[]
    for start in range(0,len(ids),batch_size):
        sl=slice(start,start+batch_size)
        zs.append(model.encoder(data.observe("train",ids[sl],rows[sl])).cpu())
    z=torch.cat(zs)
    _save_pt(out/"functional_coordinates.pt",{"z":z,"atom_ids":torch.from_numpy(data.atom_ids[ids]),
          "kind":torch.from_numpy(data.kind[ids]),"source_image_ids":torch.from_numpy(p.image[rows]),
          "source_environment":torch.from_numpy(p.env[rows]),
          "source":"train/calibration native observations; metadata never fed into model"})
    return {"exported":len(ids),"requested":len(data.atom_ids),"context_count":count,
            "unsupported_global_atom_ids":data.atom_ids[missing].tolist(),
            "max_unit_norm_error":float((z.norm(dim=1)-1).abs().max())}

def run(args, *, synthetic_data=None):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type=="cpu":
        print("[warning] actual ViT capture is expensive on CPU; GPU recommended",flush=True)
    out = Path(args.output or (Path(args.work_dir)/"functional_f1"/f"seed{args.seed}_B{args.layer}"))
    out.mkdir(parents=True,exist_ok=False)
    _save_json(out/"config.json",vars(args))
    start=time.time()
    data=build_native_data(args,device) if synthetic_data is None else synthetic_data
    splits,coverage=atom_splits(data,2*args.context+args.query,args.seed+1)
    _save_json(out/"splits.json", {"provenance":data.provenance,
               "selected_atom_ids":data.atom_ids.tolist(),"kind":data.kind.tolist(),
               "splits_global_ids":{k:data.atom_ids[v].tolist() for k,v in splits.items()},
               "train_coverage":coverage,"threshold":data.threshold})
    oracle=oracle_test(data,splits["train"],args.seed+2)
    print("[oracle]",oracle,flush=True)
    _save_json(out/"oracle.json",oracle)
    seen=_balanced_subset(data,splits["train"],args.eval_per_kind,args.seed+3)
    plans={"seen":eval_plan(data,seen,"val",args.context,args.query,args.seed+4),
           "unseen":eval_plan(data,splits["val"],"val",args.context,args.query,args.seed+5)}
    if any(not len(p["atoms"]) for p in plans.values()):
        raise RuntimeError("validation support insufficient; enlarge val probes, do not fake samples")
    model=FunctionalModel(data.ln_weight,data.ln_bias,data.ln_eps,tokens=data.parts["train"].h.shape[1],
                          width=args.width,sphere_dim=64,decoder_width=args.decoder_width,
                          delta_gain=args.delta_gain).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    total_steps=args.epochs*math.ceil(len(splits["train"])/args.batch)
    # Training exposure is identical for all eligible train atoms, not a fixed arbitrary step count.
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(1,total_steps),eta_min=args.lr*0.1)
    best,best_ep=float("inf"),-1
    rng=np.random.default_rng(args.seed+6)
    history=[]
    visits=np.zeros(len(data.atom_ids),dtype=np.int64)
    step=0
    for epoch in range(1,args.epochs+1):
        model.train()
        values=[]
        order=rng.permutation(splits["train"])
        for i in range(0,len(order),args.batch):
            ids=order[i:i+args.batch]
            a,b,q=train_episode(data,ids,args.context,args.query,rng)
            opt.zero_grad(set_to_none=True)
            loss,detail=train_objective(model,a,b,q,args.consistency)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} / batch {i}")
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step(); schedule.step()
            visits[ids]+=1
            step+=1
            values.append((len(ids),float(loss.detach()),float(detail["prediction"]),
                           float(detail["same_view_cos"]),float(gn)))
        weighted=np.average(np.array(values)[:,1:],axis=0,weights=np.array(values)[:,0])
        entry={"epoch":epoch,"step":step,"train_loss":float(weighted[0]),
               "train_prediction_loss":float(weighted[1]),"same_view_cos":float(weighted[2]),
               "gradient_norm":float(weighted[3]),"lr":opt.param_groups[0]["lr"]}
        if epoch==1 or epoch%args.eval_every==0 or epoch==args.epochs:
            vr={}
            for k,plan in plans.items():
                vr[k],_=evaluate(model,data,plan,"val",args.batch)
            # True absolute native effect error, not just angle or ID retrieval.
            # Both seen and validation-unseen atoms influence checkpoint selection.
            score=float(np.mean([vr[k]["overall"]["rel"] for k in ("seen","unseen")]))
            entry["val_score_rel"]=score
            entry["val_seen"]={k:v for k,v in vr["seen"].items() if k!="records"}
            entry["val_unseen"]={k:v for k,v in vr["unseen"].items() if k!="records"}
            if score<best:
                best,best_ep=score,epoch
                _save_pt(out/"best.pt", {"state_dict":model.state_dict(),
                  "epoch":epoch,"val_score":score,"config":vars(args),
                  "dictionary_reference":data.provenance["dictionary_ckpt"]})
                _save_json(out/"best_validation.json",vr)
            print(f"[F1] epoch {epoch}/{args.epochs}, rel seen={vr['seen']['overall']['rel']:.4f}, "
                  f"rel unseen={vr['unseen']['overall']['rel']:.4f}, best={best:.4f}",flush=True)
        history.append(entry)
        with (out/"history.jsonl").open("a") as fp:
            fp.write(json.dumps(entry,allow_nan=False)+"\n")
    if best_ep<0:
        raise RuntimeError("no validated checkpoint")
    checkpoint=torch.load(out/"best.pt",map_location=device,weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    # No official test screen, context or metric influences training/selection.
    for s in ("test_ctx","test_qry"):
        print(f"[screen] final held-out activation: {s}",flush=True)
        screen_active(data,s,args.screen_images,args.screen_atoms)
    reports={}
    zs={}
    plans_test={}
    for k,atoms in (("seen",seen),("unseen",splits["unseen"])):
        plan=eval_plan(data,atoms,"test",args.context,args.query,args.seed+100)
        plans_test[k]=plan
        reports[k],zs[k]=evaluate(model,data,plan,"test",args.batch)
        if zs[k] is not None:
            _save_pt(out/f"test_coordinates_{k}.pt",
                     {"z":zs[k].cpu(),"atom_ids":torch.from_numpy(data.atom_ids[plan["atoms"]]),
                      "context_image_ids":torch.from_numpy(data.parts["test_ctx"].image[
                          np.concatenate([np.stack(plan["a"]),np.stack(plan["b"])],axis=1)]),
                      "query_image_ids":torch.from_numpy(data.parts["test_qry"].image[np.stack(plan["q"])])})
    retrieval=substitution_audit(data,plans_test["unseen"],zs["unseen"],
                                 args.retrieval_candidates,args.retrieval_per_kind,args.seed+111)
    exported=export_coordinates(model,data,args.export_context,args.batch,args.seed+112,out)
    shared_transfer=shared_transfer_audit(model,data,splits["unseen"],args.context,args.query,args.seed+113)
    report={"shared_cross_environment":shared_transfer,"functional_coordinate_export":exported,"method":"F1 paired intervention prediction; no inter-atom geometry loss",
            "config":vars(args), "native_oracle":oracle,"physical_forward_ablation":data.provenance.get("physical_forward_ablation_oracle"), "train_coverage":coverage,
            "train_visits":{str(int(data.atom_ids[k])):int(visits[k]) for k in splits["train"]},
            "best_epoch":best_ep,"best_validation_relative_error":best,
            "test":reports,"native_substitution":retrieval,
            "zero_prediction_is_rel_1":True,
            "elapsed_seconds":time.time()-start}
    # Deliberately no PASS by arbitrary cosine or coordinate spread threshold.
    _save_json(out/"report.json",report)
    return out
