"""End-to-end cumulative audit. Keep independent checks separate from optimization."""
import argparse
import json
import torch
import stage1_single_read_support as support
from grow_data import experiment,ROOT,TASKS,WIDTH,DEVICE,abc,experts
from grow_train import load_stage,full_config,relative,dist,team
from grow_model import Growth,native,execute,individual,entmax15
from grow_flow import attention,update


@torch.no_grad()
def retrieval(net,g):
    z = torch.cat([net.encode(x) for x in g["theta"].split(2048)])
    y = z[g["valid"]]
    hits = []
    for q,target in zip(g["queries"].split(128),g["truth"].split(128)):
        score = z[q,1:]@y[:,1:].T-z[q,:1]@y[:,:1].T
        score.masked_fill_(q[:,None]==g["valid"],-torch.inf)
        predicted = g["valid"][score.topk(16).indices]
        hits.append((predicted[:,:,None]==target[:,None,:]).any(2).float())
    return float(torch.cat(hits).mean())


def flow_test(net,graphs,dst):
    results = []
    for src in range(5,dst):
        for t in range(len(TASKS)):
            f = torch.load(ROOT/f"B{dst}/flow_{src}_{t}.pt",weights_only=True,map_location=DEVICE)
            keep = (~f["seen"])&(f["test"].sum(1)>0)
            if not keep.any():
                continue
            x = net.encode(graphs[src]["theta"][t*WIDTH+f["ids"][keep]])
            y = net.encode(graphs[dst]["theta"][t*WIDTH:(t+1)*WIDTH])
            goal = f["test"][keep].topk(16).indices
            geom = -torch.acosh((x[:,:1]@y[:,:1].T-x[:,1:]@y[:,1:].T).clamp_min(1.000001)).square()/graphs[dst]["th"]
            correction,_ = net.vertical(x,y)
            def recall(scores):
                return float((scores.topk(16).indices[:,:,None]==goal[:,None,:]).any(2).float().mean())
            popularity = f["train"][f["seen"]].mean(0).expand_as(geom)
            results.append(dict(src=src,task=TASKS[t],geometry=recall(geom),
                                directed=recall(geom+correction),popularity=recall(popularity)))
    return results


def clip_scores(model,heads,bank,t,layer,cache):
    metrics = abc.eval_clip_from_dev_cache(*model[:1],heads,bank,cache,model[1],DEVICE,bs=16)
    metrics.pop("_logits_tc")
    return {k:v for k,v in metrics.items() if not k.startswith("cars196")}


class Functional(torch.nn.Module):
    def __init__(self,theta,bias):
        super().__init__()
        self.rows,self.bias = theta,bias

    def forward(self,h,include_bias=True):
        return execute(h,self.rows,self.bias)


class Generated(torch.nn.Module):
    def __init__(self,mlp,params):
        super().__init__()
        self.mlp,self.params = mlp,params

    def forward(self,h,include_bias=True):
        return native(h,self.params,self.mlp)


def compare(q,rows,constants,params,mlp):
    target = execute(q,rows,constants)
    return float(relative(native(q,params,mlp)-mlp(q),target))


def region(net,g,t,q):
    idx = torch.where(g["frequency"][t*WIDTH:(t+1)*WIDTH]>0)[0]
    idx = idx[torch.randperm(len(idx),device=DEVICE)[:512]]+t*WIDTH
    original = g["theta"][idx]
    mu,a = net.encode(original,region=True)
    positions = net.sample(mu,a,g["radius"][idx])
    samples = net.decode(positions).flatten(0,1)
    target = original.repeat_interleave(4,0)
    err,en = individual(q,target,samples)
    change,_ = individual(q,net.decode(mu).repeat_interleave(4,0),samples)
    good = en>1e-9
    if not good.any():
        return dict(supported=0,valid=0.,changed=0.)
    ok = err[good] <= .05*en[good]
    return dict(supported=int(good.sum()),valid=float(ok.float().mean()),
                changed=float((ok&(change[good]>=1e-4*en[good])).float().mean()))


def geodesic(net,g,t,q):
    idx = torch.where(g["known"][t*WIDTH:(t+1)*WIDTH,0])[0][:128]+t*WIDTH
    if not len(idx):
        return []
    start = g["theta"][idx]
    a = net.encode(start)
    b = net.encode(g["theta"][g["edges"][idx,0]])
    d = dist(a,b).sqrt()[:,None]
    result = []
    for time in (0.,.25,.5,.75,1.):
        z = (((1-time)*d).sinh()*a+(time*d).sinh()*b)/d.sinh()
        err,en = individual(q,start,net.decode(z))
        result.append(float(err.sum()/en.sum().clamp_min(1e-10)))
    return result


@torch.no_grad()
def main(block,dim):
    abc.disable_tf32()
    torch.manual_seed(802)
    support.TASKS_3 = TASKS
    graphs = load_stage(block,dim)
    folder = experiment(block)
    folder.mkdir(exist_ok=True)
    state = torch.load(folder/f"H{dim}.pt",map_location=DEVICE,weights_only=True)
    net = Growth(graphs[5]["theta"],dim).cuda()
    net.load_state_dict(torch.load(folder/f"H{dim}_initial.pt",map_location=DEVICE,weights_only=True))
    before = {l:retrieval(net,g) for l,g in graphs.items()}
    net.load_state_dict(state["model"])
    net.eval()
    enc,heads = abc.load_clip_and_heads(TASKS,device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    bank = experts()
    report = dict(layers={},passed=False)
    for l,g in graphs.items():
        g["radius"],g["th"] = state["radius"][l],state["temperature"][l]
        report["layers"][l] = dict(initial_recall16=before[l],recall16=retrieval(net,g),tasks={})
    report["flow"] = flow_test(net,graphs,block)
    for t,task in enumerate(TASKS):
        probes = torch.load(ROOT/f"probes/{task}.pt",weights_only=True)
        x = probes["own"][:,:16].cuda()
        for l,g in graphs.items():
            layer = l-5
            b = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]]
            mlp = b.mlp
            mid = attention(b,x)
            h = b.ln_2(mid)
            decoded,orig,bias = full_config(net,g,t)
            cal = h.flatten(0,1)[::3]
            params = net.solve(decoded,bias,mlp,cal)
            x = mid+native(h,params,mlp)
            cache = abc.build_dev_fp32_cache(wrapper,heads,enc.val_preprocess,bank,t,layer,DEVICE,bs=24)
            q = cache["h_ln2"][:196].cuda().flatten(0,1)
            target = support.compute_target_diff_fp32(wrapper,q,bank,t,layer)
            y = torch.cat([execute(v,decoded,bias) for v in q.split(1024)])
            pred = torch.cat([native(v,params,mlp)-mlp(v) for v in q.split(1024)])
            functional = clip_scores((wrapper,Functional(decoded,bias)),heads,bank,t,layer,cache)
            cache["y_base"].zero_()
            generated = clip_scores((wrapper,Generated(mlp,params)),heads,bank,t,layer,cache)
            result = dict(fvu=float(relative(y,target)),native_fvu=float(relative(pred,target)),
                          functional=functional,native=generated,region=region(net,g,t,q[:4096]),
                          geodesic=geodesic(net,g,t,q[:4096]))
            empty = net.solve(decoded[:0],bias,mlp,cal)
            assert torch.equal(native(q[:128],empty,mlp),mlp(q[:128]))
            for size in (8,16,32):
                idx = team(g,t,size,2031+size)
                keep = torch.ones(WIDTH,dtype=torch.bool,device=DEVICE)
                keep[idx] = False
                subset = decoded[keep]
                edit = net.solve(subset,bias,mlp,cal)
                result[f"delete_{size}"] = compare(q[:2048],subset,bias,edit,mlp)
            anchor = team(g,t,16,912)
            neighbors = g["edges"][anchor+t*WIDTH,:4]
            valid = g["known"][anchor+t*WIDTH,:4] & (neighbors//WIDTH!=t)
            if valid.any():
                ids = neighbors.gather(1,valid.long().argmax(1,keepdim=True)).flatten()[valid.any(1)]
                mix = decoded.index_copy(0,anchor[valid.any(1)],net.decode(net.encode(g["theta"][ids])))
                edited = net.solve(mix,bias,mlp,cal)
                result["mixed"] = compare(q[:2048],mix,bias,edited,mlp)
            report["layers"][l]["tasks"][task] = result
            print(task,l,result["fvu"],result["native_fvu"],functional["delta_pp"],generated["delta_pp"],flush=True)
            del cache
        (folder/f"H{dim}_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    report["violations"] = [f"{l}/{t}" for l,row in report["layers"].items() for t,m in row["tasks"].items()
                            if max(m["fvu"],m["native_fvu"])>.05 or max(abs(m[k]["delta_pp"]) for k in ("functional","native"))>.3]
    for l,row in report["layers"].items():
        if row["recall16"] <= row["initial_recall16"]:
            report["violations"].append(f"{l}/retrieval")
        for task,m in row["tasks"].items():
            if not m["region"]["changed"]:
                report["violations"].append(f"{l}/{task}/no_valid_change")
            if max(m.get(k,float("inf")) for k in ("delete_8","delete_16","delete_32","mixed"))>.05:
                report["violations"].append(f"{l}/{task}/edits")
    if block>5 and (not report["flow"] or sum(r["geometry"]-r["popularity"] for r in report["flow"])<=0):
        report["violations"].append("cross_layer_geometry")
    report["passed"] = not report["violations"]
    (folder/f"H{dim}_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block",type=int)
    parser.add_argument("--dim",type=int,default=384)
    args = parser.parse_args()
    main(args.block,args.dim)
