"""Supplemental diagnostic. Compare edited decoded computations with actual native edits."""
import torch
import json
from grow_data import ROOT,DEVICE,WIDTH,TASKS,abc
from grow_model import Growth,activation,native,execute
from grow_train import team,relative

@torch.no_grad()
def main():
    abc.disable_tf32()
    torch.manual_seed(792)
    folder = ROOT/"B5"
    g = torch.load(folder/"graph.pt",map_location=DEVICE,weights_only=True)
    enc,_ = abc.load_clip_and_heads((),device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    mlp = wrapper.visual.transformer.resblocks[wrapper.block_indices[0]].mlp
    out = {}
    for dim in (384,768):
        path = folder/f"calibrated/H{dim}.pt"
        if not path.exists():
            continue
        state = torch.load(path,map_location=DEVICE,weights_only=True)
        net = Growth(g["theta"],dim).cuda()
        net.load_state_dict(state["model"])
        net.eval()
        out[dim] = {}
        for t,task in enumerate(TASKS):
            start = t*WIDTH
            sl = slice(start,start+WIDTH)
            th,bias = g["theta"][sl],g["bias"][t]
            ctx = torch.load(folder/f"{task}.pt",weights_only=True)["h"]
            cal = ctx[:16].cuda().transpose(0,1).flatten(0,1)[::3]
            hb = torch.load(ROOT/f"probes/{task}.pt",weights_only=True)["audit"].cuda()
            q = abc.forward_to_block_ln2_fp32(wrapper,hb,None,None,0).flatten(0,1)
            mu,axes = net.encode(th,region=True)
            dec = net.decode(mu)
            rows = out[dim][task] = {}
            def measure(x):
                params = net.solve(x,bias,mlp,cal)
                return execute(q,x,bias),native(q,params,mlp)-mlp(q),torch.cat([p.flatten() for p in params])
            y,p,w = measure(dec)
            rows["full"] = float(relative(p,y))
            def edit(name,x):
                target,actual,pars = measure(x)
                change = target-y
                ratio = float(relative(actual-p,change)) if change.square().sum()>1e-10 else None
                rows[name] = dict(implementation=float(relative(actual,target)),
                    functional_change=float(change.norm()/y.norm()),
                    native_change=float((actual-p).norm()/p.norm()),
                    parameter_change=float((pars-w).norm()/w.norm()),
                    edit_relative_error=ratio)
            # Independent held-out replacement sets from supported global edges.
            idx = g["edges"][sl,:4]
            known = g["known"][sl,:4] & (idx//WIDTH!=t)
            candidates = torch.where(known.any(1))[0]
            other = idx[candidates,known[candidates].long().argmax(1)]
            supported = ((activation(cal,g["theta"][other])>0).sum(0)>=3)
            candidates,other = candidates[supported],other[supported]
            rows["eligible_cross_task"] = len(candidates)
            for n in (8,16,32):
                ids = team(g,t,n,2413+n)
                keep = torch.ones(WIDTH,dtype=torch.bool,device=DEVICE)
                keep[ids] = False
                edit(f"delete{n}",dec[keep])
                loc = net.sample(mu[ids],axes[ids],state["radius"][5][ids+start])[:,0]
                edit(f"local{n}",dec.index_copy(0,ids,net.decode(loc)))
                if len(candidates)>=n:
                    # Order candidates by co-usage with a held-out anchor.
                    usage = torch.nn.functional.normalize(g["usage"][candidates+start],dim=1)
                    selection = (usage@usage[-1]).topk(n).indices
                    repl = net.decode(net.encode(g["theta"][other[selection]]))
                    edit(f"mixed{n}",dec.index_copy(0,candidates[selection],repl))
            print(dim,task,rows["full"],rows["eligible_cross_task"],flush=True)
            (folder/"edit_diagnostics.json").write_text(json.dumps(out,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
