"""Held-out B5 centers and fixed-scale local probes. No training or model selection."""
import torch
import json
from grow_data import ROOT,TASKS,abc,DEVICE,WIDTH
from grow_model import Growth,individual

@torch.no_grad()
def main():
    torch.manual_seed(725)
    abc.disable_tf32()
    folder = ROOT/"B5"
    g = torch.load(folder/"graph.pt",weights_only=True,map_location=DEVICE)
    enc,_ = abc.load_clip_and_heads((),device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    output = {}
    for dim in (384,768):
        state = torch.load(folder/f"calibrated/H{dim}.pt",map_location=DEVICE,weights_only=True)
        net = Growth(g["theta"],dim).cuda()
        net.load_state_dict(state["model"])
        net.eval()
        radius = state["radius"][5]
        output[dim] = {}
        for t,task in enumerate(TASKS):
            hb = torch.load(ROOT/f"probes/{task}.pt",weights_only=True)["audit"].cuda()
            q = abc.forward_to_block_ln2_fp32(wrapper,hb,None,None,0).flatten(0,1)
            counts = dict(supported=0,center_ok=0)
            for label in ("learned","0.003","0.03"):
                counts[label] = dict(ok=0,changed=0,both_center_and_sample=0)
            ids = torch.arange(t*WIDTH,(t+1)*WIDTH,device=DEVICE)
            counts["radius_median"] = float(radius[ids].median())
            for idx in ids.split(256):
                original = g["theta"][idx]
                mu,axes = net.encode(original,region=True)
                center = net.decode(mu)
                err,en = individual(q,original,center)
                valid = en>1e-9
                core = valid & (err<=.05*en)
                counts["supported"] += int(valid.sum())
                counts["center_ok"] += int(core.sum())
                for label in ("learned","0.003","0.03"):
                    r = radius[idx] if label=="learned" else torch.full_like(radius[idx],float(label))
                    sample = net.decode(net.sample(mu,axes,r)).flatten(0,1)
                    e,energy = individual(q,original.repeat_interleave(4,0),sample)
                    delta,_ = individual(q,center.repeat_interleave(4,0),sample)
                    ok = (energy>1e-9)&(e<=.05*energy)
                    changed = ok&(delta>=1e-4*energy)
                    counts[label]["ok"] += int(ok.sum())
                    counts[label]["changed"] += int(changed.sum())
                    counts[label]["both_center_and_sample"] += int((changed & core.repeat_interleave(4)).sum())
            output[dim][task] = counts
            print(dim,task,counts["supported"],counts["center_ok"],counts["learned"],flush=True)
            (folder/"radius.json").write_text(json.dumps(output,indent=2))
if __name__=="__main__":
    main()
