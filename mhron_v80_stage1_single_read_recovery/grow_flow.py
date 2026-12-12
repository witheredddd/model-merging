"""Direct intervention on the original expert residual stream, arbitrary upstream spans."""
import argparse
import torch
from torch.nn import functional as F
from grow_data import TASKS, WIDTH, ROOT, abc, DEVICE, experts, gate, atomic
from stage2_data import activate


def attention(block,x):
    return x+block.ls_1(block.attention(block.ln_1(x)))


def update(wrapper,bank,task,layer,x):
    block = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]]
    m = block.mlp
    mid = attention(block,x)
    q = block.ln_2(mid)
    v = F.linear(q,m.c_fc.weight+bank["dW1"][task,layer],m.c_fc.bias+bank["db1"][task,layer])
    y = F.linear(m.gelu(v),m.c_proj.weight+bank["dW2"][task,layer],m.c_proj.bias+bank["db2"][task,layer])
    return mid+block.ls_2(y),q


def stratified(graph,task):
    sl = slice(task*WIDTH,(task+1)*WIDTH)
    energy = graph["energy"][sl]
    freq = graph["frequency"][sl]
    selected = []
    for order in (energy.argsort(descending=True),freq.argsort(),torch.randperm(WIDTH)):
        keep = (freq[order]>0)&~torch.isin(order,torch.tensor(selected,dtype=torch.long))
        selected.extend(order[keep][:64].tolist())
    return torch.tensor(selected)


@torch.no_grad()
def measure(wrapper,bank,task,src,dst,up,down,hb4,ids):
    x = hb4.cuda()
    for l in range(src-4):
        x,h = update(wrapper,bank,task,l,x)
    a = activate(h,up[ids])
    def target(res):
        for l in range(src-4,dst-5):
            res,_ = update(wrapper,bank,task,l,res)
        layer = wrapper.visual.transformer.resblocks[wrapper.block_indices[dst-5]]
        return activate(layer.ln_2(attention(layer,res)),down)
    ref = target(x)
    energy = ref.square().mean((0,1))
    floor = energy.mean().clamp_min(1e-10)*.01
    signed,impact = [],[]
    for j,i in enumerate(ids):
        change = ref-target(x-a[:,:,j,None]*up[i,770:])
        signed.append(change.mean((0,1)))
        impact.append(change.square().mean((0,1))/energy.clamp_min(floor))
    return torch.stack(impact).cpu(),torch.stack(signed).cpu()


@torch.no_grad()
def main(dst):
    abc.disable_tf32()
    torch.manual_seed(2026)
    enc,_ = abc.load_clip_and_heads((),device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    bank = experts()
    gate(dst)
    current = torch.load(ROOT/f"B{dst}/graph.pt",map_location="cpu",weights_only=True)
    for src in range(5,dst):
        gate(src)
        previous = torch.load(ROOT/f"B{src}/graph.pt",map_location="cpu",weights_only=True)
        for task,name in enumerate(TASKS):
            path = ROOT/f"B{dst}/flow_{src}_{task}.pt"
            if path.exists():
                continue
            sl = slice(task*WIDTH,(task+1)*WIDTH)
            ids = stratified(previous,task)
            probes = torch.load(ROOT/f"probes/{name}.pt",weights_only=True)
            args = wrapper,bank,task,src,dst,previous["theta"][sl].cuda(),current["theta"][sl].cuda()
            train,signed = measure(*args,probes["own"][:,:32],ids)
            test,test_signed = measure(*args,probes["audit"],ids)
            seen = torch.arange(len(ids))%4!=3
            positive = train[seen].sum(1)
            threshold = positive[positive>0].median().clamp_min(1e-8) if (positive>0).any() else torch.tensor(1.)
            atomic(dict(ids=ids,train=train,signed=signed,test=test,test_signed=test_signed,
                        seen=seen,scale=threshold),path)
            print("FLOW",src,dst,name,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block",type=int,choices=range(6,13))
    main(parser.parse_args().block)
