"""Dual-view signed teachers. All nearest-neighbor searches span all three tasks."""
import argparse
import torch
from torch.nn import functional as F
from grow_data import ROOT, TASKS, WIDTH, abc, frozen, gate, experts, atomic, DEVICE
from stage2_data import activate


def hidden(wrapper,hb4,bank,task,block):
    return torch.cat([abc.forward_to_block_ln2_fp32(wrapper,x.cuda(),bank,task,block-5)
                      for x in hb4.split(16,1)])


def responses(q,theta):
    a = torch.empty(len(theta),len(q),device=DEVICE)
    for i in range(0,len(theta),2048):
        a[i:i+2048] = activate(q,theta[i:i+2048]).T
    count = (a>0).sum(1)
    a.div_(a.norm(dim=1,keepdim=True).clamp_min(1e-12))
    return a,count


def build_edges(a,b,w,valid):
    # Select stable near candidates and globally sampled evidence of separation.
    ids = torch.where(valid)[0]
    rows = []
    for src in ids.split(512):
        wc = w[src]@w.T
        sa = (a[src]@a.T)*wc
        sb = (b[src]@b.T)*wc
        keep = valid[None] & (src[:,None]!=torch.arange(len(w),device=DEVICE))
        stable = torch.minimum(sa,sb)
        near = stable.masked_fill(~keep,-torch.inf).topk(4).indices
        good = stable.gather(1,near)>.05
        far = keep & (torch.maximum(sa,sb)<.01)
        other = torch.rand_like(sa).masked_fill(~far,-1).topk(16).indices
        mask = torch.cat((good,far.gather(1,other)),1)
        candidates = torch.cat((near,other),1)
        rows.append((src,candidates,mask,sa.gather(1,candidates),sb.gather(1,candidates)))
    src,candidates,mask,sa,sb = [torch.cat(x) for x in zip(*rows)]
    edges = torch.zeros(len(w),20,dtype=torch.long,device=DEVICE)
    edges[src] = candidates
    known = torch.zeros_like(edges,dtype=torch.bool)
    known[src] = mask
    views = torch.zeros(len(w),2,20,device=DEVICE)
    views[src] = torch.stack((sa,sb),1)
    tf = float((sa[mask]+sb[mask]).std().clamp_min(.005))
    return dict(edges=edges,known=known,views=views,tf=tf)


def audit_edges(q,theta,w):
    a,support = responses(q,theta)
    valid = torch.where(support>=10)[0]
    # Fixed held-out query subset, retrieved against every supported candidate.
    queries = valid[torch.randperm(len(valid),generator=torch.Generator().manual_seed(937))[:2048]]
    results = []
    for src in queries.split(128):
        sim = (a[src]@a.T)*(w[src]@w.T)
        sim.scatter_(1,src[:,None],-torch.inf)
        results.append(valid[sim[:,valid].topk(16).indices])
    return dict(queries=queries,truth=torch.cat(results),valid=valid)


@torch.no_grad()
def main(block):
    gate(block)
    abc.disable_tf32()
    torch.manual_seed(42)
    enc,_ = abc.load_clip_and_heads((),device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    bank = experts()
    directory = ROOT/f"B{block}"
    directory.mkdir(exist_ok=True)
    theta,bias,hashes = zip(*(frozen(t,block) for t in TASKS))
    theta = torch.cat(theta).cuda()
    write = F.normalize(theta[:,770:],dim=1)
    public = {k:[] for k in ("A","B","audit")}
    frequency,energy,usage = [],[],[]
    for i,t in enumerate(TASKS):
        item = torch.load(ROOT/f"probes/{t}.pt",weights_only=True)
        for name in public:
            public[name].append(hidden(wrapper,item[name],bank,None,block).cpu())
        h = hidden(wrapper,item["own"],bank,i,block)
        th = theta[i*WIDTH:(i+1)*WIDTH]
        a = activate(h,th)
        frequency.append((a>0).sum((0,1)))
        e = a.square().sum(1)*th[:,770:].square().sum(1)
        usage.append(e.T)
        energy.append(e.sum(0))
        atomic(dict(h=h.cpu(),hb4=item["own"]),directory/f"{t}.pt")
    del bank
    x = [torch.cat(public[k]).flatten(0,1).cuda() for k in public]
    a,ca = responses(x[0],theta)
    b,cb = responses(x[1],theta)
    graph = build_edges(a,b,write,(ca>=10)&(cb>=10))
    del a,b
    graph.update(audit_edges(x[2],theta,write))
    graph.update(theta=theta,bias=torch.stack(bias),hashes=hashes,frequency=torch.cat(frequency),
                 energy=torch.cat(energy),usage=torch.cat(usage),support=torch.stack((ca,cb)))
    atomic({k:v.cpu() if torch.is_tensor(v) else v for k,v in graph.items()},directory/"graph.pt")
    print("GRAPH",block,len(graph["valid"]),graph["tf"],int(graph["known"][:,:4].sum()),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block",type=int)
    main(parser.parse_args().block)
