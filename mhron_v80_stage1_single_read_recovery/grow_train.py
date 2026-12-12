"""One cumulative stage. A failed stage blocks every successor."""
import argparse
import json
import math
import torch
from torch.nn import functional as F
import stage1_single_read_support as support
from grow_data import experiment,ROOT,TASKS,WIDTH,DEVICE,abc,experts,gate,atomic
from grow_model import Growth,individual,execute,native,entmax15,js
from grow_flow import attention,update


def relative(x,y):
    return (x-y).square().sum()/y.square().sum().clamp_min(1e-10)


def dist(x,y):
    return torch.acosh((x[...,0]*y[...,0]-(x[...,1:]*y[...,1:]).sum(-1)).clamp_min(1.000001)).square()


def load_stage(block,dim):
    for layer in range(5,block+1):
        gate(layer)
        if layer<block:
            status = json.loads((experiment(layer)/f"H{dim}_audit.json").read_text())
            if not status["passed"]:
                raise RuntimeError(f"B{layer} audit failed")
    graphs = {}
    for layer in range(5,block+1):
        folder = ROOT/f"B{layer}"
        g = torch.load(folder/"graph.pt",weights_only=True)
        g = {k:v.cuda() if torch.is_tensor(v) else v for k,v in g.items()}
        g["radius"] = torch.full((len(g["theta"]),),.03,device=DEVICE)
        g["pools"] = []
        g["contexts"] = []
        for t,task in enumerate(TASKS):
            ids = torch.arange(t*WIDTH,(t+1)*WIDTH,device=DEVICE)
            freq = g["frequency"][ids]
            active = ids[freq>0]
            high = active[g["energy"][active].argsort(descending=True)[:1024]]
            others = active[~torch.isin(active,high)]
            rare = others[g["frequency"][others].argsort()[:1024]]
            normal = others[~torch.isin(others,rare)]
            g["pools"].append((high,rare,normal))
            g["contexts"].append(torch.load(folder/f"{task}.pt",weights_only=True))
        graphs[layer] = g
    return graphs


def centers(g,t,n,preferred=None):
    pools = g["pools"][t]
    chosen = []
    if preferred is not None:
        chosen.append(preferred[torch.randperm(len(preferred),device=DEVICE)[:n//4]])
    count = n-sum(map(len,chosen))
    for pool,num in zip(pools,(count//3,count//3,count-2*(count//3))):
        if chosen:
            pool = pool[~torch.isin(pool,torch.cat(chosen))]
        chosen.append(pool[torch.randperm(len(pool),device=DEVICE)[:num]])
    ids = torch.cat(chosen)
    assert len(ids)==n
    return ids


def batch(graphs,step,flow):
    newest = max(graphs)
    items = []
    budget = 256 if newest==5 else 128
    for t in range(len(TASKS)):
        count = budget//len(TASKS)+int((t-step)%len(TASKS)<budget%len(TASKS))
        items.append((newest,t,centers(graphs[newest],t,count)))
        if newest>5:
            old = 5+(step+t)%(newest-5)
            evidence = flow[old,newest,t]
            ids = evidence["ids"][evidence["seen"] & (evidence["train"].sum(1)>0)]+t*WIDTH
            items.append((old,t,centers(graphs[old],t,count,ids)))
    return items


@torch.no_grad()
def calibrate(net,g):
    supported = torch.where(g["known"][:,:4].any(1))[0]
    ids = supported[::max(1,len(supported)//2048)]
    if not len(ids):
        raise RuntimeError("No stable neighbors")
    z = torch.cat([net.encode(x) for x in g["theta"].split(4096)])
    d = dist(z[ids,None],z[g["edges"][ids]])
    return float(d[g["known"][ids]].std().clamp_min(.01))


def horizontal(net,g,ids,z):
    use = g["known"][ids]
    good = use[:,:4].any(1)&use[:,4:].any(1)
    if not bool(good.any()):
        return z.sum()*0
    valid = use[good]
    rows = ids[good]
    other = net.encode(g["theta"][g["edges"][rows].flatten()]).view(len(rows),20,-1)
    scores = (-dist(z[good,None],other)/g["th"]).masked_fill(~valid,-1e6)
    teacher = (g["views"][rows]/g["tf"]).masked_fill(~valid[:,None],-1e6)
    return F.kl_div(scores.log_softmax(1)[:,None].expand_as(teacher),teacher.softmax(2),reduction="batchmean")/2


def vertical(net,graphs,flow,src,dst,t):
    item = flow[src,dst,t]
    idx = torch.where(item["seen"])[0]
    rows = idx[torch.randperm(len(idx),device=DEVICE)[:16]]
    g = item["train"][rows]
    p = F.normalize(g,p=1,dim=1)
    z = net.encode(graphs[src]["theta"][item["ids"][rows]+t*WIDTH])
    y = net.encode(graphs[dst]["theta"][t*WIDTH:(t+1)*WIDTH])
    correction,strength = net.vertical(z,y)
    cosh = z[:,:1]@y[:,:1].T-z[:,1:]@y[:,1:].T
    logits = -torch.acosh(cosh.clamp_min(1.000001)).square()/graphs[dst]["th"]+correction
    impact = g.sum(1)/item["scale"]
    reliable = impact>1e-4
    target = impact/(1+impact)
    pred = entmax15(logits)
    return (js(p,pred)*reliable).sum()/reliable.sum().clamp_min(1)+F.mse_loss(strength.sigmoid(),target)


def fidelity_batch(net,g,t,ids):
    th = g["theta"][ids]
    z,directions = net.encode(th,region=True)
    local = net.sample(z,directions,g["radius"][ids])
    dec = net.decode(torch.cat((z[:,None],local),1))
    h = g["contexts"][t]["h"]
    q = h[torch.randint(len(h),(4,))].flatten(0,1).cuda()
    error,energy = individual(q,th,dec[:,0])
    primitive = error.sum()/energy.sum().clamp_min(1e-9)
    e,total = individual(q,th.repeat_interleave(4,0),dec[:,1:].flatten(0,1))
    valid = total>1e-9
    ratio = e/total.clamp_min(1e-9)
    # Keep rare unstable rows from dominating before the centers have converged.
    if experiment(5).name=="calibrated" and net.dim==768 and e.requires_grad:
        # Preserve the prescribed squared hinge. Clip per-row gradients for tiny energies.
        cap = (2./(.01*total.mean()).clamp_min(1e-9)/valid.sum().clamp_min(1)).detach()
        e.register_hook(lambda grad: grad.clamp(-cap,cap))
    penalty = F.relu(ratio-.05).square()
    if experiment(5).name=="calibrated" and net.dim==384:
        # H384 recovery diagnostic only (robust regional penalty).
        penalty = penalty*total/(total+.01*total.mean()).clamp_min(1e-9)
        penalty = torch.log1p(penalty)
    region = (penalty*valid).sum()/valid.sum().clamp_min(1)
    with torch.no_grad():
        ok = (ratio.view(-1,4)<=.05).all(1)
        measured = valid.view(-1,4).all(1)
        scale = torch.where(ok,1.05,.95)
        g["radius"][ids[measured]] = (g["radius"][ids]*scale).clamp(.0001,.25)[measured]
    return primitive,region,horizontal(net,g,ids,z)


def logits(wrapper,bank,head,t,block,x):
    for layer in range(block-4,8):
        x,_ = update(wrapper,bank,t,layer,x)
    visual = wrapper.visual
    v = x.mean(0) if visual.global_average_pool else x[0]
    v = visual.ln_post(v)
    if visual.proj is not None:
        v = v@visual.proj.float()
    return head(v)


def team(g,t,n,seed):
    ids = torch.arange(t*WIDTH,(t+1)*WIDTH,device=DEVICE)
    active = ids[g["energy"][ids]>0]
    anchor = active[seed%len(active)]
    usage = F.normalize(g["usage"][ids],dim=1)
    return (usage@F.normalize(g["usage"][anchor],dim=0)).topk(n).indices


def full_config(net,g,t):
    rows = g["theta"][t*WIDTH:(t+1)*WIDTH]
    return net.decode(net.encode(rows)),rows,g["bias"][t]


def generation(net,graphs,wrapper,bank,heads,t,block,step):
    g = graphs[block]
    # Fit and score the conditional solve on disjoint images.
    indices = torch.randperm(128)[:8]
    start = graphs[5]["contexts"][t]["hb4"][:,indices].cuda()
    x = start
    ref = start
    for layer in range(5,block+1):
        module = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer-5]]
        mid = attention(module,x)
        h = module.ln_2(mid)
        ref,_ = update(wrapper,bank,t,layer-5,ref)
        decoded,original,bias = full_config(net,graphs[layer],t)
        if layer<block:
            pars = net.solve(decoded,bias,module.mlp,h[:,:6].flatten(0,1))
            x = mid+native(h,pars,module.mlp)
    q = g["contexts"][t]["h"][indices[-2:]].flatten(0,1).cuda()
    comp = relative(execute(q,decoded,bias),execute(q,original,bias))
    mode = (step//len(TASKS))%4
    if mode:
        size = (8,16,32)[(step//(4*len(TASKS)))%3]
        ids = team(g,t,size,step)
        if mode==1:
            mu,a = net.encode(original[ids],region=True)
            sampled = net.sample(mu,a,g["radius"][ids+t*WIDTH])[:,0]
            decoded = decoded.index_copy(0,ids,net.decode(sampled))
        elif mode==2:
            keep = torch.ones(WIDTH,device=DEVICE,dtype=torch.bool)
            keep[ids] = False
            decoded = decoded[keep]
        else:
            rows = ids+t*WIDTH
            other = g["edges"][rows,:4]
            known = g["known"][rows,:4] & (other//WIDTH!=t)
            # Require both views plus support in the receiving context.
            selected = other.gather(1,known.long().argmax(1,keepdim=True)).flatten()
            candidates = g["theta"][selected]
            from grow_model import activation
            reliable = known.any(1)&((activation(q,candidates)>0).sum(0)>=3)
            if reliable.any():
                # Novel mixed computation is a solve diagnostic, never an expert label.
                decoded = decoded.index_copy(0,ids[reliable],net.decode(net.encode(candidates[reliable])))
            else:
                mode = 0
    pars = net.solve(decoded,bias,module.mlp,h[:,:6].flatten(0,1))
    test = h[:,6:]
    pred = native(test,pars,module.mlp)
    target = execute(test,decoded,bias)
    native_loss = relative(pred-module.mlp(test),target.detach())
    if mode==3 and native_loss.detach()>.05:
        # Unsupported mixtures do not supervise generation.
        native_loss = native_loss*0
    terminal = comp.new_zeros(())
    if mode==0:
        actual = logits(wrapper,bank,heads[TASKS[t]],t,block,mid[:,6:]+pred)
        expected = logits(wrapper,bank,heads[TASKS[t]],t,block,ref[:,6:])
        terminal = F.kl_div(actual.log_softmax(1),expected.softmax(1),reduction="batchmean")
    return comp,native_loss,terminal


def main(block,dim,steps):
    abc.disable_tf32()
    torch.manual_seed(42)
    graphs = load_stage(block,dim)
    folder = experiment(block)
    folder.mkdir(exist_ok=True)
    name = folder/f"H{dim}.pt"
    if name.exists():
        raise FileExistsError(name)
    enc,heads = abc.load_clip_and_heads(TASKS,device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    bank = experts()
    net = Growth(graphs[5]["theta"],dim).cuda()
    calibrated = folder.name=="calibrated"
    if calibrated and block==5:
        from grow_init import calibrate as initialize
        initialize(net,graphs[5]["theta"])
    opt = torch.optim.AdamW(net.parameters(),lr=1e-5 if calibrated else .0002,weight_decay=0.)
    if block>5:
        prior = torch.load(experiment(block-1)/f"H{dim}.pt",weights_only=True,map_location=DEVICE)
        net.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        for l in range(5,block):
            graphs[l]["radius"] = prior["radius"][l]
            graphs[l]["th"] = prior["temperature"][l]
    graphs[block]["th"] = calibrate(net,graphs[block])
    torch.save(net.state_dict(),folder/f"H{dim}_initial.pt")
    flow = {(s,d,t):torch.load(ROOT/f"B{d}/flow_{s}_{t}.pt",map_location=DEVICE,weights_only=True)
            for d in range(6,block+1) for s in range(5,d) for t in range(len(TASKS))}
    history = []
    for step in range(steps):
        items = batch(graphs,step,flow)
        terms = [fidelity_batch(net,graphs[l],t,ids) for l,t,ids in items]
        primitive,region,horizontal_loss = [torch.stack(group).mean() for group in zip(*terms)]
        t = step%len(TASKS)
        layer = block if block==5 or (step//len(TASKS))%2==0 else 5+(step//(2*len(TASKS))+t)%(block-5)
        config_step = step if block==5 else step//(2*len(TASKS))*len(TASKS)+t
        comp,native_loss,terminal = generation(net,graphs,wrapper,bank,heads,t,layer,config_step)
        fidelity = primitive+comp+.01*region+.1*native_loss+.1*terminal
        links = [(s,d) for d in range(6,block+1) for s in range(5,d)]
        vert = primitive.new_zeros(())
        if links:
            s,d = links[(step//len(TASKS))%len(links)]
            vert = vertical(net,graphs,flow,s,d,t)/(d-s)
        organization = horizontal_loss+vert
        if step%50==0 or step==steps-1:
            def grad(term):
                values = torch.autograd.grad(term,net.encoder.parameters(),retain_graph=True)
                return float(torch.cat([v.flatten() for v in values]).norm())
            log = dict(step=step+1,primitive=float(primitive.detach()),region=float(region.detach()),
                       composition=float(comp.detach()),native=float(native_loss.detach()),terminal=float(terminal.detach()),
                       horizontal=float(horizontal_loss.detach()),vertical=float(vert.detach()),
                       fidelity_grad=grad(fidelity),organization_grad=grad(organization))
            history.append(log)
            print(json.dumps(log),flush=True)
        opt.zero_grad(set_to_none=True)
        (fidelity+.1*organization).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%500==0 or step==steps-1:
            dest = name if step==steps-1 else folder/f"H{dim}_progress.pt"
            atomic(dict(model=net.state_dict(),optimizer=opt.state_dict(),history=history,step=step+1,
                        radius={l:g["radius"] for l,g in graphs.items()},
                        temperature={l:g["th"] for l,g in graphs.items()}),dest)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block",type=int,choices=range(5,13))
    parser.add_argument("--dim",type=int,choices=(384,768),default=384)
    parser.add_argument("--steps",type=int,default=2000)
    args = parser.parse_args()
    main(args.block,args.dim,args.steps)
