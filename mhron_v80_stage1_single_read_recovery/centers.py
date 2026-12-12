"""Full-dimensional deterministic Lorentz reference and relation fine-tuning."""
import json
import math
import torch
from torch import nn
from torch.nn import functional as F
from stage2_data import ROOT, TASKS, Functions, setup, terminal, DEVICE, abc, activate
from relations import load_data, compare

DIM = 1538
GROUPS = [768,1,1,768]


def transform(theta):
    return torch.cat((theta[:,:769], theta[:,769:770].log(), theta[:,770:]),1)


class LorentzAE(nn.Module):
    def __init__(self, theta):
        super().__init__()
        parts = transform(theta).split(GROUPS,1)
        self.register_buffer("mean", torch.cat([p.mean(0) for p in parts]))
        self.register_buffer("scale", torch.cat([p.std().expand(p.shape[1]) for p in parts]))
        self.encoder = nn.Sequential(nn.Linear(DIM,256),nn.SiLU(),nn.Linear(256,DIM))
        self.decoder = nn.Sequential(nn.Linear(DIM,1024),nn.SiLU())
        self.heads = nn.ModuleList(nn.Linear(1024,d) for d in GROUPS)
        self.offset = nn.Parameter(torch.zeros(DIM))

    def encode(self, theta):
        x = (transform(theta)-self.mean)/self.scale
        v = (x + .1*self.encoder(x)) / math.sqrt(DIM)
        r = v.norm(dim=1,keepdim=True).clamp_min(1e-8)
        return torch.cat((r.cosh(), v*(r.sinh()/r)),1)

    def decode(self,z):
        # Spacelike unit normals (sinh(b),cosh(b)*axis_j).
        b = self.offset
        signed = torch.asinh(z[:,1:]*b.cosh()-z[:,:1]*b.sinh())
        spatial = signed.sinh()
        norm = spatial.norm(dim=1,keepdim=True).clamp_min(1e-8)
        ref = spatial*(norm.asinh()/norm)*math.sqrt(DIM)
        hidden = self.decoder(signed*math.sqrt(DIM))
        raw = (ref + .02*torch.cat([head(hidden) for head in self.heads],1))*self.scale + self.mean
        return torch.cat((raw[:,:769], raw[:,769:770].exp(),raw[:,770:]),1)


def reconstruction(q, original, decoded):
    act = activate(q,original)
    pre = F.linear(q,decoded[:,:768].contiguous(),decoded[:,768].contiguous())
    pred = abc.Jump.apply(pre,decoded[:,769])
    w, v = original[:,770:],decoded[:,770:]
    energy = (act.square().sum(0)*w.square().sum(1)).sum()
    # Exact rank-one error without a tokens x features x 768 tensor.
    diff = (act-pred).square().sum(0)*w.square().sum(1) + pred.square().sum(0)*(w-v).square().sum(1)
    diff += 2*((act-pred)*pred).sum(0)*(w*(w-v)).sum(1)
    target = act @ w
    return diff.sum()/energy.clamp_min(1e-12), (target-pred@v).square().sum()/target.square().sum().clamp_min(1e-12)


def relation(z, edges):
    rows = torch.randint(len(edges["fit"]), (256,),device=DEVICE)
    src = edges["fit"][rows]
    positive = edges["fit_ids"][rows]
    # Subsample the 16 measured neighbors. No task or layer input.
    cand = z[positive]
    a = z[src,None]
    cosh = a[:,:,0]*cand[:,:,0] - (a[:,:,1:]*cand[:,:,1:]).sum(2)
    logp = (-torch.acosh(cosh.clamp_min(1.000001)).square()/.5).log_softmax(1)
    target = (2*edges["fit_cos"][rows]/.2).softmax(1)
    return F.kl_div(logp,target,reduction="batchmean")


@torch.no_grad()
def retrieval(z, edges):
    valid = edges["valid"]
    result = []
    for batch in valid.split(512):
        cosh = z[batch,:1] @ z[valid,:1].T - z[batch,1:] @ z[valid,1:].T
        cosh.masked_fill_(batch[:,None]==valid,torch.inf)
        result.append(valid[cosh.topk(16,largest=False).indices])
    return compare(torch.cat(result),edges["functional_1"])


@torch.no_grad()
def audit(data, theta, decoded, context):
    v = data["val"].cuda()
    out = Functions(decoded,data["bias"].cuda())
    y = torch.cat([out(q) for q in v.split(1576)])
    target = data["target"].cuda()
    frozen = data["frozen"].cuda()
    w, p = theta[:,770:],decoded[:,770:]
    numerator = denominator = composition = 0.
    for q in v.split(1576):
        ind, comp = reconstruction(q,theta,decoded)
        a = activate(q,theta)
        energy = (a.square().sum(0)*w.square().sum(1)).sum()
        numerator += ind*energy
        denominator += energy
        composition += comp*(a@w).square().sum()
    return dict(individual=float(numerator/denominator),
                composition=float(composition/(frozen-data["bias"].cuda()).square().sum()),
                vs_stage1=float((y-frozen).square().sum()/frozen.square().sum()),
                expert_fvu=float((y-target).square().sum()/target.square().sum()),clip=terminal(out,context))


def main():
    enc, heads, wrapper, experts = setup()
    data = [load_data(t) for t in TASKS]
    theta = torch.cat([d["theta"] for d in data]).cuda()
    edges = torch.load(ROOT/"relations.pt",map_location=DEVICE,weights_only=True)
    model = LorentzAE(theta).cuda()
    opt = torch.optim.Adam(model.parameters(),lr=.0003,fused=True)
    train = [d["train"].cuda() for d in data]
    report = {}
    for phase,steps in (("initial",0),("center",300),("relation",300)):
        for step in range(steps):
            k = step%2
            sl = slice(k*8192,(k+1)*8192)
            q = train[k][torch.randint(len(train[k]),(256,),device=DEVICE)]
            z = model.encode(theta)
            dec = model.decode(z[sl])
            ind, comp = reconstruction(q,theta[sl],dec)
            param = ((transform(dec)-transform(theta[sl]))/model.scale).square().mean()
            rel = relation(z,edges) if phase=="relation" else theta.new_zeros(())
            loss = ind + comp + param + .05*rel
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%100==0:
                print(phase,step,float(ind),float(comp),float(rel),flush=True)
        with torch.no_grad():
            z = model.encode(theta)
            dec = model.decode(z)
            error = (z[:,0].square()-z[:,1:].square().sum(1)-1).abs().max()
            assert error < 1e-4 and torch.isfinite(dec).all()
            report[phase] = dict(retrieval=retrieval(z,edges),lorentz_error=float(error))
            print(phase,report[phase],flush=True)
            torch.save(dict(state=model.state_dict(),z=z,theta=dec),ROOT/f"{phase}.pt")
    for k,task in enumerate(TASKS):
        context = (wrapper,heads,experts,abc.build_dev_fp32_cache(wrapper,heads,enc.val_preprocess,experts,
                  abc.TASKS_3.index(task),5,DEVICE,bs=24))
        sl = slice(k*8192,(k+1)*8192)
        for phase in report:
            dec = torch.load(ROOT/f"{phase}.pt",weights_only=True)["theta"][sl]
            report[phase][task] = audit(data[k],theta[sl],dec,context)
            print(phase,task,report[phase][task],flush=True)
        del context
    (ROOT/"centers.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
