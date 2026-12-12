"""Full candidate KL with an invertible shared change of tangent coordinates."""
import json
import torch
from torch import nn
from torch.nn import functional as F
from centers import LorentzAE, retrieval, audit, DIM
from relations import load_data
from stage2_data import ROOT, TASKS, DOMAINS, DEVICE, abc, setup, activate


class Chart(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(DIM))
        self.shear = nn.Sequential(nn.Linear(769,256),nn.SiLU(),nn.Linear(256,769))
        nn.init.zeros_(self.shear[-1].weight)
        nn.init.zeros_(self.shear[-1].bias)

    def shift(self,read):
        return self.shear(read*40)/40

    def forward(self,z):
        tangent = log_origin(z)
        read, write = tangent.chunk(2,1)
        v = torch.cat((read,write+self.shift(read)),1)*self.log_scale.exp()
        r = v.norm(dim=1,keepdim=True).clamp_min(1e-9)
        radius = r.pow(.065)
        return exp_origin(v/r*radius)

    def inverse(self,z):
        v = log_origin(z)
        radius = v.norm(dim=1,keepdim=True).clamp_min(1e-9)
        scaled = v/radius*radius.pow(1/.065)*(-self.log_scale).exp()
        read, write = scaled.chunk(2,1)
        return exp_origin(torch.cat((read,write-self.shift(read)),1))


def log_origin(z):
    x = z[:,1:]
    norm = x.norm(dim=1,keepdim=True).clamp_min(1e-9)
    return x*(norm.asinh()/norm)


def exp_origin(x):
    norm = x.norm(dim=1,keepdim=True).clamp_min(1e-9)
    return torch.cat((norm.cosh(),x*(norm.sinh()/norm)),1)


@torch.no_grad()
def targets(theta):
    probes = [torch.load(ROOT/f"public_{d}.pt",weights_only=True)["h"][:32] for d in DOMAINS]
    q = torch.cat(probes).flatten(0,1).cuda()
    a = F.normalize(torch.cat([activate(x,theta) for x in q.split(1024)]),dim=0)
    w = F.normalize(theta[:,770:],dim=1)
    sim = torch.empty(len(w),len(w),device=DEVICE)
    for i in range(0,len(w),512):
        sl = slice(i,i+512)
        sim[sl] = (a[:,sl].T@a)*(w[sl]@w.T)
    sim.fill_diagonal_(-1e4)
    return (sim*20).softmax(1)


def main():
    enc, heads, wrapper, experts = setup()
    data = [load_data(t) for t in TASKS]
    theta = torch.cat([d["theta"] for d in data]).cuda()
    edges = torch.load(ROOT/"relations.pt",map_location=DEVICE,weights_only=True)
    model = LorentzAE(theta).cuda().requires_grad_(False)
    model.load_state_dict(torch.load(ROOT/"center.pt",weights_only=True)["state"])
    chart = Chart().cuda()
    base = model.encode(theta)
    fit = edges["fit"]
    p = targets(theta[fit])
    opt = torch.optim.Adam(chart.parameters(),lr=.003)
    report = dict(center=retrieval(base,edges), radial=retrieval(chart(base).detach(),edges))
    for step in range(700):
        ids = torch.randint(len(fit),(192,),device=DEVICE)
        z = chart(base[fit])
        cosh = z[ids,:1] @ z[:,:1].T - z[ids,1:] @ z[:,1:].T
        logits = -torch.acosh(cosh.clamp_min(1.000001)).square()/.18
        logits.scatter_(1,ids[:,None],-1e6)
        loss = F.kl_div(logits.log_softmax(1),p[ids],reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%100==0:
            print(step,float(loss),flush=True)
    with torch.no_grad():
        z = chart(base)
        restored = chart.inverse(z)
        dec = model.decode(restored)
        report["full_relation"] = retrieval(z,edges)
        report["max_chart_roundtrip"] = float((restored-base).abs().max())
        report["lorentz_error"] = float((z[:,0].square()-z[:,1:].square().sum(1)-1).abs().max())
        assert torch.isfinite(dec).all() and report["lorentz_error"]<1e-4
        torch.save(dict(chart=chart.state_dict(),model=model.state_dict(),z=z,theta=dec),ROOT/"full_relation.pt")
        print(report,flush=True)
        for k,task in enumerate(TASKS):
            context = (wrapper,heads,experts,abc.build_dev_fp32_cache(wrapper,heads,enc.val_preprocess,experts,
                      abc.TASKS_3.index(task),5,DEVICE,bs=24))
            sl = slice(k*8192,(k+1)*8192)
            report[task] = audit(data[k],theta[sl],dec[sl],context)
            print(task,report[task],flush=True)
            del context
        (ROOT/"full_relation.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
