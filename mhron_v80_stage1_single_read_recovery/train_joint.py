"""Train one model with fidelity and organization on frozen, M1-passing primitives."""
import argparse
import json
import torch
from torch.nn import functional as F
from centers import reconstruction, transform, retrieval
from full_relation import targets
from stage2_data import ROOT, DEVICE, abc, setup, activate, TASKS
from relations import load_data
from joint_model import Joint, distance, flow_scores, base_params, apply_native, expert_delta, relative

MODULES = (("Cars",5),("MNIST",5),("Cars",4))


def inputs():
    data = [load_data(t) for t in TASKS]+[torch.load(ROOT/"joint_b9.pt",weights_only=True)]
    theta = torch.cat([d["theta"] for d in data]).cuda()
    edges = torch.load(ROOT/"relations.pt",map_location=DEVICE,weights_only=True)
    flow = torch.load(ROOT/"joint_flow.pt",map_location=DEVICE,weights_only=True)
    return data,theta,edges,flow


def norm_grad(loss,params):
    grads = torch.autograd.grad(loss,params,retain_graph=True)
    return torch.cat([g.flatten() for g in grads])


def organization(net,z,edges,flow,p):
    fit = edges["fit"]
    idx = torch.randint(len(fit),(128,),device=DEVICE)
    logits = -distance(z[fit[idx]],z[fit])/.18
    logits.scatter_(1,idx[:,None],-1e6)
    horizontal = F.kl_div(logits.log_softmax(1),p[idx],reduction="batchmean")
    weights = flow["rms"][:,0].square()
    valid = (torch.arange(len(weights),device=DEVICE)%4!=3)&(weights.sum(1)>0)
    src = z[16384+flow["source_ids"][valid]]
    vertical = F.kl_div(net.directed(src,z[:8192]).log_softmax(1),
                        F.normalize(weights[valid],p=1,dim=1),reduction="batchmean")
    return horizontal,vertical


def target_output(q,th,bias):
    return activate(q,th)@th[:,770:]+bias


def native_terms(net,dec,theta,z,data,k,mlp,q,truth,mode,sampled):
    bias = data[k]["bias"].cuda()
    original = theta[k*8192:(k+1)*8192]
    config = dec
    if mode=="subset":
        ids = torch.randperm(8192,device=DEVICE)[:6144]
        config,original = dec[ids],original[ids]
    elif mode=="mixed":
        other = 1-k
        ids = torch.randperm(8192,device=DEVICE)[:4096]
        more = torch.randperm(8192,device=DEVICE)[:4096]+8192*other
        config = torch.cat((dec[ids],net.decode(z[more])))
        original = torch.cat((original[ids],theta[more]))
        bias = (bias+data[other]["bias"].cuda())*.5
    elif mode=="region":
        config = sampled
        original = sampled.detach()
    y = target_output(q,original,bias)
    delta = net.generate(config,bias,base_params(mlp))
    out = apply_native(q,mlp,delta)-mlp(q)
    param = sum(relative(a,b) for a,b in zip(delta,truth))/4 if mode=="full" else q.new_zeros(())
    return relative(out,y),param


def main(balance=False):
    prefix = "balanced" if balance else "joint"
    coefficient = .03
    _,_,wrapper,experts = setup()
    data,theta,edges,flow = inputs()
    p = targets(theta[edges["fit"]])
    net = Joint(theta).cuda()
    net.initialize()
    init = {name:val.detach().clone() for name,val in net.named_parameters()}
    train = [d["train"].cuda() for d in data]
    opt = torch.optim.Adam([
        dict(params=net.ae.parameters(),lr=6e-5),dict(params=net.chart.parameters(),lr=.0005),
        dict(params=net.area.parameters(),lr=.0002),dict(params=net.native.parameters(),lr=.0007),
        dict(params=list(net.source.parameters())+list(net.destination.parameters()),lr=.0008)],fused=True)
    with torch.no_grad():
        initial = net.encode(theta)
        report = dict(initial_retrieval=retrieval(initial,edges),initial_flow=flow_scores(net,initial,flow),history=[])
        print("INIT",report,flush=True)
    for step in range(1,901):
        k = (step-1)%3
        task,layer = MODULES[k]
        mlp = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]].mlp
        truth = expert_delta(experts,abc.TASKS_3.index(task),layer)
        sl = slice(k*8192,(k+1)*8192)
        q = train[k][torch.randint(len(train[k]),(256,),device=DEVICE)]
        z = net.encode(theta)
        dec = net.decode(z[sl])
        sampled_z,r = net.sample(z[sl])
        sample = net.decode(sampled_z)
        ind,comp = reconstruction(q,theta[sl],dec)
        local_ind,local_comp = reconstruction(q,theta[sl],sample)
        horizontal,vertical = organization(net,z,edges,flow,p)
        mode = ("full","full","subset","full","mixed","region")[(step-1)//3%6]
        if k==2 and mode=="mixed":
            mode = "full"
        native,param = native_terms(net,dec,theta,z,data,k,mlp,q,truth,mode,sample)
        theta_error = ((transform(dec)-transform(theta[sl]))/net.ae.scale).square().mean()
        fidelity = ind+comp+theta_error+.5*(local_ind+local_comp)+.1*native+.01*param
        org = horizontal+.1*vertical
        if step==1 or step%50==0:
            params = tuple(net.ae.encoder.parameters())
            g1,g2 = norm_grad(fidelity,params),norm_grad(org,params)
            if balance:
                coefficient = float((g1.norm()/g2.norm().clamp_min(1e-10)).clamp(.03,5.))
            g2 = coefficient*g2
            row = dict(step=step,module=k,mode=mode,individual=float(ind.detach()),composition=float(comp.detach()),
                       native=float(native.detach()),param=float(param.detach()),local_ind=float(local_ind.detach()),
                       local_comp=float(local_comp.detach()),radius=float(r.detach().mean()),
                       horizontal=float(horizontal.detach()),vertical=float(vertical.detach()),coefficient=coefficient,
                       fidelity_grad=float(g1.norm()),org_grad=float(g2.norm()),grad_cos=float(F.cosine_similarity(g1,g2,dim=0)))
            print(json.dumps(row),flush=True)
            report["history"].append(row)
        loss = fidelity+coefficient*org
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in (300,600,900):
            with torch.no_grad():
                mu = net.encode(theta)
                stats = dict(retrieval=retrieval(mu,edges),flow=flow_scores(net,mu,flow))
                report[str(step)] = stats
                print("AUDIT",step,stats,flush=True)
                report["updates"] = {n:float((v-init[n]).norm()) for n,v in net.named_parameters()}
                tmp = ROOT/f"{prefix}.tmp"
                torch.save(dict(state=net.state_dict(),step=step,optimizer=opt.state_dict()),tmp)
                tmp.replace(ROOT/f"{prefix}.pt")
                (ROOT/f"{prefix}_train.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--balance",action="store_true")
    main(parser.parse_args().balance)
