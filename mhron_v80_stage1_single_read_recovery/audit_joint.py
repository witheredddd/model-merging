"""Independent reload, functional, generative and end-to-end validation."""
import json
from pathlib import Path
import torch
from torch import nn
from stage2_data import ROOT, DEVICE, abc, setup, terminal, activate
from joint_model import Joint, flow_scores, base_params, apply_native, expert_delta, relative
from train_joint import MODULES, inputs, target_output
from centers import audit, retrieval


class NativeBlock(nn.Module):
    def __init__(self,mlp,delta):
        super().__init__()
        self.mlp = mlp
        self.delta = delta

    def forward(self,h,include_bias=True):
        return apply_native(h,self.mlp,self.delta)


def flatten(delta):
    return torch.cat([x.flatten() for x in delta])


def local(net,z,dec,original,q,bias,mlp,params):
    # A function can change even when its on/off mask stays fixed. Evaluate
    # actual signed contributions, invariant under positive Read rescaling.
    def moments(rows):
        a = activate(q,rows)
        w = rows[:,770:]
        return a,w,a.square().sum(0)*w.square().sum(1)
    def errors(first,second):
        a,w,e = first
        b,v,f = second
        return (e+f-2*(a*b).sum(0)*(w*v).sum(1)).clamp_min(0)
    ref = moments(original)
    center = moments(dec)
    energy = ref[-1]
    eligible = (ref[0]>0).sum(0)>=10
    draws = []
    for _ in range(4):
        sample,r = net.sample(z)
        rows = net.decode(sample)
        fn = moments(rows)
        core = errors(ref,fn)/energy.clamp_min(1e-15)
        movement = errors(center,fn)/energy.clamp_min(1e-15)
        good = (core<=.05) & eligible
        generated = net.generate(rows,bias,base_params(mlp))
        delta = flatten(generated)-flatten(params)
        y = target_output(q,rows,bias)-target_output(q,dec,bias)
        native_change = apply_native(q,mlp,generated)-apply_native(q,mlp,params)
        draws.append(dict(radius=float(r.mean()),supported=int(eligible.sum()),
            valid=float(good[eligible].float().mean()),
            valid_and_changed=float((good & (movement>=1e-4))[eligible].float().mean()),
            median_movement=float(movement[eligible].median()),core_error=float(errors(ref,fn).sum()/energy.sum()),
            native_relative_l2=float(delta.norm()/flatten(params).norm()),
            native_change_error=float(relative(native_change,y)),
            lorentz_error=float((sample[:,0].square()-sample[:,1:].square().sum(1)-1).abs().max())))
    return draws


def configurations(net,theta,decoded,k,data,mlp,q,params):
    start = k*8192
    ids = torch.arange(start,start+8192,device=DEVICE)
    bias = data[k]["bias"].cuda()
    orig = theta[ids]
    active = activate(q,orig).square().sum(0)*orig[:,770:].square().sum(1)
    removed = int(active.argmax())
    configs = dict(remove=(ids[torch.arange(len(ids),device=DEVICE)!=removed],bias),
                   subset=(ids[torch.randperm(8192,device=DEVICE)[:4096]],bias))
    if k!=2:
        other = 1-k
        mix = torch.cat((ids[torch.randperm(8192,device=DEVICE)[:5120]],
                         torch.randperm(8192,device=DEVICE)[:3072]+8192*other))
        configs["mixed"] = mix,(5*bias+3*data[other]["bias"].cuda())/8
    empty = net.generate(orig[:0],bias,base_params(mlp))
    assert flatten(empty).abs().max()==0
    report = dict(empty_max_abs=0,removed_id=removed)
    original = target_output(q,orig,bias)
    anchor = apply_native(q,mlp,params)
    for label,(idx,c) in configs.items():
        generated = net.generate(decoded[idx],c,base_params(mlp))
        expected = target_output(q,theta[idx],c)
        actual = apply_native(q,mlp,generated)
        report[label] = dict(vs_target=float(relative(actual-mlp(q),expected)),
                             change_error=float(relative(actual-anchor,expected-original)))
    return report


@torch.no_grad()
def main():
    enc,heads,wrapper,experts = setup()
    data,theta,edges,flow = inputs()
    runs = {}
    for prefix in ("joint","balanced"):
        ck = torch.load(ROOT/f"{prefix}.pt",map_location="cpu",weights_only=True)
        assert ck["step"]==900
        model = Joint(theta).cuda().eval()
        model.load_state_dict(ck["state"])
        del ck
        mu = model.encode(theta)
        dec = model.decode(mu)
        assert torch.isfinite(dec).all()
        runs[prefix] = model,mu,dec
        print(prefix,retrieval(mu,edges),flow_scores(model,mu,flow),flush=True)
    report = {}
    for k,(task,layer) in enumerate(MODULES):
        task_idx = abc.TASKS_3.index(task)
        key = f"{task}_B{layer+5}"
        mlp = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]].mlp
        cache = abc.build_dev_fp32_cache(wrapper,heads,enc.val_preprocess,experts,task_idx,layer,DEVICE,bs=24)
        context = (wrapper,heads,experts,cache)
        direct = (wrapper,heads,experts,dict(cache,y_base=torch.zeros_like(cache["y_base"])))
        d = data[k]
        sl = slice(k*8192,(k+1)*8192)
        v = d["val"].cuda()
        bias = d["bias"].cuda()
        for prefix,(net,z,dec) in runs.items():
            torch.manual_seed(731)
            result = audit(d,theta[sl],dec[sl],context)
            params = net.generate(dec[sl],bias,base_params(mlp))
            pred = torch.cat([apply_native(q,mlp,params)-mlp(q) for q in v.split(1576)])
            y = torch.cat([target_output(q,dec[sl],bias) for q in v.split(1576)])
            clip = terminal(NativeBlock(mlp,params),direct)
            result["native"] = dict(vs_decoded=float(relative(pred,y)),
                 expert_fvu=float(relative(pred,d["target"].cuda())),clip=clip,
                 param_error=float(relative(flatten(params),flatten(expert_delta(experts,task_idx,layer)))))
            result["region"] = local(net,z[sl],dec[sl],theta[sl],v[:4096],bias,mlp,params)
            result["configs"] = configurations(net,theta,dec,k,data,mlp,v[:4096],params)
            report.setdefault(prefix,{})[key] = result
            print(prefix,key,result["expert_fvu"],result["clip"]["delta_pp"],
                  result["native"]["expert_fvu"],clip["delta_pp"],flush=True)
            torch.save(dict(weights=[(x+y).cpu() for x,y in zip(base_params(mlp),params)],
                            centers=z[sl].cpu(),theta=dec[sl].cpu(),constant=bias.cpu()),
                       ROOT/f"{prefix}_{key}.pt")
            (ROOT/"joint_eval.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        del context,direct,cache


if __name__=="__main__":
    main()
