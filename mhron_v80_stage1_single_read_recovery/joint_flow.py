"""Directed ablation evidence from native residual states, Cars only."""

import json
import torch
from torch.nn import functional as F
from stage2_data import ROOT, DEVICE, abc, load_stage1, setup


@torch.no_grad()
def main():
    enc,_,wrapper,experts = setup()
    probe = abc.build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, DEVICE,
                                           cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    task = abc.TASKS_3.index("Cars")
    ids = probe["train_rec"]
    ids = ids[probe["dom"][ids]==task]
    all_ids = ids.clone()
    ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(42))[:64]]
    x = probe["hb4"][:,ids].cuda().float()
    results = {}
    abc.TASK = task
    abc.LAYER = 4
    selected = all_ids[:512]
    (train,_,_),_ = abc.collect(wrapper,experts,dict(probe,train_rec=selected),"train_rec")
    (val,_,target),_ = abc.collect(wrapper,experts,probe,"val_b_fp")
    theta,bias,frozen,_ = load_stage1("Cars",9)
    torch.save(dict(theta=theta.cpu(),bias=bias.cpu(),train=train.cpu(),val=val.cpu(),target=target.cpu(),
                    frozen=torch.cat([frozen(x) for x in val.split(1576)]).cpu()), ROOT/"joint_b9.pt")
    for layer in range(5):
        block = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]]
        x = x + block.ls_1(block.attention(block.ln_1(x)))
        h = block.ln_2(x)
        mlp = block.mlp
        u = F.linear(h,mlp.c_fc.weight+experts["dW1"][task,layer],mlp.c_fc.bias+experts["db1"][task,layer])
        x = x + block.ls_2(F.linear(mlp.gelu(u),mlp.c_proj.weight+experts["dW2"][task,layer],
                                     mlp.c_proj.bias+experts["db2"][task,layer]))
        if layer < 4:
            continue
        source = layer+5
        _,_,src,rs = load_stage1("Cars",source)
        _,_,dst,rd = load_stage1("Cars",source+1)
        next_block = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer+1]]
        def downstream(residual):
            mid = residual + next_block.ls_1(next_block.attention(next_block.ln_1(residual)))
            inp = next_block.ln_2(mid)/dst.x_scale
            pre = F.linear(inp,dst.read,dst.bias)
            return pre*(pre>dst.log_tau.exp())
        a = src.compute(h/src.x_scale)[1]
        reference = downstream(x)
        weight = src.write*src.y_scale
        energy = a[:,:32].square().sum((0,1))*weight.square().sum(1)
        frequency = (a[:, :32]>0).sum((0,1))
        pool = torch.where(energy>0)[0]
        rng = torch.Generator().manual_seed(177)
        chosen = []
        for order in (energy.argsort(descending=True), frequency.argsort(descending=True),
                      frequency.argsort(), pool[torch.randperm(len(pool),generator=rng)]):
            available = order[(energy[order]>0) & ~torch.isin(order,torch.tensor(chosen,device=DEVICE,dtype=torch.long))]
            chosen.extend(available[:48].tolist())
        candidates = torch.tensor(chosen,device=DEVICE)
        assert len(candidates) == 192
        scores, shifts = [], []
        for i in candidates:
            diff = reference-downstream(x-a[:,:,i,None]*weight[i])
            scores.append(diff.square().view(197,2,32,-1).mean((0,2)).sqrt())
            shifts.append(diff.view(197,2,32,-1).mean((0,2)))
        score = torch.stack(scores)
        shift = torch.stack(shifts)
        key = f"B{source}_B{source+1}"
        top = score.topk(16,dim=-1).indices
        hit = (top[:,0,:,None]==top[:,1,None,:]).any(2).float().mean()
        results[key] = dict(source_pass=rs["m1_gate_passed"],dest_pass=rd["m1_gate_passed"],
                            recall16=float(hit),sources=candidates.tolist(),mean_peak=float(score[:,1].amax(1).mean()))
        torch.save(dict(source_ids=candidates, image_ids=ids, rms=score, signed_mean=shift),ROOT/"joint_flow.pt")
        print(key,results[key],flush=True)
    (ROOT/"joint_flow.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()

