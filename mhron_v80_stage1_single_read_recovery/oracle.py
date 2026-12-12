"""Native realization diagnostic. Only base and a callable delta target are needed for fitting."""
import copy
import json
import torch
from torch import nn
from stage2_data import setup, ROOT, TASKS, DEVICE, abc, terminal, load_stage1
from relations import load_data


class Delta(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.native = copy.deepcopy(base).requires_grad_(True)

    def forward(self,h,include_bias=True):
        return self.native(h)-self.base(h)


@torch.no_grad()
def project(model, q, delta):
    m = model.native
    hidden = m.gelu(m.c_fc(q))
    residual = delta - model(q)
    mean = hidden.mean(0)
    offset = residual.mean(0)
    hidden -= mean
    gram = hidden.T @ hidden
    gram.diagonal().add_(gram.diagonal().mean()*.001)
    step = torch.linalg.solve(gram.double(),(hidden.T @ (residual-offset)).double()).float()
    m.c_proj.weight.add_(step.T)
    m.c_proj.bias.add_(offset-mean@step)


@torch.no_grad()
def score(model,d,context):
    v = d["val"].cuda()
    y = model(v)
    expert = d["target"].cuda()
    stage1 = d["frozen"].cuda()
    return dict(vs_stage1=float((y-stage1).square().sum()/stage1.square().sum()),
                expert_fvu=float((y-expert).square().sum()/expert.square().sum()),
                clip=terminal(model,context))


def main():
    enc,heads,wrapper,experts = setup()
    block = wrapper.visual.transformer.resblocks[wrapper.block_indices[5]]
    assert isinstance(block.ls_2,nn.Identity)
    report = {}
    for task in TASKS:
        d = load_data(task)
        q = d["train"].cuda()
        _,_,frozen,_ = load_stage1(task)
        delta = torch.cat([frozen(h) for h in q.split(1576)])
        context = (wrapper,heads,experts,abc.build_dev_fp32_cache(wrapper,heads,enc.val_preprocess,experts,
                    abc.TASKS_3.index(task),5,DEVICE,bs=24))
        model = Delta(block.mlp)
        assert model.native.c_fc.out_features == 3072
        assert model(q[:64]).abs().max()==0
        project(model,q,delta)
        result = dict(activation=type(model.native.gelu).__name__,fixed_read=score(model,d,context))
        opt = torch.optim.Adam(model.native.parameters(),lr=2e-5,fused=True)
        for step in range(1200):
            ids = torch.randint(len(q),(1024,),device=DEVICE)
            loss = (model(q[ids])-delta[ids]).square().mean()/delta[ids].square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%300==0:
                print(task,step,float(loss),flush=True)
        project(model,q,delta)
        result["optimized"] = score(model,d,context)
        report[task] = result
        print(task,result,flush=True)
        torch.save(model.native.state_dict(),ROOT/f"native_{task}.pt")
        (ROOT/"oracle.json").write_text(json.dumps(report,indent=2))
        del context


if __name__=="__main__":
    main()
