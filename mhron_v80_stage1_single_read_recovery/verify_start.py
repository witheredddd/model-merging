"""Check learned centers, unseen block, native direct replacement and saved flow."""
import copy
import json
import torch
from stage2_data import ROOT, TASKS, DEVICE, setup, abc, load_stage1, terminal
from full_relation import Chart
from centers import LorentzAE, audit
from relations import load_data


class Native(torch.nn.Module):
    def __init__(self,mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self,h,include_bias=True):
        return self.mlp(h)


@torch.no_grad()
def main():
    enc,heads,wrapper,experts = setup()
    theta = torch.cat([load_data(t)["theta"] for t in TASKS]).cuda()
    model = LorentzAE(theta).cuda()
    chart = Chart().cuda()
    state = torch.load(ROOT/"full_relation.pt",weights_only=True)
    chart.load_state_dict(state["chart"])
    model.load_state_dict(state["model"])
    z = chart(model.encode(theta))
    assert torch.equal(z,state["z"])
    assert torch.equal(model.decode(chart.inverse(z)),state["theta"])
    report = {}
    for task in TASKS:
        mlp = copy.deepcopy(wrapper.visual.transformer.resblocks[wrapper.block_indices[5]].mlp)
        mlp.load_state_dict(torch.load(ROOT/f"native_{task}.pt",weights_only=True))
        cache = abc.build_dev_fp32_cache(wrapper,heads,enc.val_preprocess,experts,
                    abc.TASKS_3.index(task),5,DEVICE,bs=24)
        cache["y_base"].zero_()
        direct = terminal(Native(mlp),(wrapper,heads,experts,cache))
        report[task] = direct
        print(task,direct,flush=True)
        del cache
    abc.TASK = abc.TASKS_3.index("Cars")
    abc.LAYER = 4
    probe = abc.build_or_load_probe_b4_v71(wrapper,enc.val_preprocess,experts,DEVICE,
                                          cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    (h,_,target),_ = abc.collect(wrapper,experts,probe,"val_b_fp")
    original,bias,source,record = load_stage1("Cars",9)
    assert record["m1_gate_passed"]
    frozen = torch.cat([source(x) for x in h.split(1576)])
    centers = chart(model.encode(original))
    decoded = model.decode(chart.inverse(centers))
    cache = abc.build_dev_fp32_cache(wrapper,heads,enc.val_preprocess,experts,abc.TASK,4,DEVICE,bs=24)
    report["unseen_Cars_B9"] = audit(dict(val=h,bias=bias,target=target,frozen=frozen),
                                      original,decoded,(wrapper,heads,experts,cache))
    for name in ("B9_B10","B10_B11"):
        graph = torch.load(ROOT/f"{name}.pt",weights_only=True)
        assert graph["rms"].shape == (16,2,8192)
        assert torch.isfinite(graph["signed_mean"]).all()
    print(report["unseen_Cars_B9"],flush=True)
    (ROOT/"verify.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
