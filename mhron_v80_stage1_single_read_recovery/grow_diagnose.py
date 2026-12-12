"""Disaggregate held-out reconstruction by token type without inspecting labels."""
import torch
from grow_data import ROOT, abc, DEVICE


@torch.no_grad()
def main():
    abc.disable_tf32()
    enc,_ = abc.load_clip_and_heads((),device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    bank = abc.load_phase0_experts(device=DEVICE)
    probe = abc.build_or_load_probe_b4_v71(wrapper,enc.val_preprocess,bank,DEVICE,
        cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    abc.LAYER = 0
    for task in ("DTD","Cars","MNIST"):
        abc.TASK = abc.TASKS_3.index(task)
        (q,_,y),_ = abc.collect(wrapper,bank,probe,"val_b_fp")
        for path in sorted((ROOT/f"stage1/B5/{task}_8192").glob("*.pt")):
            s = torch.load(path,weights_only=True,map_location="cpu")["state_dict"]
            model = abc.Transcoder(8192,s["x_scale"].cuda(),s["y_scale"].cuda())
            model.load_state_dict(s)
            err = (torch.cat([model(x) for x in q.split(1576)])-y).view(-1,197,768)
            ref = y.view(-1,197,768)
            print(task,path.stem,"CLS",float(err[:,0].square().sum()/ref[:,0].square().sum()),
                  "patch",float(err[:,1:].square().sum()/ref[:,1:].square().sum()),flush=True)


if __name__=="__main__":
    main()
