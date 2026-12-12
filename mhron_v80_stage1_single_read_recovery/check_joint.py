"""Validate exported native blocks, sample geometry and complete joint training."""
import json
import torch
from train_joint import inputs, MODULES
from stage2_data import setup, ROOT, DEVICE, abc
from joint_model import Joint, base_params


@torch.no_grad()
def main():
    _,_,wrapper,_ = setup()
    _,theta,_,_ = inputs()
    reports = json.loads((ROOT/"joint_eval.json").read_text())
    for prefix in ("joint","balanced"):
        state = torch.load(ROOT/f"{prefix}.pt",map_location="cpu",weights_only=True)
        net = Joint(theta).cuda().eval()
        net.load_state_dict(state["state"])
        train = json.loads((ROOT/f"{prefix}_train.json").read_text())
        for group in ("ae.encoder","ae.decoder","chart","source","destination","area","native"):
            assert any(v>0 and k.startswith(group) for k,v in train["updates"].items())
        for k,(task,layer) in enumerate(MODULES):
            key = f"{task}_B{layer+5}"
            saved = torch.load(ROOT/f"{prefix}_{key}.pt",map_location=DEVICE,weights_only=True)
            assert torch.isfinite(saved["theta"]).all()
            assert max(r["lorentz_error"] for r in reports[prefix][key]["region"]) < 1e-4
            block = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]]
            base = base_params(block.mlp)
            dec = net.decode(saved["centers"])
            torch.testing.assert_close(dec,saved["theta"],atol=1e-5,rtol=1e-4)
            params = net.generate(saved["theta"],saved["constant"],base)
            for x,d,y in zip(base,params,saved["weights"]):
                torch.testing.assert_close(x+d,y)
            print("VERIFIED",prefix,key,flush=True)


if __name__=="__main__":
    main()
