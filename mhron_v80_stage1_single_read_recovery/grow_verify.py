"""B5 only. Full development split. Re-evaluate frozen checkpoints without parameter updates."""
import json
import torch
from grow_data import TASKS,ROOT,DEVICE,WIDTH,abc,experts,frozen
from grow_model import Growth,execute,activation,native,individual
from grow_train import team,relative
import stage1_single_read_support as sup

@torch.no_grad()
def main():
    torch.manual_seed(244)
    abc.disable_tf32()
    sup.TASKS_3 = TASKS
    folder = ROOT/"B5"
    graph = torch.load(folder/"graph.pt",map_location=DEVICE,weights_only=True)
    assert list(graph["hashes"])==[frozen(t,5)[2] for t in TASKS]
    enc,_ = abc.load_clip_and_heads((),device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    mlp = wrapper.visual.transformer.resblocks[wrapper.block_indices[0]].mlp
    bank = experts()
    models = {}
    for path in (folder,folder/"calibrated"):
        for dim in (384,768):
            name = path/f"H{dim}.pt"
            if not name.exists():
                continue
            obj = torch.load(name,map_location=DEVICE,weights_only=True)
            net = Growth(graph["theta"],dim).cuda()
            net.load_state_dict(obj["model"])
            models[str(name.relative_to(folder))] = (net.eval(),obj["radius"][5])
            del obj
    results = {}
    for t,task in enumerate(TASKS):
        ds = sup.load_val_datasets(enc.val_preprocess,[task],batch_size=128,num_workers=2)[task].test_dataset
        loader = torch.utils.data.DataLoader(ds,batch_size=24,num_workers=2,shuffle=False)
        th = graph["theta"][t*WIDTH:(t+1)*WIDTH]
        bias = graph["bias"][t]
        ctx = torch.load(folder/f"{task}.pt",weights_only=True)["h"]
        cal = ctx[:16].cuda().transpose(0,1).flatten(0,1)[::3]
        settings = {"StageI":(th,None)}
        for tag,(net,radii) in models.items():
            mu,axes = net.encode(th,region=True)
            rows = net.decode(mu)
            settings[tag] = rows,net.solve(rows,bias,mlp,cal)
        totals = {tag:torch.zeros(9,dtype=torch.float64,device=DEVICE) for tag in settings}
        for batch in loader:
            images = batch["images"] if isinstance(batch,dict) else batch[0]
            x = wrapper.extract_b4(images.cuda().float(),use_bf16=False).float()
            h = abc.forward_to_block_ln2_fp32(wrapper,x,bank,t,0).flatten(0,1)
            for q in h.split(1536):
                target = sup.compute_target_diff_fp32(wrapper,q,bank,t,0)
                base = mlp(q)
                frozen_y = execute(q,th,bias)
                for name,(rows,pars) in settings.items():
                    a = activation(q,rows)
                    y = a@rows[:,770:]+bias
                    generated = native(q,pars,mlp)-base if pars is not None else y
                    err,en = individual(q,th,rows)
                    totals[name] += torch.stack([target.square().sum(),(y-target).square().sum(),
                        (generated-target).square().sum(),(generated-y).square().sum(),y.square().sum(),
                        (a>0).sum(),err.sum(),en.sum(),(frozen_y-y).square().sum()])
        results[task] = {}
        for name,value in totals.items():
            energy,f,n,impl,dec,l0,err,en,comp = value.tolist()
            results[task][name] = dict(n=len(ds),functional_fvu=f/energy,mean_l0=l0/(197*len(ds)),
                                       primitive=err/en,composition=comp/totals["StageI"][4].item())
            if name!="StageI":
                results[task][name].update(native_fvu=n/energy,native_implementation=impl/dec)
        print(task,results[task],flush=True)
        (folder/"full_dev.json").write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
