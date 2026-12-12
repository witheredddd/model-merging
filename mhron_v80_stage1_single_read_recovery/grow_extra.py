"""Prepare missing ViT-B/16 Phase 0 experts and Stage I inputs in isolated paths."""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

import adjacent
from adjacent import abc
import stage1_single_read_support as support

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"mhron_v40"))
import phase0_experts_and_audit as phase0

ROOT = Path("growth")
DEVICE = torch.device("cuda")


def prepare(task):
    folder = ROOT/"experts"
    folder.mkdir(exist_ok=True,parents=True)
    report = folder/f"{task}.json"
    if report.exists():
        return
    torch.manual_seed(42)
    enc,heads = phase0.load_clip_and_heads((task,),device=DEVICE)
    ds = phase0.load_val_datasets(enc.train_preprocess,(task,),batch_size=64)[task]
    wrapper = phase0.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=phase0.DEFAULT_BLOCKS).cuda().eval()
    _,meta = phase0.train_pure_mlp_expert(task,wrapper,heads[task],ds,DEVICE,1200,2e-5,.01,200,str(folder))
    assert meta["best_step"]>0 and meta["export_pred_agree"]==1
    meta["sha256"] = abc.sha256_file(meta["ckpt_path"])
    report.write_text(json.dumps(meta,indent=2))


def load_expert(task):
    meta = json.loads((ROOT/"experts"/f"{task}.json").read_text())
    assert abc.sha256_file(meta["ckpt_path"]) == meta["sha256"]
    payload = torch.load(meta["ckpt_path"],map_location="cpu",weights_only=False)
    assert payload["task"]==task and tuple(payload["block_indices"])==abc.DEFAULT_BLOCKS
    return {k:v.float().cuda().unsqueeze(0) for k,v in payload["deltas"].items()}


@torch.no_grad()
def split(wrapper,ds,indices,expert):
    loader = DataLoader(Subset(ds,indices.tolist()),batch_size=24,num_workers=2)
    hs,ys = [],[]
    for batch in loader:
        imgs = batch["images"] if isinstance(batch,dict) else batch[0]
        hb4 = wrapper.extract_b4(imgs.cuda().float(),use_bf16=False)
        h = abc.forward_to_block_ln2_fp32(wrapper,hb4,expert,0,abc.LAYER)
        y = support.compute_target_diff_fp32(wrapper,h,expert,0,abc.LAYER)
        hs.append(h)
        ys.append(y)
    return torch.cat(hs).flatten(0,1),None,torch.cat(ys).flatten(0,1)


def extract(task,block):
    abc.disable_tf32()
    torch.manual_seed(42)
    support.TASKS_3 = (task,)
    abc.TASK = 0
    enc,heads = abc.load_clip_and_heads((task,),device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    expert = load_expert(task)
    ds = support.load_val_datasets(enc.val_preprocess,(task,),num_workers=0)[task].train_dataset
    order = torch.randperm(len(ds),generator=torch.Generator().manual_seed(42))
    # Keep the independent relation test split out of new Stage I training.
    exclude = torch.randperm(len(ds),generator=torch.Generator().manual_seed(137))[:96]
    order = order[~torch.isin(order,exclude)]
    train_ids,val_ids = order[196:8196],order[:196]
    assert len(val_ids)==196 and not torch.isin(train_ids,val_ids).any()
    data = split(wrapper,ds,train_ids,expert)
    val = split(wrapper,ds,val_ids,expert)
    cache = abc.build_dev_fp32_cache(wrapper,heads,enc.val_preprocess,expert,0,abc.LAYER,DEVICE,bs=24)
    print("OWN",task,len(train_ids),len(val_ids),flush=True)
    if not (adjacent.ROOT/f"{task}_8192/half.json").exists():
        adjacent.run(task,8192,data,val,(wrapper,heads,expert,cache))


if __name__=="__main__":
    prepare(sys.argv[1])


