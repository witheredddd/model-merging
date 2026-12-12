"""Select only passing frozen Stage I modules. Cache disjoint public environments."""
import json
from pathlib import Path
import torch
import stage1_single_read_support as support
from grow_stage1 import TASKS, abc
DEVICE = torch.device("cuda")

ROOT = Path("growth")
WIDTH = 8192

def experiment(block):
    import os
    return ROOT/f"B{block}"/("calibrated" if os.environ.get("GROW_CAL")=="1" else "")


def selected(task, block):
    folder = ROOT/f"stage1/B{block}/{task}_8192"
    options = []
    files = list(folder.glob("*.json"))
    if task=="DTD" and block==5:
        files += list((ROOT/"stage1/B5_seed84/DTD_8192").glob("*.json"))
    for f in files:
        r = json.loads(f.read_text())
        m = r["metrics"]
        assert r["task"]==task and r["block"]==block and r["width"]==WIDTH
        if r["m1_gate_passed"] and m["fvu"]<=.05 and abs(m["clip"]["delta_pp"])<=.3 and m["canonical_gate_match"] and m["canonical_max_abs_error"]<1e-4:
            options.append((m["fvu"],f,r))
    return min(options,default=None)


def gate(block):
    missing = [t for t in TASKS if selected(t,block) is None]
    if missing:
        raise RuntimeError(f"B{block} missing passing M1 reports: {missing}")


def frozen(task,block):
    _,path,report = selected(task,block)
    checkpoint = path.with_suffix(".pt")
    assert abc.sha256_file(str(checkpoint))==report["sha256"]
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert state["m1_gate_passed"] and state["task"]==task
    th = state["theta"].clone()
    s = state["state_dict"]
    th[:,:768] /= s["x_scale"]
    th[:,770:] *= s["y_scale"]
    assert torch.isfinite(th).all() and (th[:,769]>0).all()
    return th,s["out_bias"]*s["y_scale"],report["sha256"]


def experts():
    original = abc.load_phase0_experts(device=DEVICE)
    order = [abc.TASKS_3.index(t) for t in TASKS]
    return {k:original[k][order] for k in ("dW1","db1","dW2","db2")}

def atomic(data,path):
    tmp = path.with_suffix(".tmp")
    torch.save(data,tmp)
    tmp.replace(path)


@torch.no_grad()
def prepare():
    abc.disable_tf32()
    enc,_ = abc.load_clip_and_heads((),device=DEVICE)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual,block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    folder = ROOT/"probes"
    folder.mkdir(parents=True,exist_ok=True)
    for task in TASKS:
        path = folder/f"{task}.pt"
        if path.exists():
            continue
        ds = support.load_val_datasets(enc.val_preprocess,(task,),num_workers=0)[task]
        train = ds.train_dataset
        # First 64 training indices (seed 137) were used for B10 diagnostics.
        order = torch.randperm(len(train),generator=torch.Generator().manual_seed(137))
        test = torch.randperm(len(ds.test_dataset),generator=torch.Generator().manual_seed(375))[:32]
        groups = dict(A=order[64:80],B=order[80:96],own=order[96:224],audit=test)
        assert len(torch.unique(torch.cat([groups[k] for k in ("A","B","own")])))==160
        result = dict(indices=groups)
        for name,ids in groups.items():
            dataset = ds.test_dataset if name=="audit" else train
            chunks = []
            for chunk in ids.split(16):
                items = [dataset[int(i)] for i in chunk]
                imgs = torch.stack([x["images"] if isinstance(x,dict) else x[0] for x in items]).cuda()
                chunks.append(wrapper.extract_b4(imgs,use_bf16=False).float().cpu())
            result[name] = torch.cat(chunks,1)
        atomic(result,path)
        print("PROBES",task,flush=True)


if __name__=="__main__":
    prepare()
