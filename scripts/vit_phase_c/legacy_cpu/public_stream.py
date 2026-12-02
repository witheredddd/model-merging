"""Verify and replay the public MNIST expert one block at a time using CPU."""

import csv
import mmap
import shutil
from zipfile import ZipFile

print("Public replay starting",flush=True)
import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open

from capture import BASE, MN, V1, V3, V4, D, H, SEED, dataset_objects, digest, input_image, load_json, setup_threads
from causal import outcome, paired_rows, reconstruct_sources, write_csv


def embed(x):
    with safe_open(MN,framework="pt",device="cpu") as f:
        w=f.get_tensor("vision_model.embeddings.patch_embedding.weight")
        cls=f.get_tensor("vision_model.embeddings.class_embedding")
        pos=f.get_tensor("vision_model.embeddings.position_embedding.weight")
        z=F.conv2d(x,w,stride=16).flatten(2).transpose(1,2)
        z=torch.cat((cls.expand(len(x),1,D),z),dim=1)+pos
        return F.layer_norm(z,(D,),f.get_tensor("vision_model.pre_layrnorm.weight"),
                            f.get_tensor("vision_model.pre_layrnorm.bias"))


def block(h,depth,remove,f):
    prefix=f"vision_model.encoder.layers.{depth-1}."
    def t(name): return f.get_tensor(prefix+name)
    def ln(x,name): return F.layer_norm(x,(D,),t(name+".weight"),t(name+".bias"))
    def linear(x,name): return F.linear(x,t(name+".weight"),t(name+".bias"))
    batch,tokens,_=h.shape
    first=ln(h,"layer_norm1")
    q,k,v=[linear(first,"self_attn."+p+"_proj").reshape(batch,tokens,H,D//H).transpose(1,2)
           for p in "qkv"]
    y=(((q*.125)@k.transpose(-1,-2)).softmax(-1)@v).transpose(1,2).reshape(batch,tokens,D)
    h=h+linear(y,"self_attn.out_proj")
    pre=linear(ln(h,"layer_norm2"),"mlp.fc1")
    a=pre*torch.sigmoid(1.702*pre)
    w=t("mlp.fc2.weight")
    residual=F.linear(a,w,t("mlp.fc2.bias"))
    for row,ix in remove:
        residual[row]=residual[row]-F.linear(a[row].index_select(-1,ix),w.index_select(1,ix))
    return h+residual


def finish(cls,projection):
    with safe_open(MN,framework="pt",device="cpu") as f:
        hidden=F.layer_norm(cls,(D,),f.get_tensor("vision_model.post_layernorm.weight"),
                           f.get_tensor("vision_model.post_layernorm.bias"))
    return hidden@projection


@torch.inference_mode()
def main():
    setup_threads()
    output=V4/"run"
    cache=output/"public_replay_stage.npz"
    _,source=reconstruct_sources(output)
    groups=source["public_MNIST"]
    selected=load_json(output/"causal_splits.json")["DTD"]["test"]
    target_dir=output/"public_replay"
    target_dir.mkdir(exist_ok=True)
    stages=sorted(target_dir.glob("layer_*.npy"))
    if not stages and cache.exists():
        with np.load(cache) as z:
            last=int(z["depth"])
        bundle=target_dir/f"layer_{last:02d}.npy"
        tmp=bundle.with_suffix(".partial")
        with ZipFile(cache) as src,src.open("states.npy") as member,tmp.open("wb") as dest:
            shutil.copyfileobj(member,dest,length=2**20)
        tmp.replace(bundle)
        stages=[bundle]
    if not stages:
        assert digest(MN)==load_json(V1/"run/protocol.json")["weights"]["MNIST"]["sha256"]
        manifest=load_json(output/"samples.json")
        data,prep=dataset_objects()
        inputs=[manifest["rows"][0],*selected]
        states=np.stack([embed(input_image(data,prep,r)).numpy() for r in inputs])
        np.save(target_dir/"layer_00.npy",states)
        print("Recorded public expert embedding for",len(states),"images",flush=True)
        return
    else:
        prev=int(stages[-1].stem.split("_")[-1])
        states=np.load(stages[-1],mmap_mode="r")
        depth=prev+1
        if depth<=12:
            first=min(s["layer"] for s in groups)
            edits=[(i+1,torch.tensor(s["neurons"],dtype=torch.long))
                   for i,s in enumerate(groups) if s["layer"]==depth]
            n_paths = 1 + len(groups) if depth >= first else 1
            dest=target_dir/f"layer_{depth:02d}.npy"
            tmp=dest.with_suffix(".partial")
            replacement=np.lib.format.open_memmap(tmp,"w+",dtype=np.float32,
                shape=(len(states),n_paths,states.shape[-2],D))
            masks=dict(edits)
            with safe_open(MN,framework="pt",device="cpu") as f:
                for i,a in enumerate(states):
                    for j in range(n_paths):
                        src=0 if depth==first else j
                        h=torch.from_numpy(a[src:src+1].copy())
                        remove=[(0,masks[j])] if j in masks else []
                        replacement[i,j]=block(h,depth,remove,f)[0].numpy()
                    if (i+1)%7==0:
                        replacement.flush()
                        if hasattr(replacement._mmap,"madvise"):
                            replacement._mmap.madvise(mmap.MADV_DONTNEED)
                        print("Public replay block",depth,"image",i+1,flush=True)
            replacement.flush()
            del replacement
            tmp.replace(dest)
            print("Recorded public expert block",depth,"for",len(states),"images",flush=True)
            return
    p=torch.load(BASE,map_location="cpu",mmap=True,weights_only=True)["visual.proj"].clone()
    z=finish(torch.from_numpy(states[:,:,0,:].copy()),p)
    expected=np.load(output/"public_MNIST"/"output.npy",mmap_mode="r")[0].copy()
    assert np.allclose(z[0,0].numpy(),expected,atol=3e-5,rtol=1e-4)
    print("Validated native output against completed C1 cached logits",
          np.max(np.abs(z[0,0].numpy()-expected)),flush=True)
    with np.load(V3/"cache"/"DTD.npz") as f:
        w,b=torch.tensor(f["text_w"]),torch.tensor(f["text_b"])
    gathered=[[outcome(zi,w,b,row["label"]) for zi in results] for row,results in zip(selected,z[1:])]
    values=np.asarray(gathered)
    rng=np.random.default_rng(SEED+87)
    result=[]
    for i,g in enumerate(groups,1):
        result.extend(paired_rows(values[:,0],values[:,i],rng,task="DTD",model="public_MNIST",
                                  group_source_model="public_MNIST",source=g["group"],contrast="ablation_vs_ref"))
    with (output/"causal"/"public_MNIST"/"interventions.csv").open() as f:
        for r in csv.DictReader(f):
            if r["contrast"]=="ablation_vs_ref":
                result.append({k:r[k] for k in ("task","model","source","contrast","metric","n",
                                                 "value","delta","ci95_low","ci95_high")}|
                              {"group_source_model":"public_MNIST"})
    write_csv(output/"readout_part_public_MNIST.csv",result)


if __name__=="__main__":
    main()
