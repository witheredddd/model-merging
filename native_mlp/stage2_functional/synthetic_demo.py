"""Optional CPU learning diagnostic. Family labels are evaluation ONLY."""
from __future__ import annotations
from argparse import ArgumentParser, Namespace
from pathlib import Path
import json
import torch
from .selftest import fake_data
from .train import run


def main():
    p=ArgumentParser()
    p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--random-atoms",action="store_true",
                   help="harder unrelated random RW atoms rather than known similar-function families")
    a=p.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    data,_=fake_data(families=not a.random_atoms)
    data.provenance["dictionary_ckpt"]="synthetic"
    args=Namespace(seed=13,device="cpu",work_dir=str(Path(a.output).parent),output=a.output,
          layer=10,context=4,query=4,export_context=8,width=64,decoder_width=64,delta_gain=32.,
          lr=3e-4,epochs=a.epochs,batch=6,consistency=.05,eval_per_kind=4,eval_every=10,
          screen_images=4,screen_atoms=8,retrieval_per_kind=2,retrieval_candidates=8)
    out=run(args,synthetic_data=data)
    report=json.loads((out/"report.json").read_text())
    summary={k:v.get("overall") for k,v in report["test"].items()}
    if not a.random_atoms:
        codes=torch.load(out/"functional_coordinates.pt",map_location="cpu",weights_only=True)
        testids=torch.load(out/"test_coordinates_unseen.pt",map_location="cpu",weights_only=True)["atom_ids"]
        z,ids=codes["z"],codes["atom_ids"]
        fam=torch.tensor(data.provenance["synthetic_family_ids"])[ids]
        hits=[]; chance=[]
        for target in testids:
            i=int(torch.where(ids==target)[0][0])
            sim=z[i]@z.T; sim[i]=float("-inf")
            j=int(sim.argmax())
            hits.append(bool(fam[i]==fam[j]))
            chance.append(float(((fam==fam[i]).sum()-1)/(len(ids)-1)))
        summary["family_retrieval_unseen"]={"n":len(hits),"nearest_family_accuracy":sum(hits)/len(hits),
                                           "uniform_candidate_chance":sum(chance)/len(chance)}
    (out/"synthetic_summary.json").write_text(json.dumps(summary,indent=2))
    print("SYNTHETIC RESULT",json.dumps(summary))


if __name__=="__main__":
    main()
