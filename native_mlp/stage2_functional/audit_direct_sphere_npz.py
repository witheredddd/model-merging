"""Read-only audit of the pinned F5 256-atom matrix; no RW fitting."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from .direct_functional_stl import exact_cost_matching, random_groups

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    mat=np.load(a.npz,allow_pickle=False)
    d,v,kinds,ids=(mat[key] for key in ("d_func","valid_bidir","kinds","atom_ids"))
    n=len(d);k=(2*n+2)//3
    s_tr,s0=mat["z_trained_sim"],mat["z_step0_sim"]
    res={}
    for name,s in (("trained_cosine",s_tr),("step0_cosine",s0),("random",None)):
        t=time.time()
        groups=exact_cost_matching(np.clip(1-s,0,2),k) if s is not None else random_groups(n,k,np.random.default_rng(4843))
        pairs=[g for g in groups if g[0]!=g[1]]
        evidenced=[(i,j) for i,j in pairs if v[i,j]]
        res[name]={
            "n":n,"k":k,"pairs":len(pairs),
            "cross_private_count":sum(int({kinds[i],kinds[j]}=={1,2}) for i,j in pairs),
            "retrospective_D_func_mean":float(np.mean([d[i,j] for i,j in evidenced])),
            "strong_reference_pairs":[[int(ids[i]),int(ids[j]),float(d[i,j])] for i,j in evidenced if d[i,j]<.9],
            "mean_trained_sim":float(np.mean([s_tr[i,j] for i,j in pairs])),
            "mean_step0_sim":float(np.mean([s0[i,j] for i,j in pairs])),
            "elapsed_seconds":time.time()-t,
            "selected_groups_global_ids":[[int(ids[i])] if i==j else [int(ids[i]),int(ids[j])] for i,j in groups],
        }
    out={"source":"F5 test.unseen NPZ; query D_func is retrospective only; no native fit", "arms":res}
    Path(a.output).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("saved direct-coordinate grouping audit:",a.output)
if __name__=="__main__":main()
