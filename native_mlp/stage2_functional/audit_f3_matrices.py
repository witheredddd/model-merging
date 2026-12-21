"""Reproduce F3 diagnostics from published NPZ files; no model weights required."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

def main():
    p=argparse.ArgumentParser()
    p.add_argument("npz",nargs="+")
    p.add_argument("--output",required=True)
    args=p.parse_args()
    out={}
    for file in args.npz:
        with np.load(file) as d:
            k=d["kinds"]; D=d["d_func"]; v=d["valid_bidir"]; n=len(k)
            off=~np.eye(n,dtype=bool); cross=(k[:,None]==1)&(k[None,:]==2)&v
            entry={"n":n,"functional_distance_quantiles":np.quantile(D[off&v],[0.05,0.5,0.95]).tolist()}
            for name in ("z_step0_sim","z_trained_sim"):
                G=d[name].astype(np.float64)
                eig=np.linalg.eigvalsh(G)[::-1].clip(0);eig/=eig.sum()
                ev=G[off]
                e={"off_diagonal_cos_mean":float(ev.mean()),"off_diagonal_cos_std":float(ev.std()),
                   "participation_rank":float(1/(eig@eig)),"top6_energy":float(eig[:6].sum()),
                   "top10_energy":float(eig[:10].sum()),"frac_abs_cos_gt_0_5":float((np.abs(ev)>.5).mean()),
                   "pair_calibration_mse":float(((G[v]-(1-D[v]))**2).mean()),
                   "cross_cos_gt_0_9":int(((G>.9)&cross).sum()),
                   "cross_cos_gt_0_9_and_dfunc_gt_0_95":int(((G>.9)&cross&(D>.95)).sum())}
                entry[name]=e
            a=np.flatnonzero(k==1);b=np.flatnonzero(k==2)
            if min(len(a),len(b))>=24:
                ss={}
                for label,x,y in (("original_first24",a[:24],b[:24]),("full_private",a,b)):
                    ix=np.ix_(x,y); dv=D[ix]; va=v[ix]
                    m={"min_dfunc":float(dv[va].min()),"n_pairs_dfunc_lt_0_9":int((va&(dv<.9)).sum())}
                    for name in ("z_step0_sim","z_trained_sim","dfunc_reference"):
                        s=-dv if name=="dfunc_reference" else d[name][ix]
                        i,j=linear_sum_assignment(-np.where(va,s,-1e6))
                        keep=va[i,j]
                        m[name]={"n_assigned":int(len(i)),"n_evidenced":int(keep.sum()),
                                 "mean_dfunc":float(dv[i,j][keep].mean())}
                    ss[label]=m
                entry["forced_bipartite_diagnostic"]=ss
            out[Path(file).name]=entry
    Path(args.output).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":main()
