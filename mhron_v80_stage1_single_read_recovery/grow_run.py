"""Gate-aware execution for a single layer, with an H768 fallback on fidelity failure."""
import argparse
import json
import subprocess
import sys
from grow_data import experiment,TASKS,ROOT,gate,selected


def run(script,*args):
    print("RUN",script,*args,flush=True)
    subprocess.run([sys.executable,"-u",script,*map(str,args)],check=True)


def stage(block,dim):
    folder = experiment(block)
    folder.mkdir(exist_ok=True)
    if not (folder/f"H{dim}.pt").exists():
        run("grow_train.py",block,"--dim",dim)
    run("grow_audit.py",block,"--dim",dim)
    return json.loads((folder/f"H{dim}_audit.json").read_text())


def main(block,dim):
    if block>5:
        prior = json.loads((experiment(block-1)/f"H{dim}_audit.json").read_text())
        if not prior["passed"]:
            raise RuntimeError("Previous layer has unresolved gates")
    for task in TASKS:
        if selected(task,block):
            continue
        if not (ROOT/f"stage1/B{block}/{task}_8192/half.json").exists():
            run("grow_stage1.py",task,"--block",block)
        if not selected(task,block) and not (ROOT/f"stage1/B{block}/{task}_8192/relaxed.json").exists():
            run("grow_stage1.py",task,"--block",block)
        if not selected(task,block) and not (ROOT/f"stage1/B{block}/{task}_8192/anneal.json").exists():
            run("grow_stage1.py",task,"--block",block)
    gate(block)
    if not (ROOT/f"B{block}/graph.pt").exists():
        run("grow_graph.py",block)
    if block>5:
        run("grow_flow.py",block)
    result = stage(block,dim)
    failed = any(
        m["fvu"]>.05 or m["native_fvu"]>.05
        or abs(m["functional"]["delta_pp"])>.3
        or abs(m["native"]["delta_pp"])>.3
        for m in result["layers"][str(block)]["tasks"].values()
    )
    if failed and dim==384 and block==5:
        result = stage(block,768)
    print("GATE",block,result["passed"],result["violations"],flush=True)
    if not result["passed"]:
        sys.exit(1)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block",type=int,choices=range(5,13))
    parser.add_argument("--dim",type=int,choices=(384,768),default=384)
    args = parser.parse_args()
    main(args.block,args.dim)
