"""Run the existing C recipe on one task/block with isolated outputs."""
import argparse
from pathlib import Path

import torch
import adjacent
from adjacent import abc

TASKS = ("MNIST","Cars","DTD")


def main(task,block):
    abc.LAYER = adjacent.LAYER = block - 5
    adjacent.ROOT = Path(f"growth/stage1/B{block}")
    folder = adjacent.ROOT/f"{task}_8192"
    if (folder/"half.json").exists():
        from grow_data import selected
        if selected(task,block) or (folder/"anneal.json").exists():
            return
    adjacent.main(task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=TASKS)
    parser.add_argument("--block",type=int,default=5,choices=range(5,13))
    args = parser.parse_args()
    main(args.task,args.block)



