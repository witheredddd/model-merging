from __future__ import annotations
import argparse


def main():
    p=argparse.ArgumentParser(description="F1: one native atom = one learned spherical function")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("selftest",help="CPU synthetic invariants and backward smoke test")
    r=sub.add_parser("train",help="Train on exact frozen Cars/MNIST B10 native interventions")
    r.add_argument("--work-dir",default="./native_mlp/outputs/native_mlp")
    r.add_argument("--dictionary-ckpt",default=None)
    r.add_argument("--output",default=None)
    r.add_argument("--device",default=None)
    r.add_argument("--layer",type=int,default=10,choices=range(1,12))
    r.add_argument("--seed",type=int,default=42)
    # Pilot defaults, explicitly enlarge only after verifying real functional prediction.
    r.add_argument("--max-private",type=int,default=64,help="candidate atoms per private group; 0=all")
    r.add_argument("--max-shared",type=int,default=32,help="shared candidates; 0=all")
    r.add_argument("--train-images",type=int,default=128,help="physical pictures per dataset for train")
    r.add_argument("--val-images",type=int,default=48,help="pictures per dataset EACH for val context and query")
    r.add_argument("--test-images",type=int,default=48,help="pictures per dataset EACH for test context and query")
    r.add_argument("--active-threshold",type=float,default=0.15)
    r.add_argument("--context",type=int,default=4,help="pictures per independent context view")
    r.add_argument("--query",type=int,default=4)
    r.add_argument("--export-context",type=int,default=16)
    r.add_argument("--batch",type=int,default=8,help="atoms per optimizer update")
    r.add_argument("--epochs",type=int,default=80,help="equal per-atom exposures per epoch")
    r.add_argument("--lr",type=float,default=3e-4)
    r.add_argument("--consistency",type=float,default=.05,help="only same-atom consistency; no repulsion")
    r.add_argument("--width",type=int,default=128)
    r.add_argument("--decoder-width",type=int,default=256)
    r.add_argument("--delta-gain",type=float,default=32.)
    r.add_argument("--capture-batch",type=int,default=16)
    r.add_argument("--screen-images",type=int,default=4)
    r.add_argument("--screen-atoms",type=int,default=32)
    r.add_argument("--eval-every",type=int,default=5)
    r.add_argument("--eval-per-kind",type=int,default=16,help="seen eval cap per kind; 0=all")
    r.add_argument("--retrieval-per-kind",type=int,default=12,help="target count per kind; 0=all")
    r.add_argument("--retrieval-candidates",type=int,default=16,help="sampled candidates for exact substitution")
    a=p.parse_args()
    if a.command=="selftest":
        from .selftest import run_selftest
        run_selftest()
    else:
        if any(getattr(a,k)<=0 for k in ("epochs","batch","context","query","width","decoder_width",
                           "train_images","val_images","test_images","export_context","capture_batch","screen_images",
                           "screen_atoms","eval_every","retrieval_candidates")):
            p.error("positive lengths/budgets required")
        if a.width%4 or min(a.lr,a.delta_gain,a.active_threshold)<=0 or a.consistency<0:
            p.error("invalid numerical config")
        if min(a.max_private,a.max_shared,a.eval_per_kind,a.retrieval_per_kind)<0:
            p.error("negative caps not allowed")
        from .train import run
        print("Saved F1 artifacts:",run(a))


if __name__=="__main__":
    main()
