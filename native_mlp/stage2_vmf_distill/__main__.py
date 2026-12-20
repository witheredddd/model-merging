"""CLI entrypoint for V1 Spherical Neural Process on Cars B10 + MNIST B10."""
from __future__ import annotations

import argparse
import json


def main():
    parser = argparse.ArgumentParser(prog='python -m native_mlp.stage2_vmf_distill')
    sub = parser.add_subparsers(dest='command', required=True)

    sub.add_parser('selftest', help='Verify vMF normalizer/A_d/KL/rsample, symmetric SSW, and V1 SNP')

    pp = sub.add_parser('profile', help='Run 200-step V1 Spherical Neural Process profiling gate')
    pp.add_argument('--work-dir', default='/root/autodl-tmp/native_mlp/outputs/native_mlp')
    pp.add_argument('--steps', type=int, default=200)
    pp.add_argument('--episodes-per-step', type=int, default=16)
    pp.add_argument('--n-ctx', type=int, default=8)
    pp.add_argument('--n-qry', type=int, default=4)
    pp.add_argument('--n-mc', type=int, default=2)
    pp.add_argument('--lr', type=float, default=1e-3)
    pp.add_argument('--lambda-s', type=float, default=0.15)
    pp.add_argument('--seed', type=int, default=42)

    pr = sub.add_parser('run-b10', help='Run full V1 Spherical Neural Process & 5 mandatory validations')
    pr.add_argument('--work-dir', default='/root/autodl-tmp/native_mlp/outputs/native_mlp')
    pr.add_argument('--total-steps', type=int, default=3200)
    pr.add_argument('--episodes-per-step', type=int, default=16)
    pr.add_argument('--n-ctx', type=int, default=8)
    pr.add_argument('--n-qry', type=int, default=4)
    pr.add_argument('--n-mc', type=int, default=2)
    pr.add_argument('--lr', type=float, default=1e-3)
    pr.add_argument('--lambda-s', type=float, default=0.15)
    pr.add_argument('--beta-max', type=float, default=0.005)
    pr.add_argument('--val-every', type=int, default=400)
    pr.add_argument('--seed', type=int, default=42)
    pr.add_argument('--run-tag', default='v1_snp')

    args = parser.parse_args()
    from .train_and_validate import run_profile_200steps, run_round1_b10, run_selftest

    if args.command == 'selftest':
        res = run_selftest()
    elif args.command == 'profile':
        res = run_profile_200steps(
            work_dir=args.work_dir,
            steps=args.steps,
            episodes_per_step=args.episodes_per_step,
            n_ctx=args.n_ctx,
            n_qry=args.n_qry,
            n_mc=args.n_mc,
            lr=args.lr,
            lambda_s=args.lambda_s,
            seed=args.seed,
        )
    else:
        res = run_round1_b10(
            work_dir=args.work_dir,
            total_steps=args.total_steps,
            episodes_per_step=args.episodes_per_step,
            n_ctx=args.n_ctx,
            n_qry=args.n_qry,
            n_mc=args.n_mc,
            lr=args.lr,
            lambda_s=args.lambda_s,
            beta_max=args.beta_max,
            val_every=args.val_every,
            seed=args.seed,
            run_tag=args.run_tag,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
