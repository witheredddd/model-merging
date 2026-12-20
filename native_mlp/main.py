"""Unified Trunk Entrypoint (`native_mlp/main.py`).

Orchestrates the entire codebase starting directly from already-trained model checkpoints
(or preparing/training them when requested), sharing `common/model_io.py`, `common/native_ops.py`,
`common/evaluation.py`, and `stage1_dictionary/dictionary.py` across Stage 0, Stage 1, and Stage 2.
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, Tuple

from .config import UnifiedExperimentConfig, native_mlp_default_config


def _parse_kv_pairs(raw: str | None, option: str = "--expert-ckpts") -> Dict[str, str]:
    if not raw:
        return {}
    out: Dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected a 'task=value' entry in {option}, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _parse_csv_tuple(raw: str) -> Tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _add_shared_checkpoint_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--work-dir", type=str, default="./outputs/native_mlp")
    sub.add_argument("--cache-dir", type=str, default="./hf_cache")
    sub.add_argument("--hub-source", type=str, choices=("hf", "modelscope"), default="hf")
    sub.add_argument("--base-ckpt", type=str, default=None, help="Path to already-prepared base CLIPVisionModel")
    sub.add_argument("--proj-ckpt", type=str, default=None, help="Path to frozen_projection.pt")
    sub.add_argument("--heads-dir", type=str, default=None, help="Directory containing {task}_zeroshot_head.pt")
    sub.add_argument(
        "--expert-ckpts",
        type=str,
        default=None,
        help="Comma-separated task=/path/to/trained_ckpt pairs (e.g. cars=/path/cars,mnist=/path/mnist)",
    )
    sub.add_argument(
        "--allow-public-fallback",
        action="store_true",
        help="Explicitly allow resolving to public_{task}_vision if mlp_only_{task}_vision is absent (default: disabled)",
    )


def _build_config_from_args(args: argparse.Namespace) -> UnifiedExperimentConfig:
    cfg = native_mlp_default_config(work_dir=getattr(args, "work_dir", "./outputs/native_mlp"))
    cfg.registry.cache_dir = getattr(args, "cache_dir", "./hf_cache")
    cfg.registry.hub_source = getattr(args, "hub_source", "hf")
    cfg.registry.base_vision_ckpt = getattr(args, "base_ckpt", None)
    cfg.registry.frozen_projection_ckpt = getattr(args, "proj_ckpt", None)
    cfg.registry.heads_dir = getattr(args, "heads_dir", None)
    cfg.registry.trained_expert_ckpts = _parse_kv_pairs(getattr(args, "expert_ckpts", None))
    cfg.registry.allow_public_fallback = bool(getattr(args, "allow_public_fallback", False))
    return cfg


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m native_mlp.main",
        description="Unified Trunk CLI for Native-MLP Stage 0 Diagnosis, Stage 1 Shared Dictionary & Stage 2 Hyperbolic JEPA",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 0) selftest
    p_self = subparsers.add_parser("selftest", help="Offline mathematical, writeback & Lorentz-64D JEPA equivalence check")
    _add_shared_checkpoint_args(p_self)

    # 1) prepare
    p_prep = subparsers.add_parser("prepare", help="Prepare base & public checkpoints and run 12-layer audit")
    _add_shared_checkpoint_args(p_prep)
    p_prep.add_argument("--tasks", type=str, default="cars,mnist")
    p_prep.add_argument("--batch-size", type=int, default=64)
    p_prep.add_argument("--max-eval-samples", type=int, default=None)

    # 2) train-mlp
    p_trn = subparsers.add_parser("train-mlp", help="Train all-12-layer MLP-only experts on frozen unified base")
    _add_shared_checkpoint_args(p_trn)
    p_trn.add_argument("--tasks", type=str, default="cars,mnist")
    p_trn.add_argument("--lr", type=float, default=1e-5)
    p_trn.add_argument("--effective-batch-size", type=int, default=128)
    p_trn.add_argument("--micro-batch-size", type=int, default=32)
    p_trn.add_argument("--max-steps", type=int, default=4000)
    p_trn.add_argument("--precision", type=str, choices=("bf16", "fp32"), default="bf16")

    # 3) stage0
    p_s0 = subparsers.add_parser("stage0", help="Run Stage 0 sparsity & combinatorial diagnostics on trained experts")
    _add_shared_checkpoint_args(p_s0)
    p_s0.add_argument("--step", type=str, choices=("extract", "analyze", "report", "all"), default="all")
    p_s0.add_argument("--tasks", type=str, default="cars,mnist")
    p_s0.add_argument("--diag-images", type=int, default=1000)

    # 4) stage1
    p_s1 = subparsers.add_parser("stage1", help="Run Stage 1 3-step progressive shared native dictionary learning")
    _add_shared_checkpoint_args(p_s1)
    p_s1.add_argument("--step", type=str, choices=("train", "audit", "all"), default="all")
    p_s1.add_argument("--task-order", type=str, default="cars,mnist")
    p_s1.add_argument("--fidelity-mse-eps", type=float, default=0.005)
    p_s1.add_argument("--fidelity-mse-eps-by-task", metavar="TASK=EPS,...",
                      help="Override the final-feature squared L2 tolerance per expert")
    p_s1.add_argument("--max-val-acc-drop", type=float, default=None,
                      help="Optional additional accuracy-drop tolerance, expressed as a fraction")
    p_s1.add_argument("--share-batch-size", type=int, default=64)
    p_s1.add_argument("--max-share-trials", type=int, default=None,
                      help="Optional compute budget for sharing trials per incoming expert")
    p_s1.add_argument("--joint-rw-steps", type=int, default=50)
    p_s1.add_argument("--lr-rw", type=float, default=1e-4)

    # 5) stage2 (Intervention-Conditioned Hyperbolic JEPA)
    p_s2 = subparsers.add_parser(
        "stage2",
        help="Legacy 64-query Fermi-Dirac experiment (kept for reproducibility)",
    )
    _add_shared_checkpoint_args(p_s2)
    p_s2.add_argument("--step", type=str, choices=("train", "audit", "all"), default="all")
    p_s2.add_argument("--dictionary-ckpt", type=str, default=None, help="Path to saved Stage 1 shared dictionary .pt")
    p_s2.add_argument("--task-order", type=str, default="cars,mnist")
    p_s2.add_argument(
        "--layers",
        type=str,
        default="all",
        help="Active intervention layers; default 'all' runs full B1..B12",
    )
    p_s2.add_argument("--num-queries", type=int, default=64, help="Dynamic Fermi-Dirac query count R (default: 64)")
    p_s2.add_argument("--fixed-tau", type=float, default=0.5, help="Fixed positive Fermi-Dirac temperature tau > 0")
    p_s2.add_argument("--max-value-norm", type=float, default=16.0, help="Upper bound on sum_{r=1}^R ||v_r||_2")
    p_s2.add_argument("--train-trajectories", type=int, default=96)
    p_s2.add_argument("--val-trajectories", type=int, default=24)
    p_s2.add_argument("--audit-trajectories", type=int, default=24, help="Sampling budget for independent test rollouts")
    p_s2.add_argument("--rollout-steps", type=int, default=3)
    p_s2.add_argument("--gamma-min", type=float, default=0.25)
    p_s2.add_argument("--gamma-max", type=float, default=1.50)
    p_s2.add_argument("--epochs", type=int, default=20)
    p_s2.add_argument("--lr", type=float, default=3e-4)

    # 6) New action-conditioned state JEPA, independent of legacy artifacts.
    p_ac = subparsers.add_parser("stage2-acjepa", help="One-step action-conditioned latent-state JEPA")
    _add_shared_checkpoint_args(p_ac)
    p_ac.add_argument("--dictionary-ckpt", type=str, default=None)
    p_ac.add_argument("--task-order", type=str, default="cars,mnist")
    p_ac.add_argument("--layers", type=str, default="all")
    p_ac.add_argument("--train-trajectories", type=int, default=96)
    p_ac.add_argument("--val-trajectories", type=int, default=24)
    p_ac.add_argument("--rollout-steps", type=int, default=3)
    p_ac.add_argument("--candidates", type=int, default=8)
    p_ac.add_argument("--ref-images", type=int, default=32)
    p_ac.add_argument("--gamma-min", type=float, default=0.25)
    p_ac.add_argument("--gamma-max", type=float, default=1.50)
    p_ac.add_argument("--epochs", type=int, default=20)
    p_ac.add_argument("--lr", type=float, default=1e-4)
    p_ac.add_argument("--batch-contexts", type=int, default=4,
                      help="Effective gradient batch; one real context per forward")
    p_ac.add_argument("--predictor-blocks", type=int, default=2)
    p_ac.add_argument("--temperature", type=float, default=1.0)
    p_ac.add_argument("--energy-mode", type=str, choices=("none", "mult"), default="mult")
    p_ac.add_argument("--run-tag", type=str, default=None)
    subparsers.add_parser("acjepa-selftest", help="Synthetic CPU model/gradient invariants")

    return parser


def main() -> None:
    parser = build_cli_parser()
    args = parser.parse_args()
    cfg = _build_config_from_args(args)

    if args.command == "selftest":
        from .stage0_diagnosis.prepare_checkpoints import run_smoke_test

        result = run_smoke_test(cfg)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if args.command == "prepare":
        from .stage0_diagnosis.prepare_checkpoints import run_prepare_checkpoints

        cfg.stage0.tasks = _parse_csv_tuple(args.tasks)
        cfg.stage0.eval_batch_size = args.batch_size
        res = run_prepare_checkpoints(cfg, max_eval_samples=args.max_eval_samples)
        summary = {
            t: {
                "base_acc": info["measured_base_eval"]["accuracy"],
                "public_acc": info["measured_public_expert_eval"]["accuracy"],
                "fp64_identity_rel_l2": info["identity_12layer_measurements"]["expert_trajectory"][
                    "max_vector_identity_fp64_rel_l2"
                ],
                "fp32_closed_form_rel_l2": info["identity_12layer_measurements"]["expert_trajectory"][
                    "max_closed_form_fp32_rel_l2"
                ],
            }
            for t, info in res["tasks"].items()
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.command == "train-mlp":
        from .stage0_diagnosis.train_mlp_only import run_train_mlp_only

        cfg.mlp_train.tasks = _parse_csv_tuple(args.tasks)
        cfg.mlp_train.lr = args.lr
        cfg.mlp_train.effective_batch_size = args.effective_batch_size
        cfg.mlp_train.micro_batch_size = args.micro_batch_size
        cfg.mlp_train.max_steps = args.max_steps
        cfg.mlp_train.precision = args.precision
        print(json.dumps(run_train_mlp_only(cfg), indent=2, ensure_ascii=False))
        return

    if args.command == "stage0":
        from .stage0_diagnosis.analyze_sparsity import run_analyze_sparsity
        from .stage0_diagnosis.extract_responses import run_extract_responses
        from .stage0_diagnosis.report import run_stage0_report

        cfg.stage0.tasks = _parse_csv_tuple(args.tasks)
        cfg.stage0.diag_images_per_task = args.diag_images
        out = {}
        if args.step in ("extract", "all"):
            out["extract"] = run_extract_responses(cfg)
        if args.step in ("analyze", "all"):
            out["analyze"] = run_analyze_sparsity(cfg)
        if args.step in ("report", "all"):
            out["report"] = run_stage0_report(cfg)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if args.command == "stage1":
        from .stage1_dictionary.audit import run_stage1_audit
        from .stage1_dictionary.train_progressive import run_train_progressive_dictionary

        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        cfg.stage1.fidelity_mse_eps = args.fidelity_mse_eps
        cfg.stage1.fidelity_mse_eps_by_task = {
            task: float(value) for task, value in _parse_kv_pairs(
                args.fidelity_mse_eps_by_task, "--fidelity-mse-eps-by-task"
            ).items()
        }
        cfg.stage1.max_val_acc_drop = args.max_val_acc_drop
        cfg.stage1.share_batch_size = args.share_batch_size
        cfg.stage1.max_share_trials = args.max_share_trials
        cfg.stage1.joint_rw_steps = args.joint_rw_steps
        cfg.stage1.lr_rw = args.lr_rw
        out = {}
        if args.step in ("train", "all"):
            out["train"] = run_train_progressive_dictionary(cfg)
        if args.step in ("audit", "all"):
            out["audit"] = run_stage1_audit(cfg)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if args.command == "acjepa-selftest":
        from .stage2_acjepa.selftest import run_selftest
        print(json.dumps(run_selftest(), indent=2))
        return

    if args.command == "stage2-acjepa":
        from .stage2_acjepa.train import run
        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        cfg.stage2.dictionary_ckpt = args.dictionary_ckpt
        cfg.stage2.active_layers = _parse_csv_tuple(args.layers)
        cfg.stage2.train_trajectories = args.train_trajectories
        cfg.stage2.val_unseen_trajectories = args.val_trajectories
        cfg.stage2.rollout_group_steps = args.rollout_steps
        cfg.stage2.candidates_per_context = args.candidates
        cfg.stage2.ref_images_total = args.ref_images
        cfg.stage2.gamma_min = args.gamma_min
        cfg.stage2.gamma_max = args.gamma_max
        cfg.stage2.epochs = args.epochs
        cfg.stage2.lr = args.lr
        print(json.dumps(run(cfg, blocks=args.predictor_blocks,
                             temperature=args.temperature,
                             batch_contexts=args.batch_contexts,
                             energy_mode=args.energy_mode,
                             run_tag=args.run_tag), ensure_ascii=False))
        return

    if args.command == "stage2":
        from .stage2_jepa.audit import run_stage2_audit
        from .stage2_jepa.train import run_train_stage2_jepa

        cfg.stage1.task_order = _parse_csv_tuple(args.task_order)
        cfg.stage2.dictionary_ckpt = args.dictionary_ckpt
        cfg.stage2.active_layers = _parse_csv_tuple(args.layers)
        cfg.stage2.num_queries = args.num_queries
        cfg.stage2.fixed_tau = args.fixed_tau
        cfg.stage2.max_total_value_norm = args.max_value_norm
        cfg.stage2.train_trajectories = args.train_trajectories
        cfg.stage2.val_unseen_trajectories = args.val_trajectories
        cfg.stage2.audit_trajectories = args.audit_trajectories
        cfg.stage2.rollout_group_steps = args.rollout_steps
        cfg.stage2.gamma_min = args.gamma_min
        cfg.stage2.gamma_max = args.gamma_max
        cfg.stage2.epochs = args.epochs
        cfg.stage2.lr = args.lr
        out = {}
        if args.step in ("train", "all"):
            out["train"] = run_train_stage2_jepa(cfg)
        if args.step in ("audit", "all"):
            out["audit"] = run_stage2_audit(cfg)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
