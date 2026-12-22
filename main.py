"""Unified Mainline Entrypoint for 8-Task MLP-Only Spherical-OT Merging (`main.py`).

Mainline 4-Stage Pipeline (`python main.py run-mainline` or individual stage subcommands):
  Stage 1 (`stage1_expert_training`)             : `prepare-base`, `train-experts`, `ablate-sun397`
      Freeze non-MLP parameters & zero-shot heads -> train 8 single-task 12-layer MLP-only experts
      with unified RandomResizedCrop + stratified validation split + dual-selector early-stop tracking.
  Stage 2 (`stage2_shared_dictionary`)           : `cache-teachers`, `build-shared-dict`
      Cache 8-task teacher visual embeddings -> progressively merge functionally equivalent native
      Read-Write (RW) primitives into a zero-drift shared large dictionary (`294,912 -> 271,725`).
  Stage 3 (`stage3_spherical_space`)             : `train-spherical-encoders`
      Train 12 independent frozen post-LayerNorm functional set encoders (`DirectFunctionEncoder`)
      and map all shared-dictionary primitives onto unit hyperspheres `S^{63}` (no decoder).
  Stage 4 (`stage4_transport_evolution_distill`) : `build-student-dict`, `verify-ot-init`,
                                                   `evolve-and-distill`, `evaluate-testset`, `analyze-pareto`
      Select `K = 3,072` FastPAM student medoids -> project onto `S^{63}` via frozen Stage-3 encoders ->
      solve capacity-balanced spherical Sinkhorn OT + `3072 x 3072` Trust-Region Joint Cholesky init ->
      run 104D online Ridge surrogate-assisted MOEA/D+GGA+LNS evolution (`32 x 400`-step real KD) ->
      seamlessly continue Pareto representatives `400 -> 1,000` steps & evaluate once on `90,133` `test_ds`.
"""
from __future__ import annotations

import argparse
import torch

from core.architecture import load_frozen_base_bundle
from core.config import EXPERT_PRESETS, SUN397_ABLATION_SPECS, TASKS_8, ProjectConfig, default_work_dir
from stage1_expert_training import (
    prepare_base_and_zeroshot_heads,
    run_stage1_selftest,
    run_stage1_train_experts,
    run_sun397_ablation_suite,
)
from stage2_shared_dictionary import (
    build_or_load_8task_teacher_caches,
    build_progressive_shared_dictionary,
    run_stage2_selftest,
)
from stage3_spherical_space import (
    run_stage3_selftest,
    run_stage3_spherical_space,
)
from stage4_transport_evolution_distill import (
    evaluate_models_on_official_testset,
    run_build_projected_student_dictionary,
    run_evolution_and_distillation,
    run_pareto_and_rank_analysis,
    run_stage4_selftest,
    verify_spherical_ot_initialization,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="8-Task CLIP ViT-B/16 MLP-Only Spherical-OT + Surrogate-Assisted Evolutionary Merging Mainline"
    )
    p.add_argument("--work-dir", default=default_work_dir(), help="Root output directory for checkpoints & reports")
    sub = p.add_subparsers(dest="cmd", required=True)

    # 0A. Offline contract self-test across all 4 stages
    sub.add_parser(
        "selftest",
        help="Run offline contract tests across Stage 1..4 (freeze, RW parity, dictionary, S^63 encoder, OT+Cholesky+EC+KD)",
    )

    # 0B. End-to-End Mainline Orchestrator (Stage 1 -> Stage 2 -> Stage 3 -> Stage 4)
    p_main = sub.add_parser(
        "run-mainline",
        help="Execute the authoritative 4-stage mainline pipeline sequentially (supports --start-stage / --end-stage)",
    )
    p_main.add_argument("--start-stage", type=int, default=1, choices=[1, 2, 3, 4], help="First stage to run (1..4)")
    p_main.add_argument("--end-stage", type=int, default=4, choices=[1, 2, 3, 4], help="Last stage to run (1..4)")
    p_main.add_argument(
        "--version-tag",
        default="mainline_rrc",
        help="Isolated version tag across Stage 1..4 (pass '' to use existing baseline 92.05%% checkpoints)",
    )
    p_main.add_argument("--expert-preset", default="unified_rrc", choices=list(EXPERT_PRESETS))
    p_main.add_argument("--expert-seed", type=int, default=42)
    p_main.add_argument("--fusion-seed", type=int, default=4042)
    p_main.add_argument("--skip-testset", action="store_true", default=False, help="Stop before 90,133-image official test_ds evaluation")
    p_main.add_argument("--overwrite", action="store_true", default=False)

    # --- Stage 1: Frozen Base & 8-Task MLP-Only Expert Training ---
    p_base = sub.add_parser("prepare-base", help="Stage 1A: Export frozen CLIP ViT-B/16 base & 8 zero-shot heads")
    p_base.add_argument("--tasks", nargs="+", default=list(TASKS_8), choices=list(TASKS_8))
    p_base.add_argument("--overwrite-base", action="store_true", default=False)

    p_exp = sub.add_parser("train-experts", help="Stage 1B: Train 12-layer MLP-only experts (unified_rrc / exact_repro)")
    p_exp.add_argument("--preset", default="unified_rrc", choices=list(EXPERT_PRESETS))
    p_exp.add_argument("--tasks", nargs="+", default=None, choices=list(TASKS_8))
    p_exp.add_argument("--version-tag", default=None, help="Subfolder tag under checkpoints/experts_<tag> (protects baseline)")
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--sun-variant", default="SUN-B", choices=list(SUN397_ABLATION_SPECS))
    p_exp.add_argument("--overwrite", action="store_true", default=False)

    p_sun = sub.add_parser("ablate-sun397", help="Stage 1C: Run controlled SUN-A..D early-stopping ablations on SUN397")
    p_sun.add_argument("--variants", nargs="+", default=["SUN-A", "SUN-B", "SUN-C", "SUN-D"], choices=list(SUN397_ABLATION_SPECS))
    p_sun.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p_sun.add_argument("--split-mode", default="stratified", choices=["stratified", "unstratified"])
    p_sun.add_argument("--overwrite", action="store_true", default=False)

    # --- Stage 2: Teacher Feature Caches & Progressive Shared RW Dictionary ---
    p_cac = sub.add_parser("cache-teachers", help="Stage 2A: Build/verify 8-expert visual embedding caches")
    p_cac.add_argument("--version-tag", default=None, help="Expert version tag (None uses baseline 92.05%% experts)")
    p_cac.add_argument("--split-source", default="stage1_split", choices=["stage1_split", "legacy_rng"])
    p_cac.add_argument("--overwrite", action="store_true", default=False)

    p_dic = sub.add_parser("build-shared-dict", help="Stage 2B: Build zero-drift progressive shared native RW dictionary")
    p_dic.add_argument("--version-tag", default=None, help="Expert/dictionary version tag (None uses baseline paths)")
    p_dic.add_argument("--split-source", default="stage1_split", choices=["stage1_split", "legacy_rng"])
    p_dic.add_argument("--fidelity-eps", type=float, default=0.005)
    p_dic.add_argument("--share-batch-size", type=int, default=64)
    p_dic.add_argument("--max-share-trials", type=int, default=500)
    p_dic.add_argument("--joint-rw-steps", type=int, default=0, help="0 = pure zero-step direct_reuse (default)")
    p_dic.add_argument("--overwrite", action="store_true", default=False)

    # --- Stage 3: 12-Layer Spherical Functional Encoders (S^63) ---
    p_sph = sub.add_parser(
        "train-spherical-encoders",
        help="Stage 3: Train 12-layer functional set encoders & export S^63 coordinates from shared dictionary",
    )
    p_sph.add_argument("--version-tag", default=None, help="Dictionary/sphere version tag (None uses baseline 271,725 dict)")
    p_sph.add_argument("--spheres-dir", default=None, help="Optional explicit directory for layer_B01..B12_{sphere,encoder}.pt")
    p_sph.add_argument("--split-source", default="legacy_rng", choices=["legacy_rng", "stage1_split"])
    p_sph.add_argument("--seed", type=int, default=4042)
    p_sph.add_argument("--epochs", type=int, default=40)
    p_sph.add_argument("--lr", type=float, default=3e-5)
    p_sph.add_argument("--train-images-per-task", type=int, default=24)
    p_sph.add_argument("--val-images-per-task", type=int, default=8)
    p_sph.add_argument("--overwrite", action="store_true", default=False)

    # --- Stage 4: Student Medoid Dict -> Frozen Projection -> OT+Cholesky -> EC -> Distillation ---
    def _add_common_stage4_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--version-tag", default=None, help="Pipeline version tag (None uses baseline paths)")
        sp.add_argument("--spheres-dir", default=None, help="Override Stage-3 spherical space directory")
        sp.add_argument("--output-dir", default=None, help="Override Stage-4 output directory")
        sp.add_argument("--student-dict-path", default=None, help="Override cached FastPAM student medoid .pt path")
        sp.add_argument("--student-width", type=int, default=3072, help="Student MLP width K (default: 3072)")
        sp.add_argument("--seed", type=int, default=4042)

    p_sdict = sub.add_parser(
        "build-student-dict",
        help="Stage 4A: Select K=3,072 FastPAM student medoids & project onto S^63 with frozen Stage-3 encoders",
    )
    _add_common_stage4_args(p_sdict)
    p_sdict.add_argument("--overwrite", action="store_true", default=False)

    p_vinit = sub.add_parser(
        "verify-ot-init",
        help="Stage 4B: Verify capacity-balanced spherical Sinkhorn OT + Trust-Region Cholesky init (0 & 20 steps)",
    )
    _add_common_stage4_args(p_vinit)
    p_vinit.add_argument("--tau-cap", type=float, default=2.0)
    p_vinit.add_argument("--ot-eps", type=float, default=0.015)
    p_vinit.add_argument("--top-m", type=int, default=4)
    p_vinit.add_argument("--eta", type=float, default=0.15)
    p_vinit.add_argument("--ridge-lambda", type=float, default=1e-3)
    p_vinit.add_argument("--use-cached-projection", action="store_true", default=False)

    p_ec = sub.add_parser(
        "evolve-and-distill",
        help="Stage 4C: Run Spherical-OT + 96D Ridge Surrogate Capacity-Reallocation EC (400 steps) + 1,000-step Continuation",
    )
    _add_common_stage4_args(p_ec)
    p_ec.add_argument("--tau-cap", type=float, default=2.0)
    p_ec.add_argument("--ot-eps", type=float, default=0.015)
    p_ec.add_argument("--top-m", type=int, default=4)
    p_ec.add_argument("--eta", type=float, default=0.15)
    p_ec.add_argument("--ridge-lambda", type=float, default=1e-3)
    p_ec.add_argument("--batch-per-task", type=int, default=8)
    p_ec.add_argument("--lr-peak", type=float, default=1.2e-5)
    p_ec.add_argument("--screening-steps", type=int, default=400, help="Real distillation steps per screened individual")
    p_ec.add_argument("--total-steps", type=int, default=1000, help="Full distillation steps for Pareto representatives")
    p_ec.add_argument("--initial-eval-seeds", type=int, default=20)
    p_ec.add_argument("--generations", type=int, default=4)
    p_ec.add_argument("--candidates-per-gen", type=int, default=500)
    p_ec.add_argument("--offspring-per-gen", type=int, default=3)
    p_ec.add_argument("--sphere-explore-eps", type=float, default=0.20, help="Uniform exploration rate eps in p(j|i)")
    p_ec.add_argument("--sphere-temp-tau", type=float, default=0.02, help="Spherical softmax temperature tau in p(j|i)")
    p_ec.add_argument("--max-ec-reps", type=int, default=6)
    p_ec.add_argument("--max-ot-reps", type=int, default=4)
    p_ec.add_argument("--reference-report", default=None, help="Optional historical report JSON for baseline plot curves")

    p_test = sub.add_parser(
        "evaluate-testset",
        help="Stage 4D: Single-pass evaluation of distilled student models on untouched 90,133-image official test_ds",
    )
    p_test.add_argument("--version-tag", default=None)
    p_test.add_argument("--output-dir", default=None)
    p_test.add_argument("--reference-report", default=None)
    p_test.add_argument("--seed", type=int, default=4042)

    p_par = sub.add_parser(
        "analyze-pareto",
        help="Stage 4E: Plot 4-panel Pareto trade-off figure & run intermediate-to-final rank-consistency audit",
    )
    p_par.add_argument("--version-tag", default=None)
    p_par.add_argument("--report-path", default=None)
    p_par.add_argument("--pareto-fig-out", default=None)
    p_par.add_argument("--rank-audit-out", default=None)

    return p


def _apply_stage4_cli_overrides(cfg: ProjectConfig, args: argparse.Namespace) -> None:
    fus = cfg.fusion
    if hasattr(args, "student_width"):
        fus.student_width = int(args.student_width)
    if hasattr(args, "seed"):
        fus.seed = int(args.seed)
    if hasattr(args, "tau_cap"):
        fus.capacity_penalty_tau = float(args.tau_cap)
    if hasattr(args, "ot_eps"):
        fus.sinkhorn_reg_eps = float(args.ot_eps)
    if hasattr(args, "top_m"):
        fus.sparse_top_m = int(args.top_m)
    if hasattr(args, "eta"):
        fus.trust_region_eta = float(args.eta)
    if hasattr(args, "ridge_lambda"):
        fus.cholesky_ridge_lambda = float(args.ridge_lambda)
    if hasattr(args, "batch_per_task"):
        fus.batch_per_task = int(args.batch_per_task)
    if hasattr(args, "lr_peak"):
        fus.lr_peak = float(args.lr_peak)
    if hasattr(args, "screening_steps"):
        fus.screening_distill_steps = int(args.screening_steps)
    if hasattr(args, "total_steps"):
        fus.total_distill_steps = int(args.total_steps)
    if hasattr(args, "initial_eval_seeds"):
        fus.initial_evaluated_seeds = int(args.initial_eval_seeds)
    if hasattr(args, "generations"):
        fus.evolution_generations = int(args.generations)
    if hasattr(args, "candidates_per_gen"):
        fus.candidates_per_generation = int(args.candidates_per_gen)
    if hasattr(args, "offspring_per_gen"):
        fus.evaluated_offspring_per_generation = int(args.offspring_per_gen)
    if hasattr(args, "sphere_explore_eps"):
        fus.sphere_explore_eps = float(args.sphere_explore_eps)
    if hasattr(args, "sphere_temp_tau"):
        fus.sphere_temp_tau = float(args.sphere_temp_tau)
    if hasattr(args, "max_ec_reps"):
        fus.max_evolved_representatives = int(args.max_ec_reps)
    if hasattr(args, "max_ot_reps"):
        fus.max_ot_representatives = int(args.max_ot_reps)


def run_mainline_pipeline(cfg: ProjectConfig, args: argparse.Namespace) -> None:
    """Executes the authoritative 4-stage mainline scheme sequentially."""
    if args.start_stage > args.end_stage:
        raise ValueError(f"--start-stage ({args.start_stage}) cannot exceed --end-stage ({args.end_stage})")
    v_tag = args.version_tag if args.version_tag != "" else None
    cfg.expert_version = v_tag
    cfg.spherical_space.seed = int(args.fusion_seed)
    cfg.fusion.seed = int(args.fusion_seed)
    split_src = "stage1_split" if v_tag else "legacy_rng"

    if args.start_stage <= 1 <= args.end_stage:
        prepare_base_and_zeroshot_heads(cfg, tasks=TASKS_8, overwrite_base=False)
        run_stage1_train_experts(
            cfg,
            preset=args.expert_preset,
            version_tag=v_tag,
            seed=args.expert_seed,
            overwrite=args.overwrite,
        )

    if args.start_stage <= 2 <= args.end_stage:
        build_progressive_shared_dictionary(
            cfg,
            version_tag=v_tag,
            split_source=split_src,
            overwrite=args.overwrite,
        )

    if args.start_stage <= 3 <= args.end_stage:
        run_stage3_spherical_space(
            cfg,
            version_tag=v_tag,
            split_source=split_src,
            seed=args.fusion_seed,
            overwrite=args.overwrite,
        )

    if args.start_stage <= 4 <= args.end_stage:
        run_evolution_and_distillation(cfg, version_tag=v_tag)
        if not args.skip_testset:
            evaluate_models_on_official_testset(cfg, version_tag=v_tag)
            run_pareto_and_rank_analysis(cfg, version_tag=v_tag)


def main() -> None:
    args = build_parser().parse_args()
    cfg = ProjectConfig(work_dir=args.work_dir)

    if args.cmd == "selftest":
        run_stage1_selftest()
        run_stage2_selftest()
        run_stage3_selftest()
        run_stage4_selftest()
    elif args.cmd == "run-mainline":
        run_mainline_pipeline(cfg, args)
    elif args.cmd == "prepare-base":
        prepare_base_and_zeroshot_heads(cfg, tasks=args.tasks, overwrite_base=args.overwrite_base)
    elif args.cmd == "train-experts":
        run_stage1_train_experts(
            cfg,
            preset=args.preset,
            tasks=args.tasks,
            version_tag=args.version_tag,
            seed=args.seed,
            sun_variant=args.sun_variant,
            overwrite=args.overwrite,
        )
    elif args.cmd == "ablate-sun397":
        run_sun397_ablation_suite(
            cfg,
            variants=args.variants,
            seeds=args.seeds,
            split_mode=args.split_mode,
            overwrite=args.overwrite,
        )
    elif args.cmd == "cache-teachers":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bundle = load_frozen_base_bundle(cfg, tasks=cfg.shared_dict.task_order, device=device)
        build_or_load_8task_teacher_caches(
            cfg, bundle, device, version_tag=args.version_tag, split_source=args.split_source, overwrite=args.overwrite
        )
    elif args.cmd == "build-shared-dict":
        cfg.shared_dict.fidelity_mse_eps = float(args.fidelity_eps)
        cfg.shared_dict.share_batch_size = int(args.share_batch_size)
        cfg.shared_dict.max_share_trials = int(args.max_share_trials)
        cfg.shared_dict.joint_rw_steps = int(args.joint_rw_steps)
        build_progressive_shared_dictionary(
            cfg, version_tag=args.version_tag, split_source=args.split_source, overwrite=args.overwrite
        )
    elif args.cmd == "train-spherical-encoders":
        run_stage3_spherical_space(
            cfg,
            version_tag=args.version_tag,
            spheres_dir_override=args.spheres_dir,
            split_source=args.split_source,
            seed=args.seed,
            epochs=args.epochs,
            lr=args.lr,
            train_images_per_task=args.train_images_per_task,
            val_images_per_task=args.val_images_per_task,
            overwrite=args.overwrite,
        )
    elif args.cmd == "build-student-dict":
        _apply_stage4_cli_overrides(cfg, args)
        run_build_projected_student_dictionary(
            cfg,
            version_tag=args.version_tag,
            spheres_dir_override=args.spheres_dir,
            output_dir_override=args.output_dir,
            student_dict_override=args.student_dict_path,
            overwrite=args.overwrite,
        )
    elif args.cmd == "verify-ot-init":
        _apply_stage4_cli_overrides(cfg, args)
        verify_spherical_ot_initialization(
            cfg,
            version_tag=args.version_tag,
            spheres_dir_override=args.spheres_dir,
            output_dir_override=args.output_dir,
            student_dict_override=args.student_dict_path,
            reproject_student_dict=(not args.use_cached_projection),
        )
    elif args.cmd == "evolve-and-distill":
        _apply_stage4_cli_overrides(cfg, args)
        run_evolution_and_distillation(
            cfg,
            version_tag=args.version_tag,
            spheres_dir_override=args.spheres_dir,
            output_dir_override=args.output_dir,
            student_dict_override=args.student_dict_path,
            reference_report_override=args.reference_report,
        )
    elif args.cmd == "evaluate-testset":
        _apply_stage4_cli_overrides(cfg, args)
        evaluate_models_on_official_testset(
            cfg,
            version_tag=args.version_tag,
            output_dir_override=args.output_dir,
            reference_report_override=args.reference_report,
        )
    elif args.cmd == "analyze-pareto":
        run_pareto_and_rank_analysis(
            cfg,
            version_tag=args.version_tag,
            report_path_override=args.report_path,
            pareto_fig_override=args.pareto_fig_out,
            rank_audit_override=args.rank_audit_out,
        )


if __name__ == "__main__":
    main()
