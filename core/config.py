"""Unified configuration & presets for 8-Task MLP-Only Spherical-OT Merging (`core/config.py`).

Organizes parameters cleanly along the four pipeline stages:
  1. `ExpertTrainSpec`                 : Stage 1 — 8-task MLP-only expert training (`unified_rrc`, `exact_repro`, `sun397_ablation`).
  2. `SharedDictionaryConfig`          : Stage 2 — Teacher feature caches & zero-drift progressive shared RW dictionary (`294,912 -> 271,725`).
  3. `SphericalSpaceConfig`            : Stage 3 — 12-layer functional set encoders & $S^{63}$ spherical coordinate export.
  4. `TransportEvolutionDistillConfig` : Stage 4 — FastPAM student medoid dictionary -> frozen encoder projection ->
                                         capacity-balanced spherical Sinkhorn OT -> trust-region Cholesky closed-form solve ->
                                         104D online Ridge surrogate-assisted MOEA/D+GGA+LNS evolution -> multi-task distillation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


TASKS_8: Tuple[str, ...] = (
    "cars",
    "mnist",
    "dtd",
    "eurosat",
    "gtsrb",
    "resisc45",
    "sun397",
    "svhn",
)

# Tasks where horizontal flipping changes semantic class meaning (digits & directional traffic signs)
NO_HFLIP_TASKS: Tuple[str, ...] = ("mnist", "gtsrb", "svhn")

EXPERT_PRESETS: Tuple[str, ...] = ("unified_rrc", "exact_repro", "sun397_ablation")


def layer_label(layer_idx: int, zero_pad: bool = False) -> str:
    """Formats 0-indexed layer index (`0..11`) into 1-indexed block label (`'B1'..'B12'` or `'B01'..'B12'`)."""
    num = int(layer_idx) + 1
    return f"B{num:02d}" if zero_pad else f"B{num}"


def default_work_dir() -> str:
    remote = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote.exists():
        return str(remote)
    return str(Path("./outputs/sphere_ot"))


# --- Stage 1 Configuration: 8-Expert MLP-Only Fine-Tuning ---

@dataclass
class ExpertTrainSpec:
    """Complete per-task specification for single-task 12-layer MLP-only fine-tuning."""

    task: str
    use_rrc: bool = True
    rrc_scale: Tuple[float, float] = (0.8, 1.0)
    rrc_ratio: Tuple[float, float] = (0.75, 4.0 / 3.0)
    hflip: bool = True
    lr: float = 1e-5
    weight_decay_2d: float = 0.1
    weight_decay_bias: float = 0.0
    grad_clip: Optional[float] = 1.0
    micro_batch_size: int = 64
    grad_accum: int = 2
    max_steps: int = 2400
    warmup_steps: int = 200
    eval_every_steps: int = 200
    val_count: Optional[int] = None
    val_ratio: float = 0.10
    split_mode: str = "stratified"          # "stratified" | "unstratified" | "official_val"
    selector: str = "max_val_acc"           # "max_val_acc" | "min_val_ce"
    save_dual_selectors: bool = False       # Also save alternate selector checkpoint in same run
    precision: str = "bf16"
    num_workers: int = 4
    seed: int = 42

    @property
    def effective_batch_size(self) -> int:
        return int(self.micro_batch_size) * int(self.grad_accum)


def _build_unified_rrc_specs(seed: int = 42) -> Dict[str, ExpertTrainSpec]:
    """Unified RRC + decoupled AdamW recipe across all 8 tasks (fixes DTD no-aug & SUN397 min_val_ce early stop)."""
    base: Dict[str, ExpertTrainSpec] = {}
    for task in TASKS_8:
        is_no_flip = task in NO_HFLIP_TASKS
        if task in ("mnist", "svhn"):
            scale, ratio = (0.90, 1.0), (0.90, 1.11)
        elif task == "gtsrb":
            scale, ratio = (0.85, 1.0), (0.85, 1.18)
        else:
            scale, ratio = (0.80, 1.0), (0.75, 4.0 / 3.0)

        max_steps = 2800 if task in ("sun397", "svhn") else 2400
        warmup = 250 if task in ("sun397", "svhn") else 200
        val_cnt = {
            "gtsrb": 2664,
            "resisc45": 2000,
            "sun397": 1985,
            "svhn": 5000,
        }.get(task, None)
        split_mode = "official_val" if task == "resisc45" else "stratified"
        selector = "max_val_acc" if task in ("sun397", "dtd", "svhn") else "min_val_ce"

        base[task] = ExpertTrainSpec(
            task=task,
            use_rrc=True,
            rrc_scale=scale,
            rrc_ratio=ratio,
            hflip=(not is_no_flip),
            lr=1e-5,
            weight_decay_2d=0.1,
            weight_decay_bias=0.0,
            grad_clip=1.0,
            micro_batch_size=64,
            grad_accum=2,
            max_steps=max_steps,
            warmup_steps=warmup,
            eval_every_steps=100 if task == "cars" else 200,
            val_count=val_cnt,
            val_ratio=0.10,
            split_mode=split_mode,
            selector=selector,
            save_dual_selectors=(task in ("sun397", "dtd")),
            seed=seed,
        )
    return base


def _build_exact_repro_specs(seed: int = 42) -> Dict[str, ExpertTrainSpec]:
    """Exact historical per-task recipes reproducing the 92.05% 8-expert baseline."""
    return {
        "cars": ExpertTrainSpec(
            task="cars", use_rrc=True, rrc_scale=(0.8, 1.0), rrc_ratio=(0.75, 4.0 / 3.0), hflip=True,
            lr=1e-5, weight_decay_2d=0.1, weight_decay_bias=0.0, grad_clip=1.0,
            micro_batch_size=64, grad_accum=2, max_steps=2400, warmup_steps=200, eval_every_steps=100,
            val_ratio=0.10, split_mode="unstratified", selector="min_val_ce", seed=seed,
        ),
        "mnist": ExpertTrainSpec(
            task="mnist", use_rrc=False, hflip=False,
            lr=1e-5, weight_decay_2d=0.01, weight_decay_bias=0.01, grad_clip=None,
            micro_batch_size=32, grad_accum=4, max_steps=4000, warmup_steps=200, eval_every_steps=200,
            val_ratio=0.10, split_mode="unstratified", selector="max_val_acc", seed=seed,
        ),
        "dtd": ExpertTrainSpec(
            task="dtd", use_rrc=False, hflip=False,
            lr=1e-5, weight_decay_2d=0.01, weight_decay_bias=0.01, grad_clip=None,
            micro_batch_size=32, grad_accum=4, max_steps=2000, warmup_steps=100, eval_every_steps=200,
            val_ratio=0.10, split_mode="unstratified", selector="max_val_acc", seed=seed,
        ),
        "eurosat": ExpertTrainSpec(
            task="eurosat", use_rrc=False, hflip=False,
            lr=1e-5, weight_decay_2d=0.01, weight_decay_bias=0.01, grad_clip=None,
            micro_batch_size=32, grad_accum=4, max_steps=2000, warmup_steps=100, eval_every_steps=200,
            val_ratio=0.10, split_mode="unstratified", selector="max_val_acc", seed=seed,
        ),
        "gtsrb": ExpertTrainSpec(
            task="gtsrb", use_rrc=True, rrc_scale=(0.85, 1.0), rrc_ratio=(0.85, 1.18), hflip=False,
            lr=1e-5, weight_decay_2d=0.1, weight_decay_bias=0.0, grad_clip=1.0,
            micro_batch_size=64, grad_accum=2, max_steps=2400, warmup_steps=200, eval_every_steps=200,
            val_count=2664, split_mode="unstratified", selector="min_val_ce", seed=seed,
        ),
        "resisc45": ExpertTrainSpec(
            task="resisc45", use_rrc=True, rrc_scale=(0.8, 1.0), rrc_ratio=(0.75, 4.0 / 3.0), hflip=True,
            lr=1e-5, weight_decay_2d=0.1, weight_decay_bias=0.0, grad_clip=1.0,
            micro_batch_size=64, grad_accum=2, max_steps=2400, warmup_steps=200, eval_every_steps=200,
            val_count=2000, split_mode="official_val", selector="min_val_ce", seed=seed,
        ),
        "sun397": ExpertTrainSpec(
            task="sun397", use_rrc=True, rrc_scale=(0.8, 1.0), rrc_ratio=(0.75, 4.0 / 3.0), hflip=True,
            lr=1e-5, weight_decay_2d=0.1, weight_decay_bias=0.0, grad_clip=1.0,
            micro_batch_size=64, grad_accum=2, max_steps=2800, warmup_steps=250, eval_every_steps=200,
            val_count=1985, split_mode="unstratified", selector="min_val_ce", seed=seed,
        ),
        "svhn": ExpertTrainSpec(
            task="svhn", use_rrc=True, rrc_scale=(0.9, 1.0), rrc_ratio=(0.9, 1.11), hflip=False,
            lr=1e-5, weight_decay_2d=0.1, weight_decay_bias=0.0, grad_clip=1.0,
            micro_batch_size=64, grad_accum=2, max_steps=2800, warmup_steps=250, eval_every_steps=200,
            val_count=5000, split_mode="unstratified", selector="min_val_ce", seed=seed,
        ),
    }


SUN397_ABLATION_SPECS: Dict[str, Dict[str, Any]] = {
    "SUN-A": {
        "description": "RRC recipe (2800 steps, warmup 250, lr=1e-5, min_val_ce) with stratified split & multi-seed support",
        "overrides": {"max_steps": 2800, "warmup_steps": 250, "lr": 1e-5, "selector": "min_val_ce", "save_dual_selectors": True},
    },
    "SUN-B": {
        "description": "RRC recipe selected by max_val_acc (tests early-stopping selector mismatch vs min_val_ce)",
        "overrides": {"max_steps": 2800, "warmup_steps": 250, "lr": 1e-5, "selector": "max_val_acc", "save_dual_selectors": True},
    },
    "SUN-C": {
        "description": "Task Arithmetic schedule (2000 steps, warmup 200, lr=1e-5) with dual selector logging",
        "overrides": {"max_steps": 2000, "warmup_steps": 200, "lr": 1e-5, "selector": "max_val_acc", "save_dual_selectors": True},
    },
    "SUN-D": {
        "description": "Gentler fine-tuning learning rate (lr=5e-6, 2800 steps, warmup 250) with dual selector logging",
        "overrides": {"max_steps": 2800, "warmup_steps": 250, "lr": 5e-6, "selector": "max_val_acc", "save_dual_selectors": True},
    },
}


def build_expert_specs(
    preset: str = "unified_rrc",
    seed: int = 42,
    sun_variant: str = "SUN-B",
) -> Dict[str, ExpertTrainSpec]:
    """Returns per-task `ExpertTrainSpec` mapping for the requested preset."""
    if preset == "exact_repro":
        return _build_exact_repro_specs(seed=seed)
    if preset in ("unified_rrc", "unified_e2"):
        return _build_unified_rrc_specs(seed=seed)
    if preset == "sun397_ablation":
        if sun_variant not in SUN397_ABLATION_SPECS:
            raise ValueError(f"Unknown SUN397 ablation '{sun_variant}'. Valid: {list(SUN397_ABLATION_SPECS)}")
        base_sun = _build_unified_rrc_specs(seed=seed)["sun397"]
        ov = SUN397_ABLATION_SPECS[sun_variant]["overrides"]
        return {"sun397": replace(base_sun, **ov)}
    raise ValueError(f"Unknown preset '{preset}'. Choose from {EXPERT_PRESETS}")


# --- Stage 2, Stage 3 & Stage 4 Configurations ---

@dataclass
class SharedDictionaryConfig:
    """Stage 2 parameters: 8-Expert Teacher Feature Caches & Progressive Shared Native RW Dictionary."""

    task_order: Tuple[str, ...] = TASKS_8
    train_cache_images: int = 1024
    val_cache_images: int = 512
    probe_images_per_task: int = 32
    max_probe_tokens: int = 8192
    # "stage1_split" draws train_cache strictly from Stage-1 train_indices and val_cache strictly from
    # Stage-1 held-out val_indices (zero train-into-val leakage); "legacy_rng" reproduces historical draw.
    cache_split_source: str = "stage1_split"
    fidelity_mse_eps: float = 0.005
    fidelity_mse_eps_by_task: Dict[str, float] = field(default_factory=dict)
    max_val_acc_drop: Optional[float] = None
    share_batch_size: int = 64
    max_share_trials: int = 500
    early_stop_consecutive_rejects: int = 30
    # 0 = pure zero-step direct_reuse (exact 0.0 drift on already-registered experts).
    joint_rw_steps: int = 0
    lr_rw: float = 1e-4
    micro_batch_size: int = 32
    precision: str = "bf16"
    seed: int = 42


@dataclass
class SphericalSpaceConfig:
    """Stage 3 parameters: 12-Layer Functional Set Encoders & $S^{63}$ Coordinate Export."""

    epochs: int = 40
    lr: float = 3e-5
    weight_decay: float = 1e-4
    context_images: int = 4
    max_export_context_images: int = 16
    active_threshold: float = 0.15
    sphere_dim: int = 64
    delta_gain: float = 32.0
    train_images_per_task: int = 24
    val_images_per_task: int = 8
    probe_images_per_task: int = 12
    capture_batch_size: int = 8
    seed: int = 4042


@dataclass
class TransportEvolutionDistillConfig:
    """Stage 4 parameters: Student Medoid Dictionary -> Frozen Encoder Projection ->
    Capacity-Balanced Spherical OT -> Surrogate-Assisted Evolution -> Multi-Task Distillation.
    """

    # 1. Initial student medoid dictionary (FastPAM on S^63)
    student_width: int = 3072
    fastpam_max_swaps: int = 256
    fastpam_candidate_pool: int = 2048

    # 2. Capacity-balanced log-domain spherical Sinkhorn OT & sparse allocation
    capacity_penalty_tau: float = 2.0
    sinkhorn_reg_eps: float = 0.015
    sinkhorn_iters: int = 80
    sparse_top_m: int = 4
    medoid_self_support_floor: float = 0.25

    # 3. Closed-form sign-consistent read gate & Trust-Region Joint Cholesky write solve
    read_gate_cos_power: float = 4.0
    trust_region_eta: float = 0.15
    cholesky_ridge_lambda: float = 1e-3
    calib_images_per_task: int = 16

    # 4. Online 96D Ridge surrogate-assisted Capacity-Reallocation MOEA/D evolutionary search
    num_preference_seeds: int = 24
    initial_evaluated_seeds: int = 20
    evolution_generations: int = 4
    candidates_per_generation: int = 500
    evaluated_offspring_per_generation: int = 3
    surrogate_ridge_lambda: float = 10.0
    sphere_explore_eps: float = 0.20
    sphere_temp_tau: float = 0.02
    reclaim_slots_choices: Tuple[int, ...] = (1, 8, 16, 32, 64)
    max_evolved_representatives: int = 6
    max_ot_representatives: int = 4

    # 5. Concatenated 8-task cosine feature distillation & seamless continuation
    batch_per_task: int = 8
    lr_peak: float = 1.2e-5
    warmup_steps: int = 10
    screening_distill_steps: int = 400
    total_distill_steps: int = 1000
    seed: int = 4042


@dataclass
class ProjectConfig:
    """Root project configuration shared across `core` and `stage1`..`stage4`."""

    work_dir: str = field(default_factory=default_work_dir)
    cache_dir: str = "./hf_cache"
    local_openai_clip_path: str = "/root/autodl-tmp/merging-fr/models/pretrained/ViT-B-16.pt"
    local_datasets_root: str = "/root/autodl-tmp/merging-fr/datasets"
    base_model_id: str = "openai/clip-vit-base-patch16"

    # Fixed CLIP ViT-B/16 geometry
    num_layers: int = 12
    d_model: int = 768
    mlp_width: int = 3072
    d_proj: int = 512
    num_tokens: int = 197
    disable_tf32: bool = True

    # Version tag: None uses baseline 92.05% checkpoints (`checkpoints/mlp_only_{task}_vision`);
    # setting e.g. `expert_version = "v2_rrc"` isolates all downstream caches/dicts/spheres/models.
    expert_version: Optional[str] = None
    explicit_expert_ckpts: Dict[str, str] = field(default_factory=dict)

    hf_dataset_ids: Dict[str, str] = field(
        default_factory=lambda: {
            "cars": "tanganke/stanford_cars",
            "mnist": "ylecun/mnist",
            "dtd": "tanganke/dtd",
            "eurosat": "tanganke/eurosat",
            "gtsrb": "tanganke/gtsrb",
            "resisc45": "tanganke/resisc45",
            "sun397": "tanganke/sun397",
            "svhn": "tanganke/svhn",
        }
    )
    reference_accuracies: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "cars": {"base": 0.6468, "public_full_ft": 0.8590, "baseline_mlp_only": 0.8847},
            "mnist": {"base": 0.5173, "public_full_ft": 0.9970, "baseline_mlp_only": 0.9972},
            "dtd": {"base": 0.4436, "public_full_ft": 0.7936, "baseline_mlp_only": 0.7920},
            "eurosat": {"base": 0.5407, "public_full_ft": 0.9885, "baseline_mlp_only": 0.9889},
            "gtsrb": {"base": 0.3256, "public_full_ft": 0.9873, "baseline_mlp_only": 0.9906},
            "resisc45": {"base": 0.6070, "public_full_ft": 0.9546, "baseline_mlp_only": 0.9692},
            "sun397": {"base": 0.6232, "public_full_ft": 0.7535, "baseline_mlp_only": 0.7664},
            "svhn": {"base": 0.3144, "public_full_ft": 0.9746, "baseline_mlp_only": 0.9753},
        }
    )

    shared_dict: SharedDictionaryConfig = field(default_factory=SharedDictionaryConfig)
    spherical_space: SphericalSpaceConfig = field(default_factory=SphericalSpaceConfig)
    fusion: TransportEvolutionDistillConfig = field(default_factory=TransportEvolutionDistillConfig)

    @property
    def work_path(self) -> Path:
        return Path(self.work_dir)

    @property
    def checkpoints_path(self) -> Path:
        return self.work_path / "checkpoints"

    @property
    def heads_path(self) -> Path:
        return self.work_path / "heads"

    @property
    def reports_path(self) -> Path:
        return self.work_path / "reports"

    @property
    def splits_path(self) -> Path:
        return self.work_path / "splits"

    def base_vision_dir(self) -> Path:
        return self.checkpoints_path / "base_vision"

    def image_processor_dir(self) -> Path:
        return self.checkpoints_path / "image_processor"

    def projection_path(self) -> Path:
        return self.checkpoints_path / "frozen_projection.pt"

    def experts_root_dir(self, version_tag: Optional[str] = None) -> Path:
        tag = version_tag if version_tag is not None else self.expert_version
        if tag:
            return self.checkpoints_path / f"experts_{tag}"
        return self.checkpoints_path

    def resolve_expert_ckpt(self, task: str, version_tag: Optional[str] = None) -> Path:
        """Resolves expert checkpoint path while remaining 100% compatible with baseline 92.05% names."""
        if task in self.explicit_expert_ckpts:
            return Path(self.explicit_expert_ckpts[task])
        tag = version_tag if version_tag is not None else self.expert_version
        root = self.experts_root_dir(tag)
        if not tag and task == "cars":
            return root / "mlp_only_cars_e2_vision"
        return root / f"mlp_only_{task}_vision"

    def teacher_caches_dir(self, version_tag: Optional[str] = None) -> Path:
        """Resolves version-isolated 8-task teacher embedding cache directory."""
        tag = version_tag if version_tag is not None else self.expert_version
        suffix = f"_{tag}" if tag else ""
        return self.work_path / f"teacher_caches_8task{suffix}"

    def shared_dictionary_path(self, version_tag: Optional[str] = None) -> Path:
        """Resolves version-isolated 8-task shared RW dictionary checkpoint path."""
        tag = version_tag if version_tag is not None else self.expert_version
        suffix = f"_{tag}" if tag else ""
        return self.checkpoints_path / f"shared_dictionary_8tasks{suffix}.pt"

    def spherical_space_dir(self, version_tag: Optional[str] = None) -> Path:
        """Resolves 12-layer spherical coordinate & frozen encoder directory (`layer_B01..B12_{sphere,encoder}.pt`)."""
        tag = version_tag if version_tag is not None else self.expert_version
        if not tag:
            legacy_4090 = self.work_path / "stage3_8task_k2560_seed4042" / "spheres"
            if legacy_4090.exists():
                return legacy_4090
            return self.work_path / "spherical_space_8task"
        return self.work_path / f"spherical_space_8task_{tag}"

    def fusion_output_dir(self, version_tag: Optional[str] = None) -> Path:
        """Resolves an isolated Stage 4 output directory for Capacity-Reallocation EC & distilled checkpoints.

        Always stays separate from legacy `stage3_8task_k3072_sphere_ot_v2_ec400_seed4042` checkpoints so old
        distillation weights can never leak into a new EC run.
        """
        tag = version_tag if version_tag is not None else self.expert_version
        if not tag:
            return self.work_path / "stage4_capacity_reallocation_ec_8task"
        return self.work_path / f"stage4_capacity_reallocation_ec_8task_{tag}"

    def initial_student_medoid_path(
        self,
        out_dir: Optional[Path] = None,
        version_tag: Optional[str] = None,
        k_student: int = 3072,
    ) -> Path:
        """Resolves cached FastPAM student medoid dictionary path (auto-detecting 4090 cache when `version_tag=None`)."""
        tag = version_tag if version_tag is not None else self.expert_version
        if not tag and k_student == 3072:
            legacy_4090 = self.work_path / "stage3_8task_k3072_sphere_ot_seed4042" / "initial_student_dictionary_3072_measured.pt"
            if legacy_4090.exists():
                return legacy_4090
        base_out = out_dir if out_dir is not None else self.fusion_output_dir(tag)
        return base_out / f"initial_student_dictionary_{k_student}.pt"

    def legacy_reference_report_path(self) -> Optional[Path]:
        """Optional historical baseline report on RTX 4090 for reference curves/rows if present."""
        cand = self.work_path / "stage3_8task_k3072_sphere_ot_seed4042" / "stage3_8task_k3072_sphere_ot_report.json"
        return cand if cand.exists() else None

    def save_snapshot(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))
        tmp.replace(p)
