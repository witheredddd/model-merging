"""Unified configuration dataclasses for `native_mlp` (Common + Stage 0 + Stage 1 + Stage 2 JEPA)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple
import json


def layer_label(layer_idx: int) -> str:
    """Formats 0-indexed layer index (0..11) into 1-indexed paper label ('B1'..'B12')."""
    return f"B{layer_idx + 1}"


def parse_layer_labels(labels: Tuple[str, ...], num_layers: int = 12) -> Tuple[int, ...]:
    """Converts ('B9', 'B10', 'B11') or ('all',) into sorted 0-indexed layer indices (8, 9, 10)."""
    if len(labels) == 1 and labels[0].lower() == "all":
        return tuple(range(num_layers))
    out = []
    for item in labels:
        s = item.strip().upper()
        idx = (int(s[1:]) - 1) if s.startswith("B") else int(s)
        if not (0 <= idx < num_layers):
            raise ValueError(f"Layer specifier '{item}' out of valid range B1..B{num_layers}")
        out.append(idx)
    return tuple(sorted(set(out)))


@dataclass
class CheckpointRegistryConfig:
    """Paths & identifiers for unified base, frozen heads, and already-trained task experts."""

    work_dir: str = "./outputs/native_mlp"
    cache_dir: str = "./hf_cache"
    hub_source: str = "hf"

    base_model_id: str = "openai/clip-vit-base-patch16"
    modelscope_base_model_id: str = "openai-mirror/clip-vit-base-patch16"

    base_vision_ckpt: Optional[str] = None
    frozen_projection_ckpt: Optional[str] = None
    heads_dir: Optional[str] = None
    trained_expert_ckpts: Dict[str, str] = field(default_factory=dict)
    allow_public_fallback: bool = False

    public_expert_ids: Dict[str, str] = field(
        default_factory=lambda: {
            "cars": "tanganke/clip-vit-base-patch16_stanford-cars",
            "mnist": "tanganke/clip-vit-base-patch16_mnist",
            "dtd": "tanganke/clip-vit-base-patch16_dtd",
            "eurosat": "tanganke/clip-vit-base-patch16_eurosat",
            "gtsrb": "tanganke/clip-vit-base-patch16_gtsrb",
            "resisc45": "tanganke/clip-vit-base-patch16_resisc45",
            "sun397": "tanganke/clip-vit-base-patch16_sun397",
            "svhn": "tanganke/clip-vit-base-patch16_svhn",
        }
    )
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
            "cars": {"base": 0.6468, "public": 0.8590},
            "mnist": {"base": 0.5173, "public": 0.9970},
            "dtd": {"base": 0.4436, "public": 0.7936},
            "eurosat": {"base": 0.5407, "public": 0.9885},
            "gtsrb": {"base": 0.3256, "public": 0.9873},
            "resisc45": {"base": 0.6070, "public": 0.9546},
            "sun397": {"base": 0.6232, "public": 0.7535},
            "svhn": {"base": 0.3144, "public": 0.9746},
        }
    )


@dataclass
class MLPOnlyTrainConfig:
    """Hyperparameters for training all-12-layer MLP-only experts (`stage0_diagnosis/train_mlp_only.py`)."""

    tasks: Tuple[str, ...] = ("cars", "mnist")
    optimizer: str = "adamw"
    lr: float = 1e-5
    weight_decay: float = 0.01
    effective_batch_size: int = 128
    micro_batch_size: int = 32
    max_steps: int = 4000
    warmup_steps: int = 200
    eval_every_steps: int = 200
    val_split_ratio: float = 0.10
    precision: str = "bf16"
    num_workers: int = 4
    seed: int = 42


@dataclass
class Stage0DiagConfig:
    """Configuration for Stage 0 sparsity & combinatorial regularity diagnostics."""

    tasks: Tuple[str, ...] = ("cars", "mnist")
    trajectories: Tuple[str, ...] = ("expert", "base")
    observables: Tuple[str, ...] = ("native_act", "native_contrib", "ft_mod")
    ridge_controls: Tuple[str, ...] = ("true", "within_class_shuffle", "global_shuffle")
    diag_images_per_task: int = 1000
    identity_num_images_per_task: int = 8
    identity_sampled_slots: int = 64
    eval_batch_size: int = 64
    disable_tf32: bool = True
    seed: int = 42


@dataclass
class Stage1DictConfig:
    """Configuration for Stage 1 Three-Step Progressive Shared Native Dictionary Learning."""

    task_order: Tuple[str, ...] = ("cars", "mnist")
    fidelity_mse_eps: float = 0.005
    fidelity_mse_eps_by_task: Dict[str, float] = field(default_factory=dict)
    max_val_acc_drop: Optional[float] = None
    share_batch_size: int = 64
    max_share_trials: Optional[int] = None  # Optional compute budget per incoming expert.
    joint_rw_steps: int = 50
    lr_rw: float = 1e-4
    micro_batch_size: int = 32
    probe_images_per_task: int = 32
    max_probe_tokens: int = 8192
    train_images_per_task: int = 1024
    val_images_per_task: int = 512
    precision: str = "bf16"
    num_workers: int = 4
    seed: int = 42


@dataclass
class Stage2JEPAConfig:
    """Configuration for Stage 2 Intervention-Conditioned Hyperbolic JEPA (`stage2_jepa/`).

    Finalized Group + Shared-Strength + Conditional Combination Specification:
    1. Primitive Behavior Encoder: z_u = Exp_o(E_theta({h, phi_u(h)}_{h in H_ref})) in L^{64}
       (all 197 tokens, 512-d hidden Attention, static intrinsic coordinate independent of gamma).
    2. Strength-Conditioned Predictor & Fermi-Dirac Kernel:
           {(s_r, v_r)}_{r=1}^R = P_phi(H^0(x), Z_S, Gamma_S, gamma, b)
           D_hat_{S, u, gamma}^b(x) = sum_{r=1}^R sigmoid((rho - d_L(s_r, z_u)) / tau) * v_r
       with fixed positive temperature `tau >= min_tau > 0` and bounded `sum_r ||v_r||_2 <= V_max`.
    3. Sequential Group Rollouts & Consistent Reference Backbone:
       - Non-active layers are fixed to the unified base MLP and active-layer output biases are fixed
         to a single shared reference bias c_l^{ref} (eliminating unobservable anchor-expert drift).
       - Generates sequential shared-strength assembly prefixes:
             S_0 -> S_0 u {(gamma, u_1)} -> S_0 u {(gamma, u_1), (gamma, u_2)} -> ...
         over the available dictionary, optimizing the single real-intervention MSE loss:
             D_{S, u, gamma}^b(x) = F_b(x; S u {(gamma, u)}) - F_b(x; S).
       - Native writeback absorbs gamma linearly into the Write vector: w_u^{wb} = gamma * w_u.
    """

    dictionary_ckpt: Optional[str] = None
    active_layers: Tuple[str, ...] = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10", "B11", "B12")
    # Consistent skeleton for non-active layers & active output biases ("fixed_base_and_mean_bias")
    reference_backbone_mode: str = "fixed_base_and_mean_bias"
    # Encoder & Lorentz-64D manifold
    hidden_dim: int = 512
    lorentz_dim: int = 64
    curvature: float = 1.0
    max_tangent_norm: float = 5.5
    encoder_heads: int = 8
    ref_images_total: int = 32
    # Fermi-Dirac predictor & numerical stability bounds
    num_queries: int = 64
    kernel_rho: float = 2.0
    fixed_tau: float = 0.5
    min_tau_floor: float = 0.05             # Hard lower bound on temperature tau
    max_total_value_norm: float = 16.0      # Hard upper bound on sum_{r=1}^R ||v_r||_2
    # Continuous shared strength gamma & sequential group assembly trajectories
    gamma_min: float = 0.25                 # Minimum shared group strength gamma during training/eval
    gamma_max: float = 1.50                 # Maximum shared group strength gamma during training/eval
    rollout_group_steps: int = 3            # Sampled prefix steps per trajectory.
    train_trajectories: int = 96            # 96 trajectories * 3 prefix steps = 288 training contexts
    val_unseen_trajectories: int = 24       # 24 unseen trajectories * 3 prefix steps = 72 unseen contexts
    heldout_primitive_fraction: float = 0.10  # Fraction of dictionary primitives never intervened on in train
    candidates_per_context: int = 8
    downstream_probes_per_context: int = 2
    removal_min_k: int = 4                  # Lower bound for sampled removals from a background.
    removal_max_k: int = 36
    # Optimization & audit benchmarks
    epochs: int = 20
    batch_contexts: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    refresh_z_table_every_steps: int = 16
    replace_eval_pairs: int = 48            # Number of (u -> v) pairs evaluated for Err_replace(u, v)
    context_sensitivity_pairs: int = 32     # Number of (S_A != S_B) pairs tested on identical (x, u, gamma)
    audit_trajectories: int = 24             # Independent test rollout sampling budget.
    multiscale_radii: Tuple[float, ...] = (0.6, 1.2, 1.8, 2.4)
    seed: int = 42


@dataclass
class UnifiedExperimentConfig:
    """Root experiment configuration shared across `main.py`, `stage0`, `stage1`, and `stage2_jepa`."""

    num_layers: int = 12
    d_model: int = 768
    mlp_width: int = 3072
    d_proj: int = 512
    num_tokens: int = 197

    registry: CheckpointRegistryConfig = field(default_factory=CheckpointRegistryConfig)
    mlp_train: MLPOnlyTrainConfig = field(default_factory=MLPOnlyTrainConfig)
    stage0: Stage0DiagConfig = field(default_factory=Stage0DiagConfig)
    stage1: Stage1DictConfig = field(default_factory=Stage1DictConfig)
    stage2: Stage2JEPAConfig = field(default_factory=Stage2JEPAConfig)

    @property
    def work_path(self) -> Path:
        return Path(self.registry.work_dir)

    @property
    def checkpoints_path(self) -> Path:
        return self.work_path / "checkpoints"

    @property
    def heads_path(self) -> Path:
        return Path(self.registry.heads_dir) if self.registry.heads_dir else (self.work_path / "heads")

    @property
    def reports_path(self) -> Path:
        return self.work_path / "reports"

    def resolve_base_vision_dir(self) -> Path:
        if self.registry.base_vision_ckpt:
            return Path(self.registry.base_vision_ckpt)
        return self.checkpoints_path / "base_vision"

    def resolve_projection_path(self) -> Path:
        if self.registry.frozen_projection_ckpt:
            return Path(self.registry.frozen_projection_ckpt)
        return self.checkpoints_path / "frozen_projection.pt"

    def resolve_stage1_dictionary_ckpt(self) -> Path:
        if self.stage2.dictionary_ckpt:
            p = Path(self.stage2.dictionary_ckpt)
            if not p.exists():
                raise FileNotFoundError(f"Explicit Stage 1 dictionary checkpoint not found: {p}")
            return p
        order_tag = "_".join(self.stage1.task_order)
        cand = self.checkpoints_path / f"shared_dictionary_{order_tag}.pt"
        if cand.exists():
            return cand
        latest = self.checkpoints_path / "shared_dictionary_latest.pt"
        if latest.exists():
            return latest
        raise FileNotFoundError(
            f"Stage 1 shared dictionary checkpoint not found at {cand} or {latest}. "
            "Run `python -m native_mlp.main stage1` first or pass `--dictionary-ckpt`."
        )

    def resolve_expert_ckpt(self, task: str, required_variant: str = "mlp_only") -> Path:
        if task in self.registry.trained_expert_ckpts:
            p = Path(self.registry.trained_expert_ckpts[task])
            if not p.exists():
                raise FileNotFoundError(f"Explicitly provided expert checkpoint for '{task}' does not exist: {p}")
            return p

        cand_primary = self.checkpoints_path / f"{required_variant}_{task}_vision"
        if cand_primary.exists():
            return cand_primary

        if self.registry.allow_public_fallback:
            cand_pub = self.checkpoints_path / f"public_{task}_vision"
            if cand_pub.exists():
                return cand_pub

        raise FileNotFoundError(
            f"Trained '{required_variant}' expert checkpoint for task '{task}' not found at {cand_primary}. "
            f"Pass `--expert-ckpts {task}=/path/to/ckpt` or run `python -m native_mlp.main train-mlp` first "
            "(silent fallback to full-finetuned public checkpoints is disabled)."
        )

    def save_json(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))
        tmp.replace(p)


def native_mlp_default_config(work_dir: str = "./outputs/native_mlp") -> UnifiedExperimentConfig:
    cfg = UnifiedExperimentConfig()
    cfg.registry.work_dir = work_dir
    return cfg
