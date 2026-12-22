"""Core configuration, CLIP MLP-only architecture primitives, and 8-task dataset pipelines."""
from .config import (
    EXPERT_PRESETS,
    SUN397_ABLATION_SPECS,
    TASKS_8,
    ExpertTrainSpec,
    ProjectConfig,
    SharedDictionaryConfig,
    SphericalSpaceConfig,
    TransportEvolutionDistillConfig,
    build_expert_specs,
    layer_label,
)

__all__ = [
    "EXPERT_PRESETS",
    "SUN397_ABLATION_SPECS",
    "TASKS_8",
    "ExpertTrainSpec",
    "ProjectConfig",
    "SharedDictionaryConfig",
    "SphericalSpaceConfig",
    "TransportEvolutionDistillConfig",
    "build_expert_specs",
    "layer_label",
]
