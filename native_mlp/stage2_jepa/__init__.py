"""Stage 2: Intervention-Conditioned Hyperbolic JEPA (`native_mlp/stage2_jepa/`).

Learns multi-scale functional neighborhoods of frozen Stage 1 shared native RW primitives in
Lorentz-64D space strictly via real-intervention dynamics prediction (no EMA, no MASK, no fixed
prototypes, no Busemann anchors, no HypHC in v1, and no RW parameter decoder).
"""
from .model import (
    HyperbolicDynamicsPredictor,
    InterventionHyperbolicJEPA,
    PrimitiveBehaviorEncoder,
    lorentz_exp_origin,
    lorentz_inner,
    lorentz_log_origin,
    lorentz_origin_radius,
    lorentz_pairwise_distance,
    lorentz_to_poincare,
)

__all__ = [
    "HyperbolicDynamicsPredictor",
    "InterventionHyperbolicJEPA",
    "PrimitiveBehaviorEncoder",
    "lorentz_exp_origin",
    "lorentz_inner",
    "lorentz_log_origin",
    "lorentz_origin_radius",
    "lorentz_pairwise_distance",
    "lorentz_to_poincare",
]
