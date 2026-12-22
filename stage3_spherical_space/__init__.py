"""Stage 3: 12-Layer Spherical Functional Set Encoders & $S^{63}$ Coordinate Export (`stage3_spherical_space`)."""
from .functional_set_encoder import (
    DirectFunctionEncoder,
    NativeData,
    Observation,
    Partition,
    active_image_count,
    choose_rows,
    compute_bidirectional_dfunc,
    ln_effect,
    native_effect,
)
from .spherical_space_builder import (
    capture_all12_8task_lowmem,
    capture_all12_for_pixels,
    export_all_coords,
    probe_ln_for_layer,
    run_stage3_selftest,
    run_stage3_spherical_space,
    screen_and_masses_fast_gpu,
    train_or_load_all12_spherical_encoders,
)

__all__ = [
    "DirectFunctionEncoder",
    "NativeData",
    "Observation",
    "Partition",
    "active_image_count",
    "capture_all12_8task_lowmem",
    "capture_all12_for_pixels",
    "choose_rows",
    "compute_bidirectional_dfunc",
    "export_all_coords",
    "ln_effect",
    "native_effect",
    "probe_ln_for_layer",
    "run_stage3_selftest",
    "run_stage3_spherical_space",
    "screen_and_masses_fast_gpu",
    "train_or_load_all12_spherical_encoders",
]
