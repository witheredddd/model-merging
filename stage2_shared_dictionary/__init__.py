"""Stage 2: 8-Expert Feature Caches & Progressive Shared Native RW Dictionary (`stage2_shared_dictionary`)."""
from .progressive_merging import (
    CandidateSharePair,
    build_or_load_8task_teacher_caches,
    build_progressive_shared_dictionary,
    collect_sharing_candidates,
    evaluate_task_on_val_cache,
    measure_dict_vs_native_writeback,
    run_stage2_selftest,
)
from .rw_dictionary import (
    LayerParamOverride,
    LayerSharedRWDictionary,
    ProgressiveSharedDictionary,
)

__all__ = [
    "CandidateSharePair",
    "LayerParamOverride",
    "LayerSharedRWDictionary",
    "ProgressiveSharedDictionary",
    "build_or_load_8task_teacher_caches",
    "build_progressive_shared_dictionary",
    "collect_sharing_candidates",
    "evaluate_task_on_val_cache",
    "measure_dict_vs_native_writeback",
    "run_stage2_selftest",
]
