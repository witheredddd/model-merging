"""Transitive provenance, 4-way split isolation, and honest supervision ledger for V8.2 Pre-EC."""
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent

from stage2_b5_b12.provenance import (
    TEST_DATASET_ACCESS_COUNTER,
    assert_upstream_provenance,
    sha256_file,
    sha256_json_obj,
    sha256_tensor,
)
from stage2_v80.data_splits import TASKS

MIN_FREE_DISK_BYTES = 3 * (1024 ** 3)


def check_disk_budget(path_str: str = "/root/autodl-tmp") -> float:
    free_b = shutil.disk_usage(path_str).free
    if free_b < MIN_FREE_DISK_BYTES:
        raise RuntimeError(f"Low disk on {path_str}: {free_b / (1024**3):.2f} GiB < 3.00 GiB")
    return free_b / (1024 ** 3)


def collect_transitive_repo_code_files(entry_file: Path) -> List[Path]:
    """Collect all Python source files under _REPO_ROOT currently loaded in sys.modules + entry_file."""
    seen: Dict[str, Path] = {}
    root_res = _REPO_ROOT.resolve()
    ef = Path(entry_file).resolve()
    if ef.exists():
        seen[str(ef)] = ef
    for mod in list(sys.modules.values()):
        mfile = getattr(mod, "__file__", None)
        if not mfile or not str(mfile).endswith(".py"):
            continue
        try:
            mp = Path(mfile).resolve()
            mp.relative_to(root_res)
        except Exception:
            continue
        if mp.exists():
            seen[str(mp)] = mp
    return sorted(seen.values(), key=lambda p: str(p.relative_to(root_res)))


def compute_transitive_stage_provenance(
    stage_name: str,
    entry_file: Path,
    data_hashes: Dict[str, str],
    weight_hashes: Dict[str, str],
    config_obj: dict,
    extra_code_files: List[Path] = (),
) -> dict:
    """Compute unified provenance covering ALL transitively loaded repo modules under _REPO_ROOT."""
    assert TEST_DATASET_ACCESS_COUNTER["loads"] == 0, (
        f"Pre-EC protocol violation: test_dataset accessed ({TEST_DATASET_ACCESS_COUNTER['loads']} loads)!"
    )
    root_res = _REPO_ROOT.resolve()
    code_files = collect_transitive_repo_code_files(entry_file)
    for ep in extra_code_files:
        erp = Path(ep).resolve()
        if erp.exists() and erp not in code_files:
            code_files.append(erp)

    code_map: Dict[str, str] = {}
    for p in sorted(code_files, key=lambda x: str(x.resolve().relative_to(root_res))):
        rel_key = p.resolve().relative_to(root_res).as_posix()
        code_map[rel_key] = sha256_file(p)

    h_data = sha256_json_obj(data_hashes)
    h_weights = sha256_json_obj(weight_hashes)
    h_code = sha256_json_obj(code_map)
    h_config = sha256_json_obj(config_obj)
    h_unified = hashlib.sha256(f"{h_data}|{h_weights}|{h_code}|{h_config}".encode("utf-8")).hexdigest()
    return {
        "stage": stage_name,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "test_dataset_access_loads": int(TEST_DATASET_ACCESS_COUNTER["loads"]),
        "n_transitive_code_files_hashed": len(code_map),
        "data_hashes": data_hashes,
        "weight_hashes": weight_hashes,
        "code_file_hashes": code_map,
        "H_data": h_data,
        "H_weights": h_weights,
        "H_code": h_code,
        "H_config": h_config,
        "H_unified": h_unified,
    }


def verify_four_way_split_isolation(probe: dict, probes: dict) -> dict:
    """Verify exact pairwise disjointness of all 7 V7.1 splits + Stage II/III role sets."""
    split_names = ("train_rec", "val_a_fp", "train_fp_a", "train_fp_b", "val_b_fp", "audit3_sel", "audit3_int")
    sets_all = {s: set(probe[s].tolist()) for s in split_names}
    n_pairs = 0
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            assert sets_all[s1].isdisjoint(sets_all[s2]), f"Overlap between {s1} and {s2}!"
            n_pairs += 1

    stage2_splits = ("train_fp_a", "train_fp_b", "val_b_fp", "audit3_sel", "audit3_int")
    stage2_sets = {s: set(probes["splits"][s]["global_indices"].tolist()) for s in stage2_splits}
    for s in stage2_splits:
        assert stage2_sets[s].issubset(sets_all[s]), f"Subsample {s} escapes parent split!"
        assert sets_all["train_rec"].isdisjoint(stage2_sets[s])
        assert sets_all["val_a_fp"].isdisjoint(stage2_sets[s])

    four_roles = {
        "search_fit": stage2_sets["train_fp_a"] | stage2_sets["train_fp_b"],
        "stage2_val": stage2_sets["val_b_fp"],
        "candidate_select": stage2_sets["audit3_sel"],
        "audit_holdout": stage2_sets["audit3_int"],
    }
    role_keys = list(four_roles.keys())
    for i in range(len(role_keys)):
        for j in range(i + 1, len(role_keys)):
            assert four_roles[role_keys[i]].isdisjoint(four_roles[role_keys[j]]), (
                f"4-way role overlap between {role_keys[i]} and {role_keys[j]}!"
            )

    per_role_counts = {}
    for rname in stage2_splits:
        tids = probes["splits"][rname]["task_ids"]
        per_role_counts[rname] = {TASKS[t]: int((tids == t).sum()) for t in range(3)}

    return {
        "all_7_raw_split_pairs_disjoint": n_pairs,
        "four_way_ec_isolation_verified": True,
        "test_dataset_loads": int(TEST_DATASET_ACCESS_COUNTER["loads"]),
        "test_dataset_untouched": TEST_DATASET_ACCESS_COUNTER["loads"] == 0,
        "per_split_task_counts": per_role_counts,
    }


def build_supervision_and_split_ledger() -> dict:
    """Explicit, non-tautological audit ledger describing actual supervision and data used per stage."""
    return {
        "Stage_I_RW_Recovery": {
            "fit_split": "train_rec",
            "val_split": "val_a_fp (+ val_b_fp manifest check)",
            "trajectory": "single_task_own_expert_trajectory",
            "supervision": "per_task_per_block_independent_mlp_diff",
        },
        "Stage_II_G1_Factor_Discovery": {
            "fit_split": "train_fp_a, train_fp_b (independent dual-view fits)",
            "val_split": "val_b_fp (M2M map fitting)",
            "audit_split": "audit3_int (blind OOS M2M + own-expert residual FVU)",
            "supervision": "per_single_task_module_independent (zero cross-task loss)",
        },
        "Stage_II_G2_P4_Joint_Space_and_Regions": {
            "fit_split": "train_fp_a, train_fp_b (plus 64-img finite-sample subviews)",
            "val_split": "val_b_fp (early-stopping on Slate-KL + reencoded D_func + region MC)",
            "audit_split": "audit3_int (blind re-encoded relational, D_func, region R_i, Pullback G_F)",
            "supervision": "pairwise_intra_and_inter_proxy_affinities + dual_view_gram_fvu + variational_region_KL (NO artificial L_resp)",
        },
        "Stage_II_P3_Cross_Layer_Intervention": {
            "train_graph_split": "train_fp_a (leak-free P3 causal coupling graph for joint mutations)",
            "audit_split": "audit3_int (all 7 adjacent block pairs B5->B6..B11->B12 real do(C_U=0))",
            "trajectory": "single_task_own_expert_residual_stream",
            "supervision": "none (pure causal audit + matched random subset null)",
        },
        "Stage_III_Pre_EC_Interface": {
            "fit_split": "search_fit = train_fp_a U train_fp_b (sequential propagation + Native Compiler)",
            "compiler_calib_split": "stage2_val = val_b_fp (per-block lambda_g calibration & baseline errors)",
            "candidate_select_split": "audit3_sel (Valid Region task CE check + Pre-EC Pareto vector selection)",
            "audit_split": "audit3_int (blind OOS region native diff CosSim/R_amp & selected candidate evaluation)",
            "official_test_dataset": "UNTOUCHED (0 loads)",
            "supervision": "task_level_CE_vector + differential_native_loss (multi-gen EC loop intentionally deferred)",
        },
    }
