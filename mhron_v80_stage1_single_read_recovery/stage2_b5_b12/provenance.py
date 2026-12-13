"""Cryptographic provenance, cross-stage verification & test_dataset isolation checks for MHRON V8.0 B5-B12."""
import datetime
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from stage2_slim import ARTIFACTS_DIR as SLIM_ARTIFACTS_DIR
from stage2_slim.sparse_native_solver import build_or_load_test_hb4_cache

TEST_DATASET_ACCESS_COUNTER: Dict[str, int] = {"loads": 0}
EXPECTED_OFFICIAL_TEST_COUNTS: Dict[str, int] = {
    "MNIST": 10000,
    "Cars": 8041,
    "DTD": 1880,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_json_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    t_cpu = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(t_cpu.dtype).encode("utf-8"))
    h.update(str(tuple(t_cpu.shape)).encode("utf-8"))
    h.update(t_cpu.numpy().tobytes())
    return h.hexdigest()


def compute_stage_provenance(
    stage_name: str,
    data_hashes: Dict[str, str],
    weight_hashes: Dict[str, str],
    code_files: List[Path],
    config_obj: dict,
) -> dict:
    """Compute unified cryptographic tuple H = SHA256(H_data, H_weights, H_code, H_config)."""
    code_map = {}
    for p in sorted(code_files, key=lambda x: str(x)):
        if p.exists():
            code_map[p.name] = sha256_file(p)

    h_data = sha256_json_obj(data_hashes)
    h_weights = sha256_json_obj(weight_hashes)
    h_code = sha256_json_obj(code_map)
    h_config = sha256_json_obj(config_obj)
    h_unified = hashlib.sha256(f"{h_data}|{h_weights}|{h_code}|{h_config}".encode("utf-8")).hexdigest()
    return {
        "stage": stage_name,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "data_hashes": data_hashes,
        "weight_hashes": weight_hashes,
        "code_file_hashes": code_map,
        "H_data": h_data,
        "H_weights": h_weights,
        "H_code": h_code,
        "H_config": h_config,
        "H_unified": h_unified,
    }


def assert_upstream_provenance(
    upstream_report: dict,
    expected_manifest_sha: str,
    expected_v71_sha: str,
    stage_label: str,
) -> None:
    """Verify upstream JSON report belongs to the exact active Stage I manifest & V7.1 probe cache."""
    prov = upstream_report.get("provenance")
    if not isinstance(prov, dict):
        raise RuntimeError(f"Missing provenance block in upstream report {stage_label}")
    got_v71 = prov.get("data_hashes", {}).get("v71_probe_sha256")
    got_man = prov.get("weight_hashes", {}).get("stage1_manifest_sha256")
    if got_v71 != expected_v71_sha:
        raise RuntimeError(f"{stage_label} provenance mismatch v71_probe_sha256: {got_v71} != {expected_v71_sha}")
    if got_man != expected_manifest_sha:
        raise RuntimeError(f"{stage_label} provenance mismatch stage1_manifest_sha256: {got_man} != {expected_manifest_sha}")


def load_and_verify_test_hb4_cache_with_provenance(wrapper, val_preprocess) -> Tuple[dict, dict]:
    """Load/verify official test_dataset FP32 B4 cache once and record full cryptographic provenance."""
    TEST_DATASET_ACCESS_COUNTER["loads"] += 1
    test_caches = build_or_load_test_hb4_cache(wrapper, val_preprocess)

    cache_path = SLIM_ARTIFACTS_DIR / "test_dataset_b4_fp32.pt"
    cache_sha = sha256_file(cache_path) if cache_path.exists() else "missing"
    cache_mtime = (
        datetime.datetime.fromtimestamp(cache_path.stat().st_mtime, tz=datetime.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
        if cache_path.exists()
        else "missing"
    )
    ln_post_w_sha = sha256_tensor(wrapper.visual.ln_post.weight)

    per_task = {}
    counts_match = True
    for task, pack in test_caches.items():
        n_img = int(len(pack["labels"]))
        counts_match = counts_match and (n_img == EXPECTED_OFFICIAL_TEST_COUNTS.get(task, -1))
        per_task[task] = {
            "n_images": n_img,
            "expected_official_count": EXPECTED_OFFICIAL_TEST_COUNTS.get(task),
            "hb4_shape": list(pack["hb4"].shape),
            "hb4_dtype": str(pack["hb4"].dtype),
            "labels_sha256": sha256_tensor(pack["labels"]),
            "hb4_cls_token_sha256": sha256_tensor(pack["hb4"][0]),
        }

    prov = {
        "in_process_load_counter": int(TEST_DATASET_ACCESS_COUNTER["loads"]),
        "cache_path": str(cache_path),
        "cache_file_sha256": cache_sha,
        "cache_mtime_utc": cache_mtime,
        "clip_visual_ln_post_weight_sha256": ln_post_w_sha,
        "val_preprocess_repr": repr(val_preprocess),
        "expected_official_test_counts_match": bool(counts_match),
        "per_task": per_task,
    }
    return test_caches, prov
