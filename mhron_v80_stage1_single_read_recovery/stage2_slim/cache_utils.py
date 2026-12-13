"""Cache provenance and SHA256 verification utilities for Stage II Route A."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_v80.data_splits import V71_CACHE_PATH, atomic_save

STAGE1_MANIFEST_PATH = _REPO_ROOT / "stage2_v80" / "artifacts" / "stage1_manifest.json"
DEFAULT_CODE_VERSION = "route_a_v1"


def get_live_source_hashes(
    stage1_manifest_path: Path = STAGE1_MANIFEST_PATH,
    v71_probe_path: str = V71_CACHE_PATH,
) -> Dict[str, str]:
    """Compute live SHA256 hashes of the Stage-I manifest and V7.1 probe cache."""
    m_path = Path(stage1_manifest_path)
    p_path = Path(v71_probe_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Missing Stage-I manifest at {m_path}")
    if not p_path.exists():
        raise FileNotFoundError(f"Missing V7.1 probe cache at {p_path}")
    return {
        "stage1_manifest_sha256": sup.sha256_file(m_path),
        "v71_probe_sha256": sup.sha256_file(p_path),
    }


def compute_cache_key(
    stage1_manifest_sha256: str,
    v71_probe_sha256: str,
    cfg: Optional[Dict[str, Any]] = None,
    code_version: str = DEFAULT_CODE_VERSION,
) -> str:
    """Compute deterministic SHA256 cache key binding source hashes, config, and code version."""
    payload = {
        "stage1_manifest_sha256": str(stage1_manifest_sha256),
        "v71_probe_sha256": str(v71_probe_sha256),
        "cfg": cfg or {},
        "code_version": str(code_version),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_or_tag_cache(
    cache_path: Path,
    cfg: Optional[Dict[str, Any]] = None,
    code_version: str = DEFAULT_CODE_VERSION,
    stage1_manifest_path: Path = STAGE1_MANIFEST_PATH,
    v71_probe_path: str = V71_CACHE_PATH,
) -> Dict[str, Any]:
    """Verify existing cache provenance key against live hashes, or tag untagged Gate-1 caches after verification."""
    c_path = Path(cache_path)
    if not c_path.exists():
        raise FileNotFoundError(f"Cache file not found: {c_path}")

    live = get_live_source_hashes(stage1_manifest_path, v71_probe_path)
    expected_key = compute_cache_key(
        live["stage1_manifest_sha256"],
        live["v71_probe_sha256"],
        cfg=cfg,
        code_version=code_version,
    )

    obj = torch.load(c_path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict in cache {c_path}, got {type(obj)}")

    prov = obj.get("_cache_provenance")
    if prov is not None:
        if prov.get("stage1_manifest_sha256") != live["stage1_manifest_sha256"]:
            raise RuntimeError(
                f"Cache {c_path.name} stage1_manifest_sha256 mismatch: "
                f"{prov.get('stage1_manifest_sha256')} vs live {live['stage1_manifest_sha256']}"
            )
        if prov.get("v71_probe_sha256") != live["v71_probe_sha256"]:
            raise RuntimeError(
                f"Cache {c_path.name} v71_probe_sha256 mismatch: "
                f"{prov.get('v71_probe_sha256')} vs live {live['v71_probe_sha256']}"
            )
        if cfg is not None and prov.get("cache_key") != expected_key:
            raise RuntimeError(
                f"Cache {c_path.name} cache_key mismatch: {prov.get('cache_key')} vs expected {expected_key}"
            )
        status = "verified_existing_tag"
    else:
        obj["_cache_provenance"] = {
            "cache_key": expected_key,
            "stage1_manifest_sha256": live["stage1_manifest_sha256"],
            "v71_probe_sha256": live["v71_probe_sha256"],
            "cfg": cfg or {},
            "code_version": code_version,
        }
        atomic_save(obj, c_path)
        status = "tagged_after_live_hash_check"

    return {
        "file": str(c_path),
        "status": status,
        "cache_key": obj["_cache_provenance"]["cache_key"],
        "stage1_manifest_sha256": live["stage1_manifest_sha256"],
        "v71_probe_sha256": live["v71_probe_sha256"],
    }
