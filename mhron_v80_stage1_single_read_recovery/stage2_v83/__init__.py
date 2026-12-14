"""MHRON V8.3: Exact Micro-Basis, Direct Upper-Bound Diagnostic,
Paired Multi-View + Synthetic G2 + Restored 7.3 Flow + Non-Negative Factor Decoder,
and Blind Mechanistic & Functional Audits across B5-B12.
"""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
ARTIFACTS_DIR = PKG_DIR / "artifacts"
REPORTS_DIR = PKG_DIR / "reports"
B512_CACHE_DIR = Path("/tmp/mhron_stage2_b5_b12_cache")
V83_CACHE_DIR = Path("/tmp/mhron_stage2_v83_cache")

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
V83_CACHE_DIR.mkdir(parents=True, exist_ok=True)

BLOCKS_8 = (5, 6, 7, 8, 9, 10, 11, 12)
