"""MHRON V8.3 Targeted Diagnostics (Frozen 7004e62):
D1 (5-Fold Factor-ID Holdout), D2 (4.1x L0 Anatomy + Packet vs Canonical c_prim),
and D3 (Fingerprint Identifiability + Post-Decoder RW Composition).
"""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
REPORTS_DIR = PKG_DIR / "reports"
V83_ARTIFACTS_DIR = REPO_ROOT / "stage2_v83" / "artifacts"
V83_REPORTS_DIR = REPO_ROOT / "stage2_v83" / "reports"
B512_CACHE_DIR = Path("/tmp/mhron_stage2_b5_b12_cache")
V83_CACHE_DIR = Path("/tmp/mhron_stage2_v83_cache")

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
BLOCKS_8 = (5, 6, 7, 8, 9, 10, 11, 12)
