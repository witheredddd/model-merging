"""MHRON V8.2 Revised Stage II + Stage III Pre-EC Interface across B5-B12 (24 Modules)."""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
REPORTS_DIR = PKG_DIR / "reports"
ARTIFACTS_DIR = PKG_DIR / "artifacts"
CACHE_TMP_DIR = Path("/tmp/mhron_stage2_b5_b12_cache")
PRE_EC_CACHE_DIR = Path("/tmp/mhron_stage2_pre_ec_cache")
BLOCKS_8 = (5, 6, 7, 8, 9, 10, 11, 12)
