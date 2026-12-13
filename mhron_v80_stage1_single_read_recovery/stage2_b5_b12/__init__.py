"""MHRON V8.0 Full 3-Task B5-B12 Stage I + Stage II (Lorentz vs Euclidean, Local Regions, Jacobian/Pullback, Native Compilation)."""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PKG_DIR / "artifacts"
REPORTS_DIR = PKG_DIR / "reports"
CACHE_TMP_DIR = Path("/tmp/mhron_stage2_b5_b12_cache")
BLOCKS_8 = (5, 6, 7, 8, 9, 10, 11, 12)
