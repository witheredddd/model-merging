"""Slim MHRON V8.0 Stage II pipeline: capability grouping, Lorentz-64D + D_func, sparse native reconstruction, and P3/P4 audits."""

from pathlib import Path

SLIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = SLIM_DIR.parent
ARTIFACTS_DIR = SLIM_DIR / "artifacts"
REPORTS_DIR = SLIM_DIR / "reports"
