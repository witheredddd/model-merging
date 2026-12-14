"""Experiment B: Strictly Intra-Task Hyperbolic Capability Hierarchy Diagnosis, Emergence & Blind Causal Verification."""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
ARTIFACTS_DIR = PKG_DIR / "artifacts"
REPORTS_DIR = PKG_DIR / "reports"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
