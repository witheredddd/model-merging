"""MHRON V8.4 Hyperbolic Capability Region Decoder package."""

from pathlib import Path

V84_ROOT = Path(__file__).resolve().parent
V84_REPORTS_DIR = V84_ROOT / "reports"
V84_ARTIFACTS_DIR = V84_ROOT / "artifacts"

__all__ = ["V84_ROOT", "V84_REPORTS_DIR", "V84_ARTIFACTS_DIR"]
