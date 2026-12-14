"""Stage III B5 Multi-Expert Function-Preserving Nonlinear Sparse Neuron Recovery Benchmark.

Standalone post-V8.4 validation package evaluating native QuickGELU CLIP MLP recovery
at B5 (block index 4) across 2-task expert pairs, with strict 4-way split isolation
and zero access to official `test_dataset` (`test_dataset_loads == 0`).
"""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
REPORTS_DIR = PKG_DIR / "reports"
ARTIFACTS_DIR = PKG_DIR / "artifacts"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_BLOCK_NAME = "B5"
TARGET_GLOB_L = 0
TARGET_CLIP_BLOCK_IDX = 4
