"""Candidate Screening Re-Export (`stage1_dictionary/expansion.py`).

Kept minimal to avoid extra module layering; candidate screening and 3-step sharing live directly
in `stage1_dictionary/train_progressive.py`.
"""
from __future__ import annotations

from .train_progressive import CandidateSharePair, collect_sharing_candidates

__all__ = ["CandidateSharePair", "collect_sharing_candidates"]
