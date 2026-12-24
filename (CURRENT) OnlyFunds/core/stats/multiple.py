"""Holm step-down multiple-testing correction over a declared family (research-only).

``holm_adjust`` gives the same adjusted p-values as ``research/ml_lab.py`` ``holm`` and the R5 ``r5_stats.holm``:
sort ascending, multiply the k-th smallest (0-based) by (m - k), cap at 1, and enforce monotonicity with a running
maximum. Ties keep their input order (Python's stable sort), which does not change any adjusted value.

``holm_decisions`` applies a family-wise alpha. The family is the whole declared set of hypotheses: a test may not
be dropped after seeing its p-value, so the caller passes every member, including failed ones.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping

from core.stats import StatsInputError


def _check(pvals: Mapping[str, float]) -> None:
    if not isinstance(pvals, Mapping) or not pvals:
        raise StatsInputError("p-values must be a non-empty mapping of hypothesis id to p-value")
    for k, p in pvals.items():
        if not isinstance(k, str) or not k:
            raise StatsInputError("hypothesis ids must be non-empty strings")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
            raise StatsInputError(f"p-value of {k!r} must be a finite number in [0, 1]")


def holm_adjust(pvals: Mapping[str, float]) -> Dict[str, float]:
    _check(pvals)
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * float(p)))
        out[name] = running
    return {name: out[name] for name in pvals}


@dataclass(frozen=True)
class HolmDecision:
    family: str
    alpha: float
    adjusted: Dict[str, float]
    rejected: Dict[str, bool]
    family_size: int
    research_only: bool = True
    notes: list = field(default_factory=list)


def holm_decisions(family: str, pvals: Mapping[str, float], alpha: float = 0.05) -> HolmDecision:
    if not isinstance(family, str) or not family.strip():
        raise StatsInputError("the family needs a name")
    if isinstance(alpha, bool) or not isinstance(alpha, float) or not 0 < alpha < 1:
        raise StatsInputError("alpha must be a float strictly between 0 and 1")
    adj = holm_adjust(pvals)
    return HolmDecision(family=family, alpha=alpha, adjusted=adj, rejected={k: v <= alpha for k, v in adj.items()},
                        family_size=len(adj))
