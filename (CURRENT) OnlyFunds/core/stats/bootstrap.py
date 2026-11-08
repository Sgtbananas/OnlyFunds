"""Deterministic block bootstraps for dependent returns (research-only).

- ``grouped_block_bootstrap_mean`` resamples whole predefined blocks (calendar months, 182-day entry blocks, week
  clusters). For the same values, blocks and seed it gives exactly the numbers of ``research/ml_lab.py``
  ``block_bootstrap_mean`` (same random draws), so existing results stay comparable.
- ``circular_block_bootstrap`` resamples fixed-length blocks of consecutive observations, wrapping at the end.

**Determinism:** a seed is always required. The same inputs and seed give identical results, and nothing global is
used.

**The one-sided p-value** for "the mean is <= 0" uses the conservative (1 + k) / (n + 1) form, as in the R5
preregistered bootstrap. The raw share is reported as well.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from core.stats import DegenerateInput, StatsInputError

MIN_BOOT = 100


@dataclass(frozen=True)
class BootstrapResult:
    method: str
    estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    share_le_0: float
    p_one_sided_le_0: float
    n_boot: int
    n_obs: int
    n_blocks: int
    seed: int
    research_only: bool = True


def _values(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or v.size < 2:
        raise StatsInputError("values must be a 1-D sequence of at least 2 numbers")
    if not np.all(np.isfinite(v)):
        raise StatsInputError("values must all be finite (no NaN or infinity)")
    return v


def _params(n_boot, seed, confidence):
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < MIN_BOOT:
        raise StatsInputError(f"n_boot must be an integer of at least {MIN_BOOT}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise StatsInputError("an explicit non-negative integer seed is required (results must be reproducible)")
    if isinstance(confidence, bool) or not isinstance(confidence, float) or not 0 < confidence < 1:
        raise StatsInputError("confidence must be a float strictly between 0 and 1")


def _result(method, stats, estimate, confidence, n_boot, n_obs, n_blocks, seed) -> BootstrapResult:
    tail = (1 - confidence) / 2 * 100
    k = int((stats <= 0).sum())
    return BootstrapResult(method=method, estimate=float(estimate), ci_low=float(np.percentile(stats, tail)),
                           ci_high=float(np.percentile(stats, 100 - tail)), confidence=confidence,
                           share_le_0=float(k / n_boot), p_one_sided_le_0=float((1 + k) / (n_boot + 1)),
                           n_boot=int(n_boot), n_obs=int(n_obs), n_blocks=int(n_blocks), seed=int(seed))


def grouped_block_bootstrap_mean(values: Sequence[float], block_ids: Sequence, n_boot: int, seed: int,
                                 confidence: float = 0.95) -> BootstrapResult:
    """Mean over observations, resampling whole blocks with replacement."""
    v = _values(values)
    _params(n_boot, seed, confidence)
    b = np.asarray(block_ids)
    if b.ndim != 1 or b.size != v.size:
        raise StatsInputError("block_ids must be 1-D and the same length as values")
    ub, inv = np.unique(b, return_inverse=True)
    if len(ub) < 2:
        raise DegenerateInput("at least 2 blocks are needed; one block cannot be resampled")
    sums = np.bincount(inv, weights=v, minlength=len(ub))
    cnts = np.bincount(inv, minlength=len(ub)).astype(float)
    rng = np.random.default_rng(int(seed))
    draw = rng.integers(0, len(ub), size=(int(n_boot), len(ub)))
    means = sums[draw].sum(axis=1) / cnts[draw].sum(axis=1)
    return _result("grouped_block_mean", means, v.mean(), confidence, n_boot, v.size, len(ub), seed)


def circular_block_bootstrap_mean(values: Sequence[float], block_len: int, n_boot: int, seed: int,
                                  confidence: float = 0.95) -> BootstrapResult:
    """Mean over observations, resampling consecutive blocks of ``block_len`` (circular)."""
    v = _values(values)
    _params(n_boot, seed, confidence)
    n = v.size
    if isinstance(block_len, bool) or not isinstance(block_len, (int, np.integer)) or block_len < 1:
        raise StatsInputError("block_len must be a positive integer")
    if block_len >= n:
        raise DegenerateInput("block_len must be shorter than the series; a single block cannot be resampled")
    k = math.ceil(n / block_len)
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, n, size=(int(n_boot), k))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]) % n
    idx = idx.reshape(int(n_boot), k * block_len)[:, :n]
    means = v[idx].mean(axis=1)
    return _result("circular_block_mean", means, v.mean(), confidence, n_boot, n, k, seed)
