"""Power checks (research-only): how much evidence a test needs before it can say anything.

- ``min_sample_size``: observations needed for a one-sample test of a mean to detect ``effect`` (in units of
  ``sd``) at level ``alpha`` with probability ``power``, using the normal approximation
  n = ((z_{1-a} + z_{power}) * sd / effect)^2, rounded up. Two-sided tests use z_{1-a/2}. The normal approximation
  slightly understates n against a t-test for small samples, so ``t_correction`` (default on) adds the usual
  z_{1-a}^2 / 2 term.
- ``power_of_mean_test``: the probability that such a test rejects with n observations if the true effect is
  ``effect`` (normal approximation, the dominant tail).
- ``min_track_record_length``: Bailey and Lopez de Prado's minimum number of observations for an observed Sharpe
  ratio to exceed a benchmark with the given confidence, allowing for skewness and kurtosis:
  1 + (1 - g3*SR + (g4-1)/4*SR^2) * (z_p / (SR - SR*))^2. It is exactly the length at which the PSR reaches
  ``confidence``.

These numbers are for pre-declaring minimum sample sizes. They never relax a test after the fact.
"""
from __future__ import annotations

import math
from statistics import NormalDist

from core.stats import DegenerateInput, StatsInputError

_N = NormalDist()


def _prob(x, what) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 < x < 1:
        raise StatsInputError(f"{what} must be strictly between 0 and 1")
    return float(x)


def _pos(x, what) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
        raise StatsInputError(f"{what} must be a positive finite number")
    return float(x)


def _z_alpha(alpha: float, two_sided: bool) -> float:
    return _N.inv_cdf(1 - alpha / 2) if two_sided else _N.inv_cdf(1 - alpha)


def min_sample_size(effect: float, sd: float, alpha: float = 0.05, power: float = 0.8, two_sided: bool = False,
                    t_correction: bool = True) -> int:
    e, s, a, pw = _pos(effect, "effect"), _pos(sd, "sd"), _prob(alpha, "alpha"), _prob(power, "power")
    if pw <= a:
        raise StatsInputError("power must exceed alpha")
    za, zb = _z_alpha(a, two_sided), _N.inv_cdf(pw)
    n = ((za + zb) * s / e) ** 2
    if t_correction:
        n += za ** 2 / 2
    return int(math.ceil(n - 1e-12))


def power_of_mean_test(n: int, effect: float, sd: float, alpha: float = 0.05, two_sided: bool = False) -> float:
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise StatsInputError("n must be an integer of at least 2")
    e, s, a = _pos(effect, "effect"), _pos(sd, "sd"), _prob(alpha, "alpha")
    return _N.cdf(e * math.sqrt(n) / s - _z_alpha(a, two_sided))


def min_track_record_length(sharpe: float, benchmark_sr: float, skew: float, kurtosis: float,
                            confidence: float = 0.95) -> float:
    """Observations (same periodicity as ``sharpe``) needed for PSR(benchmark_sr) to reach ``confidence``."""
    for name, v in (("sharpe", sharpe), ("benchmark_sr", benchmark_sr), ("skew", skew), ("kurtosis", kurtosis)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise StatsInputError(f"{name} must be a finite number")
    if kurtosis < 1:
        raise StatsInputError("kurtosis (non-excess) cannot be below 1")
    p = _prob(confidence, "confidence")
    if sharpe <= benchmark_sr:
        raise DegenerateInput("the Sharpe ratio does not exceed the benchmark; no track record length is enough")
    q = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe ** 2
    if not q > 0:
        raise DegenerateInput("the PSR variance term is not positive")
    return 1 + q * (_N.inv_cdf(p) / (sharpe - benchmark_sr)) ** 2
