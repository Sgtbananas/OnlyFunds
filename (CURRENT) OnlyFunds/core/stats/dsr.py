"""Probabilistic and deflated Sharpe ratios (Bailey and Lopez de Prado 2012, 2014).

The definitions match the R5 implementation (``r5_stats.dsr``) and the 2026-11-04 audit (``DSR_RECALCULATION.md``),
both in Sharpe units per period:

    SR     = mean(r) / std(r, ddof=1)
    g3, g4 = skewness and non-excess kurtosis of r (population moments, as scipy's defaults)
    V      = variance (ddof=1) of the trials' per-period Sharpe ratios
    SR0    = sqrt(V) * [ (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)) ],   gamma = Euler-Mascheroni
    z      = (SR - SR0) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2)
    DSR    = Phi(z)          (PSR is the same with SR0 replaced by any benchmark SR*)

**The population rule (fixes the 2026-11-04 finding).** The original code used N = 10 registered trials, but took
the variance V from only 8 of them, which made results look better than the registered rule. Here:
- a ``TrialPopulation`` is declared explicitly, with every trial's Sharpe ratio and the declared trial count;
- the declared count must equal the number of Sharpe ratios supplied, or ``PopulationMismatch`` is raised;
- N and V are both taken from that one population;
- the candidate must be one of its trials, with the same Sharpe ratio;
- effective-N or programme-wide counts can be passed as ``sensitivity_n``. They are reported side by side and never
  replace the primary result.

Research-only: a DSR value is evidence for a research decision, never an instruction to trade.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from core.stats import DegenerateInput, StatsInputError

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()
REL_TOL_SR = 1e-9


class PopulationMismatch(StatsInputError):
    """The trial count, the variance population and the candidate do not describe the same declared trials."""


def _finite(x, what) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(x):
        raise StatsInputError(f"{what} must be a finite number")
    return float(x)


# ------------------------------------------------------------------------------------- moments
@dataclass(frozen=True)
class SharpeMoments:
    """Per-period Sharpe ratio and the moments the PSR/DSR denominator needs."""
    n_obs: int
    sharpe: float
    skew: float
    kurtosis: float  # non-excess (a normal distribution has 3)

    def __post_init__(self):
        if isinstance(self.n_obs, bool) or not isinstance(self.n_obs, (int, np.integer)) or self.n_obs < 3:
            raise StatsInputError("n_obs must be an integer of at least 3")
        _finite(self.sharpe, "sharpe")
        _finite(self.skew, "skew")
        if _finite(self.kurtosis, "kurtosis") < 1:
            raise StatsInputError("kurtosis (non-excess) cannot be below 1")


def sharpe_moments(returns: Sequence[float]) -> SharpeMoments:
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 3:
        raise StatsInputError("returns must be a 1-D sequence of at least 3 values")
    if not np.all(np.isfinite(r)):
        raise StatsInputError("returns must all be finite (no NaN or infinity)")
    sd = float(r.std(ddof=1))
    if sd == 0.0 or not math.isfinite(sd):
        raise DegenerateInput("returns have zero variance; the Sharpe ratio is undefined")
    d = r - r.mean()
    m2 = float(np.mean(d ** 2))
    return SharpeMoments(n_obs=int(r.size), sharpe=float(r.mean() / sd), skew=float(np.mean(d ** 3) / m2 ** 1.5),
                         kurtosis=float(np.mean(d ** 4) / m2 ** 2))


def _denominator(m: SharpeMoments) -> float:
    q = 1.0 - m.skew * m.sharpe + (m.kurtosis - 1.0) / 4.0 * m.sharpe ** 2
    if not q > 0:
        raise DegenerateInput("the PSR variance term 1 - g3*SR + (g4-1)/4*SR^2 is not positive")
    return math.sqrt(q)


def psr_z(m: SharpeMoments, benchmark_sr: float) -> float:
    return (m.sharpe - _finite(benchmark_sr, "benchmark_sr")) * math.sqrt(m.n_obs - 1) / _denominator(m)


def probabilistic_sharpe(m: SharpeMoments, benchmark_sr: float = 0.0) -> float:
    """P(true SR > benchmark_sr), both per period."""
    return _N.cdf(psr_z(m, benchmark_sr))


def expected_max_sharpe(n_trials: float, variance: float) -> float:
    """SR0: the expected maximum Sharpe ratio of ``n_trials`` unskilled trials with cross-trial variance ``variance``."""
    n = _finite(n_trials, "n_trials")
    v = _finite(variance, "variance")
    if n <= 1:
        raise StatsInputError("n_trials must be greater than 1")
    if v < 0:
        raise StatsInputError("variance cannot be negative")
    return math.sqrt(v) * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n) + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n * math.e)))


# ------------------------------------------------------------------------------------- population
@dataclass(frozen=True)
class TrialPopulation:
    name: str
    sharpe_by_trial: Mapping[str, float]
    declared_n: int
    periods_per_year: float
    source: str  # where the trial list comes from (register ids, preregistration), for the audit trail

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise StatsInputError("the population needs a name")
        if not isinstance(self.source, str) or not self.source.strip():
            raise StatsInputError("the population needs a source (register ids or preregistration reference)")
        if not isinstance(self.sharpe_by_trial, Mapping) or len(self.sharpe_by_trial) < 2:
            raise StatsInputError("a trial population needs at least 2 trials")
        for k, v in self.sharpe_by_trial.items():
            if not isinstance(k, str) or not k:
                raise StatsInputError("trial ids must be non-empty strings")
            _finite(v, f"Sharpe ratio of trial {k}")
        if isinstance(self.declared_n, bool) or not isinstance(self.declared_n, (int, np.integer)):
            raise StatsInputError("declared_n must be an integer (use sensitivity_n for fractional effective N)")
        if self.declared_n != len(self.sharpe_by_trial):
            raise PopulationMismatch(
                f"population '{self.name}' declares N = {self.declared_n} trials but supplies "
                f"{len(self.sharpe_by_trial)} Sharpe ratios; N and the variance must come from the same trials")
        if _finite(self.periods_per_year, "periods_per_year") <= 0:
            raise StatsInputError("periods_per_year must be positive")

    @property
    def n(self) -> int:
        return len(self.sharpe_by_trial)

    @property
    def variance(self) -> float:
        v = float(np.var(np.array(list(self.sharpe_by_trial.values()), dtype=float), ddof=1))
        if v == 0.0:
            raise DegenerateInput(f"population '{self.name}': all trials have the same Sharpe ratio (variance 0)")
        return v

    @property
    def fingerprint(self) -> str:
        body = {"name": self.name, "source": self.source, "declared_n": int(self.declared_n),
                "periods_per_year": float(self.periods_per_year),
                "sharpe_by_trial": {k: float(v) for k, v in sorted(self.sharpe_by_trial.items())}}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class DSRResult:
    trial_id: str
    population: str
    population_fingerprint: str
    n_trials: int
    variance: float
    sharpe: float
    sharpe_annual: float
    sr0: float
    sr0_annual: float
    z: float
    dsr: float
    sensitivity: Dict[str, Dict[str, float]] = field(default_factory=dict)
    research_only: bool = True

    def passes(self, bar: float = 0.95) -> bool:
        """The primary DSR only; sensitivities never rescue a result."""
        return self.dsr >= _finite(bar, "bar")


def deflated_sharpe(population: TrialPopulation, trial_id: str, moments: SharpeMoments,
                    sensitivity_n: Optional[Mapping[str, float]] = None) -> DSRResult:
    if not isinstance(population, TrialPopulation):
        raise StatsInputError("population must be a declared TrialPopulation")
    if trial_id not in population.sharpe_by_trial:
        raise PopulationMismatch(f"trial {trial_id!r} is not in population '{population.name}'")
    expected = float(population.sharpe_by_trial[trial_id])
    if not math.isclose(moments.sharpe, expected, rel_tol=REL_TOL_SR, abs_tol=1e-12):
        raise PopulationMismatch(f"trial {trial_id!r}: Sharpe {moments.sharpe!r} differs from the population's "
                                 f"{expected!r}; the candidate and the population must use the same returns")
    v = population.variance
    sr0 = expected_max_sharpe(population.n, v)
    z = psr_z(moments, sr0)
    ann = math.sqrt(population.periods_per_year)
    sens = {}
    for label, n_alt in (sensitivity_n or {}).items():
        s0 = expected_max_sharpe(n_alt, v)
        zz = psr_z(moments, s0)
        sens[str(label)] = {"n_trials": float(n_alt), "sr0": s0, "sr0_annual": s0 * ann, "z": zz, "dsr": _N.cdf(zz)}
    return DSRResult(trial_id=trial_id, population=population.name, population_fingerprint=population.fingerprint,
                     n_trials=population.n, variance=v, sharpe=moments.sharpe, sharpe_annual=moments.sharpe * ann,
                     sr0=sr0, sr0_annual=sr0 * ann, z=z, dsr=_N.cdf(z), sensitivity=sens)


# ------------------------------------------------------------------------------------- effective number of trials
def _corr(c) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] < 2:
        raise StatsInputError("a correlation matrix must be square with at least 2 trials")
    if not np.all(np.isfinite(c)) or not np.allclose(c, c.T, atol=1e-12) or not np.allclose(np.diag(c), 1.0):
        raise StatsInputError("a correlation matrix must be finite, symmetric and have a unit diagonal")
    if np.any(np.abs(c) > 1 + 1e-12):
        raise StatsInputError("correlations must lie in [-1, 1]")
    return c


def effective_trials_participation_ratio(corr) -> float:
    """(sum of eigenvalues)^2 / sum of squared eigenvalues; between 1 and the number of trials."""
    lam = np.linalg.eigvalsh(_corr(corr))
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def effective_trials_mean_correlation(corr) -> float:
    """rho_bar + (1 - rho_bar) * m, with rho_bar the mean off-diagonal correlation (as in the 2026-11-04 audit)."""
    c = _corr(corr)
    m = c.shape[0]
    rho = (c.sum() - m) / (m * (m - 1))
    return float(rho + (1 - rho) * m)
