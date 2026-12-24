"""Shared research statistics (RL2). Offline and research-only.

- ``dsr``: probabilistic and deflated Sharpe ratio. The deflated ratio needs an explicitly declared trial
  population, and the trial count N and the cross-trial Sharpe variance always come from that same population
  (the remedy for the 2026-11-04 DSR finding). Effective-N or programme-wide counts are reported alongside, never
  instead.
- ``bootstrap``: deterministic block bootstraps (grouped blocks, compatible with ``research/ml_lab.py``; circular
  fixed-length blocks).
- ``multiple``: Holm step-down adjustment and decisions over a declared family.
- ``power``: minimum sample size, power of a one-sample mean test, and the minimum track record length for a
  Sharpe ratio.

Every result carries ``research_only=True``. Nothing here is imported by trading, paper, execution, safety or
capital code, and a test enforces that. The library uses only the standard library and numpy (no scipy needed;
the normal distribution is ``statistics.NormalDist``).
"""
RESEARCH_ONLY = True


class StatsInputError(ValueError):
    """Invalid input: wrong type, non-finite, out of range, or too short."""


class DegenerateInput(StatsInputError):
    """Valid-looking input for which the statistic is undefined (zero variance, a single block, and so on)."""
