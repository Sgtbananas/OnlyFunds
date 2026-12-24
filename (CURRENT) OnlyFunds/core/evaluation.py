"""Strategy evaluation across datasets / market regimes.

Answers "does anything have an edge?" with the metrics that matter after
costs: net return vs buy-and-hold, max drawdown, profit factor, expectancy,
Sharpe/Sortino, trade frequency, and out-of-sample walk-forward results.
A strategy is only called ``credible`` when its walk-forward out-of-sample
result is positive after costs on most folds, beats buy-and-hold, has
enough trades, and its profit factor exceeds 1.1.
"""
from __future__ import annotations

import copy
import logging
from typing import Dict, Iterable, List, Optional

import pandas as pd

from core.autotune import walk_forward
from core.backtester import BacktestConfig, run_backtest

EVAL_GRID = {"threshold": [0.25, 0.35, 0.45], "exit_rules.stop_atr_mult": [1.0, 1.5, 2.0]}
COLUMNS = ["dataset", "strategy", "trades", "trades_per_day", "total_return_pct", "buy_and_hold_return_pct",
           "max_drawdown_pct", "profit_factor", "expectancy", "win_rate_pct", "sharpe", "sortino", "fees_paid"]
VERDICT_FIXED_METRICS = ("trades", "profit_factor", "total_return_pct", "buy_and_hold_return_pct")
VERDICT_WF_METRICS = ("oos_compounded_return_pct", "oos_buy_hold_compounded_pct", "profitable_folds", "folds")

logger = logging.getLogger(__name__)


def _missing_metrics(row: pd.Series, metrics: Iterable[str], ds, st, source: str) -> set:
    """Return the metrics that are absent, None or NaN in ``row``, logging a warning for each."""
    missing = set()
    for m in metrics:
        if m not in row.index or pd.isna(row[m]):
            value = "absent" if m not in row.index else repr(row[m])
            logger.warning("verdict: %s metric %r is missing or NaN (value=%s) for dataset=%r strategy=%r; "
                           "row cannot be credible", source, m, value, ds, st)
            missing.add(m)
    return missing


def _oos_buy_hold_compounded(folds: pd.DataFrame, ds, st) -> float:
    """Compound per-fold OOS buy-and-hold returns (in %) into one figure.

    Returns NaN, with a warning naming the dataset, strategy and condition, when
    the folds are empty, lack ``oos_buy_hold_pct`` or contain a missing/NaN value,
    so ``verdict`` reports a missing benchmark instead of comparing against 0%.
    """
    if "oos_buy_hold_pct" not in folds.columns:
        condition = "column 'oos_buy_hold_pct' absent from walk-forward folds"
    elif len(folds) == 0:
        condition = "walk-forward folds are empty"
    else:
        bh = pd.to_numeric(folds["oos_buy_hold_pct"], errors="coerce")
        n_bad = int(bh.isna().sum())
        if not n_bad:
            return float(((1 + bh / 100).prod() - 1) * 100)
        condition = f"{n_bad} of {len(bh)} folds have missing/NaN/non-numeric oos_buy_hold_pct"
    logger.warning("evaluate: OOS buy-and-hold benchmark unavailable for dataset=%r strategy=%r: %s; "
                   "oos_buy_hold_compounded_pct set to NaN", ds, st, condition)
    return float("nan")


def evaluate(frames: Dict[str, pd.DataFrame], base: Optional[BacktestConfig] = None,
             strategies: Iterable[str] = ("auto", "trend_following", "mean_reversion", "stacked"),
             walk_forward_folds: int = 4, grid: Optional[Dict] = None) -> Dict[str, pd.DataFrame]:
    base = base or BacktestConfig()
    grid = grid or EVAL_GRID
    fixed_rows: List[Dict] = []
    wf_rows: List[Dict] = []
    for name, df in frames.items():
        for strat in strategies:
            cfg = copy.deepcopy(base)
            cfg.strategy = strat
            m = run_backtest(df, cfg, name).metrics
            fixed_rows.append({"dataset": name, "strategy": strat, **{k: m[k] for k in COLUMNS[2:]}})
            if walk_forward_folds:
                wf = walk_forward(df, cfg, grid=grid, n_folds=walk_forward_folds, pair=name)
                f = wf["folds"]
                wf_rows.append({
                    "dataset": name, "strategy": strat,
                    "oos_compounded_return_pct": wf["oos_compounded_return_pct"],
                    "oos_buy_hold_compounded_pct": _oos_buy_hold_compounded(f, name, strat),
                    "profitable_folds": wf["profitable_folds"], "folds": wf["n_folds"],
                    "oos_trades": int(f["oos_trades"].sum()),
                })
    fixed = pd.DataFrame(fixed_rows, columns=COLUMNS)
    wf_df = pd.DataFrame(wf_rows)
    return {"fixed": fixed, "walk_forward": wf_df, "verdict": verdict(fixed, wf_df)}


def verdict(fixed: pd.DataFrame, wf: pd.DataFrame, min_trades: int = 30) -> pd.DataFrame:
    rows = []
    for (ds, st), g in fixed.groupby(["dataset", "strategy"]):
        r = g.iloc[0]
        w = wf[(wf["dataset"] == ds) & (wf["strategy"] == st)] if len(wf) else pd.DataFrame()
        reasons = []
        bad = _missing_metrics(r, VERDICT_FIXED_METRICS, ds, st, "fixed")
        reasons.extend(f"missing or NaN {m}" for m in VERDICT_FIXED_METRICS if m in bad)
        if "trades" not in bad and r["trades"] < min_trades:
            reasons.append(f"only {int(r['trades'])} trades")
        if "profit_factor" not in bad and r["profit_factor"] <= 1.1:
            reasons.append(f"profit factor {r['profit_factor']:.2f}")
        if not bad & {"total_return_pct", "buy_and_hold_return_pct"} \
                and r["total_return_pct"] <= r["buy_and_hold_return_pct"]:
            reasons.append("does not beat buy-and-hold")
        if len(w):
            w0 = w.iloc[0]
            wbad = _missing_metrics(w0, VERDICT_WF_METRICS, ds, st, "walk-forward")
            reasons.extend(f"missing or NaN walk-forward {m}" for m in VERDICT_WF_METRICS if m in wbad)
            if "oos_compounded_return_pct" not in wbad and w0["oos_compounded_return_pct"] <= 0:
                reasons.append("walk-forward OOS not profitable")
            if "folds" not in wbad and w0["folds"] <= 0:
                logger.warning("verdict: walk-forward folds=%s for dataset=%r strategy=%r; row cannot be credible",
                               w0["folds"], ds, st)
                reasons.append("walk-forward has no folds")
            elif not wbad & {"profitable_folds", "folds"} and w0["profitable_folds"] <= w0["folds"] / 2:
                reasons.append(f"{int(w0['profitable_folds'])}/{int(w0['folds'])} profitable folds")
            if not wbad & {"oos_compounded_return_pct", "oos_buy_hold_compounded_pct"} \
                    and w0["oos_compounded_return_pct"] <= w0["oos_buy_hold_compounded_pct"]:
                reasons.append("walk-forward OOS does not beat buy-and-hold")
        else:
            logger.warning("verdict: no walk-forward OOS results for dataset=%r strategy=%r "
                           "(walk-forward rows supplied: %d); row cannot be credible", ds, st, len(wf))
            reasons.append("no walk-forward OOS results")
        rows.append({"dataset": ds, "strategy": st, "credible_edge": not reasons,
                     "reasons": "; ".join(reasons) or "passes all checks"})
    return pd.DataFrame(rows)
