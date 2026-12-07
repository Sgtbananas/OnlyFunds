"""Automated exploration research on the real pre-2025 daily data already on disk (X1; research-only, offline).

One command runs a whole cycle without supervision:

    python research/auto_explore.py [--state-dir DIR] run-cycle [--cycle-key KEY] [--random-trials N] [--device auto|cpu|cuda]
    python research/auto_explore.py --state-dir DIR run-cycle --practitioner-trend
    python research/auto_explore.py [--state-dir DIR] status | verify
    python research/auto_explore.py --state-dir DIR --universe-file UNIVERSE.json run-cycle     (a wider universe)
    python research/auto_explore.py [--state-dir DIR] amend-gates --dsr-min 0.80 --val-alpha 0.20 --reason TEXT

``amend-gates`` records an owner decision to change the DEV deflated-Sharpe bar and the VAL alpha. It is an
append-only register entry (the pinned protocol keeps the original values); the next report applies it and lists it.

``--universe-file`` (written by ``research/build_universe.py``) replaces the default 25 coins with a point-in-time
universe: its coins, their split into a selection half and a check half, and the dates on which each coin was a
member. A coin can only be ENTERED on a day it was a member; exits and stops always apply. The file's hash is part
of the pinned protocol, so each universe needs its own state folder.

**What a cycle does**
1. **Data.** Reads ``data/historical/binance/<SYMBOL>_1d.csv`` and keeps bars up to 2024-12-31 only (the EXPLORATION
   window of RL1). Reading stops at the first later line, so nothing from the consumed 2025-26 window is parsed.
   The kept bars are hashed per coin; the panel fingerprint is pinned on first use and a changed panel is refused.
   No network code: the files are whatever is already on disk.
2. **Candidates.** A generator enumerates strategy specs from fixed families (a base grid, plus ``--random-trials``
   seeded draws per cycle from wider ranges). Every spec is written to a hash-chained register
   (``register.jsonl``, ids ``EXP-000001``...) BEFORE it is run. A spec is never registered twice, and every
   registered trial counts for ever in the multiple-testing correction.
3. **Evaluation.** Each trial's daily entry and exit signals are run through the frozen portfolio book, unchanged
   (``research/portfolio.py::simulate`` with the Conservative limits and costs of ``research/shadow/FROZEN.json``:
   one 10,000 USDT account, 0.5% risk, 10% position cap, 30% gross cap, 3 slots, 3 x ATR stop, 0.2% fee per side,
   slippage). Only the signal differs between trials. Three runs per trial: the main coins without the drawdown
   halt (the score), the 16 holdout coins without the halt, and the main coins exactly as configured (reported).
   By default the book runs through ``simulate_fast``: the same decisions and arithmetic in the same order, read
   from lists prepared once per set of coins instead of a pandas lookup per coin per day (about 70 times faster on
   25 coins, over 200 times on the top 50, with bit-identical results). ``--engine reference`` runs the frozen
   function itself, and ``verify`` recomputes every 10th trial with it as a standing cross-check.
4. **Statistics.** Selection uses DEV (2019-2022): the deflated Sharpe ratio over ALL registered trials
   (``core.stats.dsr``). A trial that passes is then checked on VAL (2023-2024) with a block bootstrap of its daily
   returns, Holm-adjusted across the passers (``core.stats.bootstrap`` / ``multiple``), and on the holdout coins.
5. **Report.** ``reports/cycle_<key>.json`` and ``.md``, written once, plus ``reports/LATEST.json``.

**What the output is, and is not.** Everything is labelled research-only. This data has been examined before
(the 66 entries of ``research/registry/hypotheses.jsonl`` came from it), so a survivor is a *candidate for frozen
forward shadow tracking*, never evidence of profitability and never an instruction to trade. This module cannot
place orders, holds no credentials and does not touch the frozen strategies, the hypothesis register, the RL1
datasets, the paper-test intake or any live or paper-trading state.

**Machine learning (``gbm`` family).** Gradient-boosted trees (XGBoost; on the GPU with ``--device cuda``) predict
whether a coin is up more than 1% after ``horizon`` days from causal features. Training is walk-forward by calendar
year on the main coins only, using rows whose label was fully known before the test year. GPU and CPU fits differ
numerically, so the device is recorded with the result and ``verify`` refits on the same device.

**4-hour families (``FAMILY_INTERVAL``).** A family listed there is decided on 4-hour bars: its signals come from
``data/historical/binance/<SYMBOL>_4h.csv`` (same boundary: nothing after 2024-12-31 is parsed; the panel is pinned
in ``panel_4h.json`` on first use) and the book steps through 4-hour bars with the same limits, costs and order of
events: decision at a bar's close, fill at the next bar's open, stops checked inside each bar. The one rule that
needs a day stays a day: the daily-loss limit compares each bar's close with the equity at the end of the previous
UTC day and, once hit, blocks new entries until that day is over. The frozen daily book cannot run these trials,
so they always use the fast engine; the tests tie it to the frozen book on 4-hour bars with the daily-loss limit
out of reach, and test the day rule separately. A 4-hour trial is scored like any other, on its daily returns
(equity at the last bar of each UTC day), and counts in the same register and the same correction.

**Registration permits (I1).** ``Evaluator.run`` and ``Evaluator.stress`` refuse to evaluate anything without a
permit for a registered trial: a ``LegacyPermit`` that the explorer issues only for a trial already in its own
hash-chained register (checked against the register on disk at every call), or a permit of the unified registry
(``research/experiment_registry.py``). The nightly cycle is unchanged: it registers every spec before running it, so
it permits its own trials. The unified registry imports these registers read-only with its ``sync-legacy`` command.

**Exit-rule families (``EXIT_FAMILIES``).** ``rs_exits`` and ``regime_exits`` are ``relstrength`` and
``regime_switch`` with one more way out of a trade. ``trail10``: a trailing stop ``trail10 / 10`` ATRs under the
highest close since entry; it is raised at a close, in force from the next bar, never lowered and never below the
opening stop. ``target10``: a resting sell at the entry price plus ``target10 / 10`` times the opening stop
distance. In a bar that reaches both, the stop is taken. Sizing and the cost filter still use the opening stop.
The frozen daily book has neither exit, so these trials always use the fast engine; with both switched off the
code path is the one the tests hold bit-identical to the frozen book.

``verify`` re-reads the data, checks the pins and the register chain, recomputes every trial and the latest
report from scratch and compares. It is the same code run again (a reproducibility check), not an independent
second implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import portfolio as PF  # noqa: E402  (the frozen portfolio book, imported unchanged)
from core.indicators import ema  # noqa: E402
from core.research_engine.jobs import (GENESIS, OutputExists, atomic_write_json, canonical, digest_line,  # noqa: E402
                                       held_lock, iso, sha256_bytes, utcnow, write_once_bytes)
from core.risk_manager import RiskLimits, RiskManager  # noqa: E402
from core.stats import DegenerateInput, StatsInputError  # noqa: E402
from core.stats import bootstrap as BS  # noqa: E402
from core.stats import dsr as DSR  # noqa: E402
from core.stats import multiple as MT  # noqa: E402
import experiment_registry as XR  # noqa: E402  (the unified registry: its permits are accepted, nothing else)

SCHEMA = "of2.auto_explore.v1"
PRACTITIONER_STATE = os.path.join(ROOT, "state", "research_practitioner_trend")
EXPLORATION_END = "2024-12-31"          # = core.research_engine.datasets.EXPLORATION_END (a test checks it)
CSV_HEADER = "timestamp,created_at,Open,High,Low,Close,Volume,QuoteVolume,Trades"
DEV, VAL = ("2019-01-01", "2023-01-01"), ("2023-01-01", "2025-01-01")
STOP_ATR = 3.0
DSR_BAR, ALPHA = 0.95, 0.05
MIN_DEV_TRADES, MIN_VAL_TRADES, MIN_HOLDOUT_TRADES = 30, 20, 20
BOOT = {"n_boot": 2000, "block_len": 20, "seed": 2611}
GBM_TEST_YEARS = (2021, 2022, 2023, 2024)
GBM_SEED, GBM_LABEL_MIN_RETURN = 7, 0.01
PRIOR_REGISTER_TRIALS = 66              # entries of research/registry/hypotheses.jsonl, reported as a sensitivity
STRESS_COSTS = {"fee_per_side": 0.004, "slippage": 0.002, "stop_slippage": 0.005}   # as in the T50 scrutiny
STRESS_TOP_N = 10                       # the leading trials by DEV Sharpe get a stress run in each report
MAX_TRIALS_PER_CYCLE = 400
REFERENCE_CHECK_EVERY = 10              # verify recomputes every 10th trial with the frozen book as well
LABEL = ("RESEARCH ONLY. Exploration data (up to 2024-12-31, examined before). Not confirmatory evidence, not a "
         "profitability claim, not an instruction to trade.")
EXIT_OK, EXIT_REFUSED, EXIT_MISMATCH = 0, 15, 2

# ---------------------------------------------------------------------------------------------- strategy families
# name -> (parameter names, base grid, ranges for seeded random draws)
EXIT_GRID = ((30, 0), (50, 0), (0, 20), (0, 40))    # (trail10, target10): trail 3 or 5 ATRs; target 2 or 4 x risk
FAMILIES = {
    "breakout": (("entry_n", "exit_n", "btc"),
                 [(n, max(5, int(n * f)), b) for n in (20, 50, 100, 150, 200) for f in (0.25, 0.5, 1.0) for b in (0, 1)],
                 {"entry_n": (10, 250), "exit_n": (5, 250), "btc": (0, 1)}),
    "ma_cross": (("fast", "slow", "btc"),
                 [(f, s, b) for f in (10, 20, 50) for s in (50, 100, 200) if f < s for b in (0, 1)],
                 {"fast": (5, 60), "slow": (40, 250), "btc": (0, 1)}),
    "ewmac": (("fast", "slow"), [(16, 64), (32, 128)], {}),  # opt-in long-only adaptation of Carver's rule
    "momentum": (("lookback", "thr_pct", "btc"),
                 [(lb, t, b) for lb in (20, 60, 120) for t in (10, 30) for b in (0, 1)],
                 {"lookback": (10, 180), "thr_pct": (5, 60), "btc": (0, 1)}),
    "rsi_dip": (("n", "lo", "hi", "trend"),
                [(n, lo, 60, t) for n in (2, 5, 14) for lo in (10, 30) for t in (0, 1)],
                {"n": (2, 21), "lo": (5, 40), "hi": (50, 80), "trend": (0, 1)}),
    "relstrength": (("lookback", "top_k", "btc"),            # coins on the up: the strongest of the universe
                    [(lb, k, b) for lb in (14, 28, 56, 90) for k in (3, 5) for b in (0, 1)],
                    {"lookback": (7, 120), "top_k": (1, 8), "btc": (0, 1)}),
    "rs_breadth": (("lookback", "top_k", "ma_n", "min_pct"),  # the same, only while most of the universe is rising
                   [(lb, k, 50, m) for lb in (14, 28) for k in (3, 5) for m in (50, 65)],
                   {"lookback": (7, 120), "top_k": (1, 8), "ma_n": (20, 120), "min_pct": (35, 80)}),
    "regime_switch": (("lookback", "top_k", "dip_n", "dip_lo", "band_pct"),   # the rule in force follows the market
                      [(14, 3, n, lo, b) for n in (2, 5) for lo in (10, 25) for b in (10, 20)],
                      {"lookback": (7, 120), "top_k": (1, 8), "dip_n": (2, 14), "dip_lo": (5, 35),
                       "band_pct": (5, 30)}),
    "trend_combo": (("horizon", "top_k", "window", "btc"),    # many trend readings of price and volume, combined
                    [(h, k, 730, b) for h in (7, 14) for k in (3, 5) for b in (0, 1)],
                    {"horizon": (3, 30), "top_k": (1, 8), "window": (365, 1460), "btc": (0, 1)}),
    "gbm": (("horizon", "thr_pct"),
            [(h, t) for h in (5, 10, 20) for t in (55, 60, 65)],
            {"horizon": (3, 30), "thr_pct": (52, 75)}),
    "range_4h": (("n", "k10", "target", "band_pct", "stop_mult"),   # 4-hour bars: buy low in a sideways market
                 [(n, 20, 0, b, m) for n in (30, 60) for b in (10, 20) for m in (4, 8)],
                 {"n": (12, 120), "k10": (10, 30), "target": (0, 1), "band_pct": (5, 30), "stop_mult": (2, 12)}),
    "rs_exits": (("lookback", "top_k", "btc", "trail10", "target10"),     # relstrength + a trailing stop or a target
                 [(lb, k, 1, t, g) for lb, k in ((14, 3), (56, 5)) for t, g in EXIT_GRID],
                 {"lookback": (7, 120), "top_k": (1, 8), "btc": (0, 1), "trail10": (0, 80), "target10": (0, 80)}),
    "regime_exits": (("lookback", "top_k", "dip_n", "dip_lo", "band_pct", "trail10", "target10"),   # regime_switch +
                     [(14, 3, 5, 10, 10, t, g) for t, g in EXIT_GRID],
                     {"lookback": (7, 120), "top_k": (1, 8), "dip_n": (2, 14), "dip_lo": (5, 35),
                      "band_pct": (5, 30), "trail10": (0, 80), "target10": (0, 80)}),
}
EXIT_FAMILIES = {"rs_exits": "relstrength", "regime_exits": "regime_switch"}    # family -> the rule it adds an exit to
FAMILY_INTERVAL = {"range_4h": "4h"}     # families decided on 4-hour bars; every other family is daily
# Families whose base grid is run but which the seeded random draws leave out. range_4h: all 8 base trials lost
# money on both universes (cycle 2026-11-12-range4h, before costs as well), and every further trial would still
# count in the correction for ever. Leaving it out also keeps the random draws exactly as they were without it.
# The exit-rule families (owner, chat 2026-11-12: "Yes, test them") answer one question with a fixed grid on the
# leading settings of their parent rules; whether to search them further is the owner's decision.
GRID_ONLY = ("range_4h", "rs_exits", "regime_exits")
INTERVAL_TIMES = {"1d": ("T00:00:00Z",), "4h": tuple(f"T{h:02d}:00:00Z" for h in range(0, 24, 4))}


class ExploreError(RuntimeError):
    """A refusal: the reason is in the message and nothing was substituted."""


# ---------------------------------------------------------------------------------------------- data
def read_exploration_csv(path, interval="1d"):
    """(frame indexed by UTC bar time, sha256 of the kept lines). Stops at the first bar after EXPLORATION_END."""
    h, rows = hashlib.sha256(), []
    daily, times = interval == "1d", INTERVAL_TIMES[interval]
    with open(path, encoding="utf-8", newline="") as f:
        if f.readline().rstrip("\r\n") != CSV_HEADER:
            raise ExploreError(f"{os.path.basename(path)}: unexpected header")
        prev = ""
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            day = line[:10]
            if day > EXPLORATION_END:
                break                                       # nothing from 2025-01-01 on is parsed or kept
            stamp = day if daily else line[:20]
            if stamp <= prev:
                raise ExploreError(f"{os.path.basename(path)}: bars are not in strictly increasing "
                                   f"{'day' if daily else 'time'} order")
            prev = stamp
            p = line.split(",")
            if len(p) != 9 or len(p[0]) != 20 or p[0][10:] not in times:
                raise ExploreError(f"{os.path.basename(path)}: malformed {'daily' if daily else interval} bar "
                                   f"at {stamp}")
            o, hi, lo, c, v = (float(x) for x in p[2:7])
            if not all(map(math.isfinite, (o, hi, lo, c, v))) or min(o, hi, lo, c) <= 0 or v < 0 \
                    or hi < max(o, c) or lo > min(o, c):
                raise ExploreError(f"{os.path.basename(path)}: inconsistent bar at {stamp}")
            h.update((line + "\n").encode("utf-8"))
            rows.append((stamp, o, hi, lo, c, v))
    if len(rows) < 250:
        raise ExploreError(f"{os.path.basename(path)}: fewer than 250 exploration bars")
    idx = pd.to_datetime([r[0] for r in rows], utc=True)
    df = pd.DataFrame([r[1:] for r in rows], index=idx, columns=["Open", "High", "Low", "Close", "Volume"])
    return df, h.hexdigest()


def load_panel(data_dir, symbols, interval="1d"):
    if interval != "1d":
        return _load_intraday_panel(data_dir, symbols, interval)
    panel, hashes, missing = {}, {}, {}
    for s in symbols:
        df, sha = read_exploration_csv(os.path.join(data_dir, f"{s}_1d.csv"))
        panel[s], hashes[s] = df, sha
        missing[s] = int((df.index[-1] - df.index[0]).days + 1 - len(df))
    info = {"symbols": hashes, "bars": {s: len(panel[s]) for s in symbols},
            "first": {s: str(panel[s].index[0].date()) for s in symbols},
            "last": {s: str(panel[s].index[-1].date()) for s in symbols}, "missing_days": missing,
            "last_bar_allowed": EXPLORATION_END}
    info["fingerprint"] = sha256_bytes(canonical(hashes).encode())
    return panel, info


def _load_intraday_panel(data_dir, symbols, interval):
    """The same coins on intraday bars, with a pin of its own (the daily panel's pin is unchanged)."""
    panel, hashes, missing, step = {}, {}, {}, pd.Timedelta(interval)
    for s in symbols:
        try:
            df, sha = read_exploration_csv(os.path.join(data_dir, f"{s}_{interval}.csv"), interval)
        except OSError as e:
            raise ExploreError(f"{s}: no {interval} history on disk ({e.__class__.__name__})") from None
        panel[s], hashes[s] = df, sha
        missing[s] = int(round((df.index[-1] - df.index[0]) / step)) + 1 - len(df)
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    info = {"interval": interval, "symbols": hashes, "bars": {s: len(panel[s]) for s in symbols},
            "first": {s: panel[s].index[0].strftime(stamp) for s in symbols},
            "last": {s: panel[s].index[-1].strftime(stamp) for s in symbols}, "missing_bars": missing,
            "last_bar_allowed": EXPLORATION_END}
    info["fingerprint"] = sha256_bytes(canonical(hashes).encode())
    return panel, info


# ---------------------------------------------------------------------------------------------- indicators (causal)
def atr14(df):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = df["High"].iloc[0] - df["Low"].iloc[0]
    return tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def btc_regime(btc_close):
    """True on days whose close is above BTC's 100-day average (known at that close)."""
    return (btc_close > btc_close.rolling(100).mean()).fillna(False)


def features(df, btc_close):
    c, lc = df["Close"], np.log(df["Close"])
    f = pd.DataFrame(index=df.index)
    for k in (1, 5, 10, 20, 60):
        f[f"r{k}"] = lc.diff(k)
    f["vol20"] = lc.diff().rolling(20).std()
    f["atr_pct"] = atr14(df) / c
    f["hi50"] = c / c.rolling(50).max() - 1
    f["lo50"] = c / c.rolling(50).min() - 1
    f["sma50"] = c / c.rolling(50).mean() - 1
    f["sma200"] = c / c.rolling(200).mean() - 1
    f["volr"] = df["Volume"] / df["Volume"].rolling(20).mean()
    f["btc_r20"] = np.log(btc_close).diff(20).reindex(df.index)
    f["btc_sma100"] = (btc_close / btc_close.rolling(100).mean() - 1).reindex(df.index)
    return f.replace([np.inf, -np.inf], np.nan)


def rule_signals(family, p, df, btc_ok):
    """(entry, exit) boolean Series, each known at that day's close."""
    c = df["Close"]
    ok = btc_ok.reindex(df.index).fillna(False).astype(bool)
    if family == "breakout":
        entry = c > c.rolling(p["entry_n"]).max().shift(1)
        exit_ = c < c.rolling(p["exit_n"]).min().shift(1)
        filt = p["btc"]
    elif family == "ma_cross":
        f, s = c.rolling(p["fast"]).mean(), c.rolling(p["slow"]).mean()
        up = (f > s) & s.notna()
        entry, exit_, filt = up & ~up.shift(1, fill_value=False), (f < s) & s.notna(), p["btc"]
    elif family == "ewmac":
        fast, slow = ema(c, p["fast"]), ema(c, p["slow"])
        up = fast > slow
        entry, exit_, filt = up & ~up.shift(1, fill_value=False), fast < slow, 0
    elif family == "momentum":
        r = c / c.shift(p["lookback"]) - 1
        above = r > p["thr_pct"] / 100.0
        entry, exit_, filt = above & ~above.shift(1, fill_value=False), r < 0, p["btc"]
    elif family == "rsi_dip":
        x = rsi(c, p["n"])
        entry, exit_, filt = x < p["lo"], x > p["hi"], 0
        if p["trend"]:
            entry &= c > c.rolling(200).mean()
    else:
        raise ExploreError(f"unknown rule family {family}")
    entry = entry.fillna(False).astype(bool)
    if filt:
        entry &= ok
    return entry, exit_.fillna(False).astype(bool)


def rs_signals(p, panel, btc_ok, member=None):
    """Relative strength across the universe ("coins on the up"). At each close, the coins eligible that day
    (members, if a point-in-time universe is given, with a full lookback) are ranked by their ``lookback``-day
    return; ties go to the alphabetically first coin. Entry: in the top ``top_k`` with a positive return (and BTC
    above its 100-day average when ``btc``). Exit: out of the top ``2 * top_k``, a return of zero or less, or no
    longer eligible. Everything is known at that close."""
    lb, k = p["lookback"], p["top_k"]
    coins = sorted(panel)
    ret = {}
    for s in coins:
        c = panel[s]["Close"]
        r = c / c.shift(lb) - 1
        if member is not None:
            r = r.where(member[s])
        ret[s] = r
    table = pd.DataFrame(ret)[coins]
    rank = table.rank(axis=1, ascending=False, method="first")
    up = table > 0
    top = (rank <= k) & up
    if p["btc"]:
        top = top.mul(btc_ok.reindex(table.index).fillna(False).astype(bool), axis=0)
    keep = (rank <= 2 * k) & up
    ent = {s: top[s].reindex(panel[s].index).fillna(False).astype(bool) for s in coins}
    ex = {s: (~keep[s]).reindex(panel[s].index).fillna(True).astype(bool) for s in coins}
    return ent, ex


def breadth(panel, ma_n, member=None):
    """Share (0..1) of the coins eligible at each close (members, if a point-in-time universe is given, with
    ``ma_n`` bars of history) whose close is above their own ``ma_n``-day average. NaN on a day with fewer than
    five eligible coins. Known at that close."""
    above, valid = {}, {}
    for s in sorted(panel):
        c = panel[s]["Close"]
        ma = c.rolling(ma_n).mean()
        ok = ma.notna()
        if member is not None:
            ok &= member[s]
        above[s], valid[s] = (c > ma) & ok, ok
    a = pd.DataFrame(above).eq(True).sum(axis=1)            # a day without a bar for a coin counts as not eligible
    n = pd.DataFrame(valid).eq(True).sum(axis=1)
    return (a / n).where(n >= 5)


def rs_breadth_signals(p, panel, member=None):
    """Relative strength (as rs_signals, without the BTC filter) with entries only on closes where at least
    ``min_pct`` percent of the eligible universe is above its ``ma_n``-day average. Exits are unchanged."""
    ent, ex = rs_signals({"lookback": p["lookback"], "top_k": p["top_k"], "btc": 0}, panel, None, member)
    wide = (breadth(panel, p["ma_n"], member) >= p["min_pct"] / 100.0)
    ent = {s: e & wide.reindex(e.index).fillna(False).astype(bool) for s, e in ent.items()}
    return ent, ex


REGIME_DIP_EXIT_RSI = 60                 # sideways mode: a dip position is closed once its RSI is back above this


def market_regime(btc_close, band_pct):
    """'up' (BTC's close above its 100-day average), 'flat' (below it by no more than ``band_pct`` percent) or
    'down' (further below, or no average yet) for each close. Known at that close."""
    ma = btc_close.rolling(100).mean()
    out = pd.Series("down", index=btc_close.index, dtype=object)
    out[(btc_close >= ma * (1 - band_pct / 100.0)) & ma.notna()] = "flat"
    out[(btc_close > ma) & ma.notna()] = "up"
    return out


def regime_switch_signals(p, panel, btc_close, member=None):
    """One book whose rule changes with the market. Up: relative strength (as rs_signals without its own filter).
    Flat: buy a coin whose ``dip_n``-day RSI is under ``dip_lo`` and close it once the RSI is back above
    REGIME_DIP_EXIT_RSI. Down: no entries and every position is closed. A position follows the rule of the day,
    whichever rule opened it."""
    regime = market_regime(btc_close, p["band_pct"])
    rs_ent, rs_ex = rs_signals({"lookback": p["lookback"], "top_k": p["top_k"], "btc": 0}, panel, None, member)
    ent, ex = {}, {}
    for s in sorted(panel):
        idx = panel[s].index
        r = regime.reindex(idx).fillna("down")
        up, flat = (r == "up").to_numpy(), (r == "flat").to_numpy()
        x = rsi(panel[s]["Close"], p["dip_n"])
        dip = (x < p["dip_lo"]).fillna(False).to_numpy(bool)
        done = (x > REGIME_DIP_EXIT_RSI).fillna(False).to_numpy(bool)
        ent[s] = pd.Series((up & rs_ent[s].to_numpy(bool)) | (flat & dip), index=idx)
        ex[s] = pd.Series(np.where(up, rs_ex[s].to_numpy(bool), np.where(flat, done, True)), index=idx).astype(bool)
    return ent, ex


def daily_on_bars(index, daily):
    """A daily series laid onto 4-hour bars, as a float array. A bar gets the value of the latest day that was
    complete when the bar closed: a bar stamped 20:00 closes together with its own day and may use it; every
    earlier bar of that day only knows the day before. NaN where no such day exists."""
    key = (index + pd.Timedelta(hours=4)).normalize() - pd.Timedelta(days=1)
    return daily.astype(float).reindex(key).to_numpy()


def range_market(btc_close, band_pct):
    """(flat, down) for each daily close. Flat: BTC's close is within ``band_pct`` percent of its 100-day average,
    on either side. Down: more than ``band_pct`` percent below it. Neither while there is no average yet."""
    dev = btc_close / btc_close.rolling(100).mean() - 1
    return dev.abs() <= band_pct / 100.0, dev < -band_pct / 100.0


def range_4h_signals(p, panel4, btc_close):
    """The sideways rule on 4-hour bars (one level of what a grid bot does). While the market is flat, buy a coin
    whose close is more than ``k10``/10 standard deviations below its ``n``-bar average; close it once the close
    is back at that average (``target`` 0) or at the same distance above it (``target`` 1). Every position is
    closed when the market turns down. The market state comes from daily BTC closes already complete at the bar's
    close (``daily_on_bars``)."""
    flat, down = range_market(btc_close, p["band_pct"])
    k, ent, ex = p["k10"] / 10.0, {}, {}
    for s in sorted(panel4):
        c, idx = panel4[s]["Close"], panel4[s].index
        mid, sd = c.rolling(p["n"]).mean(), c.rolling(p["n"]).std()
        low = (c < mid - k * sd).to_numpy(bool)
        done = (c >= (mid + k * sd if p["target"] else mid)).to_numpy(bool)
        ent[s] = pd.Series(low & (daily_on_bars(idx, flat) == 1.0), index=idx)
        ex[s] = pd.Series(done | (daily_on_bars(idx, down) == 1.0), index=idx)
    return ent, ex


TREND_MA = (5, 10, 20, 50, 100, 200)     # price: the close against its own n-day average
TREND_VOLUME = ((5, 20), (20, 100))      # volume: a short average against a long one
TREND_SHRINK = 0.10                      # ridge penalty, as a share of the mean feature sum of squares
TREND_MIN_ROWS, TREND_MIN_COINS = 1000, 5


def trend_features(df):
    """Trend readings of one coin, each known at that day's close: price against its averages over several spans,
    volume short against long, RSI, the place in the 50-day range and 20-day volatility."""
    c, v = df["Close"], df["Volume"]
    f = pd.DataFrame(index=df.index)
    for n in TREND_MA:
        f[f"ma{n}"] = c / c.rolling(n).mean() - 1
    for a, b in TREND_VOLUME:
        f[f"vol{a}_{b}"] = v.rolling(a).mean() / v.rolling(b).mean() - 1
    f["rsi14"] = rsi(c, 14)
    hi, lo = df["High"].rolling(50).max(), df["Low"].rolling(50).min()
    f["range50"] = (c - lo) / (hi - lo)
    f["sd20"] = np.log(c).diff().rolling(20).std()
    return f.replace([np.inf, -np.inf], np.nan)


def _cross_rank(table):
    """Every row ranked across its columns onto -0.5..0.5. NaN stays NaN; a row with a single value is NaN."""
    n = table.notna().sum(axis=1)
    return table.rank(axis=1, method="average").sub(1).div((n - 1).where(n > 1), axis=0) - 0.5


def trend_panel(panel, member=None):
    """(calendar days, coins, X). X[d, c, k] is reading k of coin c on day d, ranked across the coins eligible
    that day (a bar that day, 50 bars of history and, with a point-in-time universe, a member). A reading without
    enough history is 0 (neutral); a coin that is not eligible, or a day with fewer than TREND_MIN_COINS eligible
    coins, is NaN throughout. Depends on nothing after day d."""
    coins = sorted(panel)
    days = pd.date_range(min(df.index[0] for df in panel.values()), max(df.index[-1] for df in panel.values()),
                         freq="D")
    feats = {s: trend_features(panel[s]) for s in coins}
    names = list(feats[coins[0]].columns)
    ok = {s: feats[s]["ma50"].notna() & (member[s] if member is not None else True) for s in coins}
    elig = pd.DataFrame(ok).reindex(days).eq(True)[coins]
    elig = elig.mul(elig.sum(axis=1) >= TREND_MIN_COINS, axis=0)
    x = np.full((len(days), len(coins), len(names)), np.nan)
    for k, name in enumerate(names):
        t = pd.DataFrame({s: feats[s][name] for s in coins}).reindex(days)[coins].where(elig)
        x[:, :, k] = _cross_rank(t).fillna(0.0).where(elig).to_numpy(float)
    return days, coins, x


def trend_combo_signals(p, panel, main, btc_ok, member=None, cache=None):
    """A combined trend signal, in the spirit of the published trend factor for coins (not a replication of it).
    At the start of each month a ridge regression is fitted on the main coins only: the ranked trend readings of a
    day against the rank of the return over the next ``horizon`` days, using only days whose return was already
    known, over the last ``window`` days. Its score ranks every eligible coin each day. Entry: in the top
    ``top_k`` with a score above zero (and BTC above its 100-day average when ``btc``). Exit: out of the top
    ``2 * top_k``, a score of zero or less, or no longer eligible. Ties go to the alphabetically first coin."""
    h, k = p["horizon"], p["top_k"]
    cache = {} if cache is None else cache
    if "x" not in cache:
        cache["x"] = trend_panel(panel, member)
        cache["close"] = pd.DataFrame({s: panel[s]["Close"] for s in cache["x"][1]}).reindex(cache["x"][0])
    days, coins, x = cache["x"]
    close = cache["close"][coins]
    elig = ~np.isnan(x[:, :, 0])
    mcols = [i for i, s in enumerate(coins) if s in set(main)]
    fwd = (close.shift(-h) / close - 1).iloc[:, mcols]      # calendar shift: day d's label is the close of d + h
    y = _cross_rank(fwd.where(elig[:, mcols])).to_numpy(float)
    known, xm = ~np.isnan(y), x[:, mcols, :]
    month = np.asarray(days.year * 12 + days.month)
    score = np.full(x.shape[:2], np.nan)
    for m in np.unique(month):
        rows = np.where(month == m)[0]
        hi = int(rows[0]) - h                               # the last training day's label ends before this month
        lo = max(0, hi - p["window"])
        if hi <= lo:
            continue
        sel = known[lo:hi]
        a, b = xm[lo:hi][sel], y[lo:hi][sel]
        if len(b) < TREND_MIN_ROWS:
            continue
        g = a.T @ a
        beta = np.linalg.solve(g + TREND_SHRINK * np.trace(g) / len(g) * np.eye(len(g)), a.T @ b)
        score[rows] = x[rows] @ beta
    table = pd.DataFrame(score, index=days, columns=coins)
    rank = table.rank(axis=1, ascending=False, method="first")
    up = table > 0
    top = (rank <= k) & up
    if p["btc"]:
        top = top.mul(btc_ok.reindex(table.index).fillna(False).astype(bool), axis=0)
    keep = (rank <= 2 * k) & up
    ent = {s: top[s].reindex(panel[s].index).fillna(False).astype(bool) for s in coins}
    ex = {s: (~keep[s]).reindex(panel[s].index).fillna(True).astype(bool) for s in coins}
    return ent, ex


def resolve_device(device):
    if device in ("cpu", "cuda"):
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def gbm_signals(p, panel, main, btc_close, device):
    """Walk-forward probabilities -> (entries, exits) per coin. Trains on the main coins only."""
    try:
        import xgboost as xgb
    except ImportError:
        raise ExploreError("the gbm family needs xgboost (pip install xgboost)")
    h = p["horizon"]
    feats = {s: features(df, btc_close) for s, df in panel.items()}
    label = {s: (panel[s]["Close"].shift(-h) / panel[s]["Close"] - 1) for s in main}
    prob = {s: pd.Series(np.nan, index=panel[s].index) for s in panel}
    for year in GBM_TEST_YEARS:
        cut = pd.Timestamp(f"{year}-01-01", tz="UTC")
        train_end = cut - pd.Timedelta(days=h + 1)          # the label of every training row was known before `cut`
        xs, ys = [], []
        for s in main:
            f, y = feats[s].loc[:train_end], label[s].loc[:train_end]
            keep = f.notna().all(axis=1) & y.notna()
            xs.append(f[keep].to_numpy(np.float32))
            ys.append((y[keep] > GBM_LABEL_MIN_RETURN).to_numpy(int))
        x, y = np.concatenate(xs), np.concatenate(ys)
        if len(y) < 500 or y.min() == y.max():
            continue
        model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, min_child_weight=20, tree_method="hist", device=device,
                                  random_state=GBM_SEED, n_jobs=4, verbosity=0)
        model.fit(x, y)
        for s in panel:
            f = feats[s].loc[cut:pd.Timestamp(f"{year + 1}-01-01", tz="UTC") - pd.Timedelta(days=1)]
            f = f[f.notna().all(axis=1)]
            if len(f):
                prob[s].loc[f.index] = model.predict_proba(f.to_numpy(np.float32))[:, 1]
    ent = {s: (prob[s] > p["thr_pct"] / 100.0).fillna(False) for s in panel}
    ex = {s: (prob[s] < 0.5).fillna(False) for s in panel}
    return ent, ex


# ---------------------------------------------------------------------------------------------- specs and register
def make_spec(family, values):
    names = FAMILIES[family][0]
    params = {k: int(v) for k, v in zip(names, values)}
    if family == "breakout":
        params["exit_n"] = min(params["exit_n"], params["entry_n"])
    if family == "ma_cross" and params["fast"] >= params["slow"]:
        return None
    if family == "rsi_dip" and params["lo"] >= params["hi"]:
        return None
    if family in EXIT_FAMILIES and not (params["trail10"] or params["target10"]):
        return None                                         # no added exit: the parent rule under another name
    spec = {"family": family, "params": params}
    return {**spec, "spec_hash": sha256_bytes(canonical(spec).encode())}


def generate(cycle_key, random_trials, families=None, *, practitioner_trend=False):
    """Base grid first (fixed order), then seeded random draws. Deterministic for a given cycle key."""
    if practitioner_trend:
        if random_trials:
            raise ExploreError("the practitioner trend comparison uses three fixed candidates")
        return [make_spec("breakout", (50, 25, 0)),
                *(make_spec("ewmac", values) for values in FAMILIES["ewmac"][1])]
    fams = [f for f in FAMILIES if f != "ewmac" and (families is None or f in families)]
    out, seen = [], set()

    def add(spec):
        if spec and spec["spec_hash"] not in seen:
            seen.add(spec["spec_hash"])
            out.append(spec)
    for fam in fams:
        for values in FAMILIES[fam][1]:
            add(make_spec(fam, values))
    rng = np.random.default_rng(int(sha256_bytes(f"{SCHEMA}:{cycle_key}".encode())[:16], 16))
    tries = 0
    target = len(out) + max(0, int(random_trials))
    fams = [f for f in fams if f not in GRID_ONLY]
    while fams and len(out) < target and tries < 50 * max(1, random_trials):
        tries += 1
        fam = fams[int(rng.integers(len(fams)))]
        names, _, ranges = FAMILIES[fam]
        add(make_spec(fam, [int(rng.integers(ranges[n][0], ranges[n][1] + 1)) for n in names]))
    return out


class Register:
    def __init__(self, root):
        self.path = os.path.join(root, "register.jsonl")

    def lines(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, "rb") as f:
            return [x for x in f.read().decode("utf-8").split("\n") if x]

    def entries(self):
        out, prev = [], GENESIS
        for i, line in enumerate(self.lines(), 1):
            e = json.loads(line)
            if e.get("prev_sha256") != prev:
                raise ExploreError(f"register.jsonl line {i}: chain broken")
            prev = digest_line(line)
            out.append(e)
        return out

    def append(self, entry):
        lines = self.lines()
        entry = {**entry, "prev_sha256": digest_line(lines[-1]) if lines else GENESIS}
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "ab") as f:
            f.write((canonical(entry) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        return entry


class LegacyPermit:
    """Permission to evaluate one trial of an explorer's own register. Issued only for a trial already registered;
    ``check`` re-reads the register (chain verified) and refuses unless the trial's line is still exactly the one the
    permit names and the spec evaluated is that trial's spec."""
    __slots__ = ("register_path", "trial_id", "line_digest")

    def __init__(self, register_path, trial_id, line_digest):
        self.register_path, self.trial_id, self.line_digest = register_path, trial_id, line_digest

    def check(self, spec):
        reg = Register(os.path.dirname(self.register_path))
        prev = GENESIS
        for line in reg.lines():
            e = json.loads(line)
            if e.get("prev_sha256") != prev:
                raise ExploreError("permit refused: the register's chain is broken")
            prev = digest_line(line)
            if e.get("kind") == "trial" and e.get("trial_id") == self.trial_id:
                spec_hash = sha256_bytes(canonical({"family": spec["family"], "params": spec["params"]}).encode())
                if prev != self.line_digest or e.get("spec_hash") != spec_hash:
                    raise ExploreError(f"permit refused: {self.trial_id} is not registered with this spec")
                return e
        raise ExploreError(f"permit refused: {self.trial_id} is not a registered trial")


def require_permit(permit, spec):
    """Unregistered evaluation is refused (I1). See LegacyPermit and experiment_registry.Permit."""
    if isinstance(permit, LegacyPermit):
        permit.check(spec)
        return
    if isinstance(permit, XR.Permit):
        try:
            XR.Registry(permit.root).check_permit(permit, candidate_key(spec))
        except XR.RegistryError as e:
            raise ExploreError(f"permit refused: {e}")
        return
    raise ExploreError("unregistered evaluation refused: a permit for a registered trial is required")


def candidate_key(spec):
    return sha256_bytes(canonical({"family": spec["family"], "params": spec["params"]}).encode())


# ---------------------------------------------------------------------------------------------- evaluation
def frozen_rules():
    with open(os.path.join(ROOT, "research", "shadow", "FROZEN.json"), encoding="utf-8") as f:
        fz = json.load(f)
    return fz["risk_conservative"], fz["costs"], fz["strategies"]["RS3"]["universe"], fz["strategies"]["T50"]["universe"]


def protocol(main, holdout, universe=None):
    rk, co, _, _ = frozen_rules()
    p = {"schema": SCHEMA, "label": LABEL, "interval": "1d", "last_bar": EXPLORATION_END,
         "windows": {"dev": list(DEV), "val": list(VAL)}, "universe": {"main": list(main), "holdout": list(holdout)},
         "execution": "research/portfolio.py::simulate (frozen), decision at the close, fill at the next open",
         "risk": rk, "costs": co, "stop_atr": STOP_ATR,
         "gates": {"dev_deflated_sharpe_min": DSR_BAR, "dev_trades_min": MIN_DEV_TRADES,
                   "val_holm_alpha": ALPHA, "val_trades_min": MIN_VAL_TRADES,
                   "holdout_trades_min": MIN_HOLDOUT_TRADES, "holdout_net_r_above": 0},
         "bootstrap": BOOT, "gbm": {"test_years": list(GBM_TEST_YEARS), "seed": GBM_SEED,
                                    "label_min_return": GBM_LABEL_MIN_RETURN, "trained_on": "main coins only"},
         "population": "every trial ever registered here; a trial without trades counts with Sharpe 0"}
    if universe is not None:                                # the default protocol is unchanged without one
        p["universe"]["point_in_time"] = universe
    return p, sha256_bytes(canonical(p).encode())


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _window(ret, trades, a, b):
    lo, hi = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
    r = ret[(ret.index >= lo) & (ret.index < hi)]
    t = trades[(trades["entry_day"] >= lo) & (trades["entry_day"] < hi)] if len(trades) else trades
    sd = float(r.std(ddof=1)) if len(r) > 2 else 0.0
    sh = float(r.mean() / sd) if sd > 0 else None
    gl = float(-t.loc[t["pnl"] <= 0, "pnl"].sum()) if len(t) else 0.0
    return {"days": int(len(r)), "return_pct": float((np.prod(1 + r.to_numpy()) - 1) * 100) if len(r) else 0.0,
            "sharpe_day": sh, "sharpe_annual": sh * math.sqrt(365) if sh is not None else None,
            "trades": int(len(t)), "net_r": float(t["r"].sum()) if len(t) else 0.0,
            "mean_r": float(t["r"].mean()) if len(t) else None,
            "profit_factor": float(t.loc[t["pnl"] > 0, "pnl"].sum() / gl) if gl > 0 else None}, r


class PreparedBook:
    """Everything about a set of coins that does not depend on the strategy: the day list and, per coin, plain
    Python lists of its bars and the row of each simulated day. Built once and reused by every trial."""

    def __init__(self, frames, start, end):
        self.order = list(frames)
        days = sorted(set().union(*[f.index for f in frames.values()]))
        lo, hi = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
        self.days = [d for d in days if lo <= d < hi]
        day_no = {d: i for i, d in enumerate(self.days)}
        n = len(self.days)
        date = [d.date() for d in self.days]                # a bar ends its UTC day when the next bar is another day
        self.day_end = [g == n - 1 or date[g + 1] != date[g] for g in range(n)]   # daily bars: every bar
        self.index, self.row, self.last = {}, {}, {}
        self.o, self.h, self.l, self.c, self.v = {}, {}, {}, {}, {}
        for s, f in frames.items():
            self.index[s] = f.index
            row = [-1] * n
            for i, d in enumerate(f.index):
                g = day_no.get(d)
                if g is not None:
                    row[g] = i
            last, cur = [-1] * n, -1
            for g in range(n):
                if row[g] >= 0:
                    cur = row[g]
                last[g] = cur                               # the coin's latest bar on or before day g
            self.row[s], self.last[s] = row, last
            self.o[s], self.l[s], self.h[s] = f["Open"].tolist(), f["Low"].tolist(), f["High"].tolist()
            self.c[s], self.v[s] = f["Close"].tolist(), f["Volume"].tolist()


def simulate_fast(prep, entries, exits, atr, limits, costs, stop_atr=3.0, capital=9000.0, vol_cap=0.10,
                  close_at_end=True, trail_atr=0.0, target_r=0.0):
    """The frozen portfolio book (``research/portfolio.py::simulate``, permanent halt, no log) with the same
    decisions and the same floating-point arithmetic in the same order. Only the data access differs: plain lists
    prepared once instead of a pandas lookup per coin per day. The frozen function stays the reference: the tests
    compare the two on every family, and ``verify`` recomputes a sample of trials with it.

    On intraday bars (``prep.day_end`` not all true) the only difference is the daily-loss limit, which the frozen
    book would apply bar by bar: here it is measured from the equity at the end of the previous UTC day and, once
    hit, blocks new entries until the day's last bar has closed.

    Two exits the frozen book does not have, both off by default. ``trail_atr`` > 0: at each close the stop in force
    becomes the highest close since entry less ``trail_atr`` ATRs if that is higher (never lower, so never under the
    opening stop); the new level applies from the next bar and fills like any stop. ``target_r`` > 0: a resting sell
    at the entry price plus ``target_r`` opening stop distances, filled at that price (at the open if the bar opens
    above it) less ordinary slippage. In a bar that reaches both the stop and the target, the stop is taken. A
    trade's ``stop`` stays the opening stop, and its R is still measured against the opening risk."""
    rm = RiskManager(limits)
    days, order, n, day_end = prep.days, prep.order, len(prep.days), prep.day_end
    row, last, O, H, L, C, V = prep.row, prep.last, prep.o, prep.h, prep.l, prep.c, prep.v
    ex_a, atr_a, sig = {}, {}, [[] for _ in range(n)]
    for s in order:                                         # in universe order, so each day's list is in order
        if not (entries[s].index.equals(prep.index[s]) and exits[s].index.equals(prep.index[s])
                and atr[s].index.equals(prep.index[s])):
            raise ExploreError(f"{s}: signals must be indexed like the coin's bars")
        ex_a[s] = exits[s].to_numpy(bool).tolist()
        atr_a[s] = atr[s].to_numpy(float).tolist()
        rows_true = set(np.flatnonzero(entries[s].to_numpy(bool)).tolist())
        if rows_true:
            r_s = row[s]
            for g in range(n):
                if r_s[g] in rows_true:
                    sig[g].append(s)
    cash, peak, halted = capital, capital, None
    pos, pend_in, pend_out = {}, [], []
    eq_rows, ex_rows, no_rows, trades = [], [], [], []
    prev_equity, loss_today = capital, False
    max_open = limits.max_open_positions

    def close(pair, d, raw, reason, slip):
        nonlocal cash
        p = pos.pop(pair)
        fill = raw * (1 - slip)
        fee = p["qty"] * fill * costs.fee
        cash += p["qty"] * fill - fee
        pnl = p["qty"] * fill - fee - p["cost"]
        trades.append({"pair": pair, "entry_day": p["day"], "exit_day": d, "entry": p["entry"], "exit": fill,
                       "exit_raw": raw, "exit_fee": fee, "stop": p["stop"], "initial_risk": p["risk"],
                       "qty": p["qty"], "pnl": pnl, "r": pnl / p["risk"], "reason": reason,
                       "notional_pct_at_entry": p["notional_pct"], "bars": p["bars"]})

    for g in range(n):
        d = days[g]
        for pair in pend_out:                               # 1) pending exits, then pending entries, at the open
            if pair in pos and row[pair][g] >= 0:
                close(pair, d, O[pair][row[pair][g]], "signal_exit", costs.slip)
        pend_out = []
        open_val = sum(p["qty"] * O[s][row[s][g]] if row[s][g] >= 0 else p["qty"] * C[s][last[s][g]]
                       for s, p in pos.items())
        equity_open = cash + open_val
        for pair, a in pend_in:
            r = row[pair][g]
            if pair in pos or r < 0 or halted is not None or len(pos) >= max_open:
                continue
            o = O[pair][r]
            fill = o * (1 + costs.slip)
            stop = fill - stop_atr * a
            max_qty = vol_cap * V[pair][r - 1] if r >= 1 else None
            size = rm.position_size(equity_open, cash, fill, stop, open_val, costs.fee,
                                    stop_slippage_pct=costs.stop_slip, max_qty=max_qty)
            if not size.ok:
                continue
            fee = size.qty * fill * costs.fee
            risk = size.qty * (fill * (1 + costs.fee) - stop * (1 - costs.stop_slip) * (1 - costs.fee))
            cash -= size.qty * fill + fee
            open_val += size.qty * fill
            pos[pair] = {"qty": size.qty, "entry": fill, "stop": stop, "cost": size.qty * fill + fee, "risk": risk,
                         "day": d, "bars": 0, "notional_pct": size.qty * fill / equity_open * 100,
                         "level": stop, "why": "stop_loss", "high": fill,       # the stop in force and its name
                         "target": fill + target_r * (fill - stop) if target_r > 0 else None}
        pend_in = []
        for pair in list(pos):                              # 2) intrabar stops
            r = row[pair][g]
            if r < 0:
                continue
            p = pos[pair]
            if O[pair][r] <= p["level"]:
                close(pair, d, O[pair][r], p["why"], costs.stop_slip)
            elif L[pair][r] <= p["level"]:
                close(pair, d, p["level"], p["why"], costs.stop_slip)
            elif p["target"] is not None and H[pair][r] >= p["target"]:     # only if the stop was not reached
                close(pair, d, max(O[pair][r], p["target"]), "take_profit", costs.slip)
            else:
                p["bars"] += 1
        val = sum(p["qty"] * C[s][last[s][g]] for s, p in pos.items())      # 3) mark to market at the close
        equity = cash + val
        peak = max(peak, equity)
        eq_rows.append(equity)
        ex_rows.append(val / equity if equity > 0 else 0.0)
        no_rows.append(len(pos))
        if halted is None and rm.drawdown_hit(equity, peak):
            halted = d
        day_loss = loss_today or rm.daily_loss_hit(equity, prev_equity)
        if day_end[g]:                                      # daily bars: always, so exactly the frozen rule
            prev_equity, loss_today = equity, False
        else:                                               # intraday: measured from the end of the previous UTC
            loss_today = day_loss                           # day, and once hit it holds until this day is over
        for pair in list(pos):                              # 4) decisions at the close
            r = row[pair][g]
            if r >= 0 and ex_a[pair][r]:
                pend_out.append(pair)
        if trail_atr > 0:                                   # trailing stops: raised on what this close shows, in
            for pair, p in pos.items():                     # force from the next bar
                r = row[pair][g]
                if r < 0:
                    continue
                if C[pair][r] > p["high"]:
                    p["high"] = C[pair][r]
                a = atr_a[pair][r]
                if np.isfinite(a) and a > 0 and p["high"] - trail_atr * a > p["level"]:
                    p["level"], p["why"] = p["high"] - trail_atr * a, "trailing_stop"
        free = max_open - (len(pos) - len(pend_out))
        for pair in sig[g]:
            if pair in pos:
                continue
            r = row[pair][g]
            a, c = atr_a[pair][r], C[pair][r]
            if halted is not None or day_loss or free <= 0 or not (np.isfinite(a) and a > 0):
                continue
            ok, _ = rm.costs_acceptable(c, c - stop_atr * a, costs.fee, costs.slip, costs.stop_slip)
            if ok:
                pend_in.append((pair, a))
                free -= 1
    if close_at_end and days:
        for pair in list(pos):
            close(pair, days[-1], C[pair][last[pair][n - 1]], "end_of_period", costs.slip)
        eq_rows[-1] = cash
    return PF.Result(pd.Series(eq_rows, index=days), pd.Series(ex_rows, index=days), pd.Series(no_rows, index=days),
                     pd.DataFrame(trades), halted)


class Evaluator:
    def __init__(self, panel, main, holdout, device="cpu", membership=None, engine="fast", panel4=None):
        if engine not in ("fast", "reference"):
            raise ExploreError("engine must be 'fast' or 'reference'")
        self.engine, self._prepared, self._trend_cache = engine, {}, {}
        self.membership, self._panel4, self._four, self._days = membership, panel4, None, {}
        rk, co, _, _ = frozen_rules()
        self.panel, self.main, self.holdout, self.device = panel, list(main), list(holdout), device
        self.capital = float(rk["portfolio_capital_usdt"])
        self.costs = PF.Costs(co["fee_per_side"], co["slippage"], co["stop_slippage"])
        self.vol_cap, self.rk, self.ctr = co["volume_cap_of_prev_bar"], rk, co["max_cost_to_risk"]
        self.atr = {s: atr14(df) for s, df in panel.items()}
        ref = "BTCUSDT" if "BTCUSDT" in panel else self.main[0]
        self.btc_close = panel[ref]["Close"]
        self.btc_ok = btc_regime(self.btc_close)
        self.member = self._members(panel) if membership is not None else None

    def _members(self, panel):
        """Per coin, True on the bars at which it was a universe member: entries are only allowed there."""
        out = {}
        for s, df in panel.items():
            m = pd.Series(False, index=df.index)
            for a, b in self.membership.get(s, []):
                m |= (df.index >= pd.Timestamp(a, tz="UTC")) & (df.index < pd.Timestamp(b, tz="UTC"))
            out[s] = m
        return out

    def four_hour(self):
        """(frames, ATR, membership) on 4-hour bars. Read on first use: most cycles hold no 4-hour trial."""
        if self._four is None:
            if self._panel4 is None:
                raise ExploreError("a 4-hour trial needs the 4-hour panel, and this evaluator was given none")
            p4 = self._panel4() if callable(self._panel4) else self._panel4
            self._four = (p4, {s: atr14(df) for s, df in p4.items()},
                          self._members(p4) if self.membership is not None else None)
        return self._four

    @staticmethod
    def _bars(spec):
        """What the book needs to know about a family's bars: the interval and the stop distance in ATRs."""
        if spec["family"] in FAMILY_INTERVAL:
            return {"interval": FAMILY_INTERVAL[spec["family"]], "stop_atr": float(spec["params"]["stop_mult"])}
        if spec["family"] in EXIT_FAMILIES:
            return {"trail_atr": spec["params"]["trail10"] / 10.0, "target_r": spec["params"]["target10"] / 10.0}
        return {}

    def _daily_equity(self, equity, coins):
        """Intraday equity at the last bar of each UTC day, on exactly the days of the daily book of these coins,
        so every trial's daily returns line up. Days before the first intraday bar hold the starting capital."""
        key = tuple(coins)
        if key not in self._days:
            lo, hi = pd.Timestamp(DEV[0], tz="UTC"), pd.Timestamp(VAL[1], tz="UTC")
            days = sorted(set().union(*[self.panel[s].index for s in coins]))
            self._days[key] = pd.DatetimeIndex([d for d in days if lo <= d < hi])
        last = equity.groupby(equity.index.normalize()).last()
        return last.reindex(self._days[key]).ffill().fillna(self.capital)

    def _limits(self, halt):
        rk = self.rk
        return RiskLimits(risk_per_trade=rk["risk_per_trade"], max_position_pct=rk["max_position_pct"],
                          max_exposure_pct=rk["max_exposure_pct"], max_open_positions=rk["max_open_positions"],
                          max_daily_loss_pct=rk["max_daily_loss_pct"],
                          max_drawdown_pct=rk["max_drawdown_pct"] if halt else 1.0, min_notional=1.0,
                          max_cost_to_risk=self.ctr, kill_switch_file="")

    def _book(self, coins, ent, ex, halt, costs=None, interval="1d", stop_atr=STOP_ATR, trail_atr=0.0,
              target_r=0.0):
        daily = interval == "1d"
        panel, atr = (self.panel, self.atr) if daily else self.four_hour()[:2]
        frames = {s: panel[s] for s in coins}
        e, x, a = {s: ent[s] for s in coins}, {s: ex[s] for s in coins}, {s: atr[s] for s in coins}
        costs = costs or self.costs
        if self.engine == "reference" and daily and not (trail_atr or target_r):
            # the frozen book itself, unchanged (it has no 4-hour bars, no trailing stop and no target)
            res = PF.simulate(frames, e, x, a, DEV[0], VAL[1], self._limits(halt), costs, stop_atr=stop_atr,
                              capital=self.capital, vol_cap=self.vol_cap, close_at_end=True)
        else:
            key = tuple(coins) if daily else (interval,) + tuple(coins)
            if key not in self._prepared:
                self._prepared[key] = PreparedBook(frames, DEV[0], VAL[1])
            res = simulate_fast(self._prepared[key], e, x, a, self._limits(halt), costs, stop_atr=stop_atr,
                                capital=self.capital, vol_cap=self.vol_cap, close_at_end=True,
                                trail_atr=trail_atr, target_r=target_r)
        equity = res.equity if daily else self._daily_equity(res.equity, coins)
        ret = equity.pct_change().fillna(equity.iloc[0] / self.capital - 1)
        return res, ret, res.trades

    def signals(self, spec):
        if spec["family"] == "range_4h":
            p4, _, member4 = self.four_hour()
            ent, ex = range_4h_signals(spec["params"], p4, self.btc_close)
            if member4 is not None:
                ent = {s: e & member4[s] for s, e in ent.items()}
            return ent, ex
        if spec["family"] == "gbm":
            ent, ex = gbm_signals(spec["params"], self.panel, self.main, self.btc_close, self.device)
        elif spec["family"] in ("relstrength", "rs_exits"):
            ent, ex = rs_signals(spec["params"], self.panel, self.btc_ok, self.member)
        elif spec["family"] == "rs_breadth":
            ent, ex = rs_breadth_signals(spec["params"], self.panel, self.member)
        elif spec["family"] == "trend_combo":
            ent, ex = trend_combo_signals(spec["params"], self.panel, self.main, self.btc_ok, self.member,
                                          self._trend_cache)
        elif spec["family"] in ("regime_switch", "regime_exits"):
            ent, ex = regime_switch_signals(spec["params"], self.panel, self.btc_close, self.member)
        else:
            pairs = {s: rule_signals(spec["family"], spec["params"], df, self.btc_ok)
                     for s, df in self.panel.items()}
            ent, ex = {s: v[0] for s, v in pairs.items()}, {s: v[1] for s, v in pairs.items()}
        if self.member is not None:
            ent = {s: e & self.member[s] for s, e in ent.items()}
        return ent, ex

    def stress(self, spec, permit=None):
        """The main book without the halt at the stress costs (about double). Reported for the leading trials,
        never gating: one flat cost for every coin flatters thinly traded ones, and this shows what is left."""
        require_permit(permit, spec)
        ent, ex = self.signals(spec)
        s = STRESS_COSTS
        res, ret, tr = self._book(self.main, ent, ex, halt=False, **self._bars(spec),
                                  costs=PF.Costs(s["fee_per_side"], s["slippage"], s["stop_slippage"]))
        dev, _ = _window(ret, tr, *DEV)
        val, _ = _window(ret, tr, *VAL)
        return _clean({"return_pct": float((res.equity.iloc[-1] / self.capital - 1) * 100),
                       "dev_sharpe_annual": dev["sharpe_annual"], "val_sharpe_annual": val["sharpe_annual"],
                       "dev_return_pct": dev["return_pct"], "val_return_pct": val["return_pct"],
                       "trades": int(len(tr))})

    def run(self, spec, permit=None):
        require_permit(permit, spec)
        ent, ex = self.signals(spec)
        bars = self._bars(spec)
        res, ret, tr = self._book(self.main, ent, ex, halt=False, **bars)
        dev, r_dev = _window(ret, tr, *DEV)
        val, r_val = _window(ret, tr, *VAL)
        out = {"main": {"dev": dev, "val": val, "return_pct": float((res.equity.iloc[-1] / self.capital - 1) * 100),
                        "max_dd_pct": float(-(res.equity / res.equity.cummax() - 1).min() * 100),
                        "avg_exposure_pct": float(res.exposure.mean() * 100), "trades": int(len(tr))},
               "returns": {"dev": [float(x) for x in r_dev], "val": [float(x) for x in r_val]}}
        if spec["family"] in EXIT_FAMILIES:                 # how the trades ended, both windows together
            out["main"]["exit_reasons"] = {str(k): int(v) for k, v in
                                           sorted(tr["reason"].value_counts().items())} if len(tr) else {}
        if self.holdout:
            hres, hret, htr = self._book(self.holdout, ent, ex, halt=False, **bars)
            full, _ = _window(hret, htr, DEV[0], VAL[1])
            out["holdout"] = {**full, "max_dd_pct": float(-(hres.equity / hres.equity.cummax() - 1).min() * 100)}
        cres, _, ctr = self._book(self.main, ent, ex, halt=True, **bars)
        out["as_configured"] = {"return_pct": float((cres.equity.iloc[-1] / self.capital - 1) * 100),
                                "trades": int(len(ctr)),
                                "halted_on": str(cres.halted_on.date()) if cres.halted_on is not None else None}
        return _clean(out)


def default_gates():
    return {"dev_deflated_sharpe_min": DSR_BAR, "val_holm_alpha": ALPHA}


def effective_trials(trials):
    """Two estimates of how many INDEPENDENT trials the register holds (from the correlation of DEV daily returns).
    Reported only: the gates always deflate by every registered trial. They disagree a lot when most trials share
    one market factor, so neither is used to decide anything."""
    ids = [t for t in sorted(trials) if trials[t]["main"]["dev"]["sharpe_day"] is not None]
    if len(ids) < 3:
        return {}
    r = np.array([trials[t]["returns"]["dev"] for t in ids], dtype=float)
    c = np.corrcoef(r)
    if not np.all(np.isfinite(c)):
        return {}
    c = (c + c.T) / 2
    np.fill_diagonal(c, 1.0)
    c = np.clip(c, -1.0, 1.0)
    return {"participation_ratio": float(DSR.effective_trials_participation_ratio(c)),
            "mean_correlation": float(DSR.effective_trials_mean_correlation(c)), "trials_with_returns": len(ids)}


def batch_statistics(trials, gates=None, neff=None):
    """Gates over ALL registered trials. ``trials``: {trial_id: result payload}. ``gates``: the gates in force
    (default: the protocol's). ``neff``: {label: N} extra deflation counts, reported per trial, never gating."""
    g = gates or default_gates()
    ids = sorted(trials)
    sharpe = {t: (trials[t]["main"]["dev"]["sharpe_day"] or 0.0) for t in ids}
    rows = {t: {"dsr": None, "gate_dev": False, "val_p": None, "val_p_holm": None, "gate_val": False,
                "gate_holdout": False, "survivor": False} for t in ids}
    extra = {f"neff_{k}": max(2.0, float(v)) for k, v in (neff or {}).items()}
    notes = []
    try:
        pop = DSR.TrialPopulation("auto_explore", sharpe, len(ids), 365.0, "register.jsonl (every EXP trial)")
        pop.variance
    except (StatsInputError, DegenerateInput) as e:
        return rows, [f"no deflated Sharpe: {e}"]
    for t in ids:
        d = trials[t]["main"]["dev"]
        if d["sharpe_day"] is None:
            continue
        try:
            res = DSR.deflated_sharpe(pop, t, DSR.sharpe_moments(trials[t]["returns"]["dev"]),
                                      sensitivity_n={"plus_prior_register": len(ids) + PRIOR_REGISTER_TRIALS,
                                                     **extra})
        except (StatsInputError, DegenerateInput) as e:
            notes.append(f"{t}: {e}")
            continue
        rows[t]["dsr"] = float(res.dsr)
        rows[t]["dsr_plus_prior_register"] = float(res.sensitivity["plus_prior_register"]["dsr"]) \
            if "dsr" in res.sensitivity.get("plus_prior_register", {}) else None
        for k in extra:
            rows[t][f"dsr_{k}"] = float(res.sensitivity[k]["dsr"])
        rows[t]["gate_dev"] = bool(res.dsr >= g["dev_deflated_sharpe_min"] and d["trades"] >= MIN_DEV_TRADES)
    pvals = {}
    for t in ids:
        if rows[t]["gate_dev"]:
            try:
                b = BS.circular_block_bootstrap_mean(trials[t]["returns"]["val"], BOOT["block_len"], BOOT["n_boot"],
                                                     BOOT["seed"])
                pvals[t] = rows[t]["val_p"] = float(b.p_one_sided_le_0)
            except (StatsInputError, DegenerateInput) as e:
                notes.append(f"{t}: VAL bootstrap not possible ({e})")
    if pvals:
        adj = MT.holm_adjust(pvals)
        for t, p in adj.items():
            v, h = trials[t]["main"]["val"], trials[t].get("holdout")
            rows[t]["val_p_holm"] = float(p)
            rows[t]["gate_val"] = bool(p < g["val_holm_alpha"] and v["trades"] >= MIN_VAL_TRADES)
            rows[t]["gate_holdout"] = bool(h is not None and h["trades"] >= MIN_HOLDOUT_TRADES and h["net_r"] > 0)
            rows[t]["survivor"] = bool(rows[t]["gate_val"] and rows[t]["gate_holdout"])
    return rows, notes


# ---------------------------------------------------------------------------------------------- the engine
class Explorer:
    def __init__(self, state_dir=None, data_dir=None, main=None, holdout=None, device="auto", families=None,
                 universe_file=None, engine="fast"):
        if engine not in ("fast", "reference"):
            raise ExploreError("engine must be 'fast' or 'reference'")
        self.engine = engine
        _, _, fz_main, fz_all = frozen_rules()
        self.membership = self.universe = None
        if universe_file:
            with open(universe_file, "rb") as f:
                raw = f.read()
            u = json.loads(raw)
            if u.get("schema") != "of2.point_in_time_universe.v1" or not u.get("main") or not u.get("membership"):
                raise ExploreError("the universe file is not a point-in-time universe from build_universe.py")
            main, holdout, self.membership = u["main"], u["holdout"], u["membership"]
            self.universe = {"file_sha256": sha256_bytes(raw), "rule": u["rule"]}
        self.root = os.path.abspath(state_dir or os.path.join(ROOT, "state", "research_auto"))
        self.data_dir = os.path.abspath(data_dir or os.path.join(ROOT, "data", "historical", "binance"))
        self.main = list(main or fz_main)
        self.holdout = list(holdout if holdout is not None else [s for s in fz_all if s not in fz_main])
        self.device, self.families = resolve_device(device), families
        self.register = Register(self.root)
        self._four = None

    def _pin(self, name, obj):
        path = os.path.join(self.root, name)
        data = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8")
        if os.path.exists(path):
            with open(path, "rb") as f:
                if f.read() != data:
                    raise ExploreError(f"{name} differs from the pinned copy in {self.root}: the data, universe or "
                                       "protocol changed. Use a new state folder; pinned state is never rewritten.")
        else:
            write_once_bytes(path, data)

    def _check_root(self):
        if (self.root == ROOT or self.root.startswith(ROOT + os.sep)) \
                and not self.root.startswith(os.path.join(ROOT, "state") + os.sep):
            raise ExploreError("the state folder must be under state/ or outside the app folder")

    def _open(self):
        self._check_root()
        os.makedirs(self.root, exist_ok=True)
        panel, info = load_panel(self.data_dir, self.main + self.holdout)
        proto, proto_sha = protocol(self.main, self.holdout, self.universe)
        self._pin("PROTOCOL.json", proto)
        self._pin("panel.json", info)
        return panel, info, proto_sha

    def _four_hour(self):
        """(panel, info) of the same coins on 4-hour bars, read and pinned on first use. Only a trial of a 4-hour
        family needs it, so a state folder that holds none never reads these files."""
        if self._four is None:
            panel4, info4 = load_panel(self.data_dir, self.main + self.holdout, "4h")
            self._pin("panel_4h.json", info4)
            self._four = (panel4, info4)
        return self._four

    def _evaluator(self, panel, engine=None):
        return Evaluator(panel, self.main, self.holdout, self.device, self.membership, engine or self.engine,
                         panel4=lambda: self._four_hour()[0])

    def permit(self, trial_id):
        """A LegacyPermit for a trial already in this explorer's register (refused for anything else)."""
        prev = GENESIS
        for line in self.register.lines():
            e = json.loads(line)
            if e.get("prev_sha256") != prev:
                raise ExploreError("register.jsonl: chain broken")
            prev = digest_line(line)
            if e.get("kind") == "trial" and e.get("trial_id") == trial_id:
                return LegacyPermit(self.register.path, trial_id, prev)
        raise ExploreError(f"{trial_id} is not a registered trial: unregistered evaluation is refused")

    def _trial_path(self, tid):
        return os.path.join(self.root, "trials", f"{tid}.json")

    def _payload(self, e, result, info, proto_sha):
        spec = {"family": e["family"], "params": e["params"]}
        return {"schema": SCHEMA, "trial_id": e["trial_id"], "spec": spec, "spec_hash": e["spec_hash"],
                "panel_fingerprint": info["fingerprint"], "protocol_sha256": proto_sha,
                "device": self.device if e["family"] == "gbm" else None, "research_only": True, "label": LABEL,
                **({"interval": FAMILY_INTERVAL[e["family"]],
                    "panel_4h_fingerprint": self._four_hour()[1]["fingerprint"]}
                   if e["family"] in FAMILY_INTERVAL else {}), **result}

    def run_cycle(self, cycle_key=None, random_trials=0, now=None, *, practitioner_trend=False):
        now = now or utcnow()
        cycle_key = cycle_key or now.strftime("%Y-%m-%d")
        specs = generate(cycle_key, random_trials, self.families, practitioner_trend=practitioner_trend)
        self._check_root()
        root = os.path.normcase(os.path.realpath(self.root))
        if practitioner_trend:
            scheduled = [os.path.normcase(os.path.realpath(os.path.dirname(XR.resolve(s["path"]))))
                         for s in XR.DEFAULT_SOURCES if s["kind"] == "auto_explore_register"]
            if any(root == path or root.startswith(path + os.sep) for path in scheduled):
                raise ExploreError("the fixed practitioner comparison needs a state folder separate from the scheduled explorer")
        elif root == os.path.normcase(os.path.realpath(PRACTITIONER_STATE)):
            raise ExploreError("the practitioner comparison state requires --practitioner-trend")
        os.makedirs(self.root, exist_ok=True)
        with held_lock(os.path.join(self.root, "explore.lock"), 5.0):
            entries = self.register.entries()
            trials = [e for e in entries if e["kind"] == "trial"]
            known = {e["spec_hash"] for e in trials}
            if practitioner_trend and not known.issubset({s["spec_hash"] for s in specs}):
                raise ExploreError("the practitioner state contains trials outside its fixed comparison")
            if not practitioner_trend and any(e["family"] == "ewmac" for e in trials):
                raise ExploreError("this state contains practitioner trials and requires --practitioner-trend")
            panel, info, proto_sha = self._open()
            n = len(trials)
            new = [s for s in specs if s["spec_hash"] not in known]
            if len(new) > MAX_TRIALS_PER_CYCLE:
                raise ExploreError(f"{len(new)} new trials exceed the per-cycle budget of {MAX_TRIALS_PER_CYCLE}")
            if any(s["family"] in FAMILY_INTERVAL for s in new):
                self._four_hour()                           # missing or changed 4-hour data refuses the cycle
                #                                             before anything is registered
            for s in new:                                   # every spec is registered before any of them is run
                n += 1
                self.register.append({"kind": "trial", "trial_id": f"EXP-{n:06d}", "family": s["family"],
                                      "params": s["params"], "spec_hash": s["spec_hash"], "cycle": cycle_key,
                                      "panel_fingerprint": info["fingerprint"], "protocol_sha256": proto_sha,
                                      "registered_utc": iso(now)})
            entries = self.register.entries()
            done = {e["trial_id"] for e in entries if e["kind"] == "result"}
            ev, ran = self._evaluator(panel), 0
            for e in [x for x in entries if x["kind"] == "trial"]:
                path = self._trial_path(e["trial_id"])
                if not os.path.exists(path):
                    payload = self._payload(e, ev.run(e, self.permit(e["trial_id"])), info, proto_sha)
                    write_once_bytes(path, (canonical(payload) + "\n").encode("utf-8"))
                    ran += 1
                if e["trial_id"] not in done:
                    with open(path, "rb") as f:
                        self.register.append({"kind": "result", "trial_id": e["trial_id"],
                                              "result_sha256": sha256_bytes(f.read())})
            report = self.report(cycle_key, len(new), ran, ev)
        return report

    def trials(self):
        out = {}
        for e in self.register.entries():
            if e["kind"] == "result":
                with open(self._trial_path(e["trial_id"]), "rb") as f:
                    data = f.read()
                if sha256_bytes(data) != e["result_sha256"]:
                    raise ExploreError(f"{e['trial_id']}: result file does not match the register")
                out[e["trial_id"]] = json.loads(data)
        return out

    def gates(self):
        """(gates in force, amendments in register order). The pinned PROTOCOL.json keeps the original gates; an
        owner amendment is an append-only register entry, so every change and its reason stay visible."""
        g, out = default_gates(), []
        for e in self.register.entries():
            if e["kind"] == "amendment":
                g.update(e["gates"])
                out.append({k: e[k] for k in ("gates", "previous", "reason", "by", "amended_utc")})
        return g, out

    def amend_gates(self, dsr_min, val_alpha, reason, by="owner instruction in chat", now=None):
        """Record a change of the DEV deflated-Sharpe bar and the VAL Holm alpha. Trials are untouched; only the
        selection applied to them changes, from the next report on."""
        now = now or utcnow()
        for name, v, lo, hi in (("dsr_min", dsr_min, 0.5, 0.99), ("val_alpha", val_alpha, 0.01, 0.5)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise ExploreError(f"{name} must be between {lo} and {hi}")
        if not isinstance(reason, str) or len(reason.strip()) < 10:
            raise ExploreError("an amendment needs a reason of at least 10 characters")
        self._check_root()
        with held_lock(os.path.join(self.root, "explore.lock"), 5.0):
            self._open()
            current, _ = self.gates()
            new = {"dev_deflated_sharpe_min": float(dsr_min), "val_holm_alpha": float(val_alpha)}
            if new == current:
                raise ExploreError("these gates are already in force")
            self.register.append({"kind": "amendment", "gates": new, "previous": current, "reason": reason.strip(),
                                  "by": by, "amended_utc": iso(now)})
        return {"status": "AMENDED", "gates": new, "previous": current,
                "note": "takes effect in the next report (run-cycle)"}

    def summary(self, cycle_key, registered_now, ran_now, ev=None):
        trials = self.trials()
        gates, amendments = self.gates()
        neff = effective_trials(trials)
        rows, notes = batch_statistics(trials, gates, {k: neff[k] for k in ("participation_ratio", "mean_correlation")
                                                       if k in neff})
        table = []
        for t in sorted(trials):
            x, m = trials[t], trials[t]["main"]
            table.append({"trial_id": t, "family": x["spec"]["family"], "params": x["spec"]["params"],
                          "dev_sharpe_annual": m["dev"]["sharpe_annual"], "dev_return_pct": m["dev"]["return_pct"],
                          "dev_trades": m["dev"]["trades"], "val_sharpe_annual": m["val"]["sharpe_annual"],
                          "val_return_pct": m["val"]["return_pct"], "val_trades": m["val"]["trades"],
                          "max_dd_pct": m["max_dd_pct"], "holdout_net_r": (x.get("holdout") or {}).get("net_r"),
                          "holdout_trades": (x.get("holdout") or {}).get("trades"),
                          "as_configured_return_pct": x["as_configured"]["return_pct"],
                          "as_configured_halted_on": x["as_configured"]["halted_on"], **rows[t]})
        table.sort(key=lambda r: (-(r["dev_sharpe_annual"] or -1e9), r["trial_id"]))
        bar = gates["dev_deflated_sharpe_min"]
        info = {k: {"n": neff[k], "would_pass_dev_bar": sum(
            1 for r in table if (r.get(f"dsr_neff_{k}") or 0) >= bar and r["dev_trades"] >= MIN_DEV_TRADES)}
            for k in ("participation_ratio", "mean_correlation") if k in neff}
        stress = None
        if ev is not None:                                  # reported only; no gate reads it
            lead = dict.fromkeys([r["trial_id"] for r in table[:STRESS_TOP_N]]
                                 + [r["trial_id"] for r in table if r["gate_dev"]])
            stress = {"costs": STRESS_COSTS, "used_for_gates": False,
                      "meaning": "the main book without the halt at about double the costs, for the leading "
                                 "trials by DEV Sharpe and every DEV-gate passer",
                      "results": {t: ev.stress(trials[t]["spec"], self.permit(t)) for t in lead}}
        return _clean({"schema": SCHEMA, "label": LABEL, "research_only": True, "cycle": cycle_key,
                       "registered_this_cycle": registered_now, "ran_this_cycle": ran_now,
                       **({"stress_test": stress} if stress is not None else {}),
                       "trials_total": len(trials), "prior_register_trials_not_counted": PRIOR_REGISTER_TRIALS,
                       "gates_in_force": {**gates, "dev_trades_min": MIN_DEV_TRADES, "val_trades_min": MIN_VAL_TRADES,
                                          "holdout_trades_min": MIN_HOLDOUT_TRADES, "holdout_net_r_above": 0},
                       "gate_amendments": amendments,
                       "effective_independent_trials": {
                           **info, "used_for_gates": False,
                           "meaning": "how many independent trials the register is worth by two standard estimates; "
                                      "the gates always deflate by every registered trial"},
                       "passed_dev_gate": [r["trial_id"] for r in table if r["gate_dev"]],
                       "survivors": [r["trial_id"] for r in table if r["survivor"]],
                       "survivor_meaning": "candidate for frozen forward shadow tracking; not evidence of profit",
                       "notes": notes, "table": table})

    def report(self, cycle_key, registered_now, ran_now, ev=None):
        doc = self.summary(cycle_key, registered_now, ran_now, ev)
        rdir = os.path.join(self.root, "reports")
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(cycle_key))
        try:
            write_once_bytes(os.path.join(rdir, f"cycle_{safe}.json"), (canonical(doc) + "\n").encode("utf-8"))
            write_once_bytes(os.path.join(rdir, f"cycle_{safe}.md"), markdown(doc).encode("utf-8"))
            doc["status"] = "CYCLE_COMPLETE"
        except OutputExists:
            doc["status"] = "ALREADY_REPORTED"
        if doc["status"] == "CYCLE_COMPLETE":
            atomic_write_json(os.path.join(rdir, "LATEST.json"), {k: v for k, v in doc.items() if k != "status"})
        return doc

    def verify(self):
        problems = []
        try:
            panel, info, proto_sha = self._open()
            entries = self.register.entries()
            stored = self.trials()
            by_id = {e["trial_id"]: e for e in entries if e["kind"] == "trial"}
            four = [t for t, e in by_id.items() if e["family"] in FAMILY_INTERVAL]
            own_exit = [t for t, e in by_id.items() if e["family"] in EXIT_FAMILIES]
            if four:
                self._four_hour()                           # the 4-hour panel must still match its pin
        except (ExploreError, OSError, ValueError) as e:
            return {"ok": False, "problems": [str(e)]}
        if len({e["spec_hash"] for e in by_id.values()}) != len(by_id):
            problems.append("a spec is registered twice")
        ev, unverifiable = self._evaluator(panel), []
        ref = self._evaluator(panel, "reference")
        ref_checked = 0
        for k, (tid, e) in enumerate(by_id.items()):
            if tid not in stored:
                problems.append(f"{tid}: registered but has no result")
                continue
            if make_spec(e["family"], [e["params"][k] for k in FAMILIES[e["family"]][0]])["spec_hash"] != e["spec_hash"]:
                problems.append(f"{tid}: spec hash does not match its parameters")
            if e["family"] == "gbm" and stored[tid]["device"] != self.device:
                unverifiable.append(tid)
                continue
            try:
                permit = self.permit(tid)
            except ExploreError as err:
                problems.append(f"{tid}: {err}")
                continue
            again = self._payload(e, ev.run(e, permit), info, proto_sha)
            if canonical(again) != canonical(stored[tid]):
                problems.append(f"{tid}: recomputed result differs from the stored result")
            if self.engine == "fast" and k % REFERENCE_CHECK_EVERY == 0 and tid not in four and tid not in own_exit:
                # a sample through the frozen book too (it has no 4-hour bars and no added exits)
                ref_checked += 1
                if canonical(self._payload(e, ref.run(e, permit), info, proto_sha)) != canonical(again):
                    problems.append(f"{tid}: the fast engine and the frozen portfolio book disagree")
        latest = os.path.join(self.root, "reports", "LATEST.json")
        if os.path.exists(latest) and not problems:
            with open(latest, encoding="utf-8") as f:
                old = json.load(f)
            new = self.summary(old["cycle"], old["registered_this_cycle"], old["ran_this_cycle"],
                               ev if "stress_test" in old else None)    # reports from before the stress run have none
            if canonical(new) != canonical(old):
                problems.append("LATEST.json differs from the recomputed report")
        return {"ok": not problems, "problems": problems, "trials": len(by_id), "recomputed": len(by_id)
                - len(unverifiable), "not_recomputed_other_device": unverifiable, "device": self.device,
                "engine": self.engine, "also_recomputed_with_the_frozen_book": ref_checked,
                "four_hour_trials": len(four), "exit_rule_trials": len(own_exit),
                "panel_fingerprint": info["fingerprint"]}


def markdown(doc):
    f = lambda v, d=2: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))  # noqa: E731
    g = doc["gates_in_force"]
    eff = doc["effective_independent_trials"]
    out = [f"# Automated exploration research: cycle {doc['cycle']}", "", f"**{doc['label']}**", "",
           f"- Trials counted so far: {doc['trials_total']} (registered this cycle: {doc['registered_this_cycle']})",
           f"- Gates in force: DEV deflated Sharpe >= {g['dev_deflated_sharpe_min']} over all trials and >= "
           f"{MIN_DEV_TRADES} trades; VAL Holm-adjusted p < {g['val_holm_alpha']} and >= {MIN_VAL_TRADES} trades; "
           f"holdout coins net R > 0 with >= {MIN_HOLDOUT_TRADES} trades"]
    for a in doc["gate_amendments"]:
        out.append(f"- Gate amendment {a['amended_utc'][:10]} ({a['by']}): {a['previous']} -> {a['gates']}. "
                   f"Reason: {a['reason']}")
    out += [f"- Passed the DEV gate: {len(doc['passed_dev_gate'])}",
            f"- Survivors (also pass VAL and the holdout coins): {len(doc['survivors'])} "
            f"{doc['survivors'] or ''}", f"- A survivor is a {doc['survivor_meaning']}."]
    for k, label in (("mean_correlation", "mean-correlation estimate"),
                     ("participation_ratio", "participation-ratio estimate")):
        if k in eff:
            out.append(f"- For information only ({label}): the register is worth {f(eff[k]['n'], 1)} independent "
                       f"trials; at that count {eff[k]['would_pass_dev_bar']} trials would clear the DEV bar. "
                       "Not used for any decision.")
    out += [""]
    out += ["| trial | family | parameters | DEV Sharpe | DEV % | DEV trades | VAL Sharpe | VAL % | VAL trades | "
            "max DD % | holdout net R | DSR | as configured % | halted | survivor |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in doc["table"]:
        out.append(f"| {r['trial_id']} | {r['family']} | {json.dumps(r['params'], sort_keys=True)} | "
                   f"{f(r['dev_sharpe_annual'])} | {f(r['dev_return_pct'], 1)} | {r['dev_trades']} | "
                   f"{f(r['val_sharpe_annual'])} | {f(r['val_return_pct'], 1)} | {r['val_trades']} | "
                   f"{f(r['max_dd_pct'], 1)} | {f(r['holdout_net_r'], 1)} | {f(r['dsr'], 3)} | "
                   f"{f(r['as_configured_return_pct'], 1)} | {r['as_configured_halted_on'] or '-'} | "
                   f"{'YES' if r['survivor'] else 'no'} |")
    st = doc.get("stress_test")
    if st:
        c = st["costs"]
        normal = {r["trial_id"]: r for r in doc["table"]}
        out += ["", f"## Stress costs (reported only): fee {c['fee_per_side'] * 100:.2f}% per side, slippage "
                    f"{c['slippage'] * 100:.2f}%, stop slippage {c['stop_slippage'] * 100:.2f}%", "",
                "| trial | DEV Sharpe | under stress | VAL Sharpe | under stress | 2019-24 % under stress | trades |",
                "|---|---|---|---|---|---|---|"]
        for t, s in st["results"].items():
            out.append(f"| {t} | {f(normal[t]['dev_sharpe_annual'])} | {f(s['dev_sharpe_annual'])} | "
                       f"{f(normal[t]['val_sharpe_annual'])} | {f(s['val_sharpe_annual'])} | "
                       f"{f(s['return_pct'], 1)} | {s['trades']} |")
    if doc["notes"]:
        out += ["", "Notes:"] + [f"- {n}" for n in doc["notes"]]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="auto_explore", description="Automated exploration research (research-only)")
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--universe-file", default=None)
    ap.add_argument("--engine", default="fast", choices=("fast", "reference"),
                    help="fast: the prepared-list engine; reference: the frozen portfolio book itself (same results)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rc = sub.add_parser("run-cycle")
    rc.add_argument("--cycle-key", default=None)
    rc.add_argument("--random-trials", type=int, default=0)
    rc.add_argument("--practitioner-trend", action="store_true", help="compare T50 with fixed 16/64 and 32/128 EMAs")
    sub.add_parser("status")
    sub.add_parser("verify")
    am = sub.add_parser("amend-gates")
    am.add_argument("--dsr-min", type=float, required=True)
    am.add_argument("--val-alpha", type=float, required=True)
    am.add_argument("--reason", required=True)
    am.add_argument("--by", default="owner instruction in chat")
    a = ap.parse_args(argv)
    try:
        practitioner_trend = a.cmd == "run-cycle" and a.practitioner_trend
        state_dir = a.state_dir
        if practitioner_trend and not state_dir:
            state_dir = PRACTITIONER_STATE
        ex = Explorer(state_dir, a.data_dir, device=a.device, universe_file=a.universe_file, engine=a.engine)
        if a.cmd == "amend-gates":
            print(json.dumps(ex.amend_gates(a.dsr_min, a.val_alpha, a.reason, a.by), indent=1, sort_keys=True))
            return EXIT_OK
        if a.cmd == "run-cycle":
            doc = ex.run_cycle(a.cycle_key, a.random_trials, practitioner_trend=practitioner_trend)
            print(json.dumps({k: v for k, v in doc.items() if k != "table"}, indent=1, sort_keys=True))
            return EXIT_OK
        if a.cmd == "verify":
            v = ex.verify()
            print(json.dumps(v, indent=1, sort_keys=True))
            return EXIT_OK if v["ok"] else EXIT_MISMATCH
        latest = os.path.join(ex.root, "reports", "LATEST.json")
        doc = json.load(open(latest, encoding="utf-8")) if os.path.exists(latest) else {"status": "NO_CYCLE_YET"}
        print(json.dumps({k: v for k, v in doc.items() if k != "table"}, indent=1, sort_keys=True))
        return EXIT_OK
    except ExploreError as e:
        print(json.dumps({"status": "REFUSED", "reason": str(e)}, indent=1))
        return EXIT_REFUSED
    except Exception as e:
        if e.__class__.__name__ == "StoreBusy":
            print(json.dumps({"status": "REFUSED", "reason": "another run holds the lock"}, indent=1))
            return EXIT_REFUSED
        raise


if __name__ == "__main__":
    sys.exit(main())
