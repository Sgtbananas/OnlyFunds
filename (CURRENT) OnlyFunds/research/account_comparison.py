"""I4 account comparison: learned and fixed forecast arms as paper accounts (RESEARCH ONLY, offline, synthetic only).

Takes one sealed I4 artifact (``of2.i4.learned_ensemble.v1``) as plain data and the validated daily bars its
forecasts were built from, turns each forecast arm into dated entry and exit signals under one causal execution
rule, and runs every arm through the existing account simulator, ``research/portfolio.py::simulate``, unchanged
and with the same capital, costs and risk limits. Nothing is registered, no real data is read, no order exists
outside the simulation, and no state is kept. ``run`` refuses any data role other than ``SYNTHETIC``.

**Where the simulator consumes dated signals.** ``simulate(frames, entries, exits, atr, start, end, ...)`` reads
``entries[pair][d]`` and ``exits[pair][d]`` at the close of the bar that opened on day ``d`` and fills them at the
open of the next day of the shared calendar (the union of all pairs' bar days), with slippage and fees. If the
pair has no bar on that next day the order is rejected, not delayed. Stops are checked from the fill day on.
There is one book: this module only chooses the day each signal carries; it adds no second simulator.

**Publication and the fill it may reach** (``map_publication``)
- A forecast's publication time is explicit: ``published = combined_available_at + publication_delay``. It is
  never earlier than the decision time (the close of the forecast's bar).
- An order is eligible only at an open **strictly after** publication. For daily bars a forecast decided at a
  bar's close is published at the same instant as the next bar's open, so that open is NOT eligible: the first
  eligible open is the one after it. The signal is therefore dated on the calendar day before that open.
- Missing-open policy, fixed before any comparison (``REFUSE_NEVER_DELAY``): if the symbol has no bar at the first
  eligible open of the shared calendar, or none on the signal day (the simulator needs it to take the decision),
  the forecast places no order and is counted as a timing refusal. A forecast is never carried to a later open.
- When no symbol has a bar on some day, the shared calendar has no open then, and two forecasts can reach the
  same next open. The one published later is used and the earlier one is counted as ``SUPERSEDED``: the order
  placed at an open reflects the latest forecast published strictly before it.
- Every entry the simulator fills is checked afterwards: its fill open is strictly after the publication of the
  forecast that caused it.

**Signals** (fixed before any comparison; identical for every forecast arm)
- All forecast arms are in the same unit, the predicted 20-bar forward log return. On a signal day an arm wants
  to be long when its forecast is above ``THRESHOLD``; otherwise it wants to be flat.
- Missing predictions (``NO_FORECAST_FLAT``): a day without a usable forecast for a symbol, for any reason
  (no combined forecast, a timing refusal), means no entry and an exit. Every arm covers the same window and the
  same days; no arm's history is shortened.
- Stop distance: 3 x the 14-day average true range of the bar BEFORE the signal day, so the stop never uses the
  bar that closes at the fill instant.

**References on the same window, capital, costs and limits:** ``cash`` (no signal ever) and ``passive`` (always
wants to be long in every symbol, through the same simulator and limits).

**Reported per arm:** fills with timestamps, gross and net P&L, fees and slippage, exposure, drawdown, halts, the
simulator's own accept/reject reasons, and both valuations of the same account: closed out at the last close of
the window, and left open and marked to that close. Paired daily differences, learned minus each other arm, are
descriptive figures on generated data. No claim is made and none is authorised.

**Limits of the mapping (the simulator's own conventions, the same for every arm):** its cost filter uses the
close of the signal day, and its volume cap the volume of the day before the fill; both are complete at the fill
instant, not after it.

**Evidence class:** synthetic, research only; never a forward observation.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import platform
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
for _p in (APP, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import portfolio as PF  # noqa: E402  (the existing account simulator, imported unchanged)
from core.risk_manager import RiskLimits  # noqa: E402

ARTIFACT_VERSION = "of2.i4.account_comparison.v1"
SOURCE_VERSION = "of2.i4.learned_ensemble.v1"
SYNTHETIC = "SYNTHETIC"
DAY = pd.Timedelta(days=1)
THRESHOLD = 0.01                                     # predicted 20-bar forward log return above which an arm is long
STOP_ATR, ATR_DAYS = 3.0, 14
CAPITAL = 10_000.0
BLOCK_DAYS = 21
MISSING_OPEN_POLICY = "REFUSE_NEVER_DELAY"
MISSING_PREDICTION_RULE = "NO_FORECAST_FLAT"
COMBINED = "COMBINED"
OK, NO_OPEN_AFTER, MISSING_OPEN, MISSING_SIGNAL_BAR, OUTSIDE_WINDOW, SUPERSEDED = (
    "OK", "NO_OPEN_AFTER_PUBLICATION", "MISSING_OPEN", "MISSING_SIGNAL_BAR", "OUTSIDE_WINDOW", "SUPERSEDED")
REFERENCES = ("cash", "passive")
EVIDENCE = {"class": "SYNTHETIC_RESEARCH_ONLY", "data_role": SYNTHETIC, "eligible_forward_observation": False,
            "claims": "NONE AUTHORISED",
            "note": "Paper accounts simulated on generated bars from simulated forecasts. Mechanics only: not a "
                    "forward observation and not evidence of performance."}


class AccountError(ValueError):
    """A source, input, configuration or artifact this module refuses. ``code`` is stable and machine-readable."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc(ts) -> pd.Timestamp:
    try:
        t = pd.Timestamp(ts)
    except (ValueError, TypeError) as e:
        raise AccountError("BAD_TIME", f"{ts!r}: {e}") from None
    if pd.isna(t):
        raise AccountError("BAD_TIME", repr(ts))
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(t) -> Optional[str]:
    return None if t is None or pd.isna(t) else pd.Timestamp(t).tz_convert("UTC").isoformat()


def _file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return _sha(f.read().replace(b"\r\n", b"\n"))


def _counts(values) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def software() -> Dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "account_comparison_sha256": _file_sha(__file__),
            "simulator": "research/portfolio.py::simulate", "simulator_sha256": _file_sha(PF.__file__),
            "risk_manager_sha256": _file_sha(os.path.join(APP, "core", "risk_manager.py"))}


# ---------------------------------------------------------------------------------------------- the I4 source
def _bad_source(detail: str) -> AccountError:
    return AccountError("SOURCE_INVALID", detail)


def check_ensemble(source: Mapping[str, Any]) -> Dict[str, Any]:
    """Re-check an I4 artifact from its documented format and return what is carried forward. Raises
    ``SOURCE_INVALID``, ``SOURCE_INCOMPATIBLE``, ``SOURCE_NOT_SYNTHETIC`` or ``DUPLICATE_KEY``."""
    try:
        return _check_ensemble(source)
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise _bad_source(f"malformed: {type(e).__name__}: {e}") from None


def _check_ensemble(source: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(source, Mapping) or source.get("artifact") != SOURCE_VERSION:
        raise AccountError("SOURCE_INCOMPATIBLE", f"not a {SOURCE_VERSION} artifact")
    ev = source["evidence"]
    if ev.get("class") != EVIDENCE["class"] or ev.get("data_role") != SYNTHETIC \
            or ev.get("eligible_forward_observation") is not False:
        raise AccountError("SOURCE_NOT_SYNTHETIC", f"evidence {ev.get('class')!r}, role {ev.get('data_role')!r}")
    body = {k: v for k, v in source.items() if k != "sha256"}
    try:
        seal = _sha(_canonical(body))
    except (TypeError, ValueError) as e:
        raise _bad_source(f"not canonical: {e}") from None
    if source.get("sha256") != seal:
        raise _bad_source("the seal does not match the content")
    spec = source["spec"]
    if source["spec_sha256"] != _sha(_canonical(spec)):
        raise _bad_source("specification hash")
    arms = list(spec["arms"])
    columns, rows = source["forecasts"]["columns"], source["forecasts"]["rows"]
    if columns != ["fold", "symbol", "decision_time", "status"] + arms + ["combined_available_at"]:
        raise AccountError("SOURCE_INCOMPATIBLE", "forecast columns are not those of the I4 format")
    ordered = sorted((list(r) for r in rows), key=lambda r: (r[2], r[1]))
    if source["values_sha256"] != _sha(_canonical({"artifact": SOURCE_VERSION, "columns": list(columns),
                                                   "rows": ordered})):
        raise _bad_source("forecast hash")
    if any(len(r) != len(columns) for r in rows):
        raise _bad_source("a row has the wrong number of fields")
    keys = [(r[2], r[1]) for r in rows]
    if len(set(keys)) != len(keys):
        raise AccountError("DUPLICATE_KEY", "a (decision time, symbol) appears more than once in the source")
    window = {f["name"]: (_utc(f["test_start"]), _utc(f["test_end"])) for f in source["source"]["plan"]}
    folds = [p["evaluate"] for p in spec["plan"]]
    if not folds or len(set(folds)) != len(folds) or any(f not in window for f in folds):
        raise _bad_source("evaluation folds")
    for r in rows:
        fold, _, decision, status = r[:4]
        values, at = r[4:-1], r[-1]
        if fold not in folds or not window[fold][0] <= _utc(decision) < window[fold][1]:
            raise _bad_source(f"{decision} is outside fold {fold}")
        if status == COMBINED:
            if not all(isinstance(v, float) and math.isfinite(v) for v in values) or at is None \
                    or _utc(at) < _utc(decision):
                raise _bad_source(f"combined row {r[:4]}")
        elif any(v is not None for v in values) or at is not None:
            raise _bad_source(f"a row without a combined forecast carries one: {r[:4]}")
    if spec.get("target") != "fwd_ret":
        raise AccountError("SOURCE_INCOMPATIBLE", f"target {spec.get('target')!r}: the signal threshold is defined "
                                                  f"for a predicted forward return only")
    return {"artifact": SOURCE_VERSION, "sha256": source["sha256"], "spec_sha256": source["spec_sha256"],
            "values_sha256": source["values_sha256"], "method": spec.get("method"), "target": spec["target"],
            "arms": arms, "evaluation_folds": folds,
            "window": {"start": _iso(min(window[f][0] for f in folds)), "end": _iso(max(window[f][1] for f in folds))},
            "forecast_source": {k: source["source"].get(k) for k in ("artifact", "sha256", "spec_sha256",
                                                                     "values_sha256", "labels_sha256")},
            "bar_fingerprints": dict(source["source"]["feature_inputs"])}


# ---------------------------------------------------------------------------------------------- bars and calendar
def daily_frames(bars: Mapping[str, Any], fingerprints: Mapping[str, str]) -> Tuple[Dict[str, pd.DataFrame], List[pd.Timestamp]]:
    """Per-symbol frames of present bars, indexed by UTC open day, as the simulator reads them, and the shared
    calendar. ``bars``: the contract's validated bars (objects with ``symbol``, ``interval``, ``grid`` and
    ``sha256``). They must be exactly the bars the forecasts were built from."""
    if not isinstance(bars, Mapping) or not bars:
        raise AccountError("BAD_BARS", "pass the validated bars by symbol")
    if set(bars) != set(fingerprints):
        raise AccountError("BARS_MISMATCH", f"bars for {sorted(bars)}, forecasts built from {sorted(fingerprints)}")
    frames: Dict[str, pd.DataFrame] = {}
    for s in sorted(bars):
        b = bars[s]
        if not all(hasattr(b, a) for a in ("symbol", "interval", "grid", "sha256")):
            raise AccountError("BAD_BARS", f"{s}: not validated bars")
        if b.symbol != s or pd.Timedelta(b.interval) != DAY:
            raise AccountError("BAD_BARS", f"{s}: symbol {b.symbol!r}, interval {b.interval}: daily bars by symbol only")
        if b.sha256 != fingerprints[s]:
            raise AccountError("BARS_MISMATCH", f"{s}: these are not the bars the forecasts were built from "
                                                f"({b.sha256[:12]} vs {fingerprints[s][:12]})")
        g = b.grid
        idx = pd.DatetimeIndex(g.index)
        if idx.tz is None or str(idx.tz) != "UTC" or not (idx == idx.normalize()).all() \
                or not idx.is_monotonic_increasing or not idx.is_unique:
            raise AccountError("CALENDAR_MISALIGNED", f"{s}: bars are not on unique UTC midnight opens")
        frames[s] = g.loc[g["Close"].notna().to_numpy(), ["Open", "High", "Low", "Close", "Volume"]].copy()
    calendar = sorted(set().union(*[f.index for f in frames.values()]))
    return frames, calendar


def lagged_atr(bars: Mapping[str, Any]) -> Dict[str, pd.Series]:
    """Per symbol, for each day: the 14-day average true range of the bar BEFORE it, on the calendar grid (a
    window holding a missing bar gives no value). Known at that earlier bar's close."""
    out = {}
    for s in sorted(bars):
        g = bars[s].grid
        prev = g["Close"].shift(1)
        tr = pd.concat([g["High"] - g["Low"], (g["High"] - prev).abs(), (g["Low"] - prev).abs()], axis=1).max(
            axis=1, skipna=False)
        out[s] = tr.rolling(ATR_DAYS, min_periods=ATR_DAYS).mean().shift(1)
    return out


def map_publication(published, symbol_days, calendar: Sequence[pd.Timestamp], start, end) -> Dict[str, Any]:
    """The simulator day a forecast's signal carries and the open it may be filled at, or the timing refusal.
    The fill open is the first open of the shared calendar strictly after ``published``; the signal day is the
    calendar day before it. Nothing is ever delayed to a later open."""
    published = _utc(published)
    i = bisect.bisect_right(calendar, published)
    if i >= len(calendar) or i == 0:
        return {"outcome": NO_OPEN_AFTER, "signal_day": None, "fill_time": None}
    fill, signal = calendar[i], calendar[i - 1]
    if fill not in symbol_days:
        outcome = MISSING_OPEN
    elif signal not in symbol_days:
        outcome = MISSING_SIGNAL_BAR
    elif not (_utc(start) <= signal and fill < _utc(end)):
        outcome = OUTSIDE_WINDOW
    else:
        outcome = OK
    return {"outcome": outcome, "signal_day": signal, "fill_time": fill}


# ---------------------------------------------------------------------------------------------- one account
def _limits(limits: Optional[Mapping[str, Any]]) -> RiskLimits:
    base = {"risk_per_trade": 0.005, "max_position_pct": 0.10, "max_exposure_pct": 0.30, "max_open_positions": 3,
            "max_daily_loss_pct": 0.03, "max_drawdown_pct": 0.10, "min_notional": 1.0, "max_cost_to_risk": 0.25}
    if limits:
        unknown = set(limits) - set(base)
        if unknown:
            raise AccountError("BAD_LIMITS", f"unknown limits {sorted(unknown)}")
        base.update(limits)
    lim = RiskLimits(kill_switch_file="", **base)
    try:
        lim.validate()
    except ValueError as e:
        raise AccountError("BAD_LIMITS", str(e)) from None
    return lim


def _account(frames, entries, exits, atr, start, end, limits, costs, capital) -> Dict[str, Any]:
    """One arm through the existing simulator, twice: closed out at the end of the window, and left open."""
    fmt = "%Y-%m-%d %H:%M:%S"
    s, e = _utc(start).strftime(fmt), _utc(end).strftime(fmt)
    log: List[Dict[str, Any]] = []
    closed = PF.simulate(frames, entries, exits, atr, s, e, limits, costs, stop_atr=STOP_ATR, capital=capital,
                         close_at_end=True, log=log)
    opened = PF.simulate(frames, entries, exits, atr, s, e, limits, costs, stop_atr=STOP_ATR, capital=capital,
                         close_at_end=False)
    fills = {(x["pair"], x["day"]): x for x in log if x.get("stage") == "fill" and x.get("status") == "filled"}
    trades = []
    gross = fees = slippage = net = 0.0
    for t in (closed.trades.to_dict("records") if len(closed.trades) else []):
        f = fills[(t["pair"], t["entry_day"])]
        g = t["qty"] * (t["exit_raw"] - f["open_price"])
        slip = t["qty"] * (f["fill_price"] - f["open_price"]) + t["qty"] * (t["exit_raw"] - t["exit"])
        fee = f["entry_fee"] + t["exit_fee"]
        gross, fees, slippage, net = gross + g, fees + fee, slippage + slip, net + t["pnl"]
        trades.append({"symbol": t["pair"], "entry_fill_time": _iso(t["entry_day"]), "entry_open": f["open_price"],
                       "entry_fill": t["entry"], "exit_day": _iso(t["exit_day"]), "exit_raw": t["exit_raw"],
                       "exit_fill": t["exit"], "exit_reason": t["reason"], "qty": t["qty"], "stop": t["stop"],
                       "gross_pnl": g, "fees": fee, "slippage": slip, "net_pnl": t["pnl"], "bars_held": int(t["bars"])})
    eq_c, eq_o = closed.equity, opened.equity
    realised_open = float(opened.trades["pnl"].sum()) if len(opened.trades) else 0.0
    final_c = float(eq_c.iloc[-1]) if len(eq_c) else capital
    final_o = float(eq_o.iloc[-1]) if len(eq_o) else capital
    dd = float(-(eq_o / eq_o.cummax() - 1).min()) if len(eq_o) else 0.0
    return {
        "closed_out": {"final_equity": final_c, "net_pnl": final_c - capital, "gross_pnl": gross, "fees": fees,
                       "slippage": slippage, "trades": len(trades),
                       "exit_reasons": _counts(t["exit_reason"] for t in trades)},
        "open_valuation": {"final_equity": final_o, "realised_net_pnl": realised_open,
                           "unrealised_pnl_after_entry_costs": final_o - capital - realised_open,
                           "open_positions": int(opened.n_open.iloc[-1]) if len(opened.n_open) else 0,
                           "closing_costs_not_yet_paid": final_o - final_c},
        "exposure": {"mean": float(opened.exposure.mean()) if len(opened.exposure) else 0.0,
                     "max": float(opened.exposure.max()) if len(opened.exposure) else 0.0,
                     "days_in_market": int((opened.n_open > 0).sum()) if len(opened.n_open) else 0},
        "max_drawdown": dd, "halted_on": _iso(closed.halted_on),
        "simulator_decisions": {
            "signals": _counts(f"{x['status']}: {x['reason'].split(':')[0]}" for x in log if x.get("stage") == "signal"),
            "fills": _counts(f"{x['status']}: {x['reason'].split(':')[0] if x['status'] != 'filled' else 'filled'}"
                             for x in log if x.get("stage") == "fill")},
        "trades": trades,
        "equity": [[_iso(d), float(v)] for d, v in eq_o.items()],
        "equity_days": len(eq_o)}


def _paired(days: Sequence[str], a: Sequence[float], b: Sequence[float], capital: float) -> Dict[str, Any]:
    """Daily return of arm ``a`` minus arm ``b`` on the same days (marked to market, positions left open)."""
    ra = np.diff(np.asarray([capital] + list(a))) / np.asarray([capital] + list(a))[:-1]
    rb = np.diff(np.asarray([capital] + list(b))) / np.asarray([capital] + list(b))[:-1]
    d = ra - rb
    blocks = [float(d[i:i + BLOCK_DAYS].sum()) for i in range(0, len(d), BLOCK_DAYS)]
    return {"days": len(days), "mean_daily_return_difference": float(d.mean()) if len(d) else 0.0,
            "days_higher": int((d > 0).sum()), "days_lower": int((d < 0).sum()), "days_equal": int((d == 0).sum()),
            "block_days": BLOCK_DAYS, "block_sum_differences": blocks,
            "blocks_higher": sum(1 for v in blocks if v > 0), "blocks_lower": sum(1 for v in blocks if v < 0)}


# ---------------------------------------------------------------------------------------------- the run
def run(source: Mapping[str, Any], bars: Mapping[str, Any], threshold: float = THRESHOLD,
        publication_delay="0 days", capital: float = CAPITAL, costs: Optional[Mapping[str, float]] = None,
        limits: Optional[Mapping[str, Any]] = None, data_role: Optional[str] = None,
        created_utc: Optional[str] = None) -> Dict[str, Any]:
    """Every arm of an I4 artifact as a paper account on the same window, bars, capital, costs and limits.
    Returns a sealed, JSON-serialisable artifact. ``data_role`` must be stated and must be ``SYNTHETIC``."""
    if data_role != SYNTHETIC:
        raise AccountError("DATA_ROLE_NOT_AUTHORISED", f"{data_role!r}: this batch runs on synthetic forecasts and "
                                                       f"bars only; state data_role={SYNTHETIC!r}")
    src = check_ensemble(source)
    try:
        delay = pd.Timedelta(publication_delay)
    except (ValueError, TypeError) as e:
        raise AccountError("BAD_PUBLICATION", f"{publication_delay!r}: {e}") from None
    if pd.isna(delay) or delay < pd.Timedelta(0):
        raise AccountError("BAD_PUBLICATION", f"{publication_delay!r}: a forecast is never published before its decision")
    if not (isinstance(threshold, (int, float)) and math.isfinite(threshold)) or not (
            isinstance(capital, (int, float)) and math.isfinite(capital) and capital > 0):
        raise AccountError("BAD_CONFIG", "threshold and capital must be finite numbers, capital positive")
    cost = {"fee": 0.002, "slip": 0.0005, "stop_slip": 0.002}
    if costs:
        if set(costs) - set(cost) or any(not (isinstance(v, (int, float)) and 0 <= v < 0.1) for v in costs.values()):
            raise AccountError("BAD_COSTS", "costs are fee, slip and stop_slip, each a rate in [0, 0.1)")
        cost.update(costs)
    lim = _limits(limits)
    frames, calendar = daily_frames(bars, src["bar_fingerprints"])
    atr = lagged_atr(bars)
    start, end = _utc(src["window"]["start"]), _utc(src["window"]["end"])
    days_of = {s: set(f.index) for s, f in frames.items()}
    sim_days = [d for d in calendar if start <= d < end]
    if not sim_days:
        raise AccountError("NO_DAYS", "the bars hold no day of the evaluation window")
    forecast_arms = [a for a in src["arms"] if a != "train_mean"]
    arm_col = {a: 4 + src["arms"].index(a) for a in forecast_arms}

    # ---- every source row: publication, the day its signal carries, the open it may reach (the same for all arms)
    timing, slot = [], {}
    for r in sorted(source["forecasts"]["rows"], key=lambda x: (x[2], x[1])):
        symbol, decision, status, at = r[1], r[2], r[3], r[-1]
        if symbol not in frames:
            raise AccountError("BARS_MISMATCH", f"no bars for {symbol}")
        if status != COMBINED:
            timing.append([symbol, decision, None, None, None, f"NO_FORECAST:{status}"])
            continue
        published = _utc(at) + delay
        if published < _utc(decision):
            raise AccountError("BAD_PUBLICATION", f"{symbol} {decision}: published before its decision")
        m = map_publication(published, days_of[symbol], calendar, start, end)
        timing.append([symbol, decision, _iso(published), _iso(m["signal_day"]), _iso(m["fill_time"]), m["outcome"]])
        if m["outcome"] == OK:
            key = (symbol, m["signal_day"])
            if key in slot:                                        # two forecasts reach the same open (a calendar gap)
                _, earlier, _, index = slot[key]
                if not earlier < published:
                    raise AccountError("SIGNAL_COLLISION", f"{symbol}: two forecasts published together map to "
                                                           f"{_iso(m['signal_day'])}")
                timing[index][5] = SUPERSEDED                      # the later publication is the one used
            slot[key] = (r, published, m["fill_time"], len(timing) - 1)

    def signals(arm: Optional[str], always: Optional[bool]):
        entries, exits = {}, {}
        for s, f in frames.items():
            idx = f.index[(f.index >= start) & (f.index < end)]
            if always is not None:
                want = pd.Series(always, index=idx, dtype=bool)
            else:
                want = pd.Series([(s, d) in slot and slot[(s, d)][0][arm_col[arm]] > threshold for d in idx],
                                 index=idx, dtype=bool)
            entries[s], exits[s] = want, ~want
        return entries, exits

    pf_costs = PF.Costs(**cost)
    arms: Dict[str, Any] = {}
    for arm in forecast_arms + list(REFERENCES):
        en, ex = signals(arm, None) if arm in forecast_arms else signals(None, arm == "passive")
        acct = _account(frames, en, ex, atr, start, end, lim, pf_costs, float(capital))
        acct["kind"] = "forecast" if arm in forecast_arms else "reference"
        acct["long_signal_days"] = int(sum(int(v.sum()) for v in en.values()))
        if arm in forecast_arms:                                   # every fill strictly after its forecast's publication
            audit = []
            for t in acct["trades"]:
                fill = _utc(t["entry_fill_time"])
                i = bisect.bisect_left(calendar, fill)
                signal_day = calendar[i - 1]
                row, published, mapped_fill, _ = slot[(t["symbol"], signal_day)]
                if not (published < fill) or mapped_fill != fill:
                    raise AccountError("LOOKAHEAD", f"{arm}: {t['symbol']} filled at {_iso(fill)}, forecast published "
                                                    f"{_iso(published)}")
                audit.append({"symbol": t["symbol"], "decision_time": row[2], "published": _iso(published),
                              "signal_day": _iso(signal_day), "fill_time": _iso(fill),
                              "publication_to_fill": str(fill - published)})
            acct["fill_timing"] = audit
        arms[arm] = acct
    day_list = [_iso(d) for d in sim_days]
    for name, acct in arms.items():
        if [x[0] for x in acct["equity"]] != day_list:
            raise AccountError("INTERNAL_INCONSISTENCY", f"{name}: the account does not cover the common days")
    eq = {name: [x[1] for x in acct["equity"]] for name, acct in arms.items()}
    paired = {other: _paired(day_list, eq["learned"], eq[other], float(capital)) for other in arms if other != "learned"}
    for other in paired:
        paired[other]["closed_out_net_pnl_difference"] = (arms["learned"]["closed_out"]["net_pnl"]
                                                         - arms[other]["closed_out"]["net_pnl"])
        paired[other]["open_valuation_equity_difference"] = (arms["learned"]["open_valuation"]["final_equity"]
                                                            - arms[other]["open_valuation"]["final_equity"])
    spec = {"artifact": ARTIFACT_VERSION, "source_artifact": SOURCE_VERSION, "source_spec_sha256": src["spec_sha256"],
            "arms": forecast_arms + list(REFERENCES),
            "signal": {"unit": "predicted_fwd_ret", "rule": "long when the arm's forecast is above the threshold, "
                       "otherwise flat", "threshold": float(threshold), "missing_prediction": MISSING_PREDICTION_RULE},
            "publication": {"rule": "combined_available_at + publication_delay", "delay": str(delay),
                            "eligible_fill": "first open of the shared calendar strictly after publication",
                            "missing_open_policy": MISSING_OPEN_POLICY},
            "simulator": "research/portfolio.py::simulate", "capital": float(capital), "costs": cost,
            "limits": {k: getattr(lim, k) for k in ("risk_per_trade", "max_position_pct", "max_exposure_pct",
                                                    "max_open_positions", "max_daily_loss_pct", "max_drawdown_pct",
                                                    "min_notional", "max_cost_to_risk")},
            "stop": {"atr_multiple": STOP_ATR, "atr_days": ATR_DAYS, "atr_as_of": "the bar before the signal day"},
            "window": src["window"], "block_days": BLOCK_DAYS,
            "references": {"cash": "no signal ever", "passive": "long signal every day in every symbol, through the "
                                                               "same simulator and limits"}}
    coverage = {"source_rows": len(timing), "timing": _counts(t[5] for t in timing),
                "signals_routed": len(slot), "days": len(sim_days), "symbols": sorted(frames),
                "bar_days_in_window": {s: int(((f.index >= start) & (f.index < end)).sum()) for s, f in frames.items()}}
    body = {"artifact": ARTIFACT_VERSION, "evidence": dict(EVIDENCE), "spec": spec, "spec_sha256": _sha(_canonical(spec)),
            "source": src, "software": software(), "coverage": coverage,
            "timing": {"columns": ["symbol", "decision_time", "published", "signal_day", "fill_time", "outcome"],
                       "rows": timing},
            "arms": arms, "paired_learned_minus": paired,
            "note": "Descriptive only. Daily account returns are dependent and the window is short; no test is "
                    "applied and no claim is made.",
            "run": {"created_utc": created_utc}}
    body["results_sha256"] = _sha(_canonical({"timing": body["timing"], "arms": arms, "paired": paired}))
    return {**body, "sha256": _sha(_canonical(body))}


# ---------------------------------------------------------------------------------------------- verification
def _bad(detail: str) -> AccountError:
    return AccountError("ARTIFACT_INVALID", detail)


def verify(artifact: Mapping[str, Any]) -> Dict[str, Any]:
    """Re-check what an account-comparison artifact records about itself. Raises ``ARTIFACT_INVALID``."""
    try:
        return _verify(artifact)
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise _bad(f"malformed: {type(e).__name__}: {e}") from None


def _verify(artifact: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(artifact, Mapping) or artifact.get("artifact") != ARTIFACT_VERSION:
        raise _bad(f"not a {ARTIFACT_VERSION} artifact")
    body = {k: v for k, v in artifact.items() if k != "sha256"}
    try:
        seal = _sha(_canonical(body))
    except (TypeError, ValueError) as e:
        raise _bad(f"not canonical: {e}") from None
    if artifact.get("sha256") != seal:
        raise _bad("the seal does not match the content")
    if artifact["evidence"] != EVIDENCE:
        raise _bad("evidence class altered")
    spec, arms = artifact["spec"], artifact["arms"]
    if artifact["spec_sha256"] != _sha(_canonical(spec)) or spec["source_spec_sha256"] != artifact["source"]["spec_sha256"]:
        raise _bad("specification")
    if artifact["results_sha256"] != _sha(_canonical({"timing": artifact["timing"], "arms": arms,
                                                      "paired": artifact["paired_learned_minus"]})):
        raise _bad("results hash")
    if sorted(arms) != sorted(spec["arms"]) or "learned" not in arms \
            or spec["publication"]["missing_open_policy"] != MISSING_OPEN_POLICY \
            or spec["signal"]["missing_prediction"] != MISSING_PREDICTION_RULE:
        raise _bad("arms or declared rules")
    capital = spec["capital"]
    days = None
    for name, a in arms.items():
        mine = [x[0] for x in a["equity"]]
        if days is None:
            days = mine
        if mine != days or a["equity_days"] != len(mine):
            raise _bad(f"{name}: the arms do not cover the same days")
        c = a["closed_out"]
        tol = 1e-6 * max(1.0, capital)
        if abs(c["net_pnl"] - (c["gross_pnl"] - c["fees"] - c["slippage"])) > tol \
                or abs(c["final_equity"] - capital - c["net_pnl"]) > tol \
                or abs(math.fsum(t["net_pnl"] for t in a["trades"]) - c["net_pnl"]) > tol:
            raise _bad(f"{name}: net P&L is not gross minus fees and slippage")
        for t in a.get("fill_timing", []):
            if not _utc(t["published"]) < _utc(t["fill_time"]) or not _utc(t["decision_time"]) <= _utc(t["published"]):
                raise _bad(f"{name}: a fill at or before its forecast's publication")
        if a["kind"] == "forecast" and len(a.get("fill_timing", [])) != len(a["trades"]):
            raise _bad(f"{name}: a fill without a recorded forecast")
    cash = arms["cash"]
    if cash["trades"] or abs(cash["closed_out"]["final_equity"] - capital) > 0:
        raise _bad("the cash reference traded")
    for t in artifact["timing"]["rows"]:
        if t[5] == OK and not (_utc(t[2]) < _utc(t[4]) and _utc(t[3]) < _utc(t[4]) and _utc(t[1]) <= _utc(t[2])):
            raise _bad(f"timing row {t}")
    return {"artifact": ARTIFACT_VERSION, "sha256": artifact["sha256"], "spec_sha256": artifact["spec_sha256"],
            "results_sha256": artifact["results_sha256"], "source_sha256": artifact["source"]["sha256"],
            "arms": list(spec["arms"]), "days": len(days or [])}


def replay(artifact: Mapping[str, Any], source: Mapping[str, Any], bars: Mapping[str, Any]) -> Dict[str, Any]:
    """Recompute an artifact from its I4 source and bars with the recorded configuration; require the same result."""
    verify(artifact)
    spec = artifact["spec"]
    again = run(source, bars, threshold=spec["signal"]["threshold"], publication_delay=spec["publication"]["delay"],
                capital=spec["capital"], costs=spec["costs"], limits=spec["limits"], data_role=SYNTHETIC)
    if again["spec_sha256"] != artifact["spec_sha256"]:
        raise AccountError("SPEC_MISMATCH", "the source's specification or the configuration differs")
    if again["source"]["sha256"] != artifact["source"]["sha256"]:
        raise AccountError("SOURCE_MISMATCH", "not the I4 artifact this comparison was made from")
    if again["results_sha256"] != artifact["results_sha256"]:
        raise AccountError("NOT_REPRODUCED", "timing, fills or accounts differ")
    return {"reproduced": True, "results_sha256": again["results_sha256"],
            "software_identical": again["software"] == artifact["software"]}


def to_bytes(artifact: Mapping[str, Any]) -> bytes:
    verify(artifact)
    return _canonical(artifact) + b"\n"
