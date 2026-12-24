"""I4 account comparison: publication-to-fill mapping, the existing simulator, common costs, matched arms.

Offline and synthetic only. Bars, I3 forecasts and I4 combiners come from the seeded worlds and tested code of
``tests/test_fold_forecast.py`` and ``tests/test_learned_ensemble.py``. Where a test needs known signals it sets the
arm values inside a genuine I4 artifact and re-seals it; the bars are never edited apart from their forecasts.
"""
import ast
import copy
import functools
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import account_comparison as AC  # noqa: E402
import fold_forecast as FF  # noqa: E402
import learned_ensemble as LE  # noqa: E402
import portfolio as PF  # noqa: E402
import test_fold_forecast as T  # noqa: E402
import test_learned_ensemble as TL  # noqa: E402

DAY = pd.Timedelta(days=1)
RIDGE, LOGIT = TL.RIDGE, TL.LOGIT
FORECAST_ARMS = ["learned", "constituent:" + RIDGE, "constituent:" + LOGIT, "static"]
ARMS = FORECAST_ARMS + ["cash", "passive"]


def utc(s):
    return pd.Timestamp(s, tz="UTC")


@functools.lru_cache(maxsize=None)
def base_bars():
    return T.bars(T.base_raw())


@functools.lru_cache(maxsize=None)
def base_i4():
    return TL.combine()                               # the combiner on I3 forecasts of seeded random walks (read only)


@functools.lru_cache(maxsize=None)
def base_run():
    return AC.run(base_i4(), base_bars(), data_role=AC.SYNTHETIC)


def with_signals(fn, i4=None):
    """A re-sealed copy of an I4 artifact whose arm forecasts are ``fn(symbol, decision_time) -> value or
    {arm: value}`` on every combined row. Bars, folds and statuses are untouched."""
    a = copy.deepcopy(i4 or base_i4())
    cols = a["forecasts"]["columns"]
    for r in a["forecasts"]["rows"]:
        if r[3] == LE.COMBINED:
            v = fn(r[1], r[2])
            for arm in FORECAST_ARMS:
                r[cols.index(arm)] = float(v[arm] if isinstance(v, dict) else v)
    return TL.reseal4(a)


def informative_probability(seed=0):
    """A planted I3 source: the probability forecast knows the coming 20-bar return of the bars (plus noise), the
    return forecast is pure noise in return units. A fixed half-and-half mix is swamped by the noise."""
    def plant(a):
        r = np.random.default_rng(seed)
        truth = {(x[2], x[1]): x[5] for x in a["evaluation_labels"]["rows"] if x[0] == RIDGE}
        draw = {k: r.normal(size=2) for k in sorted({(x[4], x[3]) for x in a["forecasts"]["rows"]})}
        for row in a["forecasts"]["rows"]:
            if row[5] == FF.FORECAST:
                k = (row[4], row[3])
                n1, n2 = draw[k]
                y = truth[k]
                row[6] = float(0.09 * n1) if row[0] == RIDGE else float(
                    1 / (1 + math.exp(-1.5 * ((0.0 if y is None else y / 0.09) + 0.5 * n2))))
    return TL.edited(plant)


def world(raw, **kw):
    """Bars, I3 forecasts and the I4 combiner of a seeded world, end to end."""
    return T.bars(raw), LE.run(T.forecast(raw, **kw), TL.PLAN, data_role=LE.SYNTHETIC)


def run(i4=None, bars=None, **kw):
    return AC.run(base_i4() if i4 is None else i4, base_bars() if bars is None else bars,
                  data_role=AC.SYNTHETIC, **kw)


def entered(trades, before, inclusive=False):
    """What was fixed when each order was filled, for the orders filled before a time, in fill order."""
    key = ("symbol", "entry_fill_time", "entry_open", "entry_fill", "qty", "stop")
    cut = utc(before)
    rows = [{k: t[k] for k in key} for t in trades
            if utc(t["entry_fill_time"]) < cut or (inclusive and utc(t["entry_fill_time"]) == cut)]
    return sorted(rows, key=lambda t: (t["entry_fill_time"], t["symbol"]))


def reseal(a):
    a["spec_sha256"] = AC._sha(AC._canonical(a["spec"]))
    a["results_sha256"] = AC._sha(AC._canonical({"timing": a["timing"], "arms": a["arms"],
                                                 "paired": a["paired_learned_minus"]}))
    a["sha256"] = AC._sha(AC._canonical({k: v for k, v in a.items() if k != "sha256"}))
    return a


def refused(code, fn, *args, **kw):
    with pytest.raises(AC.AccountError) as e:
        fn(*args, **kw)
    assert e.value.code == code, (e.value.code, e.value.detail)
    return e.value


def bar(bars, symbol, day):
    return bars[symbol].grid.loc[utc(day)]


def only(symbol, first, last, value=0.05, other=-0.05):
    """Long forecasts for one symbol on decisions ``first .. last`` (inclusive), flat everywhere else."""
    a, b = utc(first).isoformat(), utc(last).isoformat()
    return lambda s, t: value if s == symbol and a <= t <= b else other


# ------------------------------------------------------------------------- publication -> fill
def test_an_order_is_eligible_only_at_an_open_strictly_after_publication():
    cal = [utc("2024-01-01") + i * DAY for i in range(10)]            # opens of 1 .. 10 January
    days = set(cal)
    start, end = "2024-01-01", "2024-01-11"

    def m(published, symbol_days=days, calendar=cal):
        r = AC.map_publication(published, symbol_days, calendar, start, end)
        return r["outcome"], r["signal_day"], r["fill_time"]
    # a forecast decided at the close of the 3 January bar is published at 4 January 00:00, the instant the next
    # bar opens. That open is not strictly after publication: the first eligible open is 5 January
    assert m("2024-01-04") == (AC.OK, utc("2024-01-04"), utc("2024-01-05"))
    assert m("2024-01-03T23:59:59.999999999") == (AC.OK, utc("2024-01-03"), utc("2024-01-04"))   # one instant earlier
    assert m("2024-01-04T00:00:00.000000001") == (AC.OK, utc("2024-01-04"), utc("2024-01-05"))
    assert m("2024-01-04T06:00:00") == (AC.OK, utc("2024-01-04"), utc("2024-01-05"))            # published late
    assert m("2024-01-05") == (AC.OK, utc("2024-01-05"), utc("2024-01-06"))                     # a whole day late
    assert m("2024-01-04T11:00:00+11:00") == m("2024-01-04")          # any zone is read on the shared UTC calendar
    # the symbol has no bar at the first eligible open: refused, and never moved to a later open
    no_5th = days - {utc("2024-01-05")}
    assert m("2024-01-04", no_5th) == (AC.MISSING_OPEN, utc("2024-01-04"), utc("2024-01-05"))
    # the symbol has no bar on the signal day: the simulator cannot take a decision there
    assert m("2024-01-05", no_5th) == (AC.MISSING_SIGNAL_BAR, utc("2024-01-05"), utc("2024-01-06"))
    # no symbol has a bar on 5 January: the shared calendar has no open then, and the next one is 6 January
    gap = [d for d in cal if d != utc("2024-01-05")]
    assert m("2024-01-04", set(gap), gap) == (AC.OK, utc("2024-01-04"), utc("2024-01-06"))
    # nothing after the last open, nothing before the first
    assert m("2024-01-10")[0] == AC.NO_OPEN_AFTER and m("2024-02-01") == (AC.NO_OPEN_AFTER, None, None)
    assert m("2023-12-25")[0] == AC.NO_OPEN_AFTER
    # a fill, or its signal day, outside the evaluation window
    r = AC.map_publication("2024-01-04", days, cal, "2024-01-05", "2024-01-11")
    assert r["outcome"] == AC.OUTSIDE_WINDOW
    assert AC.map_publication("2024-01-09", days, cal, start, "2024-01-10")["outcome"] == AC.OUTSIDE_WINDOW
    assert (AC.MISSING_OPEN_POLICY, AC.MISSING_PREDICTION_RULE) == ("REFUSE_NEVER_DELAY", "NO_FORECAST_FLAT")


def test_the_simulator_fills_at_the_mapped_open_with_the_known_prices():
    bars = base_bars()
    a = run(with_signals(only("BTCUSDT", "2023-08-01", "2023-08-10")))
    assert [len(a["arms"][arm]["trades"]) for arm in ARMS[:5]] == [1, 1, 1, 1, 0]      # the same signal, the same trade
    t = a["arms"]["learned"]["trades"][0]
    timing = a["arms"]["learned"]["fill_timing"][0]
    # decided at the close of the 31 July bar = 1 August 00:00 = the open of the 1 August bar: NOT filled there.
    # The signal is dated 1 August and the simulator fills it at the next open, 2 August
    assert timing == {"symbol": "BTCUSDT", "decision_time": "2023-08-01T00:00:00+00:00",
                      "published": "2023-08-01T00:00:00+00:00", "signal_day": "2023-08-01T00:00:00+00:00",
                      "fill_time": "2023-08-02T00:00:00+00:00", "publication_to_fill": "1 days 00:00:00"}
    assert t["entry_fill_time"] == "2023-08-02T00:00:00+00:00"
    assert t["entry_open"] == bar(bars, "BTCUSDT", "2023-08-02").Open != bar(bars, "BTCUSDT", "2023-08-01").Open
    assert t["entry_fill"] == pytest.approx(t["entry_open"] * 1.0005, rel=1e-12)       # the simulator's slippage
    # the stop: 3 x the 14-day average true range as of the bar BEFORE the signal day (31 July)
    g = bars["BTCUSDT"].grid
    prev = g.Close.shift(1)
    tr = pd.concat([g.High - g.Low, (g.High - prev).abs(), (g.Low - prev).abs()], axis=1).max(axis=1)
    atr_31_july = tr.loc[utc("2023-07-18"):utc("2023-07-31")].mean()
    assert len(tr.loc[utc("2023-07-18"):utc("2023-07-31")]) == 14
    assert AC.lagged_atr(bars)["BTCUSDT"][utc("2023-08-01")] == pytest.approx(atr_31_july, rel=1e-12)
    assert t["stop"] == pytest.approx(t["entry_fill"] - 3 * atr_31_july, rel=1e-12)
    # the last long decision is 10 August; the 11 August decision is flat, dated 11 August, sold at the 12 August open
    held = g.loc[utc("2023-08-02"):utc("2023-08-11")]
    if (held.Low > t["stop"]).all():
        assert t["exit_reason"] == "signal_exit" and t["exit_day"] == "2023-08-12T00:00:00+00:00"
        assert t["exit_raw"] == bar(bars, "BTCUSDT", "2023-08-12").Open and t["bars_held"] == 10
        assert t["exit_fill"] == pytest.approx(t["exit_raw"] * (1 - 0.0005), rel=1e-12)
    else:
        assert t["exit_reason"] == "stop_loss" and utc(t["exit_day"]) <= utc("2023-08-11")
    # sizing is the simulator's own: 0.5% of equity at risk, capped at 10% of equity
    assert t["qty"] * t["entry_fill"] <= 0.10 * 10_000 * (1 + 1e-9)
    assert a["arms"]["learned"]["simulator_decisions"] == {"signals": {"accepted: queued for next open": 1},
                                                           "fills": {"filled: filled": 1}}
    assert a["arms"]["cash"]["trades"] == [] and a["arms"]["cash"]["closed_out"]["final_equity"] == 10_000.0


def test_no_fill_shares_its_timestamp_with_publication_and_late_publication_moves_the_fill():
    a = base_run()
    seen = 0
    for arm in FORECAST_ARMS:
        for f in a["arms"][arm]["fill_timing"]:
            published, fill = utc(f["published"]), utc(f["fill_time"])
            assert utc(f["decision_time"]) == published < fill and fill - published == DAY
            assert utc(f["signal_day"]) == utc(f["decision_time"]) == fill - DAY
            seen += 1
    assert seen > 100
    ok = [t for t in a["timing"]["rows"] if t[5] == AC.OK]
    assert len(ok) == 1051 and all(utc(t[4]) - utc(t[2]) == DAY for t in ok)           # never the coincident open
    one = with_signals(only("BTCUSDT", "2023-08-01", "2023-08-10"))
    bars = base_bars()
    zero = run(one)
    for delay, fill_day, gap in (("6 hours", "2023-08-02", "0 days 18:00:00"),
                                 ("23:59:59.999999", "2023-08-02", "0 days 00:00:00.000001"),
                                 ("1 days", "2023-08-03", "1 days 00:00:00"),      # published exactly at an open
                                 ("1 days 00:00:00.000001", "2023-08-03", "0 days 23:59:59.999999"),
                                 ("2 days 12:00:00", "2023-08-04", "0 days 12:00:00")):
        late = run(one, publication_delay=delay)
        f = late["arms"]["learned"]["fill_timing"][0]
        t = late["arms"]["learned"]["trades"][0]
        assert f["fill_time"] == utc(fill_day).isoformat() == t["entry_fill_time"] and f["publication_to_fill"] == gap
        assert utc(f["published"]) == utc("2023-08-01") + pd.Timedelta(delay) < utc(f["fill_time"])
        assert t["entry_open"] == bar(bars, "BTCUSDT", fill_day).Open
        assert late["spec"]["publication"]["delay"] == str(pd.Timedelta(delay))
        assert (late["spec_sha256"] == zero["spec_sha256"]) is False
    assert run(one, publication_delay="6 hours")["arms"]["learned"]["trades"] == zero["arms"]["learned"]["trades"]
    for bad in ("-1 hours", "-1 ns", "not a time", None):
        refused("BAD_PUBLICATION", run, one, publication_delay=bad)


def test_a_missing_open_refuses_the_order_and_never_delays_it():
    raw = T.base_raw()
    raw["XRPUSDT"] = raw["XRPUSDT"][T.opens(raw["XRPUSDT"]) != utc("2023-09-10")].reset_index(drop=True)
    bars, i4 = world(raw, defs=T.SYMBOL_DEFS)
    assert utc("2023-09-10") in bars["XRPUSDT"].missing

    def xrp(first, last):
        return run(with_signals(only("XRPUSDT", first, last), i4), bars)
    # decided 9 September 00:00: the first eligible open is 10 September, where XRP has no bar
    a = xrp("2023-09-09", "2023-09-09")
    row = next(t for t in a["timing"]["rows"] if t[:2] == ["XRPUSDT", "2023-09-09T00:00:00+00:00"])
    assert row[2:] == ["2023-09-09T00:00:00+00:00", "2023-09-09T00:00:00+00:00", "2023-09-10T00:00:00+00:00",
                       AC.MISSING_OPEN]
    assert a["arms"]["learned"]["trades"] == [] and a["arms"]["learned"]["long_signal_days"] == 0
    assert a["arms"]["learned"]["simulator_decisions"] == {"signals": {}, "fills": {}}   # nothing reached the simulator
    # decided 10 September 00:00: its signal day is 10 September, which XRP does not have
    b = xrp("2023-09-10", "2023-09-10")
    row = next(t for t in b["timing"]["rows"] if t[:2] == ["XRPUSDT", "2023-09-10T00:00:00+00:00"])
    assert row[5] == AC.MISSING_SIGNAL_BAR and b["arms"]["learned"]["trades"] == []
    assert a["coverage"]["timing"][AC.MISSING_OPEN] == 1 and a["coverage"]["timing"][AC.MISSING_SIGNAL_BAR] == 1
    # control: one day earlier the open exists, and the order is filled there
    c = xrp("2023-09-08", "2023-09-08")
    t = c["arms"]["learned"]["trades"][0]
    assert t["entry_fill_time"] == "2023-09-09T00:00:00+00:00" and t["entry_open"] == bar(bars, "XRPUSDT", "2023-09-09").Open
    # the other symbols trade through that day as usual: the calendar is shared, the gap is XRP's alone
    d = run(with_signals(only("BTCUSDT", "2023-09-09", "2023-09-09"), i4), bars)
    assert d["arms"]["learned"]["trades"][0]["entry_fill_time"] == "2023-09-10T00:00:00+00:00"
    assert a["coverage"]["bar_days_in_window"]["XRPUSDT"] == a["coverage"]["bar_days_in_window"]["BTCUSDT"] - 1
    # after the gap XRP has no forecast for a while (its windows hold the missing bar): flat, by the declared rule
    assert any(t[5].startswith("NO_FORECAST:") and t[0] == "XRPUSDT" and t[1] > "2023-09-10" for t in a["timing"]["rows"])


def test_a_day_without_any_bar_is_not_on_the_shared_calendar():
    raw = {s: df[T.opens(df) != utc("2023-10-05")].reset_index(drop=True) for s, df in T.base_raw().items()}
    bars, i4 = world(raw, defs=T.SYMBOL_DEFS)
    # nobody has a 5 October bar, so the calendar's next open after 4 October is 6 October. Two forecasts reach
    # it: the one published 4 October 00:00 and the one published 5 October 00:00 (the close of the 4 October bar).
    # The later one is used; the earlier one is superseded
    a = run(with_signals(only("BTCUSDT", "2023-10-04", "2023-10-05"), i4), bars)
    f = a["arms"]["learned"]["fill_timing"][0]
    assert f == {"symbol": "BTCUSDT", "decision_time": "2023-10-05T00:00:00+00:00",
                 "published": "2023-10-05T00:00:00+00:00", "signal_day": "2023-10-04T00:00:00+00:00",
                 "fill_time": "2023-10-06T00:00:00+00:00", "publication_to_fill": "1 days 00:00:00"}
    assert a["arms"]["learned"]["trades"][0]["entry_open"] == bar(bars, "BTCUSDT", "2023-10-06").Open
    old = next(t for t in a["timing"]["rows"] if t[:2] == ["BTCUSDT", "2023-10-04T00:00:00+00:00"])
    assert old[2:] == ["2023-10-04T00:00:00+00:00", "2023-10-04T00:00:00+00:00", "2023-10-06T00:00:00+00:00",
                       AC.SUPERSEDED]
    assert a["coverage"]["timing"][AC.SUPERSEDED] == 3                 # one per symbol
    # a long forecast that a newer flat one supersedes before the open places no order
    b = run(with_signals(only("BTCUSDT", "2023-10-04", "2023-10-04"), i4), bars)
    assert b["arms"]["learned"]["trades"] == [] and b["arms"]["learned"]["long_signal_days"] == 0
    assert a["coverage"]["days"] == base_run()["coverage"]["days"] - 1
    assert all(len(x["equity"]) == a["coverage"]["days"] for x in a["arms"].values())


# ------------------------------------------------------------------------- causality
def test_no_order_stop_or_fill_depends_on_a_later_observation():
    raw = T.base_raw()
    cut = "2023-11-01"

    def plan(s, t):                                                    # the same fixed signals in every world
        if s == "BTCUSDT" and "2023-10-25" <= t[:10] <= "2023-11-05":   # flat, then long from the 31 October decision:
            return 0.05 if t[:10] >= "2023-10-31" else -0.05           # an order filled exactly at the 1 November open
        n = int(utc(t).value // 86_400_000_000_000)
        return 0.05 if (n // 9 + len(s)) % 2 == 0 else -0.05

    def account(world_raw):
        bars, i4 = world(world_raw)
        return bars, run(with_signals(plan, i4), bars)
    bars, a = account(raw)
    # every bar from 1 November on is different (all prices scaled at random)
    _, b = account({s: T.scaled_from(df, cut, seed=31) for s, df in raw.items()})
    assert a["source"]["bar_fingerprints"] != b["source"]["bar_fingerprints"]
    for arm in ARMS:
        ta, tb = a["arms"][arm]["trades"], b["arms"][arm]["trades"]
        done_a = [t for t in ta if utc(t["exit_day"]) < utc(cut)]
        done_b = [t for t in tb if utc(t["exit_day"]) < utc(cut)]
        assert done_a == done_b and (len(done_a) > 3 or arm == "cash")     # closed before the change: identical
        assert entered(ta, cut) == entered(tb, cut)                    # entered before it: same fill, size and stop
        ea = [x for x in a["arms"][arm]["equity"] if utc(x[0]) < utc(cut)]
        eb = [x for x in b["arms"][arm]["equity"] if utc(x[0]) < utc(cut)]
        assert ea == eb and len(ea) == 123
    assert a["arms"]["learned"]["trades"] != b["arms"]["learned"]["trades"]             # control: later trades differ

    # only what happens after the 1 November open changes (High, Low, Close and volume of that bar and all later
    # bars): an order filled at that open is the same order, with the same size and the same stop
    def after_open(df):
        out = df.copy()
        late = (T.opens(out) >= utc(cut)).to_numpy()
        k = np.random.default_rng(7).uniform(0.02, 0.2, int(late.sum()))
        out.loc[late, "High"] = np.maximum(out.loc[late, "Open"], out.loc[late, "Close"]).to_numpy() * (1 + k)
        out.loc[late, "Low"] = np.minimum(out.loc[late, "Open"], out.loc[late, "Close"]).to_numpy() * (1 - k)
        out.loc[late, "Volume"] = out.loc[late, "Volume"].to_numpy() * 3
        return out
    _, c = account({s: after_open(df) for s, df in raw.items()})
    at_a = entered(a["arms"]["learned"]["trades"], cut, inclusive=True)
    at_c = entered(c["arms"]["learned"]["trades"], cut, inclusive=True)
    assert at_a == at_c and any(t["entry_fill_time"] == utc(cut).isoformat() for t in at_a)
    # the module checks every fill itself; a fill at or before its publication is an error, not a result
    assert all(utc(f["published"]) < utc(f["fill_time"]) for arm in FORECAST_ARMS for f in a["arms"][arm]["fill_timing"])


# ------------------------------------------------------------------------- matched arms
def test_every_arm_runs_on_the_same_window_days_capital_costs_and_limits():
    a = base_run()
    spec = a["spec"]
    assert list(a["arms"]) == spec["arms"] == ARMS and "train_mean" not in a["arms"]
    assert spec["simulator"] == "research/portfolio.py::simulate" and spec["capital"] == 10_000.0
    assert spec["costs"] == {"fee": 0.002, "slip": 0.0005, "stop_slip": 0.002} == dict(PF.Costs().__dict__)
    assert spec["limits"] == {"risk_per_trade": 0.005, "max_position_pct": 0.10, "max_exposure_pct": 0.30,
                              "max_open_positions": 3, "max_daily_loss_pct": 0.03, "max_drawdown_pct": 0.10,
                              "min_notional": 1.0, "max_cost_to_risk": 0.25}
    assert spec["signal"] == {"unit": "predicted_fwd_ret", "rule": spec["signal"]["rule"], "threshold": 0.01,
                              "missing_prediction": "NO_FORECAST_FLAT"}
    assert spec["publication"]["missing_open_policy"] == "REFUSE_NEVER_DELAY" and spec["publication"]["delay"] == "0 days 00:00:00"
    assert spec["stop"] == {"atr_multiple": 3.0, "atr_days": 14, "atr_as_of": "the bar before the signal day"}
    assert spec["window"] == {"start": "2023-07-01T00:00:00+00:00", "end": "2024-07-01T00:00:00+00:00"}
    days = [x[0] for x in a["arms"]["learned"]["equity"]]
    assert days[0] == "2023-07-01T00:00:00+00:00" and days[-1] == "2024-06-18T00:00:00+00:00" and len(days) == 354
    for name, arm in a["arms"].items():
        assert [x[0] for x in arm["equity"]] == days, name            # identical days: no arm's history is shorter
        assert arm["exposure"]["max"] <= 0.30 + 1e-9 and arm["kind"] == ("reference" if name in ("cash", "passive")
                                                                        else "forecast")
        assert max(t["qty"] * t["entry_fill"] for t in arm["trades"]) <= 1_100 if arm["trades"] else True
    assert all(x[1] == 10_000.0 for x in a["arms"]["cash"]["equity"]) and a["arms"]["cash"]["long_signal_days"] == 0
    assert a["arms"]["passive"]["long_signal_days"] == 3 * 354 and a["arms"]["passive"]["closed_out"]["trades"] > 3
    # the source observations are the same for every arm: one timing table, and the bars the forecasts came from
    cov = a["coverage"]
    assert cov["source_rows"] == 1065 and cov["signals_routed"] == 1051 and cov["days"] == 354
    assert cov["timing"] == {"NO_FORECAST:CONSTITUENT_MISSING:ridge_fwd_ret:FEATURE_INCOMPLETE": 8,
                             AC.NO_OPEN_AFTER: 6, AC.OK: 1051}
    assert a["source"]["bar_fingerprints"] == {s: b.sha256 for s, b in base_bars().items()}
    assert a["source"]["sha256"] == base_i4()["sha256"] and a["source"]["forecast_source"]["sha256"] == T.base()["sha256"]
    sw = a["software"]
    assert sw["simulator_sha256"] == AC._file_sha(os.path.join(ROOT, "research", "portfolio.py"))
    assert set(sw) == {"python", "numpy", "pandas", "account_comparison_sha256", "simulator", "simulator_sha256",
                       "risk_manager_sha256"}


def test_a_missing_prediction_means_flat_for_every_arm_alike():
    # long forecasts everywhere: an arm is long exactly on the days that carry a routed forecast, and nowhere else
    a = run(with_signals(lambda s, t: 0.05))
    routed = {(t[0], t[3]) for t in a["timing"]["rows"] if t[5] == AC.OK}
    for arm in FORECAST_ARMS:
        assert a["arms"][arm]["long_signal_days"] == len(routed) == 1051
        assert a["arms"][arm]["trades"] == a["arms"]["learned"]["trades"]              # the same signals, the same account
    # ETH has no combined forecast for its first eight decisions of the window (its 200-day feature still holds a
    # missing bar): no ETH position can be opened from them, although the arm "wants" every forecast it has
    missing = sorted(t[1] for t in a["timing"]["rows"] if t[5].startswith("NO_FORECAST:"))
    assert len(missing) == 8 and {t[0] for t in a["timing"]["rows"] if t[5].startswith("NO_FORECAST:")} == {"ETHUSDT"}
    assert (missing[0], missing[-1]) == ("2023-07-01T00:00:00+00:00", "2023-07-08T00:00:00+00:00")
    first_eth = min(utc(t["entry_fill_time"]) for t in a["arms"]["learned"]["trades"] if t["symbol"] == "ETHUSDT")
    first_btc = min(utc(t["entry_fill_time"]) for t in a["arms"]["learned"]["trades"] if t["symbol"] == "BTCUSDT")
    assert first_eth == utc("2023-07-10") and first_btc == utc("2023-07-02")    # decided 9 July, filled 10 July
    # a forecast that stops arriving closes the position: long for ten decisions, then no forecast row is long
    b = run(with_signals(only("ETHUSDT", "2023-08-01", "2023-08-10")))
    t = b["arms"]["learned"]["trades"][0]
    assert t["exit_reason"] in ("signal_exit", "stop_loss") and utc(t["exit_day"]) <= utc("2023-08-12")
    # passive wants every symbol every day, forecast or not; it is a reference, not a forecast arm
    assert "fill_timing" not in a["arms"]["passive"] and a["arms"]["passive"]["trades"] == base_run()["arms"]["passive"]["trades"]


# ------------------------------------------------------------------------- accounting
def test_gross_fees_slippage_and_net_reconcile_and_both_valuations_are_reported():
    a = base_run()
    traded = 0
    for name, arm in a["arms"].items():
        c, o = arm["closed_out"], arm["open_valuation"]
        assert c["net_pnl"] == pytest.approx(c["gross_pnl"] - c["fees"] - c["slippage"], abs=1e-8)
        assert c["final_equity"] == pytest.approx(10_000.0 + c["net_pnl"], abs=1e-9)
        assert c["net_pnl"] == pytest.approx(sum(t["net_pnl"] for t in arm["trades"]), abs=1e-8)
        assert c["trades"] == len(arm["trades"]) == sum(c["exit_reasons"].values())
        for t in arm["trades"]:
            traded += 1
            assert t["net_pnl"] == pytest.approx(t["gross_pnl"] - t["fees"] - t["slippage"], abs=1e-9)
            assert t["gross_pnl"] == pytest.approx(t["qty"] * (t["exit_raw"] - t["entry_open"]), abs=1e-9)
            assert t["fees"] == pytest.approx(t["qty"] * t["entry_fill"] * 0.002 + t["qty"] * t["exit_fill"] * 0.002,
                                              abs=1e-9)
            slip_out = 0.002 if t["exit_reason"] == "stop_loss" else 0.0005
            assert t["exit_fill"] == pytest.approx(t["exit_raw"] * (1 - slip_out), rel=1e-12)
            assert t["slippage"] > 0 and t["fees"] > 0 and utc(t["exit_day"]) >= utc(t["entry_fill_time"])
        # the same account left open at the last close: realised plus unrealised, closing costs not yet paid
        assert o["final_equity"] == pytest.approx(10_000.0 + o["realised_net_pnl"] + o["unrealised_pnl_after_entry_costs"],
                                                  abs=1e-9)
        assert o["final_equity"] == arm["equity"][-1][1]
        assert o["open_positions"] == c["exit_reasons"].get("end_of_period", 0)
        if o["open_positions"]:
            assert o["closing_costs_not_yet_paid"] > 0 and o["final_equity"] > c["final_equity"]
        else:
            assert o["closing_costs_not_yet_paid"] == 0 and o["final_equity"] == c["final_equity"]
        assert 0 <= arm["max_drawdown"] < 0.10 and arm["halted_on"] is None
        assert arm["exposure"]["mean"] <= arm["exposure"]["max"]
    assert traded > 100
    assert a["arms"]["passive"]["open_valuation"]["open_positions"] == 3
    assert {x["open_valuation"]["open_positions"] for x in a["arms"].values()} >= {0, 2, 3}
    # without costs, net equals gross; costs are common to every arm and only ever reduce the result
    free = run(costs={"fee": 0.0, "slip": 0.0, "stop_slip": 0.0})
    for name, arm in free["arms"].items():
        c = arm["closed_out"]
        assert c["fees"] == 0 and c["slippage"] == 0 and c["net_pnl"] == pytest.approx(c["gross_pnl"], abs=1e-8)
    assert free["spec"]["costs"] == {"fee": 0.0, "slip": 0.0, "stop_slip": 0.0}
    assert free["arms"]["passive"]["closed_out"]["net_pnl"] > a["arms"]["passive"]["closed_out"]["net_pnl"]
    # a stopped trade loses the simulator's 0.5% of equity at risk (it was sized for that, costs included)
    stops = [t for t in a["arms"]["learned"]["trades"] if t["exit_reason"] == "stop_loss" and t["exit_raw"] == t["stop"]]
    assert stops and all(-51 < t["net_pnl"] < -40 for t in stops)


def test_paired_differences_use_the_same_days_for_both_arms():
    a = base_run()
    eq = {n: np.array([10_000.0] + [x[1] for x in arm["equity"]]) for n, arm in a["arms"].items()}
    for other, p in a["paired_learned_minus"].items():
        d = np.diff(eq["learned"]) / eq["learned"][:-1] - np.diff(eq[other]) / eq[other][:-1]
        assert p["days"] == 354 == p["days_higher"] + p["days_lower"] + p["days_equal"]
        assert p["mean_daily_return_difference"] == pytest.approx(d.mean(), abs=1e-15)
        assert (p["days_higher"], p["days_lower"]) == (int((d > 0).sum()), int((d < 0).sum()))
        assert len(p["block_sum_differences"]) == math.ceil(354 / 21) == 17 and p["block_days"] == 21
        assert np.allclose(p["block_sum_differences"], [d[i:i + 21].sum() for i in range(0, 354, 21)], atol=1e-15)
        assert p["blocks_higher"] + p["blocks_lower"] <= 17
        assert p["closed_out_net_pnl_difference"] == pytest.approx(
            a["arms"]["learned"]["closed_out"]["net_pnl"] - a["arms"][other]["closed_out"]["net_pnl"], abs=1e-9)
        assert p["open_valuation_equity_difference"] == pytest.approx(eq["learned"][-1] - eq[other][-1], abs=1e-9)
    assert list(a["paired_learned_minus"]) == [x for x in ARMS if x != "learned"]


def test_a_planted_advantage_shows_in_the_accounts_and_a_no_skill_world_does_not():
    planted = run(LE.run(informative_probability(), TL.PLAN, data_role=LE.SYNTHETIC))
    net = {n: arm["closed_out"]["net_pnl"] for n, arm in planted["arms"].items()}
    # the learned combiner follows the informative forecast; the fixed mix is swamped by the noise forecast
    assert net["learned"] > 300 and net["learned"] > net["static"] + 200
    assert net["learned"] > net["passive"] > net["cash"] == 0 and net["constituent:" + RIDGE] < -300
    assert abs(net["learned"] - net["constituent:" + LOGIT]) < 60      # about as good as the informative one alone
    p = planted["paired_learned_minus"]
    assert p["static"]["closed_out_net_pnl_difference"] > 200 and p["static"]["blocks_higher"] > p["static"]["blocks_lower"]
    assert p["constituent:" + RIDGE]["blocks_higher"] >= 13
    gross = {n: arm["closed_out"]["gross_pnl"] for n, arm in planted["arms"].items()}
    assert gross["learned"] > net["learned"] + 300                     # costs are material and are reported apart
    # the no-skill world (I3 forecasts of random walks): no forecast arm ends above cash after costs
    none = base_run()
    for arm in FORECAST_ARMS:
        assert none["arms"][arm]["closed_out"]["net_pnl"] < 0
    # both are generated data and say so; nothing in either result is worded as a finding
    for x in (planted, none):
        assert x["evidence"] == AC.EVIDENCE and x["evidence"]["claims"] == "NONE AUTHORISED"
        assert x["evidence"]["eligible_forward_observation"] is False and "no claim is made" in x["note"]
        text = (json.dumps(x["paired_learned_minus"]) + json.dumps(x["evidence"]) + x["note"]).lower()
        for word in ("p_value", "p-value", "significant", "confidence", "outperform", "proven"):
            assert word not in text, word


# ------------------------------------------------------------------------- refusals
def test_incompatible_sources_bars_roles_and_configurations_are_refused():
    i4, bars = base_i4(), base_bars()
    for role in (None, "REAL", "EXPLORATION", "CONFIRMATORY", "synthetic", ""):
        refused("DATA_ROLE_NOT_AUTHORISED", AC.run, i4, bars, data_role=role)
    refused("DATA_ROLE_NOT_AUTHORISED", AC.run, i4, bars)
    for not_i4 in ({}, [], None, T.base(), base_run()):                # an I3 artifact or a result is not a source
        refused("SOURCE_INCOMPATIBLE", AC.check_ensemble, not_i4)
        refused("SOURCE_INCOMPATIBLE", AC.run, not_i4, bars, data_role=AC.SYNTHETIC)
    rows = i4["forecasts"]["rows"]
    n = next(k for k, r in enumerate(rows) if r[3] == LE.COMBINED)

    def raw(fn):
        x = copy.deepcopy(i4)
        fn(x)
        return x
    cases = {
        "value changed, old seal": (raw(lambda x: x["forecasts"]["rows"][n].__setitem__(4, 0.5)), "SOURCE_INVALID"),
        "seal only": (raw(lambda x: x.__setitem__("sha256", "0" * 64)), "SOURCE_INVALID"),
        "duplicate key": (TL.reseal4(raw(lambda x: (x["forecasts"]["rows"].append(list(rows[n])), x[
            "evaluation_labels"]["rows"].append(list(i4["evaluation_labels"]["rows"][n]))))), "DUPLICATE_KEY"),
        "non-finite value": (TL.reseal4(raw(lambda x: x["forecasts"]["rows"][n].__setitem__(4, None))),
                             "SOURCE_INVALID"),
        "published at another time": (TL.reseal4(raw(lambda x: x["forecasts"]["rows"][n].__setitem__(
            -1, "2020-01-01T00:00:00+00:00"))), "SOURCE_INVALID"),
        "eligible forward observation": (TL.reseal4(raw(lambda x: x["evidence"].__setitem__(
            "eligible_forward_observation", True))), "SOURCE_NOT_SYNTHETIC"),
        "a section removed": (TL.reseal4(raw(lambda x: x.pop("source"))), "SOURCE_INVALID"),
    }
    for name, (bad, code) in cases.items():
        with pytest.raises(LE.EnsembleError):                          # the I4 code refuses it ...
            LE.verify(bad)
            raise AssertionError(f"the I4 verifier accepted: {name}")
        refused(code, AC.check_ensemble, bad)                          # ... and so does this consumer
        refused(code, run, bad)
    refused("SOURCE_INCOMPATIBLE", run, TL.combine(target_model=LOGIT))               # a 0/1 target has no return unit
    # the bars must be the ones the forecasts were built from
    other = T.bars({s: T.scaled_from(df, "2024-01-01", seed=3) for s, df in T.base_raw().items()})
    assert "not the bars the forecasts were built from" in refused("BARS_MISMATCH", run, bars=other).detail
    refused("BARS_MISMATCH", run, bars={s: b for s, b in bars.items() if s != "XRPUSDT"})
    refused("BARS_MISMATCH", run, bars=dict(bars, SOLUSDT=bars["BTCUSDT"]))
    refused("BAD_BARS", run, bars=T.base_raw())                        # raw frames are not validated bars
    refused("BAD_BARS", run, bars={"BTCUSDT": bars["ETHUSDT"], "ETHUSDT": bars["BTCUSDT"], "XRPUSDT": bars["XRPUSDT"]})
    refused("BAD_BARS", AC.daily_frames, {}, {})
    for kw in (dict(threshold=float("nan")), dict(threshold="0.01"), dict(capital=0), dict(capital=float("inf"))):
        refused("BAD_CONFIG", run, **kw)
    for costs in ({"fee": 0.5}, {"commission": 0.001}, {"slip": -0.001}, {"fee": "0.002"}):
        refused("BAD_COSTS", run, costs=costs)
    for limits in ({"leverage": 3}, {"risk_per_trade": 0.2}, {"max_open_positions": 0}, {"max_exposure_pct": 1.5}):
        refused("BAD_LIMITS", run, limits=limits)


# ------------------------------------------------------------------------- determinism and artifact
def test_a_rerun_replays_exactly_and_tampering_is_refused():
    a, i4, bars = base_run(), base_i4(), base_bars()
    assert run() == a
    stamped = run(created_utc="2026-11-14T11:00:00+00:00")
    assert stamped["sha256"] != a["sha256"] and stamped["results_sha256"] == a["results_sha256"]
    assert stamped["spec_sha256"] == a["spec_sha256"] and stamped["run"] == {"created_utc": "2026-11-14T11:00:00+00:00"}
    assert AC.verify(a) == {"artifact": AC.ARTIFACT_VERSION, "sha256": a["sha256"], "spec_sha256": a["spec_sha256"],
                            "results_sha256": a["results_sha256"], "source_sha256": i4["sha256"], "arms": ARMS,
                            "days": 354}
    data = AC.to_bytes(a)
    back = json.loads(data.decode("utf-8"))
    assert back == a and AC.to_bytes(back) == data and b"NaN" not in data
    assert AC.replay(back, i4, bars) == {"reproduced": True, "results_sha256": a["results_sha256"],
                                         "software_identical": True}
    refused("SOURCE_MISMATCH", AC.replay, a, with_signals(lambda s, t: 0.05), bars)
    refused("SPEC_MISMATCH", AC.replay, a, TL.combine(static_weights={RIDGE: 0.25, LOGIT: 0.75}), bars)
    refused("BARS_MISMATCH", AC.replay, a, i4, T.bars({s: T.scaled_from(df, "2024-01-01", seed=3)
                                                      for s, df in T.base_raw().items()}))
    # the configuration is part of the specification; a different threshold is a different comparison
    assert len({a["spec_sha256"], run(threshold=0.02)["spec_sha256"], run(capital=5_000)["spec_sha256"],
                run(limits={"max_open_positions": 2})["spec_sha256"], run(costs={"fee": 0.001})["spec_sha256"]}) == 5
    assert run(threshold=0.02)["arms"]["learned"]["long_signal_days"] < a["arms"]["learned"]["long_signal_days"]

    def edit(fn, seal=True):
        bad = copy.deepcopy(a)
        fn(bad)
        return reseal(bad) if seal else bad
    cases = {
        "result changed, old seal": edit(lambda x: x["arms"]["learned"]["closed_out"].__setitem__("net_pnl", 999.0),
                                         seal=False),
        "seal only": edit(lambda x: x.__setitem__("sha256", "0" * 64), seal=False),
        "net that is not gross minus costs": edit(lambda x: x["arms"]["learned"]["closed_out"].__setitem__(
            "net_pnl", 999.0)),
        "a trade removed": edit(lambda x: x["arms"]["learned"]["trades"].pop()),
        "a fill at its publication": edit(lambda x: x["arms"]["learned"]["fill_timing"][0].__setitem__(
            "fill_time", x["arms"]["learned"]["fill_timing"][0]["published"])),
        "a fill without a forecast": edit(lambda x: x["arms"]["learned"]["fill_timing"].pop()),
        "an arm with fewer days": edit(lambda x: (x["arms"]["static"]["equity"].pop(),
                                                  x["arms"]["static"].__setitem__("equity_days", 353))),
        "cash that traded": edit(lambda x: x["arms"]["cash"]["closed_out"].__setitem__("final_equity", 10_001.0)),
        "a timing row filled at publication": edit(lambda x: next(t for t in x["timing"]["rows"] if t[5] == AC.OK)
                                                   .__setitem__(4, next(t for t in x["timing"]["rows"]
                                                                        if t[5] == AC.OK)[2])),
        "another missing-open policy": edit(lambda x: x["spec"]["publication"].__setitem__(
            "missing_open_policy", "DELAY_TO_NEXT_OPEN")),
        "another missing-prediction rule": edit(lambda x: x["spec"]["signal"].__setitem__(
            "missing_prediction", "HOLD_LAST")),
        "eligible forward observation": edit(lambda x: x["evidence"].__setitem__("eligible_forward_observation", True)),
        "a claim": edit(lambda x: x["evidence"].__setitem__("claims", "learned beats static")),
        "an arm removed": edit(lambda x: x["arms"].pop("passive")),
        "another format": edit(lambda x: x.__setitem__("artifact", "of2.i4.account_comparison.v0")),
    }
    for name, bad in cases.items():
        e = refused("ARTIFACT_INVALID", AC.verify, bad)
        assert refused("ARTIFACT_INVALID", AC.to_bytes, bad).code == e.code, name
        assert refused("ARTIFACT_INVALID", AC.replay, bad, i4, bars).code == e.code, name


# ------------------------------------------------------------------------- boundary
def test_the_module_reuses_the_one_simulator_and_is_offline_research_code():
    path = os.path.join(ROOT, "research", "account_comparison.py")
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {x.name for x in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods <= {"__future__", "bisect", "hashlib", "json", "math", "os", "platform", "sys", "typing", "numpy",
                    "pandas", "portfolio", "core.risk_manager"}, mods
    for bad in ("requests", "urllib", "socket", "subprocess", "place_order", "API_SECRET", "allow_trading",
                "LIVE_TRADING_LOCKED", "os.environ", "to_csv", "to_parquet", "state/", "read_csv", "load_universe",
                "joblib", "pickle", "datetime.now", "time.time", "random", "sklearn", "xgboost", "paper_trader",
                "forward_shadow", "experiment_registry", "engage_kill_switch", "trade_execution"):
        assert bad not in src, bad
    assert re.findall(r"\bopen\(([^)]*)\)", src) == ['path, "rb"']     # code fingerprints only
    for mod in ("fold_forecast", "feature_contract", "learned_ensemble"):
        assert not re.search(rf"^\s*(from|import)\s+(research\.)?{mod}\b", src, re.M), mod
    # one book: the existing simulator is called for the two valuations of the same account, and nothing here
    # defines another simulator, position book or fill
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "simulate"]
    assert len(calls) == 2 and all(getattr(c.func.value, "id", "") == "PF" for c in calls)
    assert [k.arg for k in calls[0].keywords] == ["stop_atr", "capital", "close_at_end", "log"]
    assert [k.arg for k in calls[1].keywords] == ["stop_atr", "capital", "close_at_end"]
    assert "def simulate" not in src and "RiskManager(" not in src and "position_size" not in src
    assert AC.PF is PF and PF.__file__.replace("\\", "/").endswith("research/portfolio.py")
    assert AC._limits(None).kill_switch_file == ""                    # the limits object points at no file
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "venv", "__pycache__", "tests", "state", "data")]
        for fn in files:
            if fn.endswith(".py") and fn != "account_comparison.py":
                text = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from|import)\s+(research\.)?account_comparison\b", text, re.M):
                    users.append(os.path.relpath(os.path.join(d, fn), ROOT))
    assert users == []
