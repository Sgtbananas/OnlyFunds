"""Shortlist benchmark: does a small, fixed set of the leading research trials beat simply holding USDT, and then
beating holding BTC? RESEARCH ONLY: it reads the automated exploration's stored trial results and the BTC daily bars,
writes a report, and never trades, orders or uses the network.

The owner's order of questions (2026-12-07): first a positive USDT return (the book is counted in USDT, and USDT is
what is held while waiting), only then the comparison with holding BTC. So each trial gets, per window:

1. USDT ROI: the strategy's compounded return in USDT against holding USDT (0% unless --usdt-apy is given; Binance
   spot USDT earns nothing by itself). A trial must beat it in DEV, VAL and on the holdout coins.
2. BTC: against buying and holding BTC on the same days, risk-adjusted (annual Sharpe and return per unit of maximum
   drawdown), and against "BTC at the same average exposure, the rest in USDT". The leading trials hold coins only a
   few per cent of the time, so the second comparison asks whether picking the times and coins adds anything over
   simply holding that much BTC.

The shortlist is picked from DEV figures only (best DSR per family, positive DEV Sharpe) and pinned in SHORTLIST.json
on the first run; later runs judge the same trials. VAL has been looked at by the exploration before, so none of this
is confirmatory: a trial that passes both steps is a candidate for forward shadow tracking, not a profit claim.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SCHEMA = "of2.shortlist_benchmark.v1"
# The exploration's windows and bar format, restated rather than imported: auto_explore reaches the statistics library
# and only research/forward_enrol.py may import it (tests/test_auto_explore.py). A test checks these stay equal.
WINDOWS = {"DEV": ("2019-01-01", "2023-01-01"), "VAL": ("2023-01-01", "2025-01-01")}
CSV_HEADER = "timestamp,created_at,Open,High,Low,Close,Volume,QuoteVolume,Trades"
DEFAULT_SIZE = 5
LABEL = ("RESEARCH ONLY. Exploration data up to 2024-12-31, VAL examined before. A pass makes a candidate for forward "
         "shadow tracking, not a profit claim.")


class BenchmarkError(RuntimeError):
    pass


def window_days(window) -> pd.DatetimeIndex:
    a, b = window
    return pd.date_range(a, b, freq="D", tz="UTC", inclusive="left")


def pick_shortlist(table: list, size: int = DEFAULT_SIZE) -> list:
    """Best trial per family by DEV deflated Sharpe, families with a positive DEV Sharpe only, top `size` by DSR.
    Only DEV figures are used. A table row without trial_id, family or dev_sharpe_annual raises."""
    if size < 1:
        raise BenchmarkError(f"pick_shortlist: size must be at least 1, got {size}")
    best = {}
    for i, row in enumerate(table):
        try:
            tid, fam, sharpe, dsr = row["trial_id"], row["family"], row["dev_sharpe_annual"], row.get("dsr")
        except (KeyError, TypeError) as exc:
            raise BenchmarkError(f"pick_shortlist: table row {i} lacks {exc}: {row!r}") from exc
        if dsr is None or sharpe is None or float(sharpe) <= 0:
            continue                                    # not scorable or losing in DEV: not a candidate
        if fam not in best or float(dsr) > float(best[fam]["dsr"]):
            best[fam] = row
    ranked = sorted(best.values(), key=lambda r: float(r["dsr"]), reverse=True)[:size]
    if not ranked:
        raise BenchmarkError("pick_shortlist: no trial has a DSR and a positive DEV Sharpe")
    return [{"trial_id": r["trial_id"], "family": r["family"], "dev_dsr": float(r["dsr"]),
             "dev_sharpe_annual": float(r["dev_sharpe_annual"])} for r in ranked]


def load_trial(research_state: str, tid: str) -> dict:
    """{returns: {DEV, VAL} daily return Series, exposure (0..1), holdout_return_pct, spec}. Validated: one finite
    return per calendar day of each window, exposure within 0..100%."""
    path = os.path.join(research_state, "trials", f"{tid}.json")
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        rets, main = data["returns"], data["main"]
        exposure = float(main["avg_exposure_pct"]) / 100.0
        holdout = data.get("holdout")
        out = {"trial_id": tid, "spec": data["spec"], "exposure": exposure,
               "holdout_return_pct": float(holdout["return_pct"]) if holdout else None, "returns": {}}
        for name, key in (("DEV", "dev"), ("VAL", "val")):
            days = window_days(WINDOWS[name])
            values = [float(x) for x in rets[key]]
            if len(values) != len(days):
                raise BenchmarkError(f"{name} has {len(values)} daily returns, the window has {len(days)} days")
            if not all(math.isfinite(v) and v > -1 for v in values):
                raise BenchmarkError(f"{name} holds a non-finite return or one of -100% or worse")
            out["returns"][name] = pd.Series(values, index=days)
    except (OSError, ValueError, KeyError, TypeError, BenchmarkError) as exc:
        raise BenchmarkError(f"benchmark_shortlist.load_trial: {path}: {type(exc).__name__}: {exc}") from exc
    if not 0 <= exposure <= 1:
        raise BenchmarkError(f"benchmark_shortlist.load_trial: {path}: avg_exposure_pct {exposure * 100} is outside "
                             "0..100")
    return out


def btc_returns(data_dir: str) -> dict:
    """{DEV, VAL} BTC daily close-to-close returns (the first day: close against open). Every window day must have a
    bar."""
    path = os.path.join(data_dir, "BTCUSDT_1d.csv")
    stamps, opens, closes = [], [], []
    try:
        with open(path, encoding="utf-8") as fh:
            if fh.readline().rstrip("\r\n") != CSV_HEADER:
                raise BenchmarkError("unexpected header")
            for n, line in enumerate(fh, start=2):
                p = line.rstrip("\r\n").split(",")
                if p == [""]:
                    continue
                if len(p) != 9 or not p[0].endswith("T00:00:00Z"):
                    raise BenchmarkError(f"malformed daily bar on line {n}")
                o, c = float(p[2]), float(p[5])
                if not (math.isfinite(o) and math.isfinite(c) and o > 0 and c > 0):
                    raise BenchmarkError(f"non-positive or non-finite open/close on line {n}")
                stamps.append(p[0][:10]); opens.append(o); closes.append(c)
    except (OSError, ValueError, BenchmarkError) as exc:
        raise BenchmarkError(f"benchmark_shortlist.btc_returns: {path}: {type(exc).__name__}: {exc}") from exc
    df = pd.DataFrame({"Open": opens, "Close": closes}, index=pd.to_datetime(stamps, utc=True))
    if not df.index.is_unique:
        raise BenchmarkError(f"benchmark_shortlist.btc_returns: {path}: a day appears twice")
    out = {}
    for name, window in WINDOWS.items():
        days = window_days(window)
        missing = days.difference(df.index)
        if len(missing):
            raise BenchmarkError(f"benchmark_shortlist.btc_returns: {path}: {len(missing)} {name} day(s) have no bar, "
                                 f"first {missing[0].date()}")
        w = df.loc[days]
        r = w["Close"].pct_change()
        r.iloc[0] = w["Close"].iloc[0] / w["Open"].iloc[0] - 1
        out[name] = r
    return out


def stats(r: pd.Series) -> dict:
    equity = (1 + r).cumprod()
    dd = float(-(equity / equity.cummax() - 1).min() * 100)
    sd = float(r.std(ddof=1))
    roi = float((equity.iloc[-1] - 1) * 100)
    return {"roi_pct": roi, "max_dd_pct": dd,
            "sharpe_annual": float(r.mean() / sd * math.sqrt(365)) if sd > 0 else None,
            "roi_per_dd": roi / dd if dd > 0 else None}


def usdt_daily(apy: float) -> float:
    return (1 + apy) ** (1 / 365) - 1


def judge(trial: dict, btc: dict, usdt_apy: float = 0.0) -> dict:
    u = usdt_daily(usdt_apy)
    windows = {}
    for name in WINDOWS:
        s, b = trial["returns"][name], btc[name]
        e = trial["exposure"]
        windows[name] = {"strategy": stats(s), "usdt": stats(pd.Series(u, index=s.index)) | {"max_dd_pct": 0.0},
                         "btc": stats(b), "btc_same_exposure": stats(e * b + (1 - e) * u)}
    full_days = sum(len(trial["returns"][n]) for n in WINDOWS)
    usdt_full = ((1 + usdt_apy) ** (full_days / 365) - 1) * 100
    hold = trial["holdout_return_pct"]
    beats_usdt = all(w["strategy"]["roi_pct"] > w["usdt"]["roi_pct"] for w in windows.values()) \
        and hold is not None and hold > usdt_full
    val = windows["VAL"]

    def above(key, mine, theirs):
        return mine[key] is not None and theirs[key] is not None and mine[key] > theirs[key]
    beats_btc = above("sharpe_annual", val["strategy"], val["btc"]) and above("roi_per_dd", val["strategy"], val["btc"])
    beats_matched = all(w["strategy"]["roi_pct"] > w["btc_same_exposure"]["roi_pct"] for w in windows.values())
    if not beats_usdt:
        verdict = "fails step 1: does not beat holding USDT everywhere"
    elif beats_btc and beats_matched:
        verdict = "passes both steps: candidate for forward shadow tracking"
    elif beats_matched:
        verdict = "step 1 passed; beats BTC at the same exposure, not BTC risk-adjusted"
    else:
        verdict = "step 1 passed; does not beat BTC"
    return {"trial_id": trial["trial_id"], "spec": trial["spec"], "avg_exposure_pct": trial["exposure"] * 100,
            "holdout_return_pct": hold, "usdt_full_period_pct": usdt_full, "windows": windows,
            "beats_usdt": beats_usdt, "beats_btc_risk_adjusted": beats_btc, "beats_btc_same_exposure": beats_matched,
            "verdict": verdict}


def shortlist(state: str, research_state: str, size: int) -> tuple[list, bool]:
    """(the pinned shortlist, whether it was picked now). Picked from the newest cycle report's table on first use."""
    path = os.path.join(state, "SHORTLIST.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            return list(data["trials"]), False
        except (OSError, ValueError, KeyError) as exc:
            raise BenchmarkError(f"benchmark_shortlist.shortlist: {path}: {type(exc).__name__}: {exc}") from exc
    reports = sorted(glob.glob(os.path.join(research_state, "reports", "cycle_*.json")))
    if not reports:
        raise BenchmarkError(f"benchmark_shortlist.shortlist: no cycle_*.json under {research_state}/reports to "
                             "pick from")
    try:
        with open(reports[-1], encoding="utf-8") as fh:
            table = json.load(fh)["table"]
    except (OSError, ValueError, KeyError) as exc:
        raise BenchmarkError(f"benchmark_shortlist.shortlist: {reports[-1]}: {type(exc).__name__}: {exc}") from exc
    picked = pick_shortlist(table, size)
    os.makedirs(state, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        json.dump({"schema": SCHEMA, "picked_from": os.path.basename(reports[-1]),
                   "picked": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "rule": "best DEV DSR per family, positive DEV Sharpe, DEV figures only", "trials": picked},
                  fh, indent=1)
    return picked, True


def markdown(doc: dict) -> str:
    lines = [f"# Shortlist against USDT and BTC ({doc['generated'][:10]})", "", f"_{doc['label']}_", "",
             f"USDT held at {doc['usdt_apy'] * 100:.1f}% a year. Step 1: beat USDT in DEV (2019-22), VAL (2023-24) "
             "and on the holdout coins. Step 2: beat BTC buy-and-hold risk-adjusted in VAL, and BTC at the same "
             "average exposure in both windows.", "",
             "| Trial | Family | In coins | DEV ROI | VAL ROI | Holdout ROI | VAL max DD | BTC VAL ROI, max DD | "
             "Same-exposure BTC VAL ROI | Verdict |", "|" + "---|" * 10]
    for r in doc["results"]:
        d, v = r["windows"]["DEV"], r["windows"]["VAL"]
        lines.append(f"| {r['trial_id']} | {r['spec']['family']} | {r['avg_exposure_pct']:.1f}% | "
                     f"{d['strategy']['roi_pct']:+.1f}% | {v['strategy']['roi_pct']:+.1f}% | "
                     f"{r['holdout_return_pct']:+.1f}% | {v['strategy']['max_dd_pct']:.1f}% | "
                     f"{v['btc']['roi_pct']:+.0f}%, {v['btc']['max_dd_pct']:.0f}% | "
                     f"{v['btc_same_exposure']['roi_pct']:+.1f}% | {r['verdict']} |")
    lines += ["", f"- Beat USDT: {doc['passed_usdt']} of {len(doc['results'])}",
              f"- Passed both steps: {doc['passed_both']} of {len(doc['results'])}", ""]
    return "\n".join(lines)


def run(state: str, research_state: str, data_dir: str, size: int = DEFAULT_SIZE, usdt_apy: float = 0.0) -> dict:
    if not 0 <= usdt_apy < 1:
        raise BenchmarkError(f"benchmark_shortlist.run: usdt_apy must be in 0..1 (a fraction), got {usdt_apy}")
    picked, new = shortlist(state, research_state, size)
    btc = btc_returns(data_dir)
    results = [judge(load_trial(research_state, p["trial_id"]), btc, usdt_apy) for p in picked]
    doc = {"schema": SCHEMA, "label": LABEL, "research_only": True,
           "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "usdt_apy": usdt_apy,
           "shortlist_picked_now": new, "results": results,
           "passed_usdt": sum(r["beats_usdt"] for r in results),
           "passed_both": sum(r["beats_usdt"] and r["beats_btc_risk_adjusted"] and r["beats_btc_same_exposure"]
                              for r in results)}
    target = os.path.join(state, "SHORTLIST_LATEST.json")
    with open(target + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(target + ".tmp", target)
    with open(os.path.join(state, "SHORTLIST_LATEST.md"), "w", encoding="utf-8") as fh:
        fh.write(markdown(doc))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state", default=os.path.join(ROOT, "state", "research_shortlist"))
    ap.add_argument("--research-state", default=os.path.join(ROOT, "state", "research_auto"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "historical", "binance"))
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--usdt-apy", type=float, default=0.0, help="yearly return of holding USDT, as a fraction")
    a = ap.parse_args(argv)
    try:
        doc = run(a.state, a.research_state, a.data_dir, a.size, a.usdt_apy)
    except BenchmarkError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(markdown(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
