"""Offline daily market-context report for research.

    python -m research.market_context_report --bars-dir DIR --symbol BTCUSDT --symbol ETHUSDT --as-of 2026-11-15T00:00:00Z

Reads ``<symbol>_1d.csv`` from ``--bars-dir`` (the feature contract's OHLCV schema: ``timestamp`` = bar open, then
``Open High Low Close Volume``, optionally ``QuoteVolume``) and prints one JSON document. Nothing else is written.
No network, no orders, no state.

- **Decision:** the latest daily bar that is fully closed at ``--as-of`` (UTC). A bar opening on day D closes at
  D+1 00:00 UTC, so the decision bar opens on the last day D with D+1 <= as-of. Bars opening after D are dropped
  before validation and never read into any figure.
- **Figures** come from ``research/feature_contract.py`` unchanged (``validate_bars``, ``build_features`` and its
  default market definitions): reference 20- and 60-day log return, distance from the 200-day average, 20-day
  volatility of daily log returns, 90-day drawdown, and 50-day breadth. Lookbacks are counted in calendar days,
  and a missing bar affects each figure as that feature's own window defines it:
  - the 20- and 60-day returns read only their two endpoint bars (the decision bar and the bar 20 or 60 calendar
    days earlier), so a missing bar strictly between them does not remove the value;
  - the 200-day average distance, the 90-day drawdown and each symbol's 50-day average need every bar of their
    window; the 20-day volatility needs the 21 bars behind its 20 daily returns.
  A figure that cannot be computed is reported as null and is never filled or carried forward.
- **Symbols** must be plain pair names (capital letters and digits). Every token, the reference included, is
  checked before any file is looked up, and each CSV must resolve to a file directly inside the resolved
  ``--bars-dir`` (links that lead elsewhere are refused).
- ``--app-dir`` names the checkout that holds ``research/feature_contract.py``. It may be omitted only when this
  file itself sits inside such a checkout.
- **Breadth** is also given as counts: symbols with a 50-day average at the decision bar (eligible) and those
  closing above it.
- **Missing** symbols have no usable file or no bar up to the decision day. **Stale** symbols have bars, but none
  on the decision day.
- External sentiment is not available offline and is labelled so.

Exit codes: 0 report printed; 2 refused (the JSON says why).
"""
import argparse
import json
import math
import os
import re
import sys

import pandas as pd


def _default_app():
    """The checkout this file is installed in: the nearest parent folder holding research/feature_contract.py.
    None when the file is kept outside a checkout (then --app-dir must be given)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        if os.path.isfile(os.path.join(here, "research", "feature_contract.py")):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return None


DEFAULT_APP = _default_app()
SYMBOL = re.compile(r"[A-Z0-9]{2,24}")                 # a plain pair name: no separator, dot, drive, space or stream
DAY = pd.Timedelta(days=1)
MARKET = ("btc_ret_20", "btc_ret_60", "btc_ma200_dist", "btc_vol_20", "btc_dd_90", "breadth_ma50")
BREADTH_DAYS = 50
LABELS = {"btc_ret_20": "reference_log_return_20d", "btc_ret_60": "reference_log_return_60d",
          "btc_ma200_dist": "reference_log_distance_from_200d_average",
          "btc_vol_20": "reference_volatility_20d_of_daily_log_returns",
          "btc_dd_90": "reference_drawdown_from_90d_high", "breadth_ma50": "breadth_share_above_50d_average"}


class Refused(Exception):
    pass


def _num(v):
    """A finite float, or None. Missing values stay missing."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _iso(t):
    return None if t is None or pd.isna(t) else pd.Timestamp(t).tz_convert("UTC").isoformat()


def _as_of(text):
    try:
        t = pd.Timestamp(text)
    except (ValueError, TypeError) as e:
        raise Refused(f"--as-of {text!r} is not a time ({e})")
    if pd.isna(t):
        raise Refused(f"--as-of {text!r} is not a time")
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _opens(col):
    """Bar open times as UTC, the way the contract reads them: integer milliseconds or ISO 8601 text."""
    if pd.api.types.is_numeric_dtype(col):
        return pd.to_datetime(col, unit="ms", utc=True, errors="coerce")
    return pd.to_datetime(col, utc=True, format="ISO8601", errors="coerce")


def _bars_file(root, symbol):
    """The symbol's CSV, only if it resolves to a file directly inside the resolved bars folder; None if absent.
    ``root`` is already resolved. A link that leads anywhere else is refused, not followed."""
    path = os.path.join(root, f"{symbol}_1d.csv")
    if not os.path.lexists(path):
        return None
    real = os.path.realpath(path)
    same_folder = os.path.normcase(os.path.dirname(real)) == os.path.normcase(root)
    same_name = os.path.normcase(os.path.basename(real)) == os.path.normcase(f"{symbol}_1d.csv")
    if not (same_folder and same_name):
        raise Refused(f"{symbol}_1d.csv does not resolve to a file inside --bars-dir (a link or a redirected path)")
    return real if os.path.isfile(real) else None


def build(bars_dir, symbols, as_of_text, reference, app_dir):
    # every token is checked before any path is built or any file is looked up
    bad = [str(s)[:40] for s in list(symbols) + [reference] if not (isinstance(s, str) and SYMBOL.fullmatch(s))]
    if bad:
        raise Refused(f"not a plain pair name (capital letters and digits only): {sorted(set(bad))}")
    if not app_dir:
        raise Refused("--app-dir is required: this file is not installed inside a checkout that holds "
                      "research/feature_contract.py")
    research = os.path.join(app_dir, "research")
    if not os.path.isfile(os.path.join(research, "feature_contract.py")):
        raise Refused(f"research/feature_contract.py not found under {app_dir}")
    if research not in sys.path:
        sys.path.insert(0, research)
    import feature_contract as FC                      # the shared contract, used unchanged

    if not os.path.isdir(bars_dir):
        raise Refused(f"--bars-dir {bars_dir} is not a folder")
    symbols = list(dict.fromkeys(symbols))             # as given, without repeats
    if reference not in symbols:
        raise Refused(f"the reference {reference} must be one of the --symbol values")
    as_of = _as_of(as_of_text)
    decision_open = as_of.floor("D") - DAY             # the last bar with open + 1 day <= as-of
    decision_time = decision_open + DAY

    bars, missing, stale, inputs = {}, {}, {}, {}
    root = os.path.realpath(bars_dir)                  # links in the folder's own path are resolved once, here
    for s in symbols:
        path = _bars_file(root, s)
        if path is None:
            missing[s] = "no file"
            continue
        try:
            raw = pd.read_csv(path)
        except (OSError, ValueError) as e:
            missing[s] = f"unreadable file ({e.__class__.__name__})"
            continue
        if "timestamp" not in raw.columns:
            missing[s] = "no timestamp column"
            continue
        opens = _opens(raw["timestamp"])
        if opens.isna().any():
            missing[s] = "unparseable timestamps"
            continue
        later = int((opens > decision_open).sum())
        kept = raw.loc[(opens <= decision_open).to_numpy()]     # nothing after the decision bar is passed on
        if kept.empty:
            missing[s] = "no bar on or before the decision day"
            continue
        try:
            b = FC.validate_bars(s, kept, "1d")
        except FC.ContractError as e:
            missing[s] = f"refused by the contract: {e.code}"
            continue
        last = b.grid.index[-1]
        inputs[s] = {"file": f"{s}_1d.csv", "bars_sha256": b.sha256, "first_open": _iso(b.grid.index[0]),
                     "last_open": _iso(last), "bars_used": int(b.present.sum()),
                     "missing_bars_inside": len(b.missing), "later_bars_ignored": later}
        if last < decision_open:
            stale[s] = {"last_open": _iso(last), "days_behind": int((decision_open - last) / DAY)}
        bars[s] = b

    doc = {"report": "market_context.candidate.v0",
           "evidence": "OFFLINE RESEARCH REPORT: descriptive context only; not a signal, not advice, places no order",
           "as_of_utc": _iso(as_of), "decision_bar_open_utc": _iso(decision_open),
           "decision_time_utc": _iso(decision_time), "interval": "1d", "reference": reference,
           "contract": FC.CONTRACT_VERSION, "symbols_requested": symbols,
           "missing_symbols": missing, "stale_symbols": stale, "inputs": inputs,
           "external_sentiment": {"status": "UNAVAILABLE", "value": None,
                                  "note": "no external or network source is read by this offline report"}}

    defs = [d for d in FC.DEFAULT_FEATURES if d.name in MARKET]
    values = {LABELS[d.name]: None for d in defs}
    breadth = {"window_days": BREADTH_DAYS, "above": None, "eligible": None, "share": None,
               "above_symbols": [], "eligible_symbols": [],
               "not_eligible": sorted(set(symbols) - set(bars)) }
    status = "OK"
    if reference not in bars:
        status = "REFERENCE_MISSING"
    elif reference in stale:
        status = "REFERENCE_STALE"                     # no decision is taken at a bar the reference does not have
    else:
        frame = FC.build_features(bars, defs, reference)
        doc["feature_set_sha256"] = frame.meta["feature_set_sha256"]
        key = (decision_time, reference)
        if key not in frame.values.index:
            status = "REFERENCE_STALE"
        else:
            row = frame.values.loc[key]
            if row["bar_open"] != decision_open or (pd.notna(row["available_at"]) and row["available_at"] > as_of):
                raise Refused("internal check failed: the decision row is not the closed decision bar")
            values = {LABELS[d.name]: _num(row[d.name]) for d in defs}
            # breadth counts, from the same closes on the same calendar grid as the contract's own figure
            cal = pd.date_range(min(b.grid.index[0] for b in bars.values()), decision_open, freq="D", name="bar_open")
            closes = pd.DataFrame({s: bars[s].grid["Close"].reindex(cal) for s in sorted(bars)}, index=cal)
            sma = closes.rolling(BREADTH_DAYS, min_periods=BREADTH_DAYS).mean()
            eligible = [s for s in closes.columns if pd.notna(sma.loc[decision_open, s])]
            above = [s for s in eligible if closes.loc[decision_open, s] > sma.loc[decision_open, s]]
            share = len(above) / len(eligible) if eligible else None
            listed = values[LABELS["breadth_ma50"]]
            if (share is None) != (listed is None) or (share is not None and abs(share - listed) > 1e-12):
                raise Refused("internal check failed: the breadth counts do not reproduce the contract's breadth")
            breadth.update(above=len(above), eligible=len(eligible), share=share, above_symbols=above,
                           eligible_symbols=eligible,
                           not_eligible=sorted(set(symbols) - set(eligible)))
    doc.update(status=status, market=values, breadth=breadth,
               null_means="not computable from the bars given (short history, a missing bar inside the window, or "
                          "no decision bar); nothing is filled or carried forward")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Offline daily market-context report (JSON only)")
    ap.add_argument("--bars-dir", required=True, help="folder holding <symbol>_1d.csv files")
    ap.add_argument("--symbol", action="append", required=True, help="repeat for each symbol")
    ap.add_argument("--as-of", required=True, help="UTC time; only bars fully closed by then are used")
    ap.add_argument("--reference", default="BTCUSDT")
    ap.add_argument("--app-dir", default=DEFAULT_APP,
                    help="the OnlyFunds checkout (read-only: for the contract); required when this file is kept "
                         "outside a checkout")
    a = ap.parse_args(argv)
    try:
        doc, code = build(a.bars_dir, a.symbol, a.as_of, a.reference, a.app_dir), 0
    except Refused as e:
        doc, code = {"report": "market_context.candidate.v0", "status": "REFUSED", "reason": str(e)}, 2
    print(json.dumps(doc, indent=1, sort_keys=True, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
