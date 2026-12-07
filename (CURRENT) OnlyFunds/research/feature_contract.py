"""I2: shared feature and label contract for research (RESEARCH ONLY, offline, pure functions).

One interface for causal, versioned features and separately stored labels, indexed by the UTC decision time.
It is meant to be shared by later research batches (I3 out-of-fold forecasts, I4 ensemble). It changes nothing
in the protected ML lab (whose model cards hash its code), the exploration loop or the RL4a synthetic training
module, and nothing imports it outside the tests yet.

**Boundaries.** No network, no files, no state, no orders, no credentials: every function takes data frames and
returns new ones. Imports are numpy, pandas and the standard library only.

**Bars** (``validate_bars``)
- One frame per symbol with ``timestamp`` (UTC; ISO strings, datetimes or integer milliseconds) and
  ``Open High Low Close Volume`` (optionally ``QuoteVolume``). Each timestamp is the bar's open time.
- Refused with a ``ContractError`` code: missing columns, unparseable timestamps, **duplicate bars** (identical or
  conflicting; never silently de-duplicated), bars not aligned to the interval, invalid prices or volumes.
- **Missing bars are kept as gaps:** the bars are placed on the complete calendar grid of the interval, missing
  bars are NaN rows, and their open times are recorded. Nothing is stitched, filled or shifted across a gap.
- Each symbol's bars get a SHA-256 fingerprint of the validated values.

**Features** (``build_features``)
- A ``FeatureDef`` is versioned: name, version, scope (``symbol`` or ``market``), window (bars consumed, ending at
  the decision bar), parameters and the SHA-256 of the function's source. ``feature_set_sha256`` fingerprints the
  whole set with ``CONTRACT_VERSION``.
- Computed on the calendar grid, so every lookback is in calendar bars. A rolling window that contains a missing
  bar gives NaN rather than silently reaching further back.
- Index ``(decision_time, symbol)``. The decision for bar t is taken at its close, ``decision_time = bar_open +
  interval``. One row per *present* bar of the symbol; there is no decision at a missing bar.
- Each row records ``input_last_open``, the open time of the latest bar its values actually consumed, and
  ``available_at``, when that bar was complete. ``available_at <= decision_time`` is checked on every row.
- The default set re-implements, on the calendar grid, the ``ml_lab`` definitions that need nothing beyond OHLCV
  (identical values when no bar is missing; the tests check this against ``ml_lab``).

**Labels** (``build_labels``), stored apart from features
- ``LabelSpec``: entry at the open ``entry_lag`` bars after the decision bar, exit at the open exactly ``horizon``
  bars after entry (``ml_lab`` defaults: 1 and 20). The horizon is never stretched to the next available bar.
- ``fwd_ret = log(Open[exit] / Open[entry])``, ``y_up = fwd_ret > up_cost``, ``y_stress`` = the minimum low of
  bars entry .. exit-1 below ``stress_dd`` relative to the entry open.
- ``require_complete_window=True`` (default): a window with any missing bar is **rejected** (status
  ``MISSING_BAR``, every label NaN). With ``False``: every label needs the entry and exit bars
  (``ENDPOINT_MISSING`` if either is absent: no labels); ``fwd_ret`` and ``y_up`` use only those two, while
  ``y_stress`` also needs every bar of its path (``PATH_INCOMPLETE`` when only it is missing).
- Availability comes from the bars **actually consumed**: ``label_last_input`` is the latest consumed bar's open,
  and ``label_end`` is when the last consumed value became known (an open at its open time, a low at its bar's
  close). With several labels, ``label_end`` is the latest of them (conservative).
- ``INSUFFICIENT_FUTURE``: the exit bar is beyond the data.

**Folds**
- ``train_eligible``: the target is present, and the true ``label_end`` is strictly before ``test_start -
  embargo``, the ``ml_lab.fold_masks`` rule applied to the derived label end.
- ``in_test_window``: ``test_start <= decision_time < test_end``.
- ``aligned`` returns features (X) and one label (y) as separate objects with matching index.
- Fold-fitted transforms (scaling, models) are not part of this contract; they belong to I3.

**Input provenance at alignment** (``aligned``, ``joined_inputs``)
- Every frame records, per symbol, the SHA-256 of the validated bars it was built from (``meta["inputs"]``).
  ``aligned`` joins a symbol's feature rows to its label rows only when both frames record the **same** fingerprint
  for that symbol. Anything else is refused with ``INPUT_MISMATCH``, and a frame that does not record a
  fingerprint for a joined symbol with ``NO_PROVENANCE``; frames of another contract version with
  ``CONTRACT_MISMATCH``. Equal indexes are not evidence of equal inputs.
- Required coverage: identical validated bars for every symbol that has rows in the join. Symbols without joined
  rows are not compared: the two frames may cover different symbol sets, and a label depends only on its own
  symbol's bars. A feature row's market inputs (the reference symbol, breadth) are the feature frame's own.
- Sliced views: ``select(frame, keep)`` returns chosen rows of a built frame (a fold, a date range, some symbols)
  with its provenance unchanged, so views of frames built from the same validated bars align. Bars that were
  sliced, truncated or extended **before** validation are a different validated source with a different
  fingerprint, and are refused even where the shared bars are equal: build both frames from the same validated
  bars and slice the frames instead.
- This is a consistency check on recorded provenance, not a tamper seal: values edited after a build keep the
  recorded fingerprints.

**Causality check** (``check_prefix_invariance``): rebuilding from bars truncated at each cut must reproduce every
earlier feature row exactly and every label known by the cut (``label_end <= cut``), and no other label may
carry a value.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

CONTRACT_VERSION = "of2.i2.feature_label_contract.v1"
OHLCV = ("Open", "High", "Low", "Close", "Volume")
OPTIONAL_COLUMNS = ("QuoteVolume",)
EPOCH = pd.Timestamp(0, tz="UTC")
ROW_COLUMNS = ("decision_time", "symbol", "bar_open", "input_last_open", "available_at")
LABEL_COLUMNS = ("fwd_ret", "y_up", "y_stress")
LABEL_META_COLUMNS = ("bar_open", "entry_open", "exit_open", "horizon", "status", "label_last_input", "label_end")
RESERVED = frozenset(ROW_COLUMNS + LABEL_COLUMNS + LABEL_META_COLUMNS)
OK, MISSING_BAR, ENDPOINT_MISSING, PATH_INCOMPLETE, INSUFFICIENT_FUTURE = (
    "OK", "MISSING_BAR", "ENDPOINT_MISSING", "PATH_INCOMPLETE", "INSUFFICIENT_FUTURE")


class ContractError(ValueError):
    """Input or definition that does not conform to the contract. ``code`` is stable and machine-readable."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _step(interval) -> pd.Timedelta:
    try:
        step = pd.Timedelta(interval)
    except (ValueError, TypeError) as e:
        raise ContractError("BAD_INTERVAL", f"{interval!r}: {e}") from None
    if step <= pd.Timedelta(0):
        raise ContractError("BAD_INTERVAL", f"{interval!r} is not positive")
    return step


def _utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(ts) -> Optional[str]:
    return None if pd.isna(ts) else pd.Timestamp(ts).isoformat()


# ---------------------------------------------------------------------------------------------- bars
@dataclass(frozen=True, eq=False)
class Bars:
    """One symbol's validated bars on the complete calendar grid of its interval (missing bars are NaN rows)."""
    symbol: str
    interval: pd.Timedelta
    grid: pd.DataFrame
    missing: Tuple[pd.Timestamp, ...]
    sha256: str

    @property
    def present(self) -> pd.Series:
        return self.grid["Close"].notna()

    def meta(self) -> Dict[str, Any]:
        idx = self.grid.index
        return {"sha256": self.sha256, "first_open": _iso(idx[0]), "last_open": _iso(idx[-1]),
                "bars_present": int(self.present.sum()), "missing_opens": [_iso(t) for t in self.missing]}


def _parse_timestamps(symbol: str, col: pd.Series) -> pd.DatetimeIndex:
    try:
        if pd.api.types.is_numeric_dtype(col):
            if col.isna().any():
                raise ValueError("missing timestamp")
            ts = pd.to_datetime(col.astype("int64"), unit="ms", utc=True)
        else:
            ts = pd.to_datetime(col, utc=True, format="ISO8601")
    except (ValueError, TypeError, OverflowError) as e:
        raise ContractError("INVALID_TIMESTAMP", f"{symbol}: {e}") from None
    if ts.isna().any():
        raise ContractError("INVALID_TIMESTAMP", f"{symbol}: {int(ts.isna().sum())} unparseable timestamps")
    return pd.DatetimeIndex(ts, name="bar_open")


def validate_bars(symbol: str, df: pd.DataFrame, interval="1d") -> Bars:
    step = _step(interval)
    if not isinstance(df, pd.DataFrame):
        raise ContractError("NOT_A_FRAME", f"{symbol}: {type(df).__name__}")
    absent = [c for c in ("timestamp",) + OHLCV if c not in df.columns]
    if absent:
        raise ContractError("MISSING_COLUMN", f"{symbol}: {absent}")
    if df.empty:
        raise ContractError("NO_BARS", symbol)
    ts = _parse_timestamps(symbol, df["timestamp"])
    dup = ts[ts.duplicated(keep=False)]
    if len(dup):
        raise ContractError("DUPLICATE_BAR", f"{symbol}: {[_iso(t) for t in sorted(set(dup))][:5]}")
    off = (ts - EPOCH) % step
    if (off != pd.Timedelta(0)).any():
        bad = ts[off != pd.Timedelta(0)]
        raise ContractError("MISALIGNED_BAR", f"{symbol}: {[_iso(t) for t in bad[:5]]} not on {step} boundaries")
    cols = list(OHLCV) + [c for c in OPTIONAL_COLUMNS if c in df.columns]
    v = df[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    v.index = ts
    px = v[["Open", "High", "Low", "Close"]]
    bad = (~np.isfinite(v.to_numpy()).all(axis=1)) | (px <= 0).any(axis=1).to_numpy() | (v["Volume"] < 0).to_numpy() \
        | (v["High"] < px[["Open", "Close", "Low"]].max(axis=1)).to_numpy() \
        | (v["Low"] > px[["Open", "Close"]].min(axis=1)).to_numpy()
    if "QuoteVolume" in v:
        bad |= (v["QuoteVolume"] < 0).to_numpy()
    if bad.any():
        raise ContractError("INVALID_BAR", f"{symbol}: {[_iso(t) for t in ts[bad][:5]]}")
    v = v.sort_index()
    fingerprint = _sha(_canonical({"contract": CONTRACT_VERSION, "symbol": symbol, "interval": str(step),
                                   "columns": cols}) + v.index.asi8.tobytes() + v.to_numpy(np.float64).tobytes())
    full = pd.date_range(v.index[0], v.index[-1], freq=step, name="bar_open")
    grid = v.reindex(full)
    missing = tuple(full[~full.isin(v.index)])
    return Bars(symbol=symbol, interval=step, grid=grid, missing=missing, sha256=fingerprint)


# ---------------------------------------------------------------------------------------------- feature definitions
@dataclass(frozen=True)
class FeatureDef:
    name: str
    version: int
    scope: str                        # "symbol": fn(grid, **params); "market": fn(closes, reference, **params)
    window: int                       # bars consumed, ending at (and including) the decision bar
    fn: Callable
    params: Tuple[Tuple[str, Any], ...] = field(default_factory=tuple)

    def kwargs(self) -> Dict[str, Any]:
        return dict(self.params)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "version": self.version, "scope": self.scope, "window": self.window,
                "params": self.kwargs(), "source_sha256": _sha(inspect.getsource(self.fn).encode("utf-8"))}


def sym_log_return(g: pd.DataFrame, n: int) -> pd.Series:
    c = g["Close"]
    return np.log(c / c.shift(n))


def sym_ma_dist(g: pd.DataFrame, n: int) -> pd.Series:
    c = g["Close"]
    return np.log(c / c.rolling(n, min_periods=n).mean())


def sym_ma_slope(g: pd.DataFrame, n: int, lag: int) -> pd.Series:
    s = g["Close"].rolling(n, min_periods=n).mean()
    return np.log(s / s.shift(lag))


def sym_vol_ratio(g: pd.DataFrame, short: int, long: int) -> pd.Series:
    lr = np.log(g["Close"] / g["Close"].shift(1))
    return lr.rolling(short, min_periods=short).std() / lr.rolling(long, min_periods=long).std()


def sym_volume_ratio(g: pd.DataFrame, short: int, long: int) -> pd.Series:
    qv = g["QuoteVolume"] if "QuoteVolume" in g.columns else g["Close"] * g["Volume"]
    return np.log(qv.rolling(short, min_periods=short).mean() / qv.rolling(long, min_periods=long).mean())


def mkt_ref_return(closes: pd.DataFrame, reference: str, n: int) -> pd.Series:
    c = closes[reference]
    return np.log(c / c.shift(n))


def mkt_ref_ma_dist(closes: pd.DataFrame, reference: str, n: int) -> pd.Series:
    c = closes[reference]
    return np.log(c / c.rolling(n, min_periods=n).mean())


def mkt_ref_vol(closes: pd.DataFrame, reference: str, n: int) -> pd.Series:
    c = closes[reference]
    return np.log(c / c.shift(1)).rolling(n, min_periods=n).std()


def mkt_ref_drawdown(closes: pd.DataFrame, reference: str, n: int) -> pd.Series:
    c = closes[reference]
    return c / c.rolling(n, min_periods=n).max() - 1


def mkt_breadth_ma(closes: pd.DataFrame, reference: str, n: int) -> pd.Series:
    sma = closes.rolling(n, min_periods=n).mean()
    return (closes > sma).astype(float).where(sma.notna()).mean(axis=1)


def _fd(name, scope, window, fn, **params) -> FeatureDef:
    return FeatureDef(name=name, version=1, scope=scope, window=window, fn=fn, params=tuple(sorted(params.items())))


DEFAULT_FEATURES: Tuple[FeatureDef, ...] = (
    _fd("ret_5", "symbol", 6, sym_log_return, n=5),
    _fd("ret_20", "symbol", 21, sym_log_return, n=20),
    _fd("ret_60", "symbol", 61, sym_log_return, n=60),
    _fd("ma200_dist", "symbol", 200, sym_ma_dist, n=200),
    _fd("ma50_slope", "symbol", 60, sym_ma_slope, n=50, lag=10),
    _fd("vol_ratio", "symbol", 101, sym_vol_ratio, short=20, long=100),
    _fd("volume_ratio", "symbol", 100, sym_volume_ratio, short=20, long=100),
    _fd("btc_ret_20", "market", 21, mkt_ref_return, n=20),
    _fd("btc_ret_60", "market", 61, mkt_ref_return, n=60),
    _fd("btc_ma200_dist", "market", 200, mkt_ref_ma_dist, n=200),
    _fd("btc_vol_20", "market", 21, mkt_ref_vol, n=20),
    _fd("btc_dd_90", "market", 90, mkt_ref_drawdown, n=90),
    _fd("breadth_ma50", "market", 50, mkt_breadth_ma, n=50),
)


def check_defs(defs: Sequence[FeatureDef]) -> None:
    names = [d.name for d in defs]
    if not names:
        raise ContractError("NO_FEATURES", "empty feature set")
    if len(set(names)) != len(names):
        raise ContractError("DUPLICATE_FEATURE", str(sorted({n for n in names if names.count(n) > 1})))
    for d in defs:
        if d.name in RESERVED:
            raise ContractError("RESERVED_NAME", f"{d.name!r} is a row or label column")
        if d.scope not in ("symbol", "market"):
            raise ContractError("BAD_SCOPE", f"{d.name}: {d.scope!r}")
        if not (isinstance(d.version, int) and d.version >= 1 and isinstance(d.window, int) and d.window >= 1):
            raise ContractError("BAD_DEFINITION", f"{d.name}: version and window must be positive integers")


def feature_set_sha256(defs: Sequence[FeatureDef] = DEFAULT_FEATURES) -> str:
    check_defs(defs)
    return _sha(_canonical({"contract": CONTRACT_VERSION, "features": [d.describe() for d in defs]}))


@dataclass(frozen=True, eq=False)
class FeatureFrame:
    values: pd.DataFrame              # index (decision_time, symbol); row columns then feature columns
    meta: Dict[str, Any]

    @property
    def names(self) -> List[str]:
        return [f["name"] for f in self.meta["features"]]


def _as_series(d: FeatureDef, out, index: pd.DatetimeIndex) -> pd.Series:
    s = out if isinstance(out, pd.Series) else pd.Series(np.asarray(out, dtype=float), index=index)
    if len(s) != len(index) or not s.index.equals(index):
        raise ContractError("FEATURE_SHAPE", f"{d.name}: output is not aligned to the bar grid")
    return s.astype(float).replace([np.inf, -np.inf], np.nan)


def _common(bars: Mapping[str, Bars]) -> Tuple[pd.Timedelta, pd.DatetimeIndex]:
    if not bars:
        raise ContractError("NO_BARS", "no symbols")
    for k, b in bars.items():
        if not isinstance(b, Bars):
            raise ContractError("NOT_VALIDATED", f"{k}: pass validate_bars output")
        if k != b.symbol:
            raise ContractError("SYMBOL_MISMATCH", f"key {k!r} holds bars of {b.symbol!r}")
    steps = {b.interval for b in bars.values()}
    if len(steps) != 1:
        raise ContractError("INTERVAL_MISMATCH", str(sorted(str(s) for s in steps)))
    step = steps.pop()
    start = min(b.grid.index[0] for b in bars.values())
    end = max(b.grid.index[-1] for b in bars.values())
    return step, pd.date_range(start, end, freq=step, name="bar_open")


def build_features(bars: Mapping[str, Bars], defs: Sequence[FeatureDef] = DEFAULT_FEATURES,
                   reference: str = "BTCUSDT") -> FeatureFrame:
    check_defs(defs)
    step, cal = _common(bars)
    sym_defs = [d for d in defs if d.scope == "symbol"]
    mkt_defs = [d for d in defs if d.scope == "market"]
    if mkt_defs and reference not in bars:
        raise ContractError("NO_REFERENCE", f"market features need {reference!r} bars")
    grids = {s: bars[s].grid.reindex(cal) for s in sorted(bars)}
    closes = pd.DataFrame({s: g["Close"] for s, g in grids.items()}, index=cal)
    market = pd.DataFrame({d.name: _as_series(d, d.fn(closes, reference, **d.kwargs()), cal) for d in mkt_defs},
                          index=cal)
    names = [d.name for d in defs]
    parts = []
    for s, g in grids.items():
        f = pd.DataFrame({d.name: _as_series(d, d.fn(g, **d.kwargs()), cal) for d in sym_defs}, index=cal)
        f = f.join(market) if mkt_defs else f
        f = f.loc[g["Close"].notna().to_numpy(), names]           # decisions only at bars that exist
        bar_open = f.index
        any_value = f.notna().any(axis=1).to_numpy()
        # every window ends at the decision bar, so a row with any value consumed that bar and nothing later
        last = pd.Series(pd.NaT, index=bar_open, dtype="datetime64[ns, UTC]")
        last[any_value] = bar_open[any_value]
        f.insert(0, "available_at", last + step)
        f.insert(0, "input_last_open", last)
        f.insert(0, "bar_open", bar_open)
        f.insert(0, "symbol", s)
        f.insert(0, "decision_time", bar_open + step)
        parts.append(f.reset_index(drop=True))
    values = pd.concat(parts, ignore_index=True).sort_values(["decision_time", "symbol"], kind="mergesort")
    late = values["available_at"].notna() & (values["available_at"] > values["decision_time"])
    if late.any():
        raise ContractError("LOOKAHEAD", f"{int(late.sum())} rows use inputs completed after their decision time")
    values = values.set_index(["decision_time", "symbol"])
    meta = {"contract": CONTRACT_VERSION, "kind": "features", "interval": str(step), "reference": reference,
            "feature_set_sha256": feature_set_sha256(defs), "features": [d.describe() for d in defs],
            "inputs": {s: bars[s].meta() for s in sorted(bars)}}
    return FeatureFrame(values=values, meta=meta)


# ---------------------------------------------------------------------------------------------- labels
@dataclass(frozen=True)
class LabelSpec:
    horizon: int = 20                 # bars from the entry open to the exit open (ml_lab.HORIZON)
    entry_lag: int = 1                # entry at the open of the bar after the decision bar
    up_cost: float = 0.005            # ml_lab.UP_COST
    stress_dd: float = -0.20          # ml_lab.STRESS_DD
    require_complete_window: bool = True
    version: int = 1

    def check(self) -> None:
        if not (isinstance(self.horizon, int) and self.horizon >= 1 and isinstance(self.entry_lag, int)
                and self.entry_lag >= 1):
            raise ContractError("BAD_LABEL_SPEC", "horizon and entry_lag must be integers >= 1")


def label_spec_sha256(spec: LabelSpec = LabelSpec()) -> str:
    spec.check()
    return _sha(_canonical({"contract": CONTRACT_VERSION, "spec": spec.__dict__,
                            "source_sha256": _sha(inspect.getsource(_label_rows).encode("utf-8"))}))


@dataclass(frozen=True, eq=False)
class LabelFrame:
    values: pd.DataFrame              # index (decision_time, symbol); never joined into features
    meta: Dict[str, Any]


def _label_rows(b: Bars, spec: LabelSpec) -> pd.DataFrame:
    g, step = b.grid, b.interval
    idx, n = g.index, len(g)
    present = g["Close"].notna().to_numpy()
    o, lo = g["Open"].to_numpy(float), g["Low"].to_numpy(float)
    i = np.flatnonzero(present)                                       # decision bars
    e, x = i + spec.entry_lag, i + spec.entry_lag + spec.horizon      # entry and exit positions (calendar bars)
    inside = x < n
    missing_cum = np.concatenate([[0], np.cumsum(~present)])

    def gaps(a, z):                                                   # missing bars in positions a .. z inclusive
        a, z = np.minimum(a, n), np.minimum(z, n - 1)
        return missing_cum[z + 1] - missing_cum[a]

    pres = np.concatenate([present, [False]])
    endpoints = inside & pres[np.minimum(e, n)] & pres[np.minimum(x, n)]
    path = inside & (gaps(e, x - 1) == 0)                             # entry .. exit-1 all present (y_stress)
    complete = inside & (gaps(e, x) == 0)
    if spec.require_complete_window:
        fwd_ok, stress_ok = complete, complete
    else:
        fwd_ok, stress_ok = endpoints, endpoints & path               # every label needs its window's endpoints
    xs, es = np.minimum(x, n - 1), np.minimum(e, n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fwd = np.where(fwd_ok, np.log(o[xs] / o[es]), np.nan)
    path_min = pd.Series(lo).rolling(spec.horizon, min_periods=spec.horizon).min().to_numpy()
    mn = np.where(stress_ok, path_min[np.maximum(xs - 1, 0)] / o[es] - 1, np.nan)
    status = np.full(i.size, OK, dtype=object)
    if spec.require_complete_window:
        status[inside & ~complete] = MISSING_BAR
    else:
        status[inside & endpoints & ~path] = PATH_INCOMPLETE
        status[inside & ~endpoints] = ENDPOINT_MISSING
    status[~inside] = INSUFFICIENT_FUTURE
    nat = pd.Series(pd.NaT, index=range(i.size), dtype="datetime64[ns, UTC]")
    exit_open = pd.Series(idx[0] + (x * step), index=nat.index)
    # availability from the bars actually consumed: an open is known at its open time; a low at its bar's close
    fwd_known = exit_open.where(fwd_ok, pd.NaT)
    stress_last = pd.Series(idx[0] + ((x - 1) * step), index=nat.index)
    stress_known = (stress_last + step).where(stress_ok, pd.NaT)
    last_input = pd.concat([exit_open.where(fwd_ok, pd.NaT), stress_last.where(stress_ok, pd.NaT)], axis=1).max(axis=1)
    label_end = pd.concat([fwd_known, stress_known], axis=1).max(axis=1)
    bar_open = pd.Series(idx[i], index=nat.index)
    out = pd.DataFrame({
        "decision_time": bar_open + step, "symbol": b.symbol, "bar_open": bar_open,
        "entry_open": pd.Series(idx[0] + (e * step), index=nat.index), "exit_open": exit_open,
        "horizon": spec.horizon, "status": status,
        "label_last_input": last_input.astype("datetime64[ns, UTC]"), "label_end": label_end.astype("datetime64[ns, UTC]"),
        "fwd_ret": fwd, "y_up": np.where(fwd_ok, (fwd > spec.up_cost).astype(float), np.nan),
        "y_stress": np.where(stress_ok, (mn < spec.stress_dd).astype(float), np.nan)})
    return out


def build_labels(bars: Mapping[str, Bars], spec: LabelSpec = LabelSpec()) -> LabelFrame:
    spec.check()
    step, _ = _common(bars)
    rows = [_label_rows(bars[s], spec) for s in sorted(bars)]
    values = pd.concat(rows, ignore_index=True).sort_values(["decision_time", "symbol"], kind="mergesort")
    early = values["label_end"].notna() & (values["label_end"] <= values["decision_time"])
    if early.any():
        raise ContractError("LABEL_NOT_FUTURE", f"{int(early.sum())} labels known at or before their decision")
    values = values.set_index(["decision_time", "symbol"])
    meta = {"contract": CONTRACT_VERSION, "kind": "labels", "interval": str(step), "spec": dict(spec.__dict__),
            "label_spec_sha256": label_spec_sha256(spec), "inputs": {s: bars[s].meta() for s in sorted(bars)}}
    return LabelFrame(values=values, meta=meta)


# ---------------------------------------------------------------------------------------------- folds and views
def _embargo(embargo) -> pd.Timedelta:
    return pd.Timedelta(days=embargo) if isinstance(embargo, (int, np.integer)) else pd.Timedelta(embargo)


def train_eligible(labels: LabelFrame, target: str, test_start, embargo) -> pd.Series:
    """Rows whose ``target`` exists and whose true label end is strictly before ``test_start - embargo``."""
    if not isinstance(labels, LabelFrame) or labels.meta.get("kind") != "labels":
        raise ContractError("NOT_LABELS", "train eligibility needs a LabelFrame from build_labels")
    if target not in LABEL_COLUMNS:
        raise ContractError("UNKNOWN_TARGET", target)
    v = labels.values
    cut = _utc(test_start) - _embargo(embargo)
    return v[target].notna() & v["label_end"].notna() & (v["label_end"] < cut)


def in_test_window(frame, test_start, test_end) -> pd.Series:
    """Rows decided inside the test window: ``test_start <= decision_time < test_end``."""
    v = frame.values
    t = v.index.get_level_values("decision_time")
    return pd.Series((t >= _utc(test_start)) & (t < _utc(test_end)), index=v.index)


def select(frame, keep):
    """Rows of a built frame (``keep``: a boolean mask over its rows) as a frame of the same kind. The provenance
    is carried unchanged, so views of frames built from the same validated bars still align."""
    if not isinstance(frame, (FeatureFrame, LabelFrame)):
        raise ContractError("NOT_A_CONTRACT_FRAME", "pass a FeatureFrame or a LabelFrame")
    v = frame.values
    if isinstance(keep, pd.Series):
        if not keep.index.equals(v.index):
            raise ContractError("BAD_SELECTION", "the mask is not indexed like the frame's rows")
        keep = keep.to_numpy()
    mask = np.asarray(keep)
    if mask.dtype != bool or mask.shape != (len(v),):
        raise ContractError("BAD_SELECTION", "the mask must hold one boolean per row")
    return type(frame)(values=v.loc[mask].copy(), meta=dict(frame.meta))


def _recorded_inputs(frame, what: str) -> Dict[str, str]:
    inputs = frame.meta.get("inputs")
    if not isinstance(inputs, Mapping):
        raise ContractError("NO_PROVENANCE", f"the {what} record no input fingerprints")
    out = {}
    for s, m in inputs.items():
        h = m.get("sha256") if isinstance(m, Mapping) else None
        if not (isinstance(h, str) and len(h) == 64):
            raise ContractError("NO_PROVENANCE", f"the {what} record no valid input fingerprint for {s!r}")
        out[s] = h
    return out


def joined_inputs(features: FeatureFrame, labels: LabelFrame, symbols: Iterable[str]) -> Dict[str, str]:
    """``{symbol: bars SHA-256}`` for ``symbols``, the symbols whose feature and label rows are to be joined.
    Refused unless both frames come from this contract version and record the same validated bars for each."""
    for frame, what in ((features, "features"), (labels, "labels")):
        if frame.meta.get("contract") != CONTRACT_VERSION:
            raise ContractError("CONTRACT_MISMATCH", f"the {what} are of contract {frame.meta.get('contract')!r}, "
                                                     f"not {CONTRACT_VERSION!r}")
    f_in, l_in = _recorded_inputs(features, "features"), _recorded_inputs(labels, "labels")
    symbols = sorted(set(symbols))
    for got, what in ((f_in, "features"), (l_in, "labels")):
        absent = [s for s in symbols if s not in got]
        if absent:
            raise ContractError("NO_PROVENANCE", f"the {what} record no input fingerprint for {absent}")
    differ = [s for s in symbols if f_in[s] != l_in[s]]
    if differ:
        shown = "; ".join(f"{s}: features {f_in[s][:12]} vs labels {l_in[s][:12]}" for s in differ[:5])
        raise ContractError("INPUT_MISMATCH", f"features and labels were built from different validated bars for "
                                              f"{len(differ)} joined symbol(s): {shown}")
    return {s: f_in[s] for s in symbols}


def aligned(features: FeatureFrame, labels: LabelFrame, target: str) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Feature values (X), one label (y) and its label end, on the common index. X never holds label columns.
    Refused (``INPUT_MISMATCH``) unless every symbol in the joined rows was built from the same validated bars in
    both frames; see ``joined_inputs``."""
    if not isinstance(features, FeatureFrame) or features.meta.get("kind") != "features":
        raise ContractError("NOT_FEATURES", "pass a FeatureFrame from build_features")
    if not isinstance(labels, LabelFrame) or labels.meta.get("kind") != "labels":
        raise ContractError("NOT_LABELS", "pass a LabelFrame from build_labels")
    if target not in LABEL_COLUMNS:
        raise ContractError("UNKNOWN_TARGET", target)
    if features.meta["interval"] != labels.meta["interval"]:
        raise ContractError("INTERVAL_MISMATCH", f"{features.meta['interval']} vs {labels.meta['interval']}")
    names = features.names
    overlap = set(names) & set(labels.values.columns)
    if overlap:
        raise ContractError("FEATURE_LABEL_OVERLAP", str(sorted(overlap)))
    idx = features.values.index.intersection(labels.values.index, sort=False).sort_values()
    joined_inputs(features, labels, idx.get_level_values("symbol").unique())
    x = features.values.loc[idx, names].copy()
    return x, labels.values.loc[idx, target].copy(), labels.values.loc[idx, "label_end"].copy()


# ---------------------------------------------------------------------------------------------- causality check
def _same(a: pd.DataFrame, b: pd.DataFrame, atol: float = 1e-12) -> bool:
    if not (a.index.equals(b.index) and list(a.columns) == list(b.columns)):
        return False
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            xa, ya = x.to_numpy(float), y.to_numpy(float)
            if not (np.array_equal(np.isnan(xa), np.isnan(ya))
                    and np.allclose(xa[~np.isnan(xa)], ya[~np.isnan(ya)], rtol=0, atol=atol)):
                return False
        elif not x.equals(y):
            return False
    return True


def check_prefix_invariance(raw: Mapping[str, pd.DataFrame], cuts: Iterable, interval="1d",
                            defs: Sequence[FeatureDef] = DEFAULT_FEATURES, reference: str = "BTCUSDT",
                            spec: LabelSpec = LabelSpec()) -> Dict[str, Any]:
    """Rebuild from bars truncated at each cut (bars opened at or before it). Earlier feature rows must be
    identical, and so must every label whose exit opened at or before the cut. Raises NOT_PREFIX_INVARIANT."""
    full_bars = {s: validate_bars(s, df, interval) for s, df in raw.items()}
    use_market = any(d.scope == "market" for d in defs)
    F = build_features(full_bars, defs, reference).values
    L = build_labels(full_bars, spec).values
    checked = []
    for cut in cuts:
        cut = _utc(cut)
        part = {}
        for s, df in raw.items():
            keep = _parse_timestamps(s, df["timestamp"]) <= cut
            if keep.any():
                part[s] = validate_bars(s, df.loc[keep], interval)
        if not part or (use_market and reference not in part):
            continue
        Fp = build_features(part, defs, reference).values
        Ff = F[F["bar_open"] <= cut]
        Ff = Ff[Ff.index.get_level_values("symbol").isin(list(part))]
        if not _same(Fp, Ff):
            raise ContractError("NOT_PREFIX_INVARIANT", f"feature rows up to {_iso(cut)} change when later bars "
                                                        f"are removed")
        Lp = build_labels(part, spec).values
        # labels the full data says are known by the cut must be identical (values, status, consumed inputs and
        # label end); every other row must carry no label yet. Its status may differ: a bar missing at the very
        # end of the truncated history is indistinguishable from one that has not arrived (INSUFFICIENT_FUTURE)
        known_full = L[L["label_end"].notna() & (L["label_end"] <= cut)
                       & L.index.get_level_values("symbol").isin(list(part))]
        if not _same(Lp.loc[Lp.index.isin(known_full.index)], known_full):
            raise ContractError("NOT_PREFIX_INVARIANT", f"labels known by {_iso(cut)} change when later bars are "
                                                        f"removed")
        pending = Lp.loc[~Lp.index.isin(known_full.index)]
        if pending[list(LABEL_COLUMNS)].notna().any().any() or pending["label_end"].notna().any():
            raise ContractError("NOT_PREFIX_INVARIANT", f"labels not yet known at {_iso(cut)} carry values")
        checked.append({"cut": _iso(cut), "feature_rows": int(len(Fp)), "labels_known": int(len(known_full))})
    return {"contract": CONTRACT_VERSION, "cuts": checked}
