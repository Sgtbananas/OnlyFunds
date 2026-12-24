"""Market data access: the selected venue's public data (read-only) with a separate local CSV cache for each venue.

``fetch_klines`` pulls completed candles from an active venue. When the network is
unavailable it falls back to the most recent cached copy, and says so via
``df.attrs["source"]`` so the UI can show where data came from.

Trust boundary: one clock reading and one venue are fixed for a whole request. Exchange responses and saved
files are checked row by row before any sort, merge, limit or save. A malformed, future or unfinished saved
candle refuses the whole file: it is never repaired, dropped, overwritten, moved or deleted. Where the same
completed candle is both saved and in the response, the exchange's row replaces the saved one.

Saved history is reused after a restart. Completed candles missing inside it (an outage longer than one newest-only
request, or holes) are requested from the same venue's bounded historical range read, newest first, at most
``RECOVERY_MAX_REQUESTS`` per call and only within ``RECOVERY_HORIZON_BARS`` of the newest fresh candle. Every
recovered row is checked before it is merged; nothing is ever invented, and candles the venue does not return stay
missing and are reported in ``df.attrs["history"]``. Saving takes a cross-process write lock, re-reads the saved file
inside it and keeps candles another process saved meanwhile.
"""
from __future__ import annotations

import contextlib
import csv
import inspect
import logging
import os
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from core import venues
# shared interval table and candle checks; the CoinEx client is never created
from core.coinex_client import (CandleDataError, _validated_candles, candle_clock, candle_interval_ms, describe_kind,
                                klines_to_frame)
from core.indicators import add_indicators, validate_ohlcv  # re-exported

logger = logging.getLogger(__name__)

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE_DIR = os.path.join(APP_ROOT, "data", "cache")
DEFAULT_PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "LTCUSDT", "BNBUSDT"]

RECOVERY_HORIZON_BARS = 3000   # only candle times this close to the newest fresh candle are requested
RECOVERY_MAX_REQUESTS = 2      # range requests per fetch_klines call; the rest waits for later calls
RECOVERY_RETRY_S = 300.0       # pause for one venue, pair and interval after a failed or refused range response
GAP_REPORT_LIMIT = 20          # gaps listed in attrs["history"]; the counts always cover every gap
CACHE_LOCK_TIMEOUT_S = 10.0    # longest wait for another writer of the same saved file; then the save fails visibly
MIN_CANDLE_MS = 1_230_768_000_000   # 2009-01-01T00:00:00Z
_CANDLE_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
_recovery_lock = threading.Lock()
_recovery_state: Dict[Tuple[str, str, str], Dict[str, Any]] = {}   # this process only: nothing about it is saved
_path_locks: Dict[str, threading.Lock] = {}

_client: Optional[Any] = None   # the active venue's read-only market-data client, created on first use
_client_venue: Optional[str] = None


_client_lock = threading.Lock()


def get_client(venue: Optional[str] = None) -> Any:
    """Return a client for one captured venue, independently of later UI selections."""
    global _client, _client_venue
    selected = venues.PAPER_DATA_VENUE if venue is None else venues.normalise(venue)
    with _client_lock:
        if _client is not None and _client_venue in (None, selected):
            return _client
        if venue is None or selected not in venues.PAPER_VENUES:
            venues.require_active(selected, "live market data")
        if selected == "binance":
            from core import binance_market_client as source
            client = source.BinanceMarketClient()
        else:
            from core import nonkyc_client as source
            client = source.NonKYCPublicClient()
        _client, _client_venue = client, selected
        return client


def venue_min_notional(floor: float, pairs: Optional[List[str]] = None, *,
                       client: Optional[Any] = None, venue: Optional[str] = None) -> float:
    """The paper order minimum: the configured floor or the selected venue's own minimum, whichever is larger."""
    try:
        minimum = getattr(client if client is not None else get_client(venue), "minimum_notional", None)
    except venues.VenueUnavailable:
        return float(floor)
    if minimum is None:
        return float(floor)
    try:
        return max(float(floor), float(minimum(pairs)))
    except Exception as exc:
        from core.binance_market_client import DEFAULT_MIN_NOTIONAL
        logger.warning("venue minimum unavailable (%s); using %s USDT", type(exc).__name__, DEFAULT_MIN_NOTIONAL)
        return max(float(floor), DEFAULT_MIN_NOTIONAL)


def get_trading_pairs() -> List[str]:
    try:
        from utils.config import load_config
        pairs = load_config().trading_pairs
        if pairs and isinstance(pairs, list):
            return pairs
    except Exception:
        pass
    return list(DEFAULT_PAIRS)


TRADING_PAIRS = get_trading_pairs()


def cache_dir(venue: Optional[str] = None) -> str:
    selected = venues.PAPER_DATA_VENUE if venue is None else venue
    root = os.environ.get("OF2_CACHE_DIR")
    if root:
        return os.path.join(root, selected) if selected in venues.PAPER_VENUES else root
    return os.path.join(CACHE_DIR, selected)


def _cache_path(pair: str, interval: str, venue: Optional[str] = None) -> str:
    return os.path.join(cache_dir(venue), f"{pair}_{interval}.csv")


class CandleCacheError(CandleDataError):
    """A saved candle file that cannot be trusted. It is refused and left exactly as it is."""


_REQUIRED = {"timestamp": "timestamp", "created_at": "created_at", "Open": "open", "High": "high", "Low": "low",
             "Close": "close", "Volume": "volume"}
_COLUMNS = dict(_REQUIRED, Value="value")          # saved column -> the candle checker's field name
_PAIR = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # the pair is part of a file name
_INTEGER = re.compile(r"[0-9]{1,18}")
_UTC_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,9})?(\+00:00|Z)")


def _check_request(pair: Any, interval: Any, limit: Any, where: str) -> int:
    """Interval length in milliseconds, after checking the pair, interval and row limit."""
    if not isinstance(pair, str) or not _PAIR.fullmatch(pair):
        raise ValueError(f"{where}: pair is not a plain market name ({describe_kind(pair)})")
    step_ms = candle_interval_ms(interval, f"{where}: {pair}")
    if limit is not None:
        try:
            usable = not isinstance(limit, (bool, str)) and int(limit) == limit and limit > 0
        except (TypeError, ValueError, OverflowError):
            usable = False
        if not usable:
            raise ValueError(f"{where}: {pair} {interval}: limit must be a whole number above zero ({describe_kind(limit)})")
    return step_ms


def _check_columns(columns: List[Any], context: str) -> None:
    names = [c for c in columns if isinstance(c, str)]
    missing = [c for c in _REQUIRED if c not in names]
    extra = sum(c not in _COLUMNS for c in columns)
    repeated = len(columns) - len(set(columns))
    if missing or extra or repeated:
        raise CandleDataError(f"{context}: columns are not the candle columns (missing {missing or 'none'}, {extra} unexpected, "
                              f"{repeated} repeated)")


def _check_completed(rows: List[Dict[str, Any]], step_ms: int, now_ms: int, context: str) -> None:
    """A candle whose close equals the clock is completed."""
    for i, row in enumerate(rows):
        stamp = row["created_at"]
        if stamp > now_ms:
            raise CandleDataError(f"{context} row {i} (timestamp {stamp}): future candle, opens {stamp - now_ms} ms after the "
                                  f"clock {now_ms}")
        if stamp + step_ms > now_ms:
            raise CandleDataError(f"{context} row {i} (timestamp {stamp}): incomplete candle, closes {stamp + step_ms - now_ms} ms "
                                  f"after the clock {now_ms}")


def _check_frame(df: Any, step_ms: int, now_ms: int, context: str) -> None:
    """Every row of an in-memory candle table, in the order received. Nothing is converted, dropped or repaired."""
    if not isinstance(df, pd.DataFrame):
        raise CandleDataError(f"{context}: expected a candle table, got {describe_kind(df)}")
    columns = list(df.columns)
    _check_columns(columns, context)
    if df.empty:
        raise CandleDataError(f"{context}: no candle rows")
    fields = [c for c in columns if c != "timestamp"]
    for name in fields:
        if pd.api.types.is_bool_dtype(df[name]) or not pd.api.types.is_numeric_dtype(df[name]):
            raise CandleDataError(f"{context}: {name} column is not numeric ({df[name].dtype})")
    if not pd.api.types.is_integer_dtype(df["created_at"]):
        raise CandleDataError(f"{context}: created_at column is not whole milliseconds ({df['created_at'].dtype})")
    if not isinstance(df["timestamp"].dtype, pd.DatetimeTZDtype) or str(df["timestamp"].dt.tz) != "UTC":
        raise CandleDataError(f"{context}: timestamp column is not UTC time ({df['timestamp'].dtype})")
    rows = [dict(zip((_COLUMNS[c] for c in fields), values)) for values in zip(*(df[c].tolist() for c in fields))]
    rows = _validated_candles(rows, context)
    expected = pd.to_datetime([r["created_at"] for r in rows], unit="ms", utc=True)
    for i, (got, want) in enumerate(zip(df["timestamp"].tolist(), expected)):
        if got != want:      # NaT is never equal
            raise CandleDataError(f"{context} row {i} (timestamp {rows[i]['created_at']}): timestamp column does not match created_at")
    _check_completed(rows, step_ms, now_ms, context)


def _saved_number(text: str) -> Any:
    return int(text) if _INTEGER.fullmatch(text) else float(text)


def _read_saved(path: str, step_ms: int, now_ms: int, context: str) -> Optional[pd.DataFrame]:
    """The whole saved file, checked as text so nothing is guessed or coerced. None if there is no file."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            table = list(csv.reader(f, strict=True))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, csv.Error) as exc:
        raise CandleDataError(f"{context}: the file cannot be read ({type(exc).__name__})") from exc
    if not table:
        raise CandleDataError(f"{context}: the file is empty")
    columns, body = table[0], table[1:]
    _check_columns(columns, context)
    if not body:
        raise CandleDataError(f"{context}: no candle rows")
    records = []
    for i, cells in enumerate(body):
        if len(cells) != len(columns):
            raise CandleDataError(f"{context} row {i}: expected {len(columns)} cells, got {len(cells)}")
        records.append({_COLUMNS[c]: cell for c, cell in zip(columns, cells)})
    rows = _validated_candles(records, context)
    for i, (record, row) in enumerate(zip(records, rows)):
        text, want = record["timestamp"], pd.Timestamp(row["created_at"], unit="ms", tz="UTC")
        if text == str(want):
            continue
        try:
            same = bool(_UTC_TEXT.fullmatch(text)) and pd.Timestamp(text) == want
        except ValueError:
            same = False
        if not same:
            raise CandleDataError(f"{context} row {i} (timestamp {row['created_at']}): timestamp column does not match created_at "
                                  f"({describe_kind(text)})")
    _check_completed(rows, step_ms, now_ms, context)
    return klines_to_frame([{k: v if k == "created_at" else _saved_number(v) for k, v in row.items()} for row in rows],
                           context=context)


def save_data(df: pd.DataFrame, pair: str, interval: str = "5m", *, venue: Optional[str] = None,
              now_ms: Optional[int] = None) -> None:
    """Save a fully checked candle table. Nothing is written if any row is refused."""
    selected = venues.PAPER_DATA_VENUE if venue is None else venue
    step_ms = _check_request(pair, interval, None, "core.core_data.save_data")
    path = _cache_path(pair, interval, selected)
    context = f"core.core_data.save_data: {selected} {pair} {interval}: {path}"
    _check_frame(df, step_ms, candle_clock(now_ms, context), context)
    os.makedirs(cache_dir(selected), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"   # two writers never share a half-written file
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):      # only left behind by a failed write, which is still raised
            try:
                os.remove(tmp)
            except OSError as exc:
                logger.error("core.core_data.save_data: %s %s %s: could not remove %s (%s)", selected, pair, interval,
                             tmp, exc)


def load_cached(pair: str, interval: str = "5m", limit: Optional[int] = None, *,
                venue: Optional[str] = None, now_ms: Optional[int] = None) -> pd.DataFrame:
    """Saved completed candles, oldest first; an empty table if nothing is saved. A file with any malformed,
    repeated, future or unfinished row raises ``CandleCacheError`` and is left untouched."""
    selected = venues.PAPER_DATA_VENUE if venue is None else venue
    step_ms = _check_request(pair, interval, limit, "core.core_data.load_cached")
    path = _cache_path(pair, interval, selected)
    context = f"core.core_data.load_cached: {selected} {pair} {interval}: {path}"
    now_ms = candle_clock(now_ms, context)
    try:
        df = _read_saved(path, step_ms, now_ms, context)
    except CandleDataError as exc:
        raise CandleCacheError(str(exc)) from exc
    if df is None:
        return pd.DataFrame()
    if limit is not None:
        df = df.tail(int(limit)).reset_index(drop=True)
    df.attrs["source"], df.attrs["venue"] = "cache", selected
    return df


def _cache_fallback(failure: Exception, what: str, pair: str, interval: str, limit: int, *, venue: str,
                    now_ms: int) -> pd.DataFrame:
    """Saved candles after ``failure``, labelled with it. The failure is raised if nothing is saved."""
    detail = f"{type(failure).__name__}: {failure}"
    try:
        cached = load_cached(pair, interval, limit, venue=venue, now_ms=now_ms)
    except CandleCacheError as exc:
        logger.error("%s for %s %s %s (%s) and the saved candles are unusable (%s)", what, venue, pair, interval, detail, exc)
        raise CandleCacheError(f"core.core_data.fetch_klines: {venue} {pair} {interval}: {what} ({detail}) and the saved candles "
                               f"are unusable: {exc}") from failure
    if cached.empty:
        raise failure
    logger.warning("%s for %s %s %s (%s); using cache", what, venue, pair, interval, detail)
    cached.attrs["fetch_error"] = detail
    return cached


def fetch_klines(pair: str, interval: str = "5m", limit: int = 1000, use_cache_fallback: bool = True,
                 client: Optional[Any] = None, *, venue: Optional[str] = None,
                 now_ms: Optional[int] = None) -> pd.DataFrame:
    """Completed candles with a clock, source and cache fixed for the entire request.

    A refused response falls back to checked saved candles (``attrs["source"] == "cache"``, with
    ``attrs["fetch_error"]``). An unusable saved file refuses the request even when the response is valid."""
    selected = venues.PAPER_DATA_VENUE if venue is None else venue
    where = "core.core_data.fetch_klines"
    step_ms = _check_request(pair, interval, limit, where)
    limit = int(limit)
    now_ms = candle_clock(now_ms, f"{where}: {selected} {pair} {interval}")
    if client is None and _client is None and selected not in venues.PAPER_VENUES:
        # no active venue: saved candles only, never a network call
        cached = load_cached(pair, interval, limit, venue=selected, now_ms=now_ms) if use_cache_fallback else pd.DataFrame()
        if cached.empty:
            get_client(selected)   # raises VenueUnavailable with the reason
        return cached
    client = client if client is not None else get_client(selected)
    if getattr(client, "venue", selected) != selected:
        raise venues.VenueMismatch(selected, "MISMATCH", "Candle client belongs to a different venue")
    accepted = inspect.signature(client.get_klines).parameters.values()
    if not any(p.name == "now_ms" or p.kind is p.VAR_KEYWORD for p in accepted):
        raise TypeError(f"{where}: {selected} {pair} {interval}: {type(client).__name__}.get_klines does not accept the request "
                        "clock (now_ms)")
    try:
        df = client.get_klines(pair, interval=interval, limit=limit, now_ms=now_ms)
        context = f"{where}: {selected} {pair} {interval} response"
        if not isinstance(df, pd.DataFrame):
            raise CandleDataError(f"{context}: expected a candle table, got {describe_kind(df)}")
        if df.attrs.get("venue", selected) != selected:
            raise venues.VenueMismatch(selected, "MISMATCH", "Candle response belongs to a different venue")
        if df.empty:
            raise RuntimeError(f"no candles returned for {pair}")
        if df.attrs.get("completed_only", True) is not True:
            raise CandleDataError(f"{context}: the response does not claim completed candles only")
        _check_frame(df, step_ms, now_ms, context)
    except venues.VenueMismatch:
        raise
    except Exception as exc:
        if not use_cache_fallback:
            raise
        return _cache_fallback(exc, "Live kline fetch failed", pair, interval, limit, venue=selected, now_ms=now_ms)
    try:
        cached = load_cached(pair, interval, venue=selected, now_ms=now_ms)
    except CandleCacheError as exc:
        logger.error("%s: %s %s %s: the exchange response was valid but is refused because the saved candles are unusable (%s)",
                     where, selected, pair, interval, exc)
        raise
    merged, history = _resume_history(client, df, cached, pair, interval, selected, step_ms, now_ms)
    if history["save"]:
        try:
            _commit_history(merged, df, history, pair, interval, selected, now_ms)
        except OSError as exc:       # includes a write lock held too long (TimeoutError)
            if not use_cache_fallback:
                raise
            return _cache_fallback(exc, "Saving fetched candles failed", pair, interval, limit, venue=selected, now_ms=now_ms)
        history["saved"] = True
    out = merged.tail(limit).reset_index(drop=True)
    out.attrs.clear()
    _describe_history(out, df, history, step_ms)
    out.attrs["venue"] = selected
    return out


def _merge_with_cache(df: pd.DataFrame, pair: str, interval: str, *, venue: Optional[str] = None,
                      now_ms: Optional[int] = None) -> pd.DataFrame:
    """Append checked candles only to the cache of the request's captured venue. Both sources have already been
    refused if they repeat a timestamp; a timestamp present in both takes the exchange's row."""
    return _merge_frames(load_cached(pair, interval, venue=venue, now_ms=now_ms), df,
                         f"core.core_data._merge_with_cache: {venue} {pair} {interval}")


def _merge_frames(cached: pd.DataFrame, df: pd.DataFrame, context: str) -> pd.DataFrame:
    """Checked saved and fresh candles by time; where both have a time, the fresh row wins."""
    if cached.empty:
        return df.sort_values("created_at").reset_index(drop=True)
    if set(cached.columns) != set(df.columns):
        raise CandleCacheError(f"{context}: saved columns {list(cached.columns)} do not match the response columns "
                               f"{list(df.columns)}")
    names = list(cached.columns)
    both = cached.merge(df[names], on="created_at", suffixes=("", "_new"))
    revised = sum(any(row[c] != row[c + "_new"] for c in names if c != "created_at") for row in both.to_dict("records"))
    if revised:
        logger.warning("%s: the exchange changed %s completed candle(s) already saved; the exchange's rows replace them",
                       context, revised)
    kept = cached[~cached["created_at"].isin(df["created_at"])]
    return pd.concat([kept, df[names]], ignore_index=True).sort_values("created_at").reset_index(drop=True)


if os.name == "nt":
    import msvcrt

    def _os_lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _os_unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _os_lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _os_unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def _cache_write_lock(path: str, context: str) -> Iterator[None]:
    """One writer at a time for one saved file, across threads and processes. The operating system drops the lock
    when its holder exits, so a crash never leaves it held. Never hold it across a network read."""
    with _recovery_lock:
        local = _path_locks.setdefault(os.path.abspath(path), threading.Lock())
    deadline = time.monotonic() + CACHE_LOCK_TIMEOUT_S
    if not local.acquire(timeout=CACHE_LOCK_TIMEOUT_S):
        raise TimeoutError(f"{context}: another thread held the write lock for {path} for {CACHE_LOCK_TIMEOUT_S} s")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path + ".lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            while True:
                try:
                    _os_lock(fd)
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{context}: another process held the write lock for {path} for "
                                           f"{CACHE_LOCK_TIMEOUT_S} s ({type(exc).__name__})") from None
                    time.sleep(0.02)
            try:
                yield
            finally:
                _os_unlock(fd)
        finally:
            os.close(fd)
    finally:
        local.release()


def _commit_history(merged: pd.DataFrame, fresh: pd.DataFrame, history: Dict[str, Any], pair: str, interval: str,
                    venue: str, now_ms: int) -> None:
    """Save this request's new candles (its fresh rows, which win on a shared time as before, and the candles it
    recovered) on top of the latest saved file, read again inside the write lock, then replace the file in one step.
    Candles another process saved meanwhile are kept. If the file has gone, this request's whole view is saved."""
    path = _cache_path(pair, interval, venue)
    context = f"core.core_data.fetch_klines: {venue} {pair} {interval}"
    if "created_at" in fresh.columns and "created_at" in merged.columns:
        own = set(fresh["created_at"].tolist()) | history["recovered_at"]
        contribution = merged[merged["created_at"].isin(own)]
    else:
        contribution = merged
    with _cache_write_lock(path, context):
        latest = load_cached(pair, interval, venue=venue, now_ms=now_ms)   # checked again: refused whole if unusable
        save_data(merged if latest.empty else _merge_frames(latest, contribution, context), pair, interval, venue=venue,
                  now_ms=now_ms)


def _grid_problem(df: pd.DataFrame, step_ms: int, now_ms: int) -> Optional[str]:
    """Why ``df`` is not a run of genuine completed candles on the interval grid, or None. Nothing is changed."""
    missing = [c for c in ("created_at",) + _CANDLE_COLUMNS if c not in df.columns]
    if missing:
        return f"columns missing ({', '.join(missing)})"
    if pd.api.types.is_bool_dtype(df["created_at"]) or not pd.api.types.is_integer_dtype(df["created_at"]):
        return f"created_at is not whole milliseconds ({df['created_at'].dtype})"
    for name in _CANDLE_COLUMNS:
        if pd.api.types.is_bool_dtype(df[name]) or not pd.api.types.is_numeric_dtype(df[name]):
            return f"{name} is not numeric ({df[name].dtype})"
    if df.empty:
        return None
    t = df["created_at"].to_numpy(dtype="int64")
    o, h, l, c, v = (df[name].to_numpy(dtype=float) for name in _CANDLE_COLUMNS)
    with np.errstate(invalid="ignore"):
        checks = (("are not finite", ~np.isfinite(np.column_stack([o, h, l, c, v])).all(axis=1)),
                  ("have a price not above zero or a negative volume",
                   (np.minimum(np.minimum(o, h), np.minimum(l, c)) <= 0) | (v < 0)),
                  ("have high below open, low or close", h < np.maximum(np.maximum(o, l), c)),
                  ("have low above open or close", l > np.minimum(o, c)),
                  (f"are off the {step_ms} ms grid", t % step_ms != 0),
                  ("open before 2009", t < MIN_CANDLE_MS),
                  (f"had not closed at {now_ms}", t + step_ms > now_ms),
                  ("repeat or are out of order", np.r_[False, np.diff(t) <= 0]))
    for name, bad in checks:
        if bad.any():
            return f"{int(bad.sum())} row(s) {name} (first opens {int(t[int(np.argmax(bad))])})"
    if "timestamp" in df.columns:
        ts = df["timestamp"]
        if not isinstance(ts.dtype, pd.DatetimeTZDtype) or ts.isna().any():
            return f"timestamp is not UTC time ({ts.dtype})"
        if (ts.dt.tz_convert(None).to_numpy().astype("datetime64[ms]").astype("int64") != t).any():
            return "timestamp does not match created_at"
    return None


def _missing_runs(t: np.ndarray, step_ms: int) -> List[Tuple[int, int]]:
    """(first, last) open time of each run of candle times absent between sorted grid times ``t``."""
    idx = np.nonzero(np.diff(t) > step_ms)[0]
    runs = [(int(t[i]) + step_ms, int(t[i + 1]) - step_ms) for i in idx]
    return [(s, e) for s, e in runs if e >= s]


def _count(first: int, last: int, step_ms: int) -> int:
    return (last - first) // step_ms + 1 if last >= first else 0


def _differing(a: pd.DataFrame, b: pd.DataFrame) -> Tuple[int, Optional[int]]:
    """(number of candle times both tables have with different OHLCV, first such time)."""
    cols = ["created_at", *_CANDLE_COLUMNS]
    both = a[cols].merge(b[cols], on="created_at", suffixes=("", "_other"))
    if both.empty:
        return 0, None
    differ = ~np.isclose(both[list(_CANDLE_COLUMNS)].to_numpy(dtype=float),
                         both[[f"{c}_other" for c in _CANDLE_COLUMNS]].to_numpy(dtype=float), rtol=1e-9, atol=0.0).all(axis=1)
    n = int(differ.sum())
    return n, (int(both["created_at"].to_numpy()[differ][0]) if n else None)


def _plan_windows(times: List[int], step_ms: int, max_bars: int) -> List[Tuple[int, int]]:
    """Request windows of at most ``max_bars`` candle times covering ``times``, newest first. A window may span saved
    candles; the response must then match them exactly."""
    windows: List[List[int]] = []
    for x in sorted(times, reverse=True):
        if windows and x >= windows[-1][1] - (max_bars - 1) * step_ms:
            windows[-1][0] = x
        else:
            windows.append([x, x])
    return [(s, e) for s, e in windows]


def _memory(key: Tuple[str, str, str]) -> Dict[str, Any]:
    with _recovery_lock:
        return _recovery_state.setdefault(key, {"absent": set(), "retry_at": 0.0, "problem": "", "logged": ""})


def _note(memory: Dict[str, Any], message: str) -> None:
    """Log a recovery outcome as a warning when it changes, then at debug level while it repeats."""
    with _recovery_lock:
        repeated, memory["logged"] = memory["logged"] == message, message
    logger.log(logging.DEBUG if repeated else logging.WARNING, message)


def _range_problem(got: Any, venue: str, pair: str, interval: str, start: int, end: int, step_ms: int,
                   now_ms: int) -> Optional[str]:
    """Why a range response cannot be merged, or None. A response from another venue is refused outright."""
    if not isinstance(got, pd.DataFrame):
        return f"the range read returned {type(got).__name__}, not a candle table"
    claimed = got.attrs.get("venue")
    if claimed is not None and claimed != venue:
        raise venues.VenueMismatch(venue, "MISMATCH", "Range candle response belongs to a different venue")
    asked = {"venue": venue, "market": pair, "interval": interval, "range_start_ms": start, "range_end_ms": end}
    wrong = sorted(k for k, v in asked.items() if got.attrs.get(k) != v)
    if wrong:
        return f"the response does not identify the request ({', '.join(wrong)})"
    if got.empty:
        return None
    problem = _grid_problem(got, step_ms, now_ms)
    if problem:
        return f"range candles: {problem}"
    if int(got["created_at"].min()) < start or int(got["created_at"].max()) > end:
        return "the response has candles outside the requested range"
    return None


def _resume_history(client: Any, fresh: pd.DataFrame, cached: pd.DataFrame, pair: str, interval: str,
                    venue: str, step_ms: int, now_ms: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fresh candles merged into saved history (fresh wins on a shared time, as before), then missed completed candles
    inside it recovered from the same venue. Recovery runs only when the fresh candles and the saved candles near
    them are genuine completed candles on the interval grid that agree on every shared time."""
    report: Dict[str, Any] = {"status": "skipped", "reason": "", "requested": [], "recovered": 0,
                              "missing_in_horizon": 0, "older_than_horizon": 0}
    history: Dict[str, Any] = {"save": True, "saved": False, "replaced": 0, "recovered_at": set(), "recovery": report}
    context = f"core.core_data.fetch_klines: {venue} {pair} {interval}"
    if not cached.empty and "created_at" not in cached.columns:
        history["save"] = False
        report["reason"] = "the saved file has no created_at column; it is left unchanged and nothing was merged"
        logger.error("%s: %s", context, report["reason"])
        return fresh, history
    merged = _merge_frames(cached, fresh, context)
    memory = _memory((venue, pair, interval))
    # step_ms and now_ms are the request's: one clock reading for every check and range read of this request
    problem = _grid_problem(fresh, step_ms, now_ms)
    if problem:
        problem = f"fresh candles: {problem}"
    else:
        newest = int(fresh["created_at"].max())
        lo = newest - RECOVERY_HORIZON_BARS * step_ms
        problem = None
        if not cached.empty and (pd.api.types.is_bool_dtype(cached["created_at"])
                                 or not pd.api.types.is_integer_dtype(cached["created_at"])):
            problem = f"created_at is not whole milliseconds ({cached['created_at'].dtype})"
        if problem is None and not cached.empty:   # older saved candles take no part and are kept as they are
            near = cached[cached["created_at"] >= lo - step_ms]
            problem = _grid_problem(near, step_ms, now_ms)
            if problem is None:
                history["replaced"], first = _differing(fresh, near)
                if first is not None:
                    problem = (f"{history['replaced']} candle(s) differ from the venue's current candles at the same "
                               f"time (first opens {first}); the venue's candles replaced them")
        if problem:
            problem = f"saved candles: {problem}"
    if problem:
        report["reason"] = f"{problem}; missing candles were not requested"
        _note(memory, f"{context}: history recovery skipped: {report['reason']}")
        return merged, history
    return _recover(client, merged, newest, lo, step_ms, now_ms, memory, history, context, venue, pair, interval)


def _recover(client: Any, merged: pd.DataFrame, newest: int, lo: int, step_ms: int, now_ms: int,
             memory: Dict[str, Any], history: Dict[str, Any], context: str, venue: str, pair: str,
             interval: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    report = history["recovery"]
    t = merged["created_at"].to_numpy(dtype="int64")
    runs = _missing_runs(t[t <= newest], step_ms)
    report["older_than_horizon"] = sum(_count(s, min(e, lo - step_ms), step_ms) for s, e in runs)
    missing = [x for s, e in runs for x in range(max(s, lo), e + 1, step_ms)]
    older = (f"{report['older_than_horizon']} missing candle(s) are older than the recovery horizon "
             f"({RECOVERY_HORIZON_BARS} candles) and were not requested" if report["older_than_horizon"] else "")
    if not missing:
        report.update(status="outside_horizon" if older else "complete", reason=older)
        if older:
            _note(memory, f"{context}: {older}")
        return merged, history
    fetch, max_bars = getattr(client, "get_klines_range", None), getattr(client, "range_max_bars", None)
    if not callable(fetch) or isinstance(max_bars, bool) or not isinstance(max_bars, int) or max_bars < 1:
        report.update(status="unsupported", missing_in_horizon=len(missing),
                      reason=f"this {venues.venue_label(venue)} candle client offers no bounded historical range read; "
                             f"{len(missing)} missing candle(s) stay missing")
        _note(memory, f"{context}: history recovery unavailable: {report['reason']}")
        return merged, history
    with _recovery_lock:
        memory["absent"] = {x for x in memory["absent"] if x >= lo}
        absent, retry_at, earlier = set(memory["absent"]), memory["retry_at"], memory["problem"]
    pending = [x for x in missing if x not in absent]
    if pending and time.monotonic() < retry_at:
        report.update(status="paused", missing_in_horizon=len(missing), retry_in_s=round(retry_at - time.monotonic()),
                      reason=f"range reads paused after: {earlier}; {len(missing)} missing candle(s) stay missing")
        _note(memory, f"{context}: history recovery {report['reason']}")
        return merged, history
    have, failure, asked = set(t.tolist()), None, set()
    for start, end in _plan_windows(pending, step_ms, max_bars)[:RECOVERY_MAX_REQUESTS]:
        report["requested"].append([start, end])
        try:
            got = fetch(pair, interval, start_ms=start, end_ms=end, now_ms=now_ms)
            failure = _range_problem(got, venue, pair, interval, start, end, step_ms, now_ms)
            if failure is None and not got.empty:
                n, first = _differing(got, merged)
                if n:
                    failure = f"{n} range candle(s) differ from saved candles at the same time (first opens {first})"
        except venues.VenueMismatch:
            raise
        except Exception as exc:
            failure = f"the range read failed ({type(exc).__name__}: {exc})"
        if failure:
            with _recovery_lock:
                memory["retry_at"], memory["problem"] = time.monotonic() + RECOVERY_RETRY_S, failure
            logger.warning("%s: history %s..%s not recovered: %s; the gap stays", context, start, end, failure)
            break
        returned = {int(x) for x in got["created_at"].tolist()} if not got.empty else set()
        new = got[~got["created_at"].isin(have)] if not got.empty else got.iloc[0:0]
        if len(new):
            merged = pd.concat([merged, new.reindex(columns=merged.columns)], ignore_index=True)
            merged = merged.sort_values("created_at").reset_index(drop=True)
            history["recovered_at"].update(int(x) for x in new["created_at"].tolist())
        have |= returned
        window = {x for x in pending if start <= x <= end}
        asked |= window
        with _recovery_lock:
            memory["absent"].update(window - returned)
    remaining = [x for x in missing if x not in have]
    report.update(recovered=len(history["recovered_at"]), missing_in_horizon=len(remaining))
    if history["recovered_at"]:
        logger.info("%s: recovered %s missed candle(s) from %s", context, report["recovered"], venues.venue_label(venue))
    if failure:
        report.update(status="failed", reason=f"{failure}; {len(remaining)} missing candle(s) stay missing")
    elif remaining:
        none = sum(1 for x in remaining if x in asked or x in absent)
        report.update(status="partial", reason=f"{len(remaining)} missing candle(s) stay missing: the venue returned "
                                               f"no candle for {none}, {len(remaining) - none} wait for later calls")
        _note(memory, f"{context}: history recovery partial: {report['reason']}")
    else:
        report.update(status="outside_horizon" if older else "complete", reason=older)
    return merged, history


def _describe_history(out: pd.DataFrame, fresh: pd.DataFrame, history: Dict[str, Any], step_ms: int) -> None:
    """Label the returned candles: ``source`` is "exchange" only when the newest returned candle came from this
    request's fresh read; ``history`` counts every candle time missing between the first and last returned candle."""
    stamps = out.get("created_at")
    if stamps is None or "created_at" not in fresh.columns or not pd.api.types.is_integer_dtype(stamps) \
            or not pd.api.types.is_integer_dtype(fresh["created_at"]):
        out.attrs["source"] = "exchange"
        out.attrs["history"] = {"complete": None, "reason": "candle times are not whole milliseconds; gaps unknown",
                                "saved": history["saved"], "recovery": history["recovery"]}
        return
    t, fresh_t = stamps.to_numpy(dtype="int64"), fresh["created_at"].to_numpy(dtype="int64")
    gaps = [[s, e, _count(s, e, step_ms)] for s, e in _missing_runs(t, step_ms)]
    latest = np.isin(t, fresh_t)
    recovered = np.isin(t, np.fromiter(history["recovered_at"], dtype="int64", count=len(history["recovered_at"])))
    out.attrs["source"] = "exchange" if len(t) and int(t[-1]) == int(fresh_t.max()) else "cache"
    out.attrs["history"] = {
        "complete": not gaps, "missing_bars": int(sum(g[2] for g in gaps)), "gaps": gaps[::-1][:GAP_REPORT_LIMIT],
        "rows": {"exchange_latest": int(latest.sum()), "exchange_recovered": int(recovered.sum()),
                 "saved": int(len(t) - latest.sum() - recovered.sum())},
        "saved": history["saved"], "replaced": history["replaced"], "recovery": history["recovery"]}


def load_data(pair: str, interval: str = "5m", limit: int = 1000) -> pd.DataFrame:
    return fetch_klines(pair, interval, limit)


def validate_df(df: Optional[pd.DataFrame]) -> bool:
    return validate_ohlcv(df)


def normalize_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise a user-supplied OHLCV table (any column case, common time column names)."""
    cols = {c.lower().strip(): c for c in raw.columns}
    out = pd.DataFrame()
    for name in ("open", "high", "low", "close"):
        if name not in cols:
            raise ValueError(f"CSV is missing a '{name}' column")
        out[name.capitalize()] = pd.to_numeric(raw[cols[name]], errors="coerce")
    out["Volume"] = pd.to_numeric(raw[cols["volume"]], errors="coerce") if "volume" in cols else 0.0
    tcol = next((cols[c] for c in ("timestamp", "time", "date", "datetime", "created_at", "open_time")
                 if c in cols), None)
    if tcol is not None:
        t = raw[tcol]
        if pd.api.types.is_numeric_dtype(t):
            unit = "ms" if t.max() > 1e11 else "s"
            out["timestamp"] = pd.to_datetime(t, unit=unit, utc=True)
        else:
            out["timestamp"] = pd.to_datetime(t, utc=True)
        out = out.sort_values("timestamp")
        out["created_at"] = out["timestamp"].astype("int64") // 10**6
    out = out.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)
    if not validate_ohlcv(out):
        raise ValueError("CSV has no valid OHLC rows (prices must be positive)")
    return out


__all__ = ["fetch_klines", "load_data", "load_cached", "save_data", "validate_df", "normalize_ohlcv", "add_indicators",
           "TRADING_PAIRS", "get_client", "DEFAULT_PAIRS", "CandleCacheError"]
